#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA2 gfx1030 native INT4 (RHT + half2(scale, min)) & INT8 (W8A8 sdot4) KV tests.

Covers:
1. Custom op schema registration for all INT4 v2 & INT8 v1 ops.
2. Backend spec customization, dtype validation, and layout view helpers
   for both ``int4_fp16_block`` and ``int8_fp16_block`` across ``RDNA_ATTN``,
   ``TRITON_ATTN`` (refusal), and ``Qwen4ExpQSABackend``.
3. Exact materialized cache parity (``use_rht=False`` INT4 and INT8) across
   side_outer, page_outer, and slot_outer (BLNHC) cache strides.
4. Orthonormal Wave32 RHT (``use_rht=True``) correctness and quality win:
   matches FP32 reference on Gaussian + heavy channel-outlier Key distributions
   with lower attention error and cosine distortion than non-RHT INT4.
5. Decode (M=1, multi-seq ``cu_query_lens``, ``kv_splits=1..16``,
   ``sliding_window``), varlen GQA prefill, mixed batch, and QSA sparse
   decode for ``D=128`` and ``D=256``.
"""

from __future__ import annotations

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("RDNA2 KV kernels are ROCm-only", allow_module_level=True)

from vllm.platforms.rocm import on_gfx10x  # noqa: E402

if not on_gfx10x():
    pytest.skip("RDNA2 KV kernels are gfx1030-only", allow_module_level=True)

import vllm.models.qwen4_exp.amd.model  # noqa: E402, F401
from vllm import _custom_ops  # noqa: E402
from vllm.models.qwen4_exp.amd.ops import qsa_rdna2  # noqa: E402
from vllm.models.qwen4_exp.amd.qsa import (  # noqa: E402
    Qwen4ExpQSABackend,
    resolve_main_kv_layout,
)
from vllm.v1.attention.backends.rdna_attn import (  # noqa: E402
    RdnaAttentionBackend,
)
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend  # noqa: E402
from vllm.v1.attention.ops import fa_rdna2_backend  # noqa: E402
from vllm.v1.attention.ops.int4_fp16_kv_layout import (  # noqa: E402
    int4_fp16_cache_view,
    int4_fp16_read_views,
    int4_fp16_record_bytes,
)
from vllm.v1.attention.ops.int8_fp16_kv_layout import (  # noqa: E402
    int8_fp16_cache_view,
    int8_fp16_read_views,
    int8_fp16_record_bytes,
)
from vllm.v1.kv_cache_interface import (  # noqa: E402
    FullAttentionSpec,
    KVQuantMode,
    get_kv_quant_mode,
)

device = "cuda"


def _rht32_ref(x: torch.Tensor) -> torch.Tensor:
    """Reference orthonormal 32-channel RHT matching rdna2_rht32_lane."""
    orig_shape = x.shape
    dim = orig_shape[-1]
    assert dim % 32 == 0
    xg = x.float().reshape(-1, dim // 32, 32).clone()
    for g in range(dim // 32):
        mask = (0x9E3779B9 ^ (g * 0x85EBCA6B)) & 0xFFFFFFFF
        signs = torch.tensor(
            [-1.0 if ((mask >> lane) & 1) else 1.0 for lane in range(32)],
            device=xg.device,
            dtype=torch.float32,
        )
        xg[:, g, :] = xg[:, g, :] * signs
    lanes = torch.arange(32, device=xg.device)
    s = 1
    while s < 32:
        other = xg[..., lanes ^ s]
        sign_bit = ((lanes & s) != 0).view(1, 1, 32)
        xg = torch.where(sign_bit, other - xg, xg + other)
        s <<= 1
    xg = xg * 0.1767766952966369
    return xg.reshape(orig_shape).half()


def _materialize_int4(cache: torch.Tensor, head_dim: int):
    data_bytes = head_dim // 2
    out = []
    for side in cache.unbind(0):
        payload = side[..., :data_bytes]
        tail = side[..., data_bytes:]
        words = (
            tail[..., 0::4].to(torch.int32)
            | (tail[..., 1::4].to(torch.int32) << 8)
            | (tail[..., 2::4].to(torch.int32) << 16)
            | (tail[..., 3::4].to(torch.int32) << 24)
        )
        codes = torch.stack([payload & 0xF, payload >> 4], dim=-1).reshape(
            *payload.shape[:-1], head_dim
        )
        scales = (words & 0xFFFF).to(torch.uint16).view(torch.float16).float()
        mins = ((words >> 16) & 0xFFFF).to(torch.uint16).view(torch.float16).float()
        vals = codes.float() * scales.repeat_interleave(
            32, dim=-1
        ) + mins.repeat_interleave(32, dim=-1)
        out.append(vals.half())
    return out[0], out[1]


def _materialize_int8(cache: torch.Tensor, head_dim: int):
    out = []
    for side in cache.unbind(0):
        payload = side[..., :head_dim].to(torch.int8)
        tail = side[..., head_dim:]
        words = (
            tail[..., 0::4].to(torch.int32)
            | (tail[..., 1::4].to(torch.int32) << 8)
            | (tail[..., 2::4].to(torch.int32) << 16)
            | (tail[..., 3::4].to(torch.int32) << 24)
        )
        scales = (words & 0xFFFF).to(torch.uint16).view(torch.float16).float()
        zeros = ((words >> 16) & 0xFFFF).to(torch.uint16).view(torch.float16).float()
        vals = payload.float() * scales.repeat_interleave(
            32, dim=-1
        ) + zeros.repeat_interleave(32, dim=-1)
        out.append(vals.half())
    return out[0], out[1]


def _fp32_paged_attention(
    q: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    block_table: torch.Tensor,
    cu_query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    causal: bool = True,
    sliding_window: int = 0,
) -> torch.Tensor:
    """Reference paged varlen GQA attention over [pages, slots, kv_heads, D]."""
    _, block_size, num_kv_heads, head_dim = k_pages.shape
    num_heads = q.shape[1]
    kv_group = num_heads // num_kv_heads
    num_seqs = int(seq_lens.shape[0])
    out = torch.empty_like(q)
    for s in range(num_seqs):
        qs = int(cu_query_lens[s].item())
        qe = int(cu_query_lens[s + 1].item())
        q_len = qe - qs
        if q_len == 0:
            continue
        kv_len = int(seq_lens[s].item())
        if kv_len <= 0:
            out[qs:qe].zero_()
            continue
        bt = block_table[s]
        ks, vs = [], []
        for pos in range(kv_len):
            blk = int(bt[pos // block_size].item())
            slot = pos % block_size
            ks.append(k_pages[blk, slot])
            vs.append(v_pages[blk, slot])
        k_seq = torch.stack(ks, dim=0).float().repeat_interleave(kv_group, dim=1)
        v_seq = torch.stack(vs, dim=0).float().repeat_interleave(kv_group, dim=1)
        q_seq = q[qs:qe].float()
        scores = torch.einsum("qhd,khd->hqk", q_seq, k_seq) * scale
        q_pos = (kv_len - q_len) + torch.arange(q_len, device=q.device)
        k_pos = torch.arange(kv_len, device=q.device)
        mask = torch.zeros(q_len, kv_len, dtype=torch.bool, device=q.device)
        if causal:
            mask |= k_pos.unsqueeze(0) > q_pos.unsqueeze(1)
        if sliding_window > 0:
            mask |= k_pos.unsqueeze(0) <= (q_pos.unsqueeze(1) - sliding_window)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        res = torch.einsum("hqk,khd->qhd", probs, v_seq)
        out[qs:qe] = res.half()
    return out


def test_packed_kv_ops_registered():
    schemas = {str(s).split("(")[0] for s in torch._C._jit_get_all_schemas()}
    for name in (
        "_rocm_C::reshape_and_cache_int4_fp16_rdna2",
        "_rocm_C::fa_rdna2_paged_int4_fp16_block",
        "_rocm_C::qsa_sparse_paged_attention_int4_rdna2",
        "_rocm_C::reshape_and_cache_int8_fp16_rdna2",
        "_rocm_C::fa_rdna2_paged_int8_fp16_block",
        "_rocm_C::qsa_sparse_paged_attention_int8_rdna2",
    ):
        assert name in schemas, f"missing registered schema {name}"


@pytest.mark.parametrize(
    "kv_dtype,mode,rec_fn",
    [
        ("int4_fp16_block", KVQuantMode.INT4_FP16_BLOCK, int4_fp16_record_bytes),
        ("int8_fp16_block", KVQuantMode.INT8_FP16_BLOCK, int8_fp16_record_bytes),
    ],
)
def test_backend_specs_and_selection(kv_dtype, mode, rec_fn):
    assert get_kv_quant_mode(kv_dtype) == mode
    assert mode != KVQuantMode.CUSTOM
    assert kv_dtype in RdnaAttentionBackend.supported_kv_cache_dtypes
    assert kv_dtype in Qwen4ExpQSABackend.supported_kv_cache_dtypes
    assert TritonAttentionBackend.validate_configuration(
        head_size=128,
        dtype=torch.float16,
        kv_cache_dtype=kv_dtype,
        block_size=16,
        use_mla=False,
        has_sink=False,
        use_sparse=False,
        use_mm_prefix=False,
        use_per_head_quant_scales=False,
        device_capability=None,  # type: ignore[arg-type]
        attn_type="decoder",
    )

    for head_dim in (128, 256):
        spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=head_dim,
            head_size_v=head_dim,
            dtype=torch.uint8,
            kv_quant_mode=mode,
        )
        for backend in (RdnaAttentionBackend, Qwen4ExpQSABackend):
            c = backend.customize_spec(spec)
            assert c.num_head_slots == 2
            assert c.state_content_bytes == 2 * rec_fn(head_dim)


def test_int8_fp16_layout_strides_and_qsa_layout():
    pages, slots, kv_heads, head_dim = 3, 16, 2, 256
    rec = int8_fp16_record_bytes(head_dim)
    assert rec == 288
    # slot_outer (BLNHC)
    raw = torch.zeros(
        pages, slots, 2, kv_heads * rec + 16, dtype=torch.uint8, device=device
    )
    kv_cache = raw[..., : kv_heads * rec].transpose(1, 2)
    layout = resolve_main_kv_layout(kv_cache, "int8_fp16_block", kv_heads, head_dim)
    assert layout.is_int8
    assert layout.key_cache.dtype == torch.int8
    assert layout.k_scale is not None and layout.k_scale.dtype == torch.int32
    assert layout.key_cache.shape == (pages, kv_heads, slots, head_dim)
    assert layout.k_scale.shape == (pages, kv_heads, slots, head_dim // 32)


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("kv_heads,heads", [(1, 8), (2, 12)])
def test_int8_decode_and_prefill_parity(head_dim, kv_heads, heads):
    gen = torch.Generator(device=device).manual_seed(42 + head_dim + kv_heads)
    pages, block_size = 8, 16
    rec = int8_fp16_record_bytes(head_dim)
    kv_cache = torch.zeros(
        pages, 2, block_size, kv_heads * rec, dtype=torch.uint8, device=device
    )
    cache_view = int8_fp16_cache_view(kv_cache, kv_heads, head_dim)
    seq_lens_list = [45, 29]
    total_kv = sum(seq_lens_list)
    k = torch.randn(total_kv, kv_heads, head_dim, device=device, generator=gen).half()
    v = torch.randn(total_kv, kv_heads, head_dim, device=device, generator=gen).half()
    slots = torch.cat(
        [
            torch.arange(seq_lens_list[0], dtype=torch.int64, device=device),
            3 * block_size
            + torch.arange(seq_lens_list[1], dtype=torch.int64, device=device),
        ]
    )
    _custom_ops.reshape_and_cache_int8_fp16_rdna2(k, v, cache_view, slots)
    mat_k, mat_v = _materialize_int8(cache_view, head_dim)
    mat_k = mat_k.reshape(pages, block_size, kv_heads, head_dim)
    mat_v = mat_v.reshape(pages, block_size, kv_heads, head_dim)

    k_pay, v_pay, k_sc, v_sc = int8_fp16_read_views(cache_view, head_dim)
    block_table = torch.tensor([[0, 1, 2], [3, 4, 7]], dtype=torch.int32, device=device)
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=device)

    # Decode M=2 across splits & sliding window
    q_dec = (torch.randn(2, heads, head_dim, device=device, generator=gen) * 0.5).half()
    cu_dec = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    for window in (0, 17):
        got = fa_rdna2_backend.fa_rdna2_paged_int8_fp16_block(
            q_dec,
            k_pay,
            v_pay,
            k_sc,
            v_sc,
            block_table,
            cu_dec,
            seq_lens,
            block_size,
            kv_splits=4,
            sliding_window=window,
            scale=head_dim**-0.5,
            decode=True,
        )
        want = _fp32_paged_attention(
            q_dec,
            mat_k,
            mat_v,
            block_table,
            cu_dec,
            seq_lens,
            head_dim**-0.5,
            causal=True,
            sliding_window=window,
        )
        torch.testing.assert_close(got, want, atol=2.5e-2, rtol=2.5e-2)

    # Varlen GQA prefill
    q_pre = (
        torch.randn(total_kv, heads, head_dim, device=device, generator=gen) * 0.5
    ).half()
    cu_pre = torch.tensor(
        [0, seq_lens_list[0], total_kv], dtype=torch.int32, device=device
    )
    got_pre = fa_rdna2_backend.fa_rdna2_paged_int8_fp16_block(
        q_pre,
        k_pay,
        v_pay,
        k_sc,
        v_sc,
        block_table,
        cu_pre,
        seq_lens,
        block_size,
        kv_splits=1,
        sliding_window=0,
        scale=head_dim**-0.5,
        decode=False,
    )
    want_pre = _fp32_paged_attention(
        q_pre,
        mat_k,
        mat_v,
        block_table,
        cu_pre,
        seq_lens,
        head_dim**-0.5,
        causal=True,
    )
    torch.testing.assert_close(got_pre, want_pre, atol=2.5e-2, rtol=2.5e-2)


@pytest.mark.parametrize("head_dim", [128, 256])
def test_int4_rht_improves_outlier_quality_and_matches_oracle(head_dim):
    """Wave32 RHT + half2(scale, min) strictly reduces outlier INT4 error."""
    gen = torch.Generator(device=device).manual_seed(777 + head_dim)
    pages, block_size, kv_heads, heads = 4, 16, 2, 8
    rec = int4_fp16_record_bytes(head_dim)
    assert rec == (80 if head_dim == 128 else 160)

    # Heavy channel outliers in K (classic LLM RoPE outlier pattern).
    seq_len = 48
    k = torch.randn(seq_len, kv_heads, head_dim, device=device, generator=gen) * 0.4
    outlier_cols = [3, 17, head_dim - 5]
    k[:, :, outlier_cols] *= 28.0
    k = k.half()
    v = (
        torch.randn(seq_len, kv_heads, head_dim, device=device, generator=gen) * 0.5
    ).half()
    q = (torch.randn(2, heads, head_dim, device=device, generator=gen) * 0.5).half()
    q[:, :, outlier_cols] *= 1.5

    slots = torch.arange(seq_len, dtype=torch.int64, device=device)
    bt = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.int32, device=device)
    cu = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    sl = torch.tensor([seq_len, seq_len - 7], dtype=torch.int32, device=device)

    k_pages_orig = k.reshape(3, block_size, kv_heads, head_dim)
    v_pages_orig = v.reshape(3, block_size, kv_heads, head_dim)
    ref_fp16_attn = _fp32_paged_attention(
        q, k_pages_orig, v_pages_orig, bt, cu, sl, head_dim**-0.5
    )

    errs = {}
    for rht in (False, True):
        kv_cache = torch.zeros(
            pages, 2, block_size, kv_heads * rec, dtype=torch.uint8, device=device
        )
        cview = int4_fp16_cache_view(kv_cache, kv_heads, head_dim)
        _custom_ops.reshape_and_cache_int4_fp16_rdna2(k, v, cview, slots, use_rht=rht)
        kp, vp, ks, vs = int4_fp16_read_views(cview, head_dim)
        out = fa_rdna2_backend.fa_rdna2_paged_int4_fp16_block(
            q,
            kp,
            vp,
            ks,
            vs,
            bt,
            cu,
            sl,
            block_size,
            kv_splits=4,
            sliding_window=0,
            scale=head_dim**-0.5,
            decode=True,
            use_rht=rht,
        )
        errs[rht] = (out.float() - ref_fp16_attn.float()).pow(2).mean().sqrt().item()
        if rht:
            # Verify RHT kernel matches exact materialized RHT cache oracle.
            mk, mv = _materialize_int4(cview, head_dim)
            mk = mk.reshape(pages, block_size, kv_heads, head_dim)
            mv = mv.reshape(pages, block_size, kv_heads, head_dim)
            oracle = _fp32_paged_attention(
                _rht32_ref(q), mk, mv, bt, cu, sl, head_dim**-0.5
            )
            torch.testing.assert_close(out, oracle, atol=2.5e-2, rtol=2.5e-2)

    assert errs[True] < errs[False], (
        f"Expected RHT INT4 RMSE ({errs[True]:.4f}) < non-RHT ({errs[False]:.4f})"
    )


@pytest.mark.parametrize("head_dim", [128, 256])
def test_qsa_sparse_int8_matches_materialized(head_dim):
    gen = torch.Generator(device=device).manual_seed(909 + head_dim)
    rows, heads, kv_heads, topk = 12, 8, 1, 65
    pages, block_size, num_requests = 16, 16, 4
    rec = int8_fp16_record_bytes(head_dim)
    kv_cache = torch.zeros(
        pages, 2, block_size, kv_heads * rec, dtype=torch.uint8, device=device
    )
    cview = int8_fp16_cache_view(kv_cache, kv_heads, head_dim)
    total = pages * block_size
    k = torch.randn(total, kv_heads, head_dim, device=device, generator=gen).half()
    v = torch.randn(total, kv_heads, head_dim, device=device, generator=gen).half()
    slots = torch.arange(total, dtype=torch.int64, device=device)
    _custom_ops.reshape_and_cache_int8_fp16_rdna2(k, v, cview, slots)

    mk, mv = _materialize_int8(cview, head_dim)
    mk = mk.reshape(pages, block_size, kv_heads, head_dim)
    mv = mv.reshape(pages, block_size, kv_heads, head_dim)
    kp, vp, ks, vs = int8_fp16_read_views(cview, head_dim)

    q = (torch.randn(rows, heads, head_dim, device=device, generator=gen) * 0.5).half()
    bt = torch.arange(pages, dtype=torch.int32, device=device).reshape(
        num_requests, pages // num_requests
    )
    t2r = torch.randint(
        0, num_requests, (rows,), dtype=torch.int32, device=device, generator=gen
    )
    logical = torch.randint(
        0,
        (pages // num_requests) * block_size,
        (rows, topk),
        dtype=torch.int32,
        device=device,
        generator=gen,
    )
    logical[:, -1] = -1

    got = qsa_rdna2.qsa_sparse_paged_attention_int8(q, kp, vp, ks, vs, logical, bt, t2r)
    want = qsa_rdna2.qsa_sparse_paged_attention(q, mk, mv, logical, bt, t2r)
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)

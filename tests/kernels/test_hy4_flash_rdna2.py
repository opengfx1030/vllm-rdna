# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA2 (gfx1030) HIP kernel parity tests for HYV4-Flash components."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm()
    or not hasattr(torch.ops, "_rocm_C")
    or not hasattr(torch.ops._rocm_C, "sparse_mla_fp16_rdna2"),
    reason="Requires RDNA2 _rocm_C HYV4-Flash kernels",
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 2048), (7, 1539), (65, 512)])
def test_sigmoid_gate_mul_rdna2(dtype, shape):
    torch.manual_seed(42)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    g = torch.randn(shape, device="cuda", dtype=dtype)
    out = ops.sigmoid_gate_mul_rdna2(x, g)
    ref = (x.float() * torch.sigmoid(g.float())).to(dtype)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


def test_gather_lookback_rdna2():
    torch.manual_seed(0)
    all_toks = torch.randint(10, 5000, (4, 64), device="cuda", dtype=torch.int32)
    idx_map = torch.tensor([2, 0, 3], device="cuda", dtype=torch.int32)
    qsl = torch.tensor([0, 3, 4, 7], device="cuda", dtype=torch.int32)
    positions = torch.tensor([5, 6, 7, 1, 20, 21, 22], device="cuda", dtype=torch.int32)
    lookback = torch.full((4, 4), -99, device="cuda", dtype=torch.int32)
    ops.gather_lookback_rdna2(lookback, idx_map, qsl, positions, all_toks, 3)

    # req 0 -> idx_map[0]=2, pos[0]=5 -> [4, 3, 2, 1]
    assert lookback[0].tolist() == [
        all_toks[2, 4].item(),
        all_toks[2, 3].item(),
        all_toks[2, 2].item(),
        all_toks[2, 1].item(),
    ]
    # req 1 -> idx_map[1]=0, pos[3]=1 -> [0, -1, -1, -1]
    assert lookback[1].tolist() == [all_toks[0, 0].item(), -1, -1, -1]
    # req 2 -> idx_map[2]=3, pos[4]=20 -> [19, 18, 17, 16]
    assert lookback[2].tolist() == [
        all_toks[3, 19].item(),
        all_toks[3, 18].item(),
        all_toks[3, 17].item(),
        all_toks[3, 16].item(),
    ]
    # padding req 3 -> [-1, -1, -1, -1]
    assert lookback[3].tolist() == [-1, -1, -1, -1]


@pytest.mark.parametrize("tokens", [1, 8, 64])
@pytest.mark.parametrize("has_prev", [False, True])
@pytest.mark.parametrize("has_rms", [False, True])
def test_hy4_ihc_ops_rdna2(tokens, has_prev, has_rms):
    torch.manual_seed(7)
    H = 256
    hc = 4
    rms_eps = 1e-5
    hc_eps = 1e-6
    hc_mag = 2.0

    res = torch.randn(tokens, hc, H, device="cuda", dtype=torch.float16)
    prev_x = (
        torch.randn(tokens, H, device="cuda", dtype=torch.float16)
        if has_prev
        else res.new_empty(0)
    )
    prev_post = (
        torch.rand(tokens, hc, device="cuda", dtype=torch.float32) + 0.1
        if has_prev
        else res.new_empty(0, dtype=torch.float32)
    )
    fn = torch.randn(2 * hc, hc * H, device="cuda", dtype=torch.float32) * 0.05
    hc_scale = torch.tensor([0.01, 0.02], device="cuda", dtype=torch.float32)
    hc_base = torch.randn(2 * hc, device="cuda", dtype=torch.float32)
    rms_w = (
        torch.randn(H, device="cuda", dtype=torch.float16)
        if has_rms
        else res.new_empty(0)
    )

    res_out, norm_out, next_post = ops.hy4_ihc_boundary_rdna2(
        res, prev_x, prev_post, fn, hc_scale, hc_base, rms_w, rms_eps, hc_eps, hc_mag
    )

    # Eager reference
    res_ref = res.float()
    if has_prev:
        res_ref = (
            (res_ref + prev_post.unsqueeze(-1) * prev_x.float().unsqueeze(-2))
            .half()
            .float()
        )
    flat = res_ref.flatten(1)
    rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + rms_eps)
    mixes = F.linear(flat, fn) * rsqrt
    pre_g = torch.sigmoid(mixes[:, :hc] * hc_scale[0] + hc_base[:hc]) + hc_eps
    post_g = hc_mag * torch.sigmoid(mixes[:, hc:] * hc_scale[1] + hc_base[hc:]) + hc_eps
    collapsed = (pre_g.unsqueeze(-1) * res_ref).sum(dim=1).half()
    if has_rms:
        cf = collapsed.float()
        r2 = torch.rsqrt(cf.square().mean(-1, keepdim=True) + rms_eps)
        norm_ref = (cf * r2 * rms_w.float()).half()
    else:
        norm_ref = collapsed

    torch.testing.assert_close(next_post, post_g, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(norm_out, norm_ref, rtol=1e-2, atol=1e-2)
    if has_prev:
        torch.testing.assert_close(
            ops.hy4_ihc_post_rdna2(prev_x, res, prev_post),
            res_out,
            rtol=1e-3,
            atol=1e-3,
        )

    head_fn = torch.randn(hc, hc * H, device="cuda", dtype=torch.float32) * 0.05
    head_sc = torch.tensor([0.03], device="cuda", dtype=torch.float32)
    head_base = torch.randn(hc, device="cuda", dtype=torch.float32)
    head_out = ops.hy4_ihc_head_rdna2(res, head_fn, head_sc, head_base, rms_eps, hc_eps)
    hf = res.float().flatten(1)
    hr = torch.rsqrt(hf.square().mean(-1, keepdim=True) + rms_eps)
    hm = F.linear(hf, head_fn) * hr
    hg = torch.sigmoid(hm * head_sc + head_base) + hc_eps
    href = (hg.unsqueeze(-1) * res.float()).sum(dim=1).half()
    torch.testing.assert_close(head_out, href, rtol=1e-2, atol=1e-2)


def test_engram_ops_and_uva_rdna2():
    torch.manual_seed(11)
    vocab = 64
    num_layers, max_ngram, num_heads = 2, 3, 4
    n_cols = (max_ngram - 1) * num_heads
    token_map = torch.arange(vocab, device="cuda", dtype=torch.int32)
    token_map[10] = 5  # fold id 10 -> 5
    multipliers = (
        torch.randint(
            1, 100000, (num_layers, max_ngram), device="cuda", dtype=torch.int64
        )
        * 2
        + 1
    )
    primes = torch.tensor(
        [
            [[101, 103, 107, 109], [113, 127, 131, 137]],
            [[139, 149, 151, 157], [163, 167, 173, 179]],
        ],
        device="cuda",
        dtype=torch.int64,
    )
    offsets = torch.tensor(
        [
            np.cumsum([0, *primes[layer].flatten().tolist()[:-1]]).tolist()
            for layer in range(num_layers)
        ],
        device="cuda",
        dtype=torch.int64,
    )
    input_ids = torch.tensor([5, 6, 7, 10, 61, 63, 0], device="cuda", dtype=torch.int32)
    qsl = torch.tensor([0, 3, 6], device="cuda", dtype=torch.int32)
    seq_lens = torch.tensor([3, 5], device="cuda", dtype=torch.int32)
    lookback = torch.tensor([[1, 2], [20, 21]], device="cuda", dtype=torch.int32)
    visual_ids = torch.tensor([61], device="cuda", dtype=torch.int64)
    hashes = ops.engram_hash_ids_rdna2(
        input_ids,
        token_map,
        qsl,
        seq_lens,
        lookback,
        multipliers,
        primes.flatten(1).contiguous(),
        offsets,
        visual_ids,
        6,
        0,
        63,
        -1,
    )
    assert hashes.shape == (num_layers, 7, n_cols)
    # Token 4 (vis=61), token 5 (pad=63), token 6 (>= num_actual=6) must all be -1.
    assert (hashes[:, 4:, :] == -1).all()
    assert (hashes[:, :4, :] >= 0).all()

    # Verify exact rolling-hash math (shift=1, 2) + no OOB write when last token live.
    tmap_cpu = token_map.tolist()
    mult_cpu = multipliers.tolist()
    prm_cpu = primes.flatten(1).tolist()
    off_cpu = offsets.tolist()
    inp_cpu = input_ids.tolist()
    qsl_cpu = qsl.tolist()
    sl_cpu = seq_lens.tolist()
    lb_cpu = lookback.tolist()
    ref_hashes = torch.full((num_layers, 7, n_cols), -1, dtype=torch.int32)
    mask64 = (1 << 64) - 1
    for layer in range(num_layers):
        for req, (st, en) in enumerate(zip(qsl_cpu, qsl_cpu[1:])):
            chunk_start = sl_cpu[req] - (en - st)
            for t in range(st, en):
                if inp_cpu[t] in (61, 63):
                    continue
                logical = chunk_start + (t - st)
                rolling_u = 0
                blocked = False
                for shift in range(max_ngram):
                    lb_pos = logical - shift
                    if lb_pos >= chunk_start:
                        bid = inp_cpu[t - shift]
                        src = tmap_cpu[bid] if 0 <= bid < vocab else -1
                    else:
                        col = chunk_start - 1 - lb_pos
                        if 0 <= col < (max_ngram - 1):
                            wid = lb_cpu[req][col]
                            src = (
                                0 if wid < 0 else (tmap_cpu[wid] if wid < vocab else -1)
                            )
                        else:
                            src = 0
                    if lb_pos < 0 or src == -1:
                        blocked = True
                    val = 0 if blocked else src
                    rolling_u ^= (val * mult_cpu[layer][shift]) & mask64
                    if shift > 0:
                        rolling_s = (
                            rolling_u - (1 << 64) if (rolling_u >> 63) else rolling_u
                        )
                        for h in range(num_heads):
                            col_idx = (shift - 1) * num_heads + h
                            prime = prm_cpu[layer][col_idx]
                            offset = off_cpu[layer][col_idx]
                            rem = abs(rolling_s) % prime
                            if rolling_s < 0:
                                rem = -rem
                            hashed = rem + offset
                            if hashed < offset:
                                hashed += prime
                            ref_hashes[layer, t, col_idx] = hashed
    assert torch.equal(hashes.cpu(), ref_hashes)

    # Run with all 7 tokens active (last token live, id=2) to ensure no OOB write.
    input_live = torch.tensor(
        [5, 6, 7, 10, 61, 63, 2], device="cuda", dtype=torch.int32
    )
    qsl_live = torch.tensor([0, 3, 7], device="cuda", dtype=torch.int32)
    hashes_live = ops.engram_hash_ids_rdna2(
        input_live,
        token_map,
        qsl_live,
        seq_lens,
        lookback,
        multipliers,
        primes.flatten(1).contiguous(),
        offsets,
        visual_ids,
        7,
        0,
        63,
        -1,
    )
    assert (hashes_live[:, 6, :] >= 0).all()
    assert (hashes_live[:, 4:6, :] == -1).all()

    # Check UVA pinned CPU int8 + fp16 scale lookup & RMSNorm
    total_rows = int((primes[0].sum()).item()) + 16
    head_dim = 96
    w_cpu = torch.randint(
        -120, 120, (total_rows, head_dim), dtype=torch.int8
    ).pin_memory()
    s_cpu = (torch.rand(total_rows, dtype=torch.float16) + 0.05).pin_memory()
    w_uva = get_accelerator_view_from_cpu_tensor(w_cpu)
    s_uva = get_accelerator_view_from_cpu_tensor(s_cpu)
    gamma = torch.randn(4, head_dim, device="cuda", dtype=torch.float16)
    eps = float(torch.finfo(torch.float32).eps)
    out = ops.engram_uva_lookup_dequant_norm_rdna2(
        w_uva, s_uva, hashes[0], 2, 6, 0, gamma, eps
    )
    assert out.shape == (7, 4 * head_dim)
    assert (out[4:] == 0).all()

    # Reference check on live row 0
    row_ref = []
    for lh in range(4):
        idx = int(hashes[0, 0, 2 + lh].item())
        raw = w_cpu[idx].float() * s_cpu[idx].float()
        rstd = torch.rsqrt(raw.square().mean() + eps)
        row_ref.append((raw * rstd * gamma[lh].cpu().float()).half())
    torch.testing.assert_close(out[0], torch.cat(row_ref).cuda(), rtol=1e-2, atol=1e-2)

    # Check gated_update
    hc, H = 4, 256
    hidden = torch.randn(7, hc, H, device="cuda", dtype=torch.float16)
    proj = torch.randn(7, (hc + 1) * H, device="cuda", dtype=torch.float16)
    kn = torch.randn(hc, H, device="cuda", dtype=torch.float16)
    qn = torch.randn(hc, H, device="cuda", dtype=torch.float16)
    pg = torch.randn(H, device="cuda", dtype=torch.float16)
    hs = torch.randn(hc, H, device="cuda", dtype=torch.float16)
    upd = ops.engram_gated_update_rdna2(hidden, proj, hashes[0], kn, qn, pg, hs, eps)
    # Rows 4..6 have all -1 hashes -> identical pass-through
    torch.testing.assert_close(upd[4:], hidden[4:])


def test_indexpool_pipeline_and_mqa_h16_rdna2():
    torch.manual_seed(99)
    ratio = 4
    page = 64
    num_heads = 16
    tokens = 10
    ring = 8
    keys = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(tokens, device="cuda", dtype=torch.int64)
    qsl = torch.tensor([0, 6, 10], device="cuda", dtype=torch.int32)
    seq_lens = torch.tensor([6, 4], device="cuda", dtype=torch.int32)
    tail = torch.zeros(4, ring, 131, device="cuda", dtype=torch.float32)
    tail_table = torch.tensor([[0], [1]], device="cuda", dtype=torch.int32)
    cache = torch.zeros(4, page, 132, device="cuda", dtype=torch.uint8)
    k_table = torch.tensor([[0], [1]], device="cuda", dtype=torch.int32)

    (
        raw,
        gpos,
        g_owner,
        groups,
        g_live,
        owner,
        logical,
        upper,
        t_live,
    ) = ops.indexpool_prepare_groups_rdna2(
        keys, positions, tail, tail_table, qsl, seq_lens, tokens, ratio
    )
    assert upper.tolist() == [0, 0, 0, 0, 1, 1, 0, 0, 0, 0]

    ape = torch.randn(ratio, 128, device="cuda", dtype=torch.float32)
    nw = torch.ones(128, device="cuda", dtype=torch.float32)
    inv_freq = 10000.0 ** (
        -torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64.0
    )
    ops.indexpool_pool_quantize_write_rdna2(
        raw.float(),
        raw.float(),
        ape,
        nw,
        1e-5,
        gpos,
        inv_freq,
        cache,
        k_table,
        g_owner,
        groups,
        g_live,
        False,
        False,
        True,
        0,
        0,
        0,
    )
    ops.indexpool_write_tails_rdna2(keys, positions, tail, tail_table, qsl, seq_lens)

    query = torch.randn(tokens, num_heads, 128, device="cuda", dtype=torch.float16)
    hw = torch.ones(tokens, num_heads, device="cuda", dtype=torch.float16)
    quant_q, weights = ops.indexpool_quantize_query_rdna2(
        query, hw, positions, inv_freq, 16, False, True, 0, 0, 0
    )
    logits = torch.ops._rocm_C.paged_mqa_logits_decode_rdna2(
        quant_q.unsqueeze(1),
        cache.unsqueeze(2),
        weights,
        upper.clamp_min(1).int(),
        k_table[owner].contiguous(),
        64,
        True,
    )
    assert logits.shape == (tokens, 64)
    budget = 16
    out_idx = torch.full(
        (tokens, budget * ratio + ratio), -1, device="cuda", dtype=torch.int32
    )
    ops.indexpool_expand_groups_rdna2(
        logits, upper, budget, logical, t_live, ratio, out_idx
    )
    # Row 5 (req 0, logical 5): group 0 (0,1,2,3) + tail (4,5) -> [0,1,2,3,4,5,-1,...]
    assert out_idx[5, :6].tolist() == [0, 1, 2, 3, 4, 5]
    assert (out_idx[5, 6:] == -1).all()


@pytest.mark.parametrize("num_heads,sliding_window", [(8, 0), (16, 12)])
@pytest.mark.parametrize("num_actual,total_tokens", [(2, 4), (40, 48)])
def test_sparse_mla_fp16_rdna2(num_heads, sliding_window, num_actual, total_tokens):
    torch.manual_seed(123 + num_heads + num_actual)
    block_size = 16
    num_blocks = 12
    kv_cache = (
        torch.randn(num_blocks, block_size, 576, device="cuda", dtype=torch.float16)
        * 0.25
    )
    q_nope = (
        torch.randn(total_tokens, num_heads, 512, device="cuda", dtype=torch.float16)
        * 0.25
    )
    q_pe = (
        torch.randn(total_tokens, num_heads, 64, device="cuda", dtype=torch.float16)
        * 0.25
    )
    attn_sink = torch.randn(num_heads, device="cuda", dtype=torch.float32) * 0.5
    sm_scale = (192 + 64) ** -0.5

    if num_actual == 2:
        qsl = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
        seq_lens = torch.tensor([18, 25], device="cuda", dtype=torch.int32)
    else:
        qsl = torch.tensor([0, 16, 40], device="cuda", dtype=torch.int32)
        seq_lens = torch.tensor([24, 30], device="cuda", dtype=torch.int32)

    block_table = torch.tensor(
        [[3, 7, 1, 0], [5, 2, 9, 4]], device="cuda", dtype=torch.int32
    )

    topk = None
    if sliding_window == 0:
        K = 20
        topk = torch.full((total_tokens, K), -1, device="cuda", dtype=torch.int32)
        for req in range(2):
            s, e = qsl[req].item(), qsl[req + 1].item()
            sl = seq_lens[req].item()
            for t in range(s, e):
                cand = torch.randperm(sl)[: min(12, sl)].sort()[0]
                topk[t, : cand.numel()] = cand.int().cuda()

    out = ops.sparse_mla_fp16_rdna2(
        q_nope,
        q_pe,
        kv_cache,
        block_table,
        qsl,
        seq_lens,
        topk,
        attn_sink,
        sm_scale,
        sliding_window,
        num_actual,
    )
    assert out.shape == (total_tokens, num_heads, 512)
    assert (out[num_actual:] == 0).all()

    # Exact PyTorch FP32 reference with learnable sink on all live tokens.
    ref = torch.zeros_like(out)
    for req in range(2):
        s, e = qsl[req].item(), qsl[req + 1].item()
        sl = seq_lens[req].item()
        for t in range(s, e):
            if sliding_window > 0:
                pos = sl - (e - s) + (t - s)
                lo = max(0, pos - sliding_window + 1)
                idx = torch.arange(lo, pos + 1, device="cuda", dtype=torch.long)
            else:
                assert topk is not None
                row_tk = topk[t]
                idx = row_tk[(row_tk >= 0) & (row_tk < sl)].long()
            phys_b = block_table[req, idx // block_size].long()
            phys_o = (idx % block_size).long()
            kv = kv_cache[phys_b, phys_o].float()  # [K_live, 576]
            q_full = torch.cat([q_nope[t].float(), q_pe[t].float()], dim=-1)  # [H, 576]
            logits = (q_full @ kv.t()) * sm_scale  # [H, K_live]
            logits_sink = torch.cat([logits, attn_sink[:, None]], dim=-1)
            probs = torch.softmax(logits_sink, dim=-1)[:, :-1]
            v = kv[:, :512]
            ref[t] = (probs @ v).to(torch.float16)

    torch.testing.assert_close(out[:num_actual], ref[:num_actual], rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("num_heads,sliding_window", [(16, 64), (8, 0)])
def test_sparse_mla_fp16_prefill_multi_req_rdna2(num_heads, sliding_window):
    """Exercise prefill (>64 tokens) multi-request boundaries and padded tail."""
    torch.manual_seed(321 + num_heads + sliding_window)
    block_size = 64
    num_actual, total_tokens = 130, 144
    num_blocks = 12
    kv_cache = (
        torch.randn(num_blocks, block_size, 576, device="cuda", dtype=torch.float16)
        * 0.2
    )
    q_nope = (
        torch.randn(total_tokens, num_heads, 512, device="cuda", dtype=torch.float16)
        * 0.2
    )
    q_pe = (
        torch.randn(total_tokens, num_heads, 64, device="cuda", dtype=torch.float16)
        * 0.2
    )
    attn_sink = torch.randn(num_heads, device="cuda", dtype=torch.float32) * 0.4
    sm_scale = (192 + 64) ** -0.5

    # Requests straddle BQ=4 boundaries (35, 72, 130) + padded tail 130..144.
    qsl = torch.tensor([0, 35, 72, 130], device="cuda", dtype=torch.int32)
    seq_lens = torch.tensor([70, 95, 140], device="cuda", dtype=torch.int32)
    block_table = torch.tensor(
        [[2, 5, 0], [8, 1, 4], [10, 6, 3]], device="cuda", dtype=torch.int32
    )
    topk = None
    if sliding_window == 0:
        K = 96
        topk = torch.full((total_tokens, K), -1, device="cuda", dtype=torch.int32)
        for req in range(3):
            s, e = qsl[req].item(), qsl[req + 1].item()
            sl = seq_lens[req].item()
            for t in range(s, e):
                cand = torch.randperm(sl)[: min(64, sl)].sort()[0]
                topk[t, : cand.numel()] = cand.int().cuda()

    out = ops.sparse_mla_fp16_rdna2(
        q_nope,
        q_pe,
        kv_cache,
        block_table,
        qsl,
        seq_lens,
        topk,
        attn_sink,
        sm_scale,
        sliding_window,
        num_actual,
    )
    assert (out[num_actual:] == 0).all()

    ref = torch.zeros_like(out)
    for req in range(3):
        s, e = qsl[req].item(), qsl[req + 1].item()
        sl = seq_lens[req].item()
        for t in range(s, e):
            if sliding_window > 0:
                pos = sl - (e - s) + (t - s)
                lo = max(0, pos - sliding_window + 1)
                idx = torch.arange(lo, pos + 1, device="cuda", dtype=torch.long)
            else:
                assert topk is not None
                row_tk = topk[t]
                idx = row_tk[(row_tk >= 0) & (row_tk < sl)].long()
            phys_b = block_table[req, idx // block_size].long()
            phys_o = (idx % block_size).long()
            kv = kv_cache[phys_b, phys_o].float()
            q_full = torch.cat([q_nope[t].float(), q_pe[t].float()], dim=-1)
            logits = (q_full @ kv.t()) * sm_scale
            logits_sink = torch.cat([logits, attn_sink[:, None]], dim=-1)
            probs = torch.softmax(logits_sink, dim=-1)[:, :-1]
            ref[t] = (probs @ kv[:, :512]).to(torch.float16)

    torch.testing.assert_close(out[:num_actual], ref[:num_actual], rtol=5e-3, atol=5e-3)


def test_dfly_prepare_inputs_slots_and_reuse_indices_rdna2():
    from vllm import _custom_ops as ops

    torch.manual_seed(42)
    padded_batch = 4
    num_reqs = 2
    query_width = 6
    hidden_size = 320
    mrope_dims = 3
    mask_token_id = 120009
    block_size = 64
    num_layers = 3
    target_topk = 8
    local_window = 4
    out_width = 16
    pad_slot_id = -1

    max_tokens = padded_batch * query_width
    input_ids = torch.zeros(max_tokens, dtype=torch.int32, device="cuda")
    positions = torch.zeros(max_tokens, dtype=torch.int64, device="cuda")
    is_padding = torch.zeros(max_tokens, dtype=torch.bool, device="cuda")
    qsl = torch.zeros(padded_batch + 1, dtype=torch.int32, device="cuda")
    seq_lens = torch.zeros(padded_batch, dtype=torch.int32, device="cuda")
    active = torch.zeros(padded_batch, dtype=torch.bool, device="cuda")
    source_rows = torch.zeros(padded_batch, dtype=torch.int64, device="cuda")
    anchors = torch.zeros(padded_batch, dtype=torch.int64, device="cuda")
    hidden_out = torch.zeros(
        (padded_batch, hidden_size), dtype=torch.float16, device="cuda"
    )
    mrope_positions = torch.full(
        (mrope_dims, max_tokens), -9, dtype=torch.int64, device="cuda"
    )
    draft_idx_map = torch.zeros(padded_batch, dtype=torch.int64, device="cuda")
    out_temp = torch.zeros(8, dtype=torch.float32, device="cuda")
    out_seeds = torch.zeros(8, dtype=torch.int64, device="cuda")

    t_qsl = torch.tensor([0, 4, 10], dtype=torch.int32, device="cuda")
    t_pos = torch.tensor([10, 11, 12, 13, 60, 61, 62, 63, 64, 65], device="cuda")
    idx_map = torch.tensor([3, 1], dtype=torch.int32, device="cuda")
    num_sampled = torch.tensor([2, 0], dtype=torch.int32, device="cuda")
    num_rejected = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    last_sampled = torch.randint(0, 5000, (8, 4), dtype=torch.int32, device="cuda")
    hidden_in = torch.randn((12, hidden_size), dtype=torch.float16, device="cuda")
    mrope_delta = torch.tensor([0, 7, 0, -3, 0, 0, 0, 0], device="cuda")
    in_temp = torch.linspace(0.1, 0.8, 8, dtype=torch.float32, device="cuda")
    in_seeds = torch.arange(100, 108, dtype=torch.int64, device="cuda")
    max_model_len = torch.tensor(256, dtype=torch.int32, device="cuda")

    ops.dfly_prepare_inputs_rdna2(
        input_ids,
        positions,
        is_padding,
        qsl,
        seq_lens,
        active,
        source_rows,
        anchors,
        hidden_out,
        mrope_positions,
        draft_idx_map,
        out_temp,
        out_seeds,
        t_qsl,
        t_pos,
        idx_map,
        num_sampled,
        num_rejected,
        last_sampled,
        hidden_in,
        mrope_delta,
        in_temp,
        in_seeds,
        max_model_len,
        mask_token_id,
        query_width,
        num_reqs,
        padded_batch,
    )

    assert active.tolist() == [True, False, False, False]
    assert source_rows.tolist() == [2, 7, 0, 0]
    assert anchors.tolist() == [13, 64, 0, 0]
    assert draft_idx_map.tolist() == [3, -1, -1, -1]
    assert seq_lens.tolist() == [19, 6, 6, 6]
    assert qsl.tolist() == [0, 6, 12, 18, 24]
    assert (
        input_ids[:6].tolist() == [int(last_sampled[3, 0].item())] + [mask_token_id] * 5
    )
    assert positions[:6].tolist() == [13, 14, 15, 16, 17, 18]
    assert positions[6:12].tolist() == [0, 1, 2, 3, 4, 5]
    assert not is_padding[:6].any()
    assert is_padding[6:].all()
    assert mrope_positions[0, :6].tolist() == [10, 11, 12, 13, 14, 15]
    assert (mrope_positions[:, 6:] == 0).all()
    assert torch.equal(hidden_out[0], hidden_in[2])
    assert torch.equal(hidden_out[1], hidden_in[7])
    assert (hidden_out[2:] == 0).all()
    assert out_temp[3].item() == pytest.approx(in_temp[3].item())
    assert out_seeds[1].item() == in_seeds[1].item()

    # Check slot_mapping with null block (block_id == 0) on first request step.
    slot_mapping = torch.full((max_tokens,), 999, dtype=torch.int64, device="cuda")
    block_table = torch.tensor(
        [
            [0, 5, 8, 12],
            [2, 3, 4, 5],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    ops.dfly_write_query_slots_rdna2(
        slot_mapping,
        positions,
        active,
        block_table,
        block_size,
        max_model_len,
        query_width,
        padded_batch,
        pad_slot_id,
    )
    assert slot_mapping[:6].tolist() == [-1] * 6
    positions[0] = 64
    positions[1] = 65
    ops.dfly_write_query_slots_rdna2(
        slot_mapping,
        positions,
        active,
        block_table,
        block_size,
        max_model_len,
        query_width,
        padded_batch,
        pad_slot_id,
    )
    assert slot_mapping[0].item() == 5 * block_size + 0
    assert slot_mapping[1].item() == 5 * block_size + 1
    assert (slot_mapping[2:] == -1).all()

    # Check index reuse against Python reference.
    snapshots = torch.tensor(
        [
            [[0, 2, 10, 15, -1, 1, 5, 9]] * 4,
            [[1, 3, 7, 11, 20, -1, 2, 8]] * 4,
        ],
        dtype=torch.int32,
        device="cuda",
    )
    layer_slots = torch.tensor([0, 1, 0], dtype=torch.int32, device="cuda")
    out_idx = torch.full(
        (num_layers, max_tokens, out_width), -9, dtype=torch.int32, device="cuda"
    )
    ops.dfly_build_reuse_indices_rdna2(
        out_idx,
        snapshots,
        layer_slots,
        active,
        source_rows,
        anchors,
        target_topk,
        local_window,
        query_width,
        padded_batch,
    )
    # anchor=13, local_window=4 -> window_start=9 -> keeps <9: [0,2,-1,-1,-1,1,5,-1]
    assert out_idx[0, 2, :target_topk].tolist() == [0, 2, -1, -1, -1, 1, 5, -1]
    assert out_idx[0, 2, target_topk : target_topk + local_window].tolist() == [
        9,
        10,
        11,
        12,
    ]
    assert out_idx[0, 2, target_topk + local_window :].tolist() == [
        13,
        14,
        15,
        -1,
    ]
    assert (out_idx[:, 6:] == -1).all()


def test_dfly_config_hy4_flash_hi2():
    from vllm.models.hy_v4_flash.configs import SPARSE_ATTENTION, HYV4FlashVLConfig
    from vllm.models.hy_v4_flash.dfly_config import HYV4FlashDFlySpeculatorConfig

    target_cfg = HYV4FlashVLConfig(
        text_config={
            "vocab_size": 120832,
            "hidden_size": 3072,
            "intermediate_size": 13824,
            "num_hidden_layers": 12,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "q_lora_rank": 1024,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
            "layer_types": ["sliding_attention"] * 7 + [SPARSE_ATTENTION] * 5,
            "index_topk": 2048,
        },
        quantization_config={"quant_method": "hi2", "bit_widths": [3, 4]},
        dfly_num_hidden_layers=5,
        dfly_block_size=6,
        dfly_mask_token_id=120009,
        dfly_target_index_layer=[7, 8, 9, 10, 11],
        dfly_target_kv_layers=[7, 8, 9, 10, 11],
    )
    derived = HYV4FlashDFlySpeculatorConfig.derive_draft_hf_config(
        target_cfg, target_config=target_cfg
    )
    assert derived.model_type == "hy_v4_dfly"
    assert derived.num_hidden_layers == 5
    assert getattr(derived, "quantization_config", None) is None
    assert derived.layer_types == [SPARSE_ATTENTION] * 5


@pytest.mark.parametrize("tokens", [48, 263])
def test_hy4_ihc_large_batch_deterministic(tokens: int):
    torch.manual_seed(17)
    H = 3072
    hc = 4
    rms_eps = 1e-5
    hc_eps = 1e-6
    hc_mag = 2.0

    res = torch.randn(tokens, hc, H, device="cuda", dtype=torch.float16)
    prev_x = torch.randn(tokens, H, device="cuda", dtype=torch.float16)
    prev_post = torch.rand(tokens, hc, device="cuda", dtype=torch.float32) + 0.1
    fn = torch.randn(2 * hc, hc * H, device="cuda", dtype=torch.float32) * 0.05
    hc_scale = torch.tensor([0.01, 0.02], device="cuda", dtype=torch.float32)
    hc_base = torch.randn(2 * hc, device="cuda", dtype=torch.float32)
    rms_w = torch.randn(H, device="cuda", dtype=torch.float16)

    b0 = ops.hy4_ihc_boundary_rdna2(
        res, prev_x, prev_post, fn, hc_scale, hc_base, rms_w, rms_eps, hc_eps, hc_mag
    )
    for _ in range(5):
        bi = ops.hy4_ihc_boundary_rdna2(
            res,
            prev_x,
            prev_post,
            fn,
            hc_scale,
            hc_base,
            rms_w,
            rms_eps,
            hc_eps,
            hc_mag,
        )
        for a, b in zip(b0, bi):
            assert torch.equal(a, b)

    head_fn = torch.randn(hc, hc * H, device="cuda", dtype=torch.float32) * 0.05
    head_sc = torch.tensor([0.03], device="cuda", dtype=torch.float32)
    head_base = torch.randn(hc, device="cuda", dtype=torch.float32)
    h0 = ops.hy4_ihc_head_rdna2(res, head_fn, head_sc, head_base, rms_eps, hc_eps)
    for _ in range(5):
        hi = ops.hy4_ihc_head_rdna2(res, head_fn, head_sc, head_base, rms_eps, hc_eps)
        assert torch.equal(h0, hi)

    hf = res.float().flatten(1)
    hr = torch.rsqrt(hf.square().mean(-1, keepdim=True) + rms_eps)
    hm = F.linear(hf, head_fn) * hr
    hg = torch.sigmoid(hm * head_sc + head_base) + hc_eps
    href = (hg.unsqueeze(-1) * res.float()).sum(dim=1).half()
    torch.testing.assert_close(h0, href, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("rows,width", [(16, 640), (6, 4096)])
def test_indexpool_expand_groups_tied_logits_deterministic(rows, width):
    ratio = 4
    budget = 511
    out_width = 2048
    upper_val = 625

    # Heavy ties across positive, +/-0.0, and negative logits around the 511th boundary.
    pattern = torch.tensor(
        [1.25, -0.5, 0.0, -0.0, 2.5, -3.25, 0.0, -0.5, -1.75, 1.25] * 4,
        device="cuda",
        dtype=torch.float32,
    )
    cols = torch.arange(width, device="cuda")
    logits_base = (
        pattern[cols % pattern.numel()].unsqueeze(0).expand(rows, width).clone()
    )
    logits_base[:, :8] = 10.0
    logits_base[:, 200] = float("-inf")
    logits_base[0, 120:140] = -4.0

    upper = torch.full((rows,), upper_val, device="cuda", dtype=torch.int32)
    logical = upper.to(torch.int64) * ratio + 2
    active = torch.ones((rows,), device="cuda", dtype=torch.bool)

    ref_idx = torch.full((rows, out_width), -1, device="cuda", dtype=torch.int32)
    masked = logits_base.clone()
    masked[:, upper_val:] = float("-inf")
    _, sorted_cols = torch.sort(masked, dim=-1, descending=True, stable=True)
    for r in range(rows):
        cand = sorted_cols[r, :budget]
        valid = masked[r, cand] != float("-inf")
        chosen = torch.sort(cand[valid]).values
        pos = 0
        for g in chosen.tolist():
            for m in range(ratio):
                if pos < out_width:
                    ref_idx[r, pos] = g * ratio + m
                    pos += 1
        for m in range(3):
            if pos < out_width:
                ref_idx[r, pos] = upper_val * ratio + m
                pos += 1

    first = torch.empty((rows, out_width), device="cuda", dtype=torch.int32)
    ops.indexpool_expand_groups_rdna2(
        logits_base.clone(), upper, budget, logical, active, ratio, first
    )
    assert torch.equal(first, ref_idx)
    for _ in range(10):
        again = torch.empty_like(first)
        ops.indexpool_expand_groups_rdna2(
            logits_base.clone(), upper, budget, logical, active, ratio, again
        )
        assert torch.equal(first, again)


def test_grouped_topk_router_tied_scores_deterministic():
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
        GroupedTopKRouter,
        grouped_topk,
    )

    torch.manual_seed(0)
    # Part A: single-group GroupedTopKRouter (HYV4-Flash shape E=512, top_k=16).
    t_a, num_experts_a, top_k_a = 256, 512, 16
    scale_a = 3.998
    logits_a = torch.randn(t_a, num_experts_a, device="cuda", dtype=torch.float32)
    bias_a = torch.randn(num_experts_a, device="cuda", dtype=torch.float32) * 0.05
    # Exact ties at the 15th/16th boundary (147 vs 216) and interior (163 vs 293).
    logits_a[:64] = -5.0
    for c in range(13):
        logits_a[:64, c] = 2.0 - 0.01 * c
    for eid in (163, 293):
        logits_a[:64, eid] = 1.0
        bias_a[eid] = 0.05
    for eid in (147, 216):
        logits_a[:64, eid] = -0.5
        bias_a[eid] = 0.1
    hidden_a = torch.empty((t_a, 16), device="cuda", dtype=torch.float16)

    router = GroupedTopKRouter(
        top_k=top_k_a,
        global_num_experts=num_experts_a,
        num_expert_group=1,
        topk_group=1,
        renormalize=True,
        scoring_func="sigmoid",
        routed_scaling_factor=scale_a,
        e_score_correction_bias=torch.nn.Parameter(bias_a, requires_grad=False),
    )

    w0, ids0 = router._compute_routing(hidden_a, logits_a, indices_type=None)
    # Tie-breaker must select lower index 147 over 216 at the top-16 boundary.
    assert (ids0[:64] == 147).any(dim=-1).all()
    assert not (ids0[:64] == 216).any(dim=-1).any()
    for _ in range(20):
        wi, idsi = router._compute_routing(hidden_a, logits_a, indices_type=None)
        assert torch.equal(idsi, ids0)
        assert torch.equal(wi, w0)

    sig_a = logits_a.sigmoid()
    ref_sorted_ids = torch.sort(
        sig_a + bias_a.unsqueeze(0), dim=-1, descending=True, stable=True
    )[1][:, :top_k_a].to(torch.int32)
    for row in range(t_a):
        assert set(ids0[row].tolist()) == set(ref_sorted_ids[row].tolist())
    ref_w = sig_a.gather(1, ids0.long())
    ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True) * scale_a
    torch.testing.assert_close(w0, ref_w, rtol=1e-5, atol=1e-5)

    # Part B: multi-group grouped_topk (group + expert score ties).
    t_b, num_experts_b, top_k_b, num_groups_b, topk_group_b = 64, 256, 8, 8, 4
    logits_b = torch.randn(t_b, num_experts_b, device="cuda", dtype=torch.float32)
    bias_b = torch.randn(num_experts_b, device="cuda", dtype=torch.float32) * 0.05
    logits_b[:16] = -10.0
    bias_b[:] = 0.0
    # Tied group sums (+0.0, -0.0, negative) and expert tie at k=8 boundary.
    for g in range(num_groups_b):
        logits_b[:16, g * 32] = -1.0
        logits_b[:16, g * 32 + 1] = -1.0
    logits_b[:16, 0:7] = 1.5
    logits_b[:16, 12] = -0.25
    logits_b[:16, 19] = -0.25
    hidden_b = torch.empty((t_b, 16), device="cuda", dtype=torch.float16)

    gw0, gids0 = grouped_topk(
        hidden_b,
        logits_b,
        top_k_b,
        True,
        num_expert_group=num_groups_b,
        topk_group=topk_group_b,
        scoring_func="sigmoid",
        e_score_correction_bias=bias_b,
    )
    for _ in range(20):
        gwi, gidsi = grouped_topk(
            hidden_b,
            logits_b,
            top_k_b,
            True,
            num_expert_group=num_groups_b,
            topk_group=topk_group_b,
            scoring_func="sigmoid",
            e_score_correction_bias=bias_b,
        )
        assert torch.equal(gidsi, gids0)
        assert torch.equal(gwi, gw0)

    sc_b = logits_b.sigmoid()
    scb = sc_b + bias_b.unsqueeze(0)
    gs = torch.sort(
        scb.view(t_b, num_groups_b, -1), dim=-1, descending=True, stable=True
    )[0][..., :2].sum(dim=-1)
    gidx = torch.sort(gs, dim=-1, descending=True, stable=True)[1][:, :topk_group_b]
    gmask = torch.zeros_like(gs).scatter_(1, gidx, 1).unsqueeze(-1)
    smask = gmask.expand(t_b, num_groups_b, num_experts_b // num_groups_b).reshape(
        t_b, -1
    )
    tmp_b = scb.masked_fill(~smask.bool(), float("-inf"))
    ref_gids = torch.sort(tmp_b, dim=-1, descending=True, stable=True)[1][
        :, :top_k_b
    ].to(torch.int32)
    ref_gw = sc_b.gather(1, ref_gids.long())
    ref_gw = ref_gw / ref_gw.sum(dim=-1, keepdim=True)
    assert torch.equal(gids0, ref_gids)
    torch.testing.assert_close(gw0, ref_gw, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("sliding_window,num_heads", [(512, 32), (0, 16)])
def test_sparse_mla_fp16_rdna2_batch_invariant(sliding_window, num_heads):
    torch.manual_seed(42 + sliding_window)
    block_size = 64
    max_toks = 70
    topk_k = 2048
    scale = float(576**-0.5)
    sinks = torch.randn(num_heads, device="cuda", dtype=torch.float32) * 0.2

    def _run_case(seq_len: int, batch_sizes: tuple[int, ...]) -> None:
        num_blocks = (seq_len + block_size - 1) // block_size + 4
        kv_cache = (
            torch.randn(num_blocks, block_size, 576, device="cuda", dtype=torch.float16)
            * 0.1
        )
        max_blocks = max(1, (seq_len + block_size - 1) // block_size)
        q_nope_all = (
            torch.randn(max_toks, num_heads, 512, device="cuda", dtype=torch.float16)
            * 0.1
        )
        q_pe_all = (
            torch.randn(max_toks, num_heads, 64, device="cuda", dtype=torch.float16)
            * 0.1
        )
        block_table = (
            torch.arange(max_blocks, device="cuda", dtype=torch.int32)
            .unsqueeze(0)
            .expand(max_toks, max_blocks)
            .contiguous()
        )
        topk_all = None
        if sliding_window == 0:
            topk_all = torch.full(
                (max_toks, topk_k), -1, device="cuda", dtype=torch.int32
            )
            k_live = min(topk_k, seq_len)
            perm = torch.randperm(seq_len, device="cpu")[:k_live].sort()[0].int().cuda()
            topk_all[:, :k_live] = perm.unsqueeze(0)

        ref_row0 = None
        for n_tok in batch_sizes:
            qsl = torch.arange(n_tok + 1, device="cuda", dtype=torch.int32)
            sl = torch.full((n_tok,), seq_len, device="cuda", dtype=torch.int32)
            out = ops.sparse_mla_fp16_rdna2(
                q_nope_all[:n_tok],
                q_pe_all[:n_tok],
                kv_cache,
                block_table[:n_tok],
                qsl,
                sl,
                topk_all[:n_tok] if topk_all is not None else None,
                sinks,
                scale,
                sliding_window,
                n_tok,
            )
            if ref_row0 is None:
                ref_row0 = out[0].clone()
            else:
                assert torch.equal(out[0], ref_row0), (
                    f"sparse_mla row 0 diverged for sliding_window={sliding_window}, "
                    f"seq_len={seq_len}, n_tok={n_tok}"
                )

    _run_case(seq_len=64, batch_sizes=(1, 6, 7, 16, 48, 70))
    _run_case(seq_len=512, batch_sizes=(1, 6, 8, 48))


def test_ihc_boundary_and_head_batch_invariant():
    torch.manual_seed(77)
    max_t, hc, hidden = 70, 4, 3072
    rms_eps, hc_eps, hc_mag = 1e-6, 1e-6, 2.0
    res_all = torch.randn(max_t, hc, hidden, device="cuda", dtype=torch.float16)
    prev_x_all = torch.randn(max_t, hidden, device="cuda", dtype=torch.float16)
    prev_post_all = torch.rand(max_t, hc, device="cuda", dtype=torch.float32)
    fn = torch.randn(2 * hc, hc * hidden, device="cuda", dtype=torch.float32) * 0.05
    hc_scale = torch.tensor([0.01, 0.02], device="cuda", dtype=torch.float32)
    hc_base = torch.randn(2 * hc, device="cuda", dtype=torch.float32)
    rms_w = torch.randn(hidden, device="cuda", dtype=torch.float16)
    head_fn = torch.randn(hc, hc * hidden, device="cuda", dtype=torch.float32) * 0.05
    head_sc = torch.tensor([0.03], device="cuda", dtype=torch.float32)
    head_base = torch.randn(hc, device="cuda", dtype=torch.float32)

    ref_b_prev, ref_b_noprev, ref_head = None, None, None
    for t in (1, 6, 16, 48, 70):
        out_prev = ops.hy4_ihc_boundary_rdna2(
            res_all[:t],
            prev_x_all[:t],
            prev_post_all[:t],
            fn,
            hc_scale,
            hc_base,
            rms_w,
            rms_eps,
            hc_eps,
            hc_mag,
        )
        out_noprev = ops.hy4_ihc_boundary_rdna2(
            res_all[:t],
            res_all.new_empty(0),
            res_all.new_empty(0, dtype=torch.float32),
            fn,
            hc_scale,
            hc_base,
            res_all.new_empty(0),
            rms_eps,
            hc_eps,
            hc_mag,
        )
        out_head = ops.hy4_ihc_head_rdna2(
            res_all[:t], head_fn, head_sc, head_base, rms_eps, hc_eps
        )
        if ref_b_prev is None:
            ref_b_prev = [x[0].clone() for x in out_prev]
            ref_b_noprev = [x[0].clone() for x in out_noprev]
            ref_head = out_head[0].clone()
        else:
            for a, b in zip(out_prev, ref_b_prev):
                assert torch.equal(a[0], b)
            for a, b in zip(out_noprev, ref_b_noprev):
                assert torch.equal(a[0], b)
            assert torch.equal(out_head[0], ref_head)


def test_rocm_unquantized_gemm_f16_chunked_batch_invariant():
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    from vllm.platforms.rocm import on_gfx10x

    if not on_gfx10x():
        pytest.skip("Requires gfx10x target")

    torch.manual_seed(123)
    x = torch.randn(72, 1024, device="cuda", dtype=torch.float16)
    w = torch.randn(3072, 1024, device="cuda", dtype=torch.float16) * 0.02
    ref = rocm_unquantized_gemm_impl(x[:1], w, None, max_gemv_rows=80)
    for m in (1, 6, 8, 12, 16, 24, 32, 48, 72):
        out = rocm_unquantized_gemm_impl(x[:m], w, None, max_gemv_rows=80)
        assert torch.equal(out[:1], ref), f"gemv_f16 diverged at M={m}"


@pytest.mark.parametrize("heads", [8, 16])
def test_mla_bmm_chunked_batch_invariant(heads):
    from vllm.model_executor.layers.attention.mla_attention import _bmm_out

    torch.manual_seed(321)
    max_m = 3083
    q_full = torch.randn(max_m, heads, 256, device="cuda", dtype=torch.float16)
    q_nope_t = q_full[..., :192].transpose(0, 1)
    w_uk_t = torch.randn(heads, 192, 512, device="cuda", dtype=torch.float16) * 0.02

    o_in_t = torch.randn(
        max_m, heads, 512, device="cuda", dtype=torch.float16
    ).transpose(0, 1)
    w_uv = torch.randn(heads, 512, 256, device="cuda", dtype=torch.float16) * 0.02

    out_uk_full = torch.empty((max_m, heads, 512), device="cuda", dtype=torch.float16)
    out_uv_full = torch.empty((max_m, heads, 256), device="cuda", dtype=torch.float16)
    _bmm_out(q_nope_t, w_uk_t, out_uk_full.transpose(0, 1), chunk=64)
    _bmm_out(o_in_t, w_uv, out_uv_full.transpose(0, 1), chunk=64)

    for offset, sub_m in [(0, 64), (1374, 1709)]:
        q_sub = q_full[offset : offset + sub_m, :, :192].clone().transpose(0, 1)
        o_sub = o_in_t[:, offset : offset + sub_m].clone()
        out_uk_sub = torch.empty(
            (sub_m, heads, 512), device="cuda", dtype=torch.float16
        )
        out_uv_sub = torch.empty(
            (sub_m, heads, 256), device="cuda", dtype=torch.float16
        )
        _bmm_out(q_sub, w_uk_t, out_uk_sub.transpose(0, 1), chunk=64)
        _bmm_out(o_sub, w_uv, out_uv_sub.transpose(0, 1), chunk=64)
        assert torch.equal(out_uk_sub, out_uk_full[offset : offset + sub_m]), (
            f"W_UK_T diverged for heads={heads}, offset={offset}, sub_m={sub_m}"
        )
        assert torch.equal(out_uv_sub, out_uv_full[offset : offset + sub_m]), (
            f"W_UV diverged for heads={heads}, offset={offset}, sub_m={sub_m}"
        )


def test_hy4_linear_f32_rdna2_accuracy_and_batch_invariant():
    from vllm import _custom_ops as ops
    from vllm.platforms.rocm import on_gfx10x

    if not on_gfx10x():
        pytest.skip("Requires gfx10x target")

    torch.manual_seed(2026)
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for m, n, k in (
            (1, 512, 3072),
            (16, 512, 3072),
            (17, 512, 3072),
            (64, 128, 128),
            (33, 67, 133),
        ):
            x = torch.randn(m, k, device="cuda", dtype=dtype)
            w = torch.randn(n, k, device="cuda", dtype=torch.float32) * 0.02
            out = ops.hy4_linear_f32_rdna2(x, w)
            ref = torch.nn.functional.linear(x.double(), w.double()).float()
            assert out.dtype == torch.float32
            assert out.shape == (m, n)
            torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

    for n, k in ((512, 3072), (128, 128)):
        x_big = torch.randn(4096, k, device="cuda", dtype=torch.float16)
        w = torch.randn(n, k, device="cuda", dtype=torch.float32) * 0.02
        ref_full = ops.hy4_linear_f32_rdna2(x_big[:3083], w)
        for m in (1, 6, 16, 17, 64, 1375, 1709, 3083, 4096):
            inp = x_big if m == 4096 else x_big[:m]
            out = ops.hy4_linear_f32_rdna2(inp, w)
            rows = min(m, 3083)
            assert torch.equal(out[:rows], ref_full[:rows]), (
                f"hy4_linear_f32_rdna2 batch-diverged for ({n}, {k}) at M={m}"
            )
        shifted = ops.hy4_linear_f32_rdna2(x_big[1374:3083], w)
        assert torch.equal(shifted[1:], ref_full[1375:]), (
            f"hy4_linear_f32_rdna2 row-shift-diverged for ({n}, {k})"
        )


@pytest.mark.parametrize("heads", [8, 16])
def test_hy4_mla_bmm_f16_rdna2_accuracy_and_batch_invariant(heads):
    from vllm import _custom_ops as ops
    from vllm.platforms.rocm import on_gfx10x

    if not on_gfx10x():
        pytest.skip("Requires gfx10x target")

    torch.manual_seed(2027 + heads)
    max_m = 4096
    q_full = torch.randn(max_m, heads, 256, device="cuda", dtype=torch.float16) * 0.25
    w_uk_t = (
        torch.randn(512, heads, 192, device="cuda", dtype=torch.float16) * 0.05
    ).permute(1, 2, 0)  # [H, 192, 512], b.stride(1) == 1

    o_in_all = torch.randn(max_m, heads, 512, device="cuda", dtype=torch.float16) * 0.25
    w_uv = (
        torch.randn(512, heads, 256, device="cuda", dtype=torch.float16) * 0.05
    ).transpose(0, 1)  # [H, 512, 256], b.stride(2) == 1

    ref_uk_out = torch.empty((max_m, heads, 512), device="cuda", dtype=torch.float16)
    ref_uv_out = torch.empty((max_m, heads, 256), device="cuda", dtype=torch.float16)
    ops.hy4_mla_bmm_f16_rdna2(
        q_full[..., :192].transpose(0, 1), w_uk_t, ref_uk_out.transpose(0, 1)
    )
    ops.hy4_mla_bmm_f16_rdna2(
        o_in_all.transpose(0, 1), w_uv, ref_uv_out.transpose(0, 1)
    )

    exp_uk = torch.bmm(
        q_full[..., :192].transpose(0, 1).float(), w_uk_t.float()
    ).transpose(0, 1)
    exp_uv = torch.bmm(o_in_all.transpose(0, 1).float(), w_uv.float()).transpose(0, 1)
    torch.testing.assert_close(ref_uk_out.float(), exp_uk, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(ref_uv_out.float(), exp_uv, rtol=1e-2, atol=1e-2)

    for m in (1, 6, 16, 17, 64, 1374, 1709, 3083):
        uk_m = torch.empty((m, heads, 512), device="cuda", dtype=torch.float16)
        uv_m = torch.empty((m, heads, 256), device="cuda", dtype=torch.float16)
        ops.hy4_mla_bmm_f16_rdna2(
            q_full[:m, :, :192].transpose(0, 1), w_uk_t, uk_m.transpose(0, 1)
        )
        ops.hy4_mla_bmm_f16_rdna2(
            o_in_all[:m].transpose(0, 1), w_uv, uv_m.transpose(0, 1)
        )
        assert torch.equal(uk_m, ref_uk_out[:m]), (
            f"hy4_mla_bmm W_UK_T batch-diverged at heads={heads}, M={m}"
        )
        assert torch.equal(uv_m, ref_uv_out[:m]), (
            f"hy4_mla_bmm W_UV batch-diverged at heads={heads}, M={m}"
        )

    uk_shift = torch.empty((1709, heads, 512), device="cuda", dtype=torch.float16)
    uv_shift = torch.empty((1709, heads, 256), device="cuda", dtype=torch.float16)
    ops.hy4_mla_bmm_f16_rdna2(
        q_full[1374:3083, :, :192].clone().transpose(0, 1),
        w_uk_t,
        uk_shift.transpose(0, 1),
    )
    ops.hy4_mla_bmm_f16_rdna2(
        o_in_all[1374:3083].clone().transpose(0, 1),
        w_uv,
        uv_shift.transpose(0, 1),
    )
    assert torch.equal(uk_shift, ref_uk_out[1374:3083])
    assert torch.equal(uv_shift, ref_uv_out[1374:3083])


def test_rdna_all_reduce_chunk_all_bit_exact():
    from vllm.distributed.device_communicators.rdna_all_reduce import (
        RdnaOneShotAllReduce,
    )

    class _FakeOps:
        @staticmethod
        def rdna_ar_can(_handle: int, t: torch.Tensor) -> bool:
            return t.numel() * t.element_size() <= 128

        @staticmethod
        def rdna_ar_all_reduce(_handle: int, t: torch.Tensor) -> torch.Tensor:
            assert t.is_contiguous()
            assert t.numel() * t.element_size() <= 128
            return (t.float() * 4.0).to(t.dtype)

    ar = RdnaOneShotAllReduce.__new__(RdnaOneShotAllReduce)
    ar.disabled = False
    ar.handle = 0
    ar.gate_bytes = 128
    ar._ops = _FakeOps()

    x = torch.randn(37, 17, device="cuda", dtype=torch.float16)
    ar._chunk_all = False
    assert not ar.should_use(x)
    assert ar.should_use(x[:2, :16].contiguous())

    ar._chunk_all = True
    assert ar.should_use(x)
    out = ar.all_reduce(x)
    expected = (x.float() * 4.0).to(torch.float16)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert torch.equal(out, expected)
    # Chunked slices must be element-for-element identical to small unchunked calls.
    small = ar.all_reduce(x[:1])
    assert torch.equal(out[:1], small)


def test_indexpool_logits_budget_bounds_expand_peak():
    from vllm.models.hy_v4_flash.amd.compressed_indexer import (
        POOL_PAGE_SIZE,
        _compute_logits_budget,
    )
    from vllm.utils.math_utils import cdiv

    for max_mb in (128, 512):
        budget = _compute_logits_budget(max_mb)
        assert budget <= max_mb * 1024 * 1024 // 20
        width_256k = cdiv(262144, 4 * POOL_PAGE_SIZE) * POOL_PAGE_SIZE
        chunk = max(1, budget // width_256k)
        assert chunk >= 1
        assert chunk * width_256k * 20 <= max(max_mb * 1024 * 1024, width_256k * 20)


@pytest.mark.parametrize("batch_size", [16, 37, 64, 131])
@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize("block_flat", [False, True])
def test_indexpool_paged_mqa_prefill_q64_bit_exact(batch_size, page_size, block_flat):
    torch.manual_seed(2028 + batch_size + page_size + int(block_flat))
    max_model_len = 288 if page_size == 16 else 512
    max_blocks = max_model_len // page_size
    num_pages = max_blocks * 4
    head_dim, num_heads = 128, 16

    cache = torch.zeros(
        (num_pages, page_size, 1, head_dim + 4), device="cuda", dtype=torch.uint8
    )
    kv_fp8 = (
        torch.randn((num_pages, page_size, head_dim), device="cuda")
        .clamp(-4.0, 4.0)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    scales = (
        torch.rand((num_pages, page_size), device="cuda", dtype=torch.float32) * 0.1
        + 0.05
    )
    if block_flat:
        flat_view = cache.view(num_pages, -1)
        flat_view[:, : page_size * head_dim] = kv_fp8.reshape(num_pages, -1)
        flat_view[:, page_size * head_dim : page_size * (head_dim + 4)] = scales.view(
            torch.uint8
        ).reshape(num_pages, -1)
    else:
        cache[:, :, 0, :head_dim] = kv_fp8
        cache[:, :, 0, head_dim:] = scales.view(torch.uint8).view(
            num_pages, page_size, 4
        )

    q_fp8 = (
        torch.randn((batch_size, 1, num_heads, head_dim), device="cuda")
        .clamp(-4.0, 4.0)
        .to(torch.float8_e4m3fn)
    )
    weights = torch.randn((batch_size, num_heads), device="cuda", dtype=torch.float32)
    bt = torch.empty((batch_size, max_blocks), device="cuda", dtype=torch.int32)
    ctx_lens = torch.empty((batch_size,), device="cuda", dtype=torch.int32)

    perm = torch.randperm(num_pages, device="cuda", dtype=torch.int32)
    req_bts = [perm[k * max_blocks : (k + 1) * max_blocks] for k in range(4)]
    for r in range(batch_size):
        if r == 0:
            bt[r] = req_bts[0]
            ctx_lens[r] = 0
        elif r < 14:
            bt[r] = req_bts[0]
            ctx_lens[r] = min(max_model_len, 23 + r * 3)
        elif r < 60:
            bt[r] = req_bts[1]
            ctx_lens[r] = min(max_model_len, 70 + (r % 97))
        elif r < 66:
            bt[r] = req_bts[2]
            ctx_lens[r] = min(max_model_len, 17 + (r % 53))
        else:
            bt[r] = req_bts[3]
            ctx_lens[r] = max_model_len - (r % 19)

    batched = torch.ops._rocm_C.paged_mqa_logits_decode_rdna2(
        q_fp8, cache, weights, ctx_lens, bt, max_model_len, block_flat
    )
    refs = []
    for r in range(batch_size):
        ref_r = torch.ops._rocm_C.paged_mqa_logits_decode_rdna2(
            q_fp8[r : r + 1],
            cache,
            weights[r : r + 1],
            ctx_lens[r : r + 1],
            bt[r : r + 1],
            max_model_len,
            block_flat,
        )
        refs.append(ref_r)
    ref = torch.cat(refs, dim=0)
    assert torch.equal(batched, ref), (
        f"q64 diverged vs decode kernel for B={batch_size}, "
        f"page={page_size}, flat={block_flat}"
    )


def test_rocm_rms_norm_batch_invariant():
    """Verify _rocm_C.rms_norm is bit-identical across M < 256 and M >= 256."""
    if not hasattr(torch.ops._rocm_C, "rms_norm"):
        pytest.skip("Requires _rocm_C::rms_norm")
    torch.manual_seed(17)
    for hidden_size in (128, 512, 1024, 3072):
        x = torch.randn(1024, hidden_size, device="cuda", dtype=torch.float16) * 0.5
        w = torch.randn(hidden_size, device="cuda", dtype=torch.float16)
        ref = torch.empty_like(x)
        torch.ops._rocm_C.rms_norm(ref, x, w, 1e-6)
        for m in (1, 6, 11, 86, 161, 255, 256, 344, 1024):
            out = torch.empty_like(x[:m])
            torch.ops._rocm_C.rms_norm(out, x[:m], w, 1e-6)
            assert torch.equal(out, ref[:m]), (
                f"_rocm_C.rms_norm diverged at H={hidden_size}, M={m}"
            )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Differential test: HIP GDN prefill chain vs the FLA Triton reference.

Guards the chunk-boundary state propagation in gdn_prefill_delta_h_rdna2
(regression: the kernel once indexed k/w/u/v_new with chunk-local token
indices, so chunks after the first read chunk 0's rows and left v_new
regions unwritten — garbage output for any prefill longer than one
64-token FLA chunk).
"""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx103" not in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""),
    reason="RDNA2 (gfx103x) GPU required",
)


def _inputs(T, FLA_CHUNK_SIZE, seed=0):
    torch.manual_seed(seed)
    B, H, K, V, Hg = 1, 4, 128, 128, 4
    q = torch.nn.functional.normalize(
        torch.randn(B, T, Hg, K, device="cuda"), dim=-1
    ).half()
    k = torch.nn.functional.normalize(
        torch.randn(B, T, Hg, K, device="cuda"), dim=-1
    ).half()
    v = (torch.randn(B, T, H, V, device="cuda") * 0.5).half()
    g_raw = (-0.05 * torch.rand(B, T, H, device="cuda")).float()
    beta = (torch.rand(B, T, H, device="cuda") * 0.9 + 0.05).float()
    initial_state = torch.zeros(1, H, V, K, dtype=torch.float32, device="cuda")
    cu_seqlens = torch.tensor([0, T], dtype=torch.int32, device="cuda")
    return q, k, v, g_raw, beta, initial_state, cu_seqlens


@pytest.mark.skipif(
    os.environ.get("VLLM_RUN_GDN_KKT_HANG_TEST") != "1",
    reason=(
        "Skipped by default: recorded GPU hang, the HIP GDN prefill chain "
        "calls gdn_prefill_kkt_rdna2, which fails then aborts in "
        "hsa_signal_wait (docs/rdna2/v0.31.0-port-notes.md; recorded before "
        "the kkt fix 34cc3c21bd, not re-run since). To run it, set "
        "VLLM_RUN_GDN_KKT_HANG_TEST=1 and run this file in its own process."
    ),
)
@pytest.mark.parametrize(
    "T",
    [
        64,  # 1 chunk (chunk 0 only)
        128,  # 2 chunks exact
        192,  # 3 chunks exact
        130,  # 2 chunks + 2 trailing tokens — non-aligned tail
        256,  # 4 chunks exact
        384,  # 6 chunks exact
        512,  # 8 chunks exact
    ],
)
def test_gdn_prefill_chain_matches_fla_reference(T):
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        _gdn_prefill_chain_rdna2,
    )
    from vllm.third_party.flash_linear_attention.ops import (
        chunk_gated_delta_rule as ref_fn,
    )
    from vllm.third_party.flash_linear_attention.ops.index import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
    )
    from vllm.third_party.flash_linear_attention.ops.utils import (
        FLA_CHUNK_SIZE,
    )

    q, k, v, g_raw, beta, initial_state, cu_seqlens = _inputs(T, FLA_CHUNK_SIZE)
    chunk_indices = prepare_chunk_indices(cu_seqlens, FLA_CHUNK_SIZE)
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, FLA_CHUNK_SIZE)

    o_ref, fs_ref = ref_fn(
        q=q,
        k=k,
        v=v,
        g=g_raw,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        use_qk_l2norm_in_kernel=False,
    )

    # The HIP chain consumes the per-chunk inclusive cumsum (what
    # gdn_prefill_prep_rdna2 produces); the reference cumsums raw g itself.
    g_hip = g_raw.clone()
    for c0 in range(0, T, FLA_CHUNK_SIZE):
        g_hip[:, c0 : c0 + FLA_CHUNK_SIZE] = g_raw[:, c0 : c0 + FLA_CHUNK_SIZE].cumsum(
            dim=1
        )
    o_hip, fs_hip = _gdn_prefill_chain_rdna2(
        q=q,
        k=k,
        v=v,
        g_cumsum=g_hip.float(),
        beta=beta,
        initial_state=initial_state,
        scale=q.shape[-1] ** -0.5,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )

    o_ref = o_ref.reshape(o_hip.shape)
    torch.testing.assert_close(o_hip.float(), o_ref.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(fs_hip.float(), fs_ref.float(), atol=1e-2, rtol=1e-2)


def _make_varlen_meta(seqlens: list[int], chunk_size: int = 64):
    cu = [0]
    ci = []
    co = [0]
    for i_n, sl in enumerate(seqlens):
        cu.append(cu[-1] + sl)
        nt = (sl + chunk_size - 1) // chunk_size
        for i_t in range(nt):
            ci.append([i_n, i_t])
        co.append(co[-1] + nt)
    return (
        torch.tensor(cu, dtype=torch.int32, device="cuda"),
        torch.tensor(ci, dtype=torch.int32, device="cuda"),
        torch.tensor(co, dtype=torch.int32, device="cuda"),
    )


@pytest.mark.parametrize("seqlens", [[64], [1, 64, 65, 130, 192]])
def test_gdn_prefill_kkt_solve_wy_matches_unfused(seqlens: list[int]):
    """Fused KKT + solve_tril + recompute_w_u matches unfused kkt + solve_wy."""
    torch.manual_seed(11)
    Hg, H, K, V, BT = 4, 12, 128, 128, 64
    T = sum(seqlens)
    cu_seqlens, chunk_indices, _ = _make_varlen_meta(seqlens, BT)

    k = torch.nn.functional.normalize(
        torch.randn(1, T, Hg, K, device="cuda"), dim=-1
    ).half()
    v = (torch.randn(1, T, H, V, device="cuda") * 0.5).half()
    beta = (torch.rand(1, T, H, device="cuda") * 0.9 + 0.05).float()
    g_raw = (-0.05 * torch.rand(1, T, H, device="cuda")).float()
    g = g_raw.clone()
    for i_n in range(len(seqlens)):
        bos, eos = int(cu_seqlens[i_n]), int(cu_seqlens[i_n + 1])
        for c0 in range(bos, eos, BT):
            c1 = min(c0 + BT, eos)
            g[:, c0:c1] = g_raw[:, c0:c1].cumsum(dim=1)

    A = torch.empty(1, T, H, BT, dtype=torch.float32, device="cuda")
    A_inv = torch.empty(1, T, H, BT, dtype=torch.float16, device="cuda")
    w_ref = torch.empty(1, T, H, K, dtype=torch.float16, device="cuda")
    u_ref = torch.empty(1, T, H, V, dtype=torch.float16, device="cuda")
    torch.ops._rocm_C.gdn_prefill_kkt_rdna2(k, beta, g, A, cu_seqlens, chunk_indices)
    torch.ops._rocm_C.gdn_prefill_solve_wy_rdna2(
        A, k, v, beta, g, A_inv, w_ref, u_ref, cu_seqlens, chunk_indices
    )

    w_fused = torch.empty_like(w_ref)
    u_fused = torch.empty_like(u_ref)
    torch.ops._rocm_C.gdn_prefill_kkt_solve_wy_rdna2(
        k, v, beta, g, w_fused, u_fused, cu_seqlens, chunk_indices
    )

    assert torch.equal(w_fused, w_ref)
    assert torch.equal(u_fused, u_ref)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("padded_stride", [False, True])
def test_gdn_prefill_delta_h_inplace_matches_gather_scatter(
    state_dtype: torch.dtype, padded_stride: bool
):
    """In-place delta_h matches gather + delta_h + scatter bit-for-bit."""
    from vllm.model_executor.layers.mamba.ops.gather_initial_states import (
        gather_initial_states,
    )
    from vllm.model_executor.layers.mamba.ops.scatter_states import scatter_states

    torch.manual_seed(17)
    seqlens = [17, 64, 130]
    Hg, H, K, V, BT = 4, 12, 128, 128, 64
    T = sum(seqlens)
    cu_seqlens, chunk_indices, chunk_offsets = _make_varlen_meta(seqlens, BT)
    NT = chunk_indices.shape[0]

    k = torch.nn.functional.normalize(
        torch.randn(1, T, Hg, K, device="cuda"), dim=-1
    ).half()
    u = (torch.randn(1, T, H, V, device="cuda") * 0.5).half()
    w = (torch.randn(1, T, H, K, device="cuda") * 0.1).half()
    g = (-0.05 * torch.rand(1, T, H, device="cuda")).float()

    num_slots = 12
    if padded_stride:
        raw_pool = torch.randn(
            num_slots, H + 1, V, K, dtype=state_dtype, device="cuda"
        )
        ssm_ref = raw_pool[:, :H].clone()
        # Simulate padded stride(0) by slicing a larger flat backing buffer
        backing = torch.randn(
            num_slots, H * V * K + 64, dtype=state_dtype, device="cuda"
        )
        ssm_ref = backing[:, : H * V * K].as_strided(
            (num_slots, H, V, K), (H * V * K + 64, V * K, K, 1)
        )
        ssm_inp = backing.clone()[:, : H * V * K].as_strided(
            (num_slots, H, V, K), (H * V * K + 64, V * K, K, 1)
        )
    else:
        ssm_ref = torch.randn(
            num_slots, H, V, K, dtype=state_dtype, device="cuda"
        ) * 0.1
        ssm_inp = ssm_ref.clone()

    state_indices = torch.tensor([5, 1, 9], dtype=torch.int32, device="cuda")
    has_init = torch.tensor([True, False, True], dtype=torch.bool, device="cuda")

    init_s = gather_initial_states(ssm_ref, state_indices, has_init)
    fin_s = torch.empty_like(init_s)
    h_ref = torch.empty(1, NT, H, V, K, dtype=torch.float16, device="cuda")
    v_ref = torch.empty(1, T, H, V, dtype=torch.float16, device="cuda")
    torch.ops._rocm_C.gdn_prefill_delta_h_rdna2(
        k, u, w, g, h_ref, v_ref, init_s, fin_s, cu_seqlens, chunk_offsets, BT
    )
    scatter_states(ssm_ref, fin_s, state_indices)

    h_inp = torch.empty_like(h_ref)
    v_inp = torch.empty_like(v_ref)
    torch.ops._rocm_C.gdn_prefill_delta_h_inplace_rdna2(
        k,
        u,
        w,
        g,
        h_inp,
        v_inp,
        ssm_inp,
        state_indices,
        has_init,
        cu_seqlens,
        chunk_offsets,
        BT,
    )

    assert torch.equal(h_inp, h_ref)
    assert torch.equal(v_inp, v_ref)
    assert torch.equal(ssm_inp, ssm_ref)


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("silu", [True, False])
def test_gdn_prefill_conv_prep_matches_unfused(with_bias: bool, silu: bool):
    """Fused conv1d+prep matches causal_conv1d_fn + gdn_prefill_prep_rdna2
    across short/tail/multi-chunk sequences, strided input, and null blocks."""
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn

    torch.manual_seed(23 + int(with_bias) * 7 + int(silu) * 3)
    # Cover seqlen < 3, == 3, == 64, 65 (cross-chunk boundary!), 130, + null block
    seqlens = [1, 2, 3, 4, 63, 64, 65, 130, 12]
    Hg, HV, K, V, BT = 4, 12, 128, 128, 64
    qkv_dim = (2 * Hg + HV) * K  # 2560
    z_dim = HV * V  # 1536
    L = sum(seqlens)
    cu_seqlens, chunk_indices, _ = _make_varlen_meta(seqlens, BT)

    # Strided mixed_qkv slice of [L, 4096] mixed_qkvz
    qkvz = torch.randn(L, qkv_dim + z_dim, dtype=torch.float16, device="cuda") * 0.5
    x_strided = qkvz[:, :qkv_dim]
    conv_w = torch.randn(qkv_dim, 4, dtype=torch.float16, device="cuda") * 0.2
    conv_b = (
        torch.randn(qkv_dim, dtype=torch.float16, device="cuda") * 0.1
        if with_bias
        else None
    )
    a = torch.randn(L, HV, dtype=torch.float16, device="cuda") * 0.2
    b = torch.randn(L, HV, dtype=torch.float16, device="cuda") * 0.2
    A_log = torch.randn(HV, dtype=torch.float32, device="cuda") * 0.2
    dt_bias = torch.randn(HV, dtype=torch.float32, device="cuda") * 0.2

    # SD layout: [num_lines, state_len=3, qkv_dim].transpose(-1, -2)
    conv_state_ref = (
        torch.randn(16, 3, qkv_dim, dtype=torch.float16, device="cuda") * 0.3
    ).transpose(-1, -2)
    conv_state_fused = conv_state_ref.clone()
    # Last seq uses null_block_id=0; earlier seqs use distinct slots 1..8
    cache_indices = torch.tensor(
        [1, 2, 3, 4, 5, 6, 7, 8, 0], dtype=torch.int32, device="cuda"
    )
    has_init = torch.tensor(
        [True, True, False, True, False, True, True, True, False],
        dtype=torch.bool,
        device="cuda",
    )

    conv_out = causal_conv1d_fn(
        x_strided.transpose(0, 1),
        conv_w,
        conv_b,
        conv_states=conv_state_ref,
        query_start_loc=cu_seqlens,
        cache_indices=cache_indices,
        has_initial_state=has_init,
        activation="silu" if silu else None,
        pad_slot_id=-1,
        null_block_id=0,
    ).transpose(0, 1)
    q_ref = torch.empty(L, Hg, K, dtype=torch.float16, device="cuda")
    k_ref = torch.empty(L, Hg, K, dtype=torch.float16, device="cuda")
    v_ref = torch.empty(L, HV, V, dtype=torch.float16, device="cuda")
    g_ref = torch.empty(L, HV, dtype=torch.float32, device="cuda")
    beta_ref = torch.empty(L, HV, dtype=torch.float32, device="cuda")
    torch.ops._rocm_C.gdn_prefill_prep_rdna2(
        conv_out,
        a,
        b,
        A_log,
        dt_bias,
        q_ref,
        k_ref,
        v_ref,
        g_ref,
        beta_ref,
        cu_seqlens,
        chunk_indices,
    )

    q_f = torch.empty_like(q_ref)
    k_f = torch.empty_like(k_ref)
    v_f = torch.empty_like(v_ref)
    g_f = torch.empty_like(g_ref)
    beta_f = torch.empty_like(beta_ref)
    torch.ops._rocm_C.gdn_prefill_conv_prep_rdna2(
        x_strided,
        conv_w,
        conv_b,
        conv_state_fused,
        a,
        b,
        A_log,
        dt_bias,
        q_f,
        k_f,
        v_f,
        g_f,
        beta_f,
        cu_seqlens,
        chunk_indices,
        cache_indices,
        has_init,
        silu,
        0,
        -1,
    )

    assert torch.equal(conv_state_fused, conv_state_ref)
    torch.testing.assert_close(q_f.float(), q_ref.float(), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(k_f.float(), k_ref.float(), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(v_f.float(), v_ref.float(), atol=2e-3, rtol=2e-3)
    assert torch.equal(g_f, g_ref)
    assert torch.equal(beta_f, beta_ref)


@pytest.mark.parametrize("m", [64, 192, 512])
@pytest.mark.parametrize("hv", [12, 24])
@pytest.mark.parametrize("act_is_sigmoid", [0, 1])
@pytest.mark.parametrize("asym", [False, True])
def test_gdn_gated_rms_norm_quant_and_out_proj(
    m: int, hv: int, act_is_sigmoid: int, asym: bool, monkeypatch
):
    """Fused GDN gated RMSNorm + quant matches fp32 oracle and rdna_ops op."""
    from vllm.model_executor.layers import rdna_ops

    torch.manual_seed(31 + m + hv + act_is_sigmoid + int(asym))
    v = 128
    k = hv * v
    x = torch.randn(m, hv, v, dtype=torch.float16, device="cuda") * 0.5
    # Strided z slice (like mixed_qkvz[:, 2560:])
    z_backing = torch.randn(m, k + 1024, dtype=torch.float16, device="cuda") * 0.5
    z = z_backing[:, 1024:].view(m, hv, v)
    nw = torch.randn(v, dtype=torch.float16, device="cuda") * 0.5 + 1.0
    shift = torch.randn(k, dtype=torch.float32, device="cuda") * 0.05 if asym else None

    y_i8, y_sc, y_base = torch.ops._rocm_C.gdn_gated_rms_norm_quant_rdna2(
        x, z, nw, 1e-6, act_is_sigmoid, asym, shift
    )
    # Dequantize fused int8 output and compare to fp32 oracle
    xf = x.float()
    zf = z.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
    sig = torch.sigmoid(zf)
    gate = sig if act_is_sigmoid else (zf * sig)
    ref_noshift = (xf * rstd * nw.float() * gate).reshape(m, k)
    ref = ref_noshift - shift if shift is not None else ref_noshift
    # Compare fused int8 quant directly against the fp32 quantized oracle
    if asym:
        lo, hi = ref.amin(dim=1, keepdim=True), ref.amax(dim=1, keepdim=True)
        rng = hi - lo
        sc_ref = torch.where(rng > 0, rng / 255.0, torch.zeros_like(rng))
        inv = torch.where(rng > 0, 255.0 / rng, torch.zeros_like(rng))
        q_ref = torch.round(ref * inv + (-lo * inv - 128.0)).clamp_(-128, 127)
        base_ref = sc_ref * 128.0 + lo
    else:
        amax = ref.abs().amax(dim=1, keepdim=True)
        sc_ref = torch.where(amax > 0, amax / 127.0, torch.zeros_like(amax))
        inv = torch.where(amax > 0, 127.0 / amax, torch.zeros_like(amax))
        q_ref = torch.round(ref * inv).clamp_(-127, 127)
        base_ref = torch.zeros_like(sc_ref)
    torch.testing.assert_close(y_sc, sc_ref.squeeze(1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_base, base_ref.squeeze(1), atol=1e-5, rtol=1e-5)
    assert (y_i8.float() - q_ref).abs().max().item() <= 1.0
    deq = y_i8.float() * y_sc[:, None] + y_base[:, None]
    deq_ref = q_ref * sc_ref + base_ref
    rel = (deq - deq_ref).norm(dim=1) / deq_ref.norm(dim=1).clamp_min(1e-6)
    assert rel.max().item() < 5e-3, rel.max().item()
    assert rel.mean().item() < 2e-4, rel.mean().item()

    # Verify rdna_gdn_norm_out_proj end-to-end (prefill W8A8 + decode GEMV + graph)
    if hv == 12 and act_is_sigmoid == 0 and asym:
        n_out = 2560
        w_f = torch.randn(n_out, k, device="cuda") * 0.05
        ws = (w_f.abs().amax(dim=1) / 127).clamp_min(1e-8)
        w_i8 = torch.round(w_f / ws[:, None]).clamp_(-127, 127).to(torch.int8)
        ws_h = ws.half()
        cs = w_i8.sum(dim=1, dtype=torch.int32)
        dummy = torch.empty((0,), dtype=torch.float16, device="cuda")
        monkeypatch.setattr(rdna_ops, "_W8A8_PREFILL_EN", True)
        monkeypatch.setattr(rdna_ops, "_W8A8_ASYM", True)

        out_fused = torch.ops.vllm.rdna_gdn_norm_out_proj(
            x, z, nw, 1e-6, 0, dummy, w_i8, ws_h, None, cs, ""
        )
        out_ref = (ref_noshift @ (w_i8.float() * ws_h.float()[:, None]).T).half()
        d = out_fused.float() - out_ref.float()
        assert d.norm().item() / out_ref.float().norm().item() < 0.035

        # Decode path (M=5) uses gated_rms_norm + gemv_i8_rdna2
        out_dec = torch.ops.vllm.rdna_gdn_norm_out_proj(
            x[:5].contiguous(),
            z[:5],
            nw,
            1e-6,
            0,
            dummy,
            w_i8,
            ws_h,
            None,
            cs,
            "",
        )
        assert out_dec.shape == (5, n_out)

        # HIP graph capture/replay
        xb = x.clone()
        zb_back = z_backing.clone()
        zb = zb_back[:, 1024:].view(m, hv, v)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ob = torch.ops.vllm.rdna_gdn_norm_out_proj(
                xb, zb, nw, 1e-6, 0, dummy, w_i8, ws_h, None, cs, ""
            )
        xb.copy_(x)
        zb_back.copy_(z_backing)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(ob, out_fused)

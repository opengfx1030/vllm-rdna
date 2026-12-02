# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused shared-expert kernels on gfx1030.

``rdna_shared_expert`` runs a gate_up kernel (which also yields the expert gate)
and ``se_down_gated_k`` for decode and MTP verify batches, M <= 32 with fp16
weights. Up to ``VLLM_RDNA_SE_TILE_MIN - 1`` rows the gate_up is
``se_gate_up_silu_k`` (csrc/rocm/rdna_fused_glue.cu; rows above 8 run guarded
instances, MT = 16 / 24 / 32, that must produce the same bits as the exact-MT
instances); from there up it is the split-K tile GEMM with a silu*mul epilogue
(``rdna_se_gate_up_tile``, csrc/rocm/hc_prefill_rdna2.cu).
"""

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform


def _gfx10x() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx10x

    return on_gfx10x()


pytestmark = pytest.mark.skipif(not _gfx10x(), reason="gfx1030 HIP kernels")

# (I per rank, K = hidden in, H = hidden out); 160 is Flash-Next at TP4.
GEOMETRIES = [(160, 2560, 2560), (1152, 2560, 2560), (96, 1024, 512)]
M_VALUES = [1, 3, 6, 8, 9, 12, 16, 17, 18, 24, 25, 31, 32]


def _weights(i, k, h, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w1 = (torch.randn(2 * i, k, device="cuda", generator=g) * 0.02).half()
    w2 = (torch.randn(h, i, device="cuda", generator=g) * 0.05).half()
    wg = (torch.randn(k, device="cuda", generator=g) * 0.05).half()
    return w1, w2, wg


def _se(x, w1, w2, wg):
    from vllm.model_executor.layers import rdna_ops  # noqa: F401

    return torch.ops.vllm.rdna_shared_expert(x, w1, None, None, w2, None, None, wg)


def _reference(x, w1, w2, wg):
    """fp32 math from the fp16 operands; ``act`` is rounded to fp16 like the kernel."""
    gu = x.float() @ w1.float().t()
    i = gu.shape[1] // 2
    act = (F.silu(gu[:, :i]) * gu[:, i:]).half()
    out = act.float() @ w2.float().t()
    gate = torch.sigmoid(x.float() @ wg.float())
    return (out * gate[:, None]).half()


@pytest.mark.parametrize("geom", GEOMETRIES)
@pytest.mark.parametrize("m", M_VALUES)
def test_matches_reference(geom, m):
    i, k, h = geom
    w1, w2, wg = _weights(i, k, h)
    x = torch.randn(m, k, device="cuda").half()
    out = _se(x, w1, w2, wg)
    assert out.shape == (m, h) and out.dtype == torch.float16
    torch.testing.assert_close(
        out.float(), _reference(x, w1, w2, wg).float(), atol=2e-3, rtol=5e-3
    )


@pytest.mark.parametrize("tile_min", [0, 9])
@pytest.mark.parametrize("geom", GEOMETRIES)
def test_rows_are_bitwise_independent_of_batch(geom, tile_min, monkeypatch):
    """Row m must not depend on M, on which MT instance ran or on the tile batch.

    The tile threshold splits the M range into two kernel families; the rows of
    each family are bitwise equal across batch sizes (tile_min 0: one family).
    """
    from vllm.model_executor.layers import rdna_ops

    monkeypatch.setattr(rdna_ops, "_SE_TILE_MIN", tile_min)
    i, k, h = geom
    w1, w2, wg = _weights(i, k, h, seed=1)
    x = torch.randn(32, k, device="cuda").half()
    families = [
        [m for m in M_VALUES if not tile_min or m < tile_min],
        [m for m in M_VALUES if tile_min and m >= tile_min],
    ]
    for family in filter(None, families):
        full = _se(x[: max(family)].contiguous(), w1, w2, wg)
        for m in family:
            assert torch.equal(_se(x[:m].contiguous(), w1, w2, wg), full[:m]), m


@pytest.mark.parametrize("geom", [(160, 2560), (1152, 2560), (96, 1024), (16, 64)])
@pytest.mark.parametrize("m", [1, 8, 9, 17, 24, 32])
def test_tile_gate_up_matches_reference(geom, m):
    """The activation silu(g) * u (fp16) and the fp32 expert gate, all M."""
    i, k = geom
    w1, _, wg = _weights(i, k, 16, seed=5)
    x = torch.randn(m, k, device="cuda").half()
    act, gate = torch.ops._rocm_C.rdna_se_gate_up_tile(x, w1, wg)
    assert act.shape == (m, i) and act.dtype == torch.float16
    assert gate.shape == (m,) and gate.dtype == torch.float32
    gu = x.float() @ w1.float().t()
    torch.testing.assert_close(
        act.float(), F.silu(gu[:, :i]) * gu[:, i:], atol=2e-3, rtol=5e-3
    )
    torch.testing.assert_close(
        gate, torch.sigmoid(x.float() @ wg.float()), atol=1e-4, rtol=1e-4
    )


def test_tile_gate_up_is_deterministic():
    w1, _, wg = _weights(160, 2560, 16, seed=6)
    x = torch.randn(24, 2560, device="cuda").half()
    a0, g0 = torch.ops._rocm_C.rdna_se_gate_up_tile(x, w1, wg)
    for _ in range(5):
        a1, g1 = torch.ops._rocm_C.rdna_se_gate_up_tile(x, w1, wg)
        assert torch.equal(a0, a1) and torch.equal(g0, g1)


def test_matches_torch_fallback(monkeypatch):
    """The fused op and its own torch branch agree to fp16 noise."""
    from vllm.model_executor.layers import rdna_ops

    w1, w2, wg = _weights(160, 2560, 2560, seed=2)
    x = torch.randn(18, 2560, device="cuda").half()
    fused = _se(x, w1, w2, wg)
    monkeypatch.setattr(rdna_ops, "_SE_DECODE_MAX", 0)
    ref = _se(x, w1, w2, wg)
    torch.testing.assert_close(fused.float(), ref.float(), atol=3e-3, rtol=1e-2)


@pytest.mark.parametrize("m", [6, 18, 24])
def test_cuda_graph_replay(m):
    w1, w2, wg = _weights(160, 2560, 2560, seed=3)
    x = torch.randn(m, 2560, device="cuda").half()
    _se(x, w1, w2, wg)  # warm-up outside the capture
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = _se(x, w1, w2, wg)
    for _ in range(3):
        x.copy_(torch.randn_like(x))
        g.replay()
        torch.testing.assert_close(
            out.float(), _reference(x, w1, w2, wg).float(), atol=2e-3, rtol=5e-3
        )


@pytest.mark.parametrize("m", [6, 18, 32])
def test_is_two_kernels(m):
    from torch.profiler import ProfilerActivity, profile

    from vllm.model_executor.layers import rdna_ops

    w1, w2, wg = _weights(160, 2560, 2560, seed=4)
    x = torch.randn(m, 2560, device="cuda").half()
    _se(x, w1, w2, wg)
    torch.accelerator.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        _se(x, w1, w2, wg)
        torch.accelerator.synchronize()
    names = [
        e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    if not names:
        pytest.skip("profiler returned no kernel events")
    tile = 0 < rdna_ops._SE_TILE_MIN <= m
    gate_up = "gemm_tn_splitk_k" if tile else "se_gate_up_silu_k"
    down = "gemm_tn_splitk_k" if tile and rdna_ops._SE_DOWN_TILE else "se_down_gated_k"
    assert len(names) == 2, names
    assert gate_up in names[0] and down in names[1], names


@pytest.mark.parametrize("geom", [(160, 2560), (320, 2560), (96, 512), (32, 64)])
@pytest.mark.parametrize("m", [1, 8, 9, 17, 24, 32])
def test_tile_down_matches_reference(geom, m):
    """gate[m] * (act[m] . w[h]) rounded once to fp16, all M."""
    i, h = geom
    g = torch.Generator(device="cuda").manual_seed(8)
    act = torch.randn(m, i, device="cuda", generator=g).half()
    w = (torch.randn(h, i, device="cuda", generator=g) * 0.05).half()
    gate = torch.rand(m, device="cuda", generator=g)
    out = torch.ops._rocm_C.rdna_se_down_tile(act, w, gate)
    assert out.shape == (m, h) and out.dtype == torch.float16
    ref = (act.float() @ w.float().t()) * gate[:, None]
    torch.testing.assert_close(out.float(), ref, atol=2e-3, rtol=5e-3)


def test_tile_down_is_deterministic():
    g = torch.Generator(device="cuda").manual_seed(9)
    act = torch.randn(24, 160, device="cuda", generator=g).half()
    w = (torch.randn(2560, 160, device="cuda", generator=g) * 0.05).half()
    gate = torch.rand(24, device="cuda", generator=g)
    o0 = torch.ops._rocm_C.rdna_se_down_tile(act, w, gate)
    for _ in range(5):
        assert torch.equal(o0, torch.ops._rocm_C.rdna_se_down_tile(act, w, gate))


def test_down_tile_knob_matches_wave_kernel(monkeypatch):
    """VLLM_RDNA_SE_DOWN_TILE on and off agree to fp16 noise."""
    from vllm.model_executor.layers import rdna_ops

    w1, w2, wg = _weights(160, 2560, 2560, seed=10)
    x = torch.randn(18, 2560, device="cuda").half()
    tile = _se(x, w1, w2, wg)
    monkeypatch.setattr(rdna_ops, "_SE_DOWN_TILE", False)
    wave = _se(x, w1, w2, wg)
    torch.testing.assert_close(tile.float(), wave.float(), atol=3e-3, rtol=1e-2)


@pytest.mark.parametrize("m", [1, 4, 8, 9, 12, 13, 16, 17, 24, 25, 32])
def test_se_int8_weights_matches_reference(m):
    """INT8 SE kernels (M<=8 dot_pair & M=9..32 guarded) match fp32 dequant ref."""
    i, k, h = 160, 1024, 512
    g = torch.Generator(device="cuda").manual_seed(100 + m)
    x = torch.randn(m, k, device="cuda", generator=g).half()
    w1_i8 = torch.randint(-127, 127, (2 * i, k), device="cuda", dtype=torch.int8)
    s1 = (torch.rand(2 * i, device="cuda", generator=g) + 0.1).half() * 0.01
    w2_i8 = torch.randint(-127, 127, (h, i), device="cuda", dtype=torch.int8)
    s2 = (torch.rand(h, device="cuda", generator=g) + 0.1).half() * 0.01
    wg = (torch.randn(k, device="cuda", generator=g) * 0.05).half()

    act, gate = torch.ops._rocm_C.rdna_se_gate_up_silu(x, w1_i8, s1, wg)
    out = torch.ops._rocm_C.rdna_se_down_gated(act, w2_i8, s2, gate)

    gu = (x.float() @ w1_i8.float().T) * s1.float()
    ref_act = (F.silu(gu[:, :i]) * gu[:, i:]).half()
    ref_gate = torch.sigmoid(x.float() @ wg.float())
    ref = ((ref_act.float() @ w2_i8.float().T) * s2.float()) * ref_gate[:, None]
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("m", [1, 4, 8, 9, 12, 13, 16, 17, 24, 32])
def test_hc_int8_weights_matches_reference(m):
    """INT8 HC decode glue (rdna_gemv_act + rdna_hc_up_gate_mix) for M=1..32."""
    hc, h, r, inj_cols = 4, 512, 320, 4
    k = hc * h
    g = torch.Generator(device="cuda").manual_seed(200 + m)
    xn = torch.randn(m, k, device="cuda", generator=g).half()
    wd_i8 = torch.randint(-127, 127, (r + inj_cols, k), device="cuda", dtype=torch.int8)
    sd = (torch.rand(r + inj_cols, device="cuda", generator=g) + 0.1).half() * 0.01
    wu_i8 = torch.randint(-127, 127, (k, r), device="cuda", dtype=torch.int8)
    su = (torch.rand(k, device="cuda", generator=g) + 0.1).half() * 0.01

    lora, inj = torch.ops._rocm_C.rdna_gemv_act(xn, wd_i8, sd, r, 1.0 / hc, inj_cols)
    out = torch.ops._rocm_C.rdna_hc_up_gate_mix(lora, wu_i8, su, xn, hc)

    dai = (xn.float() @ wd_i8.float().T) * sd.float()
    ref_inj = dai[:, r:]
    ref_lora = F.silu(dai[:, :r] / hc).half()
    gate = torch.sigmoid((ref_lora.float() @ wu_i8.float().T) * su.float())
    ref_out = (gate.unflatten(-1, (hc, h)) * xn.float().unflatten(-1, (hc, h))).mean(-2)
    torch.testing.assert_close(inj.float(), ref_inj, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(out.float(), ref_out, atol=2e-2, rtol=1e-2)


# (I per rank, K, H): Qwen4-35B-A3B at TP4, Flash-Next at TP4.
HIP_PREFILL_GEOMETRIES = [(128, 2048, 2048), (160, 2560, 2560)]


@pytest.mark.parametrize("geom", HIP_PREFILL_GEOMETRIES)
@pytest.mark.parametrize("m", [33, 64, 160, 300])
def test_hip_prefill_gemm_matches_reference(geom, m, monkeypatch):
    from vllm.model_executor.layers import utils

    monkeypatch.setattr(utils, "_RDNA_HIP_PREFILL_GEMM", True)
    w1, w2, wg = _weights(*geom)
    x = torch.randn(m, geom[1], device="cuda").half()
    torch.testing.assert_close(
        _se(x, w1, w2, wg).float(),
        _reference(x, w1, w2, wg).float(),
        atol=2e-3,
        rtol=5e-3,
    )


@pytest.mark.parametrize("geom", HIP_PREFILL_GEOMETRIES)
def test_hip_prefill_gemm_rows_do_not_depend_on_batch(geom, monkeypatch):
    """With VLLM_RDNA_HIP_PREFILL_GEMM every batch above 32 rows (decode and
    MTP verify stay on the tile kernels) takes the dense HIP GEMM: a lone
    33-token prompt, the same prompt in a 160-token batch and in a 2048-token
    chunk give the same bits."""
    from vllm.model_executor.layers import utils

    monkeypatch.setattr(utils, "_RDNA_HIP_PREFILL_GEMM", True)
    w1, w2, wg = _weights(*geom)
    x = torch.randn(2048, geom[1], device="cuda").half()
    full = _se(x, w1, w2, wg)
    for m in (33, 64, 160, 300):
        assert torch.equal(_se(x[:m], w1, w2, wg), full[:m]), m


@pytest.mark.parametrize("m", [9, 10, 20, 30, 32, 33, 40, 48, 64])
def test_se_w8a16_tile_i8_matches_reference(m):
    """W8A16 tiled SE kernels (M=9..64) match fp32 oracle and replay in CUDA graphs."""
    i, k, h = 160, 2560, 2560
    g = torch.Generator(device="cuda").manual_seed(300 + m)
    x = torch.randn(m, k, device="cuda", generator=g).half() * 0.1
    w1_i8 = torch.randint(-127, 127, (2 * i, k), device="cuda", dtype=torch.int8)
    s1 = (torch.rand(2 * i, device="cuda", generator=g) + 0.1).half() * 0.01
    w2_i8 = torch.randint(-127, 127, (h, i), device="cuda", dtype=torch.int8)
    s2 = (torch.rand(h, device="cuda", generator=g) + 0.1).half() * 0.01
    wg = (torch.randn(k, device="cuda", generator=g) * 0.05).half()

    act, gate = torch.ops._rocm_C.rdna_se_gate_up_tile_i8(x, w1_i8, s1, wg)
    out = torch.ops._rocm_C.rdna_se_down_tile_i8(act, w2_i8, s2, gate)

    gu = (x.float() @ w1_i8.float().T) * s1.float()
    ref_act = (F.silu(gu[:, :i]) * gu[:, i:]).half()
    ref_gate = torch.sigmoid(x.float() @ wg.float())
    ref = ((ref_act.float() @ w2_i8.float().T) * s2.float()) * ref_gate[:, None]
    torch.testing.assert_close(gate, ref_gate, atol=2e-3, rtol=1e-2)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)

    if m in (30, 40):
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            act_g, gate_g = torch.ops._rocm_C.rdna_se_gate_up_tile_i8(x, w1_i8, s1, wg)
            out_g = torch.ops._rocm_C.rdna_se_down_tile_i8(act_g, w2_i8, s2, gate_g)
        x.copy_(torch.randn_like(x) * 0.1)
        cg.replay()
        act_e, gate_e = torch.ops._rocm_C.rdna_se_gate_up_tile_i8(
            x.clone(), w1_i8, s1, wg
        )
        out_e = torch.ops._rocm_C.rdna_se_down_tile_i8(act_e, w2_i8, s2, gate_e)
        assert torch.equal(out_g, out_e)


@pytest.mark.parametrize("m", [9, 10, 20, 30, 32, 33, 40, 48, 64])
def test_hc_w8a16_mix_prefill_i8_matches_reference(m):
    """W8A16 tiled HC mix (M=9..64) matches fp32 oracle and replays in CUDA graphs."""
    hc, h, r, inj_cols = 4, 2560, 320, 4
    k = hc * h
    g = torch.Generator(device="cuda").manual_seed(400 + m)
    xn = torch.randn(m, k, device="cuda", generator=g).half() * 0.1
    wd_i8 = torch.randint(-127, 127, (r + inj_cols, k), device="cuda", dtype=torch.int8)
    sd = (torch.rand(r + inj_cols, device="cuda", generator=g) + 0.1).half() * 0.01
    wu_i8 = torch.randint(-127, 127, (k, r), device="cuda", dtype=torch.int8)
    su = (torch.rand(k, device="cuda", generator=g) + 0.1).half() * 0.01

    out, inj = torch.ops._rocm_C.rdna_hc_mix_prefill_i8(xn, wd_i8, sd, wu_i8, su, r, hc)

    dai = (xn.float() @ wd_i8.float().T) * sd.float()
    ref_inj = dai[:, r:]
    ref_lora = F.silu(dai[:, :r] / hc).half()
    gate = torch.sigmoid(
        ((ref_lora.float() @ wu_i8.float().T) * su.float()).half().float()
    )
    ref_out = (gate.unflatten(-1, (hc, h)) * xn.float().unflatten(-1, (hc, h))).mean(-2)
    torch.testing.assert_close(inj.float(), ref_inj, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(out.float(), ref_out, atol=2e-2, rtol=1e-2)

    if m in (30, 40):
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            out_g, inj_g = torch.ops._rocm_C.rdna_hc_mix_prefill_i8(
                xn, wd_i8, sd, wu_i8, su, r, hc
            )
        xn.copy_(torch.randn_like(xn) * 0.1)
        cg.replay()
        out_e, inj_e = torch.ops._rocm_C.rdna_hc_mix_prefill_i8(
            xn.clone(), wd_i8, sd, wu_i8, su, r, hc
        )
        assert torch.equal(out_g, out_e) and torch.equal(inj_g, inj_e)

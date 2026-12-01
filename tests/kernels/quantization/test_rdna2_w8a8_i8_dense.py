# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native W8A8 int8 prefill ops on gfx10x: symmetric vs asymmetric activation scale.

The fp64 reference applies the same per-token rule and dequantizes through the
int8 weight column sum, so every difference left is a rounding tie in the
activation code (the kernel's fused multiply-add can land on the other side of
an exact .5) or the fp16 output cast. Checks are per row because a wrong row
bound (min/max identity) breaks whole rows, not single elements.
"""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("RDNA2 kernel", allow_module_level=True)
if not (
    hasattr(torch.ops, "_rocm_C")
    and hasattr(torch.ops._rocm_C, "gemm_w8a8_i8_rdna2")
    and hasattr(torch.ops._rocm_C, "rdna_hc_up_gate_mix_prefill_i8")
):
    pytest.skip("W8A8 int8 prefill ops not built", allow_module_level=True)

ROW_RTOL = 2e-2
MEAN_RTOL = 1e-3


def _quant_weight(n: int, k: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=g)
    s = (w.abs().amax(dim=1) / 127).clamp_min(1e-8)
    q = torch.round(w / s[:, None]).clamp_(-127, 127).to(torch.int8)
    return q.cuda(), s.half().cuda(), q.sum(dim=1, dtype=torch.int32).cuda()


def _quant_act(x: torch.Tensor, asym: bool):
    """Return (signed int8 codes, per-row scale, per-row base)."""
    if asym:
        lo, hi = x.amin(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)
        rng = hi - lo
        pos = rng > 0
        scale = torch.where(pos, rng * (1.0 / 255.0), torch.zeros_like(rng))
        inv = torch.where(pos, 255.0 / rng, torch.zeros_like(rng))
        shift = -lo * inv - 128.0
        q = torch.round(x * inv + shift).clamp_(-128, 127)
        base = scale * 128.0 + lo
    else:
        amax = x.abs().amax(dim=1, keepdim=True)
        scale = torch.where(amax > 0, amax * (1.0 / 127.0), torch.zeros_like(amax))
        inv = torch.where(amax > 0, 127.0 / amax, torch.zeros_like(amax))
        q = torch.round(x * inv).clamp_(-127, 127)
        base = torch.zeros_like(scale)
    return q, scale, base


def _ref_gemm(x, w_i8, ws, colsum, asym):
    q, scale, base = _quant_act(x, asym)
    acc = q.double() @ w_i8.double().T
    y = acc * scale.double()
    if asym:
        y = y + base.double() * colsum.double()[None, :]
    return y * ws.double()[None, :]


def _check(out: torch.Tensor, ref: torch.Tensor) -> None:
    d = out.float() - ref
    per_row = d.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-9)
    assert per_row.max().item() < ROW_RTOL, per_row.max().item()
    assert d.norm().item() / ref.norm().item() < MEAN_RTOL


def _with_outliers(x: torch.Tensor, every: int = 97) -> torch.Tensor:
    x = x.clone()
    x[:, ::every] *= 24.0
    return x


@pytest.mark.parametrize("m", [64, 200, 257])
@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("outliers", [False, True])
def test_gemm_w8a8_i8_scale(m: int, asym: bool, outliers: bool) -> None:
    n, k, seed = 384, 1024, m * 7 + int(asym)
    w_i8, ws, colsum = _quant_weight(n, k, seed)
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(m, k, generator=g, dtype=torch.float16).cuda()
    if outliers:
        x = _with_outliers(x)
    bias = torch.randn(n, generator=g, dtype=torch.float16).cuda()

    ref = _ref_gemm(x.float(), w_i8, ws, colsum, asym) + bias.float()
    out = torch.ops._rocm_C.gemm_w8a8_i8_rdna2(x, w_i8, ws, bias, -1, colsum, asym)
    _check(out, ref)


@pytest.mark.parametrize("asym", [False, True])
def test_gemm_w8a8_i8_row_bounds(asym: bool) -> None:
    """Rows that are all positive, all negative, or constant exercise the
    min/max reduction identity (a zero initialiser would shift the scale)."""
    n, k = 128, 256
    w_i8, ws, colsum = _quant_weight(n, k, 5)
    g = torch.Generator().manual_seed(6)
    rows = [
        torch.rand(k, generator=g) + 1.0,  # all positive
        -(torch.rand(k, generator=g) + 1.0),  # all negative
        torch.full((k,), 2.5),  # constant
        torch.zeros(k),  # zero range
        torch.randn(k, generator=g),  # mixed
    ]
    x = torch.stack(rows).to(torch.float16).cuda()
    ref = _ref_gemm(x.float(), w_i8, ws, colsum, asym)
    out = torch.ops._rocm_C.gemm_w8a8_i8_rdna2(x, w_i8, ws, None, -1, colsum, asym)
    _check(out, ref)


@pytest.mark.parametrize("m", [128, 257])
@pytest.mark.parametrize("asym", [False, True])
def test_hc_up_gate_mix_i8_scale(m: int, asym: bool) -> None:
    hc, h, r = 4, 96, 320
    w_i8, ws, colsum = _quant_weight(hc * h, r, m + int(asym))
    g = torch.Generator().manual_seed(m)
    dai = torch.randn(m, r + 16, generator=g, dtype=torch.float16).cuda()
    xn = torch.randn(m, hc * h, generator=g, dtype=torch.float16).cuda()

    lora = torch.nn.functional.silu(dai[:, :r].float() / hc)
    gate = _ref_gemm(lora, w_i8, ws, colsum, asym).float().view(m, hc, h)
    xv = xn.float().view(m, hc, h)
    ref = (torch.sigmoid(gate) * xv).sum(dim=1) * (1.0 / hc)

    out = torch.ops._rocm_C.rdna_hc_up_gate_mix_prefill_i8(
        dai, w_i8, ws, xn, r, hc, colsum, asym
    )
    _check(out, ref)


@pytest.mark.parametrize("m", [64, 129])
def test_gemm_w8a8_i8_default_is_symmetric(m: int) -> None:
    """Omitting asym keeps the plain per-token absmax scale."""
    n, k = 256, 512
    w_i8, ws, colsum = _quant_weight(n, k, 11)
    g = torch.Generator().manual_seed(3)
    x = _with_outliers(torch.randn(m, k, generator=g, dtype=torch.float16).cuda())
    ref = _ref_gemm(x.float(), w_i8, ws, colsum, False)
    out = torch.ops._rocm_C.gemm_w8a8_i8_rdna2(x, w_i8, ws, None, -1)
    _check(out, ref)


@pytest.mark.parametrize("m", [64, 257])
@pytest.mark.parametrize("asym", [False, True])
def test_gemm_w8a8_i8_channel_shift(m: int, asym: bool) -> None:
    """Per-channel shift is folded into the epilogue bias, exactly."""
    n, k = 384, 1024
    w_i8, ws, colsum = _quant_weight(n, k, m + 7)
    g = torch.Generator().manual_seed(m + 8)
    x = torch.randn(m, k, generator=g, dtype=torch.float16).cuda()
    z = torch.randn(k, generator=g).cuda()
    bias = (z @ (w_i8.float() * ws.float()[:, None]).T).half()

    ref = _ref_gemm((x.float() - z), w_i8, ws, colsum, asym) + bias.float()
    out = torch.ops._rocm_C.gemm_w8a8_i8_rdna2(x, w_i8, ws, bias, -1, colsum, asym, z)
    _check(out, ref)


@pytest.mark.parametrize("m", [128, 257])
def test_hc_up_channel_shift_bias(m: int) -> None:
    hc, h, r = 4, 96, 320
    w_i8, ws, colsum = _quant_weight(hc * h, r, m + 3)
    g = torch.Generator().manual_seed(m + 4)
    dai = torch.randn(m, r + 16, generator=g, dtype=torch.float16).cuda()
    xn = torch.randn(m, hc * h, generator=g, dtype=torch.float16).cuda()
    z = torch.randn(r, generator=g).cuda()
    bias = torch.randn(hc * h, generator=g).cuda()

    lora = torch.nn.functional.silu(dai[:, :r].float() / hc) - z
    gate = (_ref_gemm(lora, w_i8, ws, colsum, True) + bias.float()).view(m, hc, h)
    xv = xn.float().view(m, hc, h)
    ref = (torch.sigmoid(gate) * xv).sum(dim=1) * (1.0 / hc)

    out = torch.ops._rocm_C.rdna_hc_up_gate_mix_prefill_i8(
        dai, w_i8, ws, xn, r, hc, colsum, True, z, bias
    )
    _check(out, ref)


def test_h64_rotation_is_orthonormal() -> None:
    from vllm.model_executor.layers.rdna_w8a8_rot import h64

    g = torch.Generator().manual_seed(7)
    x = torch.randn(5, 256, generator=g)
    y = h64(x)
    assert torch.allclose(y.norm(dim=1), x.norm(dim=1), atol=1e-5)
    assert torch.allclose(h64(y), x, atol=1e-5)


@pytest.mark.parametrize("m", [128, 257])
def test_hc_up_rot64(m: int) -> None:
    from vllm.model_executor.layers.rdna_w8a8_rot import h64

    hc, h, r = 4, 96, 320
    n = hc * h
    ge = torch.Generator().manual_seed(m + 31)
    wr = h64(torch.randn(n, r, generator=ge, dtype=torch.float16).cuda().float())
    si = (wr.abs().amax(dim=1) / 127).clamp_min(1e-8)
    w_i8 = torch.round(wr / si[:, None]).clamp_(-127, 127).to(torch.int8)
    ws = si.half()
    colsum = w_i8.sum(1, dtype=torch.int32)
    dai = torch.randn(m, r + 16, generator=ge, dtype=torch.float16).cuda()
    xn = torch.randn(m, n, generator=ge, dtype=torch.float16).cuda()

    lora = h64(torch.nn.functional.silu(dai[:, :r].float() / hc))
    gate = _ref_gemm(lora, w_i8, ws, colsum, True).float().view(m, hc, h)
    ref = (torch.sigmoid(gate) * xn.float().view(m, hc, h)).sum(1) / hc

    out = torch.ops._rocm_C.rdna_hc_up_gate_mix_prefill_i8(
        dai, w_i8, ws, xn, r, hc, colsum.cuda(), True, None, None, 64
    )
    _check(out, ref)


def test_rot_select() -> None:
    """The prefill selection prefers the registered rotated copy; decode keeps
    `weight_i8`, and an unregistered key falls back to the plain triple."""
    from vllm.model_executor.layers import rdna_w8a8_rot as rot

    plain = (
        torch.zeros(2, dtype=torch.int8),
        torch.zeros(2, dtype=torch.float16),
        torch.zeros(2, dtype=torch.int32),
    )
    try:
        w, s, c, r = rot.select("no.such.key", *plain)
        assert r == 0 and w is plain[0] and s is plain[1] and c is plain[2]
        w, s, c, r = rot.select("", *plain)
        assert r == 0 and w is plain[0]

        rotated = (
            torch.ones(2, dtype=torch.int8),
            torch.ones(2, dtype=torch.float16),
            torch.ones(2, dtype=torch.int32),
        )
        rot.register("hc.up", *rotated)
        w, s, c, r = rot.select("hc.up", *plain)
        assert r == rot.ROT and w is rotated[0] and s is rotated[1]
        assert c is rotated[2] and w is not plain[0]
    finally:
        rot._rot.pop("hc.up", None)


@pytest.mark.parametrize("with_shift", [False, True])
@pytest.mark.parametrize("r", [64, 320])
def test_hc_up_rot_full(r: int, with_shift: bool) -> None:
    """Sign-flipped D*H64 + cross-block Householder (rot=65) is orthogonal and
    matches the HIP quantizer with and without calibrated channel shift."""
    from vllm.model_executor.layers import rdna_w8a8_rot as rot

    eye = torch.eye(r, dtype=torch.float32, device="cuda")
    q = rot.rotate(eye, rot.FULL)
    assert (q @ q.T - eye).abs().max().item() < 1e-5

    m, hc, h = 64, 4, 96
    n = hc * h
    ge = torch.Generator().manual_seed(r + (17 if with_shift else 3))
    w_raw = torch.randn(n, r, generator=ge, dtype=torch.float16).cuda().float()
    wr = rot.rotate(w_raw, rot.FULL)
    si = (wr.abs().amax(dim=1) / 127).clamp_min(1e-8)
    w_i8 = torch.round(wr / si[:, None]).clamp_(-127, 127).to(torch.int8)
    ws = si.half()
    colsum = w_i8.sum(1, dtype=torch.int32)
    dai = torch.randn(m, r + 16, generator=ge, dtype=torch.float16).cuda()
    xn = torch.randn(m, n, generator=ge, dtype=torch.float16).cuda()
    z = torch.randn(r, generator=ge).cuda() if with_shift else None
    bias = torch.randn(n, generator=ge).cuda() if with_shift else None

    raw_lora = torch.nn.functional.silu(dai[:, :r].float() / hc)
    if z is not None:
        raw_lora = raw_lora - z
    lora = rot.rotate(raw_lora, rot.FULL)
    gate = _ref_gemm(lora, w_i8, ws, colsum, True).float()
    if bias is not None:
        gate = gate + bias.float()
    ref = (torch.sigmoid(gate.view(m, hc, h)) * xn.float().view(m, hc, h)).sum(1) / hc

    out = torch.ops._rocm_C.rdna_hc_up_gate_mix_prefill_i8(
        dai, w_i8, ws, xn, r, hc, colsum.cuda(), True, z, bias, rot.FULL
    )
    _check(out, ref)


def test_hc_up_multipass_channel_shift() -> None:
    """R > 1024 takes the two-pass quantizer; the shift must reach both passes."""
    hc, h, r = 4, 64, 2048
    n = hc * h
    w_i8, ws, colsum = _quant_weight(n, r, 41)
    g = torch.Generator().manual_seed(42)
    dai = torch.randn(64, r + 16, generator=g, dtype=torch.float16).cuda()
    xn = torch.randn(64, n, generator=g, dtype=torch.float16).cuda()
    z = torch.randn(r, generator=g).cuda()
    bias = torch.randn(n, generator=g).cuda()

    lora = torch.nn.functional.silu(dai[:, :r].float() / hc) - z
    gate = _ref_gemm(lora, w_i8, ws, colsum, True).float() + bias.float()
    ref = torch.sigmoid(gate.view(64, hc, h)) * xn.float().view(64, hc, h)
    ref = ref.sum(1) / hc

    out = torch.ops._rocm_C.rdna_hc_up_gate_mix_prefill_i8(
        dai, w_i8, ws, xn, r, hc, colsum, True, z, bias, 0
    )
    _check(out, ref)


@pytest.mark.parametrize(
    "m,inter",
    [
        (192, 160),  # TP=4 mixed, split-K w1 + D8_I8 w2
        (512, 160),  # TP=4 split-K w1 + D9_I8 w2
        (1024, 160),  # TP=4 single-K w1 + D9_I8 w2
        (192, 640),  # TP=1 D7_I8 w1 + D6_I8 w2
        (320, 640),  # TP=1 D1_I8 w1 + D1_I8 w2
    ],
)
@pytest.mark.parametrize("asym", [False, True])
def test_se_prefill_w8a8_rdna2(m: int, inter: int, asym: bool) -> None:
    """Fused shared-expert W8A8 prefill matches the fp64 quantized oracle."""
    h = 2560
    seed = m * 3 + inter + int(asym)
    w1_i8, s1, cs1 = _quant_weight(2 * inter, h, seed)
    w2_i8, s2, cs2 = _quant_weight(h, inter, seed + 1)
    s1 = (s1.float() * 0.05).half()
    s2 = (s2.float() * 0.05).half()
    g = torch.Generator().manual_seed(seed + 2)
    x = torch.randn(m, h, generator=g, dtype=torch.float16).cuda() * 0.5
    wg = torch.randn(h, generator=g, dtype=torch.float16).cuda() * 0.05

    gu = _ref_gemm(x.float(), w1_i8, s1, cs1, asym).float()
    if inter > 192 or m >= 1024:
        # Single-K w1 materializes fp16 gate_up before fused silu*mul+quant.
        gu = gu.half().float()
    act = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
    down = _ref_gemm(act, w2_i8, s2, cs2, asym).float()
    gate = torch.sigmoid(x.double() @ wg.double()).float()[:, None]
    ref = down * gate

    out = torch.ops._rocm_C.se_prefill_w8a8_rdna2(
        x,
        w1_i8,
        s1,
        None,
        cs1 if asym else None,
        None,
        w2_i8,
        s2,
        None,
        cs2 if asym else None,
        None,
        wg,
        asym,
    )
    d = out.float() - ref
    per_row = d.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-9)
    assert per_row.max().item() < 0.035, per_row.max().item()
    assert d.norm().item() / ref.norm().item() < 0.008


def test_se_prefill_w8a8_shift_and_cudagraph() -> None:
    """Calibrated channel shifts and HIP graph capture/replay stay exact."""
    m, h, inter = 256, 2560, 160
    w1_i8, s1, cs1 = _quant_weight(2 * inter, h, 71)
    w2_i8, s2, cs2 = _quant_weight(h, inter, 72)
    s1 = (s1.float() * 0.05).half()
    s2 = (s2.float() * 0.05).half()
    g = torch.Generator().manual_seed(73)
    x = torch.randn(m, h, generator=g, dtype=torch.float16).cuda() * 0.5
    wg = torch.randn(h, generator=g, dtype=torch.float16).cuda() * 0.05
    z1 = torch.randn(h, generator=g).cuda() * 0.1
    z2 = torch.randn(inter, generator=g).cuda() * 0.1
    b1 = (z1 @ (w1_i8.float() * s1.float()[:, None]).T).half()
    b2 = (z2 @ (w2_i8.float() * s2.float()[:, None]).T).half()

    gu = _ref_gemm(x.float() - z1, w1_i8, s1, cs1, True).float() + b1.float()
    act = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:] - z2
    down = _ref_gemm(act, w2_i8, s2, cs2, True).float() + b2.float()
    gate = torch.sigmoid(x.double() @ wg.double()).float()[:, None]
    ref = down * gate

    eager = torch.ops._rocm_C.se_prefill_w8a8_rdna2(
        x, w1_i8, s1, b1, cs1, z1, w2_i8, s2, b2, cs2, z2, wg, True
    )
    d = eager.float() - ref
    per_row = d.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-9)
    assert per_row.max().item() < 0.025, per_row.max().item()
    assert d.norm().item() / ref.norm().item() < 0.006

    # Capture and replay under HIP graph with distinct inputs
    x_buf = x.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_buf = torch.ops._rocm_C.se_prefill_w8a8_rdna2(
            x_buf, w1_i8, s1, b1, cs1, z1, w2_i8, s2, b2, cs2, z2, wg, True
        )
    x_buf.copy_(x)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_buf, eager)

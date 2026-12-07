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
    torch.accelerator.synchronize()
    assert torch.equal(out_buf, eager)


@pytest.mark.parametrize("m", [64, 192, 256, 320, 448, 512, 1024])
@pytest.mark.parametrize("rot_mode", [0, 64, 65])
@pytest.mark.parametrize("asym", [False, True])
def test_hc_down_up_mix_prefill_i8(m: int, rot_mode: int, asym: bool) -> None:
    """Fused HC down-splitK-silu-rot-quant-up-mix matches oracle and inj_out."""
    from vllm.model_executor.layers import rdna_w8a8_rot as rot

    hc, h, r, n_inj = 4, 2560, 320, 4
    k_down = hc * h  # 10240
    n_down = r + 16  # 336 (padded multiple of 16)
    seed = m * 5 + rot_mode * 3 + int(asym)
    wd_i8, sd, csd = _quant_weight(n_down, k_down, seed)
    sd = (sd.float() * 0.02).half()
    g = torch.Generator().manual_seed(seed + 1)
    wu_raw = torch.randn(k_down, r, generator=g, dtype=torch.float16).cuda().float()
    wu_raw *= 0.05
    wu_rot = rot.rotate(wu_raw, rot_mode) if rot_mode else wu_raw
    su_f = (wu_rot.abs().amax(dim=1) / 127).clamp_min(1e-8)
    wu_i8 = torch.round(wu_rot / su_f[:, None]).clamp_(-127, 127).to(torch.int8)
    su = su_f.half()
    csu = wu_i8.sum(1, dtype=torch.int32)

    xn = torch.randn(m, k_down, generator=g, dtype=torch.float16).cuda() * 0.5
    bd = torch.randn(n_down, generator=g, dtype=torch.float16).cuda() * 0.1
    up_shift = torch.randn(r, generator=g).cuda() * 0.05 if asym else None
    up_bias = torch.randn(k_down, generator=g).cuda() * 0.05 if asym else None

    a_i8, a_sc, a_base = torch.ops._rocm_C.w8a8_quant_act_rdna2(xn, asym, None)
    inj = torch.empty((m, n_inj), dtype=torch.float16, device="cuda")
    out = torch.ops._rocm_C.rdna_hc_down_up_mix_prefill_i8(
        a_i8,
        a_sc,
        a_base,
        wd_i8,
        sd,
        bd,
        csd if asym else None,
        asym,
        wu_i8,
        su,
        xn,
        r,
        hc,
        csu if asym else None,
        asym,
        up_shift,
        up_bias,
        rot_mode,
        inj,
    )

    dai_ref = _ref_gemm(xn.float(), wd_i8, sd, csd, asym).float() + bd.float()
    inj_ref = dai_ref[:, r : r + n_inj]
    lora = torch.nn.functional.silu(dai_ref[:, :r] / hc)
    if up_shift is not None:
        lora = lora - up_shift
    if rot_mode:
        lora = rot.rotate(lora, rot_mode)
    gate = _ref_gemm(lora, wu_i8, su, csu, asym).float()
    if up_bias is not None:
        gate = gate + up_bias.float()
    ref = (torch.sigmoid(gate.view(m, hc, h)) * xn.float().view(m, hc, h)).sum(1) / hc

    _check(out, ref)
    _check(inj, inj_ref)


def test_hc_down_up_mix_prefill_i8_cudagraph() -> None:
    """Fused HC down+up prefill replays identically under HIP graph capture."""
    from vllm.model_executor.layers import rdna_w8a8_rot as rot

    m, hc, h, r, n_inj = 256, 4, 2560, 320, 4
    k_down, n_down = hc * h, r + 16
    wd_i8, sd, csd = _quant_weight(n_down, k_down, 91)
    sd = (sd.float() * 0.02).half()
    wu_i8, su, csu = _quant_weight(k_down, r, 92)
    su = (su.float() * 0.05).half()
    g = torch.Generator().manual_seed(93)
    xn = torch.randn(m, k_down, generator=g, dtype=torch.float16).cuda() * 0.5
    a_i8, a_sc, a_base = torch.ops._rocm_C.w8a8_quant_act_rdna2(xn, True, None)
    inj_eager = torch.empty((m, n_inj), dtype=torch.float16, device="cuda")
    eager = torch.ops._rocm_C.rdna_hc_down_up_mix_prefill_i8(
        a_i8,
        a_sc,
        a_base,
        wd_i8,
        sd,
        None,
        csd,
        True,
        wu_i8,
        su,
        xn,
        r,
        hc,
        csu,
        True,
        None,
        None,
        rot.FULL,
        inj_eager,
    )

    xn_buf = xn.clone()
    a_i8_buf, a_sc_buf, a_base_buf = a_i8.clone(), a_sc.clone(), a_base.clone()
    inj_buf = torch.empty_like(inj_eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_buf = torch.ops._rocm_C.rdna_hc_down_up_mix_prefill_i8(
            a_i8_buf,
            a_sc_buf,
            a_base_buf,
            wd_i8,
            sd,
            None,
            csd,
            True,
            wu_i8,
            su,
            xn_buf,
            r,
            hc,
            csu,
            True,
            None,
            None,
            rot.FULL,
            inj_buf,
        )
    xn_buf.copy_(xn)
    a_i8_buf.copy_(a_i8)
    a_sc_buf.copy_(a_sc)
    a_base_buf.copy_(a_base)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out_buf, eager)
    assert torch.equal(inj_buf, inj_eager)


@pytest.mark.parametrize("m", [192, 256, 320, 448, 512, 1024])
@pytest.mark.parametrize("n", [336, 512, 640, 2560])
@pytest.mark.parametrize("asym", [False, True])
def test_w8a8_skinny_n_and_prequant_parity(m: int, n: int, asym: bool) -> None:
    """Skinny-N split-K and D7_I8 dispatch match oracle and prequant path."""
    k = 2560
    seed = m * 7 + n + int(asym)
    w_i8, s, cs = _quant_weight(n, k, seed)
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(m, k, generator=g, dtype=torch.float16).cuda() * 0.5
    bias = torch.randn(n, generator=g, dtype=torch.float16).cuda() * 0.1

    out_direct = torch.ops._rocm_C.gemm_w8a8_i8_rdna2(
        x, w_i8, s, bias, -1, cs if asym else None, asym, None
    )
    a_i8, a_sc, a_base = torch.ops._rocm_C.w8a8_quant_act_rdna2(x, asym, None)
    out_preq = torch.ops._rocm_C.gemm_w8a8_i8_prequant_act_rdna2(
        a_i8, a_sc, a_base, w_i8, s, bias, -1, cs if asym else None, asym
    )
    assert torch.equal(out_direct, out_preq)
    ref = _ref_gemm(x.float(), w_i8, s, cs, asym).float() + bias.float()
    _check(out_direct, ref)


def test_se_prequant_export_and_cache_invalidation(monkeypatch) -> None:
    """SE exports exact pre-quantized x; rdna_ops cache respects _version."""
    from vllm.model_executor.layers import rdna_ops

    m, h, inter, n_router = 256, 2560, 160, 512
    w1_i8, s1, cs1 = _quant_weight(2 * inter, h, 101)
    w2_i8, s2, cs2 = _quant_weight(h, inter, 102)
    wr_i8, sr, csr = _quant_weight(n_router, h, 103)
    s1 = (s1.float() * 0.05).half()
    s2 = (s2.float() * 0.05).half()
    g = torch.Generator().manual_seed(104)
    x = torch.randn(m, h, generator=g, dtype=torch.float16).cuda() * 0.5
    wg = torch.randn(h, generator=g, dtype=torch.float16).cuda() * 0.05

    x_i8 = torch.empty((m, h), dtype=torch.int8, device="cuda")
    x_sc = torch.empty((m,), dtype=torch.float32, device="cuda")
    x_base = torch.empty((m,), dtype=torch.float32, device="cuda")
    torch.ops._rocm_C.se_prefill_w8a8_rdna2(
        x,
        w1_i8,
        s1,
        None,
        cs1,
        None,
        w2_i8,
        s2,
        None,
        cs2,
        None,
        wg,
        True,
        x_i8,
        x_sc,
        x_base,
    )
    ref_i8, ref_sc, ref_base = torch.ops._rocm_C.w8a8_quant_act_rdna2(x, True, None)
    assert torch.equal(x_i8, ref_i8)
    assert torch.equal(x_sc, ref_sc)
    assert torch.equal(x_base, ref_base)

    monkeypatch.setattr(rdna_ops, "_W8A8_PREFILL_EN", True)
    monkeypatch.setattr(rdna_ops, "_W8A8_ASYM", True)
    rdna_ops._PREQUANT_CACHE.clear()
    dummy = torch.empty((1, 1), dtype=torch.float16, device="cuda")

    _ = rdna_ops._rdna_shared_expert(
        x, dummy, w1_i8, s1, dummy, w2_i8, s2, wg, cs1, cs2
    )
    ck = rdna_ops._prequant_key(x.device)
    assert ck in rdna_ops._PREQUANT_CACHE

    # Router hit pops the single-use entry and matches direct GEMM bit-for-bit.
    router_cached = rdna_ops._rdna_dense_gemm(x, dummy, wr_i8, sr, None, csr)
    assert ck not in rdna_ops._PREQUANT_CACHE
    router_direct = torch.ops._rocm_C.gemm_w8a8_i8_rdna2(
        x, wr_i8, sr, None, -1, csr, True, None
    )
    assert torch.equal(router_cached, router_direct)

    # Multi-consumer dense_gemm caches x and invalidates on in-place mutation.
    r1 = rdna_ops._rdna_dense_gemm(x, dummy, wr_i8, sr, None, csr)
    assert ck in rdna_ops._PREQUANT_CACHE
    r2 = rdna_ops._rdna_dense_gemm(x, dummy, wr_i8, sr, None, csr)
    assert torch.equal(r1, r2)
    x.mul_(2.0)
    r3 = rdna_ops._rdna_dense_gemm(x, dummy, wr_i8, sr, None, csr)
    r3_ref = torch.ops._rocm_C.gemm_w8a8_i8_rdna2(
        x, wr_i8, sr, None, -1, csr, True, None
    )
    assert torch.equal(r3, r3_ref)
    rdna_ops._invalidate_prequant_cache(x.device)
    assert ck not in rdna_ops._PREQUANT_CACHE

    # Must also work under torch.inference_mode() (inference tensors lack _version).
    with torch.inference_mode():
        xi = x.clone()
        _ = rdna_ops._rdna_shared_expert(
            xi, dummy, w1_i8, s1, dummy, w2_i8, s2, wg, cs1, cs2
        )
        assert ck in rdna_ops._PREQUANT_CACHE
        ri = rdna_ops._rdna_dense_gemm(xi, dummy, wr_i8, sr, None, csr)
        assert ck not in rdna_ops._PREQUANT_CACHE
        ri_ref = torch.ops._rocm_C.gemm_w8a8_i8_rdna2(
            xi, wr_i8, sr, None, -1, csr, True, None
        )
        assert torch.equal(ri, ri_ref)
        rdna_ops._invalidate_prequant_cache(xi.device)


@pytest.mark.parametrize("m", [64, 128, 192, 320, 512])
def test_hc_up_mix_prefill_bm64_matches_bm128(monkeypatch, m):
    """BM64/K64 HC-up tile must be bit-identical to BM128/K32 across M."""
    h, r = 512, 320
    w_i8, ws, cs = _quant_weight(4 * h, r, seed=201 + m)
    g = torch.Generator().manual_seed(301 + m)
    dai = torch.randn(m, r + 16, generator=g, dtype=torch.float16).cuda() * 0.5
    xn = torch.randn(m, 4 * h, generator=g, dtype=torch.float16).cuda() * 0.5
    bias = torch.randn(4 * h, generator=g, dtype=torch.float32).cuda() * 0.05

    monkeypatch.setenv("VLLM_RDNA_HC_UP_TILE", "1")
    out_bm128 = torch.ops._rocm_C.rdna_hc_up_gate_mix_prefill_i8(
        dai, w_i8, ws, xn, r, 4, cs, True, None, bias, 65, None
    )
    monkeypatch.setenv("VLLM_RDNA_HC_UP_TILE", "2")
    out_bm64 = torch.ops._rocm_C.rdna_hc_up_gate_mix_prefill_i8(
        dai, w_i8, ws, xn, r, 4, cs, True, None, bias, 65, None
    )
    assert torch.equal(out_bm128, out_bm64)


@pytest.mark.parametrize(
    "m,k", [(16, 1024), (128, 1024), (64, 2048), (64, 4096), (64, 5120)]
)
@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize("use_shift", [False, True])
def test_qsa_gate_mul_quant_and_o_proj(monkeypatch, m, k, asym, use_shift):
    """Native HIP QSA gate*sigmoid fp16, fused quant, and rdna_qsa_gate_o_proj."""
    if not hasattr(torch.ops._rocm_C, "qsa_gate_mul_quant_rdna2"):
        pytest.skip("qsa_gate_mul_quant_rdna2 not built")
    from vllm.model_executor.layers import rdna_ops

    g = torch.Generator().manual_seed(401 + m + k)
    x = torch.randn(m, k, generator=g, dtype=torch.float16).cuda() * 0.5
    gate = torch.randn(m, k, generator=g, dtype=torch.float16).cuda() * 1.5
    shift = (
        torch.randn(k, generator=g, dtype=torch.float32).cuda() * 0.1
        if use_shift
        else None
    )

    ref_f32 = x.float() * torch.sigmoid(gate.float())
    got_f16 = torch.ops._rocm_C.qsa_gate_mul_f16_rdna2(x, gate)
    assert (got_f16.float() - ref_f32.half().float()).abs().max().item() <= 2e-3

    n = 256
    w_i8, ws, cs = _quant_weight(n, k, seed=501 + k)
    yi8, ysc, ybs = torch.ops._rocm_C.qsa_gate_mul_quant_rdna2(x, gate, asym, shift)
    got_gemm = torch.ops._rocm_C.gemm_w8a8_i8_prequant_act_rdna2(
        yi8, ysc, ybs, w_i8, ws, None, -1, cs if asym else None, asym
    )
    shifted = ref_f32 - shift[None, :] if shift is not None else ref_f32
    ref_gemm = _ref_gemm(shifted.double(), w_i8, ws, cs, asym)
    rel = (got_gemm.double() - ref_gemm).abs().amax(dim=1) / ref_gemm.abs().amax(
        dim=1
    ).clamp_min(1e-6)
    assert rel.max().item() < ROW_RTOL
    assert rel.mean().item() < MEAN_RTOL

    if k == 1024 and asym and not use_shift:
        monkeypatch.setattr(rdna_ops, "_W8A8_PREFILL_EN", True)
        monkeypatch.setattr(rdna_ops, "_W8A8_ASYM", True)
        dummy = torch.empty((1, 1), dtype=torch.float16, device="cuda")
        out_op = torch.ops.vllm.rdna_qsa_gate_o_proj(
            x, gate, dummy, w_i8, ws, None, cs, ""
        )
        assert out_op.shape == (m, n)
        if m >= 64:
            assert torch.equal(out_op, got_gemm)
        else:
            ref_dec = torch.nn.functional.linear(
                got_f16, (w_i8.float() * ws.float()[:, None]).half()
            )
            rel_dec = (out_op.float() - ref_dec.float()).abs().max().item() / max(
                ref_dec.float().abs().max().item(), 1e-6
            )
            assert rel_dec < 2e-2

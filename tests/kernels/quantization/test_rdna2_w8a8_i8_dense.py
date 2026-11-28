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

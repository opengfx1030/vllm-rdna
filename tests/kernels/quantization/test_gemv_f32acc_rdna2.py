# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gemv_f32acc_rdna2 (gfx10x bf16/fp16 skinny GEMM, fixed-order fp32 FMA).

Checked against an fp64 reference for every shape class the dispatchers send it
(dense decode projections, MoE router, LM-head-sized N, K not a multiple of the
256-element lane stride), plus the two properties the kernel exists for:
bit-identical output run to run, and row m independent of the row count M.
"""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("gemv_f32acc_rdna2 is ROCm-only", allow_module_level=True)

import vllm._custom_ops  # noqa: E402, F401  (loads _rocm_C)
from vllm.platforms.rocm import on_gfx10x  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (
        on_gfx10x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "gemv_f32acc_rdna2")
    ),
    reason="Requires gfx10x with gemv_f32acc_rdna2",
)

DTYPES = [torch.bfloat16, torch.float16]
# (N, K): routers 256 x 4096 (V4) and 384 x 5120 (V4.1); dense 4096 x 4096,
# 1152 x 5120 and 1024 x 4096;
# small N (one block); N past both NR thresholds on a 72-CU part; K with a
# partial last 256-element stride; LM-head-like N.
SHAPES = [
    (256, 4096),
    (384, 5120),
    (1152, 5120),
    (4096, 4096),
    (1024, 4096),
    (300, 1032),
    (5000, 512),
    (12288, 2048),
    (62080, 256),
]


def _inputs(M, N, K, dtype, with_bias, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(M, K, dtype=dtype, device="cuda", generator=g)
    w = torch.randn(N, K, dtype=dtype, device="cuda", generator=g) * 0.05
    b = torch.randn(N, dtype=dtype, device="cuda", generator=g) if with_bias else None
    return x, w, b


def _ref64(x, w, b):
    ref = x.double() @ w.double().t()
    return ref + b.double() if b is not None else ref


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("out_fp32", [False, True])
@pytest.mark.parametrize("M", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("N, K", SHAPES)
@pytest.mark.parametrize("with_bias", [False, True])
def test_gemv_f32acc_rdna2_vs_fp64(dtype, out_fp32, M, N, K, with_bias):
    x, w, b = _inputs(M, N, K, dtype, with_bias)
    y = torch.ops._rocm_C.gemv_f32acc_rdna2(x, w, b, out_fp32)
    assert y.shape == (M, N)
    assert y.dtype == (torch.float32 if out_fp32 else dtype)
    ref = _ref64(x, w, b)
    # The stock path for the same output dtype: fp32 GEMM for fp32 logits,
    # the dtype's own GEMM (rocBLAS) otherwise.
    if out_fp32:
        stock = torch.nn.functional.linear(
            x.float(), w.float(), b.float() if b is not None else None
        )
    else:
        stock = torch.nn.functional.linear(x, w, b)
    err = (y.double() - ref).abs().max().item()
    err_stock = (stock.double() - ref).abs().max().item()
    print(
        f"gemv_f32acc_rdna2 {dtype} out_fp32={out_fp32} M={M} N={N} K={K} "
        f"bias={with_bias}: worst |err| {err:.3e} (stock {err_stock:.3e})"
    )
    assert err <= 2 * err_stock + 1e-5, (err, err_stock)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("out_fp32", [False, True])
@pytest.mark.parametrize("N, K", [(256, 4096), (12288, 2048)])
def test_gemv_f32acc_rdna2_run_to_run_bit_identical(dtype, out_fp32, N, K):
    x, w, b = _inputs(8, N, K, dtype, True)
    first = torch.ops._rocm_C.gemv_f32acc_rdna2(x, w, b, out_fp32)
    for _ in range(20):
        again = torch.ops._rocm_C.gemv_f32acc_rdna2(x, w, b, out_fp32)
        assert torch.equal(first.view(torch.int8), again.view(torch.int8))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("out_fp32", [False, True])
@pytest.mark.parametrize("N, K", [(384, 5120), (5000, 512), (12288, 2048)])
def test_gemv_f32acc_rdna2_batch_invariant(dtype, out_fp32, N, K):
    """Row m of an M-row call is bit-equal to the same row computed alone."""
    x, w, b = _inputs(8, N, K, dtype, True, seed=1)
    for M in range(1, 9):
        y = torch.ops._rocm_C.gemv_f32acc_rdna2(x[:M].contiguous(), w, b, out_fp32)
        for m in range(M):
            solo = torch.ops._rocm_C.gemv_f32acc_rdna2(
                x[m : m + 1].contiguous(), w, b, out_fp32
            )
            assert torch.equal(y[m : m + 1].view(torch.int8), solo.view(torch.int8))


def test_gemv_f32acc_rdna2_rejects_bad_inputs():
    x, w, _ = _inputs(9, 256, 512, torch.bfloat16, False)
    with pytest.raises(RuntimeError, match="M must be 1..8"):
        torch.ops._rocm_C.gemv_f32acc_rdna2(x, w, None, False)
    with pytest.raises(RuntimeError, match="both bf16 or both fp16"):
        torch.ops._rocm_C.gemv_f32acc_rdna2(x[:2], w.half(), None, False)
    with pytest.raises(RuntimeError, match="K % 8"):
        torch.ops._rocm_C.gemv_f32acc_rdna2(
            x[:2, :12].contiguous(), w[:, :12].contiguous(), None, False
        )

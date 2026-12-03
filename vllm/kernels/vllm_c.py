# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

import torch
from torch import Tensor

from vllm import ir
from vllm.platforms import current_platform

current_platform.import_kernels()

CUDA_ALIKE = current_platform.is_cuda_alike()
"""Most kernels in this file are supported on all CUDA-alike platforms."""
IS_ROCM = current_platform.is_rocm()
"""ROCm needs shape normalization before calling some vLLM C kernels."""
GPGPU_DEVICE = CUDA_ALIKE or current_platform.is_xpu()

# Opt-in ROCm fixed-block-dim RMSNorm for RDNA batch invariance across
# M < 256 vs M >= 256 (avoids _C.rms_norm's M == 256 reduction-width switch).
_RDNA_ROCM_RMS_NORM = IS_ROCM and os.environ.get("VLLM_RDNA_ROCM_RMS_NORM", "0") == "1"


def _can_use_rocm_rms_norm(
    op_name: str,
    x: Tensor,
    weight: Tensor | None,
    residual: Tensor | None = None,
) -> bool:
    """Return True when the opt-in ROCm fixed-width RMSNorm op applies."""
    return (
        _RDNA_ROCM_RMS_NORM
        and x.is_cuda
        and x.numel() > 0
        and x.dtype == torch.float16
        and weight is not None
        and weight.dim() == 1
        and weight.dtype == torch.float16
        and (residual is None or (residual.is_cuda and residual.dtype == torch.float16))
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, op_name)
    )


rms_no_var_size = lambda x, weight, epsilon, variance_size=None: (
    variance_size is None and (weight is None or weight.dtype == x.dtype)
)
"""vLLM kernel requires no variance_size override and matching input/weight dtype."""


@ir.ops.rms_norm.register_impl(
    "vllm_c", supports_args=rms_no_var_size, supported=GPGPU_DEVICE
)
def rms_norm(
    x: Tensor, weight: Tensor | None, epsilon: float, variance_size: int | None = None
) -> Tensor:
    assert variance_size is None
    if _can_use_rocm_rms_norm("rms_norm", x, weight):
        assert weight is not None
        original_shape = x.shape
        x_2d = x.reshape(-1, original_shape[-1]).contiguous()
        output = torch.empty(x_2d.shape, device=x_2d.device, dtype=x_2d.dtype)
        torch.ops._rocm_C.rms_norm(output, x_2d, weight.contiguous(), epsilon)
        return output.reshape(original_shape)

    # ROCm's vLLM C RMSNorm kernel operates on contiguous 2D tensors.
    # Higher-rank callers still normalize over the last dimension, so flatten
    # all leading dims. reshape handles strided views from q/k/v splits.
    if IS_ROCM and (x.dim() > 2 or not x.is_contiguous()):
        original_shape = x.shape
        x = x.reshape(-1, original_shape[-1])
        # empty_like preserves the strides of transposed inputs, but the
        # libtorch-stable kernel requires a contiguous output tensor.
        output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        torch.ops._C.rms_norm(output, x, weight, epsilon)
        return output.reshape(original_shape)

    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    torch.ops._C.rms_norm(output, x, weight, epsilon)
    return output


rms_add_no_var_size = lambda x, x_residual, weight, epsilon, variance_size=None: (
    variance_size is None and (weight is None or weight.dtype == x.dtype)
)
"""vLLM Kernel does not support variance_size parameter and requires
matching input/weight dtype."""


@ir.ops.fused_add_rms_norm.register_impl(
    "vllm_c",
    supports_args=rms_add_no_var_size,
    supported=GPGPU_DEVICE,
    inplace=True,
)
def fused_add_rms_norm(
    x: Tensor,
    x_residual: Tensor,
    weight: Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> tuple[Tensor, Tensor]:
    assert variance_size is None
    if IS_ROCM and (not x.is_contiguous() or not x_residual.is_contiguous()):
        output, residual = ir.ops.fused_add_rms_norm.impls["native"].impl_fn(
            x, x_residual, weight, epsilon
        )
        x.copy_(output)
        x_residual.copy_(residual)
        return x, x_residual

    if _can_use_rocm_rms_norm("fused_add_rms_norm", x, weight, x_residual):
        assert weight is not None
        original_shape = x.shape
        x_2d = x.view(-1, original_shape[-1])
        r_2d = x_residual.view(-1, original_shape[-1])
        torch.ops._rocm_C.fused_add_rms_norm(x_2d, r_2d, weight.contiguous(), epsilon)
        return x, x_residual

    # ROCm's vLLM C RMSNorm kernel operates on contiguous 2D tensors.
    # Higher-rank callers still normalize over the last dimension, so flatten
    # all leading dims.
    if IS_ROCM and x.dim() > 2:
        original_shape = x.shape
        x = x.view(-1, original_shape[-1])
        x_residual = x_residual.view(-1, original_shape[-1])
        torch.ops._C.fused_add_rms_norm(x, x_residual, weight, epsilon)
        return x.view(original_shape), x_residual.view(original_shape)

    torch.ops._C.fused_add_rms_norm(x, x_residual, weight, epsilon)
    return x, x_residual

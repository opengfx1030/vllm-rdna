# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA2 Wave32 HYV4-Flash iHC wrappers (zero Triton on hot path)."""

import torch

from vllm import _custom_ops as ops
from vllm.models.hy_v4.amd.hc import HYV4HCHeadLayer, HYV4HCLayer

HYV4FlashHCLayer = HYV4HCLayer
HYV4FlashHCHeadLayer = HYV4HCHeadLayer


def ihc_post(
    x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor
) -> torch.Tensor:
    return ops.hy4_ihc_post_rdna2(x, residual, post)


def ihc_boundary(
    residual: torch.Tensor,
    prev_x: torch.Tensor | None,
    prev_post: torch.Tensor | None,
    hc_layer: HYV4HCLayer,
    rms_norm: torch.nn.Module | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pre = hc_layer.hc_pre
    empty_f16 = residual.new_empty(0)
    empty_f32 = residual.new_empty(0, dtype=torch.float32)
    px = empty_f16 if prev_x is None else prev_x
    pp = empty_f32 if prev_post is None else prev_post
    rw = empty_f16 if rms_norm is None else rms_norm.weight
    res_active, norm_out, next_post = ops.hy4_ihc_boundary_rdna2(
        residual,
        px,
        pp,
        pre.hc_fn.weight,
        pre.hc_scale,
        pre.hc_base,
        rw,
        float(pre.layernorm_epsilon),
        float(pre.hc_eps),
        float(pre.magnitude),
    )
    return res_active, norm_out, next_post


def ihc_head(hc_head_layer: HYV4HCHeadLayer, x: torch.Tensor) -> torch.Tensor:
    return ops.hy4_ihc_head_rdna2(
        x,
        hc_head_layer.hc_head_fn.weight,
        hc_head_layer.hc_head_scale,
        hc_head_layer.hc_head_base,
        float(hc_head_layer.config.rms_norm_eps),
        float(hc_head_layer.hc_eps),
    )

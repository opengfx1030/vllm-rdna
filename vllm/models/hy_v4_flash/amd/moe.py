# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HYV4-Flash latent experts & sandwich post-norms on ROCm RDNA2."""

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers import rdna_dense_int8
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
from vllm.models.hy_v4.nvidia.moe import HYV4FeedForward, HYV4MoEFused
from vllm.models.hy_v4_flash.configs import HYV4FlashConfig


def _defers_allreduce(config: HYV4FlashConfig) -> bool:
    """Whether the MLP leaves its output TP-partial for the sandwich norm to
    reduce in a fused all-reduce + RMSNorm."""
    parallel_config = get_current_vllm_config().parallel_config
    return bool(
        config.sandwich_norm
        and not parallel_config.enable_expert_parallel
        and not parallel_config.use_sequence_parallel_moe
    )


def _post_norm(norm: RMSNorm | None, x: torch.Tensor, reduce: bool) -> torch.Tensor:
    if norm is None:
        return x
    if not reduce:
        return norm(x)
    out = fused_allreduce_rms_norm(x, None, norm)
    return out[0] if isinstance(out, tuple) else out


class HYV4FlashFeedForward(HYV4FeedForward):
    def __init__(
        self,
        config: HYV4FlashConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        self.defer_allreduce = _defers_allreduce(config)
        super().__init__(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config,
            reduce_results=not self.defer_allreduce,
            prefix=prefix,
        )
        self.post_fc2_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.sandwich_norm
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _post_norm(self.post_fc2_norm, super().forward(x), self.defer_allreduce)


class HYV4FlashMoE(HYV4MoEFused):
    def __init__(
        self,
        config: HYV4FlashConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        latent = config.routed_expert_hidden_size
        down: nn.Module | None = None
        up: nn.Module | None = None
        if latent is not None:
            down = ReplicatedLinear(
                config.hidden_size,
                latent,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.routed_expert_down_proj",
            )
            up = ReplicatedLinear(
                latent,
                config.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.routed_expert_up_proj",
            )
            up_uses_dense_i8 = rdna_dense_int8.enabled() and (
                not rdna_dense_int8._is_excluded(f"{prefix}.routed_expert_up_proj")
            )
            up.reduce_commutative = (
                isinstance(up.quant_method, UnquantizedLinearMethod)
                and not up_uses_dense_i8
            )
        defer_allreduce = _defers_allreduce(config) and (
            up is None or up.reduce_commutative
        )
        super().__init__(
            config,
            quant_config=quant_config,
            prefix=prefix,
            routed_hidden_size=latent,
            routed_input_transform=down,
            routed_output_transform=up,
            reduce_results=not defer_allreduce,
        )
        self.defer_allreduce = defer_allreduce
        self.routed_expert_down_proj = down
        self.routed_expert_up_proj = up
        self.combine_output_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.sandwich_norm
            else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_2d = hidden_states.view(-1, hidden_states.shape[-1])
        if (
            self.gate.weight.dtype == torch.float32
            and getattr(self.gate, "bias", None) is None
            and hasattr(torch.ops._rocm_C, "hy4_linear_f32_rdna2")
        ):
            router_logits = ops.hy4_linear_f32_rdna2(hidden_2d, self.gate.weight)
        else:
            router_logits, _ = self.gate(hidden_2d)
        routed = self.experts(hidden_states=hidden_2d, router_logits=router_logits)
        return _post_norm(
            self.combine_output_norm,
            routed.view(orig_shape),
            self.defer_allreduce,
        )

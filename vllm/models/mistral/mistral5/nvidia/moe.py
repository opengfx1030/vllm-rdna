# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Latent shortcut MoE with clamped squared-ReLU activation for Mistral 5."""

import os

from collections.abc import Callable
from functools import partial
from typing import Literal, assert_never

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.config import VllmConfig
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.models.mistral.mistral5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral5.nvidia.sp_residual import local_router_logits
from vllm.models.mistral.mistral5.nvidia.wide_residual import WideResidualReadout
from vllm.triton_utils import tl, triton

RouterBiasSpace = Literal["logit", "score"]

_INT64_MIN = tl.constexpr(-(2**63))


@triton.jit(do_not_specialize=["logits_stride", "routed_scale"])
def _sigmoid_bias_topk_kernel(
    logits_ptr: tl.tensor,
    bias_ptr: tl.tensor,
    topk_weights_ptr: tl.tensor,
    topk_ids_ptr: tl.tensor,
    is_padding_ptr: tl.tensor,
    logits_stride: tl.tensor,
    routed_scale: tl.tensor,
    NUM_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    BIAS_ON_LOGITS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BITONIC: tl.constexpr,
    HAS_PADDING: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * logits_stride
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < NUM_EXPERTS
    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0)
    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0)
    keys = logits + bias if BIAS_ON_LOGITS else tl.sigmoid(logits) + bias
    keys = tl.where(keys != keys, float("inf"), keys)
    bits = keys.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    packed = tl.where(col_mask, packed, _INT64_MIN)

    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOPK
    if BITONIC:
        top = tl.topk(packed, BLOCK_K)
        topk_ids = (BLOCK_E - 1 - (top & 0x7FFFFFFF)).to(tl.int32)
    else:
        topk_ids = tl.zeros((BLOCK_K,), dtype=tl.int32)
        for k in tl.static_range(TOPK):
            best = tl.max(packed, axis=0)
            packed = tl.where(packed == best, _INT64_MIN, packed)
            best_id = (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32)
            topk_ids = tl.where(k_cols == k, best_id, topk_ids)

    weights = tl.load(row_ptr + topk_ids, mask=k_mask, other=0.0)
    weights = tl.where(k_mask, tl.sigmoid(weights), 0.0)
    weights = weights / tl.sum(weights, axis=0) * routed_scale
    if HAS_PADDING:
        is_padding = tl.load(is_padding_ptr + row)
        topk_ids = tl.where(is_padding, -1, topk_ids)
        weights = tl.where(is_padding, 0.0, weights)
    tl.store(topk_ids_ptr + row * TOPK + k_cols, topk_ids, mask=k_mask)
    tl.store(topk_weights_ptr + row * TOPK + k_cols, weights, mask=k_mask)


def sigmoid_bias_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid routing with load-balancing bias (logit or score space)."""
    num_tokens, num_experts = logits.shape
    assert bias.shape == (num_experts,), f"{bias.shape=} for {num_experts=}"
    assert logits.dtype == bias.dtype == torch.float32, (
        f"Expected float32 router logits and bias, got {logits.dtype=}, {bias.dtype=}"
    )
    assert 0 < topk <= num_experts, f"{topk=} for {num_experts=}"
    assert logits.stride(1) == 1 and bias.is_contiguous()
    topk_weights = torch.empty(
        num_tokens, topk, dtype=torch.float32, device=logits.device
    )
    topk_ids = torch.empty(num_tokens, topk, dtype=torch.int32, device=logits.device)
    match bias_space:
        case "logit":
            bias_on_logits = True
        case "score":
            bias_on_logits = False
        case _:
            assert_never(bias_space)
    if num_tokens > 0:
        bitonic, num_warps = (True, 4) if num_tokens <= 256 else (False, 1)
        _sigmoid_bias_topk_kernel[(num_tokens,)](
            logits,
            bias,
            topk_weights,
            topk_ids,
            is_padding,
            logits.stride(0),
            routed_scale,
            NUM_EXPERTS=num_experts,
            TOPK=topk,
            BIAS_ON_LOGITS=bias_on_logits,
            BLOCK_E=triton.next_power_of_2(num_experts),
            BLOCK_K=max(triton.next_power_of_2(topk), 2),
            BITONIC=bitonic,
            HAS_PADDING=is_padding is not None,
            num_warps=num_warps,
        )
    return topk_weights, topk_ids


def sigmoid_bias_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    router_biases: torch.Tensor | None,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Custom routing function for `FusedMoEFactory` matching Mistral 5 training."""
    del hidden_states
    assert renormalize, "Mistral 5 sigmoid routing always renormalizes top-k weights"
    if is_padding is None:
        is_padding = get_moe_padding_mask(gating_output.shape[0])
    if router_biases is not None and gating_output.is_cuda:
        return sigmoid_bias_topk(
            gating_output,
            router_biases,
            topk,
            routed_scale,
            bias_space,
            is_padding=is_padding,
        )
    logits = gating_output.float()
    scores = torch.sigmoid(logits)
    if router_biases is not None:
        bias = router_biases.float()
        keys = logits + bias if bias_space == "logit" else scores + bias
    else:
        keys = scores
    topk_ids = torch.topk(keys, k=topk, dim=-1).indices.to(torch.int32)
    topk_weights = scores.gather(1, topk_ids.long())
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True) * routed_scale
    if is_padding is not None:
        topk_ids = topk_ids.masked_fill(is_padding[:, None], -1)
        topk_weights = topk_weights.masked_fill(is_padding[:, None], 0.0)
    return topk_weights, topk_ids


# Ticket 06: host-RAM expert offload is the mandatory residency default for
# the mistral5 MXFP4 RDNA2 lane (ticket 02 arithmetic: 46.22 GiB of routed
# experts against a 44.88 GiB post-trunk budget — offload is not optional).
# The expert-cache gate only fires when
# additional_config["rocm_mono_decode"]["expert_cache_slots"] is set, and
# mistral5 has no CLI additional_config wiring, so the default is injected
# here before the experts are built. An explicit additional_config value
# (including 0 = off) always wins; VLLM_MISTRAL5_MOE_OFFLOAD_SLOTS reshapes
# the default when the knob is unset. 80 mirrors the Qwen4 flashnext-offload
# recipe's EXPERT_SLOTS default and stays inside the rank-local expert count
# at TP=2 (256 local experts). The default is injected only where the gate
# can fire — ROCm + gfx10x, the RDNA2 offload lane
# (_mistral5_offload_supported_here) — because elsewhere the gate would only
# reject it; an explicit knob still wins on every platform.
_MISTRAL5_DEFAULT_OFFLOAD_SLOTS = 80


def _mistral5_offload_supported_here() -> bool:
    """Whether the expert-cache gate can stage experts on this process.

    Mirrors the loading gate's platform precondition
    (``rdna_expert_cache.cpu_weight_context``): host-offload staging is an
    RDNA2-lane feature (ROCm + gfx10x, where the oracle resolves the
    MXF4_RDNA2 backend). Injecting the default anywhere else could only
    produce a gate rejection, so the default is injected only where it can
    take effect; an explicit ``additional_config`` knob still wins
    everywhere — the gate itself validates it fail-closed.
    """
    from vllm.platforms import current_platform
    from vllm.platforms.rocm import on_gfx10x

    return current_platform.is_rocm() and on_gfx10x()


def _resolve_mistral5_offload_slots() -> int:
    """Resolve the offload default; the env var is the escape hatch."""
    raw = os.environ.get("VLLM_MISTRAL5_MOE_OFFLOAD_SLOTS", "").strip()
    if not raw:
        return _MISTRAL5_DEFAULT_OFFLOAD_SLOTS
    try:
        slots = int(raw)
    except ValueError:
        raise ValueError(
            f"VLLM_MISTRAL5_MOE_OFFLOAD_SLOTS must be an integer, got {raw!r}"
        ) from None
    if slots < 0:
        raise ValueError(
            f"VLLM_MISTRAL5_MOE_OFFLOAD_SLOTS must be >= 0, got {slots}"
        )
    return slots


def _inject_mistral5_moe_offload_default(
    vllm_config: VllmConfig, num_experts: int
) -> None:
    """Default the expert-cache knob for the mistral5 MXFP4 RDNA2 lane.

    Runs before the experts' ``RoutedExperts.__init__`` reads the knob, so
    the loading gate (``rdna_expert_cache.cpu_weight_context``) stages the
    weights host-side on every mistral5 load unless the deployment sets the
    knob explicitly (``0`` disables offload). A nonzero default is validated
    against the rank-local expert count (mirroring the Qwen4 mono-kernel
    ``slots <= 512 // TP`` class constraint); idempotent across layers.
    Non-RDNA2 processes get no default (the gate could only reject it).
    """
    extra = getattr(vllm_config, "additional_config", None)
    if not isinstance(extra, dict):
        return
    if not _mistral5_offload_supported_here():
        return  # offload is an RDNA2-gate feature; leave the knob unset
    mono = extra.setdefault("rocm_mono_decode", {})
    if not isinstance(mono, dict) or "expert_cache_slots" in mono:
        return  # an explicit deployment knob wins, 0 included
    slots = _resolve_mistral5_offload_slots()
    if slots:
        parallel = getattr(vllm_config, "parallel_config", None)
        tp_size = int(getattr(parallel, "tensor_parallel_size", 1) or 1)
        local_experts = num_experts // tp_size
        if slots > local_experts:
            raise ValueError(
                f"mistral5 expert-cache offload wants {slots} slots but only "
                f"{local_experts} experts are rank-local (TP={tp_size}); set "
                "VLLM_MISTRAL5_MOE_OFFLOAD_SLOTS or the additional_config knob"
            )
    mono["expert_cache_slots"] = slots


class MistralLatentMoE(nn.Module):
    """Shortcut latent MoE with clamped squared-ReLU routed & shared experts."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        prefix: str,
        reduce_results: bool = True,
        has_shortcut: bool = True,
        uses_wide_residual: bool = True,
    ) -> None:
        super().__init__()
        quant_config = vllm_config.quant_config
        hidden_size = config.hidden_size
        latent_size = config.moe_latent_size
        num_experts = config.n_routed_experts
        num_shared = config.n_shared_experts
        clamp_scale = config.activation_tanh_clamp_scale

        self.shortcut_wide_residual = (
            WideResidualReadout(config.num_residual_streams)
            if uses_wide_residual
            else None
        )
        self.shortcut_norm = (
            RMSNorm(hidden_size, eps=config.rms_norm_eps) if has_shortcut else None
        )

        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix=f"{prefix}.gate",
        )
        self.router_biases: nn.Parameter | None = (
            nn.Parameter(torch.empty(num_experts, dtype=torch.float32))
            if getattr(config, "use_load_balancing_bias", True)
            else None
        )
        self.routed_expert_down_proj = ReplicatedLinear(
            hidden_size,
            latent_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.routed_expert_down_proj",
        )
        self.routed_expert_norm = RMSNorm(latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = ReplicatedLinear(
            latent_size,
            hidden_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.routed_expert_up_proj",
        )

        scoring_func = getattr(config, "scoring_func", "sigmoid")
        routed_scale = getattr(config, "routed_scaling_factor", 1.0)
        bias_space: RouterBiasSpace = getattr(config, "router_bias_space", "logit")
        score_bias: torch.Tensor | None
        routing_function: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None
        if scoring_func == "sigmoid":
            score_bias = None
            routing_function = partial(
                sigmoid_bias_routing,
                router_biases=self.router_biases,
                routed_scale=routed_scale,
                bias_space=bias_space,
            )
        else:
            assert bias_space == "score", f"{bias_space=} needs sigmoid scores"
            score_bias, routing_function = self.router_biases, None

        _inject_mistral5_moe_offload_default(vllm_config, num_experts)

        self.experts = FusedMoEFactory(
            num_experts=num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=latent_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scale,
            e_score_correction_bias=score_bias,
            custom_routing_function=routing_function,
            activation=MoEActivation.CLAMPED_RELU2_NO_MUL.value,
            activation_clamped_relu2_limit=clamp_scale,
            ckpt_names=("w1", "w2", None),
            routed_scale_mode=RoutedScaleMode.ROUTER,
            router_logits_dtype=torch.float32,
            reduce_results=True,
        )
        self.shared_experts = ClampedReLU2FeedForward(
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size * num_shared,
            clamp_scale=clamp_scale,
            quant_config=quant_config,
            prefix=f"{prefix}.shared_experts",
            reduce_results=reduce_results,
        )

    def forward(
        self,
        ffn_input: torch.Tensor | QuantizedActivation,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
        *,
        scatter: Callable[[torch.Tensor], torch.Tensor] | None = None,
        gather_routed: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if gather_routed is not None:
            router_logits = local_router_logits(self.gate, router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)
            routed_input = gather_routed(routed_input)
        else:
            router_logits, _ = self.gate(router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)
        routed_output = self.experts(routed_input, router_logits)
        if scatter is not None:
            routed_output = scatter(routed_output)
        routed_output = self.routed_expert_norm(routed_output)
        routed_output, _ = self.routed_expert_up_proj(routed_output)
        shared_output = self.shared_experts(ffn_input)
        return routed_output, shared_output

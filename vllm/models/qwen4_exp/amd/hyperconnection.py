# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities for the AMD model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This AMD variant
delays each HC combine to the following HC mix boundary. HC glue kernels,
including fused combine+RMSNorm, live in ``ops/hc.py``; projections remain
standard vLLM Linear modules.

Hidden states between layers have shape ``[..., HC*HS]`` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

import os

import torch
from torch import nn

from vllm.logger import init_logger

# Eager registration of torch.ops.vllm.rdna_* (see rdna_dense_int8.py): a
# compile-cache hit runs the cached graph before lazy imports would execute.
from vllm.model_executor.layers import rdna_ops  # noqa: F401
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.models.utils import maybe_prefix

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from .ops.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------


def _rdna_weight(layer):
    """(weight, scale) for the fused decode kernels: int8 shadow if present."""
    w8 = getattr(layer, "weight_i8", None)
    if w8 is not None:
        return w8, layer.weight_i8_scale
    return layer.weight, None


def _rdna_fused_ok(x: torch.Tensor) -> bool:
    # static gate only (platform + env); the decode/prefill choice is runtime
    from vllm.platforms import current_platform

    if not current_platform.is_rocm() or x.dtype != torch.float16:
        return False
    return os.getenv("VLLM_RDNA_FUSED_HC", "1") == "1"


def fill_hc_alignment_padding(model: nn.Module) -> None:
    """Zero the alignment rows of every merged HC down/inject projection.

    No checkpoint tensor maps to the padding shard, so mark it as loaded for
    the loader's per-shard completeness check.
    """
    for module in model.modules():
        if isinstance(module, GatedResidual) and module.pad_size:
            layer = module.input_mix_weight_down_block_inject
            with torch.no_grad():
                layer.weight[-module.pad_size :].zero_()
            layer.validate_shard_id(2, layer.weight)


class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    ``combine_and_mix()`` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output and an injection,
    it fuses their residual combine with the RMSNorm. Final mixers use
    ``use_combine=False`` and do not produce a new injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules (merged replicated linear for down+inject), so
    GEMM dispatch (e.g. the low-latency skinny GEMM) applies through the
    standard quant_method mechanism.
    """

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hc_lowrank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is physically padded to 16 rows for
        # alignment and efficient backend dispatch.
        self.pad_size = (-(self.hc_lowrank + self.hc_count)) % 16 if use_combine else 0
        if use_combine:
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                [self.hc_lowrank, self.hc_count]
                + ([self.pad_size] if self.pad_size else []),
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                return_bias=False,
                disable_tp=True,
            )
        else:
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                self.hc_lowrank,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        self.input_mix_weight_up = ReplicatedLinear(
            self.hc_lowrank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        if _rdna_fused_ok(xn):
            # T46 (gfx1030): one opaque op; decode (M <= 8) runs two fused
            # kernels (down+inject GEMV with silu, up GEMV + sigmoid + gated
            # mean), prefill runs the torch sequence inside the op.
            from vllm.model_executor.layers import rdna_ops  # noqa: F401

            lin = (
                self.input_mix_weight_down_block_inject
                if self.use_combine
                else self.input_mix_weight_down
            )
            up = self.input_mix_weight_up
            block_input, inj = torch.ops.vllm.rdna_hc_mix(
                xn,
                lin.weight,
                getattr(lin, "weight_i8", None),
                getattr(lin, "weight_i8_scale", None),
                up.weight,
                getattr(up, "weight_i8", None),
                getattr(up, "weight_i8_scale", None),
                self.hc_lowrank,
                self.hc_count,
                getattr(lin, "weight_i8_colsum", None),
                getattr(up, "weight_i8_colsum", None),
            )
            injection = inj if self.use_combine else None
            if os.environ.get("VLLM_HC_NAN_DEBUG") == "1" and not (
                torch.cuda.is_current_stream_capturing()
            ):
                try:
                    if bool(torch.isnan(block_input).any().item()):
                        logger.warning("[hc-nan] BLOCK_INPUT nan=True")
                except Exception:
                    pass
            return hidden_states, block_input, injection

        if self.use_combine:
            # produce injection logits for combine
            split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
            injection = injection.contiguous()
        else:
            lowrank = self.input_mix_weight_down(xn)
            injection = None

        lowrank = hc_silu(lowrank, self.hc_count)
        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        ``hidden_states`` is the multi-stream state from before the pending
        block's mix. Its combine with ``block_output`` is fused with this
        module's input RMSNorm.
        """
        if _rdna_fused_ok(hidden_states) and os.environ.get("VLLM_HC_NAN_DEBUG") != "1":
            from vllm.model_executor.layers import rdna_ops  # noqa: F401

            lin = (
                self.input_mix_weight_down_block_inject
                if self.use_combine
                else self.input_mix_weight_down
            )
            up = self.input_mix_weight_up
            hidden_states, block_input, inj = torch.ops.vllm.rdna_hc_combine_mix(
                hidden_states,
                prev_block_output,
                prev_injection,
                self.hc_norm.weight,
                self.config.rms_norm_eps,
                lin.weight,
                getattr(lin, "weight_i8", None),
                getattr(lin, "weight_i8_scale", None),
                up.weight,
                getattr(up, "weight_i8", None),
                getattr(up, "weight_i8_scale", None),
                self.hc_lowrank,
                self.hc_count,
                getattr(lin, "weight_i8_colsum", None),
                getattr(up, "weight_i8_colsum", None),
                getattr(lin, "prefix", ""),
                getattr(up, "prefix", ""),
            )
            injection = inj if self.use_combine else None
            return hidden_states, block_input, injection

        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        if os.environ.get("VLLM_HC_NAN_DEBUG") == "1" and not (
            torch.cuda.is_current_stream_capturing()
        ):
            try:
                _xn_nan = bool(torch.isnan(xn).any().item())
                _hs_nan = bool(torch.isnan(hidden_states).any().item())
                if _xn_nan or _hs_nan:
                    logger.warning(
                        "[hc-nan] xn_nan=%s hidden_states_nan=%s", _xn_nan, _hs_nan
                    )
            except Exception:
                pass

        if _rdna_fused_ok(xn):
            # T46 (gfx1030): one opaque op; decode (M <= 8) runs two fused
            # kernels (down+inject GEMV with silu, up GEMV + sigmoid + gated
            # mean), prefill runs the torch sequence inside the op.
            from vllm.model_executor.layers import rdna_ops  # noqa: F401

            lin = (
                self.input_mix_weight_down_block_inject
                if self.use_combine
                else self.input_mix_weight_down
            )
            up = self.input_mix_weight_up
            block_input, inj = torch.ops.vllm.rdna_hc_mix(
                xn,
                lin.weight,
                getattr(lin, "weight_i8", None),
                getattr(lin, "weight_i8_scale", None),
                up.weight,
                getattr(up, "weight_i8", None),
                getattr(up, "weight_i8_scale", None),
                self.hc_lowrank,
                self.hc_count,
                getattr(lin, "weight_i8_colsum", None),
                getattr(up, "weight_i8_colsum", None),
            )
            injection = inj if self.use_combine else None
            if os.environ.get("VLLM_HC_NAN_DEBUG") == "1" and not (
                torch.cuda.is_current_stream_capturing()
            ):
                try:
                    if bool(torch.isnan(block_input).any().item()):
                        logger.warning("[hc-nan] BLOCK_INPUT nan=True")
                except Exception:
                    pass
            return hidden_states, block_input, injection

        if self.use_combine:
            # produce injection logits for combine
            split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
            injection = injection.contiguous()
        else:
            lowrank = self.input_mix_weight_down(xn)
            injection = None

        lowrank = hc_silu(lowrank, self.hc_count)
        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]

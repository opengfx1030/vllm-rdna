# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HIP unquantized (fp16 weight / fp16 activation) MoE experts for gfx1030.

Replaces the two ``fused_moe_kernel`` launches of the Triton unquantized path
(``vllm/model_executor/layers/fused_moe/fused_moe.py``) plus the alignment and
the separate activation launch on RDNA2. The top-k reduction is the shared fp32
``ops.moe_sum``, so this backend rounds exactly where the Triton path rounds:
once per (token, top-k) pair after the down projection, then only at the end.
Selected as the "RDNA2 HIP" unquantized MoE backend by
``oracle/unquantized.py`` when ``on_rdna2()`` is true; TRITON stays the backend
on every other platform.

Layout contract (see ``csrc/rocm/moe_unquantized_rdna2.cu``): ``w1`` is the
checkpoint-layout ``[E, 2N, K]`` and ``w2`` is ``[E, K, N]``, so no weight
conversion is needed (``convert_to_unquantized_kernel_format`` is a no-op here).

Deploy geometry (Qwen4ExpMTP drafter, W4A16 target + fp16 drafter, TP4/EP4):
E=128 local (512 global), N=640, K=2560, top_k=10, M=8..24. This is a batch of
GEMVs that is bound by the weight bytes read per routed expert; the kernels
block by (token, top-k slot) instead of sorting tokens by expert, so they need
no ``moe_align_block_size`` and no intermediate cache1.
"""

from __future__ import annotations

import os

import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.platforms.rdna import on_rdna2, on_rdna2_hip

logger = init_logger(__name__)

_GATE_UP_OP = "moe_gate_up_silu_unquantized_rdna2"
_DOWN_OP = "moe_down_unquantized_rdna2"
_MTP_W4A16_GROUP_SIZE = 32
_MTP_W4A16_SCRATCH_ROWS = 160
_ROUTE_ZERO_MAX_ENTRIES = 1024
_ROUTE_ZERO_MAX_EXPERTS = 1024


def _mtp_moe_quant_mode() -> str:
    """Load-time quantization mode for unquantized MTP FP16 MoE experts.

    Defaults to ``w4a16`` (symmetric uint4b8, group_size=32, freeing ~850 MiB/rank
    on Flash-Next and accelerating MTP MoE by ~3.5x on gfx1030). Set
    ``VLLM_RDNA_MTP_MOE_QUANT=none`` to keep FP16 experts.
    """
    return envs.VLLM_RDNA_MTP_MOE_QUANT.strip().lower()


def _is_mtp_moe_layer(layer: torch.nn.Module) -> bool:
    name = getattr(layer, "layer_name", "") or getattr(layer, "prefix", "")
    return name.startswith("mtp.") or ".mtp." in name


@torch.no_grad()
def quantize_expert_weights_w4a16_rdna2(
    w: torch.Tensor,
    group_size: int = _MTP_W4A16_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric uint4b8 W4A16 quantization into ``moe_gptq_gemm_rdna2`` layout.

    Args:
        w: ``[E, N, K]`` FP16 weight tensor on CUDA.
        group_size: Quantization group size along ``K`` (default 32).

    Returns:
        ``(w_packed, scales, qzeros)`` where:
        - ``w_packed``: ``[E, K // 8, N]`` int32, nibble-packed along ``K`` and
          exllama-shuffled per expert via ``ops.gptq_shuffle(..., 4)``.
        - ``scales``: ``[E, K // group_size, N]`` float16.
        - ``qzeros``: ``[E, K // group_size, N // 8]`` int32 filled with
          ``0x77777777`` (nibble 7 + GPTQv1 ``zero_offset=1`` = bias 8).

    """
    if w.ndim != 3:
        raise ValueError(f"Expected 3-D expert weight [E, N, K], got {tuple(w.shape)}")
    e_total, n_out, k_in = w.shape
    if k_in % group_size or k_in % 8 or n_out % 8:
        raise ValueError(
            f"Incompatible expert shape {(e_total, n_out, k_in)} for "
            f"group_size={group_size}"
        )
    groups = k_in // group_size
    device = w.device
    w_packed = torch.empty(
        (e_total, k_in // 8, n_out), dtype=torch.int32, device=device
    )
    scales = torch.empty((e_total, groups, n_out), dtype=torch.float16, device=device)

    min_scale = torch.finfo(torch.float16).tiny
    chunk = 16
    for e0 in range(0, e_total, chunk):
        e1 = min(e0 + chunk, e_total)
        # [c, N, K] -> [c, K, N] -> [c, groups, group_size, N]
        w_grp = (
            w[e0:e1].transpose(1, 2).reshape(e1 - e0, groups, group_size, n_out).float()
        )
        s_f16 = (w_grp.abs().amax(dim=2) / 7.0).clamp_min(min_scale).to(torch.float16)
        scales[e0:e1] = s_f16
        q_u4 = (
            torch.round(w_grp / s_f16.float().unsqueeze(2))
            .clamp_(-8, 7)
            .to(torch.int32)
            + 8
        ).reshape(e1 - e0, k_in // 8, 8, n_out)
        packed = q_u4[:, :, 0, :].clone()
        for bit_idx in range(1, 8):
            packed |= q_u4[:, :, bit_idx, :] << (4 * bit_idx)
        for i in range(e1 - e0):
            w_e = packed[i].contiguous()
            ops.gptq_shuffle(w_e, 4)
            w_packed[e0 + i] = w_e

    qzeros = torch.full(
        (e_total, groups, n_out // 8),
        0x77777777,
        dtype=torch.int32,
        device=device,
    )
    return w_packed, scales, qzeros


def rdna2_unquantized_moe_available() -> bool:
    """True when both HIP ops are registered in ``_rocm_C``."""
    return (
        hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, _GATE_UP_OP)
        and hasattr(torch.ops._rocm_C, _DOWN_OP)
    )


def _require_ops() -> None:
    """Raise rather than silently leaving the unquantized path on TRITON."""
    if not rdna2_unquantized_moe_available():
        raise RuntimeError(
            "RDNA2 unquantized MoE: "
            f"{_GATE_UP_OP}/{_DOWN_OP} are missing from _rocm_C; "
            "refusing to fall back to the Triton fused_moe kernel"
        )


class Rdna2UnquantizedExperts(mk.FusedMoEExpertsModular):
    # apply() on the FP16 path reads its inputs and workspaces only, and its
    # last op (moe_sum) writes every output row, so it may write the layer
    # output in place. Load-time W4A16 disables this because rdna_moe_route_zero
    # zeroes output before w1 reads hidden_states.
    rocm_output_alias_safe = True
    # Batches of at least this many tokens take the grouped GEMM path. The pair
    # GEMV is faster up to ~290 tokens (Qwen4-35B-A3B EP4, cold weights:
    # 2216 vs 2375 us at 256, 2906 vs 2392 at 384); the two paths round
    # differently, so the switch is also where a token's result starts to
    # depend on its batch.
    prefill_min_tokens = 288
    _w4a16_enabled: bool = False
    _w4a16_w13_scales: torch.Tensor | None = None
    _w4a16_w2_scales: torch.Tensor | None = None
    _w4a16_w13_qzeros: torch.Tensor | None = None
    _w4a16_w2_qzeros: torch.Tensor | None = None
    _w4a16_empty_tw: torch.Tensor | None = None
    _w4a16_w1_buf: torch.Tensor | None = None

    @staticmethod
    def is_monolithic() -> bool:
        return False

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        # Selected on gfx10x whether or not the binding is present: a missing
        # binding must fail loudly in apply() rather than silently leaving the
        # unquantized path on TRITON (see _require_ops).
        return on_rdna2()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        # The kernel computes silu(gate)*up from one [E, 2N, K] projection.
        return False

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key) -> bool:
        return weight_key is None and activation_key is None

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(moe_parallel_config) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    @staticmethod
    def _supports_batch_invariance() -> bool:
        # The kernels themselves are batch-invariant (per-pair blocks, fixed
        # reduction order), but that has not been verified end to end here.
        return False

    @staticmethod
    def is_supported_config(
        cls, moe_config, weight_key, activation_key, activation_format
    ):
        supported, reason = mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if not supported:
            return supported, reason
        # fp16 only: the kernels load 16-byte fp16 tiles and use
        # v_dot2_f32_f16. bf16 (and every other dtype) falls through to
        # TRITON, the same way any other unsupported config does.
        if moe_config.in_dtype != torch.float16:
            return False, "kernel requires fp16 activations"
        hidden = moe_config.hidden_dim
        inter = moe_config.intermediate_size_per_partition
        if hidden % 8 or inter % 8:
            return False, "kernel requires hidden_dim and intermediate_size % 8 == 0"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if (
            _mtp_moe_quant_mode() != "w4a16"
            or not _is_mtp_moe_layer(layer)
            or not on_rdna2_hip()
            or not hasattr(torch.ops, "_rocm_C")
            or not hasattr(torch.ops._rocm_C, "moe_gptq_gemm_rdna2")
        ):
            return
        w13 = getattr(layer, "w13_weight", None)
        w2 = getattr(layer, "w2_weight", None)
        if (
            w13 is None
            or w2 is None
            or w13.dtype != torch.float16
            or w2.dtype != torch.float16
            or not w13.is_cuda
            or w13.ndim != 3
            or w2.ndim != 3
        ):
            return
        _, n_gate_up, k_hidden = w13.shape
        n_inter = n_gate_up // 2
        if (
            n_gate_up % 8
            or k_hidden % _MTP_W4A16_GROUP_SIZE
            or n_inter % _MTP_W4A16_GROUP_SIZE
            or w2.shape != (w13.shape[0], k_hidden, n_inter)
        ):
            return

        orig_bytes = w13.numel() * w13.element_size() + w2.numel() * w2.element_size()
        # Quantize w13 and release its FP16 storage before quantizing w2 so
        # load-time quantization never spikes VRAM.
        w13_packed, w13_scales, w13_qzeros = quantize_expert_weights_w4a16_rdna2(
            w13.data, group_size=_MTP_W4A16_GROUP_SIZE
        )
        w13.data = w13_packed
        w2_packed, w2_scales, w2_qzeros = quantize_expert_weights_w4a16_rdna2(
            w2.data, group_size=_MTP_W4A16_GROUP_SIZE
        )
        w2.data = w2_packed

        device = w13_packed.device
        self._w4a16_w13_scales = w13_scales
        self._w4a16_w2_scales = w2_scales
        self._w4a16_w13_qzeros = w13_qzeros
        self._w4a16_w2_qzeros = w2_qzeros
        self._w4a16_empty_tw = torch.empty(0, dtype=torch.float32, device=device)
        self._w4a16_w1_buf = torch.empty(
            (_MTP_W4A16_SCRATCH_ROWS, n_gate_up), dtype=torch.float16, device=device
        )
        layer.w13_w4a16_scale = w13_scales
        layer.w2_w4a16_scale = w2_scales
        layer.w13_w4a16_qzeros = w13_qzeros
        layer.w2_w4a16_qzeros = w2_qzeros
        self._w4a16_enabled = True
        self.rocm_output_alias_safe = False

        new_bytes = sum(
            t.numel() * t.element_size()
            for t in (
                w13_packed,
                w2_packed,
                w13_scales,
                w2_scales,
                w13_qzeros,
                w2_qzeros,
            )
        )
        logger.info_once(
            "RDNA2 MTP MoE load-time W4A16 (gs=%d): %s %.2f -> %.2f GiB/rank",
            _MTP_W4A16_GROUP_SIZE,
            getattr(layer, "layer_name", getattr(layer, "prefix", "mtp")),
            orig_bytes / 2**30,
            new_bytes / 2**30,
        )

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        if not self._w4a16_enabled:
            return super().moe_problem_size(a1, w1, w2, topk_ids)
        assert w1.ndim == 3 and w2.ndim == 3
        e_local = w1.shape[0]
        n_gate_up = w1.shape[2]
        k_hidden = a1.size(-1)
        m_tokens = a1.size(0) if a1.dim() == 2 else a1.size(1)
        return e_local, m_tokens, n_gate_up, k_hidden, topk_ids.size(1)

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        activation_out_dim = self.adjust_N_for_activation(N, activation)
        if self._w4a16_enabled:
            # workspace13 holds w1_out for large batches and aliases output;
            # workspace2 holds the SwiGLU activation so it stays disjoint from
            # both w1_out and output.
            workspace1: tuple[int, ...] = (M * topk, N)
            workspace2: tuple[int, ...] = (M * topk, activation_out_dim)
            output = (M, K)
            return (workspace1, workspace2, output)
        # Identical to TritonExperts: workspace13 holds the activation cache,
        # workspace2 the `[M, topk, K]` per-slot down results that `moe_sum`
        # reduces. workspace2 must stay disjoint from workspace13 -- `output`
        # is the first M*K elements of the latter.
        workspace1 = (M, topk, max(activation_out_dim, K))
        workspace2 = (M, topk, max(N, K))
        output = (M, K)
        return (workspace1, workspace2, output)

    def _apply_w4a16(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        apply_router_weight_on_input: bool,
    ) -> None:
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size,
        )

        assert self._w4a16_w13_scales is not None
        assert self._w4a16_w2_scales is not None
        assert self._w4a16_w13_qzeros is not None
        assert self._w4a16_w2_qzeros is not None
        assert self._w4a16_empty_tw is not None

        _, num_tokens, n_gate_up, _, top_k = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )
        if num_tokens == 0:
            return
        if global_num_experts <= 0:
            global_num_experts = w1.shape[0]
        n_dim = self.adjust_N_for_activation(n_gate_up, activation)
        total_tokens = num_tokens * top_k
        block_size_m = 1 if num_tokens <= 4 else (8 if num_tokens >= 512 else 4)
        act = _resize_cache(workspace2, (total_tokens, n_dim))

        use_route_zero = (
            self._w4a16_w1_buf is not None
            and total_tokens <= self._w4a16_w1_buf.shape[0]
            and total_tokens <= _ROUTE_ZERO_MAX_ENTRIES
            and global_num_experts <= _ROUTE_ZERO_MAX_EXPERTS
            and topk_ids.dtype == torch.int32
            and topk_ids.is_contiguous()
            and os.environ.get("VLLM_RDNA_MOE_ROUTE_HIP", "1") != "0"
            and hasattr(torch.ops._rocm_C, "rdna_moe_route_zero")
        )
        if use_route_zero:
            assert self._w4a16_w1_buf is not None
            w1_out = self._w4a16_w1_buf[:total_tokens]
            sorted_ids, expert_ids, ntp = ops.rdna_moe_route_zero(
                topk_ids,
                block_size_m,
                global_num_experts,
                expert_map,
                w1_out,
                output,
            )
        else:
            sorted_ids, expert_ids, ntp = moe_align_block_size(
                topk_ids,
                block_size_m,
                global_num_experts,
                expert_map,
                ignore_invalid_experts=True,
            )
            w1_out = _resize_cache(workspace13, (total_tokens, n_gate_up))
            w1_out.zero_()

        topk_w_float = topk_weights.reshape(-1).float()
        empty_tw = self._w4a16_empty_tw
        ops.moe_gptq_gemm_rdna2(
            hidden_states,
            w1_out,
            w1,
            self._w4a16_w13_scales,
            self._w4a16_w13_qzeros,
            topk_w_float if apply_router_weight_on_input else empty_tw,
            sorted_ids,
            expert_ids,
            ntp,
            top_k,
            block_size_m,
            apply_router_weight_on_input,
            0,
            use_v2_format=False,
        )
        torch.ops._C.silu_and_mul(act, w1_out)
        if not use_route_zero:
            output.zero_()
        ops.moe_gptq_gemm_rdna2(
            act,
            output,
            w2,
            self._w4a16_w2_scales,
            self._w4a16_w2_qzeros,
            topk_w_float if not apply_router_weight_on_input else empty_tw,
            sorted_ids,
            expert_ids,
            ntp,
            1,
            block_size_m,
            not apply_router_weight_on_input,
            top_k,
            use_v2_format=False,
        )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        assert activation == MoEActivation.SILU, activation
        assert a1q_scale is None and a2_scale is None
        assert hidden_states.dtype == torch.float16, hidden_states.dtype
        assert hidden_states.is_contiguous()
        assert hidden_states.dim() == 2
        assert output.is_contiguous()

        if self._w4a16_enabled:
            self._apply_w4a16(
                output=output,
                hidden_states=hidden_states,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=activation,
                global_num_experts=global_num_experts,
                expert_map=expert_map,
                workspace13=workspace13,
                workspace2=workspace2,
                apply_router_weight_on_input=apply_router_weight_on_input,
            )
            return

        _require_ops()
        _, num_tokens, N, K, top_k = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )
        n_dim = self.adjust_N_for_activation(N, activation)
        assert w1.shape[1] == N and w1.shape[2] == K and 2 * n_dim == N

        # Pair-blocked HIP GEMV re-reads each expert once per token-slot (slow
        # for large prefill batches). Route those to the pure HIP grouped FP16
        # v_dot2 kernel (zero Triton).
        if (
            num_tokens >= self.prefill_min_tokens
            and K % 32 == 0
            and n_dim % 32 == 0
            and hasattr(torch.ops._rocm_C, "moe_gemm_unquantized_prefill_rdna2")
        ):
            from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
                moe_align_block_size,
            )

            sorted_ids, expert_ids, ntp = moe_align_block_size(
                topk_ids,
                16,
                global_num_experts,
                expert_map,
                ignore_invalid_experts=True,
            )
            num_pairs = num_tokens * top_k
            gate_up = _resize_cache(workspace2, (num_pairs, N))
            act = _resize_cache(workspace13, (num_pairs, n_dim))
            empty_w = topk_weights.new_empty(0)
            torch.ops._rocm_C.moe_gemm_unquantized_prefill_rdna2(
                hidden_states,
                w1,
                sorted_ids,
                expert_ids,
                ntp,
                gate_up,
                num_pairs,
                top_k,
                False,
                empty_w,
            )
            torch.ops._C.silu_and_mul(act, gate_up)
            slot_out = _resize_cache(workspace2, (num_tokens, top_k, K))
            mul_weight = not apply_router_weight_on_input
            torch.ops._rocm_C.moe_gemm_unquantized_prefill_rdna2(
                act,
                w2,
                sorted_ids,
                expert_ids,
                ntp,
                slot_out.reshape(num_pairs, K),
                num_pairs,
                1,
                mul_weight,
                topk_weights.reshape(-1) if mul_weight else empty_w,
            )
            ops.moe_sum(slot_out, output, topk_ids, expert_map)
            return

        act = _resize_cache(workspace13, (num_tokens * top_k, n_dim))
        # Per-(token, top-k) down result, rounded once to fp16, then reduced in
        # fp32 by the same `moe_sum` the Triton path uses.
        slot_out = _resize_cache(workspace2, (num_tokens, top_k, K))
        ids = topk_ids.reshape(-1)

        torch.ops._rocm_C.moe_gate_up_silu_unquantized_rdna2(
            hidden_states, w1, ids, expert_map, act, top_k, n_dim, K
        )
        # apply_router_weight_on_input folds the router weight into the layer
        # input (and the nonlinearity changes with it), so it must not be
        # applied a second time here.
        mul_weight = not apply_router_weight_on_input
        torch.ops._rocm_C.moe_down_unquantized_rdna2(
            act,
            w2,
            ids,
            expert_map,
            topk_weights.reshape(-1) if mul_weight else topk_weights.new_empty(0),
            mul_weight,
            slot_out,
            top_k,
            n_dim,
            K,
        )
        ops.moe_sum(slot_out, output, topk_ids, expert_map)

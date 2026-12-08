# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HI2 v6.0 (``hi2v6``) FusedMoE method for RDNA2 (``gfx1030``)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.quantization.hi2_moe import (
    _BLOCK_M_WIDE,
    _GROUP_ALIASES,
    _MAX_TOKENS_PER_CALL,
    _block_size_m,
    _get_workspace,
)
from vllm.model_executor.layers.quantization.utils import hi2_v6_utils as hv6
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts


def hi2v6_moe_kernels_available() -> bool:
    """Return True when RDNA2 HI2 v6 MoE HIP kernels are compiled and active."""
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx10x

    return (
        on_gfx10x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "hi2v6_moe_forward_a8_rdna2")
    )


def _hi2v6_prefill_min_tokens() -> int:
    raw = os.environ.get("VLLM_HI2_PREFILL_MIN_TOKENS") or "32"
    return int(raw)


def _hi2v6_direct_decode_max_tokens() -> int:
    raw = os.environ.get("VLLM_HI2_DIRECT_DECODE_MAX_TOKENS")
    if raw is None or raw == "":
        return 24
    return max(0, int(raw))


class HI2V6MoEMethod(FusedMoEMethodBase):
    """RDNA2 (``gfx1030``) stacked HI2 v6.0 routed-expert execution."""

    def __init__(
        self,
        moe: FusedMoEConfig,
        *,
        codebook: str = "u24_trellis",
        rot_in: int = 128,
        rot_out: int = 1,
        outer_svh: bool = True,
        col_seed: int = hv6.SEED_COL,
    ) -> None:
        super().__init__(moe)
        if codebook not in hv6.CODEBOOKS_V6:
            raise ValueError(f"HI2V6MoEMethod: unsupported codebook {codebook!r}")
        if rot_in not in hv6.SUPPORTED_ROT_IN_V6:
            raise ValueError(f"HI2V6MoEMethod: unsupported rot_in={rot_in}")
        if rot_out not in hv6.SUPPORTED_ROT_OUT_V6:
            raise ValueError(f"HI2V6MoEMethod: unsupported rot_out={rot_out}")
        self.codebook = codebook
        self.rot_in = int(rot_in)
        self.rot_out = int(rot_out)
        self.outer_svh = bool(outer_svh)
        self.col_seed = int(col_seed)
        self.prefill_min_tokens = _hi2v6_prefill_min_tokens()
        self.direct_decode_max_tokens = _hi2v6_direct_decode_max_tokens()

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        del layer
        return None

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del params_dtype
        if hidden_size % self.rot_in:
            raise ValueError(
                f"HI2V6MoEMethod requires hidden_size divisible by {self.rot_in}, "
                f"got {hidden_size}"
            )
        loader = extra_weight_attrs.get("weight_loader")
        for name in ("w13_weight", "w2_weight"):
            dummy = torch.nn.Parameter(
                torch.empty(num_experts, 1, dtype=torch.uint8), requires_grad=False
            )
            if loader is not None:
                set_weight_attrs(dummy, {"weight_loader": loader})
            layer.register_parameter(name, dummy)

        layer._hi2v6_staging = {}
        layer._hi2v6_weights = {}
        layer._hi2v6_col_off = {}
        layer._hi2v6_act_offset = {}
        layer._hi2v6_k = {}
        layer._hi2v6_hidden_size = hidden_size
        layer._hi2v6_inter_per_part = intermediate_size_per_partition
        layer._hi2v6_num_experts = num_experts
        layer._hi2v6_processed = False

    def absorb_stack(
        self,
        layer: RoutedExperts,
        loaded_weight: torch.Tensor,
        group: str,
        field: str,
    ) -> None:
        """Stage one stacked HI2 v6 tensor (``<group>.hi2v6_<field>``)."""
        canon = _GROUP_ALIASES.get(group)
        if canon is None:
            raise ValueError(f"HI2V6MoEMethod: unknown group {group!r}")
        if field not in hv6.STACK_FIELDS_V6:
            raise ValueError(f"HI2V6MoEMethod: unknown HI2 v6 field {field!r}")
        layer._hi2v6_staging.setdefault(canon, {})[field] = loaded_weight.detach()

    @torch.no_grad()
    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        if getattr(layer, "_hi2v6_processed", False):
            return
        if self.rot_in != 128 or self.rot_out != 1 or self.col_seed != hv6.SEED_COL:
            raise NotImplementedError(
                "HI2V6MoEMethod requires rot_in=128, rot_out=1, "
                f"col_seed=0x{hv6.SEED_COL:08x}; got rot_in={self.rot_in}, "
                f"rot_out={self.rot_out}, col_seed=0x{self.col_seed:08x}"
            )

        device = layer.w13_weight.device
        tp_rank = int(self.moe.tp_rank)
        tp_size = int(self.moe.tp_size)
        inter_part = int(layer._hi2v6_inter_per_part)
        inter_full = inter_part * tp_size
        hidden_size = int(layer._hi2v6_hidden_size)
        local_experts = int(layer._hi2v6_num_experts)
        global_experts = int(getattr(layer, "global_num_experts", local_experts))
        emap = getattr(layer, "expert_map", None)
        if emap is None:
            local_to_global = list(range(local_experts))
        else:
            local_to_global = [-1] * local_experts
            for g_id, l_id in enumerate(emap.detach().cpu().tolist()):
                if l_id >= 0:
                    local_to_global[int(l_id)] = g_id
            if any(g < 0 for g in local_to_global):
                raise RuntimeError(
                    f"{layer.layer_name}: incomplete local_to_global expert map "
                    f"(global_E={global_experts}, local_E={local_experts}, "
                    f"ep_rank={self.moe.ep_rank})"
                )
        layer._hi2v6_global_num_experts = global_experts
        lo = tp_rank * inter_part
        hi = (tp_rank + 1) * inter_part
        req = set(hv6.FIELDS_V6) | {"part_off"}

        empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
        empty_u8 = torch.empty(0, dtype=torch.uint8, device=device)
        empty_i8 = torch.empty(0, dtype=torch.int8, device=device)
        empty_f16 = torch.empty(0, dtype=torch.float16, device=device)

        try:
            for group, (stage, nparts) in hv6.STACK_GROUPS_V6.items():
                raw_dict = layer._hi2v6_staging.get(group)
                if not raw_dict:
                    raise RuntimeError(
                        f"{layer.layer_name}: missing staged HI2 v6 group {group!r}"
                    )
                missing = req - set(raw_dict)
                if missing:
                    raise RuntimeError(
                        f"{layer.layer_name}.{group}: "
                        f"missing HI2 v6 fields {sorted(missing)}"
                    )
                rows_per_part = inter_full if stage == "w13" else hidden_size
                k_full = hidden_size if stage == "w13" else inter_full
                if tp_size > 1 or emap is not None:
                    raw_cpu = hv6.canonicalize_stack_v6(raw_dict)
                    raw_dict.clear()
                    sliced_cpu, col_off, act_offset = hv6.slice_stack_v6_ep(
                        raw_cpu,
                        stage,
                        parts=nparts,
                        rows_per_part=rows_per_part,
                        k=k_full,
                        lo=lo,
                        hi=hi,
                        local_to_global=local_to_global,
                        global_experts=global_experts,
                        rot_in=self.rot_in,
                    )
                    del raw_cpu
                    sliced = {
                        k: v.to(device).contiguous() for k, v in sliced_cpu.items()
                    }
                    del sliced_cpu
                else:
                    raw = {
                        k: v.to(device).contiguous()
                        for k, v in hv6.canonicalize_stack_v6(raw_dict).items()
                    }
                    raw_dict.clear()
                    sliced, col_off, act_offset = hv6.slice_stack_v6_ep(
                        raw,
                        stage,
                        parts=nparts,
                        rows_per_part=rows_per_part,
                        k=k_full,
                        lo=lo,
                        hi=hi,
                        local_to_global=local_to_global,
                        global_experts=global_experts,
                        rot_in=self.rot_in,
                    )
                    del raw

                rows_slice = int(sliced["part_off"][1] - sliced["part_off"][0])
                k_stage = hv6.infer_k_v6(
                    sliced["tile_code_id"], local_experts * nparts * rows_slice
                )
                tc = sliced["tile_code_id"]
                cid0 = int(tc[0].item()) if tc.numel() > 0 else hv6.PLAIN8_CODE_ID
                is_uniform = tc.numel() > 0 and bool((tc == cid0).all().item())
                if is_uniform:
                    spec = hv6.code_spec_v6(cid0)
                    codes_dev = hv6.repack_u24_soa_v6(
                        sliced["codes"],
                        local_experts * nparts,
                        rows_slice // hv6.TILE_H_V6,
                        k_stage // hv6.TILE_W_V6,
                        spec.n_words,
                    )
                    tile_off_dev = empty_i32
                    tile_cid_dev = empty_u8
                    uniform_cid = cid0
                else:
                    codes_dev = sliced["codes"].contiguous()
                    tile_off_dev = sliced["tile_off"].contiguous()
                    tile_cid_dev = tc.contiguous()
                    uniform_cid = -1

                dev_map: dict[str, Any] = {}
                for bk, bv in (
                    ("codes", codes_dev),
                    ("tile_off", tile_off_dev),
                    ("tile_code_id", tile_cid_dev),
                    ("row_scale", sliced["row_scale"].contiguous()),
                    ("part_off", sliced["part_off"].contiguous()),
                    (
                        "cb3_a",
                        sliced["cb3_a"].contiguous()
                        if sliced.get("cb3_a") is not None
                        else empty_i8,
                    ),
                    (
                        "cb3_b",
                        sliced["cb3_b"].contiguous()
                        if sliced.get("cb3_b") is not None
                        else empty_i8,
                    ),
                ):
                    t = bv.contiguous()
                    layer.register_buffer(f"_hi2v6_{stage}_{bk}", t, persistent=False)
                    dev_map[bk] = t
                del sliced

                dev_map["uniform_cid"] = uniform_cid
                layer.register_buffer(
                    f"_hi2v6_{stage}_empty_i32", empty_i32, persistent=False
                )
                layer.register_buffer(
                    f"_hi2v6_{stage}_empty_f16", empty_f16, persistent=False
                )
                dev_map["empty_i32"] = empty_i32
                dev_map["empty_f16"] = empty_f16

                layer._hi2v6_col_off[stage] = col_off
                layer._hi2v6_act_offset[stage] = act_offset
                layer._hi2v6_k[stage] = k_stage
                layer._hi2v6_weights[stage] = dev_map
                if (
                    device.type == "cuda"
                    and torch.accelerator.memory_reserved(device)
                    - torch.accelerator.memory_allocated(device)
                    > 512 * 1024 * 1024
                ):
                    torch.accelerator.empty_cache()

            layer._hi2v6_processed = True
        finally:
            layer._hi2v6_staging.clear()

    def _apply_chunk(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        swiglu_mode: int,
        gate_cap: float,
        up_cap: float,
    ) -> torch.Tensor:
        tokens, top_k = topk_ids.shape
        device = x.device
        pairs = tokens * top_k
        num_experts = int(layer._hi2v6_num_experts)
        global_num_experts = int(
            getattr(layer, "_hi2v6_global_num_experts", num_experts)
        )
        inter_dim = int(layer._hi2v6_inter_per_part)
        hidden_dim = int(layer._hi2v6_hidden_size)
        if tokens == 0:
            return x.new_empty((0, hidden_dim))

        x16 = x.to(torch.float16).contiguous()
        ws = _get_workspace(device)
        emap = getattr(layer, "expert_map", None)
        use_fused = os.environ.get("VLLM_HI2_FUSED_FORWARD", "1") != "0"
        use_direct = use_fused and tokens <= self.direct_decode_max_tokens

        if emap is None:
            flat = topk_ids.to(torch.int32).reshape(-1).contiguous()
            flat_global = flat
        else:
            emap_i32 = (
                emap if emap.dtype == torch.int32 else emap.to(torch.int32)
            ).contiguous()
            flat_ids = topk_ids.reshape(-1).contiguous()
            flat = ws.ensure_eids(pairs)
            ops.fitq_map_eids_rdna2(flat_ids, emap_i32, flat)
            flat_global = (
                None
                if use_direct
                else topk_ids.to(torch.int32).reshape(-1).contiguous()
            )

        if use_direct:
            sorted_ids = ws.empty_i32
            expert_ids = ws.empty_i32
            ntpp = ws.ntpp_zero
            cta = None
            bm = 1
        else:
            assert flat_global is not None
            prefill = tokens >= self.prefill_min_tokens and num_experts <= 1024
            bm = (
                _BLOCK_M_WIDE
                if prefill
                else _block_size_m(tokens, top_k, global_num_experts)
            )
            sorted_ids, expert_ids, ntpp = moe_align_block_size(
                flat_global.view(pairs, 1),
                bm,
                global_num_experts,
                expert_map=emap,
                pad_sorted_ids=True,
                ignore_invalid_experts=True,
            )
            cta = (
                ops.moe_prefill_cta_rdna2(expert_ids, ntpp, num_experts, bm)
                if prefill
                else None
            )

        w13, w2 = layer._hi2v6_weights["w13"], layer._hi2v6_weights["w2"]
        k13, k2 = layer._hi2v6_k["w13"], layer._hi2v6_k["w2"]
        out = torch.empty(tokens, hidden_dim, dtype=torch.float16, device=device)
        topk_w_f32 = (
            topk_weights
            if topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()
            else topk_weights.to(torch.float32).contiguous()
        )
        need_f16 = max(pairs * 2 * inter_dim, pairs * hidden_dim)
        act_i8, act_sc, inter_f16 = ws.ensure_a8(
            max(tokens * k13, pairs * k2),
            max(tokens, pairs),
            need_f16,
        )
        if use_fused:
            ops.hi2v6_moe_forward_a8_rdna2(
                x16,
                flat,
                topk_w_f32,
                sorted_ids,
                expert_ids,
                ntpp,
                ws.empty_i32 if cta is None else cta,
                w13,
                w2,
                layer._hi2v6_col_off["w13"],
                layer._hi2v6_act_offset["w13"],
                layer._hi2v6_col_off["w2"],
                layer._hi2v6_act_offset["w2"],
                bm,
                num_experts,
                inter_dim,
                hidden_dim,
                k13,
                k2,
                gate_cap,
                up_cap,
                swiglu_mode,
                act_i8,
                act_sc,
                inter_f16,
                out,
            )
            return out.to(x.dtype)

        gu = inter_f16.narrow(0, 0, pairs * 2 * inter_dim).view(pairs, 2 * inter_dim)
        y = inter_f16.narrow(0, 0, pairs * hidden_dim).view(pairs, hidden_dim)

        xp_i8 = act_i8.narrow(0, 0, tokens * k13).view(tokens, k13)
        xp_sc = act_sc.narrow(0, 0, tokens)
        ops.hi2_moe_transform_i8_rdna2(
            x16,
            1,
            w13["empty_i32"],
            w13["empty_f16"],
            layer._hi2v6_col_off["w13"],
            layer._hi2v6_act_offset["w13"],
            xp_i8,
            xp_sc,
        )
        if cta is not None:
            if emap is not None:
                y.zero_()
            ops.hi2v6_moe_prefill_a8_rdna2(
                xp_i8,
                xp_sc,
                top_k,
                sorted_ids,
                cta,
                w13["codes"],
                w13["tile_off"],
                w13["tile_code_id"],
                w13["row_scale"],
                w13["part_off"],
                w13["cb3_a"],
                w13["cb3_b"],
                int(w13["uniform_cid"]),
                num_experts,
                2,
                inter_dim,
                k13,
                gu,
            )
        else:
            ops.hi2v6_moe_gemm_a8_rdna2(
                xp_i8,
                xp_sc,
                top_k,
                flat,
                sorted_ids,
                expert_ids,
                ntpp,
                w13["codes"],
                w13["tile_off"],
                w13["tile_code_id"],
                w13["row_scale"],
                w13["part_off"],
                w13["cb3_a"],
                w13["cb3_b"],
                int(w13["uniform_cid"]),
                bm,
                num_experts,
                2,
                inter_dim,
                k13,
                gu,
            )

        hp_i8 = act_i8.narrow(0, 0, pairs * k2).view(pairs, k2)
        hp_sc = act_sc.narrow(0, 0, pairs)
        ops.hi2_moe_swiglu_transform_i8_rdna2(
            gu,
            flat,
            w2["empty_f16"],
            layer._hi2v6_col_off["w2"],
            layer._hi2v6_act_offset["w2"],
            gate_cap,
            up_cap,
            hp_i8,
            hp_sc,
            swiglu_mode,
        )
        if cta is not None:
            if emap is not None:
                y.zero_()
            ops.hi2v6_moe_prefill_a8_rdna2(
                hp_i8,
                hp_sc,
                1,
                sorted_ids,
                cta,
                w2["codes"],
                w2["tile_off"],
                w2["tile_code_id"],
                w2["row_scale"],
                w2["part_off"],
                w2["cb3_a"],
                w2["cb3_b"],
                int(w2["uniform_cid"]),
                num_experts,
                1,
                hidden_dim,
                k2,
                y,
            )
        else:
            ops.hi2v6_moe_gemm_a8_rdna2(
                hp_i8,
                hp_sc,
                1,
                flat,
                sorted_ids,
                expert_ids,
                ntpp,
                w2["codes"],
                w2["tile_off"],
                w2["tile_code_id"],
                w2["row_scale"],
                w2["part_off"],
                w2["cb3_a"],
                w2["cb3_b"],
                int(w2["uniform_cid"]),
                bm,
                num_experts,
                1,
                hidden_dim,
                k2,
                y,
            )

        ops.hi2_moe_reduce_rdna2(y, topk_w_f32, out)
        return out.to(x.dtype)

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input
        if not getattr(layer, "_hi2v6_processed", False):
            raise RuntimeError(
                f"{layer.layer_name}: HI2V6MoEMethod weights have not been processed"
            )
        act = str(getattr(layer, "activation", "silu")).lower()
        if "silu" not in act and "swiglu" not in act:
            raise NotImplementedError(f"HI2V6MoEMethod: unsupported activation {act!r}")

        limit = getattr(layer, "swiglu_limit", None)
        if limit is None:
            limit = getattr(self.moe, "swiglu_limit", None)
        if limit is not None and float(limit) > 0.0:
            swiglu_mode = 2
            gate_cap = up_cap = float(limit)
        else:
            swiglu_mode = 1
            gate_cap = up_cap = 0.0

        orig_shape = x.shape
        x2 = x.reshape(-1, int(layer._hi2v6_hidden_size))
        w2 = topk_weights.reshape(x2.shape[0], -1)
        ids2 = topk_ids.reshape(x2.shape[0], -1)
        if x2.shape[0] <= _MAX_TOKENS_PER_CALL:
            return self._apply_chunk(
                layer, x2, w2, ids2, swiglu_mode, gate_cap, up_cap
            ).reshape(orig_shape)

        out = torch.empty_like(x2)
        for start in range(0, x2.shape[0], _MAX_TOKENS_PER_CALL):
            end = min(start + _MAX_TOKENS_PER_CALL, x2.shape[0])
            out[start:end] = self._apply_chunk(
                layer,
                x2[start:end],
                w2[start:end],
                ids2[start:end],
                swiglu_mode,
                gate_cap,
                up_cap,
            )
        return out.reshape(orig_shape)

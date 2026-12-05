# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generic HI2 v4.0/v4.1 (``rdna_hint_flex_v4``) FusedMoE method for RDNA2."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Literal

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
from vllm.model_executor.layers.quantization.utils import hi2_v4_utils as hu
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts

_GROUP_ALIASES: dict[str, str] = {
    "gate_up": "gate_up",
    "w13": "gate_up",
    "down": "down",
    "w2": "down",
}
_BLOCK_M_WIDE = 8
_MAX_TOKENS_PER_CALL = max(
    64, int(os.environ.get("VLLM_HI2_MAX_TOKENS_PER_CALL", "1024") or 1024)
)
_WS_CHUNK_ELEMS = 256 * 1024


def _align_up(n: int, step: int) -> int:
    return ((n + step - 1) // step) * step


class _HI2MoEWorkspace:
    """Per-device persistent workspace shared across all HI2 MoE layers."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.act_i8 = torch.empty(0, dtype=torch.int8, device=device)
        self.act_sc = torch.empty(0, dtype=torch.float32, device=device)
        self.inter_f16 = torch.empty(0, dtype=torch.float16, device=device)
        self.act_f16 = torch.empty(0, dtype=torch.float16, device=device)
        self.empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
        self.local_eids = torch.empty(0, dtype=torch.int32, device=device)
        self.ntpp_zero = torch.zeros(1, dtype=torch.int32, device=device)

    def ensure_eids(self, need_pairs: int) -> torch.Tensor:
        if self.local_eids.numel() < need_pairs:
            self.local_eids = torch.empty(
                _align_up(need_pairs, 1024),
                dtype=torch.int32,
                device=self.device,
            )
        return self.local_eids.narrow(0, 0, need_pairs)

    def ensure_f16(self, need_f16: int) -> torch.Tensor:
        if self.inter_f16.numel() < need_f16:
            self.inter_f16 = torch.empty(
                _align_up(need_f16, _WS_CHUNK_ELEMS),
                dtype=torch.float16,
                device=self.device,
            )
        return self.inter_f16.narrow(0, 0, need_f16)

    def ensure_a8(
        self, need_i8: int, need_sc: int, need_f16: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.act_i8.numel() < need_i8:
            self.act_i8 = torch.empty(
                _align_up(need_i8, _WS_CHUNK_ELEMS),
                dtype=torch.int8,
                device=self.device,
            )
        if self.act_sc.numel() < need_sc:
            self.act_sc = torch.empty(
                _align_up(need_sc, _WS_CHUNK_ELEMS),
                dtype=torch.float32,
                device=self.device,
            )
        return (
            self.act_i8.narrow(0, 0, need_i8),
            self.act_sc.narrow(0, 0, need_sc),
            self.ensure_f16(need_f16),
        )

    def ensure_a16(
        self, need_act_f16: int, need_f16: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.act_f16.numel() < need_act_f16:
            self.act_f16 = torch.empty(
                _align_up(need_act_f16, _WS_CHUNK_ELEMS),
                dtype=torch.float16,
                device=self.device,
            )
        return self.act_f16.narrow(0, 0, need_act_f16), self.ensure_f16(need_f16)


_WORKSPACES: dict[torch.device, _HI2MoEWorkspace] = {}


def _get_workspace(device: torch.device) -> _HI2MoEWorkspace:
    ws = _WORKSPACES.get(device)
    if ws is None:
        ws = _HI2MoEWorkspace(device)
        _WORKSPACES[device] = ws
    return ws


def release_hi2_workspaces() -> None:
    """Free cached per-device HI2 MoE scratch workspaces."""
    _WORKSPACES.clear()


def hi2_kernels_available() -> bool:
    """Return True when RDNA2 HI2 MoE kernels are compiled and active."""
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx10x

    return (
        on_gfx10x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "hi2_moe_gemm_a8_rdna2")
    )


def _hi2_act_mode() -> Literal["a8", "a16"]:
    raw = (
        os.environ.get("VLLM_HI2_ACT")
        or os.environ.get("VLLM_INKLING2_HI2_ACT")
        or os.environ.get("VLLM_RDNA2_HI2_ACT_MODE")
        or "a8"
    )
    mode = raw.strip().lower() or "a8"
    if mode not in ("a8", "a16"):
        raise ValueError(f"HI2 activation mode must be 'a8' or 'a16', got {mode!r}")
    return mode  # type: ignore[return-value]


def _prefill_min_tokens() -> int:
    raw = (
        os.environ.get("VLLM_HI2_PREFILL_MIN_TOKENS")
        or os.environ.get("VLLM_INKLING2_HI2_PREFILL_MIN_TOKENS")
        or "16"
    )
    return int(raw)


def _block_size_m(num_tokens: int, top_k: int, num_experts: int) -> int:
    avg = -(-num_tokens * top_k // max(num_experts, 1))
    if avg <= 1:
        return 1
    if avg <= 2:
        return 2
    if avg <= 4:
        return 4
    return 8


class HI2MoEMethod(FusedMoEMethodBase):
    """RDNA2 (gfx1030) stacked HI2 v4.0/v4.1 routed-expert execution."""

    def __init__(
        self,
        moe: FusedMoEConfig,
        *,
        codebook: str = "gauss_lm",
        act_mode: Literal["a8", "a16"] | None = None,
    ) -> None:
        super().__init__(moe)
        if moe.moe_parallel_config.use_ep:
            raise NotImplementedError(
                "HI2MoEMethod does not support expert parallelism (EP) yet"
            )
        if codebook not in hu.CODEBOOKS:
            raise ValueError(f"HI2MoEMethod: unsupported codebook {codebook!r}")
        self.codebook = codebook
        self.act_mode: Literal["a8", "a16"] = (
            _hi2_act_mode() if act_mode is None else act_mode
        )
        if self.act_mode not in ("a8", "a16"):
            raise ValueError(f"HI2MoEMethod: invalid act_mode {self.act_mode!r}")
        self.prefill_min_tokens = _prefill_min_tokens()

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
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
        if hidden_size % hu.TILE:
            raise ValueError(
                f"HI2MoEMethod requires hidden_size divisible by {hu.TILE}, "
                f"got {hidden_size}"
            )
        loader = extra_weight_attrs.get("weight_loader")
        # Ragged HI2 stacks are staged via absorb_stack(); dummy parameters
        # own the RoutedExperts weight_loader hooks.
        for name in ("w13_weight", "w2_weight"):
            dummy = torch.nn.Parameter(
                torch.empty(num_experts, 1, dtype=torch.uint8), requires_grad=False
            )
            if loader is not None:
                set_weight_attrs(dummy, {"weight_loader": loader})
            layer.register_parameter(name, dummy)

        layer._hi2_staging = {}
        layer._hi2_weights = {}
        layer._hi2_col_off = {}
        layer._hi2_act_offset = {}
        layer._hi2_k = {}
        layer._hi2_max_tiles64 = {}
        layer._hi2_max_tiles128 = {}
        layer._hi2_max_tiles256 = {}
        layer._hi2_max_tiles512 = {}
        layer._hi2_hidden_size = hidden_size
        layer._hi2_inter_per_part = intermediate_size_per_partition
        layer._hi2_num_experts = num_experts
        layer._hi2_processed = False

    def absorb_stack(
        self,
        layer: RoutedExperts,
        loaded_weight: torch.Tensor,
        group: str,
        field: str,
    ) -> None:
        """Stage one stacked HI2 v4 tensor (``<group>.hi2v4_<field>``) on CPU."""
        norm_group = _GROUP_ALIASES.get(group)
        if norm_group is None:
            raise ValueError(f"HI2MoEMethod: unknown stacked group {group!r}")
        if field not in hu.STACK_FIELDS:
            raise ValueError(f"HI2MoEMethod: unknown HI2 v4 field {field!r}")
        layer._hi2_staging.setdefault(norm_group, {})[field] = (
            loaded_weight.detach().to("cpu")
        )

    @torch.no_grad()
    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        if getattr(layer, "_hi2_processed", False):
            return
        if not hi2_kernels_available():
            raise RuntimeError(
                "HI2MoEMethod requires RDNA2 (gfx1030) _rocm_C HI2 kernels"
            )

        device = layer.w13_weight.device
        tp_rank = int(self.moe.tp_rank)
        tp_size = int(self.moe.tp_size)
        inter_part = int(layer._hi2_inter_per_part)
        inter_full = inter_part * tp_size
        hidden_size = int(layer._hi2_hidden_size)
        num_experts = int(layer._hi2_num_experts)
        lo = tp_rank * inter_part
        hi = (tp_rank + 1) * inter_part
        req = set(hu.FIELDS) | {"part_off"}

        try:
            for group, (stage, nparts) in hu.STACK_GROUPS.items():
                raw_dict = layer._hi2_staging.get(group)
                if not raw_dict:
                    raise RuntimeError(
                        f"{layer.layer_name}: missing staged HI2 group {group!r}"
                    )
                missing = req - set(raw_dict)
                if missing:
                    raise RuntimeError(
                        f"{layer.layer_name}.{group}: "
                        f"missing HI2 fields {sorted(missing)}"
                    )
                rows_per_part = inter_full if stage == "w13" else hidden_size
                k_full = hidden_size if stage == "w13" else inter_full
                if tp_size > 1:
                    raw_cpu = hu.canonicalize_stack(raw_dict)
                    raw_dict.clear()
                    sliced_cpu, col_off, act_offset = hu.slice_stack(
                        raw_cpu,
                        stage,
                        parts=nparts,
                        rows_per_part=rows_per_part,
                        k=k_full,
                        lo=lo,
                        hi=hi,
                        experts=num_experts,
                    )
                    del raw_cpu
                    sliced = {
                        k: v.to(device).contiguous() for k, v in sliced_cpu.items()
                    }
                    del sliced_cpu
                else:
                    raw = {
                        k: v.to(device).contiguous()
                        for k, v in hu.canonicalize_stack(raw_dict).items()
                    }
                    raw_dict.clear()
                    sliced, col_off, act_offset = hu.slice_stack(
                        raw,
                        stage,
                        parts=nparts,
                        rows_per_part=rows_per_part,
                        k=k_full,
                        lo=lo,
                        hi=hi,
                        experts=num_experts,
                    )
                    del raw
                grouped = hu.group_rows_by_nbits(sliced)
                del sliced
                soa = hu.repack_int3_soa(grouped)
                del grouped

                layer._hi2_col_off[stage] = col_off
                layer._hi2_act_offset[stage] = act_offset
                layer._hi2_k[stage] = hu.infer_k(soa)
                dev_map: dict[str, torch.Tensor] = {}
                total_slices = int(soa["part_off"].numel()) - 1

                if self.act_mode == "a8":
                    kf = hu.repack_kfirst_i8_blane(soa)
                    cb_i8 = hu.pack_codebooks_i8(
                        kf.get("cb2"),
                        kf.get("cb3"),
                        kf.get("cb4"),
                        kf["row_scale"],
                        kf["part_off"],
                        kf["width_off"],
                        total_slices,
                        device,
                        codebook=self.codebook,
                    )
                    del soa
                    drop_raw = {"row_scale", "cb2", "cb3", "cb4"}
                    for k, v in kf.items():
                        if k in drop_raw:
                            continue
                        t = v.contiguous()
                        layer.register_buffer(f"_hi2_{stage}_{k}", t, persistent=False)
                        dev_map[k] = t
                    for k, v in cb_i8.items():
                        t = v.contiguous()
                        layer.register_buffer(f"_hi2_{stage}_{k}", t, persistent=False)
                        dev_map[k] = t
                    if "col_scale" not in dev_map:
                        empty = torch.empty(0, dtype=torch.float16, device=device)
                        layer.register_buffer(
                            f"_hi2_{stage}_col_scale", empty, persistent=False
                        )
                        dev_map["col_scale"] = empty
                else:
                    kf = hu.repack_kfirst(soa)
                    del soa
                    for k, v in kf.items():
                        t = v.contiguous()
                        layer.register_buffer(f"_hi2_{stage}_{k}", t, persistent=False)
                        dev_map[k] = t
                    for opt in hu.OPTIONAL_FIELDS:
                        if opt not in dev_map:
                            empty = torch.empty(0, dtype=torch.float16, device=device)
                            layer.register_buffer(
                                f"_hi2_{stage}_{opt}", empty, persistent=False
                            )
                            dev_map[opt] = empty
                    cb3_pack = hu.pack_cb3_perm(dev_map["cb3"], total_slices, device)
                    layer.register_buffer(
                        f"_hi2_{stage}_cb3_pack", cb3_pack, persistent=False
                    )
                    dev_map["cb3_pack"] = cb3_pack

                cs = dev_map["col_scale"]
                if cs.numel() > 0 and bool((cs == 1.0).all().item()):
                    cs = torch.empty(0, dtype=torch.float16, device=device)
                    layer.register_buffer(
                        f"_hi2_{stage}_col_scale", cs, persistent=False
                    )
                    dev_map["col_scale"] = cs
                inv_cs = (
                    (1.0 / cs.float()).to(torch.float16).contiguous()
                    if cs.numel() > 0
                    else torch.empty(0, dtype=torch.float16, device=device)
                )
                layer.register_buffer(
                    f"_hi2_{stage}_inv_col_scale", inv_cs, persistent=False
                )
                dev_map["inv_col_scale"] = inv_cs

                empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
                layer.register_buffer(
                    f"_hi2_{stage}_empty_i32", empty_i32, persistent=False
                )
                dev_map["empty_i32"] = empty_i32

                wo = dev_map["width_off"]
                c3 = wo[:, 1]
                c4 = wo[:, 2] - wo[:, 1]
                c2 = wo[:, 3] - wo[:, 2]
                layer._hi2_max_tiles64[stage] = (
                    int(
                        ((c3 + 63) // 64 + (c4 + 63) // 64 + (c2 + 63) // 64)
                        .max()
                        .item()
                    )
                    if wo.numel()
                    else 0
                )
                layer._hi2_max_tiles128[stage] = (
                    int(
                        ((c3 + 127) // 128 + (c4 + 127) // 128 + (c2 + 127) // 128)
                        .max()
                        .item()
                    )
                    if wo.numel()
                    else 0
                )
                layer._hi2_max_tiles256[stage] = (
                    int(
                        ((c3 + 255) // 256 + (c4 + 255) // 256 + (c2 + 255) // 256)
                        .max()
                        .item()
                    )
                    if wo.numel()
                    else 0
                )
                layer._hi2_max_tiles512[stage] = (
                    int(
                        ((c3 + 511) // 512 + (c4 + 511) // 512 + (c2 + 511) // 512)
                        .max()
                        .item()
                    )
                    if wo.numel()
                    else 0
                )
                layer._hi2_weights[stage] = dev_map
                if (
                    device.type == "cuda"
                    and torch.accelerator.memory_reserved(device)
                    - torch.accelerator.memory_allocated(device)
                    > 512 * 1024 * 1024
                ):
                    torch.accelerator.empty_cache()

            layer._hi2_processed = True
        finally:
            layer._hi2_staging.clear()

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
        num_experts = int(layer._hi2_num_experts)
        inter_dim = int(layer._hi2_inter_per_part)
        hidden_dim = int(layer._hi2_hidden_size)

        x16 = x.to(torch.float16).contiguous()
        flat = topk_ids.to(torch.int32).reshape(-1).contiguous()
        prefill = tokens >= self.prefill_min_tokens and num_experts <= 1024
        bm = _BLOCK_M_WIDE if prefill else _block_size_m(tokens, top_k, num_experts)

        sorted_ids, expert_ids, ntpp = moe_align_block_size(
            flat.view(pairs, 1),
            bm,
            num_experts,
            pad_sorted_ids=True,
            ignore_invalid_experts=True,
        )

        w13, w2 = layer._hi2_weights["w13"], layer._hi2_weights["w2"]
        k13, k2 = layer._hi2_k["w13"], layer._hi2_k["w2"]
        cta = (
            ops.moe_prefill_cta_rdna2(expert_ids, ntpp, num_experts, bm)
            if prefill
            else None
        )
        ws = _get_workspace(device)
        out = torch.empty(tokens, hidden_dim, dtype=torch.float16, device=device)
        topk_w_f32 = (
            topk_weights
            if topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()
            else topk_weights.to(torch.float32).contiguous()
        )
        need_f16 = max(pairs * 2 * inter_dim, pairs * hidden_dim)

        if self.act_mode == "a8":
            has_cs13 = w13["inv_col_scale"].numel() > 0
            x13_rows = pairs if has_cs13 else tokens
            act_i8, act_sc, inter_f16 = ws.ensure_a8(
                max(x13_rows * k13, pairs * k2),
                max(x13_rows, pairs),
                need_f16,
            )
            use_fused = os.environ.get(
                "VLLM_HI2_FUSED_FORWARD", "1"
            ) != "0" and hasattr(torch.ops._rocm_C, "hi2_moe_forward_a8_rdna2")
            if use_fused:
                ops.hi2_moe_forward_a8_rdna2(
                    x16,
                    flat,
                    topk_w_f32,
                    sorted_ids,
                    expert_ids,
                    ntpp,
                    ws.empty_i32 if cta is None else cta,
                    w13,
                    w2,
                    layer._hi2_col_off["w13"],
                    layer._hi2_act_offset["w13"],
                    layer._hi2_col_off["w2"],
                    layer._hi2_act_offset["w2"],
                    layer._hi2_max_tiles512["w13"],
                    layer._hi2_max_tiles128["w13"],
                    layer._hi2_max_tiles64["w13"],
                    layer._hi2_max_tiles512["w2"],
                    layer._hi2_max_tiles128["w2"],
                    layer._hi2_max_tiles64["w2"],
                    bm,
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

            gu = inter_f16.narrow(0, 0, pairs * 2 * inter_dim).view(
                pairs, 2 * inter_dim
            )
            y = inter_f16.narrow(0, 0, pairs * hidden_dim).view(pairs, hidden_dim)
            x13_sdiv = top_k if has_cs13 else 1
            x13_eids = flat if has_cs13 else w13["empty_i32"]
            gemm13_sdiv = 1 if has_cs13 else top_k

            xp_i8 = act_i8.narrow(0, 0, x13_rows * k13).view(x13_rows, k13)
            xp_sc = act_sc.narrow(0, 0, x13_rows)
            ops.hi2_moe_transform_i8_rdna2(
                x16,
                x13_sdiv,
                x13_eids,
                w13["inv_col_scale"],
                layer._hi2_col_off["w13"],
                layer._hi2_act_offset["w13"],
                xp_i8,
                xp_sc,
            )
            if cta is not None:
                ops.hi2_moe_prefill_a8_rdna2(
                    xp_i8,
                    xp_sc,
                    gemm13_sdiv,
                    sorted_ids,
                    cta,
                    w13,
                    layer._hi2_max_tiles512["w13"],
                    2,
                    inter_dim,
                    k13,
                    gu,
                )
            else:
                ops.hi2_moe_gemm_a8_rdna2(
                    xp_i8,
                    xp_sc,
                    gemm13_sdiv,
                    sorted_ids,
                    expert_ids,
                    ntpp,
                    w13,
                    layer._hi2_max_tiles128["w13"],
                    layer._hi2_max_tiles64["w13"],
                    bm,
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
                w2["inv_col_scale"],
                layer._hi2_col_off["w2"],
                layer._hi2_act_offset["w2"],
                gate_cap,
                up_cap,
                hp_i8,
                hp_sc,
                swiglu_mode,
            )
            if cta is not None:
                ops.hi2_moe_prefill_a8_rdna2(
                    hp_i8,
                    hp_sc,
                    1,
                    sorted_ids,
                    cta,
                    w2,
                    layer._hi2_max_tiles512["w2"],
                    1,
                    hidden_dim,
                    k2,
                    y,
                )
            else:
                ops.hi2_moe_gemm_a8_rdna2(
                    hp_i8,
                    hp_sc,
                    1,
                    sorted_ids,
                    expert_ids,
                    ntpp,
                    w2,
                    layer._hi2_max_tiles128["w2"],
                    layer._hi2_max_tiles64["w2"],
                    bm,
                    1,
                    hidden_dim,
                    k2,
                    y,
                )
        else:
            act_f16, inter_f16 = ws.ensure_a16(
                max(pairs * k13, pairs * k2),
                need_f16,
            )
            gu = inter_f16.narrow(0, 0, pairs * 2 * inter_dim).view(
                pairs, 2 * inter_dim
            )
            y = inter_f16.narrow(0, 0, pairs * hidden_dim).view(pairs, hidden_dim)
            xp = act_f16.narrow(0, 0, pairs * k13).view(pairs, k13)
            ops.hi2_moe_transform_rdna2(
                x16,
                top_k,
                flat,
                w13["inv_col_scale"],
                layer._hi2_col_off["w13"],
                layer._hi2_act_offset["w13"],
                xp,
            )
            if cta is not None:
                ops.hi2_moe_prefill_rdna2(
                    xp,
                    sorted_ids,
                    cta,
                    w13,
                    layer._hi2_max_tiles256["w13"],
                    2,
                    inter_dim,
                    k13,
                    gu,
                )
            else:
                ops.hi2_moe_gemm_rdna2(
                    xp,
                    sorted_ids,
                    expert_ids,
                    ntpp,
                    w13,
                    layer._hi2_max_tiles128["w13"],
                    layer._hi2_max_tiles64["w13"],
                    bm,
                    2,
                    inter_dim,
                    k13,
                    gu,
                )

            hp = act_f16.narrow(0, 0, pairs * k2).view(pairs, k2)
            ops.hi2_moe_swiglu_transform_rdna2(
                gu,
                flat,
                w2["inv_col_scale"],
                layer._hi2_col_off["w2"],
                layer._hi2_act_offset["w2"],
                gate_cap,
                up_cap,
                hp,
                swiglu_mode,
            )
            if cta is not None:
                ops.hi2_moe_prefill_rdna2(
                    hp,
                    sorted_ids,
                    cta,
                    w2,
                    layer._hi2_max_tiles256["w2"],
                    1,
                    hidden_dim,
                    k2,
                    y,
                )
            else:
                ops.hi2_moe_gemm_rdna2(
                    hp,
                    sorted_ids,
                    expert_ids,
                    ntpp,
                    w2,
                    layer._hi2_max_tiles128["w2"],
                    layer._hi2_max_tiles64["w2"],
                    bm,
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
        if not getattr(layer, "_hi2_processed", False):
            raise RuntimeError(
                f"{layer.layer_name}: HI2MoEMethod weights have not been processed"
            )
        act = str(getattr(layer, "activation", "silu")).lower()
        if "silu" not in act and "swiglu" not in act:
            raise NotImplementedError(f"HI2MoEMethod: unsupported activation {act!r}")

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
        x2 = x.reshape(-1, int(layer._hi2_hidden_size))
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

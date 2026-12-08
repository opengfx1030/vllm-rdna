# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HI2 v6.0 (``hi2v6``) dense linear method for RDNA2 (``gfx1030``)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils import hi2_v5_utils as hv5
from vllm.model_executor.layers.quantization.utils import hi2_v6_utils as hv6
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform

_FIELD_PREFIX = "hi2v6_"


def hi2v6_kernels_available() -> bool:
    """Return True when RDNA2 HI2 v6 dense HIP kernels are compiled and active."""
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx10x

    return (
        on_gfx10x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "hi2v5_transform_i8_rdna2")
        and hasattr(torch.ops._rocm_C, "hi2v6_dense_gemm_a8_rdna2")
    )


def hi2v6_prequant_w8a8_available() -> bool:
    """Return True when pre-quantized W8A8 sdot4 GEMM is compiled."""
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx10x

    return (
        on_gfx10x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "gemm_w8a8_i8_prequant_rdna2")
    )


def _opt_tensors_equal(
    a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], key: str
) -> bool:
    ta, tb = a.get(key), b.get(key)
    a_empty = ta is None or ta.numel() == 0
    b_empty = tb is None or tb.numel() == 0
    if a_empty and b_empty:
        return True
    if a_empty != b_empty:
        return False
    assert ta is not None and tb is not None
    return ta.shape == tb.shape and bool(torch.equal(ta, tb))


class HI2V6LinearMethod(QuantizeMethodBase):
    """Linear & LM-head execution method for HI2 v6.0 (``hi2v6``) checkpoints."""

    def __init__(
        self,
        *,
        optional_fields: set[str] | frozenset[str] = frozenset(),
        codebook: str = "u24_trellis",
        rot_in: int = 128,
        rot_out: int = 1,
        outer_svh: bool = True,
        col_seed: int = hv6.SEED_COL,
        row_seed: int = hv6.SEED_ROW_V6,
        col_off: int = 0,
        row_off: int = 0,
        use_kernels: bool | None = None,
    ) -> None:
        if codebook not in hv6.CODEBOOKS_V6:
            raise ValueError(f"HI2V6LinearMethod: unsupported codebook {codebook!r}")
        if rot_in not in hv6.SUPPORTED_ROT_IN_V6:
            raise ValueError(
                f"HI2V6LinearMethod: rot_in={rot_in} not in {hv6.SUPPORTED_ROT_IN_V6}"
            )
        if rot_out not in hv6.SUPPORTED_ROT_OUT_V6:
            raise ValueError(
                f"HI2V6LinearMethod: rot_out={rot_out} "
                f"not in {hv6.SUPPORTED_ROT_OUT_V6}"
            )
        self.optional_fields = frozenset(optional_fields) & frozenset(
            hv6.OPTIONAL_FIELDS_V6
        )
        self.codebook = codebook
        self.rot_in = int(rot_in)
        self.rot_out = int(rot_out)
        self.outer_svh = bool(outer_svh)
        self.col_seed = int(col_seed)
        self.row_seed = int(row_seed)
        self.col_off = int(col_off)
        self.row_off = int(row_off)
        self.use_kernels = (
            hi2v6_kernels_available() if use_kernels is None else bool(use_kernels)
        )
        self.use_prequant_w8a8 = self.use_kernels and hi2v6_prequant_w8a8_available()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, extra_weight_attrs
        if input_size_per_partition % self.rot_in:
            raise ValueError(
                f"hi2v6: input_size_per_partition={input_size_per_partition} "
                f"must be divisible by rot_in={self.rot_in}"
            )
        layer.hi2v6_k = int(input_size_per_partition)
        layer.hi2v6_n = int(sum(output_partition_sizes))
        layer.hi2v6_params_dtype = params_dtype
        layer._hi2v6_loaded = {}

        fields = hv6.FIELDS_V6 + tuple(
            f for f in hv6.OPTIONAL_FIELDS_V6 if f in self.optional_fields
        )
        for f in fields:
            p = torch.nn.Parameter(
                torch.empty(0, dtype=torch.uint8), requires_grad=False
            )
            set_weight_attrs(p, {"weight_loader": self._make_loader(layer, f)})
            layer.register_parameter(_FIELD_PREFIX + f, p)

    @staticmethod
    def _make_loader(layer: torch.nn.Module, field: str):
        def loader(param, loaded_weight: torch.Tensor, shard_id=None):
            del param
            if shard_id is None:
                shard_id = getattr(loaded_weight, "shard_id", None)
            entry = layer._hi2v6_loaded.setdefault(shard_id, {})
            entry[field] = loaded_weight.detach().to("cpu").clone()

        return loader

    @staticmethod
    def _partitions(layer: torch.nn.Module) -> list[tuple[int, int, int]]:
        rank, tp = int(layer.tp_rank), int(layer.tp_size)
        if isinstance(layer, ParallelLMHead):
            si = layer.shard_indices
            return [
                (
                    int(layer.org_vocab_size),
                    int(si.org_vocab_start_index),
                    int(si.org_vocab_end_index - si.org_vocab_start_index),
                )
            ]
        if isinstance(layer, QKVParallelLinear):
            q = layer.num_heads * layer.head_size
            k = layer.num_kv_heads * layer.head_size
            v = layer.num_kv_heads * layer.v_head_size
            kv_rank = rank // layer.num_kv_head_replicas
            return [
                (layer.total_num_heads * layer.head_size, rank * q, q),
                (layer.total_num_kv_heads * layer.head_size, kv_rank * k, k),
                (layer.total_num_kv_heads * layer.v_head_size, kv_rank * v, v),
            ]
        if isinstance(layer, MergedColumnParallelLinear):
            return [(s, rank * (s // tp), s // tp) for s in layer.output_sizes]
        if isinstance(layer, (RowParallelLinear, ReplicatedLinear)):
            return [(layer.output_size, 0, layer.output_size)]
        n = layer.output_size_per_partition
        return [(layer.output_size, rank * n, n)]

    @staticmethod
    def _covered(shard_id: Any, n: int) -> list[int]:
        if shard_id is None:
            return list(range(n))
        if isinstance(shard_id, str):
            return [{"q": 0, "k": 1, "v": 2}[shard_id]]
        if isinstance(shard_id, tuple):
            return list(shard_id)
        return [int(shard_id)]

    @staticmethod
    def _can_merge(
        prev: dict[str, torch.Tensor],
        cur: dict[str, torch.Tensor],
        prev_row_end: int,
        cur_row_start: int,
        rot_out: int,
    ) -> bool:
        if rot_out > 1 and prev_row_end != cur_row_start:
            return False
        if int(prev["row_scale"].numel()) % hv6.TILE_H_V6 != 0:
            return False
        return all(_opt_tensors_equal(prev, cur, key) for key in hv6.OPTIONAL_FIELDS_V6)

    @torch.no_grad()
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        loaded: dict[Any, dict[str, torch.Tensor]] = layer._hi2v6_loaded
        device = getattr(layer, _FIELD_PREFIX + "codes").device
        parts_spec = self._partitions(layer)
        found: list[dict[str, torch.Tensor] | None] = [None] * len(parts_spec)

        for shard_id, buffers in loaded.items():
            missing = set(hv6.FIELDS_V6) - set(buffers)
            if missing:
                raise ValueError(
                    f"hi2v6: shard {shard_id} of {getattr(layer, 'prefix', '')} "
                    f"is missing {sorted(missing)}"
                )
            t = hv6.canonicalize_linear_v6(buffers)
            idx = self._covered(shard_id, len(parts_spec))
            rows = [parts_spec[i][0] for i in idx]
            actual_rows = int(t["row_scale"].numel())
            if actual_rows != sum(rows):
                raise ValueError(
                    f"hi2v6: shard {shard_id} has {actual_rows} rows, "
                    f"expected {sum(rows)}"
                )
            off = 0
            for i, r in zip(idx, rows):
                found[i] = hv6.slice_linear_v6(
                    t, r_lo=off, r_hi=off + r, rot_in=self.rot_in
                )
                off += r

        parts = [p for p in found if p is not None]
        if len(parts) != len(found):
            pfx = getattr(layer, "prefix", "")
            raise ValueError(f"hi2v6: not every output partition loaded for {pfx}")
        layer._hi2v6_loaded.clear()

        k_part = int(layer.hi2v6_k)
        k_full = hv6.infer_k_v6(
            parts[0]["tile_code_id"], int(parts[0]["row_scale"].numel())
        )
        col_off_seg = self.col_off
        k_lo: int | None = None
        k_hi: int | None = None
        if k_part != k_full:
            if not isinstance(layer, RowParallelLinear):
                raise ValueError(
                    f"hi2v6: checkpoint K={k_full} != layer K={k_part} "
                    "on non-RowParallel layer"
                )
            k_lo = int(layer.tp_rank) * k_part
            k_hi = k_lo + k_part
            col_off_seg = self.col_off + k_lo

        sliced: list[tuple[dict[str, torch.Tensor], int, int]] = []
        for p, (full, start, n) in zip(parts, parts_spec):
            r_lo = None if (start, n) == (0, full) else start
            r_hi = None if (start, n) == (0, full) else start + n
            sp = hv6.slice_linear_v6(
                p,
                r_lo=r_lo,
                r_hi=r_hi,
                k_lo=k_lo,
                k_hi=k_hi,
                rot_in=self.rot_in,
            )
            sliced.append((sp, start, n))

        groups: list[tuple[list[dict[str, torch.Tensor]], int, int]] = []
        for sp, start, n in sliced:
            if groups and self._can_merge(
                groups[-1][0][-1], sp, groups[-1][2], start, self.rot_out
            ):
                groups[-1][0].append(sp)
                groups[-1] = (groups[-1][0], groups[-1][1], start + n)
            else:
                groups.append(([sp], start, start + n))

        segments: list[dict[str, Any]] = []
        empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
        empty_u8 = torch.empty(0, dtype=torch.uint8, device=device)
        empty_i8 = torch.empty(0, dtype=torch.int8, device=device)
        empty_f16 = torch.empty(0, dtype=torch.float16, device=device)

        for seg_idx, (grp, r_start, _r_end) in enumerate(groups):
            merged = hv6.concat_linear_v6(grp)
            row_count = int(merged["row_scale"].numel())
            seg_entry: dict[str, Any] = {
                "rows": row_count,
                "k": k_part,
                "col_off": col_off_seg,
                "row_off": self.row_off + r_start,
                "needs_transform": seg_idx == 0,
            }
            if self.use_kernels:
                tc_cpu = merged["tile_code_id"]
                cid0 = int(tc_cpu[0].item())
                is_uniform = bool((tc_cpu == cid0).all().item())
                rs = (
                    merged["row_scale"]
                    .to(device=device, dtype=torch.float32)
                    .contiguous()
                )
                codes = (
                    merged["codes"].to(device=device, dtype=torch.int32).contiguous()
                )
                is_plain8 = is_uniform and cid0 == hv6.PLAIN8_CODE_ID

                if (
                    is_plain8
                    and self.use_prequant_w8a8
                    and self.rot_out == 1
                    and (k_part % 64) == 0
                ):
                    w_i8 = hv6.unpack_plain8_to_rowmajor_i8(codes, row_count, k_part)
                    del codes
                    layer.register_buffer(
                        f"_hi2v6_s{seg_idx}_w_i8", w_i8, persistent=False
                    )
                    layer.register_buffer(
                        f"_hi2v6_s{seg_idx}_row_scale", rs, persistent=False
                    )
                    seg_entry["is_plain8"] = True
                    seg_entry["w_i8"] = w_i8
                    seg_entry["row_scale"] = rs
                    seg_entry["inv_col_scale"] = empty_f16
                else:
                    if is_uniform:
                        spec = hv6.code_spec_v6(cid0)
                        codes_dev = hv6.repack_u24_soa_v6(
                            codes,
                            1,
                            row_count // hv6.TILE_H_V6,
                            k_part // hv6.TILE_W_V6,
                            spec.n_words,
                        )
                        del codes
                        tile_off_dev = empty_i32
                        tile_cid_dev = empty_u8
                        uniform_cid = cid0
                    else:
                        codes_dev = codes
                        tile_off_dev = (
                            merged["tile_off"]
                            .to(device=device, dtype=torch.int32)
                            .contiguous()
                        )
                        tile_cid_dev = tc_cpu.to(
                            device=device, dtype=torch.uint8
                        ).contiguous()
                        uniform_cid = -1

                    cb3_a = (
                        merged["cb3_a"].to(device=device, dtype=torch.int8).contiguous()
                        if merged.get("cb3_a") is not None
                        else empty_i8
                    )
                    cb3_b = (
                        merged["cb3_b"].to(device=device, dtype=torch.int8).contiguous()
                        if merged.get("cb3_b") is not None
                        else empty_i8
                    )
                    for bk, bv in (
                        ("codes", codes_dev),
                        ("tile_off", tile_off_dev),
                        ("tile_code_id", tile_cid_dev),
                        ("row_scale", rs),
                        ("cb3_a", cb3_a),
                        ("cb3_b", cb3_b),
                    ):
                        layer.register_buffer(
                            f"_hi2v6_s{seg_idx}_{bk}", bv, persistent=False
                        )
                        seg_entry[bk] = bv
                    seg_entry["is_plain8"] = False
                    seg_entry["uniform_cid"] = uniform_cid
                    seg_entry["inv_col_scale"] = empty_f16
            else:
                q_w = hv6.decode_tiles_v6(
                    merged["codes"],
                    merged["tile_off"],
                    merged["tile_code_id"],
                    row_count,
                    k_part,
                    cb3_a=merged.get("cb3_a"),
                    cb3_b=merged.get("cb3_b"),
                    strict=True,
                ).to(device=device)
                rs = (
                    merged["row_scale"]
                    .to(device=device, dtype=torch.float32)
                    .contiguous()
                )
                layer.register_buffer(f"_hi2v6_s{seg_idx}_q_w", q_w, persistent=False)
                layer.register_buffer(f"_hi2v6_s{seg_idx}_rs", rs, persistent=False)
                seg_entry["q_w"] = q_w
                seg_entry["row_scale"] = rs
            segments.append(seg_entry)

        layer._hi2v6_segments = segments
        layer._hi2v6_multiseg = None
        if (
            self.use_kernels
            and self.use_prequant_w8a8
            and self.rot_out == 1
            and 2 <= len(segments) <= 3
            and all(
                s.get("is_plain8", False)
                and s["k"] == k_part
                and s["col_off"] == col_off_seg
                and (k_part % 64) == 0
                for s in segments
            )
            and hasattr(torch.ops._rocm_C, "hi2v5_transform_i8_batched_rdna2")
            and hasattr(torch.ops._rocm_C, "gemm_w8a8_i8_prequant_multiseg_rdna2")
        ):
            rows_per_seg = [int(s["rows"]) for s in segments]
            w_i8_cat = torch.cat([s["w_i8"] for s in segments], dim=0).contiguous()
            rs_cat = torch.cat([s["row_scale"] for s in segments], dim=0).contiguous()
            inv_cs_stack = torch.ones(
                (len(segments), k_part), dtype=torch.float16, device=device
            ).contiguous()
            for seg_idx, s in enumerate(segments):
                for bk in list(s.keys()):
                    if isinstance(s[bk], torch.Tensor):
                        del s[bk]
                    attr = f"_hi2v6_s{seg_idx}_{bk}"
                    if hasattr(layer, attr):
                        delattr(layer, attr)
            layer.register_buffer("_hi2v6_ms_w_i8", w_i8_cat, persistent=False)
            layer.register_buffer("_hi2v6_ms_row_scale", rs_cat, persistent=False)
            layer.register_buffer("_hi2v6_ms_inv_cs", inv_cs_stack, persistent=False)
            end0 = rows_per_seg[0]
            end1 = end0 + rows_per_seg[1]
            layer._hi2v6_multiseg = {
                "s": len(rows_per_seg),
                "k": k_part,
                "col_off": col_off_seg,
                "total_rows": sum(rows_per_seg),
                "end0": end0,
                "end1": end1,
                "w_i8": w_i8_cat,
                "row_scale": rs_cat,
                "inv_cs": inv_cs_stack,
            }

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        m, k = x2.shape
        segments: list[dict[str, Any]] = layer._hi2v6_segments
        ms: dict[str, Any] | None = getattr(layer, "_hi2v6_multiseg", None)
        expected_out = (
            int(layer.num_embeddings_per_partition)
            if isinstance(layer, ParallelLMHead)
            else (
                int(ms["total_rows"])
                if ms is not None
                else sum(int(s["rows"]) for s in segments)
            )
        )
        if m == 0:
            y = x.new_empty((0, expected_out))
            return y.reshape(*orig_shape[:-1], expected_out)

        if self.use_kernels:
            x16 = x2.to(torch.float16).contiguous()
            if ms is not None:
                x_i8_all = torch.empty(
                    (ms["s"], m, k), dtype=torch.int8, device=x.device
                )
                x_sc_all = torch.empty(
                    (ms["s"], m), dtype=torch.float32, device=x.device
                )
                y = torch.empty(
                    (m, ms["total_rows"]), dtype=torch.float16, device=x.device
                )
                ops.hi2v5_transform_i8_batched_rdna2(
                    x16,
                    ms["inv_cs"],
                    self.col_seed,
                    ms["col_off"],
                    self.rot_in,
                    x_i8_all,
                    x_sc_all,
                )
                ops.gemm_w8a8_i8_prequant_multiseg_rdna2(
                    x_i8_all,
                    x_sc_all,
                    ms["w_i8"],
                    ms["row_scale"],
                    y,
                    ms["end0"],
                    ms["end1"],
                )
            elif self.rot_out == 1:
                x_i8 = torch.empty((m, k), dtype=torch.int8, device=x.device)
                x_sc = torch.empty((m,), dtype=torch.float32, device=x.device)
                total_rows = sum(int(s["rows"]) for s in segments)
                y = torch.empty((m, total_rows), dtype=torch.float16, device=x.device)
                col_off = 0
                for seg in segments:
                    if seg.get("needs_transform", True):
                        ops.hi2v5_transform_i8_rdna2(
                            x16,
                            seg["inv_col_scale"],
                            self.col_seed,
                            seg["col_off"],
                            self.rot_in,
                            x_i8,
                            x_sc,
                        )
                    if self.use_prequant_w8a8 and seg.get("is_plain8", False):
                        ops.gemm_w8a8_i8_prequant_rdna2(
                            x_i8,
                            x_sc,
                            seg["w_i8"],
                            seg["row_scale"],
                            y,
                            col_off,
                            -1,
                        )
                    else:
                        ops.hi2v6_dense_gemm_a8_rdna2(
                            x_i8,
                            x_sc,
                            seg["codes"],
                            seg["tile_off"],
                            seg["tile_code_id"],
                            seg["row_scale"],
                            seg["cb3_a"],
                            seg["cb3_b"],
                            seg["uniform_cid"],
                            y,
                            col_off,
                            True,
                        )
                    col_off += int(seg["rows"])
            else:
                x_i8 = torch.empty((m, k), dtype=torch.int8, device=x.device)
                x_sc = torch.empty((m,), dtype=torch.float32, device=x.device)
                outs: list[torch.Tensor] = []
                for seg in segments:
                    if seg.get("needs_transform", True):
                        ops.hi2v5_transform_i8_rdna2(
                            x16,
                            seg["inv_col_scale"],
                            self.col_seed,
                            seg["col_off"],
                            self.rot_in,
                            x_i8,
                            x_sc,
                        )
                    seg_out = torch.empty(
                        (m, seg["rows"]), dtype=torch.float16, device=x.device
                    )
                    ops.hi2v6_dense_gemm_a8_rdna2(
                        x_i8,
                        x_sc,
                        seg["codes"],
                        seg["tile_off"],
                        seg["tile_code_id"],
                        seg["row_scale"],
                        seg["cb3_a"],
                        seg["cb3_b"],
                        seg["uniform_cid"],
                        seg_out,
                        0,
                        not self.outer_svh,
                    )
                    seg_unrot = hv5.unrot_output_1d_v5(
                        seg_out,
                        rot_out=self.rot_out,
                        row_seed=self.row_seed,
                        row_off=seg["row_off"],
                    )
                    if self.outer_svh:
                        seg_unrot = seg_unrot * seg["row_scale"].to(torch.float64)
                    outs.append(seg_unrot.to(torch.float16))
                y = outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)
        else:
            outs = []
            for seg in segments:
                x_rot = hv5.rot_activation_1d_v5(
                    x2,
                    None,
                    rot_in=self.rot_in,
                    col_seed=self.col_seed,
                    col_off=seg["col_off"],
                )
                xq, xsc = hv5.quantize_activation_a8_pertok(x_rot)
                y_rot = (
                    F.linear(xq.to(torch.float32), seg["q_w"].to(torch.float32)) * xsc
                ).to(torch.float64)
                rs = seg["row_scale"].to(torch.float64)
                if self.outer_svh:
                    if self.rot_out > 1:
                        y_rot = hv5.unrot_output_1d_v5(
                            y_rot,
                            rot_out=self.rot_out,
                            row_seed=self.row_seed,
                            row_off=seg["row_off"],
                        )
                    seg_out = (y_rot * rs).to(torch.float32)
                else:
                    y_scaled = y_rot * rs
                    if self.rot_out > 1:
                        y_scaled = hv5.unrot_output_1d_v5(
                            y_scaled,
                            rot_out=self.rot_out,
                            row_seed=self.row_seed,
                            row_off=seg["row_off"],
                        )
                    seg_out = y_scaled.to(torch.float32)
                outs.append(seg_out)
            y = outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)

        if isinstance(layer, ParallelLMHead) and y.shape[-1] < expected_out:
            y = F.pad(y, (0, expected_out - y.shape[-1]))
        orig_dtype = layer.hi2v6_params_dtype
        y = y.to(orig_dtype)
        if bias is not None:
            y = y + bias.to(orig_dtype)
        return y.reshape(*orig_shape[:-1], y.shape[-1])

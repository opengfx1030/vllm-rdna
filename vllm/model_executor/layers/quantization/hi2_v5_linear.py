# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HI2 v5.0 (``hi2v5``) dense linear method for RDNA2 (``gfx1030``)."""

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
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform

_FIELD_PREFIX = "hi2v5_"


def hi2v5_kernels_available() -> bool:
    """Return True when RDNA2 HI2 v5 dense HIP kernels are compiled and active."""
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx10x

    return (
        on_gfx10x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "hi2v5_transform_i8_rdna2")
        and hasattr(torch.ops._rocm_C, "hi2v5_dense_gemm_a8_rdna2")
    )


def hi2v5_prequant_w8a8_available() -> bool:
    """Return True when pre-quantized W8A8 sdot4 prefill GEMM is compiled."""
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx10x

    return (
        on_gfx10x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "gemm_w8a8_i8_prequant_rdna2")
    )


def _canonicalize_linear_v5(
    buffers: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {
        "codes": buffers["codes"].reshape(-1).to(torch.int32).contiguous(),
        "block_off": buffers["block_off"].reshape(-1).to(torch.int64).to(torch.int32),
        "block_nbits": buffers["block_nbits"].reshape(-1).to(torch.uint8).contiguous(),
        "row_scale": buffers["row_scale"].reshape(-1).to(torch.float32).contiguous(),
    }
    if buffers.get("col_scale") is not None and buffers["col_scale"].numel() > 0:
        out["col_scale"] = (
            buffers["col_scale"].reshape(-1).to(torch.float16).contiguous()
        )
    for nb in hv5.QUANT_NBITS_V5:
        cb = hv5._get_cb(buffers, nb)
        if cb is not None:
            out[f"cb{nb}"] = cb.reshape(1 << nb).to(torch.int8).contiguous()
    return out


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


def _concat_linear_v5(parts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if len(parts) == 1:
        return parts[0]
    codes_l, bn_l, rs_l = [], [], []
    bo_l = [0]
    off = 0
    for idx, p in enumerate(parts):
        r_p = int(p["row_scale"].numel())
        if idx + 1 < len(parts) and (r_p % hv5.ROW_GROUP_V5) != 0:
            raise ValueError(f"hi2v5: cannot concat non-64-aligned partition (R={r_p})")
        codes_l.append(p["codes"])
        bn_l.append(p["block_nbits"])
        rs_l.append(p["row_scale"])
        bo_p = p["block_off"].to(torch.int64).tolist()
        for w in bo_p[1:]:
            bo_l.append(off + w)
        off = bo_l[-1]

    out: dict[str, torch.Tensor] = {
        "codes": torch.cat(codes_l),
        "block_off": torch.tensor(
            bo_l, dtype=torch.int32, device=parts[0]["codes"].device
        ),
        "block_nbits": torch.cat(bn_l),
        "row_scale": torch.cat(rs_l),
    }
    if parts[0].get("col_scale") is not None and parts[0]["col_scale"].numel() > 0:
        out["col_scale"] = parts[0]["col_scale"]
    for nb in hv5.QUANT_NBITS_V5:
        key = f"cb{nb}"
        if parts[0].get(key) is not None:
            out[key] = parts[0][key]
    return out


class HI2V5LinearMethod(QuantizeMethodBase):
    """Linear & LM-head execution method for HI2 v5.0 (``hi2v5``) checkpoints."""

    def __init__(
        self,
        *,
        optional_fields: set[str] | frozenset[str] = frozenset(),
        codebook: str = "gauss_lm_i8",
        rot_in: int = 128,
        rot_out: int = 1,
        col_seed: int = hv5.SEED_COL,
        row_seed: int = hv5.SEED_ROW,
        col_off: int = 0,
        row_off: int = 0,
        use_kernels: bool | None = None,
    ) -> None:
        if codebook not in hv5.CODEBOOKS_V5:
            raise ValueError(f"HI2V5LinearMethod: unsupported codebook {codebook!r}")
        if rot_in not in hv5.SUPPORTED_ROT_IN_V5:
            raise ValueError(
                f"HI2V5LinearMethod: rot_in={rot_in} not in {hv5.SUPPORTED_ROT_IN_V5}"
            )
        if rot_out not in hv5.SUPPORTED_ROT_OUT_V5:
            raise ValueError(
                f"HI2V5LinearMethod: rot_out={rot_out} "
                f"not in {hv5.SUPPORTED_ROT_OUT_V5}"
            )
        self.optional_fields = frozenset(optional_fields) & frozenset(
            hv5.OPTIONAL_FIELDS_V5
        )
        self.codebook = codebook
        self.rot_in = int(rot_in)
        self.rot_out = int(rot_out)
        self.col_seed = int(col_seed)
        self.row_seed = int(row_seed)
        self.col_off = int(col_off)
        self.row_off = int(row_off)
        self.use_kernels = (
            hi2v5_kernels_available() if use_kernels is None else bool(use_kernels)
        )
        self.use_prequant_w8a8 = self.use_kernels and hi2v5_prequant_w8a8_available()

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
                f"hi2v5: input_size_per_partition={input_size_per_partition} "
                f"must be divisible by rot_in={self.rot_in}"
            )
        layer.hi2v5_k = int(input_size_per_partition)
        layer.hi2v5_n = int(sum(output_partition_sizes))
        layer.hi2v5_params_dtype = params_dtype
        layer._hi2v5_loaded = {}

        fields = hv5.FIELDS_V5 + tuple(
            f for f in hv5.OPTIONAL_FIELDS_V5 if f in self.optional_fields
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
            entry = layer._hi2v5_loaded.setdefault(shard_id, {})
            entry[field] = loaded_weight.detach().to("cpu").clone()

        return loader

    @staticmethod
    def _partitions(layer: torch.nn.Module) -> list[tuple[int, int, int]]:
        """Return ``[(ckpt_rows, rank_row_start, rank_rows)]`` per logical partition."""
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
        if int(prev["row_scale"].numel()) % hv5.ROW_GROUP_V5 != 0:
            return False
        for key in ("col_scale", "cb2", "cb3", "cb4"):
            if not _opt_tensors_equal(prev, cur, key):
                return False
        return True

    @torch.no_grad()
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        loaded: dict[Any, dict[str, torch.Tensor]] = layer._hi2v5_loaded
        device = getattr(layer, _FIELD_PREFIX + "codes").device
        parts_spec = self._partitions(layer)
        found: list[dict[str, torch.Tensor] | None] = [None] * len(parts_spec)

        for shard_id, buffers in loaded.items():
            missing = set(hv5.FIELDS_V5) - set(buffers)
            if missing:
                raise ValueError(
                    f"hi2v5: shard {shard_id} of {getattr(layer, 'prefix', '')} "
                    f"is missing {sorted(missing)}"
                )
            t = _canonicalize_linear_v5(buffers)
            idx = self._covered(shard_id, len(parts_spec))
            rows = [parts_spec[i][0] for i in idx]
            actual_rows = int(t["row_scale"].numel())
            if actual_rows != sum(rows):
                raise ValueError(
                    f"hi2v5: shard {shard_id} has {actual_rows} rows, "
                    f"expected {sum(rows)}"
                )
            off = 0
            for i, r in zip(idx, rows):
                found[i] = hv5.slice_linear_v5(
                    t, r_lo=off, r_hi=off + r, rot_in=self.rot_in
                )
                off += r

        parts = [p for p in found if p is not None]
        if len(parts) != len(found):
            pfx = getattr(layer, "prefix", "")
            raise ValueError(f"hi2v5: not every output partition loaded for {pfx}")
        layer._hi2v5_loaded.clear()

        k_part = int(layer.hi2v5_k)
        k_full = hv5.infer_k_v5(
            parts[0]["block_off"],
            parts[0]["block_nbits"],
            int(parts[0]["row_scale"].numel()),
        )
        col_off_seg = self.col_off
        k_lo: int | None = None
        k_hi: int | None = None
        if k_part != k_full:
            if not isinstance(layer, RowParallelLinear):
                raise ValueError(
                    f"hi2v5: checkpoint K={k_full} != layer K={k_part} "
                    "on non-RowParallel layer"
                )
            k_lo = int(layer.tp_rank) * k_part
            k_hi = k_lo + k_part
            col_off_seg = self.col_off + k_lo

        sliced: list[tuple[dict[str, torch.Tensor], int, int]] = []
        for p, (full, start, n) in zip(parts, parts_spec):
            r_lo = None if (start, n) == (0, full) else start
            r_hi = None if (start, n) == (0, full) else start + n
            sp = hv5.slice_linear_v5(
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
        prev_cs_key: tuple[int, int] | None = None
        for seg_idx, (grp, r_start, _r_end) in enumerate(groups):
            merged = _concat_linear_v5(grp)
            row_count = int(merged["row_scale"].numel())
            seg_entry: dict[str, Any] = {
                "rows": row_count,
                "k": k_part,
                "col_off": col_off_seg,
                "row_off": self.row_off + r_start,
            }
            if self.use_kernels:
                dev = hv5.to_a8_blane_dense(
                    {k: v.to(device).contiguous() for k, v in merged.items()},
                    codebook=self.codebook,
                )
                cs = dev.pop(
                    "col_scale", torch.empty(0, dtype=torch.float16, device=device)
                )
                if cs.numel() > 0 and bool((cs == 1.0).all().item()):
                    cs = torch.empty(0, dtype=torch.float16, device=device)
                inv_cs = (
                    (1.0 / cs.float()).to(torch.float16).contiguous()
                    if cs.numel() > 0
                    else torch.empty(0, dtype=torch.float16, device=device)
                )
                dev["inv_col_scale"] = inv_cs
                for bk, bv in dev.items():
                    buf = bv.contiguous()
                    layer.register_buffer(
                        f"_hi2v5_s{seg_idx}_{bk}", buf, persistent=False
                    )
                    seg_entry[bk] = buf
                is_plain8 = bool((seg_entry["block_nbits"] == 8).all().item())
                seg_entry["is_plain8"] = is_plain8
                if is_plain8:
                    seg_entry["w_i8"] = (
                        seg_entry["codes"].view(torch.int8).view(row_count, k_part)
                    )
                cs_key = (
                    int(inv_cs.data_ptr()) if inv_cs.numel() > 0 else 0,
                    col_off_seg,
                )
                seg_entry["needs_transform"] = cs_key != prev_cs_key
                prev_cs_key = cs_key
            else:
                w = hv5.dequantize_linear_v5(
                    merged, codebook=self.codebook, r_override=row_count
                ).to(device=device, dtype=torch.float32)
                cs = merged.get("col_scale")
                cs_dev = (
                    cs.to(device=device, dtype=torch.float16).contiguous()
                    if cs is not None and cs.numel() > 0
                    else None
                )
                layer.register_buffer(f"_hi2v5_s{seg_idx}_w", w, persistent=False)
                if cs_dev is not None:
                    layer.register_buffer(
                        f"_hi2v5_s{seg_idx}_cs", cs_dev, persistent=False
                    )
                seg_entry["weight_f32"] = w
                seg_entry["col_scale"] = cs_dev
            segments.append(seg_entry)

        layer._hi2v5_segments = segments
        layer._hi2v5_multiseg = None
        if (
            self.use_kernels
            and self.use_prequant_w8a8
            and self.rot_out == 1
            and 2 <= len(segments) <= 3
            and all(
                s.get("is_plain8", False)
                and s["k"] == k_part
                and s["col_off"] == col_off_seg
                and int(s["k"]) % 16 == 0
                for s in segments
            )
            and hasattr(torch.ops._rocm_C, "hi2v5_transform_i8_batched_rdna2")
            and hasattr(torch.ops._rocm_C, "gemm_w8a8_i8_prequant_multiseg_rdna2")
        ):
            rows_per_seg = [int(s["rows"]) for s in segments]
            w_i8_cat = torch.cat([s["w_i8"] for s in segments], dim=0).contiguous()
            rs_cat = torch.cat([s["row_scale"] for s in segments], dim=0).contiguous()
            inv_cs_list = [
                s["inv_col_scale"]
                if s["inv_col_scale"].numel() > 0
                else torch.ones(k_part, dtype=torch.float16, device=device)
                for s in segments
            ]
            inv_cs_stack = torch.stack(inv_cs_list, dim=0).contiguous()
            for seg_idx, s in enumerate(segments):
                for bk in list(s.keys()):
                    if isinstance(s[bk], torch.Tensor):
                        del s[bk]
                    attr = f"_hi2v5_s{seg_idx}_{bk}"
                    if hasattr(layer, attr):
                        delattr(layer, attr)
            layer.register_buffer("_hi2v5_ms_w_i8", w_i8_cat, persistent=False)
            layer.register_buffer("_hi2v5_ms_row_scale", rs_cat, persistent=False)
            layer.register_buffer("_hi2v5_ms_inv_cs", inv_cs_stack, persistent=False)
            end0 = rows_per_seg[0]
            end1 = end0 + rows_per_seg[1]
            layer._hi2v5_multiseg = {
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
        segments: list[dict[str, Any]] = layer._hi2v5_segments
        ms: dict[str, Any] | None = getattr(layer, "_hi2v5_multiseg", None)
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
                        ops.hi2v5_dense_gemm_a8_rdna2(
                            x_i8,
                            x_sc,
                            seg["codes"],
                            seg["block_off"],
                            seg["block_nbits"],
                            seg["row_scale"],
                            seg["cb2_i8"],
                            seg["cb3_i8"],
                            seg["cb4_i8"],
                            y,
                            col_off,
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
                    if self.use_prequant_w8a8 and seg.get("is_plain8", False):
                        ops.gemm_w8a8_i8_prequant_rdna2(
                            x_i8,
                            x_sc,
                            seg["w_i8"],
                            seg["row_scale"],
                            seg_out,
                            0,
                            -1,
                        )
                    else:
                        ops.hi2v5_dense_gemm_a8_rdna2(
                            x_i8,
                            x_sc,
                            seg["codes"],
                            seg["block_off"],
                            seg["block_nbits"],
                            seg["row_scale"],
                            seg["cb2_i8"],
                            seg["cb3_i8"],
                            seg["cb4_i8"],
                            seg_out,
                        )
                    seg_out = hv5.unrot_output_1d_v5(
                        seg_out,
                        rot_out=self.rot_out,
                        row_seed=self.row_seed,
                        row_off=seg["row_off"],
                    ).to(torch.float16)
                    outs.append(seg_out)
                y = outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)
        else:
            outs = []
            for seg in segments:
                x_rot = hv5.rot_activation_1d_v5(
                    x2,
                    seg["col_scale"],
                    rot_in=self.rot_in,
                    col_seed=self.col_seed,
                    col_off=seg["col_off"],
                )
                xq, xsc = hv5.quantize_activation_a8_pertok(x_rot)
                seg_out = F.linear(xq.float() * xsc, seg["weight_f32"])
                if self.rot_out > 1:
                    seg_out = hv5.unrot_output_1d_v5(
                        seg_out,
                        rot_out=self.rot_out,
                        row_seed=self.row_seed,
                        row_off=seg["row_off"],
                    ).float()
                outs.append(seg_out)
            y = outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)

        if isinstance(layer, ParallelLMHead) and y.shape[-1] < expected_out:
            y = F.pad(y, (0, expected_out - y.shape[-1]))
        y = y.to(orig_dtype := layer.hi2v5_params_dtype)
        if bias is not None:
            y = y + bias.to(orig_dtype)
        return y.reshape(*orig_shape[:-1], y.shape[-1])

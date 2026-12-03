# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA2 (gfx1030) FITQ FusedMoE method supporting mixed trellis codes & EP."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F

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
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts
    from vllm.model_executor.model_loader.fitq_reader import FitqReader

_MAX_TOKENS_PER_CALL = 1024
_WS_CHUNK_ELEMS = 256 * 1024


def _align_up(n: int, step: int) -> int:
    return ((n + step - 1) // step) * step


def fitq_kernels_available() -> bool:
    """Return True when RDNA2 FITQ kernels are compiled in ``_rocm_C``."""
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx10x

    return (
        on_gfx10x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "fitq_moe_gemm_a8_rdna2")
    )


class _FITQMoEWorkspace:
    """Stream-keyed workspace shared across FITQ MoE layers on one device."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.act_i8 = torch.empty(0, dtype=torch.int8, device=device)
        self.act_sc = torch.empty(0, dtype=torch.float32, device=device)
        self.act_sum = torch.empty(0, dtype=torch.int32, device=device)
        self.inter_f16 = torch.empty(0, dtype=torch.float16, device=device)
        self.local_eids = torch.empty(0, dtype=torch.int32, device=device)

    def ensure_eids(self, need_pairs: int) -> torch.Tensor:
        if self.local_eids.numel() < need_pairs:
            self.local_eids = torch.empty(
                _align_up(need_pairs, _WS_CHUNK_ELEMS),
                dtype=torch.int32,
                device=self.device,
            )
        return self.local_eids.narrow(0, 0, need_pairs)

    def ensure(
        self, need_i8: int, need_sc: int, need_f16: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.act_i8.numel() < need_i8:
            self.act_i8 = torch.empty(
                _align_up(need_i8, _WS_CHUNK_ELEMS),
                dtype=torch.int8,
                device=self.device,
            )
        if self.act_sc.numel() < need_sc:
            n_sc = _align_up(need_sc, _WS_CHUNK_ELEMS)
            self.act_sc = torch.empty(n_sc, dtype=torch.float32, device=self.device)
            self.act_sum = torch.empty(n_sc, dtype=torch.int32, device=self.device)
        if self.inter_f16.numel() < need_f16:
            self.inter_f16 = torch.empty(
                _align_up(need_f16, _WS_CHUNK_ELEMS),
                dtype=torch.float16,
                device=self.device,
            )
        return (
            self.act_i8.narrow(0, 0, need_i8),
            self.act_sc.narrow(0, 0, need_sc),
            self.act_sum.narrow(0, 0, need_sc),
            self.inter_f16.narrow(0, 0, need_f16),
        )


_WORKSPACES: dict[tuple[torch.device, int], _FITQMoEWorkspace] = {}


def _get_workspace(device: torch.device) -> _FITQMoEWorkspace:
    sid = (
        int(torch.cuda.current_stream(device).cuda_stream)
        if device.type == "cuda"
        else 0
    )
    key = (device, sid)
    ws = _WORKSPACES.get(key)
    if ws is None:
        ws = _FITQMoEWorkspace(device)
        _WORKSPACES[key] = ws
    return ws


def _block_size_m(num_tokens: int, top_k: int, num_experts: int) -> int:
    avg = -(-num_tokens * top_k // max(num_experts, 1))
    if avg <= 1:
        return 1
    if avg <= 2:
        return 2
    if avg <= 4:
        return 4
    return 8


def _fwht_torch(x: torch.Tensor, b: int) -> torch.Tensor:
    """Exact orthonormal Sylvester FWHT along last dim in fp32 (ref path)."""
    if b <= 1:
        return x
    orig = x.shape
    y = x.reshape(-1, x.shape[-1] // b, b).to(torch.float32)
    h = 1
    while h < b:
        y = y.reshape(y.shape[0], y.shape[1], b // (2 * h), 2, h)
        a, c = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + c, a - c), dim=-2)
        h *= 2
    return (y.reshape(*orig) / math.sqrt(b)).to(x.dtype)


def _apply_signs_torch(x: torch.Tensor, signs_i32: torch.Tensor) -> torch.Tensor:
    if signs_i32.numel() == 0:
        return x
    n = x.shape[-1]
    idx = torch.arange(n, device=x.device, dtype=torch.int64)
    bits = (signs_i32.to(torch.int64)[idx >> 5] >> (idx & 31)) & 1
    mult = torch.where(bits.bool(), -1.0, 1.0).to(x.dtype)
    return x * mult


class FITQMoEMethod(FusedMoEMethodBase):
    """RDNA2 FITQ routed-expert execution (EP-capable, mixed t2..t6 per expert)."""

    def __init__(self, moe: FusedMoEConfig) -> None:
        super().__init__(moe)
        self.splitk_max_tokens = int(
            os.environ.get("VLLM_FITQ_SPLITK_MAX_TOKENS", "24")
        )
        self.prefill_min_tokens = int(
            os.environ.get("VLLM_FITQ_PREFILL_MIN_TOKENS", "896")
        )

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
        loader = extra_weight_attrs.get("weight_loader")
        # Dummy parameters satisfy vLLM state tracking; real packed expert
        # buffers are populated directly by FITQModelLoader via load_layer_experts().
        for name in ("w13_weight", "w2_weight"):
            dummy = torch.nn.Parameter(
                torch.empty(num_experts, 1, dtype=torch.uint8), requires_grad=False
            )
            if loader is not None:
                set_weight_attrs(dummy, {"weight_loader": loader})
            layer.register_parameter(name, dummy)

        layer._fitq_local_experts = num_experts
        layer._fitq_hidden_size = hidden_size
        layer._fitq_inter_per_part = intermediate_size_per_partition
        fitq_weights: dict[str, dict[str, Any]] = {}
        layer._fitq_weights = fitq_weights
        layer._fitq_processed = False

    def load_layer_experts(
        self,
        layer: RoutedExperts,
        reader: FitqReader,
        layer_prefix: str,
        *,
        device: torch.device,
    ) -> None:
        """Load local experts' FITQ packed streams, scales, and signs onto GPU."""
        from vllm.model_executor.model_loader.fitq_reader import (
            CODE_NAME_TO_ID,
            CODE_WORDS,
        )

        emap = getattr(layer, "expert_map", None)
        global_E = int(layer.global_num_experts)
        local_E = int(layer._fitq_local_experts)
        tp_rank = int(self.moe.tp_rank)
        tp_size = int(self.moe.tp_size)

        if emap is None and tp_size > 1:
            raise NotImplementedError(
                "FITQMoEMethod with TP > 1 requires EP enabled (all experts intact "
                "or matching local shard)."
            )

        local_to_global: list[int] = [-1] * local_E
        if emap is None:
            local_to_global = list(range(local_E))
        else:
            emap_cpu = emap.detach().cpu().tolist()
            for g_id, l_id in enumerate(emap_cpu):
                if l_id >= 0:
                    local_to_global[int(l_id)] = g_id
        if any(g < 0 for g in local_to_global):
            raise RuntimeError(
                f"{layer.layer_name}: incomplete local_to_global expert map "
                f"(global_E={global_E}, local_E={local_E}, tp_rank={tp_rank})"
            )

        for stage, suffix, exp_n, exp_k in (
            (
                "w13",
                "gate_up",
                2 * int(layer._fitq_inter_per_part),
                int(layer._fitq_hidden_size),
            ),
            (
                "w2",
                "down",
                int(layer._fitq_hidden_size),
                int(layer._fitq_inter_per_part),
            ),
        ):
            stream_chunks: list[torch.Tensor] = []
            expert_off: list[int] = []
            expert_code: list[int] = []
            eff_scale_rows: list[torch.Tensor] = []
            out_signs_list: list[torch.Tensor] = []
            sign_in_list: list[torch.Tensor] = []

            rot_in_val: int | None = None
            rot_out_val: int | None = None
            shared_sign_in_name: str | None = None
            cur_word_off = 0

            for l_id, g_id in enumerate(local_to_global):
                rec_name = f"{layer_prefix}.{g_id}.{suffix}"
                rec = reader.tensors[rec_name]
                if rec["kind"] != "packed":
                    raise ValueError(
                        f"{rec_name}: expected packed expert tensor, "
                        f"got {rec['kind']!r}"
                    )
                shape = tuple(map(int, rec["shape"]))
                if shape != (exp_n, exp_k):
                    raise ValueError(
                        f"{rec_name}: shape mismatch {shape} != ({exp_n}, {exp_k})"
                    )
                rot_in_e = int(rec["rot_in"])
                rot_out_e = int(rec["rot_out"])
                if rot_in_val is None:
                    rot_in_val = rot_in_e
                    rot_out_val = rot_out_e
                elif rot_in_val != rot_in_e or rot_out_val != rot_out_e:
                    raise ValueError(
                        f"{rec_name}: inconsistent rotation ({rot_in_e}, {rot_out_e}) "
                        f"vs ({rot_in_val}, {rot_out_val})"
                    )

                code_name = str(rec["code"])
                if code_name not in CODE_NAME_TO_ID:
                    raise ValueError(f"{rec_name}: unsupported FITQ code {code_name!r}")
                cid = CODE_NAME_TO_ID[code_name]
                expert_code.append(cid)
                expert_off.append(cur_word_off)

                strm_np = reader.part_array(rec_name, "streams", "<u4")
                expected_words = (exp_n // 16) * (exp_k // 16) * CODE_WORDS[cid]
                if strm_np.size != expected_words:
                    raise ValueError(
                        f"{rec_name}: stream word count {strm_np.size} "
                        f"!= {expected_words}"
                    )
                strm_t = torch.from_numpy(strm_np.view(np.int32).copy())
                stream_chunks.append(strm_t)
                cur_word_off += expected_words

                srow_np = reader.part_array(rec_name, "s_row", "<u2")
                srow_f32 = (
                    torch.from_numpy(srow_np.copy())
                    .view(torch.float16)
                    .to(torch.float32)
                )
                eff_scale_rows.append(srow_f32 * float(rec["unit"]))

                out_signs_list.append(reader.out_signs_i32(rec_name))
                if stage == "w13":
                    sname = rec.get("sign_in")
                    if l_id == 0:
                        shared_sign_in_name = sname
                    elif sname != shared_sign_in_name:
                        raise ValueError(
                            f"{rec_name}: expected shared w13 sign_in "
                            f"{shared_sign_in_name!r}, got {sname!r}"
                        )
                else:
                    sign_in_list.append(reader.sign_bits_i32(rec.get("sign_in"), exp_k))

            assert rot_in_val is not None and rot_out_val is not None
            streams_dev = (
                torch.cat(stream_chunks, dim=0).to(device=device).contiguous()
                if stream_chunks
                else torch.empty(0, dtype=torch.int32, device=device)
            )
            off_dev = torch.tensor(expert_off, dtype=torch.int64, device=device)
            code_dev = torch.tensor(expert_code, dtype=torch.int32, device=device)
            eff_dev = (
                torch.stack(eff_scale_rows, dim=0).to(device=device).contiguous()
                if eff_scale_rows
                else torch.empty(0, dtype=torch.float32, device=device)
            )
            osig_dev = (
                torch.stack(out_signs_list, dim=0).to(device=device).contiguous()
                if rot_out_val > 1 and out_signs_list
                else torch.empty(0, dtype=torch.int32, device=device)
            )
            if stage == "w13":
                isig_dev = (
                    reader.sign_bits_i32(shared_sign_in_name, exp_k)
                    .to(device=device)
                    .contiguous()
                )
            else:
                isig_dev = (
                    torch.stack(sign_in_list, dim=0).to(device=device).contiguous()
                    if rot_in_val > 1 and sign_in_list
                    else torch.empty(0, dtype=torch.int32, device=device)
                )

            wmap = {
                "streams": streams_dev,
                "expert_off": off_dev,
                "expert_code": code_dev,
                "eff_scale": eff_dev,
                "out_signs": osig_dev,
                "sign_in": isig_dev,
                "rot_in": rot_in_val,
                "rot_out": rot_out_val,
                "n": exp_n,
                "k": exp_k,
            }
            for k_name, val in wmap.items():
                if isinstance(val, torch.Tensor):
                    layer.register_buffer(
                        f"_fitq_{stage}_{k_name}", val, persistent=False
                    )
            layer._fitq_weights[stage] = wmap

        layer._fitq_processed = True

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        if not getattr(layer, "_fitq_processed", False):
            raise RuntimeError(
                f"{layer.layer_name}: FITQ expert weights were not loaded "
                "(use load_layer_experts via FITQModelLoader)"
            )

    def _apply_ref(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Exact §9.2/§9.3 PyTorch reference for verification / VLLM_FITQ_REF=1."""
        from vllm.model_executor.model_loader.fitq_reader import (
            CODE_CENTRE_256,
            CODE_WORDS,
        )

        x16 = x.to(torch.float16).contiguous()
        t_cnt, top_k = topk_ids.shape
        hidden = int(layer._fitq_hidden_size)
        inter = int(layer._fitq_inter_per_part)
        out = torch.zeros((t_cnt, hidden), dtype=torch.float32, device=x.device)
        emap = getattr(layer, "expert_map", None)
        w13 = layer._fitq_weights["w13"]
        w2 = layer._fitq_weights["w2"]

        def _decode_expert_q(
            wmap: dict[str, Any], e_local: int
        ) -> tuple[torch.Tensor, int]:
            cid = int(wmap["expert_code"][e_local].item())
            nw = CODE_WORDS[cid]
            n_val, k_val = int(wmap["n"]), int(wmap["k"])
            nt = (n_val // 16) * (k_val // 16)
            off = int(wmap["expert_off"][e_local].item())
            tiles = wmap["streams"][off : off + nt * nw].view(nt, nw)
            q_tiles = torch.empty((nt, 16, 16), dtype=torch.uint8, device=x.device)
            ops.fitq_decode_tiles_rdna2(tiles, cid, q_tiles)
            mat = (
                q_tiles.view(n_val // 16, k_val // 16, 16, 16)
                .permute(0, 2, 1, 3)
                .reshape(n_val, k_val)
            )
            return mat, CODE_CENTRE_256[cid]

        for tok in range(t_cnt):
            for k_idx in range(top_k):
                g_e = int(topk_ids[tok, k_idx].item())
                if g_e < 0:
                    continue
                l_e = int(emap[g_e].item()) if emap is not None else g_e
                if l_e < 0:
                    continue
                # Stage 1
                xt = _apply_signs_torch(x16[tok : tok + 1].float(), w13["sign_in"])
                xt = _fwht_torch(xt, int(w13["rot_in"]))
                am1 = max(float(xt.abs().max().item()), 1e-8)
                a1 = torch.round(xt * (127.0 / am1)).clamp(-127, 127)
                q13, c13 = _decode_expert_q(w13, l_e)
                y1_rot = (
                    (a1 @ (q13.float() - c13 / 256.0).t())
                    * (am1 / 127.0)
                    * w13["eff_scale"][l_e]
                )
                y1 = _apply_signs_torch(
                    _fwht_torch(y1_rot.half().float(), int(w13["rot_out"])),
                    w13["out_signs"][l_e],
                )
                g, u = y1[..., :inter], y1[..., inter:]
                h = F.silu(g) * u
                # Stage 3-4
                sin2 = w2["sign_in"][l_e] if w2["sign_in"].numel() else w2["sign_in"]
                ht = _apply_signs_torch(h, sin2)
                ht = _fwht_torch(ht, int(w2["rot_in"]))
                am2 = max(float(ht.abs().max().item()), 1e-8)
                a2 = torch.round(ht * (127.0 / am2)).clamp(-127, 127)
                q2, c2 = _decode_expert_q(w2, l_e)
                y2_rot = (
                    (a2 @ (q2.float() - c2 / 256.0).t())
                    * (am2 / 127.0)
                    * w2["eff_scale"][l_e]
                )
                osig2 = (
                    w2["out_signs"][l_e] if w2["out_signs"].numel() else w2["out_signs"]
                )
                y2 = _apply_signs_torch(
                    _fwht_torch(y2_rot.half().float(), int(w2["rot_out"])), osig2
                )
                out[tok] += y2.squeeze(0) * float(topk_weights[tok, k_idx].item())
        return out.to(x.dtype)

    def _apply_chunk(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        if os.environ.get("VLLM_FITQ_REF") == "1":
            return self._apply_ref(layer, x, topk_weights, topk_ids)

        tokens, top_k = topk_ids.shape
        device = x.device
        pairs = tokens * top_k
        if tokens == 0 or pairs == 0:
            return torch.zeros_like(x)

        hidden_dim = int(layer._fitq_hidden_size)
        inter_dim = int(layer._fitq_inter_per_part)
        local_experts = int(layer._fitq_local_experts)
        emap = getattr(layer, "expert_map", None)

        x16 = x.to(torch.float16).contiguous()
        ws = _get_workspace(device)
        if emap is None:
            flat_global = topk_ids.to(torch.int32).reshape(-1).contiguous()
            local_eids = flat_global
        else:
            emap_i32 = (
                emap if emap.dtype == torch.int32 else emap.to(torch.int32)
            ).contiguous()
            flat_ids = topk_ids.reshape(-1).contiguous()
            local_eids = ws.ensure_eids(pairs)
            ops.fitq_map_eids_rdna2(flat_ids, emap_i32, local_eids)
            flat_global = None

        use_splitk = tokens <= self.splitk_max_tokens
        if not use_splitk:
            if flat_global is None:
                flat_global = topk_ids.to(torch.int32).reshape(-1).contiguous()
            prefill = tokens >= self.prefill_min_tokens and local_experts <= 1024
            bm = 8 if prefill else _block_size_m(tokens, top_k, local_experts)

            sorted_ids, expert_ids, ntpp = moe_align_block_size(
                flat_global.view(pairs, 1),
                bm,
                layer.global_num_experts,
                expert_map=emap,
                pad_sorted_ids=True,
                ignore_invalid_experts=True,
            )
            cta = (
                ops.moe_prefill_cta_rdna2(expert_ids, ntpp, local_experts, bm)
                if prefill
                else None
            )
        else:
            sorted_ids = expert_ids = ntpp = cta = None
            bm = 1

        w13 = layer._fitq_weights["w13"]
        w2 = layer._fitq_weights["w2"]
        k13, k2 = int(w13["k"]), int(w2["k"])
        need_i8 = max(tokens * k13, pairs * k2)
        need_sc = max(tokens, pairs)
        need_f16 = max(pairs * 2 * inter_dim, pairs * hidden_dim)

        act_i8, act_sc, act_sum, inter_f16 = ws.ensure(need_i8, need_sc, need_f16)
        out = torch.empty((tokens, hidden_dim), dtype=torch.float16, device=device)
        topk_w_f32 = (
            topk_weights
            if topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()
            else topk_weights.to(torch.float32).contiguous()
        )

        # Stage 1: input R_in + INT8 quant
        x_i8 = act_i8.narrow(0, 0, tokens * k13).view(tokens, k13)
        x_sc = act_sc.narrow(0, 0, tokens)
        x_sum = act_sum.narrow(0, 0, tokens)
        ops.fitq_moe_transform_i8_rdna2(
            x16, w13["sign_in"], int(w13["rot_in"]), x_i8, x_sc, x_sum
        )

        # Stage 2: gate_up GEMM
        gu = inter_f16.narrow(0, 0, pairs * 2 * inter_dim).view(pairs, 2 * inter_dim)
        if use_splitk:
            ops.fitq_moe_decode_splitk_a8_rdna2(
                x_i8, x_sc, x_sum, top_k, local_eids, w13, 2 * inter_dim, k13, gu
            )
        elif cta is not None:
            ops.fitq_moe_prefill_a8_rdna2(
                x_i8, x_sc, x_sum, top_k, sorted_ids, cta, w13, 2 * inter_dim, k13, gu
            )
        else:
            ops.fitq_moe_gemm_a8_rdna2(
                x_i8,
                x_sc,
                x_sum,
                top_k,
                sorted_ids,
                expert_ids,
                ntpp,
                w13,
                bm,
                2 * inter_dim,
                k13,
                gu,
            )

        # Stage 3: fused w13 unrot + SwiGLU + w2 R_in + INT8 quant
        h_i8 = act_i8.narrow(0, 0, pairs * k2).view(pairs, k2)
        h_sc = act_sc.narrow(0, 0, pairs)
        h_sum = act_sum.narrow(0, 0, pairs)
        ops.fitq_moe_swiglu_transform_i8_rdna2(
            gu,
            local_eids,
            w13["out_signs"],
            int(w13["rot_out"]),
            w2["sign_in"],
            int(w2["rot_in"]),
            h_i8,
            h_sc,
            h_sum,
        )

        # Stage 4: down GEMM
        y_rot = inter_f16.narrow(0, 0, pairs * hidden_dim).view(pairs, hidden_dim)
        if use_splitk:
            ops.fitq_moe_decode_splitk_a8_rdna2(
                h_i8, h_sc, h_sum, 1, local_eids, w2, hidden_dim, k2, y_rot
            )
        elif cta is not None:
            ops.fitq_moe_prefill_a8_rdna2(
                h_i8, h_sc, h_sum, 1, sorted_ids, cta, w2, hidden_dim, k2, y_rot
            )
        else:
            ops.fitq_moe_gemm_a8_rdna2(
                h_i8,
                h_sc,
                h_sum,
                1,
                sorted_ids,
                expert_ids,
                ntpp,
                w2,
                bm,
                hidden_dim,
                k2,
                y_rot,
            )

        # Stage 5: w2 unrot + top-k reduce
        ops.fitq_moe_unrot_reduce_rdna2(
            y_rot,
            local_eids,
            topk_w_f32,
            w2["out_signs"],
            int(w2["rot_out"]),
            out,
        )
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
        if not getattr(layer, "_fitq_processed", False):
            raise RuntimeError(
                f"{layer.layer_name}: FITQMoEMethod weights have not been processed"
            )
        act = str(getattr(layer, "activation", "silu")).lower()
        if "silu" not in act and "swiglu" not in act:
            raise NotImplementedError(f"FITQMoEMethod: unsupported activation {act!r}")

        orig_shape = x.shape
        x2 = x.reshape(-1, int(layer._fitq_hidden_size))
        w2 = topk_weights.reshape(x2.shape[0], -1)
        ids2 = topk_ids.reshape(x2.shape[0], -1)
        if x2.shape[0] <= _MAX_TOKENS_PER_CALL:
            return self._apply_chunk(layer, x2, w2, ids2).reshape(orig_shape)

        out = torch.empty_like(x2)
        for start in range(0, x2.shape[0], _MAX_TOKENS_PER_CALL):
            end = min(start + _MAX_TOKENS_PER_CALL, x2.shape[0])
            out[start:end] = self._apply_chunk(
                layer, x2[start:end], w2[start:end], ids2[start:end]
            )
        return out.reshape(orig_shape)

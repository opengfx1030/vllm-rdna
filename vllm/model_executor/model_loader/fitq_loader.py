# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native vLLM loader for Morrowmake FITQ v1 (``*.fitq``) checkpoints.

Routes:
- ``packed`` routed MoE experts: kept packed in native FITQ trellis streams
  (``t2``..``t6``) and loaded rank-locally (EP-aware) into ``FITQMoEMethod``.
- ``plain8`` dense projections & head: bounded row-chunk unrotated on RDNA2 GPU
  via ``ops.fitq_unrotate_plain8_rdna2`` (CPU FWHT fallback otherwise) -> FP16.
- ``int8row`` embeddings & vision weights: bounded row-chunk dequantized -> FP16.
- ``int8row`` PLE n-gram table shards (``role == "table"``): kept packed as
  ``uint8 + fp16 scale`` in rank-local pinned host RAM for UVA lookup.
- ``exact`` tensors (norms, routers, gates, conv/SSM params): direct decode.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterator
from typing import Any

import numpy as np
import regex as re
import torch
from torch import nn

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.config.load import LoadConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.fitq import FITQConfig
from vllm.model_executor.layers.quantization.fitq_moe import (
    FITQMoEMethod,
    _apply_signs_torch,
    _fwht_torch,
    fitq_kernels_available,
)
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.fitq_reader import (
    CODE_CENTRE_256,
    CODE_NAME_TO_ID,
    CODE_WORDS,
    FitqReader,
    resolve_fitq_file,
)
from vllm.model_executor.model_loader.utils import (
    initialize_model,
    process_weights_after_loading,
)
from vllm.utils.torch_utils import set_default_torch_dtype

logger = init_logger(__name__)

_SHARD_RE = re.compile(
    r"^(.*)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
)
_EXPERT_RE = re.compile(r"^(.*\.mlp\.experts)\.(\d+)\.(gate_up|down)$")
_PLAIN8_CHUNK_BYTES = 16 << 20


def _zero_hc_alignment_padding(module: nn.Module) -> None:
    """Zero MergedColumnParallelLinear HC buffers so alignment padding rows are 0."""
    for name, param in module.named_parameters():
        if name.endswith("input_mix_weight_down_block_inject.weight"):
            param.data.zero_()


def _fwht_np(x: np.ndarray, b: int) -> np.ndarray:
    """Orthonormal Sylvester FWHT along last axis of fp64 array ``x``."""
    m, n = x.shape
    y = x.reshape(m, n // b, b)
    h = 1
    while h < b:
        y = y.reshape(m, n // b, b // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = np.stack((a + c, a - c), axis=3)
        h *= 2
    return y.reshape(m, n) / math.sqrt(b)


def _decode_plain8(
    reader: FitqReader,
    name: str,
    *,
    device: torch.device,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Bounded chunk unrotate of a FITQ ``plain8`` matrix into CPU tensor."""
    rec = reader.tensors[name]
    rows, cols = map(int, rec["shape"])
    rot_in = int(rec["rot_in"])
    rot_out = int(rec["rot_out"])
    u8_all = reader.part_array(name, "u8", np.uint8).reshape(rows, cols)
    srow_u16 = reader.part_array(name, "s_row", "<u2")

    align_r = max(32, rot_out)
    target_rows = max(
        align_r, (_PLAIN8_CHUNK_BYTES // max(1, cols * 4)) // align_r * align_r
    )
    out = torch.empty((rows, cols), dtype=out_dtype, device="cpu")

    use_gpu = device.type == "cuda" and fitq_kernels_available()
    if use_gpu:
        sign_in_dev = (
            reader.sign_bits_i32(rec.get("sign_in"), cols).to(device=device)
            if rot_in > 1
            else torch.empty(0, dtype=torch.int32, device=device)
        )
        out_signs_all = (
            reader.out_signs_i32(name)
            if rot_out > 1
            else torch.empty(0, dtype=torch.int32)
        )
        for r0 in range(0, rows, target_rows):
            r1 = min(r0 + target_rows, rows)
            cnt = r1 - r0
            u8_d = torch.from_numpy(u8_all[r0:r1].copy()).to(device=device)
            sr_d = (
                torch.from_numpy(srow_u16[r0:r1].copy())
                .view(torch.float16)
                .to(device=device)
            )
            osig_d = (
                out_signs_all[r0 // 32 : (r1 + 31) // 32].to(device=device)
                if rot_out > 1
                else sign_in_dev[:0]
            )
            f16_d = torch.empty((cnt, cols), dtype=torch.float16, device=device)
            ops.fitq_unrotate_plain8_rdna2(
                u8_d, sr_d, sign_in_dev, rot_in, osig_d, rot_out, f16_d
            )
            out[r0:r1].copy_(f16_d.to(out_dtype).cpu())
        return out

    sig_in = (
        np.where(
            (
                reader.part_array(rec["sign_in"], "bits", "<u4")[np.arange(cols) // 32]
                >> (np.arange(cols) % 32)
            )
            & 1,
            -1.0,
            1.0,
        )[None, :]
        if rot_in > 1
        else None
    )
    sig_out_arr = (
        np.where(
            (
                reader.part_array(name, "out_signs", "<u4")[np.arange(rows) // 32]
                >> (np.arange(rows) % 32)
            )
            & 1,
            -1.0,
            1.0,
        )
        if rot_out > 1
        else None
    )
    srow_f32 = srow_u16.view(np.float16).astype(np.float64)
    for r0 in range(0, rows, target_rows):
        r1 = min(r0 + target_rows, rows)
        x = (u8_all[r0:r1].astype(np.float64) - 128.0) * srow_f32[r0:r1, None]
        if rot_in > 1:
            x = _fwht_np(x, rot_in)
            assert sig_in is not None
            x *= sig_in
        if rot_out > 1:
            x = np.ascontiguousarray(_fwht_np(np.ascontiguousarray(x.T), rot_out).T)
            assert sig_out_arr is not None
            x *= sig_out_arr[r0:r1, None]
        out[r0:r1].copy_(torch.from_numpy(x.astype(np.float32)).to(out_dtype))
    return out


def _decode_int8row(
    reader: FitqReader, name: str, *, out_dtype: torch.dtype
) -> torch.Tensor:
    rec = reader.tensors[name]
    rows, cols = map(int, rec["shape"])
    chunk = max(1, (16 << 20) // max(1, cols * 4))
    out = torch.empty((rows, cols), dtype=out_dtype, device="cpu")
    for r0 in range(0, rows, chunk):
        r1 = min(r0 + chunk, rows)
        out[r0:r1].copy_(reader.decode_int8row_chunk(name, r0, r1, out_dtype))
    return out


def _decode_packed(
    reader: FitqReader,
    name: str,
    *,
    device: torch.device,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Decode and unrotate a FITQ ``packed`` matrix into a CPU tensor."""
    if not (device.type == "cuda" and fitq_kernels_available()):
        raise NotImplementedError(
            f"Decoding FITQ packed dense tensor {name!r} requires gfx1030 GPU kernels"
        )
    rec = reader.tensors[name]
    rows, cols = map(int, rec["shape"])
    if rows % 16 or cols % 16:
        raise ValueError(
            f"{name}: FITQ packed shape ({rows}, {cols}) must align to 16x16"
        )
    code_name = str(rec["code"])
    if code_name not in CODE_NAME_TO_ID:
        raise ValueError(f"{name}: unsupported FITQ code {code_name!r}")
    cid = CODE_NAME_TO_ID[code_name]
    nw = CODE_WORDS[cid]
    tiles_per_row = cols // 16
    expected_words = (rows // 16) * tiles_per_row * nw
    strm_np = reader.part_array(name, "streams", "<u4")
    if strm_np.size != expected_words:
        raise ValueError(
            f"{name}: stream word count {strm_np.size} != {expected_words}"
        )

    rot_in = int(rec.get("rot_in", 1))
    rot_out = int(rec.get("rot_out", 1))
    centre = float(rec["centre"]) if "centre" in rec else CODE_CENTRE_256[cid] / 256.0
    srow_f32 = (
        torch.from_numpy(reader.part_array(name, "s_row", "<u2").copy())
        .view(torch.float16)
        .to(torch.float32)
    )
    eff_scale_dev = (srow_f32 * float(rec["unit"])).to(device=device)
    sign_in_dev = (
        reader.sign_bits_i32(rec.get("sign_in"), cols).to(device=device)
        if rot_in > 1
        else torch.empty(0, dtype=torch.int32, device=device)
    )
    out_signs_all = (
        reader.out_signs_i32(name) if rot_out > 1 else torch.empty(0, dtype=torch.int32)
    )

    align_r = max(32, rot_out)
    target_rows = max(
        align_r, (_PLAIN8_CHUNK_BYTES // max(1, cols * 4)) // align_r * align_r
    )
    out = torch.empty((rows, cols), dtype=out_dtype, device="cpu")
    strm_i32 = strm_np.view(np.int32).reshape(rows // 16, tiles_per_row, nw)

    for r0 in range(0, rows, target_rows):
        r1 = min(r0 + target_rows, rows)
        cnt = r1 - r0
        rt0, rt1 = r0 // 16, r1 // 16
        nt_chunk = (rt1 - rt0) * tiles_per_row
        tiles_dev = torch.from_numpy(strm_i32[rt0:rt1].reshape(nt_chunk, nw).copy()).to(
            device=device
        )
        q_tiles = torch.empty((nt_chunk, 16, 16), dtype=torch.uint8, device=device)
        ops.fitq_decode_tiles_rdna2(tiles_dev, cid, q_tiles)
        q_mat = (
            q_tiles.view(cnt // 16, tiles_per_row, 16, 16)
            .permute(0, 2, 1, 3)
            .reshape(cnt, cols)
        )
        w = (q_mat.to(torch.float32) - centre) * eff_scale_dev[r0:r1, None]
        if rot_in > 1:
            w = _apply_signs_torch(_fwht_torch(w, rot_in), sign_in_dev)
        if rot_out > 1:
            w = _fwht_torch(w.t().contiguous(), rot_out).t().contiguous()
            if out_signs_all.numel():
                osig_dev = out_signs_all[r0 // 32 : (r1 + 31) // 32].to(device=device)
                w = _apply_signs_torch(w.t(), osig_dev).t()
        out[r0:r1].copy_(w.to(out_dtype).cpu())
    return out


def _extract_ple_payload(reader: FitqReader) -> tuple[dict[str, Any] | None, set[str]]:
    """Build ``fitq_ple_payload`` from ``int8row`` PLE shard records."""
    found: list[tuple[int, str, dict[str, Any]]] = []
    shard_names: set[str] = set()
    for name, rec in reader.tensors.items():
        if rec.get("kind") != "int8row" or rec.get("role") != "table":
            continue
        m = _SHARD_RE.match(name)
        if not m:
            continue
        found.append((int(m.group(2)), name, rec))
        shard_names.add(name)
    if not found:
        return None, set()
    found.sort(key=lambda x: x[0])
    shards: list[dict[str, int]] = []
    cum = 0
    width: int | None = None
    for _, name, rec in found:
        nrows, ncols = map(int, rec["shape"])
        if width is None:
            width = ncols
        elif width != ncols:
            raise ValueError(f"Mismatched FITQ PLE width {ncols} != {width} on {name}")
        shards.append(
            {
                "start": cum,
                "rows": nrows,
                "width": ncols,
                "scale_off": reader.abs_offset(name, "scale"),
                "u8_off": reader.abs_offset(name, "u8"),
            }
        )
        cum += nrows
    assert width is not None
    payload = {
        "path": str(reader.path),
        "rows": cum,
        "width": width,
        "shards": shards,
    }
    return payload, shard_names


class FITQModelLoader(BaseModelLoader):
    """Native model loader for single-file Morrowmake ``*.fitq`` checkpoints."""

    def __init__(self, load_config: LoadConfig) -> None:
        super().__init__(load_config)
        self._cached_target_device = torch.device("cpu")

    def download_model(self, model_config: ModelConfig) -> None:
        offline = os.environ.get("HF_HUB_OFFLINE", "") in ("1", "true", "True")
        resolved = resolve_fitq_file(
            model_config.model,
            download_dir=self.load_config.download_dir,
            revision=model_config.revision,
            local_files_only=offline,
        )
        if resolved is None:
            raise FileNotFoundError(
                f"FITQModelLoader could not find a *.fitq file at "
                f"{model_config.model!r}"
            )

    def _iter_lm_weights(
        self,
        reader: FitqReader,
        consumed: set[str],
        *,
        decode_device: torch.device,
        out_dtype: torch.dtype,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        for name, rec in sorted(reader.tensors.items()):
            kind = rec["kind"]
            if kind == "signs" or name in consumed:
                continue
            if name.startswith("model.visual."):
                continue
            if _EXPERT_RE.match(name):
                continue
            consumed.add(name)
            if kind == "exact":
                yield name, reader.decode_exact(name)
            elif kind == "int8row":
                yield name, _decode_int8row(reader, name, out_dtype=out_dtype)
            elif kind == "plain8":
                yield (
                    name,
                    _decode_plain8(
                        reader, name, device=decode_device, out_dtype=out_dtype
                    ),
                )
            elif kind == "packed":
                yield (
                    name,
                    _decode_packed(
                        reader, name, device=decode_device, out_dtype=out_dtype
                    ),
                )
            else:
                raise ValueError(
                    f"Unsupported FITQ non-expert tensor kind {kind!r} on {name}"
                )

    def _iter_visual_weights(
        self,
        reader: FitqReader,
        consumed: set[str],
        *,
        out_dtype: torch.dtype,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        for name, rec in sorted(reader.tensors.items()):
            if not name.startswith("model.visual.") or name in consumed:
                continue
            kind = rec["kind"]
            consumed.add(name)
            mapped = "visual." + name[len("model.visual.") :]
            if kind == "exact":
                yield mapped, reader.decode_exact(name)
            elif kind == "int8row":
                yield mapped, _decode_int8row(reader, name, out_dtype=out_dtype)
            else:
                raise ValueError(
                    f"Unsupported FITQ visual tensor kind {kind!r} on {name}"
                )

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        target_device = self._cached_target_device
        fitq_path = resolve_fitq_file(
            model_config.model,
            download_dir=self.load_config.download_dir,
            revision=model_config.revision,
            local_files_only=True,
        )
        if fitq_path is None:
            raise FileNotFoundError(f"No *.fitq file found at {model_config.model!r}")

        lm_module = model.language_model if hasattr(model, "language_model") else model
        _zero_hc_alignment_padding(lm_module)
        lm_params = dict(lm_module.named_parameters())

        with FitqReader(fitq_path) as reader:
            _, ple_shard_names = _extract_ple_payload(reader)
            consumed: set[str] = set(ple_shard_names)

            raw_loaded = lm_module.load_weights(
                self._iter_lm_weights(
                    reader,
                    consumed,
                    decode_device=target_device,
                    out_dtype=model_config.dtype,
                )
            )
            if raw_loaded is None:
                if "drafter" not in reader.meta:
                    raise TypeError(
                        f"{type(lm_module).__name__}.load_weights returned None; "
                        "expected set of loaded parameter names"
                    )
                loaded_dense = set(lm_params)
            else:
                loaded_dense = raw_loaded

            # Load routed experts directly onto target_device when present.
            loaded_experts: set[str] = set()
            text_config = model_config.hf_text_config
            has_experts = any(_EXPERT_RE.match(k) for k in reader.tensors)
            if has_experts:
                num_layers = int(text_config.num_hidden_layers)
                num_experts = int(text_config.num_experts)
                has_lm_prefix = any(
                    k.startswith("model.language_model.layers.") for k in reader.tensors
                )
                base_prefix = (
                    "model.language_model.layers" if has_lm_prefix else "model.layers"
                )
                for layer_idx in range(num_layers):
                    routed = lm_module.model.layers[
                        layer_idx
                    ].mlp.experts.routed_experts
                    quant_method = getattr(routed, "quant_method", None)
                    if not isinstance(quant_method, FITQMoEMethod):
                        raise TypeError(
                            f"Layer {layer_idx} routed_experts requires FITQMoEMethod, "
                            f"got {type(quant_method).__name__}"
                        )
                    exp_prefix = f"{base_prefix}.{layer_idx}.mlp.experts"
                    quant_method.load_layer_experts(
                        routed, reader, exp_prefix, device=target_device
                    )
                    for e_id in range(num_experts):
                        consumed.add(f"{exp_prefix}.{e_id}.gate_up")
                        consumed.add(f"{exp_prefix}.{e_id}.down")
                    pbase = f"model.layers.{layer_idx}.mlp.experts.routed_experts"
                    loaded_experts.update({f"{pbase}.w13_weight", f"{pbase}.w2_weight"})

            ple_params: set[str] = set()
            if getattr(text_config, "ple_layer_ids", None):
                for ple_one_based in text_config.ple_layer_ids:
                    ple_base = (
                        f"model.layers.{int(ple_one_based) - 1}"
                        ".ple.ple_embedding.ngram_embedding"
                    )
                    ple_params.update(
                        {f"{ple_base}.weight", f"{ple_base}.weight_scale"}
                    )

            draft_optional: set[str] = set()
            if "drafter" in reader.meta:
                draft_optional = {
                    p_name
                    for p_name in lm_params
                    if any(
                        tok in p_name
                        for tok in (
                            "embed_tokens",
                            "lm_head",
                            "mask_embedding",
                            "draft_id_to_target_id",
                        )
                    )
                }

            accounted = loaded_dense | loaded_experts | ple_params | draft_optional
            unloaded = sorted(set(lm_params) - accounted)
            if unloaded:
                raise ValueError(
                    f"Unloaded FITQ parameters ({len(unloaded)}): {unloaded[:8]}"
                )

            if hasattr(model, "visual") and not getattr(
                model, "language_model_only", True
            ):
                loaded_mm = model.load_weights(
                    self._iter_visual_weights(
                        reader, consumed, out_dtype=model_config.dtype
                    )
                )
                vis_params = {
                    k for k in dict(model.named_parameters()) if k.startswith("visual.")
                }
                missing_vis = sorted(vis_params - loaded_mm)
                if missing_vis:
                    raise ValueError(
                        f"Unloaded FITQ visual parameters ({len(missing_vis)}): "
                        f"{missing_vis[:8]}"
                    )
            else:
                for name in list(reader.tensors):
                    if name.startswith("model.visual."):
                        consumed.add(name)

            unconsumed = sorted(
                n
                for n, rec in reader.tensors.items()
                if rec.get("kind") != "signs" and n not in consumed
            )
            if unconsumed:
                raise ValueError(
                    f"Unconsumed FITQ tensors ({len(unconsumed)}): {unconsumed[:8]}"
                )

    def load_model(
        self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str = ""
    ) -> nn.Module:
        if envs.VLLM_PLE_QUANT_DIR:
            raise ValueError(
                "FITQ conflicts with VLLM_PLE_QUANT_DIR; "
                "unset it so FITQ int8row PLE runs."
            )
        if envs.VLLM_PLE_CPU_OFFLOAD:
            raise ValueError(
                "FITQ uses pinned-host UVA int8row PLE and conflicts with "
                "VLLM_PLE_CPU_OFFLOAD."
            )

        target_device = torch.device(vllm_config.device_config.device)
        self._cached_target_device = target_device
        fitq_path = resolve_fitq_file(
            model_config.model,
            download_dir=self.load_config.download_dir,
            revision=model_config.revision,
            local_files_only=True,
        )
        if fitq_path is None:
            raise FileNotFoundError(f"No *.fitq file found at {model_config.model!r}")

        with FitqReader(fitq_path, verify_header=False) as reader:
            ple_payload, _ = _extract_ple_payload(reader)
            has_experts = any(_EXPERT_RE.match(k) for k in reader.tensors)

        vllm_config.quant_config = (
            FITQConfig(fitq_ple_payload=ple_payload)
            if has_experts or ple_payload is not None
            else None
        )
        with set_default_torch_dtype(model_config.dtype):
            with target_device:
                model = initialize_model(
                    vllm_config=vllm_config,
                    model_config=model_config,
                    prefix=prefix,
                )
            with set_current_vllm_config(vllm_config):
                self.load_weights(model, model_config)
                process_weights_after_loading(model, model_config, target_device)
        return model

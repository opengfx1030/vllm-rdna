# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""hi2 (HadamardINT2-FP16 spec v4.0/v4.1 & v5.0) quantization config.

Supports:
* v4.0 / v4.1: 1D FWHT-128 + ``gauss_lm`` / ``uniform_sym`` (stacked MoE).
* v5.0: R_GROUP=64 block-row uniform, FWHT-{128,256,512} + pertok sym INT8 A8
  with ``{2,3,4}``-bit ``gauss_lm_i8`` / ``uniform_sym_i8`` and 8-bit ``plain8``
  dense linears, plus ``int8row`` embeddings and PLE tables.
"""

from __future__ import annotations

import json
import os
from contextlib import ExitStack
from typing import Any, cast

import regex as re
import torch
from safetensors import safe_open

from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.rdna_hint_flex import (
    _checkpoint_tensor_names,
    _norm_name,
)
from vllm.model_executor.layers.quantization.rdna_hint_flex_names import (
    HI2_QUANT_METHOD,
)
from vllm.model_executor.layers.quantization.utils import hi2_v5_utils as hv5
from vllm.model_executor.layers.quantization.utils import hi2_v6_utils as hv6
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)

SPEC_VERSIONS = ("4.0", "4.1", "5.0", "6.0")
CODEBOOKS = (
    "gauss_lm",
    "uniform_sym",
    "gauss_lm_i8",
    "uniform_sym_i8",
    "u24_trellis",
)
_FIELD_PREFIX = "hi2v4_"
_V4_FIELDS = (
    "codes",
    "code_off",
    "row_scale",
    "row_nbits",
    "col_scale",
    "cb2",
    "cb3",
    "cb4",
)
_V5_PREFIX = "hi2v5_"
_V5_FIELDS = tuple(hv5.STACK_FIELDS_V5)
_V6_PREFIX = "hi2v6_"
_V6_FIELDS = tuple(hv6.STACK_FIELDS_V6)
_V5_ROW_TABLE_FIELDS = ("row_i8", "row_scale")
_PLE_SHARD_RE = re.compile(r"^(.+\.ngram_embedding)\.shard_(\d+)\.hi2v5_row_i8$")


def _local_checkpoint_weight_files(
    model_name: str,
) -> tuple[list[str], dict[str, str]] | None:
    """Return ``(tensor_names, tensor_to_file)`` for a local safetensors dir."""
    if not os.path.isdir(model_name):
        return None
    index = os.path.join(model_name, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            wmap = json.load(f).get("weight_map", {})
        files = {k: os.path.join(model_name, v) for k, v in wmap.items()}
        return list(wmap.keys()), files
    single = os.path.join(model_name, "model.safetensors")
    if os.path.exists(single):
        with safe_open(single, framework="pt", device="cpu") as f:
            keys = list(f.keys())  # noqa: SIM118
        return keys, {k: single for k in keys}
    return None


def _build_v5_ple_payload(
    names: list[str], weight_files: dict[str, str]
) -> dict[str, Any] | None:
    """Discover ``int8row`` PLE shards and read their shapes without loading data."""
    found: list[tuple[int, str, str, str]] = []
    ple_prefix: str | None = None
    name_set = set(names)
    for n in names:
        m = _PLE_SHARD_RE.match(n)
        if not m:
            continue
        cur_prefix, idx_str = m.group(1), m.group(2)
        scale_key = f"{cur_prefix}.shard_{idx_str}.hi2v5_row_scale"
        if scale_key not in name_set:
            raise ValueError(
                f"hi2v5: missing PLE row_scale tensor {scale_key!r} for {n!r}"
            )
        if ple_prefix is None:
            ple_prefix = cur_prefix
        elif ple_prefix != cur_prefix:
            raise ValueError(
                f"hi2v5: multiple PLE prefixes found ({ple_prefix!r} vs {cur_prefix!r})"
            )
        found.append((int(idx_str), n, scale_key, cur_prefix))
    if not found or ple_prefix is None:
        return None

    found.sort(key=lambda item: item[0])
    shards: list[dict[str, Any]] = []
    cur_start = 0
    width: int | None = None
    with ExitStack() as stack:
        handles: dict[str, Any] = {}

        def _open(path: str) -> Any:
            h = handles.get(path)
            if h is None:
                h = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                handles[path] = h
            return h

        for _idx, i8_key, scale_key, _ in found:
            i8_file = weight_files.get(i8_key)
            sc_file = weight_files.get(scale_key)
            if not i8_file or not sc_file:
                raise ValueError(f"hi2v5: missing file path for PLE shard {i8_key!r}")
            shape = _open(i8_file).get_slice(i8_key).get_shape()
            if len(shape) != 2:
                raise ValueError(
                    f"hi2v5: expected 2-D PLE tensor for {i8_key!r}, got {shape}"
                )
            rows, cols = int(shape[0]), int(shape[1])
            if width is None:
                width = cols
            elif width != cols:
                raise ValueError(
                    f"hi2v5: mismatched PLE shard widths ({width} vs {cols})"
                )
            shards.append(
                {
                    "start": cur_start,
                    "rows": rows,
                    "i8_file": i8_file,
                    "i8_key": i8_key,
                    "scale_file": sc_file,
                    "scale_key": scale_key,
                }
            )
            cur_start += rows

    if cur_start <= 0 or width is None:
        return None
    return {
        "prefix": ple_prefix,
        "rows": cur_start,
        "width": width,
        "shards": shards,
    }


class HI2Config(QuantizationConfig):
    """QuantizationConfig for ``hi2`` (v4.0/v4.1/v5.0/v6.0) checkpoints."""

    def __init__(
        self,
        format_version: str = "4.1",
        codebook: str | None = None,
        col_seed: int = 0x12345678,
        col_off: int = 0,
        rot_in: int = 128,
        rot_out: int = 1,
        outer_svh: bool = True,
        row_seed: int | None = None,
        row_off: int = 0,
        row_table_quant: str = "none",
        layer_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        if format_version not in SPEC_VERSIONS:
            raise ValueError(
                f"hi2 version {format_version!r} is not supported "
                f"(supported: {SPEC_VERSIONS})"
            )
        if codebook is None:
            if format_version == "6.0":
                codebook = "u24_trellis"
            elif format_version == "5.0":
                codebook = "gauss_lm_i8"
            else:
                codebook = "gauss_lm"
        if codebook not in CODEBOOKS:
            raise ValueError(
                f"hi2 codebook {codebook!r} is not supported (supported: {CODEBOOKS})"
            )
        if rot_in not in hv5.SUPPORTED_ROT_IN_V5:
            raise ValueError(f"hi2 rot_in={rot_in} not in {hv5.SUPPORTED_ROT_IN_V5}")
        if rot_out not in hv5.SUPPORTED_ROT_OUT_V5:
            raise ValueError(f"hi2 rot_out={rot_out} not in {hv5.SUPPORTED_ROT_OUT_V5}")
        if row_seed is None:
            row_seed = hv6.SEED_ROW_V6 if format_version == "6.0" else 0x87654321
        self.format_version = format_version
        self.codebook = codebook
        self.col_seed = int(col_seed)
        self.col_off = int(col_off)
        self.rot_in = int(rot_in)
        self.rot_out = int(rot_out)
        self.outer_svh = bool(outer_svh)
        self.row_seed = int(row_seed)
        self.row_off = int(row_off)
        self.row_table_quant = str(row_table_quant)
        self.layer_overrides: dict[str, dict[str, Any]] = dict(layer_overrides or {})

        self._v4_modules: dict[str, set[str]] | None = None
        self._v5_modules: dict[str, set[str]] | None = None
        self._v6_modules: dict[str, set[str]] | None = None
        self._v5_row_tables: dict[str, set[str]] | None = None
        self.hi2v5_ple_payload: dict[str, Any] | None = None

    def __repr__(self) -> str:
        return (
            f"HI2Config(format_version={self.format_version!r}, "
            f"codebook={self.codebook!r}, rot_in={self.rot_in}, "
            f"rot_out={self.rot_out}, col_seed=0x{self.col_seed:08x}, "
            f"col_off={self.col_off})"
        )

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return cast(QuantizationMethods, HI2_QUANT_METHOD)

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> HI2Config:
        ver = str(config.get("format_version") or config.get("version") or "4.0")
        if ver == "6.0":
            default_cb = "u24_trellis"
            default_rs = hv6.SEED_ROW_V6
        elif ver == "5.0":
            default_cb = "gauss_lm_i8"
            default_rs = 0x87654321
        else:
            default_cb = "gauss_lm"
            default_rs = 0x87654321
        return cls(
            format_version=ver,
            codebook=str(config.get("codebook", default_cb)),
            col_seed=int(config.get("col_seed", 0x12345678)),
            col_off=int(config.get("col_off", 0)),
            rot_in=int(config.get("rot_in", 128)),
            rot_out=int(config.get("rot_out", 1)),
            outer_svh=bool(config.get("outer_svh", True)),
            row_seed=int(config.get("row_seed", default_rs)),
            row_off=int(config.get("row_off", 0)),
            row_table_quant=str(config.get("row_table_quant", "none")),
            layer_overrides=config.get("layer_overrides"),
        )

    def maybe_update_config(
        self, model_name: str, hf_config=None, revision: str | None = None
    ) -> None:
        del hf_config
        if self.format_version not in ("5.0", "6.0"):
            names = _checkpoint_tensor_names(model_name, revision)
            if names is None:
                return
            modules: dict[str, set[str]] = {}
            for n in names:
                base, sep, field = n.rpartition("." + _FIELD_PREFIX)
                if sep and field in _V4_FIELDS:
                    modules.setdefault(_norm_name(base), set()).add(field)
            self._v4_modules = modules
            return

        local = _local_checkpoint_weight_files(model_name)
        if local is not None:
            names, weight_files = local
        else:
            names = _checkpoint_tensor_names(model_name, revision)
            weight_files = None
        if names is None:
            return
        if self.format_version == "6.0":
            self.set_v6_checkpoint_tensor_names(names, weight_files=weight_files)
        else:
            self.set_v5_checkpoint_tensor_names(names, weight_files=weight_files)

    def set_v5_checkpoint_tensor_names(
        self,
        names: list[str],
        *,
        weight_files: dict[str, str] | None = None,
    ) -> None:
        modules: dict[str, set[str]] = {}
        row_tables: dict[str, set[str]] = {}
        for n in names:
            base, sep, field = n.rpartition("." + _V5_PREFIX)
            if not sep:
                continue
            norm = _norm_name(base)
            if field in _V5_FIELDS:
                modules.setdefault(norm, set()).add(field)
            if field in _V5_ROW_TABLE_FIELDS:
                row_tables.setdefault(norm, set()).add(field)
        self._v5_modules = modules
        self._v5_row_tables = row_tables
        self.hi2v5_ple_payload = (
            _build_v5_ple_payload(names, weight_files)
            if weight_files is not None
            else None
        )

    def set_v6_checkpoint_tensor_names(
        self,
        names: list[str],
        *,
        weight_files: dict[str, str] | None = None,
    ) -> None:
        modules: dict[str, set[str]] = {}
        row_tables: dict[str, set[str]] = {}
        for n in names:
            base6, sep6, field6 = n.rpartition("." + _V6_PREFIX)
            if sep6 and field6 in _V6_FIELDS:
                modules.setdefault(_norm_name(base6), set()).add(field6)
                continue
            base5, sep5, field5 = n.rpartition("." + _V5_PREFIX)
            if sep5 and field5 in _V5_ROW_TABLE_FIELDS:
                row_tables.setdefault(_norm_name(base5), set()).add(field5)
        self._v6_modules = modules
        self._v5_row_tables = row_tables
        self.hi2v5_ple_payload = (
            _build_v5_ple_payload(names, weight_files)
            if weight_files is not None
            else None
        )

    def _module_fields(
        self, modules: dict[str, set[str]], prefix: str
    ) -> list[set[str] | None]:
        direct = modules.get(_norm_name(prefix))
        if direct is not None:
            return [direct]
        head, _, last = prefix.rpartition(".")
        subs = self.packed_modules_mapping.get(last, [last])
        out: list[set[str] | None] = []
        for s in subs:
            full = f"{head}.{s}" if head else s
            out.append(modules.get(_norm_name(full)))
        return out

    def _v5_module_fields(self, prefix: str) -> list[set[str] | None]:
        assert self._v5_modules is not None
        return self._module_fields(self._v5_modules, prefix)

    def _resolve_v5_layer_rot(self, prefix: str) -> tuple[int, int]:
        rot_in, rot_out = self.rot_in, self.rot_out
        norm = _norm_name(prefix)
        for ov_key in (prefix, norm):
            ov = self.layer_overrides.get(ov_key)
            if isinstance(ov, dict):
                rot_in = int(ov.get("rot_in", rot_in))
                rot_out = int(ov.get("rot_out", rot_out))
                break
        return rot_in, rot_out

    def _get_v5_linear_method(self, prefix: str) -> QuantizeMethodBase:
        from vllm.model_executor.layers.quantization.hi2_v5_linear import (
            HI2V5LinearMethod,
        )

        if self._v5_modules is None:
            return UnquantizedLinearMethod()
        fields = self._v5_module_fields(prefix)
        present = [f for f in fields if f is not None]
        if not present:
            return UnquantizedLinearMethod()
        if len(present) != len(fields):
            raise ValueError(
                f"hi2v5: {prefix} fuses hi2v5 and dense sub-modules; "
                "quantize all of them or none"
            )
        opt_fields: set[str] = set()
        for f in present:
            missing = set(hv5.FIELDS_V5) - f
            if missing:
                raise ValueError(f"hi2v5: {prefix} is missing {sorted(missing)}")
            opt_fields.update(f & set(hv5.OPTIONAL_FIELDS_V5))
        rot_in, rot_out = self._resolve_v5_layer_rot(prefix)
        return HI2V5LinearMethod(
            optional_fields=opt_fields,
            codebook=self.codebook,
            rot_in=rot_in,
            rot_out=rot_out,
            col_seed=self.col_seed,
            row_seed=self.row_seed,
            col_off=self.col_off,
            row_off=self.row_off,
        )

    def _get_v5_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        from vllm.model_executor.layers.fused_moe.routed_experts import (
            RoutedExperts,
        )
        from vllm.model_executor.layers.quantization.hi2_v5_embedding import (
            HI2V5Int8RowEmbeddingMethod,
        )
        from vllm.model_executor.layers.quantization.hi2_v5_moe import (
            HI2V5MoEMethod,
            hi2v5_moe_kernels_available,
        )

        if isinstance(layer, RoutedExperts):
            if self._v5_modules is None:
                return None
            head = _norm_name(prefix) + "."
            if not any(k.startswith(head) for k in self._v5_modules):
                return None
            if not hi2v5_moe_kernels_available():
                raise NotImplementedError(
                    "hi2v5 routed experts require RDNA2 (gfx1030) _rocm_C kernels"
                )
            rot_in, rot_out = self._resolve_v5_layer_rot(prefix)
            return HI2V5MoEMethod(
                layer.moe_config,
                codebook=self.codebook,
                rot_in=rot_in,
                rot_out=rot_out,
                col_seed=self.col_seed,
            )

        # ParallelLMHead subclasses VocabParallelEmbedding, so check it first.
        if isinstance(layer, ParallelLMHead):
            return self._get_v5_linear_method(prefix)

        if isinstance(layer, VocabParallelEmbedding):
            if self._v5_row_tables is not None:
                fields = self._v5_row_tables.get(_norm_name(prefix))
                if fields is not None and set(_V5_ROW_TABLE_FIELDS).issubset(fields):
                    return HI2V5Int8RowEmbeddingMethod()
            return UnquantizedEmbeddingMethod()

        if isinstance(layer, LinearBase):
            return self._get_v5_linear_method(prefix)
        return None

    def _get_v6_linear_method(self, prefix: str) -> QuantizeMethodBase:
        from vllm.model_executor.layers.quantization.hi2_v6_linear import (
            HI2V6LinearMethod,
        )

        if self._v6_modules is None:
            return UnquantizedLinearMethod()
        fields = self._module_fields(self._v6_modules, prefix)
        present = [f for f in fields if f is not None]
        if not present:
            return UnquantizedLinearMethod()
        if len(present) != len(fields):
            raise ValueError(
                f"hi2v6: {prefix} fuses hi2v6 and dense sub-modules; "
                "quantize all of them or none"
            )
        opt_fields: set[str] = set()
        for f in present:
            missing = set(hv6.FIELDS_V6) - f
            if missing:
                raise ValueError(f"hi2v6: {prefix} is missing {sorted(missing)}")
            opt_fields.update(f & set(hv6.OPTIONAL_FIELDS_V6))
        rot_in, rot_out = self._resolve_v5_layer_rot(prefix)
        return HI2V6LinearMethod(
            optional_fields=opt_fields,
            codebook=self.codebook,
            rot_in=rot_in,
            rot_out=rot_out,
            outer_svh=self.outer_svh,
            col_seed=self.col_seed,
            row_seed=self.row_seed,
            col_off=self.col_off,
            row_off=self.row_off,
        )

    def _get_v6_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        from vllm.model_executor.layers.fused_moe.routed_experts import (
            RoutedExperts,
        )
        from vllm.model_executor.layers.quantization.hi2_v5_embedding import (
            HI2V5Int8RowEmbeddingMethod,
        )
        from vllm.model_executor.layers.quantization.hi2_v6_moe import (
            HI2V6MoEMethod,
            hi2v6_moe_kernels_available,
        )

        if isinstance(layer, RoutedExperts):
            if self._v6_modules is None:
                return None
            head = _norm_name(prefix) + "."
            if not any(k.startswith(head) for k in self._v6_modules):
                return None
            if not hi2v6_moe_kernels_available():
                raise NotImplementedError(
                    "hi2v6 routed experts require RDNA2 (gfx1030) _rocm_C kernels"
                )
            rot_in, rot_out = self._resolve_v5_layer_rot(prefix)
            return HI2V6MoEMethod(
                layer.moe_config,
                codebook=self.codebook,
                rot_in=rot_in,
                rot_out=rot_out,
                outer_svh=self.outer_svh,
                col_seed=self.col_seed,
            )

        if isinstance(layer, ParallelLMHead):
            return self._get_v6_linear_method(prefix)

        if isinstance(layer, VocabParallelEmbedding):
            if self._v5_row_tables is not None:
                fields = self._v5_row_tables.get(_norm_name(prefix))
                if fields is not None and set(_V5_ROW_TABLE_FIELDS).issubset(fields):
                    return HI2V5Int8RowEmbeddingMethod()
            return UnquantizedEmbeddingMethod()

        if isinstance(layer, LinearBase):
            return self._get_v6_linear_method(prefix)
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if self.format_version == "6.0":
            return self._get_v6_quant_method(layer, prefix)
        if self.format_version == "5.0":
            return self._get_v5_quant_method(layer, prefix)

        from vllm.model_executor.layers.fused_moe.routed_experts import (
            RoutedExperts,
        )
        from vllm.model_executor.layers.quantization.hi2_moe import (
            HI2MoEMethod,
            hi2_kernels_available,
        )

        if isinstance(layer, RoutedExperts):
            if self._v4_modules is not None:
                head = _norm_name(prefix) + "."
                if not any(k.startswith(head) for k in self._v4_modules):
                    return None
            elif not hi2_kernels_available():
                return None
            if not hi2_kernels_available():
                raise NotImplementedError(
                    "hi2 routed experts require RDNA2 (gfx1030) _rocm_C kernels"
                )
            return HI2MoEMethod(layer.moe_config, codebook=self.codebook)

        if not isinstance(layer, LinearBase):
            return None
        if self._v4_modules is None:
            return UnquantizedLinearMethod()
        head, _, last = prefix.rpartition(".")
        subs = self.packed_modules_mapping.get(last, [last])
        for sub in subs:
            full = f"{head}.{sub}" if head else sub
            if _norm_name(full) in self._v4_modules:
                raise NotImplementedError(
                    f"hi2 dense LinearBase loading for {prefix!r} "
                    "is not implemented yet (Inkling-2 stacked MoE uses the "
                    "dedicated Inkling2LoopMoE path)."
                )
        return UnquantizedLinearMethod()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""hi2 (HadamardINT2-FP16 spec v4.0/v4.1, 1D FWHT-128 + gauss_lm) quantization config.

Supports checkpoints produced by ``hi2 quantize-v4`` (including Inkling-2-Mini
stacked experts loaded directly by the Inkling-2 runtime, as well as dense linear
models validated through ``QuantizationConfig``).
"""

from __future__ import annotations

from typing import Any, cast

import torch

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

SPEC_VERSIONS = ("4.0", "4.1")
CODEBOOKS = ("gauss_lm", "uniform_sym")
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


class HI2Config(QuantizationConfig):
    """QuantizationConfig for ``hi2`` (v4.0/v4.1) checkpoints."""

    def __init__(
        self,
        format_version: str = "4.1",
        codebook: str = "gauss_lm",
        col_seed: int = 0x12345678,
        col_off: int = 0,
    ) -> None:
        super().__init__()
        if format_version not in SPEC_VERSIONS:
            raise ValueError(
                f"hi2 version {format_version!r} is not supported "
                f"(supported: {SPEC_VERSIONS})"
            )
        if codebook not in CODEBOOKS:
            raise ValueError(
                f"hi2 codebook {codebook!r} is not supported (supported: {CODEBOOKS})"
            )
        self.format_version = format_version
        self.codebook = codebook
        self.col_seed = int(col_seed)
        self.col_off = int(col_off)
        self._v4_modules: dict[str, set[str]] | None = None

    def __repr__(self) -> str:
        return (
            f"HI2Config(format_version={self.format_version!r}, "
            f"codebook={self.codebook!r}, col_seed=0x{self.col_seed:08x}, "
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
        return cls(
            format_version=ver,
            codebook=str(config.get("codebook", "gauss_lm")),
            col_seed=int(config.get("col_seed", 0x12345678)),
            col_off=int(config.get("col_off", 0)),
        )

    def maybe_update_config(
        self, model_name: str, hf_config=None, revision: str | None = None
    ) -> None:
        names = _checkpoint_tensor_names(model_name, revision)
        if names is None:
            return
        modules: dict[str, set[str]] = {}
        for n in names:
            base, sep, field = n.rpartition("." + _FIELD_PREFIX)
            if sep and field in _V4_FIELDS:
                modules.setdefault(_norm_name(base), set()).add(field)
        self._v4_modules = modules

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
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

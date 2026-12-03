# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QuantizationConfig for Morrowmake FITQ v1 checkpoints on RDNA2."""

from __future__ import annotations

from typing import Any, cast

import torch

from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)


class FITQConfig(QuantizationConfig):
    """FITQ config: routed experts stay trellis-packed, dense unrotates to FP16."""

    def __init__(self, *, fitq_ple_payload: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.fitq_ple_payload = fitq_ple_payload

    def __repr__(self) -> str:
        return "FITQConfig()"

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return cast(QuantizationMethods, "fitq")

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> FITQConfig:
        del config
        return cls()

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        del prefix
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
        from vllm.model_executor.layers.quantization.fitq_moe import (
            FITQMoEMethod,
            fitq_kernels_available,
        )

        if isinstance(layer, RoutedExperts):
            if not fitq_kernels_available():
                raise NotImplementedError(
                    "FITQ routed experts require RDNA2 (gfx1030) _rocm_C FITQ kernels"
                )
            return FITQMoEMethod(layer.moe_config)
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        if isinstance(layer, VocabParallelEmbedding):
            return UnquantizedEmbeddingMethod()
        return None

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantization config for Mistral 5."""

from typing import Any

import torch

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.modelopt import build_linear_method
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.platforms import current_platform


class Mistral5QuantConfig(QuantizationConfig):
    """Packed MXFP4 routed experts, with the other linears in MXFP8 or BF16.

    Routed experts load as-shipped through `Mxfp4MoEMethod` (ADR-0004, owner
    ruling A: no repack) — on RDNA2 the deepseek-v4 selector resolves them to
    the MXF4_RDNA2 HIP-kernel lane; no conversion layer exists in the
    pipeline.

    Linears that checkpoints never quantize are built without a quant config.
    On RDNA2 the fork's FP16-trunk law (ADR-0003) applies instead: the
    checkpoint's BF16 stream already holds the FP8-dequantized linear values,
    so MXFP8 linears are built unquantized and cast to FP16 at load — the
    FP8-stored attention projections effectively dequantize at load.
    """

    def __init__(self, mxfp8_linears: bool) -> None:
        super().__init__()
        self.mxfp8_linears = mxfp8_linears

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "mistral5"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        # float16 covers the fork's FP16 trunk (the RDNA2 launcher pins
        # --dtype float16 over the BF16 checkpoint stream).
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 90

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Mistral5QuantConfig":
        return cls(config["mxfp8_linears"])

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            return Mxfp4MoEMethod(layer.moe_config)
        if isinstance(layer, LinearBase):
            if self.mxfp8_linears and current_platform.is_cuda():
                return build_linear_method(self, "MXFP8", prefix)
            return UnquantizedLinearMethod()
        return None

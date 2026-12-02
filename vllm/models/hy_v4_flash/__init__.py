# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HYV4 Flash model entry points; dispatches ROCm RDNA2 vs NVIDIA CUDA."""

from importlib import import_module
from typing import Any

from vllm.platforms import current_platform

__all__ = [
    "HYV4DFlyForCausalLM",
    "HYV4DFlySpeculator",
    "HYV4FlashForCausalLM",
    "HYV4FlashVLForConditionalGeneration",
]


def __getattr__(name: str) -> Any:
    backend = "amd" if current_platform.is_rocm() else "nvidia"
    modules = {
        "HYV4FlashForCausalLM": f".{backend}.model",
        "HYV4FlashVLForConditionalGeneration": f".{backend}.vl_model",
        "HYV4DFlyForCausalLM": f".{backend}.dfly",
        "HYV4DFlySpeculator": f".{backend}.dfly_speculator",
    }
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    model_cls = getattr(import_module(modules[name], __name__), name)
    globals()[name] = model_cls
    return model_cls

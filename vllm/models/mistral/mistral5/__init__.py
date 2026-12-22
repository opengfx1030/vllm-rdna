# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 models. Exports load lazily, so that importing the
quantization config does not import the models."""

from importlib import import_module
from typing import TYPE_CHECKING

from vllm.platforms import current_platform

if TYPE_CHECKING:
    from .nvidia.model import (
        Mistral5ForCausalLM,
        Mistral5ForConditionalGeneration,
    )
    from .nvidia.mtp import Mistral5MTP

__all__ = [
    "Mistral5ForCausalLM",
    "Mistral5ForConditionalGeneration",
    "Mistral5MTP",
]


def _install_platform_gdp_seam() -> None:
    """Wire the AMD GDP subclass at the construction-site seam on ROCm.

    ``Mistral5DecoderLayer`` instantiates ``MistralGDPAttention`` by class
    name; ``PluggableLayer.__new__`` swaps instantiation for EVERY
    construction site via ``op_registry_oot`` keyed on the class name, so
    registering the AMD subclass under that key routes all GDP construction
    without editing the platform module. The model classes still come from
    the nvidia module -- the AMD wiring is a construction-site swap, not a
    model twin. On other platforms this is a no-op, so CPU harnesses and
    non-ROCm GPU boxes keep the plain in-tree class.
    """
    if current_platform.is_rocm():
        from .amd.gdp import register_amd_gdp_seam

        register_amd_gdp_seam()


def _install_platform_sparse_mqa_seam() -> None:
    """Route every ``MistralSparseMQAAttention`` construction site to the AMD
    subclass on ROCm.

    ``MistralSparseMQAAttention`` is a plain ``nn.Module`` (not a
    ``PluggableLayer``), so there is no ``op_registry_oot`` seam; instead
    ``register_amd_sparse_mqa_seam`` swaps the class name in the
    ``nvidia.sparse_mqa`` namespace and rebinds the consumer namespaces, which
    routes the decoder layer and the MTP drafter without editing the platform
    module. On other platforms this is a no-op, so CPU harnesses and non-ROCm
    GPU boxes keep the plain in-tree class.
    """
    if current_platform.is_rocm():
        from .amd.sparse_mqa import register_amd_sparse_mqa_seam

        register_amd_sparse_mqa_seam()


def __getattr__(name: str):
    if name in __all__:
        # Install the platform's GDP + Sparse-MQA seams before the nvidia
        # module is imported, so every construction site routes correctly from
        # the first instantiation.
        _install_platform_gdp_seam()
        _install_platform_sparse_mqa_seam()
        module = "mtp" if name == "Mistral5MTP" else "model"
        return getattr(import_module(f"{__name__}.nvidia.{module}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

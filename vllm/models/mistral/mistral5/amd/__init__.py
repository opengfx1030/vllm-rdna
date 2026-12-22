# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AMD (ROCm) wiring for Mistral 5.

The layer implementations live under ``../nvidia`` and are already
ROCm-safe by construction (every cuDNN/Cake/ll_bf16 engine gate falls
through to the Triton paths). This package holds the platform-specific
wiring: the shape predicate gating any consult of the fork's rdna2 GDN
machinery, the GDP subclass registered at the construction-site seam, the
Sparse-MQA subclass installed at the construction-site seam, and the
register entry points the package's lazy dispatch calls on ROCm.
"""

from .gdp import (
    MistralGDPAttentionAMD,
    gdn_rdna2_dispatch_ok,
    register_amd_gdp_seam,
)
from .sparse_mqa import (
    MistralSparseMQAAttentionAMD,
    register_amd_sparse_mqa_seam,
)

__all__ = [
    "MistralGDPAttentionAMD",
    "MistralSparseMQAAttentionAMD",
    "gdn_rdna2_dispatch_ok",
    "register_amd_gdp_seam",
    "register_amd_sparse_mqa_seam",
]

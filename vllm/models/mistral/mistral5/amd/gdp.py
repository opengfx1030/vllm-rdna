# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AMD (ROCm) wiring for the Mistral-5 GDP layer.

GDP rides the GDN-family kernels Triton-first: every nvidia engine gate in
``nvidia/gdp.py`` (cuDNN GDP prefills, Cake windows, ll_bf16 decay/beta,
fused decode prep) falls through to the Triton paths on ROCm, so bringing
the layer up needs ZERO kernel work. What this module adds is the explicit
wiring around that route:

- ``gdn_rdna2_dispatch_ok``: the shape predicate gating ANY consult of the
  fork's rdna2 GDN machinery. Only the K=128/V=128 shape passes; the GDP
  nano geometry (K=128, V=64) never does, so GDP always rides the Triton
  route today. This is defense-in-depth: the shared prefill resolver
  (``qwen_gdn_linear_attn._resolve_gdn_prefill_backend``) returns "rdna2" on
  ROCm before any head-dim check, and no current code path routes GDP
  through it -- the guard lives adapter-side and is tested, not incidental.
- ``MistralGDPAttentionAMD``: the GDP subclass. It inherits the computation
  from ``MistralGDPAttention`` and overrides one addressing hook
  (``_non_spec_state_indices``): the pool rows of a decode batch under CUDA
  graphs. It is also the designated consult point for the window-deferred HIP
  work (3-launch/S-loop decode variants, prefill V-parameter extension,
  resolver picker head-dim guard).
- ``register_amd_gdp_seam``: installs the subclass at the construction-site
  seam. ``PluggableLayer.__new__`` swaps instantiation via
  ``op_registry_oot`` keyed on the class NAME, so registering the subclass
  under "MistralGDPAttention" routes every construction site (the decoder
  layer's direct reference included) without editing the platform module.
"""

import torch

from vllm.model_executor.custom_op import PluggableLayer, op_registry_oot
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from ..nvidia.gdp import MistralGDPAttention

# The registry key every GDP construction site resolves under: the class
# name nvidia/model.py instantiates by name.
_SEAM_KEY = "MistralGDPAttention"

# The fork's rdna2 GDN machinery implements the K=128/V=128 shape only
# (the prefill HIP chain hard-requires V=128, the decode picker checks only
# the K dim), so the predicate is the pair.
_RDNA2_HEAD_DIMS = (128, 128)

_seam_installed = False


def gdn_rdna2_dispatch_ok(head_k_dim: int, head_v_dim: int) -> bool:
    """True iff the fork's rdna2 GDN machinery may be consulted for a
    (head_k_dim, head_v_dim) shape.

    Only K==128 and V==128 passes. The GDP nano geometry (128, 64) never
    passes, keeping GDP on the Triton-first route; the predicate is
    consulted before ANY rdna2 machinery is touched.
    """
    return (head_k_dim, head_v_dim) == _RDNA2_HEAD_DIMS


class MistralGDPAttentionAMD(MistralGDPAttention):
    """AMD wiring for the GDP layer; inherits the whole computation surface.

    The one override is state addressing: with CUDA graphs on, the RDNA GDN
    metadata builder hands decode-only batches arena rows (1..n) in
    ``non_spec_state_indices_tensor`` for layers that gather the paged state
    into per-layer arenas. This layer indexes the paged pool directly, so it
    takes the builder's static buffer of paged slots instead. That buffer is
    refilled before every step, which is what both the break's re-run and a
    FULL graph's recorded kernels read.
    """

    def _non_spec_state_indices(
        self, metadata: GDNAttentionMetadata
    ) -> torch.Tensor | None:
        if metadata.use_state_arenas:
            return metadata.cache_slot_indices
        return metadata.non_spec_state_indices_tensor


def register_amd_gdp_seam() -> None:
    """Register the AMD subclass at the GDP construction-site seam.

    ``PluggableLayer.__new__`` instantiates ``op_registry_oot[class_name]``
    when the key is present, so this routes every ``MistralGDPAttention(...)``
    construction site to the subclass with zero edits to the platform
    module. Idempotent: the flag keeps later calls from tripping the
    duplicate-name assert.
    """
    global _seam_installed
    if _seam_installed:
        return
    PluggableLayer.register_oot(MistralGDPAttentionAMD, name=_SEAM_KEY)
    _seam_installed = True


def _reset_test_seam_state() -> None:
    """Undo ``register_amd_gdp_seam`` for test isolation.

    Never called by production code: once dispatch wires the seam it stays
    installed for the process lifetime. Companion CPU tests use this to make
    each test's precondition deterministic.
    """
    global _seam_installed
    op_registry_oot.pop(_SEAM_KEY, None)
    if "name" in MistralGDPAttentionAMD.__dict__:
        delattr(MistralGDPAttentionAMD, "name")
    _seam_installed = False

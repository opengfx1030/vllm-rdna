# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AMD (ROCm) wiring for the Mistral-5 Sparse-MQA (DSA) attention layer.

Sparse-MQA rides the platform-agnostic Triton stack, so bringing the layer up
needs ZERO kernel work: the only platform branch in ``nvidia/sparse_mqa.py`` is
``is_cuda() and is_device_capability_family(100)`` selecting the optional
FlashMLA SM100 kernels, with a Triton fallback when they are absent, and the
indexer's fused fp8 Q-quant op is gated behind ``use_fused_fp8`` which requires
``current_platform.is_cuda()`` -- so on ROCm that CUDA op (and its
``assert current_platform.is_cuda()`` guard) is unreachable and the non-fused
fp8 path runs. ``CustomOp.dispatch_forward`` picks ``forward_hip`` on ROCm and
``SparseMQAImpl`` falls through to the Triton kernels. What this module adds is
the explicit wiring around that route:

- ``MistralSparseMQAAttentionAMD``: the Sparse-MQA subclass. It inherits the
  whole computation surface from ``MistralSparseMQAAttention`` (it adds no math)
  and exists as the explicit AMD entry point plus the designated override point
  for the window-deferred work (e.g. the R1 fp8-e4m3 Triton upcast fallback on
  gfx1030, whose numerics are unverified until the first serve).
- ``register_amd_sparse_mqa_seam``: installs the subclass at EVERY construction
  site. ``MistralSparseMQAAttention`` is a plain ``nn.Module`` (not a
  ``PluggableLayer``), so the GDP ``op_registry_oot`` route cannot fire; instead
  the seam swaps the class name in the ``nvidia.sparse_mqa`` module namespace and
  defensively rebinds the consumer namespaces that already imported it, so every
  ``MistralSparseMQAAttention(...)`` construction site -- the decoder layer
  (``nvidia/model.py``) and the MTP drafter (``nvidia/mtp.py``) included -- routes
  to the subclass with zero edits to the platform module.
"""

import sys

import torch

from ..nvidia.sparse_mqa import MistralSparseMQAAttention

# The consumer modules that instantiate ``MistralSparseMQAAttention`` by class
# name. Both bind the name from this package's ``nvidia.sparse_mqa`` namespace at
# import time and resolve it from their own module globals at construction-call
# time, so rebinding those globals redirects every future construction site.
_CONSUMER_MODULES = (
    "vllm.models.mistral.mistral5.nvidia.model",
    "vllm.models.mistral.mistral5.nvidia.mtp",
)

# ADR-0003 (fp16 trunk on gfx1030) meets the DSA-lineage Triton kernels' BF16-Q
# contract (sparse_mqa_triton.py asserts q.dtype == bfloat16). The adapter below
# casts fp16 queries to bf16 at the two Triton entry wrappers and casts the
# output rows back to the caller's fp16 buffer; K/V are unaffected (the
# fp8_ds_mla rows are uint8 bytes with scales, and the max_logits/lse aux
# outputs are fp32 already). Attribute names in the triton module namespace.
_Q_CAST_ATTRS = ("triton_sparse_mqa_fwd", "triton_sparse_mqa_fp8_fwd")

_seam_installed = False


class MistralSparseMQAAttentionAMD(MistralSparseMQAAttention):
    """AMD wiring for the Sparse-MQA (DSA) layer; inherits the whole computation
    surface.

    No override today: on ROCm the in-tree dispatch already routes correctly --
    ``use_fused_fp8`` is CUDA-gated so the fused CUDA Q-quant op (and its
    ``assert current_platform.is_cuda()`` guard) is unreachable, the indexer's
    ``SparseAttnIndexer`` dispatches to ``forward_hip``/Triton, and the attention
    backend falls to the Triton kernels when the SM100 kernels are absent. The
    subclass is the explicit seam -- ``register_amd_sparse_mqa_seam`` routes every
    Sparse-MQA construction to it -- and the designated consult point for the
    window-deferred HIP work (e.g. the R1 fp8-e4m3 Triton upcast fallback).
    """


def _install_q_dtype_shims() -> None:
    """Install fp16->bf16 query adapters on the sparse-MQA Triton entries.

    Patched into the ``nvidia.sparse_mqa_triton`` module namespace at seam
    install time, before ``nvidia.sparse_mqa`` binds them (its module-level
    ``from ... import`` picks the adapters up at that later import; already-
    imported consumers are covered by the defensive rebind below). Idempotent:
    the adapter marks itself and early-returns on repeat calls.
    """
    import vllm.models.mistral.mistral5.nvidia.sparse_mqa_triton as _triton

    def _adapter(fn):
        def wrapped(q, kv, indices, sm_scale, attn_sink=None, topk_length=None,
                    out=None, num_splits=None, **kwargs):
            if q.dtype == torch.float16:
                res = fn(q.to(torch.bfloat16), kv, indices, sm_scale,
                         attn_sink, topk_length, None, num_splits, **kwargs)
                if out is not None:
                    out.copy_(res[0])
                    ret0 = out
                else:
                    ret0 = res[0].to(q.dtype)
                return ret0, res[1], res[2]
            return fn(q, kv, indices, sm_scale, attn_sink, topk_length,
                      out, num_splits, **kwargs)

        wrapped._amd_q_adapter = True
        return wrapped

    for _attr in _Q_CAST_ATTRS:
        _fn = getattr(_triton, _attr, None)
        if _fn is None or getattr(_fn, "_amd_q_adapter", False):
            continue
        setattr(_triton, _attr, _adapter(_fn))
    # Defensive rebind: consumers that already imported the originals.
    for _module_name in ("vllm.models.mistral.mistral5.nvidia.sparse_mqa",):
        _module = sys.modules.get(_module_name)
        if _module is None:
            continue
        for _attr in _Q_CAST_ATTRS:
            _fn = getattr(_module, _attr, None)
            if _fn is not None and not getattr(_fn, "_amd_q_adapter", False):
                setattr(_module, _attr,
                        getattr(_triton, _attr))


def register_amd_sparse_mqa_seam() -> None:
    """Route every ``MistralSparseMQAAttention`` construction site to the AMD
    subclass.

    ``MistralSparseMQAAttention`` is a plain ``nn.Module``, so (unlike the GDP
    layer) there is no ``PluggableLayer``/``op_registry_oot`` seam to consult.
    Instead this swaps the class name in the ``nvidia.sparse_mqa`` module
    namespace, which redirects every later ``from ...sparse_mqa import
    MistralSparseMQAAttention``; the consumer namespaces (``nvidia.model``,
    ``nvidia.mtp``) that already imported the base class are rebound too, since
    their construction sites resolve the name from their own module globals at
    call time. That makes the wiring independent of import order and edits no
    platform source. Idempotent: the flag keeps later calls from re-swapping.
    """
    global _seam_installed
    if _seam_installed:
        return

    from ..nvidia import sparse_mqa as _sparse_mqa_module

    _sparse_mqa_module.MistralSparseMQAAttention = MistralSparseMQAAttentionAMD
    for _module_name in _CONSUMER_MODULES:
        _module = sys.modules.get(_module_name)
        if (
            _module is not None
            and _module.__dict__.get("MistralSparseMQAAttention")
            is MistralSparseMQAAttention
        ):
            _module.MistralSparseMQAAttention = MistralSparseMQAAttentionAMD
    _install_q_dtype_shims()
    _seam_installed = True


def _reset_test_seam_state() -> None:
    """Undo ``register_amd_sparse_mqa_seam`` for test isolation.

    Never called by production code: once dispatch wires the seam it stays
    installed for the process lifetime. Companion CPU tests use this to make
    each test's precondition deterministic -- it restores the base class name in
    the ``nvidia.sparse_mqa`` namespace and in any consumer namespace the seam
    rebound, then clears the install flag.
    """
    global _seam_installed

    from ..nvidia import sparse_mqa as _sparse_mqa_module

    _sparse_mqa_module.MistralSparseMQAAttention = MistralSparseMQAAttention
    for _module_name in _CONSUMER_MODULES:
        _module = sys.modules.get(_module_name)
        if (
            _module is not None
            and _module.__dict__.get("MistralSparseMQAAttention")
            is MistralSparseMQAAttentionAMD
        ):
            _module.MistralSparseMQAAttention = MistralSparseMQAAttention
    _seam_installed = False

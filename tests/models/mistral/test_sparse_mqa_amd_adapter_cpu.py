# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU companion tests for the Mistral-5 Sparse-MQA (DSA) AMD wiring (ticket 08).

The wiring is an install-time construction-site swap: unlike the GDP layer,
``MistralSparseMQAAttention`` is a plain ``nn.Module`` (not a ``PluggableLayer``),
so the ``op_registry_oot`` route cannot fire. Instead
``register_amd_sparse_mqa_seam`` swaps the class name in the ``nvidia.sparse_mqa``
namespace and defensively rebinds the consumer namespaces (``nvidia.model``,
``nvidia.mtp``) that already imported it, so EVERY ``MistralSparseMQAAttention(...)``
construction site -- the decoder layer and the MTP drafter included -- routes to
the AMD subclass without editing the platform module. These tests check that route
with real objects only -- real constructors, no mocks, no patched private
attributes:

1. the subclass inherits the whole computation surface (identity asserts);
2. the seam swaps the module attribute and rebinds the consumer namespaces, and
   the install is idempotent + the reset hook restores the base;
3. the negative control: without the seam, the construction route stays on the
   in-tree base class -- the routing asserts gate the wiring, they are not
   tautologies;
4. the package dispatch installs the seam on ROCm before the nvidia module is
   imported (no-op elsewhere, so CPU harnesses keep working);
5. (B1) the ``MistralGDPAttention.state_shape`` / ``state_dtype`` classmethod
   indirection at ``nvidia/model.py:690/:699`` is pinned: the AMD GDP subclass
   inherits both, so the direct base-class reference the hybrid-state machinery
   makes stays consistent with the subclass;
6. (B3) the MTP construction route is exercised end-to-end: a REAL
   ``Mistral5MTPDecoderLayer`` built through the seam lands on the AMD subclass.

Full-model instantiation is out of scope: the layer is constructed through the
real config parser path (params.json on disk -> ``ModelConfig`` ->
``Mistral5Config``) with the real single-rank gloo parallel state, and the
construction site under test is the one ``nvidia/mtp.py`` itself uses. The KV
cache rides the ``bfloat16`` dtype (the OQ-3 serving ruling): the fp8 path's
workspace reserve needs an initialized ``WorkspaceManager`` (a GPU-runtime
construct) and the first-boot ``reshape_and_cache_flash`` dispatch is a
deferred window item, so neither is exercised here.
"""

import json

import pytest
import torch

from test_mistral5 import _mistral5_nano_params

from vllm.config import CacheConfig, ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    ensure_model_parallel_initialized,
    init_distributed_environment,
    model_parallel_is_initialized,
)
from vllm.models.mistral.mistral5 import _install_platform_sparse_mqa_seam
from vllm.models.mistral.mistral5.amd.gdp import MistralGDPAttentionAMD
from vllm.models.mistral.mistral5.amd.sparse_mqa import (
    MistralSparseMQAAttentionAMD,
    _reset_test_seam_state,
    register_amd_sparse_mqa_seam,
)
from vllm.models.mistral.mistral5.nvidia import (
    model as nvidia_model_module,
    mtp as nvidia_mtp_module,
    sparse_mqa as nvidia_sparse_mqa,
)
from vllm.models.mistral.mistral5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral5.nvidia.model import Mistral5HybridState
from vllm.models.mistral.mistral5.nvidia.mtp import Mistral5MTPDecoderLayer
from vllm.models.mistral.mistral5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
    MistralSparseMQABackend,
)
from vllm.platforms import current_platform


def test_amd_subclass_inherits_the_whole_computation_surface() -> None:
    """The subclass adds no computation: every entry point is the base's own
    function object. On ROCm the in-tree dispatch already routes correctly (the
    fused fp8 Q-quant op is CUDA-gated, the indexer dispatches to forward_hip,
    the attention backend falls to Triton), so the subclass is the explicit seam
    + the designated override point for the window-deferred work, not a
    computation twin."""
    assert issubclass(MistralSparseMQAAttentionAMD, MistralSparseMQAAttention)
    assert (
        MistralSparseMQAAttentionAMD.__init__ is MistralSparseMQAAttention.__init__
    )
    assert (
        MistralSparseMQAAttentionAMD.forward is MistralSparseMQAAttention.forward
    )


def test_seam_swaps_module_attribute_and_rebinds_consumers() -> None:
    """The wiring's mechanism: installing the seam swaps the class name in the
    ``nvidia.sparse_mqa`` namespace AND rebinds the consumer namespaces that
    already imported it, so every construction site resolves the AMD subclass.
    The install is idempotent and the reset hook restores the base."""
    _reset_test_seam_state()  # deterministic precondition
    try:
        assert (
            nvidia_sparse_mqa.MistralSparseMQAAttention is MistralSparseMQAAttention
        )
        register_amd_sparse_mqa_seam()
        assert (
            nvidia_sparse_mqa.MistralSparseMQAAttention is MistralSparseMQAAttentionAMD
        )
        # The consumer namespaces that already imported the base are rebound:
        # their construction sites (decoder layer + MTP drafter) resolve the
        # name from their own module globals at construction-call time.
        assert (
            nvidia_model_module.MistralSparseMQAAttention
            is MistralSparseMQAAttentionAMD
        )
        assert (
            nvidia_mtp_module.MistralSparseMQAAttention
            is MistralSparseMQAAttentionAMD
        )
        # Idempotent: a second install leaves the swap in place.
        register_amd_sparse_mqa_seam()
        assert (
            nvidia_sparse_mqa.MistralSparseMQAAttention is MistralSparseMQAAttentionAMD
        )
    finally:
        _reset_test_seam_state()
    assert nvidia_sparse_mqa.MistralSparseMQAAttention is MistralSparseMQAAttention
    assert (
        nvidia_model_module.MistralSparseMQAAttention is MistralSparseMQAAttention
    )
    assert (
        nvidia_mtp_module.MistralSparseMQAAttention is MistralSparseMQAAttention
    )


def test_construction_route_without_seam_stays_on_the_base_class() -> None:
    """Negative control: with the seam absent, the module namespace still points
    at the in-tree class. This is what makes the routing asserts in the test
    above gate the wiring rather than pass by construction."""
    _reset_test_seam_state()
    assert nvidia_sparse_mqa.MistralSparseMQAAttention is MistralSparseMQAAttention
    assert not issubclass(MistralSparseMQAAttention, MistralSparseMQAAttentionAMD)


def test_package_dispatch_installs_the_seam_on_rocm() -> None:
    """The production route: the package's lazy ``__getattr__`` installs the
    platform's Sparse-MQA seam BEFORE the nvidia model module is imported. On
    ROCm the seam lands; on other platforms the dispatch is a no-op, so CPU
    harnesses and CUDA boxes keep the plain in-tree class."""
    _reset_test_seam_state()
    try:
        _install_platform_sparse_mqa_seam()
        if current_platform.is_rocm():
            assert (
                nvidia_sparse_mqa.MistralSparseMQAAttention
                is MistralSparseMQAAttentionAMD
            )
        else:
            assert (
                nvidia_sparse_mqa.MistralSparseMQAAttention is MistralSparseMQAAttention
            )
    finally:
        _reset_test_seam_state()


def test_b1_gdp_state_classmethod_indirection_is_pinned(
    nano_vllm_config: VllmConfig,
) -> None:
    """B1: ``nvidia/model.py:690/:699`` (``Mistral5HybridState``) references
    ``MistralGDPAttention.state_dtype`` / ``.state_shape`` directly on the base
    class, bypassing the seam. The pin asserts the AMD GDP subclass inherits both
    classmethods unchanged, so that direct base-class reference stays consistent
    with the subclass the construction-site seam routes to. If a future subclass
    ever overrides either, this test fails and forces a deliberate decision."""
    assert "state_shape" not in MistralGDPAttentionAMD.__dict__
    assert "state_dtype" not in MistralGDPAttentionAMD.__dict__
    assert (
        MistralGDPAttentionAMD.state_shape.__func__
        is MistralGDPAttention.state_shape.__func__
    )
    assert (
        MistralGDPAttentionAMD.state_dtype.__func__
        is MistralGDPAttention.state_dtype.__func__
    )

    # The production entry points (what the hybrid-state machinery actually
    # calls) resolve to the base functions and return the base results on the
    # nano geometry. The direct calls mirror the production args exactly, so the
    # equivalence pins the indirection rather than a hardcoded num_spec.
    text_config = nano_vllm_config.model_config.hf_text_config
    base_shape = MistralGDPAttention.state_shape(
        text_config,
        nano_vllm_config.parallel_config.tensor_parallel_size,
        nano_vllm_config.num_speculative_tokens,
    )
    production_shape = Mistral5HybridState.get_mamba_state_shape_from_config(
        nano_vllm_config
    )
    assert production_shape == base_shape
    base_dtype = MistralGDPAttention.state_dtype(
        nano_vllm_config.model_config.dtype, nano_vllm_config.cache_config
    )
    production_dtype = Mistral5HybridState.get_mamba_state_dtype_from_config(
        nano_vllm_config
    )
    assert production_dtype == base_dtype


@pytest.fixture(scope="module")
def nano_vllm_config(tmp_path_factory) -> VllmConfig:
    """The nano geometry through the real production parser path: params.json on
    disk -> ``ModelConfig(config_format="mistral")`` -> ``Mistral5Config``.

    The quantization block is dropped: the layer builds its projections with
    ``quant_config=vllm_config.quant_config``, and with no quantization block
    that is ``None`` (unquantized), which keeps ``ModelConfig``'s GPU capability
    probe out of the CPU harness. The KV cache is pinned to ``bfloat16`` (the
    OQ-3 serving ruling): the model-config hook would otherwise force
    ``fp8_ds_mla`` for the DSA layers, and that path's workspace reserve needs
    an initialized ``WorkspaceManager`` -- a GPU-runtime construct unavailable
    on this harness. The wiring under test is the construction-site route, which
    is independent of the projection/KV dtype.
    """
    params = _mistral5_nano_params(with_vision=False)
    params["dtype"] = "bfloat16"  # the nano serving dtype, native string
    params.pop("quantization", None)
    params.pop("converted", None)
    model_dir = tmp_path_factory.mktemp("sparse_mqa_amd_nano")
    (model_dir / "params.json").write_text(json.dumps(params))
    return VllmConfig(
        model_config=ModelConfig(model=str(model_dir), config_format="mistral"),
        cache_config=CacheConfig(cache_dtype="bfloat16"),
    )


@pytest.fixture
def nano_gloo_env(nano_vllm_config, tmp_path_factory):
    """Single-rank gloo parallel state + the nano config as the current vLLM
    config, for the real-construction tests.

    The sparse constructor reads the TP world size and the current compilation
    config (its indexer cache registers under ``static_forward_context``), so at
    least one rank must be initialized and ``set_current_vllm_config`` must span
    the whole test. Reuses the world when the session already has one and only
    tears down what this fixture initialized.
    """
    if model_parallel_is_initialized():
        yield
        return
    rendezvous = tmp_path_factory.mktemp("sparse_mqa_amd_dist") / "store"
    with set_current_vllm_config(nano_vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{rendezvous}",
            local_rank=0,
            backend="gloo",
        )
        ensure_model_parallel_initialized(1, 1)
        try:
            yield
        finally:
            cleanup_dist_env_and_memory(shutdown_ray=False)


def test_b3_mtp_construction_route_lands_on_the_amd_subclass(
    nano_gloo_env, nano_vllm_config
) -> None:
    """B3: the MTP construction route (``nvidia/mtp.py:136``) exercised
    end-to-end. With the seam registered, a REAL ``Mistral5MTPDecoderLayer``
    -- the exact route the MTP drafter's layer loop uses -- resolves
    ``MistralSparseMQAAttention`` from the (rebound) module namespace and lands
    on the AMD subclass, while the sublayer still pins the sparse contract
    fields (indexer present, attention backend, topk buffer registered).

    The full ``Mistral5MTP`` drafter is out of scope here: its constructor
    requires speculative-config plumbing and builds every decoder layer plus a
    262K-row embedding at nano scale, but the construction site under test is
    the per-layer one all those layers share, so the seam assertion is fully
    exercised at a single layer.
    """
    _reset_test_seam_state()  # deterministic precondition
    register_amd_sparse_mqa_seam()
    try:
        config = nano_vllm_config.model_config.hf_text_config
        # The MTP drafter requires the DSA index_topk to be configured; the nano
        # geometry carries it. A small topk buffer is enough for construction
        # (the buffer shape is only consumed at forward time). Production places
        # it on ``current_platform.device_type`` (nvidia/mtp.py:247); the
        # construction-site routing is independent of the buffer's placement, so
        # the harness allocates it on the default device (CPU).
        topk_indices_buffer = torch.empty(8, config.index_topk, dtype=torch.int32)
        layer = Mistral5MTPDecoderLayer(
            vllm_config=nano_vllm_config,
            config=config,
            is_moe=False,  # dense FFN: keeps the expert path out of the wiring test
            topk_indices_buffer=topk_indices_buffer,
            prefix="b3_mtp_amd_test.layers.0",
        )
        assert type(layer.self_attn) is MistralSparseMQAAttentionAMD
        assert isinstance(layer.self_attn, MistralSparseMQAAttention)
        # The sparse sublayer contract: the DSA indexer is wired, the attention
        # backend is the registered sparse backend, and the topk buffer is the
        # one handed to the layer.
        assert layer.self_attn.indexer is not None
        assert layer.self_attn.indexer.topk_tokens == config.index_topk
        assert layer.self_attn.indexer.topk_indices_buffer is topk_indices_buffer
        assert (
            layer.self_attn.attn.backend.name == MistralSparseMQABackend.get_name()
        )
        assert (
            nano_vllm_config.compilation_config.static_forward_context[
                "b3_mtp_amd_test.layers.0.self_attn.attn"
            ]
            is layer.self_attn.attn
        )
        # The dense FFN branch keeps the expert path out of the wiring test.
        assert isinstance(layer.mlp, ClampedReLU2FeedForward)
    finally:
        _reset_test_seam_state()
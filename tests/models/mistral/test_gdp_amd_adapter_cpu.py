# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU companion tests for the Mistral-5 GDP AMD adapter wiring (ticket 07).

The wiring is a construction-site swap: ``PluggableLayer.__new__``
instantiates ``op_registry_oot[class_name]`` when the key is present, so
registering the AMD subclass under "MistralGDPAttention" routes EVERY GDP
construction site (the decoder layer's direct reference included) to the
subclass without editing the platform module. These tests check that route
with real objects only -- real constructors, no mocks, no patched private
attributes:

1. the shape predicate gating any consult of the fork's rdna2 GDN machinery
   (the GDP nano geometry K=128/V=64 never passes);
2. the subclass inherits the whole computation surface (identity asserts);
3. the seam routes a REAL construction to the AMD subclass, and the layer
   pins the sublayer contract fields (conv kernel 4, mamba2-style output
   gate, softplus decay tensors, decay lower bound unset);
4. the negative control: without the seam, the same construction route stays
   on the in-tree class -- the routing asserts gate the wiring, they are not
   tautologies;
5. the package dispatch wires the seam on ROCm before the nvidia module is
   imported (no-op elsewhere, so CPU harnesses keep working);
6. under CUDA graphs the subclass addresses a decode's paged state slots, not
   the arena rows the RDNA metadata builder hands it (the one override).

Full-model instantiation is out of scope: the layer is constructed through
the real config parser path (params.json on disk -> ``ModelConfig`` ->
``Mistral5Config``) with the real single-rank gloo parallel state, and the
construction site under test is the one ``nvidia/model.py`` itself uses.
"""

import json
from dataclasses import replace

import pytest
import torch
from test_gdp_recurrence_cpu import _gated_delta_step
from test_mistral5 import _mistral5_nano_params

from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    ensure_model_parallel_initialized,
    init_distributed_environment,
    model_parallel_is_initialized,
)
from vllm.model_executor.custom_op import PluggableLayer, op_registry_oot
from vllm.models.mistral.mistral5 import _install_platform_gdp_seam
from vllm.models.mistral.mistral5.amd.gdp import (
    MistralGDPAttentionAMD,
    _reset_test_seam_state,
    gdn_rdna2_dispatch_ok,
    register_amd_gdp_seam,
)
from vllm.models.mistral.mistral5.nvidia.gdp import MistralGDPAttention
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.mistral import adapt_config_dict
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

# The registry key every GDP construction site resolves under.
_SEAM_KEY = "MistralGDPAttention"


def test_gdp_rdna2_shape_predicate_gates_the_nano_geometry() -> None:
    """The predicate admits only the K==128/V==128 shape the fork's rdna2 GDN
    machinery implements. The GDP nano geometry (128, 64) is rejected -- read
    off the real adapted-config fields, not hardcoded constants -- so GDP
    never consults the rdna2 machinery and rides the Triton-first route."""
    config = adapt_config_dict(_mistral5_nano_params(with_vision=False), defaults={})
    assert (config.linear_key_head_dim, config.linear_value_head_dim) == (128, 64)
    assert (
        gdn_rdna2_dispatch_ok(
            config.linear_key_head_dim, config.linear_value_head_dim
        )
        is False
    )
    assert gdn_rdna2_dispatch_ok(128, 64) is False
    assert gdn_rdna2_dispatch_ok(128, 128) is True
    assert gdn_rdna2_dispatch_ok(64, 64) is False
    assert gdn_rdna2_dispatch_ok(64, 128) is False
    assert gdn_rdna2_dispatch_ok(128, 256) is False
    assert gdn_rdna2_dispatch_ok(256, 128) is False


def test_amd_subclass_inherits_the_whole_computation_surface() -> None:
    """The subclass adds no computation: every entry point is the base's own
    function object, and the ``PluggableLayer`` seam (``__new__``) is what
    carries the swap. The classmethod indirection stays consistent, which is
    what lets nvidia/model.py and the golden test call ``state_shape`` /
    ``state_dtype`` on either class."""
    assert issubclass(MistralGDPAttentionAMD, MistralGDPAttention)
    assert MistralGDPAttentionAMD.__new__ is PluggableLayer.__new__
    assert MistralGDPAttentionAMD.__init__ is MistralGDPAttention.__init__
    assert MistralGDPAttentionAMD.forward is MistralGDPAttention.forward
    assert (
        MistralGDPAttentionAMD._forward_core is MistralGDPAttention._forward_core
    )
    assert (
        MistralGDPAttentionAMD._forward_non_spec
        is MistralGDPAttention._forward_non_spec
    )
    assert MistralGDPAttentionAMD._decode is MistralGDPAttention._decode
    assert (
        MistralGDPAttentionAMD.state_shape.__func__
        is MistralGDPAttention.state_shape.__func__
    )
    assert (
        MistralGDPAttentionAMD.state_dtype.__func__
        is MistralGDPAttention.state_dtype.__func__
    )


@pytest.fixture(scope="module")
def nano_vllm_config(tmp_path_factory) -> VllmConfig:
    """The nano geometry through the real production parser path: params.json
    on disk -> ``ModelConfig(config_format="mistral")`` -> ``Mistral5Config``.

    The quantization block is dropped: the GDP layer builds every projection
    with ``quant_config=None`` (nvidia/gdp.py), so quantization is irrelevant
    to this wiring, and ``ModelConfig._verify_quantization`` probes GPU
    capability (fatal on the CPU harness).
    """
    params = _mistral5_nano_params(with_vision=False)
    params["dtype"] = "bfloat16"  # the nano serving dtype, native string
    params.pop("quantization", None)
    params.pop("converted", None)
    model_dir = tmp_path_factory.mktemp("gdp_amd_nano")
    (model_dir / "params.json").write_text(json.dumps(params))
    return VllmConfig(
        model_config=ModelConfig(model=str(model_dir), config_format="mistral")
    )


@pytest.fixture
def nano_gloo_env(nano_vllm_config, tmp_path_factory):
    """Single-rank gloo parallel state + the nano config as the current
    vLLM config, for the real-construction tests.

    The GDP constructor reads the TP world size (so at least one rank must be
    initialized; single-rank is the sanctioned minimum when parallelism is
    irrelevant) and its projection constructors read the current config via
    ``get_cached_compilation_config`` -- hence the ``set_current_vllm_config``
    context spans the whole test. Reuses the world when the session already
    has one and only tears down what this fixture initialized.
    """
    if model_parallel_is_initialized():
        yield
        return
    rendezvous = tmp_path_factory.mktemp("gdp_amd_dist") / "store"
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


def test_seam_routes_real_construction_to_the_amd_subclass(
    nano_gloo_env, nano_vllm_config
) -> None:
    """The wiring's observable outcome: with the seam registered, a REAL
    construction through the PluggableLayer route -- the exact route
    nvidia/model.py's decoder layer uses -- lands on the AMD subclass, and
    the layer pins the sublayer contract fields (conv kernel 4, mamba2-style
    output gate, softplus decay tensors, no decay lower bound)."""
    _reset_test_seam_state()  # deterministic precondition
    register_amd_gdp_seam()
    try:
        assert op_registry_oot[_SEAM_KEY] is MistralGDPAttentionAMD
        layer = MistralGDPAttention(
            vllm_config=nano_vllm_config, prefix="model.layers.0.self_attn"
        )
        assert type(layer) is MistralGDPAttentionAMD
        assert isinstance(layer, MistralGDPAttention)
        # Sublayer contract fields, all platform-invariant.
        assert layer.conv_kernel_size == 4
        assert layer.num_householder == 3
        assert (layer.head_k_dim, layer.head_v_dim) == (128, 64)
        assert layer.num_v_heads == 24
        assert layer.o_norm.group_size == 64
        assert layer.o_norm.activation == "silu"
        assert layer.o_norm.norm_before_gate is False
        assert layer.decay_lower_bound is None
        assert layer.A_log.dtype == torch.float32
        assert layer.dt_bias.dtype == torch.float32
    finally:
        _reset_test_seam_state()


def test_construction_without_seam_stays_on_the_base_class(
    nano_gloo_env, nano_vllm_config
) -> None:
    """Negative control: with the seam absent, the same construction route
    instantiates the in-tree class unchanged. This is what makes the routing
    asserts in the test above gate the wiring rather than pass by
    construction."""
    _reset_test_seam_state()
    assert _SEAM_KEY not in op_registry_oot
    layer = MistralGDPAttention(
        vllm_config=nano_vllm_config, prefix="model.layers.4.self_attn"
    )
    assert type(layer) is MistralGDPAttention
    assert not isinstance(layer, MistralGDPAttentionAMD)


def test_package_dispatch_installs_the_seam_on_rocm() -> None:
    """The production route: the package's lazy ``__getattr__`` installs the
    platform's GDP seam BEFORE the nvidia model module is imported. On ROCm
    the seam lands; on other platforms the dispatch is a no-op, so CPU
    harnesses and CUDA boxes keep the plain in-tree class."""
    _reset_test_seam_state()
    try:
        _install_platform_gdp_seam()
        if current_platform.is_rocm():
            assert op_registry_oot.get(_SEAM_KEY) is MistralGDPAttentionAMD
        else:
            assert _SEAM_KEY not in op_registry_oot
    finally:
        _reset_test_seam_state()


def test_amd_decode_addresses_the_paged_slots_under_graphs(
    nano_gloo_env, nano_vllm_config
) -> None:
    """With CUDA graphs on, the RDNA GDN metadata builder hands a decode-only
    batch arena rows 1..n (``GDNAttentionMetadataBuilder.build``,
    ``use_state_arenas``), meant for layers that gather the paged state into
    per-layer arenas. The GDP layer indexes the paged pool directly: it must
    take the builder's paged slots instead, or every decode reads and updates
    another request's state row (eager mode hands the paged slots directly and
    is unaffected). One decode step over the pool rows the layer picks must
    match the same step over the requests' own rows; over the arena rows it
    must not."""
    _reset_test_seam_state()
    register_amd_gdp_seam()
    try:
        layer = MistralGDPAttention(
            vllm_config=nano_vllm_config, prefix="model.layers.2.self_attn"
        )
    finally:
        _reset_test_seam_state()
    assert type(layer) is MistralGDPAttentionAMD

    torch.manual_seed(0)
    paged_slots = [5, 2]
    metadata = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=len(paged_slots),
        num_decode_tokens=len(paged_slots),
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=len(paged_slots),
        non_spec_state_indices_tensor=torch.tensor([1, 2], dtype=torch.int32),
        cache_slot_indices=torch.tensor(paged_slots, dtype=torch.int32),
        use_state_arenas=True,
    )
    rows = layer._non_spec_state_indices(metadata)
    assert rows is metadata.cache_slot_indices

    heads, key_dim, value_dim = 1, 8, 8
    pool = torch.randn(6, heads, value_dim, key_dim)
    q = torch.randn(len(paged_slots), heads, key_dim)
    k = torch.randn(len(paged_slots), heads, key_dim)
    v = torch.randn(len(paged_slots), heads, value_dim)
    g = -torch.rand(len(paged_slots), heads)
    beta = torch.rand(len(paged_slots), heads)

    def decode(slots: torch.Tensor) -> torch.Tensor:
        outputs = []
        for row in range(slots.numel()):
            _, o = _gated_delta_step(
                pool[slots[row], 0],
                q[row, 0],
                k[row, 0],
                v[row, 0],
                g[row, 0],
                beta[row, 0],
                key_dim**-0.5,
            )
            outputs.append(o)
        return torch.stack(outputs)

    owned = torch.tensor(paged_slots, dtype=torch.int64)
    assert torch.equal(decode(rows.long()), decode(owned))
    assert not torch.equal(
        decode(metadata.non_spec_state_indices_tensor.long()), decode(owned)
    )

    eager = replace(metadata, cache_slot_indices=None, use_state_arenas=False)
    assert layer._non_spec_state_indices(eager) is eager.non_spec_state_indices_tensor
    assert (
        MistralGDPAttention._non_spec_state_indices(layer, metadata)
        is metadata.non_spec_state_indices_tensor
    )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity and dispatch tests for the RDNA2 unquantized (fp16) MoE backend.

Covers ``csrc/rocm/moe_unquantized_rdna2.cu`` through
``Rdna2UnquantizedExperts.apply`` (the deployed entry point) on the MTP
drafter's real geometry: E=128 local / 512 global, N=640, K=2560, top_k=10,
M=8..24, fp16, EP4.
"""

import pytest
import torch

from vllm.config.kernel import MoEBackend  # noqa: F401
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.rdna2_unquantized_moe import (
    Rdna2UnquantizedExperts,
    rdna2_unquantized_moe_available,
)
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
    _get_priority_backends,
    backend_to_kernel_cls,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.platforms.rdna import on_rdna2

pytestmark = pytest.mark.skipif(not on_rdna2(), reason="RDNA2 (gfx10x) HIP path only")

# Real serving geometry (Qwen4ExpMTP drafter).
HIDDEN = 2560
INTER = 640
E_LOCAL = 128
E_GLOBAL = 512
TOPK = 10

# fp16 has ~5e-4 relative resolution and the down projection rounds once per
# (token, top-k) slot; activations reach ~0.5 and outputs ~0.1 here.
ATOL = 1e-3
RTOL = 2e-2


def _experts():
    moe_config = FusedMoEConfig(
        num_experts=E_GLOBAL,
        experts_per_token=TOPK,
        hidden_dim=HIDDEN,
        intermediate_size=INTER,
        num_local_experts=E_LOCAL,
        num_logical_experts=E_GLOBAL,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.float16,
        device="cuda",
        routing_method=RoutingMethodType.Default,
        has_bias=False,
    )
    return Rdna2UnquantizedExperts(moe_config, FusedMoEQuantConfig.make())


def _inputs(
    m,
    hidden=HIDDEN,
    inter=INTER,
    e_local=E_LOCAL,
    e_global=E_GLOBAL,
    topk=TOPK,
    with_map=True,
    device="cuda",
    seed=0,
):
    torch.manual_seed(seed)
    x = torch.randn(m, hidden, device=device, dtype=torch.float16) * 0.1
    w13 = (
        torch.randn(e_local, 2 * inter, hidden, device=device, dtype=torch.float16)
        * 0.05
    )
    w2 = torch.randn(e_local, hidden, inter, device=device, dtype=torch.float16) * 0.05
    ids = torch.randint(
        0,
        e_local if not with_map else e_global,
        (m, topk),
        device=device,
        dtype=torch.int32,
    )
    w = torch.rand(m, topk, device=device, dtype=torch.float32)
    w /= w.sum(-1, keepdim=True)
    emap = None
    if with_map:
        emap = torch.full((e_global,), -1, dtype=torch.int32, device=device)
        emap[:e_local] = torch.arange(e_local, dtype=torch.int32, device=device)
    return x, w13, w2, ids, w, emap


def _run(
    experts,
    x,
    w13,
    w2,
    ids,
    w,
    emap,
    mul_weight=True,
    apply_router_weight_on_input=False,
    alias_output=False,
    ws2=None,
    out=None,
):
    m = x.shape[0]
    topk = ids.shape[1]
    ws13 = torch.empty(
        (m, topk, max(w13.shape[1] // 2, x.shape[1])),
        device=x.device,
        dtype=torch.float16,
    )
    if out is None and alias_output:
        # Exactly what the modular runner passes: workspace13 is the whole
        # common_workspace and fused_out is its first M*K elements
        # (modular_kernel.py:_allocate_buffers -> get_simultaneous/fused_out).
        out = ws13.flatten()[: m * x.shape[1]].view(m, x.shape[1])
    elif out is None:
        out = torch.empty(m, x.shape[1], device=x.device, dtype=torch.float16)
    if ws2 is None:
        ws2 = torch.empty(
            (m, topk, max(w13.shape[1] // 2, x.shape[1])),
            device=x.device,
            dtype=torch.float16,
        )
    experts.apply(
        output=out,
        hidden_states=x,
        w1=w13,
        w2=w2,
        topk_weights=w,
        topk_ids=ids,
        activation=MoEActivation.SILU,
        global_num_experts=E_GLOBAL,
        expert_map=emap,
        a1q_scale=None,
        a2_scale=None,
        workspace13=ws13,
        workspace2=ws2,
        expert_tokens_meta=None,
        apply_router_weight_on_input=apply_router_weight_on_input,
    )
    return out, ws13


def _reference(x, w13, w2, ids, w, emap, mul_weight=True):
    m, inter = x.shape[0], w2.shape[2]
    out = torch.zeros(m, x.shape[1], device=x.device, dtype=torch.float32)
    for i in range(m):
        xi = x[i].float()
        for s in range(ids.shape[1]):
            g = int(ids[i, s])
            local = g if emap is None else int(emap[g])
            if local < 0:
                continue
            gate = w13[local, :inter].float() @ xi
            up = w13[local, inter:].float() @ xi
            act = torch.nn.functional.silu(gate) * up
            weight = float(w[i, s]) if mul_weight else 1.0
            out[i] += weight * (w2[local].float() @ act)
    return out


# m >= prefill_min_tokens (288) takes the grouped prefill GEMM, not the pair GEMV.
@pytest.mark.parametrize("m", [1, 3, 8, 24, 64, 200, 300])
def test_hip_matches_fp32_reference(m):
    experts = _experts()
    x, w13, w2, ids, w, emap = _inputs(m)
    out, act = _run(experts, x, w13, w2, ids, w, emap)
    ref = _reference(x, w13, w2, ids, w, emap)
    torch.testing.assert_close(out.float(), ref, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("m", [8, 300])
def test_hip_matches_fp32_reference_on_later_ep_rank(m):
    """EP rank > 0: the local experts are a middle slice of the global ids."""
    experts = _experts()
    x, w13, w2, ids, w, _ = _inputs(m)
    emap = torch.full((E_GLOBAL,), -1, dtype=torch.int32, device=x.device)
    emap[2 * E_LOCAL : 3 * E_LOCAL] = torch.arange(
        E_LOCAL, dtype=torch.int32, device=x.device
    )
    out, _ = _run(experts, x, w13, w2, ids, w, emap)
    ref = _reference(x, w13, w2, ids, w, emap)
    torch.testing.assert_close(out.float(), ref, atol=ATOL, rtol=RTOL)


def test_prefill_rows_match_decode_rows():
    """A token's MoE output must not depend on the batch it rides in: the
    prefill GEMM (m >= 288) and the decode GEMV agree on every row to fp16
    rounding."""
    experts = _experts()
    x, w13, w2, ids, w, emap = _inputs(300)
    big, _ = _run(experts, x, w13, w2, ids, w, emap)
    for i in (0, 37, 299):
        sl = slice(i, i + 1)
        one, _ = _run(experts, x[sl], w13, w2, ids[sl], w[sl], emap)
        torch.testing.assert_close(one, big[sl], atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("m", [1, 5, 24])
def test_hip_without_expert_map(m):
    """No EP: every global id is local."""
    experts = _experts()
    x, w13, w2, ids, w, _ = _inputs(m, with_map=False)
    out, _ = _run(experts, x, w13, w2, ids, w, None)
    ref = _reference(x, w13, w2, ids, w, None)
    torch.testing.assert_close(out.float(), ref, atol=ATOL, rtol=RTOL)


def test_hip_matches_no_expert_map_when_all_routed_experts_are_remote():
    """Every routed expert is non-local -> the all-reduce of the EP ranks
    leaves the rank-local contribution at zero, not uninitialized."""
    experts = _experts()
    x, w13, w2, ids, w, _ = _inputs(8)
    emap = torch.full((E_GLOBAL,), -1, dtype=torch.int32, device=x.device)
    out, _ = _run(experts, x, w13, w2, ids, w, emap)
    assert torch.equal(out, torch.zeros_like(out))


@pytest.mark.parametrize("with_map", [True, False])
def test_padded_minus_one_ids_are_skipped(with_map):
    """CUDA-graph dummy routing pads topk_ids with -1. The gate-up kernel must
    skip them before indexing expert_map (or w13): the map is placed right
    after a valid local id, so reading expert_map[-1] would compute expert 0
    and write the activation rows."""
    x, w13, _, ids, _, emap = _inputs(8, with_map=with_map)
    ids.fill_(-1)
    if with_map:
        backing = torch.zeros(E_GLOBAL + 1, dtype=torch.int32, device=x.device)
        backing[1:] = emap
        emap = backing[1:]
    act = torch.zeros(ids.numel(), INTER, device=x.device, dtype=torch.float16)
    torch.ops._rocm_C.moe_gate_up_silu_unquantized_rdna2(
        x, w13, ids.reshape(-1), emap, act, TOPK, INTER, HIDDEN
    )
    torch.accelerator.synchronize()
    assert torch.equal(act, torch.zeros_like(act))


def test_router_weight_on_input_is_not_applied_twice():
    experts = _experts()
    x, w13, w2, ids, w, emap = _inputs(8)
    out, _ = _run(experts, x, w13, w2, ids, w, emap, apply_router_weight_on_input=True)
    ref = _reference(x, w13, w2, ids, w, emap, mul_weight=False)
    torch.testing.assert_close(out.float(), ref, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize(
    ("hidden", "inter", "e_local", "e_global", "topk"),
    [
        (2560, 640, 128, 512, 10),
        (64, 8, 4, 8, 2),
        (128, 16, 4, 4, 1),
        (256, 24, 6, 6, 3),
    ],
)
def test_edge_shapes(hidden, inter, e_local, e_global, topk):
    """Odd tile sizes (N or K not a multiple of the block tile)."""
    experts = _experts()
    x, w13, w2, ids, w, _ = _inputs(
        4, hidden, inter, e_local, e_global, topk, with_map=False
    )
    out, _ = _run(experts, x, w13, w2, ids, w, None)
    ref = _reference(x, w13, w2, ids, w, None)
    torch.testing.assert_close(out.float(), ref, atol=ATOL, rtol=RTOL)


def test_activation_cache_is_written():
    """The gate/up stage writes every routed pair of workspace13."""
    experts = _experts()
    x, w13, w2, ids, w, emap = _inputs(4)
    _, ws13 = _run(experts, x, w13, w2, ids, w, emap)
    n = INTER
    a = _resize_cache(ws13, (x.shape[0] * TOPK, n)).float()
    ref = torch.zeros_like(a)
    for i in range(x.shape[0]):
        xi = x[i].float()
        for s in range(TOPK):
            local = int(emap[int(ids[i, s])])
            if local < 0:
                continue
            gate = w13[local, :n].float() @ xi
            up = w13[local, n:].float() @ xi
            ref[i * TOPK + s] = torch.nn.functional.silu(gate) * up
    # Only routed pairs are written; the rest of the buffer is untouched.
    mask = torch.tensor(
        [
            int(emap[int(ids[i, s])]) >= 0
            for i in range(x.shape[0])
            for s in range(TOPK)
        ],
        device=a.device,
    )
    torch.testing.assert_close(a[mask], ref[mask], atol=1e-3, rtol=2e-2)


@pytest.mark.skipif(not rdna2_unquantized_moe_available(), reason="no HIP op")
def test_matches_triton_fused_experts_on_serving_shape():
    """Direct A/B against the Triton fused_moe_kernel path being replaced."""
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

    experts = _experts()
    x, w13, w2, ids, w, emap = _inputs(8)
    ref = fused_experts(
        x,
        w13,
        w2,
        w,
        ids,
        activation=MoEActivation.SILU,
        global_num_experts=E_GLOBAL,
        expert_map=emap,
        quant_config=FusedMoEQuantConfig.make(),
    )
    out, _ = _run(experts, x, w13, w2, ids, w, emap)
    torch.testing.assert_close(out.float(), ref.float(), atol=ATOL, rtol=RTOL)


@pytest.mark.skipif(not rdna2_unquantized_moe_available(), reason="no HIP op")
def test_down_rounds_each_slot_to_fp16_and_sums_topk_in_fp32():
    """One fp16 rounding per (token, top-k) slot, folded with a fp32 sum.

    That is Triton's dataflow (`intermediate_cache3` is fp16, `moe_sum`
    accumulates in fp32); accumulating the routed contributions in fp16
    instead shifts every draft logit and collapses MTP acceptance.
    """
    experts = _experts()
    x, w13, w2, ids, w, emap = _inputs(8)
    # Zeroed: a (token, slot) routed to a remote expert is never written, and
    # the pad-aware reduction must contribute nothing for it.
    ws2 = torch.zeros((x.shape[0], TOPK, HIDDEN), device=x.device, dtype=torch.float16)
    out, _ = _run(experts, x, w13, w2, ids, w, emap, ws2=ws2)

    acc = torch.zeros_like(out, dtype=torch.float32)
    for s in range(TOPK):
        acc = acc + ws2[:, s].float()
    assert torch.equal(out, acc.half())


@pytest.mark.skipif(not rdna2_unquantized_moe_available(), reason="no HIP op")
def test_served_workspace_aliasing_does_not_corrupt_the_activations():
    """The runner makes `output` a view of `workspace13`.

    `_allocate_buffers` hands the experts `workspace13 = common_workspace`
    (its largest shape) and `fused_out = common_workspace[: M*K]`, so a down
    stage that writes `output` copies the activations it is still reading.
    """
    experts = _experts()
    x, w13, w2, ids, w, emap = _inputs(8)
    separate, _ = _run(experts, x, w13, w2, ids, w, emap)
    aliased, _ = _run(experts, x, w13, w2, ids, w, emap, alias_output=True)
    assert torch.equal(aliased, separate)
    torch.testing.assert_close(
        aliased.float(), _reference(x, w13, w2, ids, w, emap), atol=ATOL, rtol=RTOL
    )


@pytest.mark.parametrize("m", [8, 300])
def test_output_may_be_the_input(m):
    """The experts declare `rocm_output_alias_safe`, so the modular runner
    hands them the layer's output buffer, which can be the input itself
    (in-place MoE): every read of the input happens before the final write."""
    assert Rdna2UnquantizedExperts.rocm_output_alias_safe
    experts = _experts()
    x, w13, w2, ids, w, emap = _inputs(m)
    separate, _ = _run(experts, x, w13, w2, ids, w, emap)
    x_inplace = x.clone()
    inplace, _ = _run(experts, x_inplace, w13, w2, ids, w, emap, out=x_inplace)
    assert torch.equal(inplace, separate)


class _PoisonedTriton:
    def __getitem__(self, grid):
        raise AssertionError(f"Triton fused_moe_kernel launched, grid {grid}")

    def __call__(self, *args, **kwargs):
        raise AssertionError("Triton fused_moe_kernel launched")


def test_hip_path_is_taken_when_triton_is_poisoned(monkeypatch):
    import vllm.model_executor.layers.fused_moe.fused_moe as fm

    monkeypatch.setattr(fm, "fused_moe_kernel", _PoisonedTriton())
    monkeypatch.setattr(fm, "invoke_fused_moe_triton_kernel", _PoisonedTriton())
    experts = _experts()
    x, w13, w2, ids, w, emap = _inputs(8)
    out, _ = _run(experts, x, w13, w2, ids, w, emap)
    ref = _reference(x, w13, w2, ids, w, emap)
    torch.testing.assert_close(out.float(), ref, atol=ATOL, rtol=RTOL)


def test_oracle_prefers_rdna2_hip():
    assert _get_priority_backends(None)[0] == UnquantizedMoeBackend.RDNA2_HIP
    assert backend_to_kernel_cls(UnquantizedMoeBackend.RDNA2_HIP) == [
        Rdna2UnquantizedExperts
    ]


def test_missing_binding_raises(monkeypatch):
    import vllm.model_executor.layers.fused_moe.experts.rdna2_unquantized_moe as m

    monkeypatch.setattr(m, "rdna2_unquantized_moe_available", lambda: False)
    with pytest.raises(RuntimeError, match="refusing to fall back"):
        m._require_ops()


def test_rows_below_the_grouped_threshold_do_not_depend_on_batch():
    """Below prefill_min_tokens every batch takes the pair GEMV, so a token's
    row is bit-equal at 20 and 160 rows (a lone prompt and the same prompt
    prefilled with others)."""
    experts = _experts()
    x, w13, w2, ids, w, emap = _inputs(160)
    big, _ = _run(experts, x, w13, w2, ids, w, emap)
    small, _ = _run(experts, x[:20], w13, w2, ids[:20], w[:20], emap)
    assert torch.equal(small, big[:20])


@pytest.mark.parametrize("m", [1, 4, 8])
@pytest.mark.parametrize("alias_output", [False, True])
def test_mtp_load_time_w4a16_quantizes_frees_fp16_and_matches_reference(
    monkeypatch, m: int, alias_output: bool
):
    """MTP FP16 experts quantize to symmetric W4A16 (gs=32) at load time,
    release FP16 weight storage, and match FP32 reference through
    ``moe_gptq_gemm_rdna2`` with both separate and aliased workspace13/output."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.experts import (
        rdna2_unquantized_moe as m_mod,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        pack_quantized_values_into_int32,
    )
    from vllm.scalar_type import scalar_types

    if not (
        hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "moe_gptq_gemm_rdna2")
    ):
        pytest.skip("moe_gptq_gemm_rdna2 not built")

    monkeypatch.setenv("VLLM_RDNA_MTP_MOE_QUANT", "w4a16")
    e_local, e_global = 16, 64
    x, w13_fp16, w2_fp16, ids, w, emap = _inputs(
        m, e_local=e_local, e_global=e_global, seed=7
    )
    ref = _reference(x, w13_fp16, w2_fp16, ids, w, emap)

    # Verify nibble packing matches pack_quantized_values_into_int32 + gptq_shuffle.
    w_packed, scales, qzeros = m_mod.quantize_expert_weights_w4a16_rdna2(
        w13_fp16[:2], group_size=32
    )
    assert w_packed.shape == (2, HIDDEN // 8, 2 * INTER)
    assert w_packed.dtype == torch.int32
    assert scales.shape == (2, HIDDEN // 32, 2 * INTER)
    assert scales.dtype == torch.float16
    assert qzeros.shape == (2, HIDDEN // 32, (2 * INTER) // 8)
    assert torch.all(qzeros == 0x77777777)

    min_scale = torch.finfo(torch.float16).tiny
    w_grp = w13_fp16[:2].transpose(1, 2).reshape(2, HIDDEN // 32, 32, 2 * INTER).float()
    s_ref = (w_grp.abs().amax(dim=2) / 7.0).clamp_min(min_scale).to(torch.float16)
    q_ref = (
        torch.round(w_grp / s_ref.float().unsqueeze(2)).clamp_(-8, 7).to(torch.int32)
        + 8
    ).reshape(2, HIDDEN, 2 * INTER)
    p_ref = pack_quantized_values_into_int32(
        q_ref, scalar_types.uint4b8, packed_dim=1
    ).contiguous()
    for e in range(2):
        m_mod.ops.gptq_shuffle(p_ref[e], 4)
    assert torch.equal(w_packed, p_ref)
    assert torch.equal(scales, s_ref)

    # Run process_weights_after_loading on an MTP layer stub.
    experts = _experts()
    orig_bytes = (
        w13_fp16.numel() * w13_fp16.element_size()
        + w2_fp16.numel() * w2_fp16.element_size()
    )
    layer = SimpleNamespace(
        layer_name="mtp.layers.48.mlp.experts",
        w13_weight=torch.nn.Parameter(w13_fp16.clone(), requires_grad=False),
        w2_weight=torch.nn.Parameter(w2_fp16.clone(), requires_grad=False),
    )
    experts.process_weights_after_loading(layer)
    assert experts._w4a16_enabled is True
    assert layer.w13_weight.dtype == torch.int32
    assert layer.w2_weight.dtype == torch.int32
    new_bytes = (
        layer.w13_weight.numel() * layer.w13_weight.element_size()
        + layer.w2_weight.numel() * layer.w2_weight.element_size()
        + layer.w13_w4a16_scale.numel() * layer.w13_w4a16_scale.element_size()
        + layer.w2_w4a16_scale.numel() * layer.w2_w4a16_scale.element_size()
        + layer.w13_w4a16_qzeros.numel() * layer.w13_w4a16_qzeros.element_size()
        + layer.w2_w4a16_qzeros.numel() * layer.w2_w4a16_qzeros.element_size()
    )
    assert new_bytes < orig_bytes * 0.35

    ws1_shape, ws2_shape, out_shape = experts.workspace_shapes(
        m, 2 * INTER, HIDDEN, TOPK, e_global, e_local, None, MoEActivation.SILU
    )

    def _dequantize_sym_w4(w_fp16: torch.Tensor, group_size: int = 32) -> torch.Tensor:
        e, n, k = w_fp16.shape
        w_grp = (
            w_fp16.transpose(1, 2).reshape(e, k // group_size, group_size, n).float()
        )
        scale = (w_grp.abs().amax(dim=2) / 7.0).clamp_min(min_scale).to(torch.float16)
        q = torch.round(w_grp / scale.float().unsqueeze(2)).clamp_(-8, 7)
        deq = (q * scale.float().unsqueeze(2)).reshape(e, k, n).transpose(1, 2)
        return deq.to(torch.float16).contiguous()

    ref_deq = _reference(
        x,
        _dequantize_sym_w4(w13_fp16),
        _dequantize_sym_w4(w2_fp16),
        ids,
        w,
        emap,
    )

    for route_hip in ("1", "0"):
        monkeypatch.setenv("VLLM_RDNA_MOE_ROUTE_HIP", route_hip)
        ws13 = torch.empty(ws1_shape, device=x.device, dtype=torch.float16)
        ws2 = torch.empty(ws2_shape, device=x.device, dtype=torch.float16)
        out = (
            ws13.flatten()[: m * HIDDEN].view(out_shape)
            if alias_output
            else torch.empty(out_shape, device=x.device, dtype=torch.float16)
        )
        experts.apply(
            output=out,
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=w,
            topk_ids=ids,
            activation=MoEActivation.SILU,
            global_num_experts=e_global,
            expert_map=emap,
            a1q_scale=None,
            a2_scale=None,
            workspace13=ws13,
            workspace2=ws2,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
        # Exact parity against the dequantized W4A16 reference proves packing,
        # gptq_shuffle, zero-point=8 (0x77777777), routing, and aliasing.
        cos_deq = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref_deq.flatten(), dim=0
        ).item()
        assert cos_deq > 0.9999, f"W4A16 deq cos too low (route={route_hip}): {cos_deq}"
        torch.testing.assert_close(out.float(), ref_deq, atol=5e-3, rtol=2e-2)
        # Two cascaded 4-bit symmetric RTN GEMMs on i.i.d. Gaussian weights
        # retain > 0.98 cosine similarity against unquantized FP16.
        cos_fp16 = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.flatten(), dim=0
        ).item()
        assert cos_fp16 > 0.98, (
            f"W4A16 FP16 cos too low (route={route_hip}): {cos_fp16}"
        )


def test_mtp_load_time_w4a16_respects_rollback_and_non_mtp_layers(monkeypatch):
    """VLLM_RDNA_MTP_MOE_QUANT=none and non-MTP layers stay in FP16."""
    from types import SimpleNamespace

    _, w13, w2, _, _, _ = _inputs(1, e_local=2, e_global=2, seed=1)

    monkeypatch.setenv("VLLM_RDNA_MTP_MOE_QUANT", "none")
    experts_none = _experts()
    mtp_layer = SimpleNamespace(
        layer_name="mtp.layers.48.mlp.experts",
        w13_weight=torch.nn.Parameter(w13.clone(), requires_grad=False),
        w2_weight=torch.nn.Parameter(w2.clone(), requires_grad=False),
    )
    experts_none.process_weights_after_loading(mtp_layer)
    assert experts_none._w4a16_enabled is False
    assert mtp_layer.w13_weight.dtype == torch.float16

    monkeypatch.setenv("VLLM_RDNA_MTP_MOE_QUANT", "w4a16")
    experts_target = _experts()
    target_layer = SimpleNamespace(
        layer_name="model.layers.0.mlp.experts",
        w13_weight=torch.nn.Parameter(w13.clone(), requires_grad=False),
        w2_weight=torch.nn.Parameter(w2.clone(), requires_grad=False),
    )
    experts_target.process_weights_after_loading(target_layer)
    assert experts_target._w4a16_enabled is False
    assert target_layer.w13_weight.dtype == torch.float16


def test_mtp_load_time_w4a16_all_zero_group_no_nan(monkeypatch):
    """All-zero 32-weight groups clamp scale to fp16 tiny (> 0) with no 0/0 NaN."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.experts import (
        rdna2_unquantized_moe as m_mod,
    )

    if not (
        hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "moe_gptq_gemm_rdna2")
    ):
        pytest.skip("moe_gptq_gemm_rdna2 not built")

    monkeypatch.setenv("VLLM_RDNA_MTP_MOE_QUANT", "w4a16")
    x, w13_fp16, w2_fp16, ids, w, emap = _inputs(2, e_local=4, e_global=4, seed=11)
    w13_zero = torch.zeros_like(w13_fp16)
    w2_zero = torch.zeros_like(w2_fp16)

    w_packed, scales, _ = m_mod.quantize_expert_weights_w4a16_rdna2(
        w13_zero, group_size=32
    )
    assert torch.all(scales > 0)
    assert torch.all(torch.isfinite(scales))
    # Every quantized nibble is 0 + 8 = 0x8 (0x88888888 as signed int32).
    assert torch.all(w_packed == -2004318072)

    experts = _experts()
    layer = SimpleNamespace(
        layer_name="mtp.layers.48.mlp.experts",
        w13_weight=torch.nn.Parameter(w13_zero.clone(), requires_grad=False),
        w2_weight=torch.nn.Parameter(w2_zero.clone(), requires_grad=False),
    )
    experts.process_weights_after_loading(layer)
    assert torch.all(layer.w13_w4a16_scale > 0)
    assert torch.all(layer.w2_w4a16_scale > 0)

    ws1_shape, ws2_shape, out_shape = experts.workspace_shapes(
        2, 2 * INTER, HIDDEN, TOPK, 4, 4, None, MoEActivation.SILU
    )
    ws13 = torch.empty(ws1_shape, device=x.device, dtype=torch.float16)
    ws2 = torch.empty(ws2_shape, device=x.device, dtype=torch.float16)
    out = torch.empty(out_shape, device=x.device, dtype=torch.float16)
    experts.apply(
        output=out,
        hidden_states=x,
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        topk_weights=w,
        topk_ids=ids,
        activation=MoEActivation.SILU,
        global_num_experts=4,
        expert_map=emap,
        a1q_scale=None,
        a2_scale=None,
        workspace13=ws13,
        workspace2=ws2,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    assert torch.all(torch.isfinite(out))
    assert torch.all(out == 0)

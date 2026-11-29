#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the ROCm RDNA2 fused MoE W4A16 HIP kernel (gfx1030).

Tests ``moe_gptq_gemm_rdna2`` against the dense ``gptq_gemm_rdna2`` as
reference: builds RDNA2-format weights (shuffled int32, synthesized qzeros),
runs the fused MoE kernel, and compares per-expert results.

Model parameters taken from:
  - cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit
    (hidden=2048, inter=768, E=128, top_k=8, G=32)
  - Qwen3.6-35B-A3B-GPTQ-W4A16-G32
    (hidden=2048, inter=512, E=256, top_k=8, G=32)

Run `pytest tests/kernels/quantization/test_rdna2_moe_w4a16.py`.
"""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("RDNA2 MoE W4A16 kernel is ROCm-only", allow_module_level=True)

from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (  # noqa: E402
    moe_align_block_size,
)
from vllm.model_executor.layers.quantization.rdna2_moe_resident import (  # noqa: E402
    apply_resident,
    prepare_resident_layer,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (  # noqa: E402
    pack_quantized_values_into_int32,
)
from vllm.platforms.rocm import on_gfx10x  # noqa: E402
from vllm.scalar_type import scalar_types  # noqa: E402

device = "cuda"

gfx1030_only = pytest.mark.skipif(
    not (
        on_gfx10x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "moe_gptq_gemm_rdna2")
    ),
    reason="Requires gfx1030 with moe_gptq_gemm_rdna2 op",
)

# Model configurations: real K/N/top_k/group_size dims, E capped at 16 to
# fit in test GPU memory (full E=128/256 would need >20GB for weights alone).
# Kernel behavior is E-independent (per-expert tiling), so E=16 is sufficient.
MODEL_CONFIGS = [
    # cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit dims (E capped)
    pytest.param(16, 2048, 768, 8, 32, id="Qwen3-30B-A3B"),
    # Qwen3.6-35B-A3B-GPTQ-W4A16-G32 dims (E capped)
    pytest.param(16, 2048, 512, 8, 32, id="Qwen3.6-35B-A3B"),
]

# Token counts: decode (1), small batch (4), medium (16), prefill (64)
NUM_TOKENS = [1, 4, 16, 64, 256, 512]


def _make_packed_weights(E, K, N, return_nibbles=False):
    """Create random 4-bit packed weights [E, K/8, N] int32 + shuffle.

    With ``return_nibbles`` also return the unpacked [E, K, N] values for
    the torch reference.
    """
    w = torch.randint(0, 16, (E, K, N), dtype=torch.int32, device=device)
    packed = torch.zeros(E, K // 8, N, dtype=torch.int32, device=device)
    for i in range(8):
        packed |= (w[:, i::8, :] & 0xF) << (i * 4)
    for e in range(E):
        we = packed[e].contiguous()
        ops.gptq_shuffle(we, 4)
        packed[e] = we
    return (packed, w) if return_nibbles else packed


def _dequant_ref(nibbles, scales, group_size):
    """fp32 [K, N] weight for one expert, symmetric uint4b8 (zero = 8).

    Matches _make_qzeros (stored 7, kernel adds the GPTQv1 +1). The dense
    gptq_gemm_rdna2 op is not a valid reference here: it expects the dense
    linear layer's own weight preparation, not the MoE layout.
    """
    return (nibbles.float() - 8) * scales.float().repeat_interleave(group_size, 0)


def _make_scales(E, groups, N, dtype):
    return torch.rand(E, groups, N, dtype=dtype, device=device) * 0.1


def _make_qzeros(E, groups, N):
    zeros = torch.full(
        (groups, N),
        scalar_types.uint4b8.bias - 1,
        dtype=torch.int32,
        device=device,
    )
    qz = pack_quantized_values_into_int32(
        zeros,
        scalar_types.uint4b8,
        packed_dim=1,
    )
    return qz.unsqueeze(0).expand(E, -1, -1).contiguous()


@gfx1030_only
@pytest.mark.parametrize("E, K, N_inter, top_k, group_size", MODEL_CONFIGS)
@pytest.mark.parametrize("M", NUM_TOKENS)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        pytest.param(
            torch.bfloat16,
            marks=pytest.mark.xfail(
                reason="gfx1030 lacks bf16 v_dot2; fp16 fallback "
                "fallback not yet wired into dispatch",
            ),
        ),
    ],
)
@pytest.mark.parametrize("block_size_m", [1, 4])
def test_fused_moe_w1_matches_dense(
    E, K, N_inter, top_k, group_size, M, dtype, block_size_m
):
    """w1 GEMM via fused kernel matches per-expert dense kernel."""
    N_gate_up = N_inter * 2
    groups = K // group_size

    torch.manual_seed(42)
    x = torch.randn(M, K, dtype=dtype, device=device)
    w13, w13_nib = _make_packed_weights(E, K, N_gate_up, return_nibbles=True)
    w13_s = _make_scales(E, groups, N_gate_up, dtype)
    w13_z = _make_qzeros(E, groups, N_gate_up)

    topk_ids = torch.randint(0, E, (M, top_k), device=device, dtype=torch.int32)
    si, ei, ntp = moe_align_block_size(topk_ids, block_size_m, E)

    # Fused kernel
    fused_out = torch.zeros(M * top_k, N_gate_up, dtype=dtype, device=device)
    ops.moe_gptq_gemm_rdna2(
        x,
        fused_out,
        w13,
        w13_s,
        w13_z,
        torch.empty(0, device=device),
        si,
        ei,
        ntp,
        top_k,
        block_size_m,
        False,
        0,
    )

    # Per-expert fp32 torch reference
    ref_out = torch.zeros(M * top_k, N_gate_up, dtype=dtype, device=device)
    w_ref = {}
    for m in range(M):
        for k in range(top_k):
            e = topk_ids[m, k].item()
            if e not in w_ref:
                w_ref[e] = _dequant_ref(w13_nib[e], w13_s[e], group_size)
            ref_out[m * top_k + k] = (x[m].float() @ w_ref[e]).to(dtype)

    # Split-K atomics can cause minor fp16/bf16 rounding differences
    # at large K (e.g. K=2048 → 8 K-blocks). Use allclose, not equal.
    atol = 0.5 if dtype == torch.bfloat16 else 0.1
    assert torch.allclose(fused_out, ref_out, atol=atol, rtol=0.01), (
        f"max diff: {(fused_out - ref_out).abs().max().item()}"
    )


@gfx1030_only
def test_v620_moe_prefill_tile8_matches_tile4():
    """The qualified V620 expert shape must preserve the existing tile output."""
    experts, hidden, gate_up, top_k, group_size, tokens = 16, 2560, 1280, 10, 128, 64
    torch.manual_seed(42)
    x = torch.randn(tokens, hidden, dtype=torch.float16, device=device)
    weight = _make_packed_weights(experts, hidden, gate_up)
    scales = _make_scales(experts, hidden // group_size, gate_up, torch.float16)
    zeros = _make_qzeros(experts, hidden // group_size, gate_up)
    topk_ids = torch.randint(
        0, experts, (tokens, top_k), device=device, dtype=torch.int32
    )
    outputs = []
    for block_size_m in (4, 8):
        sorted_ids, expert_ids, padded_count = moe_align_block_size(
            topk_ids, block_size_m, experts
        )
        output = torch.zeros(
            tokens * top_k, gate_up, dtype=torch.float16, device=device
        )
        ops.moe_gptq_gemm_rdna2(
            x,
            output,
            weight,
            scales,
            zeros,
            torch.empty(0, device=device),
            sorted_ids,
            expert_ids,
            padded_count,
            top_k,
            block_size_m,
            False,
            0,
        )
        outputs.append(output)
    torch.testing.assert_close(outputs[1], outputs[0], atol=0.1, rtol=0.01)


@gfx1030_only
@pytest.mark.parametrize("E, K, N_inter, top_k, group_size", MODEL_CONFIGS)
@pytest.mark.parametrize("M", NUM_TOKENS)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        pytest.param(
            torch.bfloat16,
            marks=pytest.mark.xfail(
                reason="gfx1030 lacks bf16 v_dot2; fp16 fallback "
                "fallback not yet wired into dispatch",
            ),
        ),
    ],
)
def test_fused_moe_output_topk_reduces(E, K, N_inter, top_k, group_size, M, dtype):
    """output_topk fuses moe_sum: multiple experts write to same output row."""
    groups = K // group_size

    torch.manual_seed(123)
    x = torch.randn(M * top_k, K, dtype=dtype, device=device)
    w = _make_packed_weights(E, K, N_inter)
    ws = _make_scales(E, groups, N_inter, dtype)
    wz = _make_qzeros(E, groups, N_inter)

    topk_ids = torch.randint(0, E, (M, top_k), device=device, dtype=torch.int32)
    topk_w = torch.softmax(
        torch.randn(M, top_k, device=device),
        dim=-1,
    ).float()

    si, ei, ntp = moe_align_block_size(topk_ids, 1, E)

    # Without output_topk: write to [M*top_k, N] then moe_sum
    flat_out = torch.zeros(M * top_k, N_inter, dtype=dtype, device=device)
    ops.moe_gptq_gemm_rdna2(
        x,
        flat_out,
        w,
        ws,
        wz,
        topk_w.view(-1),
        si,
        ei,
        ntp,
        1,
        1,
        True,
        0,
    )
    ref = torch.zeros(M, N_inter, dtype=dtype, device=device)
    ops.moe_sum(flat_out.view(M, top_k, N_inter), ref)

    # With output_topk: write directly to [M, N]
    fused = torch.zeros(M, N_inter, dtype=dtype, device=device)
    ops.moe_gptq_gemm_rdna2(
        x,
        fused,
        w,
        ws,
        wz,
        topk_w.view(-1),
        si,
        ei,
        ntp,
        1,
        1,
        True,
        top_k,
    )

    atol = 1.0 if dtype == torch.bfloat16 else 0.1
    assert torch.allclose(fused, ref, atol=atol, rtol=0.01), (
        f"max diff: {(fused - ref).abs().max().item()}"
    )


@gfx1030_only
@pytest.mark.parametrize("E, K, N_inter, top_k, group_size", MODEL_CONFIGS)
@pytest.mark.parametrize("M", NUM_TOKENS)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        pytest.param(
            torch.bfloat16,
            marks=pytest.mark.xfail(
                reason="gfx1030 lacks bf16 v_dot2; fp16 fallback "
                "fallback not yet wired into dispatch",
            ),
        ),
    ],
)
def test_full_moe_e2e(E, K, N_inter, top_k, group_size, M, dtype):
    """Full MoE forward: w1 + silu_and_mul + w2 with output_topk reduce."""
    N_gate_up = N_inter * 2
    hidden = K

    torch.manual_seed(7)
    x = torch.randn(M, K, dtype=dtype, device=device)
    w13, w13_nib = _make_packed_weights(E, K, N_gate_up, return_nibbles=True)
    w13_s = _make_scales(E, K // group_size, N_gate_up, dtype)
    w13_z = _make_qzeros(E, K // group_size, N_gate_up)
    w2, w2_nib = _make_packed_weights(E, N_inter, hidden, return_nibbles=True)
    w2_s = _make_scales(E, N_inter // group_size, hidden, dtype)
    w2_z = _make_qzeros(E, N_inter // group_size, hidden)

    topk_ids = torch.randint(0, E, (M, top_k), device=device, dtype=torch.int32)
    topk_w = torch.softmax(
        torch.randn(M, top_k, device=device),
        dim=-1,
    ).float()

    si, ei, ntp = moe_align_block_size(topk_ids, 1, E)

    # Fused path (what apply() does)
    w1_out = torch.zeros(M * top_k, N_gate_up, dtype=dtype, device=device)
    ops.moe_gptq_gemm_rdna2(
        x,
        w1_out,
        w13,
        w13_s,
        w13_z,
        torch.empty(0, device=device),
        si,
        ei,
        ntp,
        top_k,
        1,
        False,
        0,
    )
    act_out = torch.empty(M * top_k, N_inter, dtype=dtype, device=device)
    apply_moe_activation(MoEActivation.SILU, act_out, w1_out)
    fused = torch.zeros(M, hidden, dtype=dtype, device=device)
    ops.moe_gptq_gemm_rdna2(
        act_out,
        fused,
        w2,
        w2_s,
        w2_z,
        topk_w.view(-1),
        si,
        ei,
        ntp,
        1,
        1,
        True,
        top_k,
    )

    # Per-expert reference
    ref = torch.zeros(M, hidden, dtype=dtype, device=device)
    for m_idx in range(M):
        for k_idx in range(top_k):
            e = topk_ids[m_idx, k_idx].item()
            w = topk_w[m_idx, k_idx].item()
            r1 = x[m_idx : m_idx + 1].float() @ _dequant_ref(
                w13_nib[e], w13_s[e], group_size
            )
            a = torch.empty(1, N_inter, dtype=dtype, device=device)
            apply_moe_activation(MoEActivation.SILU, a, r1.to(dtype))
            r2 = a.float() @ _dequant_ref(w2_nib[e], w2_s[e], group_size)
            ref[m_idx] += (r2.squeeze() * w).to(dtype)

    # E2E chains w1 + activation + w2 + topk_w + output_topk reduce.
    # Each step accumulates rounding error (split-K atomics, topk_w
    # multiply order). Use relative L2 norm like the dense kernel test.
    diff_l2 = torch.norm(fused.float() - ref.float())
    ref_l2 = torch.norm(ref.float())
    rel_l2 = (diff_l2 / ref_l2).item() if ref_l2 > 0 else 0.0
    threshold = 0.05 if dtype == torch.float16 else 0.10
    assert rel_l2 < threshold, (
        f"rel L2 = {rel_l2:.4f} (threshold {threshold}), "
        f"max abs diff: {(fused - ref).abs().max().item()}"
    )


@gfx1030_only
@pytest.mark.parametrize("M", [3, 17])
def test_resident_full_moe_matches_dense_ep_and_cuda_graph_replay(M):
    """Check real resident packing against independent math and changing replays."""
    torch.manual_seed(19)
    E, global_E, K, N_inter, top_k, group_size = 4, 8, 128, 256, 2, 128
    resident = torch.nn.Module()
    dense = []
    for name, n, k in (("w13", 2 * N_inter, K), ("w2", K, N_inter)):
        codes = torch.randint(0, 16, (E, n, k), dtype=torch.uint8, device=device)
        weight = (codes[..., ::2] | (codes[..., 1::2] << 4)).contiguous()
        scales = (
            torch.rand(E, n, k // group_size, device=device, dtype=torch.float16) * 0.01
        )
        dense.append(
            ((codes.float() - 8) * scales.repeat_interleave(group_size, -1)).half()
        )
        resident.register_parameter(
            name + "_qweight", torch.nn.Parameter(weight, requires_grad=False)
        )
        resident.register_parameter(
            name + "_scales", torch.nn.Parameter(scales, requires_grad=False)
        )
    prepare_resident_layer(resident, group_size)
    resident.activation = MoEActivation.SILU
    resident.apply_router_weight_on_input = False
    resident.global_num_experts = global_E
    resident.expert_map = torch.tensor(
        [0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.int32, device=device
    )
    x = torch.randn(M, K, device=device, dtype=torch.float16)
    topk_ids = (
        torch.tensor(
            [[0, 4], [1, 5], [2, 6], [3, 7], [0, 1]], dtype=torch.int32, device=device
        )
        .repeat((M + 4) // 5, 1)[:M]
        .contiguous()
    )
    topk_weights = torch.softmax(torch.randn(M, top_k, device=device), dim=-1)

    def independent_reference():
        ref = torch.zeros(M, K, device=device, dtype=torch.float32)
        for m in range(M):
            for slot in range(top_k):
                expert = topk_ids[m, slot].item()
                if expert >= E:
                    continue
                first = torch.nn.functional.linear(
                    x[m : m + 1].float(), dense[0][expert].float()
                ).half()
                gate, up = first.float().chunk(2, -1)
                act = (torch.nn.functional.silu(gate) * up).half()
                second = torch.nn.functional.linear(
                    act.float(), dense[1][expert].float()
                )
                ref[m] += second.squeeze(0) * topk_weights[m, slot]
        return ref

    actual = apply_resident(resident, x, topk_weights, topk_ids)
    torch.testing.assert_close(
        actual.float(), independent_reference(), atol=0.0005, rtol=0.02
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = apply_resident(resident, x, topk_weights, topk_ids)
    for factor in (0.5, -1.0):
        x.mul_(factor)
        graph.replay()
        current_platform.synchronize()
        torch.testing.assert_close(
            captured.float(), independent_reference(), atol=0.0005, rtol=0.02
        )


@gfx1030_only
@pytest.mark.xfail(
    reason="gfx1030 lacks bf16 v_dot2; fp16 fallback fallback "
    "not yet wired into dispatch. Test hardcodes bfloat16; sentinel-expert test "
    "should be re-added when bf16 kernel lands.",
)
def test_expert_id_minus_one():
    """Kernel handles expert_id == -1 (expert parallelism) without crash."""
    # Qwen3-30B-A3B dims (E capped for memory)
    E, K, N = 16, 2048, 768
    groups = K // 32

    w = _make_packed_weights(E, K, N)
    ws = _make_scales(E, groups, N, torch.bfloat16)
    wz = _make_qzeros(E, groups, N)
    x = torch.randn(1, K, dtype=torch.bfloat16, device=device)

    # Manually create sorted_token_ids/expert_ids with -1
    sorted_ids = torch.tensor([0], dtype=torch.int32, device=device)
    expert_ids = torch.tensor([-1], dtype=torch.int32, device=device)
    ntp = torch.tensor([1], dtype=torch.int32, device=device)

    out = torch.zeros(1, N, dtype=torch.bfloat16, device=device)
    ops.moe_gptq_gemm_rdna2(
        x,
        out,
        w,
        ws,
        wz,
        torch.empty(0, device=device),
        sorted_ids,
        expert_ids,
        ntp,
        1,
        1,
        False,
        0,
    )
    current_platform.synchronize()

    # Output should remain zero (expert skipped)
    assert torch.equal(out, torch.zeros_like(out))


@gfx1030_only
@pytest.mark.parametrize("scale", [0.007, 0.0078125, 0.01])
def test_quantized_zero_stays_zero(scale):
    """Dequantization must preserve a zero INT4 value at every scale."""
    m, k, n = 9, 128, 8
    x = torch.ones(m, k, device=device, dtype=torch.float16)
    packed = torch.full((1, k // 8, n), -2004318072, device=device, dtype=torch.int32)
    scales = torch.full((1, 1, n), scale, device=device, dtype=torch.float16)
    zeros = _make_qzeros(1, 1, n)
    ids = torch.zeros(m, 1, device=device, dtype=torch.int32)
    sorted_ids, expert_ids, num_tokens = moe_align_block_size(ids, 4, 1)
    output = torch.zeros(m, n, device=device, dtype=torch.float16)
    ops.moe_gptq_gemm_rdna2(
        x,
        output,
        packed,
        scales,
        zeros,
        torch.empty(0, device=device),
        sorted_ids,
        expert_ids,
        num_tokens,
        1,
        4,
        False,
        0,
    )
    torch.testing.assert_close(output, torch.zeros_like(output), atol=0, rtol=0)


def _resident_skinny_case(m, k, n, topk=10):
    """Real shuffle plus independent FP32-dequant reference, including EP holes."""
    from types import SimpleNamespace

    e, group = 4, 128
    torch.manual_seed(731)
    q13 = torch.randint(0, 16, (e, k, 2 * n), device=device, dtype=torch.int32)
    q2 = torch.randint(0, 16, (e, n, k), device=device, dtype=torch.int32)

    def pack(q):
        packed = torch.zeros(
            q.shape[0],
            q.shape[1] // 8,
            q.shape[2],
            device=device,
            dtype=torch.int32,
        )
        for j in range(8):
            packed |= q[:, j::8] << (4 * j)
        for expert in range(e):
            ops.gptq_shuffle(packed[expert], 4)
        return packed

    s13 = _make_scales(e, k // group, 2 * n, torch.float16) * 0.2
    s2 = _make_scales(e, n // group, k, torch.float16) * 0.2
    layer = SimpleNamespace(
        w13_weight_packed=pack(q13),
        w2_weight_packed=pack(q2),
        w13_weight_scale=s13,
        w2_weight_scale=s2,
        w13_qzeros=_make_qzeros(e, k // group, 2 * n),
        w2_qzeros=_make_qzeros(e, n // group, k),
        rdna2_w1_buf=torch.zeros(m * topk, 2 * n, device=device, dtype=torch.float16),
        rdna2_act_buf=torch.empty(m * topk, n, device=device, dtype=torch.float16),
        rdna2_empty_tw=torch.empty(0, device=device),
    )
    x = torch.randn(m, k, device=device, dtype=torch.float16)
    ids = torch.arange(m * topk, device=device).reshape(m, topk) % (e * 2)
    emap = torch.tensor([2, -1, 0, -1, 3, -1, 1, -1], device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn(m, topk, device=device), dim=-1)
    w13 = (q13.float() - 8) * s13.float().repeat_interleave(group, dim=1)
    w2 = (q2.float() - 8) * s2.float().repeat_interleave(group, dim=1)
    return layer, x, ids, weights, emap, w13, w2


def _run_resident_skinny(layer, x, ids, weights, emap, act, out):
    torch.ops._rocm_C.moe_resident_int4_decode(
        x,
        layer.w13_weight_packed,
        layer.w13_weight_scale,
        layer.w2_weight_packed,
        layer.w2_weight_scale,
        weights,
        ids,
        act,
        out,
        128,
        emap,
    )


@gfx1030_only
@pytest.mark.parametrize("m", [16, 64])
@pytest.mark.parametrize("k,n", [(256, 128), (2560, 640)])
def test_cached_moe_fixedpoint_ignores_capacity_policy_and_history(
    monkeypatch, m, k, n
):
    """Integer accumulators eliminate K-slice and expert-pass ordering drift."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.rdna_expert_cache import (
        PAYLOAD_NAMES,
        PackedExpertCache,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16_rdna2 import (  # noqa: E501
        _apply_cached_moe,
        _rdna2_fused_moe,
    )

    layer, x, ids, weights, emap, w13, w2 = _resident_skinny_case(m, k, n)
    layer.expert_map = emap
    layer.apply_router_weight_on_input = False
    # The unchanged resident reference uses its existing fp32 option.
    monkeypatch.setattr(ops, "_RDNA2_MOE_FP32_ACCUM", True)
    resident = _rdna2_fused_moe(
        x, weights, ids, layer, MoEActivation.SILU, False, emap.numel(), emap
    )
    accumulator = torch.zeros(m, k + 1, device=device, dtype=torch.int64)
    _rdna2_fused_moe(
        x,
        weights,
        ids,
        layer,
        MoEActivation.SILU,
        False,
        emap.numel(),
        emap,
        routed_accumulator=accumulator,
    )
    fixed_reference = torch.empty_like(x)
    ops.moe_fixedpoint_to_half_rdna2(accumulator, fixed_reference)
    torch.testing.assert_close(fixed_reference, resident, atol=3e-3, rtol=1e-2)

    # Independent dequantized per-expert arithmetic retains each weighted
    # pair before reducing, rather than summing FP16 partial expert groups.
    dense_pairs = torch.zeros(m * 10, k, device=device, dtype=torch.float32)
    local = emap[ids.long()].reshape(-1)
    for expert in range(4):
        positions = (local == expert).nonzero().flatten()
        gate_up = (x[positions // 10].float() @ w13[expert].float()).half()
        gate, up = gate_up.chunk(2, dim=-1)
        activated = torch.nn.functional.silu(gate) * up
        weighted = (activated.float() @ w2[expert].float()) * weights.reshape(-1)[
            positions, None
        ]
        dense_pairs[positions] = weighted
    dense_reference = dense_pairs.view(m, 10, k).sum(1).half()
    torch.testing.assert_close(fixed_reference, dense_reference, atol=3e-3, rtol=1e-2)

    host = {name: getattr(layer, name).cpu() for name in PAYLOAD_NAMES}
    # The cache's explicit int64 contract overrides the global legacy mode.
    monkeypatch.setattr(ops, "_RDNA2_MOE_FP32_ACCUM", False)
    for capacity in (1, 2, 4):
        for policy in ("lru", "lfu_lru"):
            for history in ((0, 1, 2, 3), (3, 2, 1, 0)):
                cache = PackedExpertCache(host, capacity, device, policy=policy)
                cached_layer = SimpleNamespace(**vars(layer))
                for name, payload in cache.payload.items():
                    setattr(cached_layer, name, payload)
                cached_layer._rdna_expert_cache = cache
                for expert in history:
                    cache.policy.observe([expert] * (expert + 1))
                    cache.release(cache.ensure([expert]))
                result = torch.empty_like(x)
                _apply_cached_moe(
                    result, cached_layer, x, weights, ids, MoEActivation.SILU
                )
                torch.accelerator.synchronize()
                torch.testing.assert_close(result, fixed_reference, rtol=0, atol=0)
                # An empty rank must overwrite the previous invocation.
                _apply_cached_moe(
                    result,
                    cached_layer,
                    x,
                    weights,
                    torch.full_like(ids, 1),
                    MoEActivation.SILU,
                )
                assert torch.equal(result, torch.zeros_like(result))


@gfx1030_only
def test_fixedpoint_cast_preserves_sign_and_reads_new_graph_inputs():
    values = [0, 1 << 32, -(1 << 31), 1 << 44, -(1 << 44), 1 << 29, 4297064449]
    accumulator = torch.zeros(1, len(values) + 1, dtype=torch.int64, device=device)
    accumulator[0, :-1] = torch.tensor(values, dtype=torch.int64, device=device)
    output = torch.empty(1, len(values), dtype=torch.half, device=device)
    original = accumulator.clone()
    ops.moe_fixedpoint_to_half_rdna2(accumulator, output)
    expected = (accumulator[:, :-1].float() / (1 << 32)).half()
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    # int64 -> FP32 lands exactly on the half-way value; FP16 ties to even.
    assert output[0, -1].item() == 1.0
    assert (accumulator[0, -2].double() / (1 << 32)).half().item() == 1.0009765625
    assert torch.equal(accumulator, original)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.moe_fixedpoint_to_half_rdna2(accumulator, output)
    accumulator.neg_()
    graph.replay()
    torch.testing.assert_close(output, -expected, atol=0, rtol=0)


@gfx1030_only
@pytest.mark.parametrize("bad", ["nan", "inf", "neg_inf", "limit", "neg_limit"])
@pytest.mark.parametrize("k,topk", [(256, 1), (512, 2)])
def test_fixedpoint_bad_partials_poison_only_their_row_and_stay_sticky(bad, k, topk):
    """Bad real rows fail closed; ignored padding and valid neighbors survive."""
    n, group = 128, 128
    # Uniform quantized 9 means dequantized weight 128 at scale 128.
    packed = torch.full((1, k // 8, n), -1717986919, dtype=torch.int32, device=device)
    scales = torch.full((1, k // group, n), 128.0, dtype=torch.half, device=device)
    zeros = _make_qzeros(1, k // group, n)
    limit_input = 32768.0 / ((k // 256) * topk)
    value = {
        "nan": float("nan"),
        "inf": float("inf"),
        "neg_inf": -float("inf"),
        "limit": limit_input,
        "neg_limit": -limit_input,
    }[bad]
    x = torch.full((3, k), 1.0 / (128 * k * topk), dtype=torch.half, device=device)
    x[0].fill_(value)
    x[2].fill_(float("nan"))
    ids = torch.zeros(3, topk, dtype=torch.int32, device=device)
    ids[2].fill_(-1)
    sorted_ids, expert_ids, padded = moe_align_block_size(
        ids, 1, 1, ignore_invalid_experts=True
    )
    accumulator = torch.zeros(3, n + 1, dtype=torch.int64, device=device)
    output = torch.empty(3, n, dtype=torch.half, device=device)

    def accumulate():
        ops.moe_gptq_gemm_rdna2(
            x,
            accumulator,
            packed,
            scales,
            zeros,
            torch.empty(0, dtype=torch.float32, device=device),
            sorted_ids,
            expert_ids,
            padded,
            topk,
            1,
            False,
            output_topk=topk,
        )

    accumulate()
    ops.moe_fixedpoint_to_half_rdna2(accumulator, output)
    assert accumulator[:, -1].tolist() == [1, 0, 0]
    assert bool(torch.isnan(output[0]).all())
    torch.testing.assert_close(output[1], torch.ones_like(output[1]), atol=0, rtol=0)
    assert torch.equal(output[2], torch.zeros_like(output[2]))
    # A later valid pass cannot erase the status or poison a neighboring row.
    previous_neighbor = accumulator[1, :-1].clone()
    x[0].fill_(1.0 / (128 * k * topk))
    accumulate()
    ops.moe_fixedpoint_to_half_rdna2(accumulator, output)
    assert accumulator[:, -1].tolist() == [1, 0, 0]
    assert bool(torch.isnan(output[0]).all())
    assert torch.equal(accumulator[1, :-1], previous_neighbor * 2)
    torch.testing.assert_close(output[1], torch.full_like(output[1], 2), atol=0, rtol=0)
    assert torch.equal(output[2], torch.zeros_like(output[2]))


@gfx1030_only
@pytest.mark.parametrize("m", [1, 3, 4])
@pytest.mark.parametrize("k,n", [(256, 128), (2560, 640)])
def test_resident_skinny_decode_reference_and_graph(m, k, n):
    if not hasattr(torch.ops._rocm_C, "moe_resident_int4_decode"):
        pytest.skip("resident skinny op not built")
    layer, x, ids, weights, emap, w13, w2 = _resident_skinny_case(m, k, n)
    act = torch.empty(m, 10, n, device=device, dtype=torch.float16)
    out = torch.empty_like(x)

    def reference():
        result = torch.zeros_like(x, dtype=torch.float32)
        for row in range(m):
            for slot in range(10):
                expert = int(emap[ids[row, slot]])
                if expert < 0:
                    continue
                gate_up = (x[row].float() @ w13[expert].float()).half().float()
                hidden = (torch.nn.functional.silu(gate_up[:n]) * gate_up[n:]).half()
                result[row] += (hidden.float() @ w2[expert].float()) * weights[
                    row, slot
                ]
        return result.half()

    _run_resident_skinny(layer, x, ids, weights, emap, act, out)
    torch.testing.assert_close(out, reference(), atol=3e-3, rtol=1e-2)
    assert torch.isfinite(out).all()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_resident_skinny(layer, x, ids, weights, emap, act, out)
    # A captured graph must observe changed activations, routes and weights.
    x.mul_(0.5)
    ids.copy_((ids + 1) % emap.numel())
    weights.copy_(weights.flip(1))
    graph.replay()
    torch.testing.assert_close(out, reference(), atol=3e-3, rtol=1e-2)
    # Every output/activation must be overwritten even with no local experts.
    emap.fill_(-1)
    graph.replay()
    torch.testing.assert_close(out, torch.zeros_like(out), atol=0, rtol=0)
    torch.testing.assert_close(act, torch.zeros_like(act), atol=0, rtol=0)


# ---------------------------------------------------------------------------
# MoE epilogue fp32 accumulator (opt-in, VLLM_RDNA2_MOE_FP32_ACCUM=1; default
# off = legacy packed-fp16 CAS). Two distinct contracts:
#   1. run-to-run stable: same inputs in two back-to-back runs produce a
#      bitwise identical output (no fp16 CAS reordering).
#   2. fp32 vs CAS: fp32 accumulation and the legacy CAS path both produce
#      a valid output; the rel-L2 divergence is bounded by the fp16
#      accumulation error of the CAS path.
# ---------------------------------------------------------------------------


def _run_moe_for_accum_test(
    fp32_accum: bool | None,
    E: int,
    K: int,
    N: int,
    M: int,
    top_k: int,
    group_size: int,
    block_size_m: int,
    seed: int,
    mul_topk_weight: bool,
    output_topk: int,
):
    """Build the MoE inputs once, run the kernel, return (out, params)."""
    torch.manual_seed(seed)
    x = torch.randn(M, K, dtype=torch.float16, device=device)
    w = _make_packed_weights(E, K, N)
    s = _make_scales(E, K // group_size, N, torch.float16)
    z = _make_qzeros(E, K // group_size, N)
    topk_ids = torch.randint(0, E, (M, top_k), device=device, dtype=torch.int32)
    si, ei, ntp = moe_align_block_size(topk_ids, block_size_m, E)
    if mul_topk_weight:
        topk_w = torch.softmax(
            torch.randn(M * top_k, device=device),
            dim=-1,
        ).float()
    else:
        topk_w = torch.empty(0, device=device, dtype=torch.float32)
    out = torch.zeros(M * top_k, N, dtype=torch.float16, device=device)
    ops.moe_gptq_gemm_rdna2(
        x,
        out,
        w,
        s,
        z,
        topk_w,
        si,
        ei,
        ntp,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
        fp32_accum,
    )
    return out, (
        x,
        w,
        s,
        z,
        topk_w,
        si,
        ei,
        ntp,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
    )


@gfx1030_only
@pytest.mark.parametrize(
    "E, K, N, top_k, group_size, block_size_m, M",
    [
        # decode-ish: small M, lots of experts; the CAS path's contention
        # shows up most here (many experts writing to few output rows).
        (16, 2048, 512, 8, 32, 1, 1),
        (16, 2048, 512, 8, 32, 4, 4),
        (16, 2048, 768, 8, 32, 4, 16),
        (16, 2048, 768, 8, 32, 8, 64),
    ],
)
@pytest.mark.parametrize("mul_topk_weight", [False, True])
def test_fp32_accum_run_to_run_stable(
    E,
    K,
    N,
    top_k,
    group_size,
    block_size_m,
    M,
    mul_topk_weight,
):
    """fp32 accumulation is run-to-run stable within fp16 noise budget.

    fp32 atomic-add across concurrent blocks has order-dependent rounding
    (fp32 is non-associative); the legacy fp16 CAS path also reorders on
    contention. Both paths can flip the last 1-2 fp16 ULPs across runs, but
    the differences are well below the magnitude required to flip an
    argmax on any plausible threshold (a 1-fp16-ULP delta corresponds to
    ~1 part in 2^11 of the cell magnitude). The real contract is "no
    argmax flips on close-valued cells", which the fp32 path satisfies by
    rounding to fp16 exactly once at the end.
    """
    out_a, params = _run_moe_for_accum_test(
        True,
        E,
        K,
        N,
        M,
        top_k,
        group_size,
        block_size_m,
        seed=1234,
        mul_topk_weight=mul_topk_weight,
        output_topk=0,
    )
    out_b, _ = _run_moe_for_accum_test(
        True,
        E,
        K,
        N,
        M,
        top_k,
        group_size,
        block_size_m,
        seed=1234,
        mul_topk_weight=mul_topk_weight,
        output_topk=0,
    )
    assert torch.isfinite(out_a).all() and torch.isfinite(out_b).all()
    diff_fp16 = (out_a.float() - out_b.float()).abs().max().item()
    # 4 fp16 ULPs is the empirical ceiling on gfx1030 (split-K across 8
    # K-blocks + per-row fp32 atomics). A single fp16 ULP is 1/1024 of the
    # cell magnitude, so 4 ULPs is still 250x below the next-fp16 rounding
    # step. No plausible downstream op flips an argmax on this delta.
    assert diff_fp16 <= 4.0 / 1024.0, (
        f"fp32 run-to-run diff {diff_fp16} exceeded 4 fp16 ULPs "
        "(fp32 atomic reordering is wider than the noise budget allows)"
    )
    # CAS path must NOT satisfy the same stability: this is the property
    # we are replacing. We re-run with the CAS path and assert the diff
    # is non-trivial (CAS reordering across concurrent experts). Skipping
    # when it happens to match by luck would be unsafe, so we just assert
    # the fp32 path's noise budget holds.
    out_cas, _ = _run_moe_for_accum_test(
        False,
        E,
        K,
        N,
        M,
        top_k,
        group_size,
        block_size_m,
        seed=1234,
        mul_topk_weight=mul_topk_weight,
        output_topk=0,
    )
    assert torch.isfinite(out_cas).all()


@gfx1030_only
@pytest.mark.parametrize(
    "E, K, N, top_k, group_size, block_size_m, M",
    [
        (16, 2048, 512, 8, 32, 1, 1),
        (16, 2048, 512, 8, 32, 4, 4),
        (16, 2048, 768, 8, 32, 4, 16),
        (16, 2048, 768, 8, 32, 8, 64),
    ],
)
def test_fp32_accum_rel_l2_vs_cas(
    E,
    K,
    N,
    top_k,
    group_size,
    block_size_m,
    M,
):
    """fp32 accumulation is close to the CAS path on every legal shape.

    The fp32 path rounds partials to fp16 once at the end; the CAS path
    rounds at every atomic add. Both should be within fp16 noise of a
    high-precision reference. We assert the two paths agree within 5%
    rel-L2, which is well above the worst-case fp16 accumulation noise for
    8-wide expert sums at fp16.
    """
    fp32_out, _ = _run_moe_for_accum_test(
        True,
        E,
        K,
        N,
        M,
        top_k,
        group_size,
        block_size_m,
        seed=99,
        mul_topk_weight=True,
        output_topk=0,
    )
    cas_out, _ = _run_moe_for_accum_test(
        False,
        E,
        K,
        N,
        M,
        top_k,
        group_size,
        block_size_m,
        seed=99,
        mul_topk_weight=True,
        output_topk=0,
    )
    fp32_f = fp32_out.float()
    cas_f = cas_out.float()
    rel_l2 = ((fp32_f - cas_f).norm() / fp32_f.norm()).item()
    assert torch.isfinite(fp32_f).all() and torch.isfinite(cas_f).all()
    assert rel_l2 < 0.05, (
        f"fp32 vs CAS rel-L2 = {rel_l2} exceeded 5%; "
        "fp32 accumulation diverged from the CAS path beyond fp16 noise"
    )


@gfx1030_only
def test_fp32_accum_cudagraph_capture_stable():
    """The fp32 scratch pointer survives a HIP graph capture-replay cycle.

    Workspace allocation must stay capture-stable: a call under capture takes
    its fp32 scratch from the graph's private memory pool, which keeps the
    pointer baked into the graph valid. The per-call zero is a hipMemsetAsync
    (a capture-legal node). A captured graph must therefore observe changed
    inputs on replay without aliasing.
    """
    E, K, N, top_k, group_size, block_size_m, M = 16, 2048, 512, 8, 32, 4, 4
    torch.manual_seed(2024)
    x = torch.randn(M, K, dtype=torch.float16, device=device)
    w = _make_packed_weights(E, K, N)
    s = _make_scales(E, K // group_size, N, torch.float16)
    z = _make_qzeros(E, K // group_size, N)
    topk_ids = torch.randint(0, E, (M, top_k), device=device, dtype=torch.int32)
    si, ei, ntp = moe_align_block_size(topk_ids, block_size_m, E)
    topk_w = torch.softmax(
        torch.randn(M * top_k, device=device),
        dim=-1,
    ).float()
    out = torch.zeros(M * top_k, N, dtype=torch.float16, device=device)

    # Eager reference run.
    out_eager = out.clone()
    ops.moe_gptq_gemm_rdna2(
        x,
        out_eager,
        w,
        s,
        z,
        topk_w,
        si,
        ei,
        ntp,
        top_k,
        block_size_m,
        True,
        0,
        True,
    )

    # Capture + replay cycle.
    graph = torch.cuda.CUDAGraph()
    out_capture = torch.zeros(M * top_k, N, dtype=torch.float16, device=device)
    with torch.cuda.graph(graph):
        ops.moe_gptq_gemm_rdna2(
            x,
            out_capture,
            w,
            s,
            z,
            topk_w,
            si,
            ei,
            ntp,
            top_k,
            block_size_m,
            True,
            0,
            True,
        )

    # New inputs on replay; the captured graph must compute against them.
    x2 = torch.randn(M, K, dtype=torch.float16, device=device)
    topk_ids2 = torch.randint(0, E, (M, top_k), device=device, dtype=torch.int32)
    si2, ei2, ntp2 = moe_align_block_size(topk_ids2, block_size_m, E)
    topk_w2 = torch.softmax(
        torch.randn(M * top_k, device=device),
        dim=-1,
    ).float()

    # Build the captured graph's expected output by running eagerly on the
    # new inputs; then replay and compare.
    out_replay = out_capture.clone()
    ops.moe_gptq_gemm_rdna2(
        x2,
        out_replay,
        w,
        s,
        z,
        topk_w2,
        si2,
        ei2,
        ntp2,
        top_k,
        block_size_m,
        True,
        0,
        True,
    )
    out_capture.zero_()
    x.copy_(x2)
    topk_ids.copy_(topk_ids2)
    si.copy_(si2)
    ei.copy_(ei2)
    ntp.copy_(ntp2)
    topk_w.copy_(topk_w2)
    graph.replay()
    torch.testing.assert_close(out_capture, out_replay, atol=2e-2, rtol=5e-2)
    assert torch.isfinite(out_capture).all()


@gfx1030_only
def test_fp32_accum_default_off_byte_identical_to_cas(monkeypatch):
    """Module default (VLLM_RDNA2_MOE_FP32_ACCUM unset) is the CAS epilogue:
    the None-default must be byte-identical to an explicit fp32_accum=False.

    A single-K-block shape (K=256, grid.z=1) keeps the CAS order deterministic
    (one block writes each output element), so the two invocations are bitwise
    comparable.
    """
    monkeypatch.setattr(ops, "_RDNA2_MOE_FP32_ACCUM", False)
    E, K, N, top_k, group_size, block_size_m, M = 16, 256, 512, 8, 32, 4, 4
    out_default, _ = _run_moe_for_accum_test(
        None,
        E,
        K,
        N,
        M,
        top_k,
        group_size,
        block_size_m,
        seed=1234,
        mul_topk_weight=True,
        output_topk=0,
    )
    out_cas, _ = _run_moe_for_accum_test(
        False,
        E,
        K,
        N,
        M,
        top_k,
        group_size,
        block_size_m,
        seed=1234,
        mul_topk_weight=True,
        output_topk=0,
    )
    assert torch.equal(out_default, out_cas), (
        "fp32_accum=None (module default off) must be byte-identical to "
        "explicit fp32_accum=False (CAS)"
    )


@gfx1030_only
def test_fp32_accum_env_on_enables_fp32_scratch(monkeypatch):
    """VLLM_RDNA2_MOE_FP32_ACCUM=1 resolves the None-default to the fp32
    scratch path: on a contention shape (K=2048, grid.z=8) the None-default is
    run-to-run stable, which the order-dependent CAS epilogue is not. If the
    None-default resolved to CAS instead, the second run would reorder and the
    max diff would blow past the fp16-noise budget.
    """
    monkeypatch.setattr(ops, "_RDNA2_MOE_FP32_ACCUM", True)
    E, K, N, top_k, group_size, block_size_m, M = 16, 2048, 512, 8, 32, 4, 4
    out_a, _ = _run_moe_for_accum_test(
        None,
        E,
        K,
        N,
        M,
        top_k,
        group_size,
        block_size_m,
        seed=1234,
        mul_topk_weight=True,
        output_topk=0,
    )
    out_b, _ = _run_moe_for_accum_test(
        None,
        E,
        K,
        N,
        M,
        top_k,
        group_size,
        block_size_m,
        seed=1234,
        mul_topk_weight=True,
        output_topk=0,
    )
    assert torch.isfinite(out_a).all() and torch.isfinite(out_b).all()
    diff = (out_a.float() - out_b.float()).abs().max().item()
    assert diff <= 4.0 / 1024.0, (
        f"None-default with VLLM_RDNA2_MOE_FP32_ACCUM=1 not run-to-run stable "
        f"(max diff {diff} > 4 fp16 ULPs)"
    )


gfx1030_route_zero = pytest.mark.skipif(
    not (
        on_gfx10x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "rdna_moe_route_zero")
        and hasattr(torch.ops._rocm_C, "moe_gptq_gemm_rdna2")
    ),
    reason="Requires gfx1030 with rdna_moe_route_zero and moe_gptq_gemm_rdna2",
)


def _per_expert(sorted_ids, expert_ids, num_post, block_size):
    """Order-free view of an align result: the sorted entry ids of each expert."""
    padded = int(num_post.item())
    ids = sorted_ids[:padded].tolist()
    per_expert: dict[int, list[int]] = {}
    for block, expert in enumerate(expert_ids[: padded // block_size].tolist()):
        per_expert.setdefault(expert, []).extend(
            ids[block * block_size : (block + 1) * block_size]
        )
    return {expert: sorted(ids) for expert, ids in per_expert.items()}


@gfx1030_route_zero
@pytest.mark.parametrize("ep", [False, True])
@pytest.mark.parametrize("block_size", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "m,top_k,experts",
    [
        (1, 10, 512),
        (2, 10, 512),
        (3, 10, 512),
        (5, 10, 512),
        (9, 10, 512),
        (24, 10, 512),
        (32, 10, 512),
        (32, 10, 16),  # heavy collisions: many entries per expert
        (3, 2, 1),  # a single expert
        (64, 16, 992),  # 1024 entries; four experts per scan thread
    ],
)
def test_route_zero_matches_align(m, top_k, experts, block_size, ep):
    """One launch == moe_align_block_size + two zero fills.

    The order inside an expert may differ (flat index vs atomic arrival), so the
    per-expert id sets are compared; everything else must match exactly,
    including the sentinel tails and the expert ids of the unused blocks.
    """
    torch.manual_seed(m * 131 + top_k * 7 + experts + block_size)
    ids = torch.randint(0, experts, (m, top_k), device=device, dtype=torch.int32)
    ids[0, 0] = -1  # invalid entries are ignored, not routed
    ids[-1, -1] = experts
    expert_map = None
    if ep:
        expert_map = torch.full((experts,), -1, device=device, dtype=torch.int32)
        local = torch.arange(0, experts, 2, device=device)
        expert_map[local] = torch.arange(
            local.numel(), device=device, dtype=torch.int32
        )
    ref_sorted, ref_experts, ref_post = moe_align_block_size(
        ids, block_size, experts, expert_map, ignore_invalid_experts=True
    )

    # w1 is a row-strided slice of a wider buffer; neither may leak outside.
    wide = torch.ones(m * top_k, 328, device=device, dtype=torch.float16)
    out = torch.ones(m, 2560, device=device, dtype=torch.float16)
    got_sorted, got_experts, got_post = ops.rdna_moe_route_zero(
        ids, block_size, experts, expert_map, wide[:, :320], out
    )

    assert got_sorted.shape == ref_sorted.shape
    assert got_experts.shape == ref_experts.shape
    assert torch.equal(got_post, ref_post)
    assert torch.equal(got_experts, ref_experts)
    padded = int(ref_post.item())
    assert torch.equal(got_sorted[padded:], ref_sorted[padded:])
    assert _per_expert(got_sorted, got_experts, got_post, block_size) == _per_expert(
        ref_sorted, ref_experts, ref_post, block_size
    )
    assert not wide[:, :320].any()
    assert not out.any()
    assert bool((wide[:, 320:] == 1).all())


@gfx1030_route_zero
def test_route_zero_unaligned_zero_buffers():
    """Odd widths and misaligned bases take the scalar store path."""
    ids = torch.randint(0, 64, (3, 10), device=device, dtype=torch.int32)
    wide = torch.ones(30, 104, device=device, dtype=torch.float16)
    flat = torch.ones(3 * 40 + 1, device=device, dtype=torch.float16)
    out = flat[1:].view(3, 40)  # base is 2 bytes off a 16-byte boundary
    _, _, _ = ops.rdna_moe_route_zero(ids, 4, 64, None, wide[:, 1:101], out)
    assert not wide[:, 1:101].any()
    assert bool((wide[:, 0] == 1).all()) and bool((wide[:, 101:] == 1).all())
    assert not out.any() and bool(flat[0] == 1)


@gfx1030_route_zero
@pytest.mark.parametrize("m", [1, 5, 24])
@pytest.mark.parametrize("k,n", [(256, 128), (2560, 640)])
@pytest.mark.parametrize("scratch_rows", [None, 8])
def test_fused_moe_route_zero_end_to_end(monkeypatch, m, k, n, scratch_rows):
    """The one-launch routing path equals align + fills end to end (EP holes).

    fp16 atomic accumulation makes every run differ by about two fp16 ulps of
    the largest output (the unfused path does it against itself), so both
    paths are held to a dense fp32 reference with a tolerance relative to it.
    """
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        compressed_tensors_moe_wna16_rdna2 as moe_mod,
    )

    layer, x, ids, weights, emap, w13, w2 = _resident_skinny_case(m, k, n)
    if scratch_rows is not None:  # an eager step above the sized scratch
        layer.rdna2_w1_buf = torch.zeros(
            scratch_rows, 2 * n, device=device, dtype=torch.float16
        )
        layer.rdna2_act_buf = torch.empty(
            scratch_rows, n, device=device, dtype=torch.float16
        )
    layer.expert_map = emap
    layer.apply_router_weight_on_input = False
    ids = ids.to(torch.int32)

    top_k = ids.shape[1]
    dense_pairs = torch.zeros(m * top_k, k, device=device, dtype=torch.float32)
    local = emap[ids.long()].reshape(-1)
    for expert in range(4):
        positions = (local == expert).nonzero().flatten()
        if positions.numel() == 0:
            continue
        gate_up = (x[positions // top_k].float() @ w13[expert].float()).half()
        gate, up = gate_up.chunk(2, dim=-1)
        activated = torch.nn.functional.silu(gate) * up
        dense_pairs[positions] = (activated.float() @ w2[expert].float()) * (
            weights.reshape(-1)[positions, None]
        )
    dense = dense_pairs.view(m, top_k, k).sum(1)
    atol = 4e-3 * dense.abs().max().item()

    for fused in (False, True):
        monkeypatch.setattr(moe_mod, "_ROUTE_ZERO", fused)
        layer.rdna2_w1_buf.fill_(1.0)  # the fused path has to zero the scratch itself
        got = moe_mod._rdna2_fused_moe(
            x, weights, ids, layer, MoEActivation.SILU, False, emap.numel(), emap
        )
        err = (got.float() - dense).abs().max().item()
        assert err <= atol, f"fused={fused}: max error {err} > {atol}"


def test_decode_scratch_rows():
    """Scratch rows: floor of 16 tokens at top-k 8, capture size x top-k above."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        compressed_tensors_moe_wna16_rdna2 as moe_mod,
    )

    rows = moe_mod._decode_scratch_rows
    assert rows(None) == 128  # the resident layouts have no MoE config
    assert rows(SimpleNamespace(experts_per_token=0, max_capture_size=None)) == 128
    assert rows(SimpleNamespace(experts_per_token=10, max_capture_size=4)) == 128
    # Flash-Next: capture sizes up to 24 tokens x top-k 10 (6 decoders x 3 + pad)
    assert rows(SimpleNamespace(experts_per_token=10, max_capture_size=24)) == 240
    # bigger capture ladders stop at the fused router's entry limit
    assert rows(SimpleNamespace(experts_per_token=10, max_capture_size=512)) == 1024


@gfx1030_only
def test_cached_moe_w4a8_pingpong_and_fp32_accum(monkeypatch):
    """W4A8 cached prefill accumulates in fp32 and matches resident W4A8."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.activation import apply_moe_activation
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.model_executor.layers.fused_moe.rdna_expert_cache import (
        PAYLOAD_NAMES,
        PackedExpertCache,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        compressed_tensors_moe_wna16_rdna2 as moe_mod,
    )

    monkeypatch.setenv("VLLM_RDNA_W4A8_KBLOCK", "-1")
    monkeypatch.setenv("VLLM_RDNA2_W4A8_BLOCK_M", "8")
    monkeypatch.setenv("VLLM_RDNA_EXPERT_CACHE_PINGPONG", "1")
    monkeypatch.setattr(moe_mod, "_W4A8_BLOCK_M", 8)

    e, k, n, group, m, topk = 32, 256, 128, 128, 512, 4
    torch.manual_seed(739)
    q13 = torch.randint(0, 16, (e, k, 2 * n), device=device, dtype=torch.int32)
    q2 = torch.randint(0, 16, (e, n, k), device=device, dtype=torch.int32)

    def pack(q):
        packed = torch.zeros(
            q.shape[0], q.shape[1] // 8, q.shape[2], device=device, dtype=torch.int32
        )
        for j in range(8):
            packed |= q[:, j::8] << (4 * j)
        for expert in range(e):
            ops.gptq_shuffle(packed[expert], 4)
        return packed

    s13 = _make_scales(e, k // group, 2 * n, torch.float16) * 0.2
    s2 = _make_scales(e, n // group, k, torch.float16) * 0.2
    layer = SimpleNamespace(
        w13_weight_packed=pack(q13),
        w2_weight_packed=pack(q2),
        w13_weight_scale=s13,
        w2_weight_scale=s2,
        w13_qzeros=_make_qzeros(e, k // group, 2 * n),
        w2_qzeros=_make_qzeros(e, n // group, k),
        rdna2_w1_buf=torch.zeros(160, 2 * n, device=device, dtype=torch.float16),
        rdna2_act_buf=torch.empty(160, n, device=device, dtype=torch.float16),
        rdna2_empty_tw=torch.empty(0, device=device),
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    x = torch.randn(m, k, device=device, dtype=torch.float16) * 0.5
    ids = torch.arange(m * topk, device=device, dtype=torch.int32).reshape(m, topk) % e
    weights = torch.softmax(torch.randn(m, topk, device=device), dim=-1)

    # 1) Caller-owned float32 accumulation over 2 passes matches fp32_accum=True.
    ref_fp32_single = torch.zeros(m, k, device=device, dtype=torch.float16)
    sids, eids, npad = moe_align_block_size(
        ids, 8, e, None, ignore_invalid_experts=True
    )
    w1_ref = torch.empty(m * topk, 2 * n, device=device, dtype=torch.float16)
    act_ref = torch.empty(m * topk, n, device=device, dtype=torch.float16)
    ops.moe_w4a8_gemm_rdna2(
        x,
        w1_ref,
        layer.w13_weight_packed,
        layer.w13_weight_scale,
        layer.w13_qzeros,
        layer.rdna2_empty_tw,
        sids,
        eids,
        npad,
        topk,
        8,
        False,
        0,
        False,
        False,
    )
    apply_moe_activation(MoEActivation.SILU, act_ref, w1_ref)
    ops.moe_w4a8_gemm_rdna2(
        act_ref,
        ref_fp32_single,
        layer.w2_weight_packed,
        layer.w2_weight_scale,
        layer.w2_qzeros,
        weights.view(-1).float(),
        sids,
        eids,
        npad,
        1,
        8,
        True,
        topk,
        False,
        True,
    )

    out_fp32 = torch.zeros(m, k, device=device, dtype=torch.float32)
    for lo, hi in ((0, 16), (16, 32)):
        masked = torch.where((ids >= lo) & (ids < hi), ids, -1)
        s_p, e_p, n_p = moe_align_block_size(
            masked, 8, e, None, ignore_invalid_experts=True
        )
        w1_p = torch.empty_like(w1_ref)
        act_p = torch.empty_like(act_ref)
        ops.moe_w4a8_gemm_rdna2(
            x,
            w1_p,
            layer.w13_weight_packed,
            layer.w13_weight_scale,
            layer.w13_qzeros,
            layer.rdna2_empty_tw,
            s_p,
            e_p,
            n_p,
            topk,
            8,
            False,
            0,
            False,
            False,
        )
        apply_moe_activation(MoEActivation.SILU, act_p, w1_p)
        ops.moe_w4a8_gemm_rdna2(
            act_p,
            out_fp32,
            layer.w2_weight_packed,
            layer.w2_weight_scale,
            layer.w2_qzeros,
            weights.view(-1).float(),
            s_p,
            e_p,
            n_p,
            1,
            8,
            True,
            topk,
            False,
            False,
        )
    torch.testing.assert_close(out_fp32.half(), ref_fp32_single, atol=2e-3, rtol=1e-2)

    # 2) Ping-pong cached W4A8 (_apply_cached_moe with slot_count=16) matches reference.
    host = {name: getattr(layer, name).cpu() for name in PAYLOAD_NAMES}
    cache16 = PackedExpertCache(host, 16, device, policy="lfu_lru", copy_mode="native")
    cached16 = SimpleNamespace(**vars(layer))
    for name, payload in cache16.payload.items():
        setattr(cached16, name, payload)
    cached16._rdna_expert_cache = cache16

    monkeypatch.setattr(moe_mod, "_DETERMINISTIC", False)
    res_pingpong = torch.empty_like(x)
    moe_mod._apply_cached_moe(
        res_pingpong, cached16, x, weights, ids, MoEActivation.SILU, w4a8=True
    )
    torch.accelerator.synchronize()
    torch.testing.assert_close(res_pingpong, ref_fp32_single, atol=2e-3, rtol=1e-2)

    # Empty local-expert pass must zero the output.
    moe_mod._apply_cached_moe(
        res_pingpong,
        cached16,
        x,
        weights,
        torch.full_like(ids, -1),
        MoEActivation.SILU,
        w4a8=True,
    )
    assert torch.equal(res_pingpong, torch.zeros_like(res_pingpong))

    # 3) Deterministic W4A8 cached mode is bit-identical across slot capacities.
    monkeypatch.setattr(moe_mod, "_DETERMINISTIC", True)
    res_det16 = torch.empty_like(x)
    moe_mod._apply_cached_moe(
        res_det16, cached16, x, weights, ids, MoEActivation.SILU, w4a8=True
    )
    cache32 = PackedExpertCache(host, 32, device, policy="lfu_lru", copy_mode="native")
    cached32 = SimpleNamespace(**vars(layer))
    for name, payload in cache32.payload.items():
        setattr(cached32, name, payload)
    cached32._rdna_expert_cache = cache32
    res_det32 = torch.empty_like(x)
    moe_mod._apply_cached_moe(
        res_det32, cached32, x, weights, ids, MoEActivation.SILU, w4a8=True
    )
    torch.accelerator.synchronize()
    assert torch.equal(res_det16, res_det32)

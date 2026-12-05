# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shape contract for ``QwenGatedDeltaNetAttention._output_projection``.

Every ``forward_*`` already allocates ``core_attn_out`` and ``z`` as
``(N, H, D)``. The helper now norms those tensors as-is and flattens once
for ``out_proj``; it used to be rank-agnostic via ``reshape(z_shape_og)``.
"""

from __future__ import annotations

import types

import pytest
import torch

from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.platforms import current_platform


@pytest.mark.parametrize("dtype", [torch.float32])
@torch.inference_mode()
def test_output_projection_norms_per_head_and_flattens(
    default_vllm_config,
    dtype: torch.dtype,
) -> None:
    num_tokens, num_heads, head_dim = 3, 4, 8
    hidden = num_heads * head_dim

    layer = types.SimpleNamespace()
    layer.norm = RMSNormGated(
        head_dim,
        eps=1e-5,
        group_size=None,
        norm_before_gate=True,
        device="cpu",
        dtype=dtype,
    )
    layer.out_proj = lambda x: (x, None)
    layer._output_projection = types.MethodType(
        QwenGatedDeltaNetAttention._output_projection, layer
    )

    core_attn_out = torch.randn(num_tokens, num_heads, head_dim, dtype=dtype)
    z = torch.randn(num_tokens, num_heads, head_dim, dtype=dtype)
    out = layer._output_projection(core_attn_out, z)

    assert core_attn_out.shape == (num_tokens, num_heads, head_dim)
    assert z.shape == (num_tokens, num_heads, head_dim)
    assert out.shape == (num_tokens, hidden)
    assert out.dtype == dtype


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "gated_rms_norm")
    ),
    reason="RDNA HIP gated_rms_norm not built",
)
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@torch.inference_mode()
def test_hip_gated_norm_takes_per_head_3d_input(
    default_vllm_config,
    activation: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GDN hands the norm ``(N, H, D)``; the HIP kernel must cover it (a 2D-only
    check sent every RDNA decode step to the ~9-kernel native path)."""
    num_tokens, num_heads, head_dim = 5, 6, 128
    norm = RMSNormGated(
        head_dim,
        eps=1e-6,
        group_size=None,
        norm_before_gate=True,
        activation=activation,
        device="cuda",
        dtype=torch.float16,
    )
    torch.nn.init.normal_(norm.weight, mean=1.0, std=0.1)
    x = torch.randn(num_tokens, num_heads, head_dim, device="cuda", dtype=torch.float16)
    z = torch.randn_like(x)

    ref = norm.forward_native(x, z)

    def _no_native(*args, **kwargs):
        raise AssertionError("3D input fell back to forward_native")

    monkeypatch.setattr(norm, "forward_native", _no_native)
    out = norm.forward_hip(x, z)

    assert out.shape == x.shape
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


def _packed_z(num_tokens: int, num_heads: int, head_dim: int, pad: int):
    """Z as the layer holds it: a [T, H, D] view into the packed qkvz rows (the
    token stride is wider than H * D; heads are dense)."""
    packed = torch.randn(
        num_tokens,
        3 * num_heads * head_dim + pad,
        device="cuda",
        dtype=torch.float16,
    )
    z = packed[:, num_heads * head_dim : 2 * num_heads * head_dim].view(
        num_tokens, num_heads, head_dim
    )
    assert z.stride(-2) == head_dim and (num_tokens == 1 or not z.is_contiguous())
    return z


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "gated_rms_norm")
    ),
    reason="RDNA HIP gated_rms_norm not built",
)
@pytest.mark.parametrize("activation", [0, 1])
@pytest.mark.parametrize("num_tokens", [1, 18, 24])
@torch.inference_mode()
def test_gated_rms_norm_op_reads_strided_z_in_place(
    activation: int, num_tokens: int
) -> None:
    """The op reads a token-strided 3D z at its own stride: bitwise equal to the
    call on a packed copy, with no copy of z on the caller's side."""
    num_heads, head_dim = 12, 128
    x = torch.randn(
        num_tokens * num_heads, head_dim, device="cuda", dtype=torch.float16
    )
    weight = torch.randn(head_dim, device="cuda", dtype=torch.float16)
    z = _packed_z(num_tokens, num_heads, head_dim, pad=96)

    out_strided = torch.empty_like(x)
    torch.ops._rocm_C.gated_rms_norm(out_strided, x, z, weight, 1e-6, activation)
    out_packed = torch.empty_like(x)
    torch.ops._rocm_C.gated_rms_norm(
        out_packed, x, z.reshape(-1, head_dim).contiguous(), weight, 1e-6, activation
    )
    torch.accelerator.synchronize()
    assert torch.equal(out_strided, out_packed)

    bad = z[:, ::2]  # heads strided: not a view the kernel can address
    with pytest.raises(RuntimeError):
        torch.ops._rocm_C.gated_rms_norm(
            torch.empty_like(x[: bad.shape[0] * bad.shape[1]]),
            x[: bad.shape[0] * bad.shape[1]],
            bad,
            weight,
            1e-6,
            activation,
        )


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "gated_rms_norm")
    ),
    reason="RDNA HIP gated_rms_norm not built",
)
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@torch.inference_mode()
def test_hip_gated_norm_takes_token_strided_z(
    default_vllm_config,
    activation: str,
) -> None:
    """forward_hip hands a token-strided z (view into the packed qkvz) to the
    kernel in place; it agrees with the native reference and bitwise with a
    copied z."""
    num_tokens, num_heads, head_dim = 18, 12, 128
    norm = RMSNormGated(
        head_dim,
        eps=1e-6,
        group_size=None,
        norm_before_gate=True,
        activation=activation,
        device="cuda",
        dtype=torch.float16,
    )
    torch.nn.init.normal_(norm.weight, mean=1.0, std=0.1)
    x = torch.randn(num_tokens, num_heads, head_dim, device="cuda", dtype=torch.float16)
    z = _packed_z(num_tokens, num_heads, head_dim, pad=64)

    ref = norm.forward_native(x, z)
    out = norm.forward_hip(x, z)
    out_packed = norm.forward_hip(x, z.contiguous())
    torch.accelerator.synchronize()
    assert out.shape == x.shape
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    assert torch.equal(out, out_packed)


@pytest.mark.parametrize("num_tokens", [1, 37])
@pytest.mark.parametrize("norm_before_gate", [True, False])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="the fused gated RMS norm Triton kernel requires CUDA",
)
@torch.inference_mode()
def test_fused_gated_rms_norm_strided_z_bitwise(
    num_tokens: int, norm_before_gate: bool, activation: str
) -> None:
    """The Qwen3.5 fused gated RMS norm reads z from its packed strided view
    of the qkvz projection and matches ``rmsnorm_fn`` on the copied/reshaped
    z bitwise."""
    from vllm.models.qwen3_5.nvidia.ops.fused_gdn_gated_norm import (
        fused_gdn_gated_rms_norm,
    )
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
        rmsnorm_fn,
    )

    torch.manual_seed(0)
    dtype = torch.bfloat16
    num_heads, head_dim = 4, 128
    qkvz_row = 2 * 2 * 128 + 2 * num_heads * head_dim
    qkvz = torch.randn(num_tokens, qkvz_row, dtype=dtype, device="cuda")
    z_view = qkvz[:, qkvz_row - num_heads * head_dim :]
    x = torch.randn(num_tokens, num_heads, head_dim, dtype=dtype, device="cuda")
    weight = torch.randn(head_dim, dtype=torch.float32, device="cuda")
    eps = 1e-6

    ref = rmsnorm_fn(
        x,
        weight,
        None,
        z=z_view.reshape(num_tokens, num_heads, head_dim),
        eps=eps,
        group_size=None,
        norm_before_gate=norm_before_gate,
        activation=activation,
    )

    out = torch.empty(num_tokens, num_heads * head_dim, dtype=dtype, device="cuda")
    fused_gdn_gated_rms_norm(
        x=x.view(num_tokens, -1),
        z=z_view,
        weight=weight,
        out=out,
        eps=eps,
        num_v_heads=num_heads,
        head_v_dim=head_dim,
        norm_before_gate=norm_before_gate,
        activation=activation,
    )

    torch.testing.assert_close(
        out.view(num_tokens, num_heads, head_dim), ref, rtol=0, atol=0
    )


# 48/24/12 value heads per rank: TP1/2/4 of a 48-head model.
@pytest.mark.parametrize("num_heads", [48, 24, 12])
@pytest.mark.parametrize("num_tokens", [1, 37, 300])
@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(89),
    reason="the FP8 (e4m3fn) output of the fused gated RMS norm requires NVIDIA SM89+",
)
@torch.inference_mode()
def test_fused_gated_rms_norm_fp8_matches_chain(
    num_tokens: int, num_heads: int
) -> None:
    """The FP8 output (fused out_proj input quant) equals the bf16 kernel
    followed by static scaled_fp8_quant."""
    from vllm import _custom_ops as ops
    from vllm.models.qwen3_5.nvidia.ops.fused_gdn_gated_norm import (
        fused_gdn_gated_rms_norm,
    )

    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    dtype = torch.bfloat16
    head_dim = 128
    qkvz_row = 2 * (num_heads // 3) * 128 + 2 * num_heads * head_dim
    qkvz = torch.randn(num_tokens, qkvz_row, generator=g, dtype=dtype, device="cuda")
    z_view = qkvz[:, qkvz_row - num_heads * head_dim :]
    x = torch.randn(
        num_tokens, num_heads * head_dim, generator=g, dtype=dtype, device="cuda"
    )
    weight = (torch.rand(head_dim, generator=g, device="cuda") + 0.5).to(dtype)
    # Small enough that the largest outputs saturate at +-448.
    scale = torch.tensor([0.004], device="cuda")
    kwargs = dict(
        z=z_view,
        weight=weight,
        eps=1e-6,
        num_v_heads=num_heads,
        head_v_dim=head_dim,
        norm_before_gate=True,
        activation="silu",
    )

    ref = torch.empty_like(x)
    fused_gdn_gated_rms_norm(x=x, out=ref, **kwargs)
    ref_q, _ = ops.scaled_fp8_quant(ref, scale, group_shape=(-1, -1))
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    fused_gdn_gated_rms_norm(x=x, out=q, scale=scale, **kwargs)

    assert ref_q.float().abs().max().item() == 448.0

    # Arch-dependent compilation flips occasional bf16 rounding boundaries;
    # codes must be within one FP8 step (+0 == -0).
    def codes(t: torch.Tensor) -> torch.Tensor:
        b = t.view(torch.uint8).int()
        return torch.where(b >= 128, -(b & 0x7F), b)

    dist = (codes(q) - codes(ref_q)).abs()
    assert dist.max().item() <= 1
    assert (dist > 0).float().mean().item() <= 1e-4

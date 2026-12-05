# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity tests for native gfx1030 HIP Qwen ViT RoPE and varlen attention ops."""

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms.rdna import on_rdna2_hip

pytestmark = pytest.mark.skipif(
    not on_rdna2_hip(),
    reason="gfx1030 HIP ViT kernels only",
)


def _ref_rope_neox_qk(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    qkv_f = qkv.float()
    c = cos.float().unsqueeze(1)
    s = sin.float().unsqueeze(1)
    out = qkv_f.clone()
    for idx in (0, 1):
        x = qkv_f[:, idx]
        x1, x2 = x.chunk(2, dim=-1)
        o1 = x1 * c - x2 * s
        o2 = x2 * c + x1 * s
        out[:, idx] = torch.cat((o1, o2), dim=-1)
    return out.half()


def _ref_varlen_attention(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    S, _, H, D = qkv.shape
    out = torch.zeros((S, H, D), dtype=torch.float32, device=qkv.device)
    cu = cu_seqlens.tolist()
    qkv_f = qkv.float()
    for i in range(len(cu) - 1):
        s0, s1 = cu[i], min(cu[i + 1], S)
        if s1 <= s0:
            continue
        q = qkv_f[s0:s1, 0].transpose(0, 1).unsqueeze(0)
        k = qkv_f[s0:s1, 1].transpose(0, 1).unsqueeze(0)
        v = qkv_f[s0:s1, 2].transpose(0, 1).unsqueeze(0)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale)
        out[s0:s1] = attn.squeeze(0).transpose(0, 1)
    return out.half()


@pytest.mark.parametrize("head_dim", [64, 72])
@pytest.mark.parametrize("num_heads", [4, 16])
@pytest.mark.parametrize("seq_len", [17, 256, 1025])
@pytest.mark.parametrize("cs_dtype", [torch.float16, torch.float32])
def test_qwen_vit_rope_qk_parity(
    head_dim: int,
    num_heads: int,
    seq_len: int,
    cs_dtype: torch.dtype,
) -> None:
    torch.manual_seed(123)
    qkv = (
        torch.randn(
            (seq_len, 3, num_heads, head_dim), device="cuda", dtype=torch.float16
        )
        * 0.5
    )
    angles = torch.randn((seq_len, head_dim // 2), device="cuda", dtype=torch.float32)
    cos = torch.cos(angles).to(cs_dtype)
    sin = torch.sin(angles).to(cs_dtype)

    ref = _ref_rope_neox_qk(qkv, cos, sin)
    got = qkv.clone()
    torch.ops._rocm_C.qwen_vit_rope_qk_rdna2(got, cos, sin)

    # V slice must remain bitwise untouched.
    assert torch.equal(got[:, 2], qkv[:, 2])
    torch.testing.assert_close(got[:, :2], ref[:, :2], atol=3e-3, rtol=3e-3)


@pytest.mark.parametrize("head_dim", [64, 72])
@pytest.mark.parametrize("num_heads", [4, 8, 16])
@pytest.mark.parametrize(
    "lengths",
    [
        [64],
        [17, 47],
        [70, 58],
        [100, 1, 255, 0],
        [256, 1024],
        [4096],
    ],
)
def test_qwen_vit_attention_parity(
    head_dim: int,
    num_heads: int,
    lengths: list[int],
) -> None:
    torch.manual_seed(456)
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    S = max(cu[-1], 1)
    qkv = (
        torch.randn((S, 3, num_heads, head_dim), device="cuda", dtype=torch.float16)
        * 0.5
    )
    cu_t = torch.tensor(cu, device="cuda", dtype=torch.int32)
    scale = head_dim**-0.5

    ref = _ref_varlen_attention(qkv, cu_t, scale)
    got = torch.empty((S, num_heads, head_dim), device="cuda", dtype=torch.float16)
    torch.ops._rocm_C.qwen_vit_attention_rdna2(qkv, cu_t, got, scale)

    assert not torch.isnan(got).any()
    assert not torch.isinf(got).any()
    torch.testing.assert_close(got, ref, atol=8e-3, rtol=8e-3)

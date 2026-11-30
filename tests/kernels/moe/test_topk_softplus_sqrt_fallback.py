# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""sqrtsoftplus routing for expert counts the fused kernel does not instantiate.

``topk_hash_softplus_sqrt`` has a fixed list of expert counts; an expert-pruned
checkpoint (e.g. DeepSeek-V4 with 160 routed experts) failed its first MoE layer
with "Unsupported expert number". Those counts now take a torch version.

CPU tests: the Python list matches the kernel's ``switch``, the dispatch picks
the right path, and the torch version's semantics (bias only for the choice,
renormalize, scaling, hash rows, invalid rows). GPU test: the torch version
equals the kernel on counts the kernel supports.
"""

import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.functional as F

import vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router as R

KERNEL_SRC = (
    Path(__file__).resolve().parents[3] / "csrc/moe/topk_softplus_sqrt_kernels.cuh"
)


def _buffers(m, topk, device="cpu"):
    return (
        torch.empty(m, topk, dtype=torch.float32, device=device),
        torch.empty(m, topk, dtype=torch.int32, device=device),
        torch.empty(m, topk, dtype=torch.int32, device=device),
    )


def test_python_expert_list_matches_kernel_switch():
    src = KERNEL_SRC.read_text()
    start = src.index("switch (num_experts)")
    end = src.index("default:", start)
    kernel = {int(c) for c in re.findall(r"case\s+(\d+)\s*:", src[start:end])}
    assert kernel == set(R.TOPK_SOFTPLUS_SQRT_KERNEL_EXPERTS)


@pytest.mark.parametrize(
    "num_experts, fallback", [(160, True), (96, True), (256, False)]
)
def test_dispatch(monkeypatch, num_experts, fallback):
    kernel = MagicMock()
    monkeypatch.setattr(R.ops, "topk_hash_softplus_sqrt", kernel)
    monkeypatch.setattr(R, "get_moe_padding_mask", lambda n: None)
    w, i, t = _buffers(3, 4)
    R.vllm_topk_softplus_sqrt(w, i, t, torch.randn(3, num_experts), True)
    assert kernel.call_count == (0 if fallback else 1)


def test_torch_semantics(monkeypatch):
    monkeypatch.setattr(R, "get_moe_padding_mask", lambda n: None)
    torch.manual_seed(0)
    m, e, topk, scale = 5, 160, 6, 2.5
    logits = torch.randn(m, e, dtype=torch.bfloat16)
    bias = torch.randn(e) * 0.1
    w, i, _ = _buffers(m, topk)
    R._topk_softplus_sqrt_torch(w, i, logits, True, bias, routed_scaling_factor=scale)

    scores = F.softplus(logits.float()).sqrt()
    ids = torch.topk(scores + bias, topk, dim=-1).indices
    ref = scores.gather(1, ids)
    ref = ref / ref.sum(-1, keepdim=True) * scale
    assert torch.equal(i.long(), ids)
    torch.testing.assert_close(w, ref)


def test_torch_hash_rows_and_invalid_rows(monkeypatch):
    m, e, topk = 4, 160, 3
    padding = torch.tensor([False, False, True, False])
    monkeypatch.setattr(R, "get_moe_padding_mask", lambda n: padding[:n])
    logits = torch.randn(m, e)
    logits[3] = float("nan")
    table = torch.randint(0, e, (32, topk), dtype=torch.int32)
    tokens = torch.tensor([1, 7, 9, 30])
    w, i, _ = _buffers(m, topk)
    R._topk_softplus_sqrt_torch(
        w, i, logits, False, None, input_tokens=tokens, hash_indices_table=table
    )
    assert torch.equal(i[:2], table[tokens[:2]])
    assert (i[2:] == -1).all() and (w[2:] == 0).all()  # padding row, NaN row


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("num_experts", [256, 384])
@pytest.mark.parametrize("renormalize", [False, True])
@pytest.mark.parametrize("hashed", [False, True])
def test_torch_matches_kernel(monkeypatch, num_experts, renormalize, hashed):
    monkeypatch.setattr(R, "get_moe_padding_mask", lambda n: None)
    torch.manual_seed(0)
    m, topk = 16, 6
    logits = torch.randn(m, num_experts, device="cuda", dtype=torch.float32)
    bias = torch.randn(num_experts, device="cuda") * 0.1
    tokens = torch.randint(0, 64, (m,), device="cuda")
    table = (
        torch.randint(0, num_experts, (64, topk), device="cuda", dtype=torch.int64)
        if hashed
        else None
    )
    kw = dict(
        input_tokens=tokens if hashed else None,
        hash_indices_table=table,
        routed_scaling_factor=1.5,
    )
    wk, ik, tk = _buffers(m, topk, "cuda")
    R.ops.topk_hash_softplus_sqrt(
        wk,
        ik,
        tk,
        logits,
        renormalize,
        1.5,
        bias,
        kw["input_tokens"],
        table,
        is_padding=None,
    )
    wt, it, _ = _buffers(m, topk, "cuda")
    R._topk_softplus_sqrt_torch(wt, it, logits, renormalize, bias, **kw)
    # The kernel's order within a row may differ; compare as sets with weights.
    ok, ot = ik.long().sort(-1), it.long().sort(-1)
    assert torch.equal(ok.values, ot.values)
    torch.testing.assert_close(
        wk.gather(1, ok.indices), wt.gather(1, ot.indices), rtol=1e-5, atol=1e-6
    )

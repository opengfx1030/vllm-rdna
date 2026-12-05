# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx1030 HIP QSA group compression must read each request's
compressor-state block through the block table's request stride, like the
Triton kernel; with a table wider than one column, request r >= 1 otherwise
reads another request's ring block (output then depends on the batch)."""

import pytest
import torch

from vllm.models.qwen4_exp.amd.ops import qsa, qsa_rdna2
from vllm.platforms.rdna import on_rdna2

pytestmark = pytest.mark.skipif(
    not on_rdna2() or not hasattr(torch.ops._rocm_C, "qsa_compress_groups_rdna2"),
    reason="RDNA2 HIP QSA compression requires gfx10x and _rocm_C",
)

CR, RING, D, WIDTH = 4, 8, 128, 3


def _compress(use_hip: bool, monkeypatch, *args):
    monkeypatch.setattr(qsa_rdna2, "qsa_use_rdna2", lambda *a, **k: use_hip)
    return qsa.qsa_compress_groups_with_ratio(*args)


def test_hip_compress_uses_block_table_request_stride(monkeypatch):
    torch.manual_seed(0)
    dev = torch.device("cuda")
    reqs = 4
    num_blocks = reqs * WIDTH + 1
    cache = torch.randn(num_blocks, RING, 1, D, device=dev).half()
    table = (torch.randperm(num_blocks - 1)[: reqs * WIDTH] + 1).int()
    table = table.view(reqs, WIDTH).to(dev)
    assert table.stride(0) == WIDTH
    # One decode row per request, each closing a compression group.
    logical = torch.tensor([3, 7, 11, 19], dtype=torch.int64, device=dev)
    positions = logical.view(-1, 1, 1).expand(-1, 1, 3).contiguous()
    raw = torch.randn(reqs, 1, D, device=dev).half()
    t2r = torch.arange(reqs, dtype=torch.int32, device=dev)
    qsl = torch.arange(reqs + 1, dtype=torch.int32, device=dev)
    slots = torch.arange(reqs, dtype=torch.int64, device=dev) * 5
    args = (raw, positions, cache, table, t2r, qsl, logical, slots, CR)

    pooled_t, first_t = _compress(False, monkeypatch, *args)
    pooled_h, first_h = _compress(True, monkeypatch, *args)

    torch.testing.assert_close(pooled_h, pooled_t, rtol=2e-3, atol=2e-3)
    assert torch.equal(first_h, first_t)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The RDNA2 MXFP4 and W4A16 MoE experts align routes over the GLOBAL experts.

``moe_align_block_size`` buckets global expert IDs and only then maps them to
local IDs through ``expert_map``, so it needs the global expert count. Given the
local count, expert parallelism over more than one GPU silently drops every
route whose global ID is >= the local count: all routes on every rank but rank 0.

The first tests run on CPU: they stop ``apply`` at the alignment call and check
its arguments. The last one runs the real op on any GPU and shows the loss.
"""

import pytest
import torch

import vllm.model_executor.layers.fused_moe.experts.rdna2_mxfp4_moe as mxfp4_mod
import vllm.model_executor.layers.fused_moe.experts.rdna2_w4a16_moe as w4a16_mod
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

GLOBAL_E, LOCAL_E, TOPK, M, K = 8, 2, 2, 4, 64


class _StopAtAlign(Exception):
    pass


def _ep_expert_map(rank: int) -> torch.Tensor:
    """Global -> local map for EP rank ``rank`` of GLOBAL_E // LOCAL_E ranks."""
    emap = torch.full((GLOBAL_E,), -1, dtype=torch.int32)
    emap[rank * LOCAL_E : (rank + 1) * LOCAL_E] = torch.arange(
        LOCAL_E, dtype=torch.int32
    )
    return emap


def _apply_args(global_num_experts: int, emap: torch.Tensor | None):
    w1 = torch.zeros(LOCAL_E, K // 8, 32, dtype=torch.int32)
    w2 = torch.zeros(LOCAL_E, 16, K, dtype=torch.int32)
    return dict(
        output=torch.empty(M, K, dtype=torch.float16),
        hidden_states=torch.zeros(M, K, dtype=torch.float16),
        w1=w1,
        w2=w2,
        topk_weights=torch.ones(M, TOPK, dtype=torch.float32),
        topk_ids=torch.randint(0, GLOBAL_E, (M, TOPK), dtype=torch.int32),
        activation=MoEActivation.SILU,
        global_num_experts=global_num_experts,
        expert_map=emap,
        a1q_scale=None,
        a2_scale=None,
        workspace13=torch.empty(0),
        workspace2=torch.empty(0),
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )


@pytest.mark.parametrize(
    "mod, cls_name",
    [
        (mxfp4_mod, "RDNA2Mxfp4MoEExperts"),
        (w4a16_mod, "RDNA2W4A16MoEExperts"),
    ],
)
@pytest.mark.parametrize(
    "global_num_experts, with_map, expected",
    [
        (GLOBAL_E, True, GLOBAL_E),  # EP: the global count
        (-1, False, LOCAL_E),  # no EP: global unset, local == global
        (LOCAL_E, False, LOCAL_E),
    ],
)
def test_align_gets_global_expert_count(
    monkeypatch, mod, cls_name, global_num_experts, with_map, expected
):
    seen = {}

    def fake_align(topk_ids, block_size, num_experts, expert_map, **kwargs):
        seen["num_experts"] = num_experts
        seen["expert_map"] = expert_map
        raise _StopAtAlign

    monkeypatch.setattr(mod, "moe_align_block_size", fake_align)
    experts = object.__new__(getattr(mod, cls_name))
    emap = _ep_expert_map(rank=3) if with_map else None

    with pytest.raises(_StopAtAlign):
        experts.apply(**_apply_args(global_num_experts, emap))

    assert seen["num_experts"] == expected
    assert seen["expert_map"] is emap


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("rank", [0, 1, 3])
def test_local_count_drops_routes_on_ranks_above_zero(rank):
    """Real op: the global count keeps every local route, the local count keeps
    them only on rank 0."""
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    torch.manual_seed(0)
    topk_ids = torch.randint(0, GLOBAL_E, (64, TOPK), dtype=torch.int32, device="cuda")
    emap = _ep_expert_map(rank).cuda()
    local_routes = int((emap[topk_ids.long()] >= 0).sum())
    assert local_routes > 0

    def routed(num_experts: int) -> int:
        sorted_ids, _, n_post = moe_align_block_size(
            topk_ids, 4, num_experts, emap, ignore_invalid_experts=True
        )
        ids = sorted_ids[: int(n_post)]
        return int((ids < topk_ids.numel()).sum())

    assert routed(GLOBAL_E) == local_routes
    if rank == 0:
        assert routed(LOCAL_E) == local_routes
    else:
        assert routed(LOCAL_E) < local_routes

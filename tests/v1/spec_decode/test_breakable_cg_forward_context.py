# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ForwardContext wrapping for breakable FULL cudagraph replay in speculators."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    is_forward_context_available,
)
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    AutoRegressiveSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


def _dummy_vllm_config() -> SimpleNamespace:
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            use_sequence_parallel_moe=False,
            is_moe_model=False,
        ),
        compilation_config=SimpleNamespace(
            pass_config=None,
            static_forward_context={},
            fast_moe_cold_start=False,
            static_all_moe_layers=[],
        ),
    )


@pytest.mark.parametrize("expert_cache_graphs", [False, True])
def test_multi_step_decode_sets_forward_context_only_for_breakable_cg(
    expert_cache_graphs: bool, monkeypatch
):
    seen: list[tuple[bool, ForwardContext | None]] = []

    class DummyDecodeManager:
        def __init__(self, breakable: bool):
            self.expert_cache_graphs = breakable

        def run_fullgraph(self, desc):
            avail = is_forward_context_available()
            ctx = get_forward_context() if avail else None
            seen.append((avail, ctx))

    spec = SimpleNamespace(
        vllm_config=_dummy_vllm_config(),
        input_buffers=SimpleNamespace(
            positions=torch.zeros(4, dtype=torch.int64),
            query_start_loc=torch.zeros(5, dtype=torch.int64),
        ),
        idx_mapping=torch.zeros(4, dtype=torch.int64),
        block_tables=SimpleNamespace(compute_slot_mappings=lambda *a, **kw: "slots"),
        kv_cache_config={},
        advance_draft_positions=False,
        current_draft_step=torch.tensor(0, dtype=torch.int64),
        decode_cudagraph_manager=DummyDecodeManager(expert_cache_graphs),
        _build_uniform_attn_metadata=lambda **kw: {"attn": "meta"},
    )

    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.autoregressive.speculator."
        "build_slot_mappings_by_layer",
        lambda slots, cfg: {"layer0": slots},
    )

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=2, num_reqs=2
    )
    AutoRegressiveSpeculator._multi_step_decode(
        spec,
        num_reqs=2,
        skip_attn=False,
        batch_desc=desc,
        num_tokens_across_dp=None,
        seq_lens_cpu_upper_bound=torch.tensor([4, 4], dtype=torch.int32),
        num_speculative_steps=2,
    )

    assert len(seen) == 1
    avail, ctx = seen[0]
    assert avail is expert_cache_graphs
    if expert_cache_graphs:
        assert ctx is not None
        assert ctx.cudagraph_runtime_mode == CUDAGraphMode.FULL
        assert ctx.attn_metadata == {"attn": "meta"}
        assert ctx.slot_mapping == {"layer0": "slots"}
        assert ctx.batch_descriptor is not None
        assert ctx.batch_descriptor.num_tokens == 2


@pytest.mark.parametrize("expert_cache_graphs", [False, True])
def test_target_dependent_propose_sets_forward_context_only_for_breakable_cg(
    expert_cache_graphs: bool, monkeypatch
):
    seen: list[tuple[bool, ForwardContext | None]] = []

    class DummyPrefillManager:
        def __init__(self, breakable: bool):
            self.expert_cache_graphs = breakable

        def run_fullgraph(self, desc):
            avail = is_forward_context_available()
            ctx = get_forward_context() if avail else None
            seen.append((avail, ctx))

    spec = SimpleNamespace(
        num_speculative_steps=2,
        max_model_len=128,
        max_num_reqs=4,
        dp_size=1,
        dp_rank=0,
        pcp_manager=None,
        vllm_config=_dummy_vllm_config(),
        current_draft_step=torch.tensor(0, dtype=torch.int64),
        last_token_indices=torch.zeros(4, dtype=torch.int64),
        input_buffers=SimpleNamespace(input_ids=torch.zeros(4, dtype=torch.int32)),
        hidden_states=torch.zeros(2, 8),
        draft_tokens=torch.zeros((4, 2), dtype=torch.int64),
        prefill_cudagraph_manager=DummyPrefillManager(expert_cache_graphs),
        _copy_request_inputs=lambda *a, **kw: None,
        _prepare_eplb_forward=lambda *a, **kw: None,
        _build_drafter_attn_metadata=lambda *a, **kw: (
            {"drafter": "meta"},
            {"l": "s"},
        ),
        on_prefill_begin=lambda *a, **kw: None,
        on_prefill_end=lambda *a, **kw: None,
        _run_multi_step_decode=lambda *a, **kw: None,
    )

    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator."
        "prepare_prefill_inputs",
        lambda *a, **kw: None,
    )
    prefill_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=2, num_reqs=1
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator."
        "dispatch_cg_and_sync_dp",
        lambda *a, **kw: (prefill_desc, None),
    )

    input_batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=2,
        num_tokens_after_padding=2,
        num_scheduled_tokens=torch.tensor([2]),
        seq_lens_cpu_upper_bound=torch.tensor([4], dtype=torch.int32),
        idx_mapping=torch.tensor([0], dtype=torch.int64),
        decode_graph_eligible=True,
    )
    zeros = torch.zeros(4, dtype=torch.int64)
    with mock.patch(
        "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator.phase_timer",
        None,
    ):
        TargetDependentARSpeculator.propose(
            spec,
            input_batch=input_batch,
            attn_metadata={"orig": "meta"},
            slot_mappings={"slot": "orig"},
            last_hidden_states=torch.zeros(2, 8),
            aux_hidden_states=None,
            num_sampled=zeros[:1],
            num_rejected=zeros[:1],
            last_sampled=zeros,
            next_prefill_tokens=zeros,
            temperature=torch.zeros(4),
            seeds=zeros,
            dummy_run=True,
            skip_attn_for_dummy_run=True,
            num_speculative_tokens=2,
        )

    assert len(seen) == 1
    avail, ctx = seen[0]
    assert avail is expert_cache_graphs
    if expert_cache_graphs:
        assert ctx is not None
        assert ctx.cudagraph_runtime_mode == CUDAGraphMode.FULL
        assert ctx.attn_metadata == {"orig": "meta"}
        assert ctx.slot_mapping == {"slot": "orig"}
        assert ctx.batch_descriptor is not None
        assert ctx.batch_descriptor.num_tokens == 2

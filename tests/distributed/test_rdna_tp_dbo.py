# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for opt-in RDNA prefill TP all-reduce dual-batch overlap."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.config import CUDAGraphMode, ParallelConfig
from vllm.distributed import communication_op as comm_op
from vllm.forward_context import ForwardContext
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
    MoEPrepareAndFinalizeNoDPEPMonolithic,
)
from vllm.v1.worker import ubatch_utils as worker_ubatch
from vllm.v1.worker import ubatching
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu import ubatch_utils as gpu_ubatch
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch


def test_rdna_tp_dbo_config_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker_ubatch, "on_rdna_family", lambda: True)
    monkeypatch.setattr(worker_ubatch.envs, "VLLM_RDNA_TP_DBO", True)
    monkeypatch.setattr(worker_ubatch.envs, "VLLM_RDNA_TP_DBO_MIN_TOKENS", 2048)

    pc_tp4 = ParallelConfig(tensor_parallel_size=4, data_parallel_size=1)
    assert worker_ubatch.rdna_tp_dbo_enabled(pc_tp4) is True
    assert worker_ubatch.get_num_ubatches(pc_tp4) == 2
    assert worker_ubatch.check_ubatch_thresholds(pc_tp4, 2048, False) is True
    assert worker_ubatch.check_ubatch_thresholds(pc_tp4, 2047, False) is False
    # Decode NEVER enters DBO.
    assert worker_ubatch.check_ubatch_thresholds(pc_tp4, 4096, True) is False

    # Disabled on TP=1, DP>1, or non-RDNA.
    assert (
        worker_ubatch.rdna_tp_dbo_enabled(
            ParallelConfig(tensor_parallel_size=1, data_parallel_size=1)
        )
        is False
    )
    assert (
        worker_ubatch.rdna_tp_dbo_enabled(
            ParallelConfig(tensor_parallel_size=4, data_parallel_size=2)
        )
        is False
    )
    monkeypatch.setattr(worker_ubatch, "on_rdna_family", lambda: False)
    assert worker_ubatch.rdna_tp_dbo_enabled(pc_tp4) is False


def test_dp1_dispatch_selects_eager_two_ubatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_ubatch, "on_rdna_family", lambda: True)
    monkeypatch.setattr(worker_ubatch.envs, "VLLM_RDNA_TP_DBO", True)
    monkeypatch.setattr(worker_ubatch.envs, "VLLM_RDNA_TP_DBO_MIN_TOKENS", 2048)
    pc = ParallelConfig(tensor_parallel_size=4, data_parallel_size=1)

    class _DummyCGManager:
        def dispatch(
            self,
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras=0,
            max_query_len=None,
        ):
            mode = (
                CUDAGraphMode.FULL
                if uniform_token_count is not None
                else CUDAGraphMode.PIECEWISE
            )
            return BatchExecutionDescriptor(
                cg_mode=mode,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                uniform_token_count=uniform_token_count,
                num_active_loras=num_active_loras,
                max_query_len=max_query_len,
            )

    mgr = _DummyCGManager()
    # Long prefill -> splits into 2 eager ubatches.
    desc, sync = dp_utils.dispatch_cg_and_sync_dp(
        mgr,
        num_reqs=1,
        num_tokens=4096,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        parallel_config=pc,
        allow_ubatching=True,
        uniform_decode=False,
    )
    assert sync is None
    assert desc.num_ubatches == 2
    assert desc.cg_mode == CUDAGraphMode.NONE

    # Below threshold -> stays PIECEWISE single batch.
    desc_small, _ = dp_utils.dispatch_cg_and_sync_dp(
        mgr,
        num_reqs=1,
        num_tokens=1024,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        parallel_config=pc,
        allow_ubatching=True,
        uniform_decode=False,
    )
    assert desc_small.num_ubatches == 1
    assert desc_small.cg_mode == CUDAGraphMode.PIECEWISE

    # Uniform decode -> keeps FULL graph, single batch.
    desc_dec, _ = dp_utils.dispatch_cg_and_sync_dp(
        mgr,
        num_reqs=8,
        num_tokens=24,
        uniform_token_count=3,
        dp_size=1,
        dp_rank=0,
        parallel_config=pc,
        allow_ubatching=True,
        uniform_decode=True,
    )
    assert desc_dec.num_ubatches == 1
    assert desc_dec.cg_mode == CUDAGraphMode.FULL


def test_slice_model_inputs_straddling_ple_ngram_context() -> None:
    # Req 0 has tokens [0..6), req 1 has tokens [6..10).
    # Split into ubatch 0 [0..5) and ubatch 1 [5..10): req 0 straddles!
    full_qsl_np = np.array([0, 6, 10], dtype=np.int32)
    input_ids = torch.tensor(
        [10, 11, 12, 13, 14, 15, 20, 21, 22, 23], dtype=torch.int64
    )
    positions = torch.arange(10, dtype=torch.int64)
    ngram_ctx = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    qsl_full = torch.from_numpy(full_qsl_np)
    model_inputs = {
        "input_ids": input_ids,
        "positions": positions,
        "inputs_embeds": None,
        "intermediate_tensors": None,
        "query_start_loc": qsl_full,
        "ngram_context": ngram_ctx,
    }

    s0 = worker_ubatch.UBatchSlice(slice(0, 1), slice(0, 5))
    s1 = worker_ubatch.UBatchSlice(slice(0, 2), slice(5, 10))
    qsl0 = torch.tensor([0, 5], dtype=torch.int32)
    qsl1 = torch.tensor([0, 1, 5], dtype=torch.int32)

    m0 = gpu_ubatch.slice_model_inputs(
        model_inputs,
        s0.token_slice,
        ubatch_slice=s0,
        ubatch_query_start_loc=qsl0,
        full_query_start_loc_np=full_qsl_np,
    )
    assert torch.equal(m0["input_ids"], input_ids[:5])
    assert torch.equal(m0["query_start_loc"], qsl0)
    assert torch.equal(m0["ngram_context"], torch.tensor([[1, 2]], dtype=torch.int32))

    m1 = gpu_ubatch.slice_model_inputs(
        model_inputs,
        s1.token_slice,
        ubatch_slice=s1,
        ubatch_query_start_loc=qsl1,
        full_query_start_loc_np=full_qsl_np,
    )
    assert torch.equal(m1["input_ids"], input_ids[5:])
    assert torch.equal(m1["query_start_loc"], qsl1)
    # Row 0 straddles at global index 5 -> preceding k=2 ids are [13, 14];
    # Row 1 starts fresh at index 6 -> keeps original [3, 4].
    assert torch.equal(
        m1["ngram_context"],
        torch.tensor([[13, 14], [3, 4]], dtype=torch.int32),
    )

    # Straddling after only 1 token in req 0 (k=2 -> shift [2], append [10]).
    s_short = worker_ubatch.UBatchSlice(slice(0, 2), slice(1, 10))
    m_short = gpu_ubatch.slice_model_inputs(
        model_inputs,
        s_short.token_slice,
        ubatch_slice=s_short,
        ubatch_query_start_loc=torch.tensor([0, 5, 9], dtype=torch.int32),
        full_query_start_loc_np=full_qsl_np,
    )
    assert torch.equal(
        m_short["ngram_context"],
        torch.tensor([[2, 10], [3, 4]], dtype=torch.int32),
    )

    # 2D M-RoPE positions [3, T] must remain contiguous after column slicing.
    mrope_inputs = dict(model_inputs)
    mrope_inputs["positions"] = torch.arange(30, dtype=torch.int64).view(3, 10)
    m0_2d = gpu_ubatch.slice_model_inputs(
        mrope_inputs,
        s0.token_slice,
        ubatch_slice=s0,
        ubatch_query_start_loc=qsl0,
        full_query_start_loc_np=full_qsl_np,
    )
    m1_2d = gpu_ubatch.slice_model_inputs(
        mrope_inputs,
        s1.token_slice,
        ubatch_slice=s1,
        ubatch_query_start_loc=qsl1,
        full_query_start_loc_np=full_qsl_np,
    )
    assert m0_2d["positions"].is_contiguous()
    assert m1_2d["positions"].is_contiguous()
    assert m0_2d["positions"].stride() == (5, 1)
    assert m1_2d["positions"].stride() == (5, 1)


def test_tp_all_reduce_dbo_alternation_and_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class _DummyStream:
        def wait_event(self, ev) -> None:
            pass

    class _DummyEvent:
        def record(self, stream) -> None:
            pass

    cur_stream = _DummyStream()
    comm_stream = _DummyStream()
    active_stream = [cur_stream]
    monkeypatch.setattr(ubatching, "current_stream", lambda: active_stream[0])
    monkeypatch.setattr(
        ubatching.torch.cuda, "set_stream", lambda s: active_stream.__setitem__(0, s)
    )
    monkeypatch.setattr(ubatching.torch, "Event", _DummyEvent)
    monkeypatch.setattr(comm_op, "_ON_RDNA", True)
    monkeypatch.setattr(
        comm_op.torch.cuda, "is_current_stream_capturing", lambda: False
    )

    class _DummyRDNAAR:
        def should_use(self, t: torch.Tensor) -> bool:
            return t.numel() <= 16

    class _DummyTPGroup:
        def __init__(self) -> None:
            self.device_communicator = SimpleNamespace(rdna_ar_comm=_DummyRDNAAR())

        def all_reduce(self, t: torch.Tensor) -> torch.Tensor:
            uid = ubatching.dbo_current_ubatch_id()
            events.append(f"ar_u{uid}_n{t.numel()}")
            return t * 2

    tp_grp = _DummyTPGroup()
    monkeypatch.setattr(comm_op, "get_tp_group", lambda: tp_grp)

    fc0 = ForwardContext(no_compile_layers={}, attn_metadata=None, slot_mapping={})
    fc1 = ForwardContext(no_compile_layers={}, attn_metadata=None, slot_mapping={})
    barrier = threading.Barrier(3)
    ctxs = ubatching.make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=cur_stream,
        comm_stream=comm_stream,
        forward_contexts=[fc0, fc1],
        ready_barrier=barrier,
        token_offsets=[0, 2048],
    )

    out_bufs = {}

    def _run(ctx: ubatching.UBatchContext) -> None:
        with ctx:
            # Small tensor -> rdna_ar bypasses DBO yield cleanly.
            small = comm_op._tp_all_reduce(torch.ones(4))
            assert float(small[0]) == 2.0
            # Large tensor -> RCCL yields strictly between u0 and u1 across 2 steps.
            for step in range(2):
                events.append(f"comp_u{ctx.id}_s{step}")
                res = comm_op._tp_all_reduce(torch.full((32,), float(ctx.id + 1)))
                out_bufs[(ctx.id, step)] = res

    threads = [threading.Thread(target=_run, args=(c,)) for c in ctxs]
    for t in threads:
        t.start()
    barrier.wait()
    ctxs[0].cpu_wait_event.set()
    for t in threads:
        t.join()

    # Exact interleaved execution: u0 comp -> u0 AR -> u1 comp -> u1 AR -> ...
    assert events == [
        "ar_u0_n4",
        "comp_u0_s0",
        "ar_u0_n32",
        "ar_u1_n4",
        "comp_u1_s0",
        "ar_u1_n32",
        "comp_u0_s1",
        "ar_u0_n32",
        "comp_u1_s1",
        "ar_u1_n32",
    ]


def test_dp1_make_forward_contexts_and_no_dp_ep_supports_dbo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pc = ParallelConfig(tensor_parallel_size=4, data_parallel_size=1)
    runner = object.__new__(gpu_ubatch.UBatchRunner)
    runner.parallel_config = pc
    runner.vllm_config = SimpleNamespace(parallel_config=pc)

    captured_dp_metadata: list[object] = []

    def _fake_create_forward_context(
        attn_metadata,
        vllm_config,
        dp_metadata=None,
        cudagraph_runtime_mode=None,
        slot_mapping=None,
        is_padding=None,
    ):
        captured_dp_metadata.append(dp_metadata)
        return SimpleNamespace(attn_metadata=attn_metadata, dp_metadata=dp_metadata)

    monkeypatch.setattr(
        gpu_ubatch, "create_forward_context", _fake_create_forward_context
    )
    slices = [
        worker_ubatch.UBatchSlice(slice(0, 1), slice(0, 1024)),
        worker_ubatch.UBatchSlice(slice(0, 1), slice(1024, 2048)),
    ]
    fcs = runner._make_forward_contexts(slices, [{}, {}], [{}, {}], [None, None])
    assert len(fcs) == 2
    assert captured_dp_metadata == [None, None]

    modular = MoEPrepareAndFinalizeNoDPEPModular()
    mono = MoEPrepareAndFinalizeNoDPEPMonolithic()
    assert modular.supports_dbo() is True
    assert modular.supports_async() is False
    assert mono.supports_dbo() is True
    assert mono.supports_async() is False


def test_slice_input_batch_drafts_and_decode_boundary() -> None:
    # 3 requests: [prefill 1024, decode-verify 3, prefill 1024] = 2051 tokens.
    # Default midpoint 1025 lands inside req 1 (decode verify); create_ubatch_slices
    # must snap the split off the decode row to 1024 so req 1 stays intact in u1.
    qsl_np = np.array([0, 1024, 1027, 2051], dtype=np.int32)
    cu_logits_np = np.array([0, 1, 4, 5], dtype=np.int32)
    batch = InputBatch(
        req_ids=["r0", "r1", "r2"],
        num_reqs=3,
        num_reqs_after_padding=3,
        idx_mapping=torch.tensor([0, 1, 2], dtype=torch.int32),
        idx_mapping_np=np.array([0, 1, 2], dtype=np.intp),
        expanded_idx_mapping=torch.zeros(5, dtype=torch.int32),
        expanded_local_pos=torch.zeros(5, dtype=torch.int32),
        num_scheduled_tokens=np.array([1024, 3, 1024], dtype=np.int32),
        num_tokens=2051,
        num_tokens_after_padding=2051,
        num_draft_tokens=2,
        num_draft_tokens_per_req=np.array([0, 2, 0], dtype=np.int32),
        query_start_loc=torch.from_numpy(qsl_np),
        query_start_loc_np=qsl_np,
        seq_lens=torch.tensor([1024, 100, 1024], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([1024, 100, 1024], dtype=torch.int32),
        dcp_local_seq_lens=None,
        num_computed_tokens_np=np.array([0, 97, 0], dtype=np.int32),
        prefill_len_np=np.array([1024, 50, 1024], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([0, 50, 0], dtype=np.int32),
        is_prefilling_np=np.array([True, False, True], dtype=bool),
        has_prefill=True,
        decode_graph_eligible=False,
        input_ids=torch.zeros(2051, dtype=torch.int64),
        positions=torch.zeros(2051, dtype=torch.int64),
        is_padding=torch.zeros(2051, dtype=torch.bool),
        logits_indices=torch.zeros(5, dtype=torch.int64),
        cu_num_logits=torch.from_numpy(cu_logits_np),
        cu_num_logits_np=cu_logits_np,
        has_structured_output_reqs=False,
        prompt_lens=None,
    )
    slices = gpu_ubatch.create_ubatch_slices(batch, num_ubatches=2)
    assert slices[0].token_slice == slice(0, 1024)
    assert slices[1].token_slice == slice(1024, 2051)
    assert slices[0].request_slice == slice(0, 1)
    assert slices[1].request_slice == slice(1, 3)

    # Verify _slice_input_batch slices num_draft_tokens_per_req per ubatch.
    n_r0 = slices[0].request_slice.stop - slices[0].request_slice.start
    n_r1 = slices[1].request_slice.stop - slices[1].request_slice.start
    u0 = gpu_ubatch._slice_input_batch(
        batch,
        slices[0],
        torch.zeros(n_r0 + 1, dtype=torch.int32),
        torch.zeros(n_r0, dtype=torch.int32),
    )
    u1 = gpu_ubatch._slice_input_batch(
        batch,
        slices[1],
        torch.zeros(n_r1 + 1, dtype=torch.int32),
        torch.zeros(n_r1, dtype=torch.int32),
    )
    assert u0.num_draft_tokens_per_req.tolist() == [0]
    assert u1.num_draft_tokens_per_req.tolist() == [2, 0]
    assert len(u0.num_draft_tokens_per_req) == len(u0.is_prefilling_np) == 1
    assert len(u1.num_draft_tokens_per_req) == len(u1.is_prefilling_np) == 2

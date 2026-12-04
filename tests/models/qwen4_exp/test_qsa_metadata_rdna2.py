# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity tests for the gfx1030 HIP QSA metadata builder.

``build_qsa_metadata_rdna2`` is compared bit for bit against
``build_qsa_metadata_triton`` for all three slot-mapping rules (circular ring,
compressed groups, none) and with and without the pre-indexer work metadata.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.qwen4_exp.common import qsa_indexer
from vllm.platforms.rdna import on_rdna2

pytestmark = pytest.mark.skipif(
    not on_rdna2(), reason="RDNA2 HIP QSA metadata builder requires gfx10x"
)

DEVICE = torch.device("cuda")


def _common(
    query_lengths: list[int],
    seq_lens: list[int],
    num_padding: int,
    num_block_columns: int = 8,
    negative_blocks: bool = False,
):
    num_reqs = len(query_lengths)
    query_start_loc = torch.zeros(num_reqs + 1, dtype=torch.int32, device=DEVICE)
    query_start_loc[1:] = torch.tensor(query_lengths, dtype=torch.int32, device=DEVICE)
    query_start_loc = query_start_loc.cumsum(0).to(torch.int32)
    num_mapped_tokens = int(query_start_loc[-1])
    num_tokens = num_mapped_tokens + num_padding

    block_table = (
        torch.arange(num_reqs * num_block_columns, dtype=torch.int32, device=DEVICE)
        .reshape(num_reqs, num_block_columns)
        .add(1)
    )
    if negative_blocks:
        block_table[0, 3:] = -1

    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=DEVICE)
    slot_mapping[1::3] = -1

    return SimpleNamespace(
        num_actual_tokens=num_tokens,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=DEVICE),
        slot_mapping=slot_mapping,
        block_table_tensor=block_table,
    )


def _buffers(num_tokens: int):
    return (
        torch.empty(num_tokens, dtype=torch.int32, device=DEVICE),
        torch.empty(num_tokens, dtype=torch.int64, device=DEVICE),
        torch.empty(num_tokens, dtype=torch.int32, device=DEVICE),
        torch.empty(num_tokens, dtype=torch.int64, device=DEVICE),
    )


def _k_work(num_tokens: int, num_reqs: int, compress_ratio: int):
    if compress_ratio == 1:
        return None
    max_num_work = (num_tokens + (compress_ratio - 1) * num_reqs) // compress_ratio
    return torch.empty(max_num_work, 2, dtype=torch.int32, device=DEVICE)


@pytest.mark.parametrize(
    "query_lengths,seq_lens,num_padding",
    [
        ([1], [1], 0),
        ([5, 3, 4], [17, 9, 33], 4),
        ([128, 129, 1], [1000, 2, 130], 7),
        ([4, 0, 6], [10, 0, 12], 3),
    ],
)
@pytest.mark.parametrize("negative_blocks", [False, True])
@pytest.mark.parametrize(
    "compress_ratio,circular_buffer_size",
    [(4, 0), (1, 8), (1, 0), (8, 0)],
)
@pytest.mark.parametrize("with_k_work", [False, True])
def test_build_qsa_metadata_parity(
    query_lengths: list[int],
    seq_lens: list[int],
    num_padding: int,
    negative_blocks: bool,
    compress_ratio: int,
    circular_buffer_size: int,
    with_k_work: bool,
) -> None:
    common = _common(
        query_lengths, seq_lens, num_padding, negative_blocks=negative_blocks
    )
    num_tokens = common.num_actual_tokens
    num_reqs = len(query_lengths)

    k_work = _k_work(num_tokens, num_reqs, compress_ratio) if with_k_work else None
    hip_k_work = None if k_work is None else torch.empty_like(k_work)
    tri_k_work = None if k_work is None else torch.empty_like(k_work)

    hip = qsa_indexer.build_qsa_metadata_rdna2(
        common,
        *_buffers(num_tokens),
        storage_block_size=2,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
        k_work_metadata_buffer=hip_k_work,
        request_capacity=num_reqs,
    )
    tri = qsa_indexer.build_qsa_metadata_triton(
        common,
        *_buffers(num_tokens),
        storage_block_size=2,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
        k_work_metadata_buffer=tri_k_work,
        request_capacity=num_reqs,
    )

    for name, got, want in zip(
        ("token_to_req", "logical_positions", "visible_blocks", "slot_mapping"),
        hip,
        tri,
    ):
        assert torch.equal(got, want), f"{name} differs from Triton"
    if hip_k_work is not None:
        assert torch.equal(hip_k_work, tri_k_work), (
            "k_work_metadata differs from Triton"
        )


def test_build_qsa_metadata_zero_tokens() -> None:
    common = _common([0], [0], 0)
    num_tokens = common.num_actual_tokens
    assert num_tokens == 0
    hip = qsa_indexer.build_qsa_metadata_rdna2(
        common, *_buffers(0), storage_block_size=2, compress_ratio=4
    )
    assert all(t.numel() == 0 for t in hip)


def test_build_qsa_metadata_dispatch_is_not_triton(monkeypatch) -> None:
    """On RDNA2 the dispatcher must resolve to the HIP builder, never Triton."""
    monkeypatch.setattr(qsa_indexer, "_qsa_metadata_impl", None)
    assert qsa_indexer._resolve_qsa_metadata_builder() is (
        qsa_indexer.build_qsa_metadata_rdna2
    )
    assert qsa_indexer._qsa_metadata_impl is None


def _run_raw_hip(
    common,
    *,
    num_reqs: int,
    num_mapped_tokens: int,
    num_tokens: int,
    storage_block_size: int = 2,
    compress_ratio: int = 4,
    circular_buffer_size: int = 0,
    with_k_work: bool = False,
):
    token_to_req, logical_positions, visible_blocks, slot_mapping = _buffers(num_tokens)
    slot_mapping.fill_(-77)
    k_work = _k_work(num_tokens, num_reqs, compress_ratio) if with_k_work else None
    max_num_work = 0 if k_work is None else int(k_work.shape[0])
    num_search_steps = max((num_reqs - 1).bit_length(), 1)
    request_scan_size = 1 << max((num_reqs - 1).bit_length(), 0)
    if request_scan_size < num_reqs:
        request_scan_size <<= 1
    work_search_steps = max((request_scan_size - 1).bit_length(), 1)
    torch.ops._rocm_C.build_qsa_metadata_rdna2(
        common.query_start_loc,
        common.seq_lens,
        common.slot_mapping,
        common.block_table_tensor,
        token_to_req,
        logical_positions,
        visible_blocks,
        slot_mapping,
        k_work,
        num_reqs,
        num_mapped_tokens,
        num_tokens,
        max_num_work,
        num_search_steps,
        work_search_steps,
        request_scan_size,
        storage_block_size,
        compress_ratio,
        circular_buffer_size,
    )
    return (token_to_req, logical_positions, visible_blocks, slot_mapping), k_work


@pytest.mark.parametrize(
    "query_lengths,seq_lens,num_padding",
    [
        ([1, 1, 1, 1, 1, 0, 0, 0], [17, 9, 33, 5, 12, 0, 0, 0], 3),
        ([5, 5, 5, 5, 5, 5, 0, 0], [21, 13, 37, 9, 16, 44, 0, 0], 10),
        ([4, 0, 6, 0], [10, 0, 12, 0], 5),
        ([0, 0, 0, 0], [0, 0, 0, 0], 4),
    ],
)
@pytest.mark.parametrize(
    "compress_ratio,circular_buffer_size",
    [(4, 0), (1, 8), (1, 0)],
)
@pytest.mark.parametrize("with_k_work", [False, True])
def test_build_qsa_metadata_on_device_num_mapped_tokens_parity(
    query_lengths: list[int],
    seq_lens: list[int],
    num_padding: int,
    compress_ratio: int,
    circular_buffer_size: int,
    with_k_work: bool,
) -> None:
    """Passing num_mapped_tokens < 0 reads query_start_loc[num_reqs] on device."""
    common = _common(query_lengths, seq_lens, num_padding)
    num_reqs = len(query_lengths)
    num_tokens = common.num_actual_tokens
    expected_mapped = int(common.query_start_loc[num_reqs])

    dyn_out, dyn_k_work = _run_raw_hip(
        common,
        num_reqs=num_reqs,
        num_mapped_tokens=-1,
        num_tokens=num_tokens,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
        with_k_work=with_k_work,
    )
    exp_out, exp_k_work = _run_raw_hip(
        common,
        num_reqs=num_reqs,
        num_mapped_tokens=expected_mapped,
        num_tokens=num_tokens,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
        with_k_work=with_k_work,
    )

    for got, want in zip(dyn_out, exp_out):
        assert torch.equal(got, want)
    if dyn_k_work is not None:
        assert torch.equal(dyn_k_work, exp_k_work)

    # Unmapped padded tail must carry unmapped sentinel values.
    if expected_mapped < num_tokens:
        assert torch.all(dyn_out[0][expected_mapped:] == 0)
        assert torch.all(dyn_out[1][expected_mapped:] == -1)
        assert torch.all(dyn_out[2][expected_mapped:] == 0)
        if circular_buffer_size > 0 or compress_ratio != 1:
            assert torch.all(dyn_out[3][expected_mapped:] == -1)
        else:
            assert torch.all(dyn_out[3] == -77)


def test_build_qsa_metadata_on_device_cudagraph_replay() -> None:
    """One captured graph adapts to changing active batch sizes via query_start_loc."""
    num_reqs = 8
    num_tokens = 8
    compress_ratio = 4
    storage_block_size = 2

    qsl = torch.zeros(num_reqs + 1, dtype=torch.int32, device=DEVICE)
    seq_lens = torch.zeros(num_reqs, dtype=torch.int32, device=DEVICE)
    common_slots = torch.arange(num_tokens, dtype=torch.int64, device=DEVICE)
    block_table = (
        torch.arange(num_reqs * 8, dtype=torch.int32, device=DEVICE)
        .reshape(num_reqs, 8)
        .add(1)
    )
    token_to_req, logical_positions, visible_blocks, slot_mapping = _buffers(num_tokens)
    k_work = _k_work(num_tokens, num_reqs, compress_ratio)
    max_num_work = int(k_work.shape[0])
    num_search_steps = max((num_reqs - 1).bit_length(), 1)
    request_scan_size = num_reqs
    work_search_steps = max((request_scan_size - 1).bit_length(), 1)

    def launch() -> None:
        torch.ops._rocm_C.build_qsa_metadata_rdna2(
            qsl,
            seq_lens,
            common_slots,
            block_table,
            token_to_req,
            logical_positions,
            visible_blocks,
            slot_mapping,
            k_work,
            num_reqs,
            -1,
            num_tokens,
            max_num_work,
            num_search_steps,
            work_search_steps,
            request_scan_size,
            storage_block_size,
            compress_ratio,
            0,
        )

    # Warmup and capture once.
    qsl.copy_(torch.arange(num_reqs + 1, dtype=torch.int32, device=DEVICE))
    seq_lens.copy_(torch.full((num_reqs,), 12, dtype=torch.int32, device=DEVICE))
    launch()
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()

    for active in (8, 7, 5, 1, 0):
        q_lens = [1] * active + [0] * (num_reqs - active)
        s_lens = [4 * (i + 2) for i in range(active)] + [0] * (num_reqs - active)
        ref_common = _common(q_lens, s_lens, num_tokens - active)
        qsl.copy_(ref_common.query_start_loc)
        seq_lens.copy_(ref_common.seq_lens)
        common_slots.copy_(ref_common.slot_mapping)
        block_table.copy_(ref_common.block_table_tensor)

        graph.replay()
        torch.accelerator.synchronize()

        exp_out, exp_k_work = _run_raw_hip(
            ref_common,
            num_reqs=num_reqs,
            num_mapped_tokens=active,
            num_tokens=num_tokens,
            compress_ratio=compress_ratio,
            circular_buffer_size=0,
            with_k_work=True,
        )
        got_out = (token_to_req, logical_positions, visible_blocks, slot_mapping)
        for got, want in zip(got_out, exp_out):
            assert torch.equal(got, want), f"mismatch at active={active}"
        assert torch.equal(k_work, exp_k_work), f"k_work mismatch at active={active}"

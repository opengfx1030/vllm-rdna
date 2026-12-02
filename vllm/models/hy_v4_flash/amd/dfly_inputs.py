# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-Triton RDNA2 HIP wrappers for DFly draft input prep and index reuse."""

import torch

from vllm import _custom_ops as ops
from vllm.v1.attention.backends.utils import PAD_SLOT_ID


def prepare_dfly_inputs(
    *,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    is_padding: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    active: torch.Tensor,
    source_rows: torch.Tensor,
    anchors: torch.Tensor,
    target_hidden_out: torch.Tensor,
    mrope_positions: torch.Tensor | None,
    draft_idx_mapping: torch.Tensor,
    out_temperature: torch.Tensor,
    out_seeds: torch.Tensor,
    target_query_start_loc: torch.Tensor,
    target_positions: torch.Tensor,
    idx_mapping: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    last_sampled: torch.Tensor,
    target_hidden: torch.Tensor,
    mrope_delta: torch.Tensor | None,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    max_model_len: torch.Tensor,
    mask_token_id: int,
    query_width: int,
    num_reqs: int,
    padded_batch: int,
) -> None:
    """Fill the query block of `padded_batch` requests via HIP kernels."""
    if num_reqs > 0:
        assert target_hidden.shape[-1] == target_hidden_out.shape[-1], (
            "DFly fusion requires the target's final hidden states"
        )
    ops.dfly_prepare_inputs_rdna2(
        input_ids,
        positions,
        is_padding,
        query_start_loc,
        seq_lens,
        active,
        source_rows,
        anchors,
        target_hidden_out,
        mrope_positions,
        draft_idx_mapping,
        out_temperature,
        out_seeds,
        target_query_start_loc,
        target_positions,
        idx_mapping,
        num_sampled,
        num_rejected,
        last_sampled,
        target_hidden,
        mrope_delta,
        temperature,
        seeds,
        max_model_len,
        int(mask_token_id),
        int(query_width),
        int(num_reqs),
        int(padded_batch),
    )


def write_dfly_query_slots(
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    active: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    max_model_len: torch.Tensor,
    query_width: int,
    padded_batch: int,
) -> None:
    ops.dfly_write_query_slots_rdna2(
        slot_mapping,
        positions,
        active,
        block_table,
        int(block_size),
        max_model_len,
        int(query_width),
        int(padded_batch),
        int(PAD_SLOT_ID),
    )


def build_dfly_reuse_indices(
    out: torch.Tensor,
    snapshots: torch.Tensor,
    layer_snapshot_slots: torch.Tensor,
    active: torch.Tensor,
    source_rows: torch.Tensor,
    anchors: torch.Tensor,
    target_topk: int,
    local_window: int,
    query_width: int,
    padded_batch: int,
) -> None:
    """Fill `out[layer, :padded_batch * query_width]` for every draft layer."""
    assert out.stride(-1) == 1 and snapshots.stride(-1) == 1
    ops.dfly_build_reuse_indices_rdna2(
        out,
        snapshots,
        layer_snapshot_slots,
        active,
        source_rows,
        anchors,
        int(target_topk),
        int(local_window),
        int(query_width),
        int(padded_batch),
    )

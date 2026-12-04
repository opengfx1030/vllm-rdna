# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unquantized checkpoints carry no tensor for the HC down/inject 16-row
alignment shard; the strict loader check must still accept the layer."""

import torch
from torch import nn

from vllm.models.qwen4_exp.amd.hyperconnection import (
    GatedResidual,
    HyperConnectionConfig,
    fill_hc_alignment_padding,
)


def test_hc_alignment_padding_is_zeroed_and_counted_loaded(dist_init):
    config = HyperConnectionConfig(
        hc_count=4, hidden_size=64, hc_lowrank=16, params_dtype=torch.float32
    )
    model = nn.Sequential(GatedResidual(config))
    hc = model[0]
    assert hc.pad_size == 12
    layer = hc.input_mix_weight_down_block_inject
    layer.weight.data.fill_(float("nan"))
    for shard in (0, 1):
        layer.validate_shard_id(shard, layer.weight)
    assert layer.pop_missing_shards() == ["weight.2"]

    for shard in (0, 1):
        layer.validate_shard_id(shard, layer.weight)
    fill_hc_alignment_padding(model)

    assert layer.pop_missing_shards() == []
    assert torch.all(layer.weight[-hc.pad_size :] == 0)

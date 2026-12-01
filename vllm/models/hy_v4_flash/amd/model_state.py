# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runner model state for HYV4-Flash on RDNA2 (zero Triton lookback gather)."""

from __future__ import annotations

import torch

from vllm import _custom_ops as ops
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.states import RequestState


class HYV4FlashModelState(DeepseekV41ModelState):
    def _fill_lookback(self, input_batch: InputBatch, req_states: RequestState) -> None:
        window = self.lookback_token_ids
        assert window is not None
        positions = input_batch.positions
        if positions.dim() == 2:
            positions = positions[0]
        ops.gather_lookback_rdna2(
            window,
            input_batch.idx_mapping.to(torch.int32),
            input_batch.query_start_loc.to(torch.int32),
            positions.to(torch.int32),
            req_states.all_token_ids.gpu,
            input_batch.idx_mapping.shape[0],
        )

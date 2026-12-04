# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HI2 v5.0 signed ``int8row`` PLE storage for pinned-host/UVA embeddings."""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any

import torch
from safetensors import safe_open
from torch import nn

from vllm.model_executor.utils import set_weight_attrs
from vllm.triton_utils import tl, triton

from .ngram_embedding import Qwen4ExpPLEEmbeddingMethod


class Qwen4ExpPLEHI2V5Int8RowEmbeddingMethod(Qwen4ExpPLEEmbeddingMethod):
    """Store HI2 v5 ``int8row`` PLE rows + fp16 row scales and decode on lookup."""

    lookup_dequantizes = True
    CHUNK_ROWS = 65536

    def __init__(self, payload: dict[str, Any]) -> None:
        required = {"prefix", "rows", "width", "shards"}
        if not isinstance(payload, dict) or not required.issubset(payload):
            raise ValueError("invalid HI2 v5 int8row PLE payload descriptor")
        self.prefix = str(payload["prefix"])
        self.rows = int(payload["rows"])
        self.width = int(payload["width"])
        self.shards: list[dict[str, Any]] = list(payload["shards"])
        if self.rows <= 0 or self.width <= 0 or not self.shards:
            raise ValueError("invalid HI2 v5 int8row PLE payload bounds")

    def create_weights(
        self,
        layer: Any,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, params_dtype, extra_weight_attrs
        if input_size_per_partition != self.width:
            raise ValueError(
                f"HI2 v5 int8row width {self.width} != PLE embedding width "
                f"{input_size_per_partition}"
            )
        n = sum(output_partition_sizes)
        for name, cols, dtype in (
            ("weight", self.width, torch.int8),
            ("weight_scale", 1, torch.float16),
        ):
            param = nn.Parameter(
                layer.allocate_embedding_weight(n, cols, dtype), requires_grad=False
            )
            set_weight_attrs(param, {"input_dim": 1, "output_dim": 0})
            layer.register_parameter(name, param)

    def process_weights_after_loading(self, layer: Any) -> None:
        start = int(layer.shard_indices.org_vocab_start_index)
        end = int(layer.shard_indices.org_vocab_end_index)
        if not (0 <= start <= end <= self.rows):
            raise ValueError(
                f"HI2 v5 PLE rank range [{start}, {end}) exceeds table rows {self.rows}"
            )
        count = end - start
        if layer.weight.shape[0] < count or layer.weight.shape[1] != self.width:
            raise ValueError("allocated HI2 v5 PLE weight storage mismatch")
        if layer.weight_scale.shape[0] < count:
            raise ValueError("allocated HI2 v5 PLE scale storage mismatch")

        layer.weight.data.zero_()
        layer.weight_scale.data.zero_()
        if count == 0:
            return
        dst_i8 = layer.weight.data.view(torch.int8)
        dst_sc = layer.weight_scale.data.view(torch.float16).view(-1)

        with ExitStack() as stack:
            handles: dict[str, Any] = {}

            def _open(path: str) -> Any:
                h = handles.get(path)
                if h is None:
                    h = stack.enter_context(
                        safe_open(path, framework="pt", device="cpu")
                    )
                    handles[path] = h
                return h

            for sh in self.shards:
                sh_start = int(sh["start"])
                sh_rows = int(sh["rows"])
                sh_end = sh_start + sh_rows
                ov0 = max(start, sh_start)
                ov1 = min(end, sh_end)
                if ov0 >= ov1:
                    continue
                src_r0 = ov0 - sh_start
                n_ov = ov1 - ov0
                dst_r0 = ov0 - start

                sc_slice = _open(sh["scale_file"]).get_slice(sh["scale_key"])
                dst_sc[dst_r0 : dst_r0 + n_ov].copy_(
                    sc_slice[src_r0 : src_r0 + n_ov].to(torch.float16).reshape(-1)
                )

                i8_slice = _open(sh["i8_file"]).get_slice(sh["i8_key"])
                for c0 in range(0, n_ov, self.CHUNK_ROWS):
                    cnt = min(self.CHUNK_ROWS, n_ov - c0)
                    dst_i8[dst_r0 + c0 : dst_r0 + c0 + cnt].copy_(
                        i8_slice[src_r0 + c0 : src_r0 + c0 + cnt].to(torch.int8)
                    )

    def lookup_dtype(self, layer: Any) -> torch.dtype:
        return layer.params_dtype

    def embedding(self, layer: Any, input_: torch.Tensor) -> torch.Tensor:
        i8 = layer.weight[input_].to(torch.float32)
        sc = layer.weight_scale[input_].to(torch.float32)
        return (i8 * sc).to(layer.params_dtype)

    def dequantize(
        self, layer: Any, embeddings: torch.Tensor, output_dtype: torch.dtype
    ) -> torch.Tensor:
        del layer
        return embeddings.to(output_dtype)

    def lookup_from_pinned(
        self, layer: Any, ids: torch.Tensor, output: torch.Tensor
    ) -> None:
        _lookup_hi2v5_int8row_from_pinned[(ids.numel(),)](
            layer._uva_weight,
            layer._uva_scale.view(torch.float16),
            ids,
            output,
            self.width,
            int(layer.shard_indices.org_vocab_start_index),
            int(layer.shard_indices.org_vocab_end_index),
            BLOCK_D=triton.next_power_of_2(self.width),
        )


@triton.jit
def _lookup_hi2v5_int8row_from_pinned(
    weight_ptr,
    scale_ptr,
    ids_ptr,
    output_ptr,
    WIDTH: tl.constexpr,
    START: tl.constexpr,
    END: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(ids_ptr + row).to(tl.int64)
    in_range = (token >= START) & (token < END)
    local = tl.where(in_range, token - START, 0)
    d = tl.arange(0, BLOCK_D)
    mask = in_range & (d < WIDTH)
    i8 = tl.load(weight_ptr + local * WIDTH + d, mask=mask, other=0).to(tl.float32)
    sc = tl.load(scale_ptr + local, mask=in_range, other=0.0).to(tl.float32)
    vals = tl.where(mask, i8 * sc, 0.0)
    tl.store(output_ptr + row * WIDTH + d, vals, mask=d < WIDTH)

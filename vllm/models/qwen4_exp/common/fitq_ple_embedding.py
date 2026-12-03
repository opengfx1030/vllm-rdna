# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed FITQ ``int8row`` PLE storage for pinned-host/UVA embeddings."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
from torch import nn

from vllm.model_executor.utils import set_weight_attrs
from vllm.triton_utils import tl, triton

from .ngram_embedding import Qwen4ExpPLEEmbeddingMethod


class Qwen4ExpPLEFITQInt8RowEmbeddingMethod(Qwen4ExpPLEEmbeddingMethod):
    """Store FITQ ``int8row`` PLE bytes + fp16 row scales and decode on lookup."""

    lookup_dequantizes = True
    CHUNK_ROWS = 65536

    def __init__(self, payload: dict[str, Any]) -> None:
        required = {"path", "rows", "width", "shards"}
        if not isinstance(payload, dict) or set(payload) != required:
            raise ValueError("invalid FITQ int8row PLE payload descriptor")
        self.path = os.fspath(payload["path"])
        self.rows = int(payload["rows"])
        self.width = int(payload["width"])
        self.shards: list[dict[str, int]] = list(payload["shards"])
        if self.rows <= 0 or self.width <= 0 or not self.shards:
            raise ValueError("invalid FITQ int8row PLE payload bounds")
        if not os.path.isfile(self.path):
            raise FileNotFoundError(f"FITQ file missing for PLE: {self.path}")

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
                f"FITQ int8row width {self.width} != PLE embedding width "
                f"{input_size_per_partition}"
            )
        n = sum(output_partition_sizes)
        for name, cols, dtype in (
            ("weight", self.width, torch.uint8),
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
                f"FITQ PLE rank range [{start}, {end}) exceeds table rows {self.rows}"
            )
        count = end - start
        if layer.weight.shape[0] < count or layer.weight.shape[1] != self.width:
            raise ValueError("allocated FITQ PLE weight storage mismatch")
        if layer.weight_scale.shape[0] < count:
            raise ValueError("allocated FITQ PLE scale storage mismatch")

        layer.weight.data.zero_()
        layer.weight_scale.data.zero_()
        dst_u8 = layer.weight.data.view(torch.uint8)
        dst_sc = layer.weight_scale.data.view(torch.float16).view(-1)

        with open(self.path, "rb", buffering=0) as f:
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

                # Read scales for overlapping rows
                sc_bytes = n_ov * 2
                f.seek(int(sh["scale_off"]) + src_r0 * 2)
                sc_raw = f.read(sc_bytes)
                if len(sc_raw) != sc_bytes:
                    raise ValueError("truncated FITQ PLE scale read")
                dst_sc[dst_r0 : dst_r0 + n_ov].copy_(
                    torch.from_numpy(np.frombuffer(sc_raw, dtype="<u2").copy()).view(
                        torch.float16
                    )
                )

                # Read u8 rows in bounded chunks
                for c0 in range(0, n_ov, self.CHUNK_ROWS):
                    cnt = min(self.CHUNK_ROWS, n_ov - c0)
                    nbytes = cnt * self.width
                    f.seek(int(sh["u8_off"]) + (src_r0 + c0) * self.width)
                    buf = f.read(nbytes)
                    if len(buf) != nbytes:
                        raise ValueError("truncated FITQ PLE u8 read")
                    dst_u8[dst_r0 + c0 : dst_r0 + c0 + cnt].copy_(
                        torch.frombuffer(bytearray(buf), dtype=torch.uint8).view(
                            cnt, self.width
                        )
                    )

    def lookup_dtype(self, layer: Any) -> torch.dtype:
        return layer.params_dtype

    def embedding(self, layer: Any, input_: torch.Tensor) -> torch.Tensor:
        u8 = layer.weight[input_].to(torch.float32)
        sc = layer.weight_scale[input_].to(torch.float32)
        return ((u8 - 128.0) * sc).to(layer.params_dtype)

    def dequantize(
        self, layer: Any, embeddings: torch.Tensor, output_dtype: torch.dtype
    ) -> torch.Tensor:
        del layer, output_dtype
        return embeddings

    def lookup_from_pinned(
        self, layer: Any, ids: torch.Tensor, output: torch.Tensor
    ) -> None:
        _lookup_fitq_int8row_from_pinned[(ids.numel(),)](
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
def _lookup_fitq_int8row_from_pinned(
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
    u8 = tl.load(weight_ptr + local * WIDTH + d, mask=mask, other=128).to(tl.float32)
    sc = tl.load(scale_ptr + local, mask=in_range, other=0.0).to(tl.float32)
    vals = tl.where(mask, (u8 - 128.0) * sc, 0.0)
    tl.store(output_ptr + row * WIDTH + d, vals, mask=d < WIDTH)

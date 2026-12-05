# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HI2 v5.0 (``hi2v5``) signed ``int8row`` embedding method."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform


def _int8row_lookup_available() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx10x

    return (
        on_gfx10x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "hi2v5_int8row_lookup_rdna2")
    )


class HI2V5Int8RowEmbeddingMethod(QuantizeMethodBase):
    """Per-row signed symmetric ``int8row`` lookup for ``VocabParallelEmbedding``."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del (
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            extra_weight_attrs,
        )
        n_part = int(layer.num_embeddings_per_partition)
        emb_dim = int(layer.embedding_dim)
        layer.params_dtype = params_dtype

        row_i8 = torch.nn.Parameter(
            torch.zeros((n_part, emb_dim), dtype=torch.int8),
            requires_grad=False,
        )
        row_sc = torch.nn.Parameter(
            torch.zeros((n_part,), dtype=torch.float16),
            requires_grad=False,
        )
        set_weight_attrs(
            row_i8, {"weight_loader": self._make_loader(layer, is_scale=False)}
        )
        set_weight_attrs(
            row_sc, {"weight_loader": self._make_loader(layer, is_scale=True)}
        )
        layer.register_parameter("hi2v5_row_i8", row_i8)
        layer.register_parameter("hi2v5_row_scale", row_sc)

    @staticmethod
    def _make_loader(layer: torch.nn.Module, *, is_scale: bool):
        def loader(param: torch.nn.Parameter, loaded_weight: torch.Tensor) -> None:
            si = layer.shard_indices
            org_start = int(si.org_vocab_start_index)
            org_end = int(si.org_vocab_end_index)
            org_len = max(0, org_end - org_start)
            src = loaded_weight.reshape(-1) if is_scale else loaded_weight
            expected = (
                (int(layer.org_vocab_size),)
                if is_scale
                else (
                    int(layer.org_vocab_size),
                    int(layer.embedding_dim),
                )
            )
            if tuple(src.shape) != expected:
                raise ValueError(
                    f"HI2V5Int8RowEmbeddingMethod: expected shape {expected}, "
                    f"got {tuple(src.shape)}"
                )
            if org_len > 0:
                param.data[:org_len].copy_(
                    src[org_start:org_end].to(device=param.device, dtype=param.dtype)
                )
            if org_len < param.shape[0]:
                param.data[org_len:].zero_()

        return loader

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        flat_ids = input_.reshape(-1).contiguous()
        emb_dim = int(layer.embedding_dim)
        if (
            _int8row_lookup_available()
            and layer.params_dtype == torch.float16
            and input_.is_cuda
            and layer.hi2v5_row_i8.is_cuda
            and flat_ids.dtype in (torch.int32, torch.int64)
        ):
            out = torch.empty(
                (flat_ids.numel(), emb_dim),
                dtype=torch.float16,
                device=input_.device,
            )
            ops.hi2v5_int8row_lookup_rdna2(
                layer.hi2v5_row_i8,
                layer.hi2v5_row_scale,
                flat_ids,
                out,
                0,
                -1,
            )
            return out.view(*input_.shape, emb_dim)

        flat_ids_l = flat_ids.long()
        rows = F.embedding(flat_ids_l, layer.hi2v5_row_i8)
        scales = layer.hi2v5_row_scale.index_select(0, flat_ids_l).unsqueeze(-1)
        out = (rows.to(torch.float32) * scales.to(torch.float32)).to(layer.params_dtype)
        return out.view(*input_.shape, emb_dim)

    def tie_weights(
        self, lm_head: torch.nn.Module, embed_tokens: torch.nn.Module
    ) -> None:
        del lm_head, embed_tokens
        raise NotImplementedError(
            "HI2V5Int8RowEmbeddingMethod does not support weight tying"
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer, x, bias
        raise NotImplementedError(
            "HI2V5Int8RowEmbeddingMethod only supports embedding lookup"
        )

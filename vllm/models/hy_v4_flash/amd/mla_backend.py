# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA2 Wave32 sparse & sliding-window FP16/BF16 MLA backend for HYV4 Flash."""

from typing import TYPE_CHECKING, ClassVar

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.config.cache import CacheDType
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionLayer,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseBackend

if TYPE_CHECKING:
    from vllm.model_executor.layers.linear import ColumnParallelLinear


class RDNA2FlashSparseMetadataBuilder(
    SparseMLACommonMetadataBuilder[SparseMLACommonMetadata]
):
    metadata_cls = SparseMLACommonMetadata
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        layer = vllm_config.compilation_config.static_forward_context[layer_names[0]]
        assert layer.topk_buffer_width is not None
        self.topk_tokens = layer.topk_buffer_width


class RDNA2FlashSparseImpl(SparseMLACommonImpl[SparseMLACommonMetadata]):
    supports_shardq: ClassVar[bool] = False

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        qk_head_dim: int,
        v_head_dim: int,
        kv_b_proj: "ColumnParallelLinear",
        indexer: object | None = None,
        topk_indices_buffer: torch.Tensor | None = None,
        index_group_builder=None,
        q_pad_num_heads: int | None = None,
        **mla_args,
    ) -> None:
        sinks: torch.Tensor | None = mla_args.pop("sinks", None)
        super().__init__(
            num_heads=num_heads,
            head_size=head_size,
            scale=scale,
            num_kv_heads=num_kv_heads,
            alibi_slopes=alibi_slopes,
            sliding_window=sliding_window,
            kv_cache_dtype=kv_cache_dtype,
            logits_soft_cap=logits_soft_cap,
            attn_type=attn_type,
            kv_sharing_target_layer_name=kv_sharing_target_layer_name,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            qk_head_dim=qk_head_dim,
            v_head_dim=v_head_dim,
            kv_b_proj=kv_b_proj,
            indexer=indexer,
            topk_indices_buffer=topk_indices_buffer,
            index_group_builder=index_group_builder,
            q_pad_num_heads=q_pad_num_heads,
        )
        # Skip SparseMLAIndexGroup conversion: RDNA2 indexes block_table directly.
        self.index_group = None
        if sinks is None:
            raise ValueError("HYV4 Flash sparse MLA on RDNA2 requires sinks")
        if sinks.dtype != torch.float32 or sinks.shape != (num_heads,):
            raise ValueError(
                f"Expected float32 sinks of shape ({num_heads},), got "
                f"{tuple(sinks.shape)} ({sinks.dtype})"
            )
        self.sinks = sinks
        self.sliding_window = sliding_window or 0

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: SparseMLACommonMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del layer
        if isinstance(q, tuple):
            q_nope, q_pe = q
        else:
            q_nope, q_pe = q.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        num_tokens = q_nope.shape[0]
        if self.sliding_window > 0:
            topk = None
        else:
            assert self.topk_indices_buffer is not None
            topk_start = attn_metadata.topk_start
            topk = self.topk_indices_buffer[topk_start : topk_start + num_tokens]
        assert attn_metadata.seq_lens is not None
        out = ops.sparse_mla_fp16_rdna2(
            q_nope,
            q_pe,
            kv_c_and_k_pe_cache,
            attn_metadata.block_table,
            attn_metadata.query_start_loc,
            attn_metadata.seq_lens,
            topk,
            self.sinks,
            float(self.scale),
            int(self.sliding_window),
            int(attn_metadata.num_actual_tokens),
        )
        return out, None


class RDNA2FlashSparseBackend(FlashMLASparseBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
    ]

    @staticmethod
    def get_name() -> str:
        return "RDNA2_FLASHMLA_SPARSE"

    @staticmethod
    def get_builder_cls() -> type[RDNA2FlashSparseMetadataBuilder]:  # type: ignore[override]
        return RDNA2FlashSparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type[RDNA2FlashSparseImpl]:  # type: ignore[override]
        return RDNA2FlashSparseImpl

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [64, MultipleOf(64)]

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [576]

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_pcp(cls) -> bool:
        return False

    @classmethod
    def supports_dcp(cls) -> bool:
        return False

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if head_size != 576:
            return f"RDNA2_FLASHMLA_SPARSE requires head_size 576, got {head_size}"
        if dtype not in cls.supported_dtypes:
            return f"RDNA2_FLASHMLA_SPARSE does not support dtype {dtype}"
        if kv_cache_dtype not in (None, "auto", "float16", "bfloat16"):
            return (
                "RDNA2_FLASHMLA_SPARSE requires fp16/bf16 KV cache, "
                f"got {kv_cache_dtype}"
            )
        return None


class RDNA2FlashSWABackend(RDNA2FlashSparseBackend):
    @staticmethod
    def get_name() -> str:
        return "RDNA2_FLASHMLA_SWA"

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True


class FlashWindowNoopIndexer(nn.Module):
    """Lightweight placeholder indexer for SWA layers.

    `sparse_mla_fp16_rdna2` computes causal window coordinates inline when
    `sliding_window > 0`, eliminating the `_window_indices_kernel` launch and
    global index conversion completely.
    """

    def __init__(self, window: int, topk_indices_buffer: torch.Tensor):
        super().__init__()
        self.window = window
        self.topk_indices_buffer = topk_indices_buffer

    def forward(self, hidden_states, q_c, positions, rope=None):
        return self.topk_indices_buffer[: hidden_states.shape[0]]

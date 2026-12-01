# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA2 Wave32 HYV4-Flash MLA attention (sparse IndexPool + inline SWA)."""

from copy import deepcopy

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    eager_break_during_capture,
)
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
from vllm.models.hy_v4_flash.configs import SLIDING_ATTENTION

from .compressed_indexer import FlashCompressedIndexer
from .mla_backend import (
    FlashWindowNoopIndexer,
    RDNA2FlashSparseBackend,
    RDNA2FlashSWABackend,
)


class HYV4FlashCaptureScratch:
    """Shared persistent scratch buffers for breakable CUDA graph captures.

    Allocated once outside graph pools so eager breaks in RDNA2 attention do not
    hold strong references to fresh graph-pool allocations across all 48 layers.
    """

    def __init__(
        self,
        max_tokens: int,
        hidden_size: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        max_q_elems: int,
        max_out_elems: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        self.max_tokens = max_tokens
        self.dtype = dtype
        self._h = torch.empty((max_tokens, hidden_size), dtype=dtype, device=device)
        self._qc = torch.empty((max_tokens, q_lora_rank), dtype=dtype, device=device)
        self._q = torch.empty(max_tokens * max_q_elems, dtype=dtype, device=device)
        self._kvc = torch.empty((max_tokens, kv_lora_rank), dtype=dtype, device=device)
        self._kpe = torch.empty(
            (max_tokens, 1, qk_rope_head_dim), dtype=dtype, device=device
        )
        self._out = torch.empty(max_tokens * max_out_elems, dtype=dtype, device=device)

    def views(
        self,
        num_tokens: int,
        num_local_heads: int,
        qk_head_dim: int,
        v_head_dim: int,
    ) -> tuple[torch.Tensor, ...]:
        s_h = self._h[:num_tokens]
        s_qc = self._qc[:num_tokens]
        s_q = self._q[: num_tokens * num_local_heads * qk_head_dim].view(
            num_tokens, num_local_heads, qk_head_dim
        )
        s_kvc = self._kvc[:num_tokens]
        s_kpe = self._kpe[:num_tokens]
        s_out = self._out[: num_tokens * num_local_heads * v_head_dim].view(
            num_tokens, num_local_heads * v_head_dim
        )
        return s_h, s_qc, s_q, s_kvc, s_kpe, s_out


class HYV4FlashAttention(nn.Module):
    def __init__(
        self,
        vllm_config,
        config,
        layer_idx,
        topk_indices_buffer,
        prefix,
        capture_scratch: HYV4FlashCaptureScratch | None = None,
    ):
        super().__init__()
        self.is_window_layer = config.layer_types[layer_idx] == SLIDING_ATTENTION
        self.config = deepcopy(config)
        self.config.rope_parameters = config.rope_for_layer(layer_idx)
        self.hidden_size = config.hidden_size
        self.layer_idx = self.layer_id = layer_idx
        self.prefix = prefix
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.max_position_embeddings = vllm_config.model_config.max_model_len
        self.num_heads = (
            config.swa_num_attention_heads
            if self.is_window_layer
            else config.num_attention_heads
        )
        self.num_local_heads = self.num_heads // get_tensor_model_parallel_world_size()
        self.qk_nope_head_dim = (
            config.swa_qk_nope_head_dim
            if self.is_window_layer
            else config.qk_nope_head_dim
        )
        self.qk_rope_head_dim = (
            config.swa_qk_rope_head_dim
            if self.is_window_layer
            else config.qk_rope_head_dim
        )
        self.v_head_dim = (
            config.swa_v_head_dim if self.is_window_layer else config.v_head_dim
        )
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.scaling = self.qk_head_dim**-0.5
        self.is_sparse = self.create_indexer = True
        self.skip_topk = self.external_topk = False
        self.topk_snapshot = None
        self._capture_scratch = capture_scratch
        self.gated_mla = config.gated_mla
        self.learnable_sink = config.learnable_sink

        if self.kv_lora_rank != 512 or self.qk_rope_head_dim != 64:
            raise ValueError("Flash sparse MLA requires latent512 + rotary64 KV")
        if (
            not config.learnable_sink
            or not config.gated_mla
            or config.gating_type != "elementwise"
        ):
            raise ValueError("Flash requires learnable sinks and elementwise gated MLA")
        if any(
            getattr(config, name, None) is not None
            for name in ("gate_lora_rank", "o_lora_rank")
        ):
            raise ValueError("Flash requires direct gate/output projections")

        quant = vllm_config.quant_config
        self.q_a_proj = ReplicatedLinear(
            config.hidden_size,
            self.q_lora_rank,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_a_proj",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_a_proj_with_mqa",
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, config.rms_norm_eps)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.linear_gate = ColumnParallelLinear(
            config.hidden_size,
            self.num_heads * self.v_head_dim,
            bias=False,
            quant_config=quant,
            prefix=f"{prefix}.linear_gate",
        )
        has_post_proj_norm = config.sandwich_norm and (
            self.is_window_layer or not config.dsa_skip_attn_post_norm
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant,
            reduce_results=not has_post_proj_norm,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            self.qk_rope_head_dim,
            max_position=self.max_position_embeddings,
            rope_parameters=self.config.rope_parameters,
            is_neox_style=False,
        )
        self.indexer = (
            FlashWindowNoopIndexer(config.sliding_window, topk_indices_buffer)
            if self.is_window_layer
            else FlashCompressedIndexer(
                vllm_config, self.config, topk_indices_buffer, f"{prefix}.indexer"
            )
        )
        self.topk_indices_buffer = self.indexer.topk_indices_buffer
        self.learnable_sink_param = make_attention_sink(
            self.num_local_heads, torch.float32
        )
        self._force_sparse_mqa()
        self.mla_attn = MLAAttention(
            num_heads=self.num_local_heads,
            scale=self.scaling,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            cache_config=vllm_config.cache_config,
            quant_config=quant,
            prefix=f"{prefix}.attn",
            kv_b_proj=self.kv_b_proj,
            use_sparse=True,
            indexer=self.indexer,
            topk_indices_buffer=self.indexer.topk_indices_buffer,
            attn_backend=RDNA2FlashSWABackend
            if self.is_window_layer
            else RDNA2FlashSparseBackend,
            sliding_window=config.sliding_window if self.is_window_layer else None,
            sinks=self.learnable_sink_param,
        )
        self.post_proj_norm = (
            RMSNorm(config.hidden_size, config.rms_norm_eps)
            if has_post_proj_norm
            else None
        )

    @staticmethod
    def _force_sparse_mqa() -> None:
        attn_cfg = get_current_vllm_config().attention_config
        if not attn_cfg.sparse_mla_force_mqa:
            attn_cfg.sparse_mla_force_mqa = True

    @eager_break_during_capture
    def _indexer_and_attn(
        self,
        hidden_states: torch.Tensor,
        q_c: torch.Tensor,
        positions: torch.Tensor,
        q: torch.Tensor,
        kv_c: torch.Tensor,
        k_pe: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        if not self.is_window_layer:
            self.indexer(hidden_states, q_c, positions, self.rotary_emb)
            if self.topk_snapshot is not None:
                num_rows = hidden_states.shape[0]
                self.topk_snapshot[:num_rows].copy_(self.topk_indices_buffer[:num_rows])
        out.copy_(
            self.mla_attn(
                q,
                kv_c,
                k_pe,
                output_shape=out.shape,
            )
        )

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        q_c = self.q_a_layernorm(self.q_a_proj(hidden_states)[0])
        kv = self.kv_a_proj_with_mqa(hidden_states)[0]
        q = self.q_b_proj(q_c)[0].view(-1, self.num_local_heads, self.qk_head_dim)
        kv_c, k_pe = kv.split((self.kv_lora_rank, self.qk_rope_head_dim), -1)
        kv_c = self.kv_a_layernorm(kv_c)
        q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
            positions, q[..., self.qk_nope_head_dim :], k_pe.unsqueeze(1)
        )
        if llama_4_scaling is not None:
            q *= llama_4_scaling
        n_tokens = hidden_states.shape[0]
        if (
            self._capture_scratch is not None
            and BreakableCUDAGraphCapture.is_active()
            and n_tokens <= self._capture_scratch.max_tokens
            and hidden_states.dtype == self._capture_scratch.dtype
        ):
            s_h, s_qc, s_q, s_kvc, s_kpe, s_out = self._capture_scratch.views(
                n_tokens, self.num_local_heads, self.qk_head_dim, self.v_head_dim
            )
            s_h.copy_(hidden_states)
            if not self.is_window_layer:
                s_qc.copy_(q_c)
            s_q.copy_(q)
            s_kvc.copy_(kv_c)
            s_kpe.copy_(k_pe)
            del q_c, kv, q, kv_c, k_pe
            self._indexer_and_attn(s_h, s_qc, positions, s_q, s_kvc, s_kpe, s_out)
            gate = self.linear_gate(s_h)[0]
            out = ops.sigmoid_gate_mul_rdna2(s_out, gate)
        else:
            out = torch.empty(
                (n_tokens, self.num_local_heads * self.v_head_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            self._indexer_and_attn(hidden_states, q_c, positions, q, kv_c, k_pe, out)
            gate = self.linear_gate(hidden_states)[0]
            out = ops.sigmoid_gate_mul_rdna2(out, gate)
        out = self.o_proj(out)[0]
        if self.post_proj_norm is None:
            return out
        normed = fused_allreduce_rms_norm(out, None, self.post_proj_norm)
        return normed[0] if isinstance(normed, tuple) else normed

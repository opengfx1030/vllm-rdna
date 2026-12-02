# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA2 Wave32 Flash IndexPool indexer (zero Triton on hot path)."""

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm import envs
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.utils.math_utils import cdiv

from .indexpool_cache import POOL_PAGE_SIZE, IndexPoolCache, IndexPoolMetadata

INDEX_DIM = 128
_ROPE_DIM = 64
_HALF = 32
_INVERSE_FREQUENCIES: dict[tuple[float, torch.device], torch.Tensor] = {}


def _rope_args(positions: torch.Tensor, parameters: dict, device: torch.device):
    if parameters.get("rope_type", "default") != "default":
        raise ValueError("Flash IndexPool currently requires default RoPE")
    theta = float(parameters.get("rope_theta", 10000.0))
    key = (theta, device)
    inv_freq = _INVERSE_FREQUENCIES.get(key)
    if inv_freq is None or inv_freq.device != device:
        inv_freq = theta ** (
            -torch.arange(0, _ROPE_DIM, 2, device=device, dtype=torch.float32)
            / _ROPE_DIM
        )
        _INVERSE_FREQUENCIES[key] = inv_freq
    three = positions.ndim == 2
    section = parameters.get("mrope_section") if three else (0, 0, 0)
    if three and (positions.shape[0] != 3 or section is None or sum(section) != _HALF):
        raise ValueError("IndexPool requires valid three-axis MRoPE sections")
    assert section is not None
    return (
        inv_freq,
        three,
        bool(parameters.get("mrope_interleaved", True)),
        int(section[0]),
        int(section[1]),
        int(section[2]),
    )


def _compute_logits_budget(max_logits_mb: int) -> int:
    # indexpool_expand_groups_rdna2 allocates int64 keys (8 B) + topk scratch
    # (~8 B) alongside fp32 logits (4 B) = ~20 B per scored (row, group) entry.
    return max(
        POOL_PAGE_SIZE * 1024,
        int(max_logits_mb) * 1024 * 1024 // 20,
    )


class FlashCompressedIndexer(nn.Module):
    def __init__(self, vllm_config, config, topk_indices_buffer, prefix):
        super().__init__()
        self.ratio = config.compressed_indexer_compress_ratio
        self.group_budget = config.compressed_indexer_group_topk - 1
        self.num_heads = config.compressed_indexer_num_attention_heads
        if not 1 <= self.num_heads <= 64:
            raise ValueError("IndexPool requires 1..64 scoring heads")
        if config.qk_rope_head_dim != 64:
            raise ValueError("IndexPool kernels require a 64-dim rotary tail")
        self.rope_parameters = config.rope_parameters
        self.eps = config.rms_norm_eps
        self.topk_indices_buffer = topk_indices_buffer
        self.max_model_len = vllm_config.model_config.max_model_len
        self.logits_budget = _compute_logits_budget(
            envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB
        )
        for name, input_size, output_size in (
            ("query_projection", config.q_lora_rank, self.num_heads * INDEX_DIM),
            ("head_weight_projection", config.hidden_size, self.num_heads),
            ("token_key_projection", config.hidden_size, INDEX_DIM),
        ):
            setattr(
                self,
                name,
                ReplicatedLinear(
                    input_size,
                    output_size,
                    bias=False,
                    quant_config=vllm_config.quant_config,
                    prefix=f"{prefix}.{name}",
                ),
            )
        self.token_key_norm = RMSNorm(INDEX_DIM, eps=self.eps)
        self.key_value_projection = nn.Linear(
            INDEX_DIM, INDEX_DIM, bias=False, dtype=torch.float32
        )
        self.key_gate_projection = nn.Linear(
            INDEX_DIM, INDEX_DIM, bias=False, dtype=torch.float32
        )
        self.key_norm = nn.RMSNorm(INDEX_DIM, eps=self.eps, dtype=torch.float32)
        self.intra_group_ape = nn.Parameter(
            torch.empty(self.ratio, INDEX_DIM, dtype=torch.float32)
        )
        self.k_cache = IndexPoolCache(
            f"{prefix}.k_cache", vllm_config.cache_config, self.ratio
        )
        self.tail_cache = IndexPoolCache(
            f"{prefix}.tail_cache",
            vllm_config.cache_config,
            self.ratio,
            tail=True,
        )
        self.padded_heads = 16 if self.num_heads <= 16 else 64
        self._hw_weight_f32: torch.Tensor | None = None
        self._hw_weight_version: int = -1

    def forward(self, hidden_states, q_c, positions, rope=None):
        output = self.topk_indices_buffer[: hidden_states.shape[0]]
        output.fill_(-1)
        metadata = get_forward_context().attn_metadata
        if metadata is None:
            return output
        if not isinstance(metadata, dict):
            raise TypeError("IndexPool requires per-layer metadata")
        km = metadata[self.k_cache.prefix]
        tm = metadata[self.tail_cache.prefix]
        if not isinstance(km, IndexPoolMetadata) or not isinstance(
            tm, IndexPoolMetadata
        ):
            raise TypeError("IndexPool cache metadata has an incompatible type")
        tokens = km.num_actual_tokens
        if tokens == 0 or km.seq_lens.numel() == 0:
            return output

        keys = self.token_key_norm(self.token_key_projection(hidden_states)[0])
        cache, tail = self.k_cache.kv_cache, self.tail_cache.kv_cache
        inv_freq, three, interleaved, s0, s1, s2 = _rope_args(
            positions, self.rope_parameters, hidden_states.device
        )

        (
            raw,
            group_positions,
            group_owner,
            groups,
            group_live,
            owner,
            logical,
            upper,
            live,
        ) = ops.indexpool_prepare_groups_rdna2(
            keys,
            positions,
            tail,
            tm.block_table,
            km.query_start_loc,
            km.seq_lens,
            tokens,
            self.ratio,
        )

        if raw.shape[0]:
            if hasattr(torch.ops._rocm_C, "hy4_linear_f32_rdna2"):
                raw_2d = raw.view(-1, INDEX_DIM)
                kv_proj = ops.hy4_linear_f32_rdna2(
                    raw_2d, self.key_value_projection.weight
                ).view(*raw.shape[:-1], INDEX_DIM)
                kg_proj = ops.hy4_linear_f32_rdna2(
                    raw_2d, self.key_gate_projection.weight
                ).view(*raw.shape[:-1], INDEX_DIM)
            else:
                raw_f32 = raw.float()
                kv_proj = self.key_value_projection(raw_f32)
                kg_proj = self.key_gate_projection(raw_f32)
            ops.indexpool_pool_quantize_write_rdna2(
                kv_proj,
                kg_proj,
                self.intra_group_ape,
                self.key_norm.weight,
                float(self.eps),
                group_positions,
                inv_freq,
                cache,
                km.block_table,
                group_owner,
                groups,
                group_live,
                False,  # mx_scales: RDNA2 decode uses fp32 scales
                three,
                interleaved,
                s0,
                s1,
                s2,
            )

        ops.indexpool_write_tails_rdna2(
            keys, positions, tail, tm.block_table, km.query_start_loc, km.seq_lens
        )

        q_proj = self.query_projection(q_c)[0][:tokens].view(
            tokens, self.num_heads, INDEX_DIM
        )
        if hasattr(torch.ops._rocm_C, "hy4_linear_f32_rdna2"):
            w = self.head_weight_projection.weight
            if (
                self._hw_weight_f32 is None
                or self._hw_weight_f32.device != w.device
                or self._hw_weight_version != w._version
            ):
                self._hw_weight_f32 = w.float().contiguous()
                self._hw_weight_version = w._version
            hw = ops.hy4_linear_f32_rdna2(
                hidden_states[:tokens], self._hw_weight_f32
            ).to(hidden_states.dtype)
        else:
            hw = self.head_weight_projection(hidden_states)[0][:tokens]
        quant_q, weights = ops.indexpool_quantize_query_rdna2(
            q_proj,
            hw,
            positions[..., :tokens],
            inv_freq,
            self.padded_heads,
            three,
            interleaved,
            s0,
            s1,
            s2,
        )

        max_seq_len = (
            self.max_model_len
            if get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
            else km.max_seq_len
        )
        width = max(
            POOL_PAGE_SIZE,
            cdiv(max_seq_len, self.ratio * POOL_PAGE_SIZE) * POOL_PAGE_SIZE,
        )
        if self.logits_budget < width:
            raise ValueError("IndexPool logits budget cannot hold a single scoring row")
        chunk = max(1, self.logits_budget // width)
        cache_4d = cache.unsqueeze(2)
        for begin in range(0, tokens, chunk):
            end = min(tokens, begin + chunk)
            bounds = upper[begin:end]
            lengths = bounds.clamp_min(1).int()
            table = km.block_table[owner[begin:end]].contiguous()
            # Reuses gfx1030 paged_mqa_logits_decode_rdna2 (NextN=1, H=16|64, D=128).
            logits = torch.ops._rocm_C.paged_mqa_logits_decode_rdna2(
                quant_q[begin:end].unsqueeze(1),
                cache_4d,
                weights[begin:end],
                lengths,
                table,
                width,
                True,
            )
            ops.indexpool_expand_groups_rdna2(
                logits,
                bounds.int(),
                self.group_budget,
                logical[begin:end],
                live[begin:end],
                self.ratio,
                output[begin:end],
            )
            del logits
        return output

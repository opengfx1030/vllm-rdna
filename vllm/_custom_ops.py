# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from typing import TYPE_CHECKING, Any

import torch
from torch._subclasses.fake_tensor import FakeTensor

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.scalar_type import ScalarType
from vllm.utils.flashinfer import (
    flashinfer_quant_nvfp4_8x4_sf_layout,
)

logger = init_logger(__name__)

current_platform.import_kernels()

if TYPE_CHECKING:

    def register_fake(fn):
        return lambda name: fn
else:
    try:
        from torch.library import register_fake
    except ImportError:
        from torch.library import impl_abstract as register_fake


# scaled_fp4_quant functional + out variant for torch.compile buffer management


def create_fp4_scale_tensor(
    m: int,
    n: int,
    device: torch.device,
    is_sf_swizzled_layout: bool,
) -> torch.Tensor:
    """Allocate the output scale tensor for scaled_fp4_quant.

    When is_sf_swizzled_layout=True, we use rounded values to store the
    swizzled scales. Due to the requirement of the Tensor Core, the minimum
    tile is 128x4 for the scales. So, we first pad the scales to multiples
    of 128 (rows) and 4 (cols). Then, the scales (in float8_e4m3fn) are
    packed into an int32 for every 4 values. More:
    https://docs.nvidia.com/cuda/parallel-thread-execution/
    #tcgen05-mma-scale-factor-b-layout-4x
    """
    from vllm.utils.math_utils import round_up

    block_size = 16
    if is_sf_swizzled_layout:
        rounded_m = round_up(m, 128)
        scale_n = n // block_size
        rounded_n = round_up(scale_n, 4)
        # The NVFP4 quant kernel explicitly zeroes every padded scale entry,
        # so no separate zero-initialization kernel is required here.
        return torch.empty(
            (rounded_m, rounded_n // 4), device=device, dtype=torch.int32
        )
    else:
        return torch.empty((m, n // block_size), device=device, dtype=torch.uint8)


def create_fp4_output_tensors(
    m: int,
    n: int,
    device: torch.device,
    is_sf_swizzled_layout: bool,
    padded_n: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate both output tensors for scaled_fp4_quant:
    (quantized_output, output_scale).

    Must match the C++ scaled_fp4_quant_func allocation exactly when
    ``padded_n`` is ``None``. When ``padded_n`` is provided, allocate a larger
    packed-FP4 output/scale buffer so the quantization kernel can write
    CUTLASS-compatible K padding directly
    """
    physical_n = padded_n if padded_n is not None else n
    output = torch.empty((m, physical_n // 2), device=device, dtype=torch.uint8)
    output_scale = create_fp4_scale_tensor(m, physical_n, device, is_sf_swizzled_layout)
    return output, output_scale


if hasattr(torch.ops, "_C") and hasattr(torch.ops._C, "scaled_fp4_quant"):

    @register_fake("_C::scaled_fp4_quant")
    def _scaled_fp4_quant_fake(
        input: torch.Tensor,
        input_scale: torch.Tensor,
        is_sf_swizzled_layout: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = input.shape[-1]
        m = input.numel() // n
        return create_fp4_output_tensors(m, n, input.device, is_sf_swizzled_layout)


# page attention ops
def paged_attention_rocm(
    out: torch.Tensor,
    exp_sum: torch.Tensor,
    max_logits: torch.Tensor,
    tmp_out: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_kv_heads: int,
    scale: float,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor | None,
    block_size: int,
    max_seq_len: int,
    alibi_slopes: torch.Tensor | None,
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    fp8_out_scale: torch.Tensor | None = None,
    mfma_type: str = "fp8" if envs.VLLM_ROCM_FP8_MFMA_PAGE_ATTN else "f16",
    use_interleaved_v_cache: bool = False,
) -> None:
    torch.ops._rocm_C.paged_attention(
        out,
        exp_sum,
        max_logits,
        tmp_out,
        query,
        key_cache,
        value_cache,
        num_kv_heads,
        scale,
        block_tables,
        seq_lens,
        query_start_loc,
        block_size,
        max_seq_len,
        alibi_slopes,
        kv_cache_dtype,
        k_scale,
        v_scale,
        fp8_out_scale,
        mfma_type,
        use_interleaved_v_cache,
    )


# merge attn states ops
def merge_attn_states(
    output: torch.Tensor,
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    output_lse: torch.Tensor | None = None,
    prefill_tokens_with_context: int | None = None,
    output_scale: torch.Tensor | None = None,
) -> None:
    torch.ops._C.merge_attn_states(
        output,
        output_lse,
        prefix_output,
        prefix_lse,
        suffix_output,
        suffix_lse,
        prefill_tokens_with_context,
        output_scale,
    )


# pos encoding ops
def rotary_embedding(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor | None,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    rope_dim_offset: int = 0,
    inverse: bool = False,
) -> None:
    if rope_dim_offset == 0 and not inverse:
        torch.ops._C.rotary_embedding(
            positions, query, key, head_size, cos_sin_cache, is_neox
        )
    else:
        torch.ops._C.rotary_embedding(
            positions,
            query,
            key,
            head_size,
            cos_sin_cache,
            is_neox,
            rope_dim_offset,
            inverse,
        )


# layer norm ops
def rms_norm(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
) -> None:
    # RDNA: HIP AOT kernel (cudagraph-safe); the upstream Triton
    # layer_norm_fwd_kernel JIT-compiles per-shape and can fire during
    # inference, invalidating captured graphs. _C path elsewhere.
    if (
        weight is not None
        and torch.cuda.is_available()
        and torch.version.hip is not None
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "rms_norm")
    ):
        torch.ops._rocm_C.rms_norm(out, input, weight, epsilon)
    else:
        torch.ops._C.rms_norm(out, input, weight, epsilon)


def gemma_rms_norm(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> None:
    """RDNA: out = input * rstd * (1 + weight), (1 + weight) rounded to fp16
    first, as one kernel. fp16 only, contiguous 2D input."""
    torch.ops._rocm_C.gemma_rms_norm(out, input, weight, epsilon)


# Fused vocab-parallel embedding lookup
# (see csrc/.../vocab_parallel_embedding_kernels.cu).
def vocab_parallel_embedding(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> torch.Tensor:
    """Gather the embedding rows owned by this rank, zeros for the others.

    Fuses the range mask, id shift, gather and output masking of the TP > 1
    embedding path into a single kernel. Out-of-shard tokens produce zero rows,
    so an all-reduce over the ranks yields the full embedding.

    Args:
        input_ids: ``[num_tokens]`` int32 or int64 token ids.
        weight: ``[num_embeddings_per_partition, embedding_dim]`` shard.
        org_vocab_start_index: First original vocab id owned by this rank.
        org_vocab_end_index: One past the last original vocab id owned by
            this rank.
        num_org_vocab_padding: Padding rows between this rank's original and
            added vocab shards.
        added_vocab_start_index: First added vocab id owned by this rank.
        added_vocab_end_index: One past the last added vocab id owned by
            this rank.

    Returns:
        ``[num_tokens, embedding_dim]`` partial embeddings.

    """
    out = torch.empty(
        input_ids.shape[0],
        weight.shape[1],
        dtype=weight.dtype,
        device=weight.device,
    )
    torch.ops._C.vocab_parallel_embedding(
        out,
        input_ids,
        weight,
        org_vocab_start_index,
        org_vocab_end_index,
        num_org_vocab_padding,
        added_vocab_start_index,
        added_vocab_end_index,
    )
    return out


# LongCat n-gram embedding index kernel (see csrc/.../ngram_embedding_kernels.cu).
def ngram_compute_n_gram_ids(
    ne_n: int,
    ne_k: int,
    ne_weights: torch.Tensor,
    ne_mods: torch.Tensor,
    exclusive_ne_embedder_size_sums: torch.Tensor,
    exclusive_req_len_sums: torch.Tensor,
    ne_token_table: torch.Tensor,
    row_indices: torch.Tensor,
    column_starts: torch.Tensor,
    n_gram_ids: torch.Tensor,
) -> None:
    """Compute concatenated (offset) n-gram ids for a ragged prefill batch.

    Writes ``n_gram_ids`` of shape ``[token_num, (ne_n-1)*ne_k]``.
    """
    torch.ops._C.ngram_compute_n_gram_ids(
        ne_n,
        ne_k,
        ne_weights,
        ne_mods,
        exclusive_ne_embedder_size_sums,
        exclusive_req_len_sums,
        ne_token_table,
        row_indices,
        column_starts,
        n_gram_ids,
    )


def fused_add_rms_norm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
) -> None:
    # Note: this func is batch invariant
    if (
        weight is not None
        and torch.cuda.is_available()
        and torch.version.hip is not None
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "fused_add_rms_norm")
    ):
        torch.ops._rocm_C.fused_add_rms_norm(input, residual, weight, epsilon)
    else:
        torch.ops._C.fused_add_rms_norm(input, residual, weight, epsilon)


def muse_spark_mul_tanh_soft_cap(
    x: torch.Tensor,
    multiplier: float,
    soft_cap_temp: float,
) -> torch.Tensor:
    """Cast to FP32 and apply ``temp * tanh(x * multiplier / temp)`` in one pass."""
    out = torch.empty_like(x, dtype=torch.float32)
    torch.ops._C.muse_spark_mul_tanh_soft_cap(out, x, multiplier, soft_cap_temp)
    return out


def fused_qk_norm_rope(
    qkv: torch.Tensor,
    num_heads_q: int,
    num_heads_k: int,
    num_heads_v: int,
    head_dim: int,
    eps: float,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    position_ids: torch.Tensor,
    forced_token_heads_per_warp: int = -1,
) -> None:
    torch.ops._C.fused_qk_norm_rope(
        qkv,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        eps,
        q_weight,
        k_weight,
        cos_sin_cache,
        is_neox,
        position_ids,
        forced_token_heads_per_warp,
    )


def apply_repetition_penalties_torch(
    logits: torch.Tensor,
    prompt_mask: torch.Tensor,
    output_mask: torch.Tensor,
    repetition_penalties: torch.Tensor,
) -> None:
    repetition_penalties = repetition_penalties.unsqueeze(dim=1).repeat(
        1, logits.size(1)
    )
    # If token appears in prompt or output, apply, otherwise use 1.0 for no-op.
    penalties = torch.where(prompt_mask | output_mask, repetition_penalties, 1.0)
    # If logits are positive, divide by penalty, otherwise multiply by penalty.
    scaling = torch.where(logits > 0, 1.0 / penalties, penalties)
    logits *= scaling


def apply_repetition_penalties_cuda(
    logits: torch.Tensor,
    prompt_mask: torch.Tensor,
    output_mask: torch.Tensor,
    repetition_penalties: torch.Tensor,
) -> None:
    torch.ops._C.apply_repetition_penalties_(
        logits, prompt_mask, output_mask, repetition_penalties
    )


def apply_repetition_penalties(
    logits: torch.Tensor,
    prompt_mask: torch.Tensor,
    output_mask: torch.Tensor,
    repetition_penalties: torch.Tensor,
) -> None:
    """Apply repetition penalties to logits in-place.

    Args:
        logits: The logits tensor of shape [num_seqs, vocab_size].
        prompt_mask: A boolean tensor indicating which tokens appear in the prompt.
        output_mask: A boolean tensor indicating which tokens appear in the output.
        repetition_penalties: The repetition penalties of shape (num_seqs, ).

    """
    if logits.is_cuda and logits.is_contiguous():
        apply_repetition_penalties_cuda(
            logits, prompt_mask, output_mask, repetition_penalties
        )
    else:
        apply_repetition_penalties_torch(
            logits, prompt_mask, output_mask, repetition_penalties
        )


# fused quant layer norm ops
def rms_norm_dynamic_per_token_quant(
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    quant_dtype: torch.dtype,
    scale_ub: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    output = torch.empty(input.shape, dtype=quant_dtype, device=input.device)
    scales = torch.empty(
        (input.numel() // input.shape[-1], 1), device=input.device, dtype=torch.float32
    )

    torch.ops._C.rms_norm_dynamic_per_token_quant(
        output, input, weight, scales, epsilon, scale_ub, residual
    )
    return output, scales


# fused quant layer norm ops blocked
def rms_norm_per_block_quant(
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    quant_dtype: torch.dtype,
    group_size: list[int],
    scale_ub: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    is_scale_transposed: bool = False,
    tma_alignment: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert len(group_size) == 2
    output = torch.empty(input.shape, dtype=quant_dtype, device=input.device)
    if is_scale_transposed:
        if tma_alignment == 0:
            scales = torch.empty(
                (input.shape[-1] // group_size[1], input.numel() // input.shape[-1]),
                device=input.device,
                dtype=torch.float32,
            ).transpose(0, 1)
        else:
            m = input.shape[-2]
            sf_k = input.shape[-1] // group_size[1]
            tma_aligned_m = (m + tma_alignment - 1) // tma_alignment * tma_alignment
            shape = input.shape[:-2] + (m, sf_k)
            stride = (
                (1, tma_aligned_m)
                if input.dim() == 2
                else (tma_aligned_m * sf_k, 1, tma_aligned_m)
            )
            scales = torch.empty_strided(
                shape, stride, device=input.device, dtype=torch.float32
            )
    else:
        scales = torch.empty(
            (input.numel() // input.shape[-1], input.shape[-1] // group_size[1]),
            device=input.device,
            dtype=torch.float32,
        )

    assert tma_alignment in [0, 4], "Expected TMA alignment 0 or 4, but got " + str(
        tma_alignment
    )

    torch.ops._C.rms_norm_per_block_quant(
        output,
        input,
        weight,
        scales,
        epsilon,
        scale_ub,
        residual,
        group_size[1],
        is_scale_transposed,
    )
    return output, scales


# fused silu_and_mul + block quant
def silu_and_mul_per_block_quant(
    input: torch.Tensor,
    group_size: int,  # Changed from list[int]
    quant_dtype: torch.dtype,
    scale_ub: torch.Tensor | None = None,
    is_scale_transposed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert input.ndim == 2, f"input must be 2D [batch, hidden*2], got {input.shape}"
    assert input.shape[-1] % 2 == 0, (
        f"input last dim must be even (gate||up layout), got {input.shape[-1]}"
    )

    # Output is half the width of input (after silu_and_mul)
    num_tokens = input.shape[0]
    hidden_size = input.shape[-1] // 2  # Divide by 2 because input is [gate || up]

    # Allocate output tensor (FP8 or INT8)
    output = torch.empty(
        (num_tokens, hidden_size), device=input.device, dtype=quant_dtype
    )

    # Allocate scales tensor
    num_groups = hidden_size // group_size  # Directly use group_size
    if is_scale_transposed:
        scales = torch.empty(
            (num_groups, num_tokens),
            device=input.device,
            dtype=torch.float32,
        ).t()
    else:
        scales = torch.empty(
            (num_tokens, num_groups),
            device=input.device,
            dtype=torch.float32,
        )

    # Call the C++ kernel
    torch.ops._C.silu_and_mul_per_block_quant(
        output,
        input,
        scales,
        group_size,  # Pass directly as int
        scale_ub,
        is_scale_transposed,
    )

    return output, scales


# quantization ops
# awq
def awq_dequantize(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    split_k_iters: int,
    thx: int,
    thy: int,
) -> torch.Tensor:
    if envs.VLLM_USE_TRITON_AWQ:
        from vllm.model_executor.layers.quantization.awq_triton import (
            awq_dequantize_triton,
        )

        return awq_dequantize_triton(qweight, scales, zeros)
    return torch.ops._C.awq_dequantize(qweight, scales, zeros, split_k_iters, thx, thy)


if hasattr(torch.ops._C, "awq_dequantize"):

    @register_fake("_C::awq_dequantize")
    def _awq_dequantize_fake(
        qweight: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        split_k_iters: torch.SymInt,
        thx: int,
        thy: int,
    ) -> torch.Tensor:
        in_c = qweight.size(0)
        qout_c = qweight.size(1)
        out_c = qout_c * 8
        return torch.empty((in_c, out_c), dtype=scales.dtype, device=scales.device)


def awq_gemm(
    input: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    split_k_iters: int,
) -> torch.Tensor:
    if envs.VLLM_USE_TRITON_AWQ:
        from vllm.model_executor.layers.quantization.awq_triton import awq_gemm_triton

        return awq_gemm_triton(input, qweight, scales, qzeros, split_k_iters)
    return torch.ops._C.awq_gemm(input, qweight, scales, qzeros, split_k_iters)


if hasattr(torch.ops._C, "awq_gemm"):

    @register_fake("_C::awq_gemm")
    def _awq_gemm_fake(
        input: torch.Tensor,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        qzeros: torch.Tensor,
        split_k_iters: torch.SymInt,
    ) -> torch.Tensor:
        num_in_feats = input.size(0)
        return torch.empty(
            (split_k_iters, num_in_feats, qweight.size(1) * 8),
            dtype=input.dtype,
            device=input.device,
        ).sum(0)


# gptq
def gptq_gemm(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_gptq_qzeros: torch.Tensor,
    b_gptq_scales: torch.Tensor,
    use_exllama: bool,
    use_v2_format: bool,
    bit: int,
) -> torch.Tensor:
    return torch.ops._C.gptq_gemm(
        a,
        b_q_weight,
        b_gptq_qzeros,
        b_gptq_scales,
        use_exllama,
        use_v2_format,
        bit,
    )


if hasattr(torch.ops._C, "gptq_gemm"):

    @register_fake("_C::gptq_gemm")
    def _gptq_gemm_fake(
        a: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_gptq_qzeros: torch.Tensor,
        b_gptq_scales: torch.Tensor,
        use_exllama: bool,
        use_v2_format: bool,
        bit: int,
    ) -> torch.Tensor:
        return torch.empty(
            (a.size(0), b_q_weight.size(1)), dtype=a.dtype, device=a.device
        )


def gptq_shuffle(q_weight: torch.Tensor, bit: int) -> None:
    torch.ops._C.gptq_shuffle(q_weight, bit)


def gptq_gemm_rdna2(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_qzeros: torch.Tensor,
    b_scales: torch.Tensor,
    b_g_idx: torch.Tensor,
    use_v2_format: bool,
    deterministic: bool = False,
) -> torch.Tensor:
    return torch.ops._rocm_C.gptq_gemm_rdna2(
        a, b_q_weight, b_qzeros, b_scales, b_g_idx, use_v2_format, deterministic
    )


def hc_grouped_gemma_rmsnorm_rdna2(
    x: torch.Tensor,
    weight: torch.Tensor,
    y: torch.Tensor,
    num_groups: int,
    eps: float,
) -> None:
    torch.ops._rocm_C.hc_grouped_gemma_rmsnorm_rdna2(x, weight, y, num_groups, eps)


def hc_silu_rdna2(x: torch.Tensor, y: torch.Tensor, hc_count: int) -> None:
    torch.ops._rocm_C.hc_silu_rdna2(x, y, hc_count)


def hc_gate_mix_rdna2(
    x: torch.Tensor, gate: torch.Tensor, y: torch.Tensor, hc_count: int
) -> None:
    torch.ops._rocm_C.hc_gate_mix_rdna2(x, gate, y, hc_count)


def hc_combine_rdna2(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    out: torch.Tensor,
    hc_count: int,
) -> None:
    torch.ops._rocm_C.hc_combine_rdna2(
        residual, block_output, injection_logits, out, hc_count
    )


def hc_combine_norm_rdna2(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor,
    y: torch.Tensor,
    hc_count: int,
    eps: float,
) -> None:
    torch.ops._rocm_C.hc_combine_norm_rdna2(
        residual, block_output, injection_logits, norm_weight, out, y, hc_count, eps
    )


def hc_combine_norm_quant_rdna2(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    chan_shift: torch.Tensor | None,
    out: torch.Tensor,
    y: torch.Tensor,
    y_i8: torch.Tensor,
    y_scale: torch.Tensor,
    y_base: torch.Tensor,
    hc_count: int,
    eps: float,
    asym: bool,
) -> None:
    torch.ops._rocm_C.hc_combine_norm_quant_rdna2(
        residual,
        block_output,
        injection_logits,
        norm_weight,
        chan_shift,
        out,
        y,
        y_i8,
        y_scale,
        y_base,
        hc_count,
        eps,
        asym,
    )


def qsa_store_cache_rows_rdna2(
    rows: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    page_size: int,
    width: int,
) -> None:
    torch.ops._rocm_C.qsa_store_cache_rows_rdna2(
        rows,
        slots,
        cache,
        torch.tensor(page_size, dtype=torch.int64),
        torch.tensor(width, dtype=torch.int64),
    )


def qsa_compress_groups_rdna2(
    raw_keys: torch.Tensor,
    raw_positions: torch.Tensor,
    compressor_state_cache: torch.Tensor,
    rope_cache: torch.Tensor,
    compressor_state_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    pooled: torch.Tensor,
    first_positions: torch.Tensor,
    compress_ratio: int,
    compressor_state_size: int,
    head_dim: int,
    load_rope_positions: bool,
) -> None:
    torch.ops._rocm_C.qsa_compress_groups_rdna2(
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache,
        compressor_state_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        pooled,
        first_positions,
        torch.tensor(compress_ratio, dtype=torch.int64),
        torch.tensor(compressor_state_size, dtype=torch.int64),
        torch.tensor(head_dim, dtype=torch.int64),
        load_rope_positions,
    )


def qsa_sparse_paged_attention_rdna2(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.ops._rocm_C.qsa_sparse_paged_attention_rdna2(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        out,
    )


def qsa_dense_causal_paged_attention_rdna2(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    max_query_len: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.ops._rocm_C.qsa_dense_causal_paged_attention_rdna2(
        q,
        k_cache,
        v_cache,
        block_table,
        query_start_loc,
        logical_positions,
        int(max_query_len),
        out,
    )


def qsa_sparse_paged_attention_int4_rdna2(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
    use_rht: bool | None = None,
) -> torch.Tensor:
    """Sparse GQA attention over a packed INT4 + half2(scale, min) KV cache.

    ``k_cache``/``v_cache`` are the payload views and ``k_scale``/``v_scale``
    the int32 metadata views onto the tail of the same records.
    """
    if use_rht is None:
        from vllm.v1.attention.ops.int4_fp16_kv_layout import int4_kv_rht_enabled

        use_rht = int4_kv_rht_enabled()
    return torch.ops._rocm_C.qsa_sparse_paged_attention_int4_rdna2(
        q,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        logical_indices,
        block_table,
        token_to_req,
        out,
        use_rht,
    )


def qsa_sparse_paged_attention_int8_rdna2(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse GQA attention over a packed asymmetric INT8 + half2(scale, zero)
    KV cache.
    """
    return torch.ops._rocm_C.qsa_sparse_paged_attention_int8_rdna2(
        q,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        logical_indices,
        block_table,
        token_to_req,
        out,
    )


def alloc_mapped_host_kv_rdna2(
    nbytes: int,
    headroom_bytes: int = 0,
) -> torch.Tensor:
    return torch.ops._rocm_C.alloc_mapped_host_kv_rdna2(
        nbytes,
        headroom_bytes,
    )


def map_fd_host_kv_rdna2(
    fd: int,
    nbytes: int,
    headroom_bytes: int = 0,
    zero_init: bool = False,
) -> torch.Tensor:
    return torch.ops._rocm_C.map_fd_host_kv_rdna2(
        fd,
        nbytes,
        headroom_bytes,
        zero_init,
    )


def qsa_kv_store_streamed_int4_rdna2(
    key: torch.Tensor,
    value: torch.Tensor,
    host_mirror: torch.Tensor,
    vram_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    map_table: torch.Tensor,
    page_size: int,
    mode: int,
    use_rht: bool | None = None,
) -> None:
    if use_rht is None:
        from vllm.v1.attention.ops.int4_fp16_kv_layout import int4_kv_rht_enabled

        use_rht = int4_kv_rht_enabled()
    torch.ops._rocm_C.qsa_kv_store_streamed_int4_rdna2(
        key,
        value,
        host_mirror,
        vram_cache,
        slot_mapping,
        map_table,
        page_size,
        mode,
        use_rht,
    )


def qsa_kv_store_streamed_fp16_rdna2(
    key: torch.Tensor,
    value: torch.Tensor,
    host_mirror: torch.Tensor,
    vram_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    map_table: torch.Tensor,
    page_size: int,
    mode: int,
) -> None:
    torch.ops._rocm_C.qsa_kv_store_streamed_fp16_rdna2(
        key,
        value,
        host_mirror,
        vram_cache,
        slot_mapping,
        map_table,
        page_size,
        mode,
    )


def qsa_kv_resolve_raw_rdna2(
    sel: torch.Tensor,
    nsel: torch.Tensor,
    res: torch.Tensor,
    slot_block: torch.Tensor,
    slot_state: torch.Tensor,
    ctl: torch.Tensor,
    host_mirror: torch.Tensor,
    vram_ring: torch.Tensor,
    miss_block: torch.Tensor,
    miss_slot: torch.Tensor,
) -> None:
    torch.ops._rocm_C.qsa_kv_resolve_raw_rdna2(
        sel,
        nsel,
        res,
        slot_block,
        slot_state,
        ctl,
        host_mirror,
        vram_ring,
        miss_block,
        miss_slot,
    )


def qsa_kv_resolve_indices_rdna2(
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    res: torch.Tensor,
    slot_block: torch.Tensor,
    slot_state: torch.Tensor,
    ctl: torch.Tensor,
    host_mirror: torch.Tensor,
    vram_ring: torch.Tensor,
    miss_block: torch.Tensor,
    miss_slot: torch.Tensor,
    out_ring_indices: torch.Tensor,
    page_size: int,
) -> None:
    torch.ops._rocm_C.qsa_kv_resolve_indices_rdna2(
        logical_indices,
        block_table,
        token_to_req,
        res,
        slot_block,
        slot_state,
        ctl,
        host_mirror,
        vram_ring,
        miss_block,
        miss_slot,
        out_ring_indices,
        page_size,
    )


def qsa_kv_stage_copy_rdna2(
    host_mirror: torch.Tensor,
    vram_stage: torch.Tensor,
    active_hma_blocks: torch.Tensor,
    num_active: int,
    hma_block_bytes: int,
) -> None:
    torch.ops._rocm_C.qsa_kv_stage_copy_rdna2(
        host_mirror,
        vram_stage,
        active_hma_blocks,
        num_active,
        hma_block_bytes,
    )


def qsa_expand_indices_rdna2(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
    canonical_order: bool = False,
) -> torch.Tensor:
    return torch.ops._rocm_C.qsa_expand_indices_rdna2(
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        compress_ratio,
        token_topk,
        out,
        canonical_order,
    )


def qsa_mqa_paged_rdna2(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    num_columns: int,
    score_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops._rocm_C.qsa_mqa_paged_rdna2(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        compress_ratio,
        num_columns,
        score_scale,
    )


def ple_short_conv_decode_rdna2(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    state_idx: torch.Tensor,
    has_init: torch.Tensor | None,
    dilation: int,
    state_len: int,
    silu: bool,
    null_block: int,
) -> None:
    torch.ops._rocm_C.ple_short_conv_decode_rdna2(
        x,
        conv_state,
        weight,
        bias,
        out,
        state_idx,
        has_init,
        dilation,
        state_len,
        silu,
        null_block,
    )


def ple_short_conv_prefill_rdna2(
    x_packed: torch.Tensor,
    init_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    lengths: torch.Tensor,
    valid_state: torch.Tensor | None,
    dilation: int,
    state_len: int,
    silu: bool,
) -> None:
    torch.ops._rocm_C.ple_short_conv_prefill_rdna2(
        x_packed,
        init_state,
        weight,
        bias,
        out,
        lengths,
        valid_state,
        dilation,
        state_len,
        silu,
    )


# Mark these GEMM calls as opaque graph nodes so inductor does not trace
# through them and fuse with surrounding ops into Triton kernels. The
# fused Triton wrapper loses the optimized GEMM semantics and produces
# wrong output under cudagraph replay.
if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "allow_in_graph"):
    _gptq_gemm_rdna2_allow_in_graph = torch._dynamo.allow_in_graph(gptq_gemm_rdna2)
    gptq_gemm_rdna2 = _gptq_gemm_rdna2_allow_in_graph
elif hasattr(torch, "compiler") and hasattr(torch.compiler, "allow_in_graph"):
    _gptq_gemm_rdna2_allow_in_graph = torch.compiler.allow_in_graph(gptq_gemm_rdna2)
    gptq_gemm_rdna2 = _gptq_gemm_rdna2_allow_in_graph


def gptq_gemm_rdna2_prefill(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_qzeros: torch.Tensor,
    b_scales: torch.Tensor,
    b_g_idx: torch.Tensor,
    use_v2_format: bool,
    deterministic: bool = False,
) -> torch.Tensor:
    return torch.ops._rocm_C.gptq_gemm_rdna2_prefill(
        a, b_q_weight, b_qzeros, b_scales, b_g_idx, use_v2_format, deterministic
    )


if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "allow_in_graph"):
    _gptq_gemm_rdna2_prefill_allow_in_graph = torch._dynamo.allow_in_graph(
        gptq_gemm_rdna2_prefill
    )
    gptq_gemm_rdna2_prefill = _gptq_gemm_rdna2_prefill_allow_in_graph
elif hasattr(torch, "compiler") and hasattr(torch.compiler, "allow_in_graph"):
    _gptq_gemm_rdna2_prefill_allow_in_graph = torch.compiler.allow_in_graph(
        gptq_gemm_rdna2_prefill
    )
    gptq_gemm_rdna2_prefill = _gptq_gemm_rdna2_prefill_allow_in_graph


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "gptq_gemm_rdna2_prefill"
):

    @register_fake("_rocm_C::gptq_gemm_rdna2_prefill")
    def _gptq_gemm_rdna2_prefill_fake(
        a: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_qzeros: torch.Tensor,
        b_scales: torch.Tensor,
        b_g_idx: torch.Tensor,
        use_v2_format: bool,
        deterministic: bool = False,
    ) -> torch.Tensor:
        return torch.empty(
            (a.size(0), b_q_weight.size(1)), dtype=a.dtype, device=a.device
        )


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "gptq_gemm_rdna2"):

    @register_fake("_rocm_C::gptq_gemm_rdna2")
    def _gptq_gemm_rdna2_fake(
        a: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_qzeros: torch.Tensor,
        b_scales: torch.Tensor,
        b_g_idx: torch.Tensor,
        use_v2_format: bool,
        deterministic: bool = False,
    ) -> torch.Tensor:
        return torch.empty(
            (a.size(0), b_q_weight.size(1)), dtype=a.dtype, device=a.device
        )


def w4a8_act_quant_rdna2(
    x: torch.Tensor,
    group_size: int,
    a_i8: torch.Tensor,
    a_scale: torch.Tensor,
    a_asum: torch.Tensor,
) -> torch.Tensor:
    return torch.ops._rocm_C.w4a8_act_quant_rdna2(x, group_size, a_i8, a_scale, a_asum)


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "w4a8_act_quant_rdna2"):

    @register_fake("_rocm_C::w4a8_act_quant_rdna2")
    def _w4a8_act_quant_rdna2_fake(
        x: torch.Tensor,
        group_size: int,
        a_i8: torch.Tensor,
        a_scale: torch.Tensor,
        a_asum: torch.Tensor,
    ) -> torch.Tensor:
        return a_i8


def w4a8_gemm_rdna2(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_qzeros: torch.Tensor,
    b_scales: torch.Tensor,
    b_g_idx: torch.Tensor,
    use_v2_format: bool,
) -> torch.Tensor:
    return torch.ops._rocm_C.w4a8_gemm_rdna2(
        a, b_q_weight, b_qzeros, b_scales, b_g_idx, use_v2_format
    )


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "w4a8_gemm_rdna2"):

    @register_fake("_rocm_C::w4a8_gemm_rdna2")
    def _w4a8_gemm_rdna2_fake(
        a: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_qzeros: torch.Tensor,
        b_scales: torch.Tensor,
        b_g_idx: torch.Tensor,
        use_v2_format: bool,
    ) -> torch.Tensor:
        return torch.empty(
            (a.size(0), b_q_weight.size(1)), dtype=a.dtype, device=a.device
        )


# RDNA2 MoE accumulation mode. False (default): fp16 packed-CAS atomics,
# order-dependent at fp16 precision but faster. True (opt-in via
# VLLM_RDNA2_MOE_FP32_ACCUM=1): fp32 atomics into an fp32 scratch plus a
# single fp32->fp16 cast; the fp32 adds still round in arrival order, so it is
# not run-to-run deterministic (VLLM_RDNA2_MOE_DETERMINISTIC is). Resolved once
# at import; per-call override with fp32_accum=True/False.
_RDNA2_MOE_FP32_ACCUM = envs.VLLM_RDNA2_MOE_FP32_ACCUM


def moe_gptq_gemm_rdna2(
    a: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    b_qzeros: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_size_m: int,
    mul_topk_weight: bool,
    output_topk: int = 0,
    fp32_accum: bool | None = None,
    use_v2_format: bool = False,
) -> None:
    # Schema dispatch in torch 2.12 enforces ScalarType::Float on the
    # unannotated Tensor argument for `topk_weights` (it is the only
    # `Tensor` after the 6th position whose default dtype is constrained).
    # The kernel reads `topk_weights.data_ptr<float>()` unconditionally
    # (see moe_q_gemm_rdna2.cu:363), so cast once here.
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.float()
    if fp32_accum is None:
        fp32_accum = _RDNA2_MOE_FP32_ACCUM
    torch.ops._rocm_C.moe_gptq_gemm_rdna2(
        a,
        c,
        b_q_weight,
        b_scales,
        b_qzeros,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
        fp32_accum,
        use_v2_format,
    )


def moe_fixedpoint_to_half_rdna2(
    accumulator: torch.Tensor, output: torch.Tensor
) -> None:
    """Finalize int64[rows,N+1] via FP32 into FP16; status rows become NaN."""
    torch.ops._rocm_C.moe_fixedpoint_to_half_rdna2(accumulator, output)


if hasattr(torch.ops._rocm_C, "moe_fixedpoint_to_half_rdna2"):

    @register_fake("_rocm_C::moe_fixedpoint_to_half_rdna2")
    def _moe_fixedpoint_to_half_rdna2_fake(
        accumulator: torch.Tensor, output: torch.Tensor
    ) -> None:
        pass


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "moe_gptq_gemm_rdna2"):

    @register_fake("_rocm_C::moe_gptq_gemm_rdna2")
    def _moe_gptq_gemm_rdna2_fake(
        a: torch.Tensor,
        c: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_scales: torch.Tensor,
        b_qzeros: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        top_k: int,
        block_size_m: int,
        mul_topk_weight: bool,
        output_topk: int = 0,
        fp32_accum: bool = True,
        use_v2_format: bool = False,
    ) -> None:
        return


def moe_w4a8_gemm_rdna2(
    a: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    b_qzeros: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_size_m: int,
    mul_topk_weight: bool,
    output_topk: int = 0,
    use_v2_format: bool = False,
    fp32_accum: bool | None = None,
    fused_silu_mul: bool = False,
) -> None:
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.float()
    if fp32_accum is None:
        fp32_accum = _RDNA2_MOE_FP32_ACCUM
    torch.ops._rocm_C.moe_w4a8_gemm_rdna2(
        a,
        c,
        b_q_weight,
        b_scales,
        b_qzeros,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
        use_v2_format,
        fp32_accum,
        fused_silu_mul,
    )


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "moe_w4a8_gemm_rdna2"):

    @register_fake("_rocm_C::moe_w4a8_gemm_rdna2")
    def _moe_w4a8_gemm_rdna2_fake(
        a: torch.Tensor,
        c: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_scales: torch.Tensor,
        b_qzeros: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        top_k: int,
        block_size_m: int,
        mul_topk_weight: bool,
        output_topk: int = 0,
        use_v2_format: bool = False,
        fp32_accum: bool = True,
        fused_silu_mul: bool = False,
    ) -> None:
        return


def moe_w8a16_gemm_rdna2(
    a: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    b_qzeros: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_size_m: int,
    mul_topk_weight: bool,
    output_topk: int = 0,
) -> None:
    if topk_weights.numel() > 0 and topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.float()
    torch.ops._rocm_C.moe_w8a16_gemm_rdna2(
        a,
        c,
        b_q_weight,
        b_scales,
        b_qzeros,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
    )


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "moe_w8a16_gemm_rdna2"):

    @register_fake("_rocm_C::moe_w8a16_gemm_rdna2")
    def _moe_w8a16_gemm_rdna2_fake(
        a: torch.Tensor,
        c: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_scales: torch.Tensor,
        b_qzeros: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        top_k: int,
        block_size_m: int,
        mul_topk_weight: bool,
        output_topk: int = 0,
    ) -> None:
        return


def moe_w8a16_fp8_gemm_rdna2(
    a: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    b_qzeros: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_size_m: int,
    mul_topk_weight: bool,
    output_topk: int = 0,
) -> None:
    if topk_weights.numel() > 0 and topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.float()
    torch.ops._rocm_C.moe_w8a16_fp8_gemm_rdna2(
        a,
        c,
        b_q_weight,
        b_scales,
        b_qzeros,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
    )


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "moe_w8a16_fp8_gemm_rdna2"
):

    @register_fake("_rocm_C::moe_w8a16_fp8_gemm_rdna2")
    def _moe_w8a16_fp8_gemm_rdna2_fake(
        a: torch.Tensor,
        c: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_scales: torch.Tensor,
        b_qzeros: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        top_k: int,
        block_size_m: int,
        mul_topk_weight: bool,
        output_topk: int = 0,
    ) -> None:
        return


def gemm_w8a16_fp8_dense(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    c: torch.Tensor,
    group_size: int,
) -> None:
    torch.ops._rocm_C.gemm_w8a16_fp8_dense(a, b_q_weight, b_scales, c, group_size)


def mxfp4_gemm_rdna2(
    a: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    size_m: int,
    size_n: int,
    size_k: int,
) -> None:
    torch.ops._rocm_C.mxfp4_gemm_rdna2(
        a, c, b_q_weight, b_scales, size_m, size_n, size_k
    )


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "mxfp4_gemm_rdna2"):

    @register_fake("_rocm_C::mxfp4_gemm_rdna2")
    def _mxfp4_gemm_rdna2_fake(
        a: torch.Tensor,
        c: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_scales: torch.Tensor,
        size_m: int,
        size_n: int,
        size_k: int,
    ) -> None:
        return


# rdna_hint_flex (HadamardINT2-FP16 spec v3.2) weight kernels for RDNA2 (gfx1030).
# `w` is the flat per-row buffer dict of one rdna_hint_flex tensor (see
# vllm/model_executor/layers/quantization/utils/rdna_hint_flex_utils.py).
def rdna_hint_flex_linear_rdna2(
    x: torch.Tensor,
    col_scale: torch.Tensor,
    had: torch.Tensor,
    codes: torch.Tensor,
    code_off: torch.Tensor,
    blk_params: torch.Tensor,
    param_off: torch.Tensor,
    row_consts: torch.Tensor,
    row_nbits: torch.Tensor,
    row_block: torch.Tensor,
    transform: bool,
    decode_max_m: int,
    mode: int = 0,
    silu_mul: bool = False,
    prefill_gemm: int = 0,
) -> torch.Tensor:
    """prefill_gemm > 0: above decode_max_m the dequantized GEMM runs the dense
    HIP kernel wherever its dispatch table beats rocBLAS (see
    csrc/rocm/rdna_hint_flex_dense_gemm_rdna2.cu); 0 is the rocBLAS path (the
    argument is then not passed at all)."""
    args: list[Any] = [
        x,
        col_scale,
        had,
        codes,
        code_off,
        blk_params,
        param_off,
        row_consts,
        row_nbits,
        row_block,
        transform,
        decode_max_m,
        mode,
        silu_mul,
    ]
    if prefill_gemm:
        args.append(prefill_gemm)
    return torch.ops._rocm_C.rdna_hint_flex_linear_rdna2(*args)


def rdna_hint_flex_dense_gemm_rdna2(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, design: int = -1
) -> None:
    """Out = x @ w.T for fp16 x [M, K], w [N, K], out [M, N] on gfx1030.

    design -1: the (N, K, M) dispatch table picks the dense HIP kernel or
    rocBLAS; design >= 0 forces that kernel design (error when it cannot run
    the problem)."""
    torch.ops._rocm_C.rdna_hint_flex_dense_gemm_rdna2(x, w, out, design)


def rdna_hint_flex_dense_gemm_pick_rdna2(m: int, n: int, k: int) -> int:
    """Design the dispatch table picks for (M, N, K); -1 = rocBLAS."""
    return torch.ops._rocm_C.rdna_hint_flex_dense_gemm_pick_rdna2(m, n, k)


def rdna_hint_flex_moe_rdna2(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: dict[str, torch.Tensor],
    w13_transform: bool,
    w2: dict[str, torch.Tensor],
    w2_transform: bool,
    num_experts: int,
    intermediate: int,
    mode: int = 0,
    decode_max_m: int = 48,
) -> torch.Tensor:
    """Routed experts on stacked rdna_hint_flex tensors (see the op comment in
    csrc/rocm/rdna_hint_flex_rdna2.cu)."""
    f = ("codes", "code_off", "blk_params", "param_off", "row_consts",
         "row_nbits", "row_block", "col_scale", "had")  # fmt: skip
    return torch.ops._rocm_C.rdna_hint_flex_moe_rdna2(
        x,
        topk_ids,
        topk_weights,
        *(w13[k] for k in f),
        w13_transform,
        *(w2[k] for k in f),
        w2_transform,
        num_experts,
        intermediate,
        mode,
        decode_max_m,
    )


def rdna_hint_flex_gemm_rdna2(
    x: torch.Tensor, w: dict[str, torch.Tensor], out: torch.Tensor
) -> None:
    """Fused decode-in-GEMM (prefill) on an already transformed activation."""
    torch.ops._rocm_C.rdna_hint_flex_gemm_rdna2(
        x, w["codes"], w["code_off"], w["blk_params"], w["param_off"],
        w["row_consts"], w["row_nbits"], w["row_block"], out,
    )  # fmt: skip


def rdna_hint_flex_act_quant64_rdna2(
    x: torch.Tensor,
    col_scale: torch.Tensor,
    had: torch.Tensor,
    transform: bool,
    xq: torch.Tensor,
    sx: torch.Tensor,
    sq16: torch.Tensor,
) -> None:
    torch.ops._rocm_C.rdna_hint_flex_act_quant64_rdna2(
        x, col_scale, had, transform, xq, sx, sq16
    )


def rdna_hint_flex_i8gemm_rdna2(
    xq: torch.Tensor,
    sx: torch.Tensor,
    sq16: torch.Tensor,
    w: dict[str, torch.Tensor],
    out: torch.Tensor,
    tile: int = 0,
) -> None:
    """I8 prefill GEMM (activation scale per 64 columns)."""
    torch.ops._rocm_C.rdna_hint_flex_i8gemm_rdna2(
        xq, sx, sq16, w["codes"], w["code_off"], w["blk_params"],
        w["param_off"], w["row_consts"], w["row_nbits"], w["row_block"], out,
        tile,
    )  # fmt: skip


def rdna_hint_flex_moe_transform_rdna2(
    x: torch.Tensor,
    src_div: int,
    expert: torch.Tensor,
    w: dict[str, torch.Tensor],
    transform: bool,
    out: torch.Tensor,
) -> None:
    torch.ops._rocm_C.rdna_hint_flex_moe_transform_rdna2(
        x, src_div, expert, w["col_scale"], w["had"], transform, out
    )


def rdna_hint_flex_moe_gemm_rdna2(
    x: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    ntpp: torch.Tensor,
    w: dict[str, torch.Tensor],
    n_out: int,
    out: torch.Tensor,
) -> None:
    """Grouped expert GEMM over moe_align_block_size(block 64) pairs."""
    torch.ops._rocm_C.rdna_hint_flex_moe_gemm_rdna2(
        x, sorted_ids, expert_ids, ntpp, w["codes"], w["code_off"],
        w["blk_params"], w["param_off"], w["row_consts"], w["row_nbits"],
        w["row_block"], n_out, out,
    )  # fmt: skip


def hi2_moe_transform_rdna2(
    x: torch.Tensor,
    src_div: int,
    expert_ids_flat: torch.Tensor,
    col_scale: torch.Tensor,
    col_off: int,
    act_offset: int,
    out: torch.Tensor,
) -> None:
    """Wave32 zero-LDS 1D FWHT-128 activation transform for HI2 MoE."""
    torch.ops._rocm_C.hi2_moe_transform_rdna2(
        x, src_div, expert_ids_flat, col_scale, col_off, act_offset, out
    )


def hi2_moe_swiglu_transform_rdna2(
    gate_up: torch.Tensor,
    expert_ids_flat: torch.Tensor,
    col_scale: torch.Tensor,
    col_off: int,
    act_offset: int,
    gate_softcap: float,
    up_softcap: float,
    out: torch.Tensor,
    act_mode: int = 0,
) -> None:
    """Fused softcapped/clamped SwiGLU + wave32 1D FWHT-128 transform for HI2 MoE."""
    torch.ops._rocm_C.hi2_moe_swiglu_transform_rdna2(
        gate_up,
        expert_ids_flat,
        col_scale,
        col_off,
        act_offset,
        gate_softcap,
        up_softcap,
        out,
        act_mode,
    )


def hi2_moe_gemm_rdna2(
    x_rot: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    ntpp: torch.Tensor,
    w: dict[str, torch.Tensor],
    max_tiles128: int,
    max_tiles64: int,
    block_size_m: int,
    num_parts: int,
    rows_per_part: int,
    k: int,
    out: torch.Tensor,
) -> None:
    """Single-launch K-first coalesced HI2 MoE GEMM (Split-K BN=128 / v6 BN=64)."""
    torch.ops._rocm_C.hi2_moe_gemm_rdna2(
        x_rot,
        sorted_ids,
        expert_ids,
        ntpp,
        w["kcodes"],
        w["bucket_off"],
        w["row_scale"],
        w["part_off"],
        w["row_id"],
        w["width_off"],
        w["cb2"],
        w["cb3_pack"],
        w["cb4"],
        max_tiles128,
        max_tiles64,
        block_size_m,
        num_parts,
        rows_per_part,
        k,
        out,
    )


def hi2_moe_prefill_rdna2(
    x_rot: torch.Tensor,
    sorted_ids: torch.Tensor,
    cta_info: torch.Tensor,
    w: dict[str, torch.Tensor],
    max_tiles256: int,
    num_parts: int,
    rows_per_part: int,
    k: int,
    out: torch.Tensor,
) -> None:
    """Single-launch K-first coalesced A-in-LDS HI2 prefill MoE GEMM (BM=32, BN=256, KC=64)."""
    torch.ops._rocm_C.hi2_moe_prefill_rdna2(
        x_rot,
        sorted_ids,
        cta_info,
        w["kcodes"],
        w["bucket_off"],
        w["row_scale"],
        w["part_off"],
        w["row_id"],
        w["width_off"],
        w["cb2"],
        w["cb3_pack"],
        w["cb4"],
        max_tiles256,
        num_parts,
        rows_per_part,
        k,
        out,
    )


def hi2_moe_reduce_rdna2(
    rows: torch.Tensor, topk_w: torch.Tensor, out: torch.Tensor
) -> None:
    """Deterministic ascending-k fp32 top-k weighted reduction -> fp16."""
    torch.ops._rocm_C.hi2_moe_reduce_rdna2(rows, topk_w, out)


def hi2_moe_transform_i8_rdna2(
    x: torch.Tensor,
    src_div: int,
    expert_ids_flat: torch.Tensor,
    col_scale: torch.Tensor,
    col_off: int,
    act_offset: int,
    out_i8: torch.Tensor,
    out_sc: torch.Tensor,
) -> None:
    """Wave32 1D FWHT-128 + per-token symmetric int8 quant for HI2 MoE."""
    torch.ops._rocm_C.hi2_moe_transform_i8_rdna2(
        x,
        src_div,
        expert_ids_flat,
        col_scale,
        col_off,
        act_offset,
        out_i8,
        out_sc,
    )


def hi2_moe_swiglu_transform_i8_rdna2(
    gate_up: torch.Tensor,
    expert_ids_flat: torch.Tensor,
    col_scale: torch.Tensor,
    col_off: int,
    act_offset: int,
    gate_softcap: float,
    up_softcap: float,
    out_i8: torch.Tensor,
    out_sc: torch.Tensor,
    act_mode: int = 0,
) -> None:
    """Fused softcapped/clamped SwiGLU + 1D FWHT-128 + per-token sym int8 quant."""
    torch.ops._rocm_C.hi2_moe_swiglu_transform_i8_rdna2(
        gate_up,
        expert_ids_flat,
        col_scale,
        col_off,
        act_offset,
        gate_softcap,
        up_softcap,
        out_i8,
        out_sc,
        act_mode,
    )


def hi2_moe_gemm_a8_rdna2(
    x_i8: torch.Tensor,
    x_sc: torch.Tensor,
    x_src_div: int,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    ntpp: torch.Tensor,
    w: dict[str, torch.Tensor],
    max_tiles128: int,
    max_tiles64: int,
    block_size_m: int,
    num_parts: int,
    rows_per_part: int,
    k: int,
    out: torch.Tensor,
) -> None:
    """Single-launch K-first zero-LDS A8 sdot4 HI2 MoE GEMM (Split-K BN=128 / v6 BN=64)."""
    torch.ops._rocm_C.hi2_moe_gemm_a8_rdna2(
        x_i8,
        x_sc,
        x_src_div,
        sorted_ids,
        expert_ids,
        ntpp,
        w["kcodes_i8"],
        w["bucket_off"],
        w["row_scale_i8"],
        w["part_off"],
        w["row_id"],
        w["width_off"],
        w["cb2_i8"],
        w["cb3_i8"],
        w["cb4_i8"],
        max_tiles128,
        max_tiles64,
        block_size_m,
        num_parts,
        rows_per_part,
        k,
        out,
    )


def hi2_moe_prefill_a8_rdna2(
    x_i8: torch.Tensor,
    x_sc: torch.Tensor,
    x_src_div: int,
    sorted_ids: torch.Tensor,
    cta_info: torch.Tensor,
    w: dict[str, torch.Tensor],
    max_tiles512: int,
    num_parts: int,
    rows_per_part: int,
    k: int,
    out: torch.Tensor,
) -> None:
    """Single-launch K-first zero-LDS A8 sdot4 HI2 MoE prefill GEMM (BM=32, BN=512, KC=128)."""
    torch.ops._rocm_C.hi2_moe_prefill_a8_rdna2(
        x_i8,
        x_sc,
        x_src_div,
        sorted_ids,
        cta_info,
        w["kcodes_i8"],
        w["bucket_off"],
        w["row_scale_i8"],
        w["part_off"],
        w["row_id"],
        w["width_off"],
        w["cb2_i8"],
        w["cb3_i8"],
        w["cb4_i8"],
        max_tiles512,
        num_parts,
        rows_per_part,
        k,
        out,
    )


def hi2_moe_forward_a8_rdna2(
    x: torch.Tensor,
    flat_expert_ids: torch.Tensor,
    topk_w: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    ntpp: torch.Tensor,
    cta_info: torch.Tensor,
    w13: dict[str, torch.Tensor],
    w2: dict[str, torch.Tensor],
    w13_col_off: int,
    w13_act_offset: int,
    w2_col_off: int,
    w2_act_offset: int,
    w13_mt512: int,
    w13_mt128: int,
    w13_mt64: int,
    w2_mt512: int,
    w2_mt128: int,
    w2_mt64: int,
    block_size_m: int,
    inter_dim: int,
    hidden_dim: int,
    k13: int,
    k2: int,
    gate_cap: float,
    up_cap: float,
    act_mode: int,
    act_i8: torch.Tensor,
    act_sc: torch.Tensor,
    inter_f16: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Single-dispatch 5-stage A8 sdot4 HI2 MoE forward over caller workspaces."""
    torch.ops._rocm_C.hi2_moe_forward_a8_rdna2(
        x,
        flat_expert_ids,
        topk_w,
        sorted_ids,
        expert_ids,
        ntpp,
        cta_info,
        w13["kcodes_i8"],
        w13["bucket_off"],
        w13["row_scale_i8"],
        w13["part_off"],
        w13["row_id"],
        w13["width_off"],
        w13["cb2_i8"],
        w13["cb3_i8"],
        w13["cb4_i8"],
        w13["inv_col_scale"],
        w2["kcodes_i8"],
        w2["bucket_off"],
        w2["row_scale_i8"],
        w2["part_off"],
        w2["row_id"],
        w2["width_off"],
        w2["cb2_i8"],
        w2["cb3_i8"],
        w2["cb4_i8"],
        w2["inv_col_scale"],
        w13_col_off,
        w13_act_offset,
        w2_col_off,
        w2_act_offset,
        w13_mt512,
        w13_mt128,
        w13_mt64,
        w2_mt512,
        w2_mt128,
        w2_mt64,
        block_size_m,
        inter_dim,
        hidden_dim,
        k13,
        k2,
        gate_cap,
        up_cap,
        act_mode,
        act_i8,
        act_sc,
        inter_f16,
        out,
    )


def rdna_hint_flex_act_quant_rdna2(
    x: torch.Tensor,
    col_scale: torch.Tensor,
    had: torch.Tensor,
    transform: bool,
    xq: torch.Tensor,
    sx: torch.Tensor,
    sumq: torch.Tensor,
) -> None:
    torch.ops._rocm_C.rdna_hint_flex_act_quant_rdna2(
        x, col_scale, had, transform, xq, sx, sumq
    )


def rdna_hint_flex_gemv_i8_rdna2(
    xq: torch.Tensor,
    sx: torch.Tensor,
    sumq: torch.Tensor,
    codes: torch.Tensor,
    code_off: torch.Tensor,
    blk_params: torch.Tensor,
    param_off: torch.Tensor,
    row_consts: torch.Tensor,
    row_nbits: torch.Tensor,
    row_block: torch.Tensor,
    out: torch.Tensor,
) -> None:
    torch.ops._rocm_C.rdna_hint_flex_gemv_i8_rdna2(
        xq, sx, sumq, codes, code_off, blk_params, param_off, row_consts,
        row_nbits, row_block, out,
    )  # fmt: skip


def rdna_hint_flex_gemv_rdna2(
    x: torch.Tensor,
    codes: torch.Tensor,
    code_off: torch.Tensor,
    blk_params: torch.Tensor,
    param_off: torch.Tensor,
    row_consts: torch.Tensor,
    row_nbits: torch.Tensor,
    row_block: torch.Tensor,
    out: torch.Tensor,
) -> None:
    torch.ops._rocm_C.rdna_hint_flex_gemv_rdna2(
        x, codes, code_off, blk_params, param_off, row_consts, row_nbits,
        row_block, out,
    )  # fmt: skip


def rdna_hint_flex_dequant_rdna2(
    codes: torch.Tensor,
    code_off: torch.Tensor,
    blk_params: torch.Tensor,
    param_off: torch.Tensor,
    row_consts: torch.Tensor,
    row_nbits: torch.Tensor,
    row_block: torch.Tensor,
    out: torch.Tensor,
) -> None:
    torch.ops._rocm_C.rdna_hint_flex_dequant_rdna2(
        codes, code_off, blk_params, param_off, row_consts, row_nbits,
        row_block, out,
    )  # fmt: skip


def rdna_hint_flex_gemv2_rdna2(
    x: torch.Tensor,
    codes: torch.Tensor,
    code_off: torch.Tensor,
    blk_params: torch.Tensor,
    param_off: torch.Tensor,
    row_consts: torch.Tensor,
    row_nbits: torch.Tensor,
    row_block: torch.Tensor,
    out: torch.Tensor,
    mt: int = 0,
    rpw: int = 0,
    wpb: int = 0,
    x_pi: bool = False,
) -> None:
    """GEMV v2 with an explicit (mt, rpw, wpb) configuration (0 = automatic).

    x_pi: x is in the pair-interleaved layout written by
    rdna_hint_flex_act_transform_rdna2(..., pair_interleaved=True).
    """
    torch.ops._rocm_C.rdna_hint_flex_gemv2_rdna2(
        x, codes, code_off, blk_params, param_off, row_consts, row_nbits,
        row_block, out, mt, rpw, wpb, x_pi,
    )  # fmt: skip


def rdna_hint_flex_act_transform_rdna2(
    x: torch.Tensor,
    col_scale: torch.Tensor,
    had: torch.Tensor,
    out: torch.Tensor,
    pair_interleaved: bool = False,
    silu_mul: bool = False,
) -> None:
    torch.ops._rocm_C.rdna_hint_flex_act_transform_rdna2(
        x, col_scale, had, out, pair_interleaved, silu_mul
    )


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "rdna_hint_flex_linear_rdna2"
):

    @register_fake("_rocm_C::rdna_hint_flex_linear_rdna2")
    def _rdna_hint_flex_linear_rdna2_fake(
        x: torch.Tensor,
        col_scale: torch.Tensor,
        had: torch.Tensor,
        codes: torch.Tensor,
        code_off: torch.Tensor,
        blk_params: torch.Tensor,
        param_off: torch.Tensor,
        row_consts: torch.Tensor,
        row_nbits: torch.Tensor,
        row_block: torch.Tensor,
        transform: bool,
        decode_max_m: int,
        mode: int,
        silu_mul: bool = False,
        prefill_gemm: int = 0,
    ) -> torch.Tensor:
        return x.new_empty((x.size(0), row_nbits.size(0)))

    @register_fake("_rocm_C::rdna_hint_flex_moe_rdna2")
    def _rdna_hint_flex_moe_rdna2_fake(x: torch.Tensor, *args) -> torch.Tensor:
        return torch.empty_like(x)

    @register_fake("_rocm_C::rdna_hint_flex_gemm_rdna2")
    def _rdna_hint_flex_gemm_rdna2_fake(*args) -> None:
        return

    @register_fake("_rocm_C::rdna_hint_flex_act_quant64_rdna2")
    def _rdna_hint_flex_act_quant64_rdna2_fake(*args) -> None:
        return

    @register_fake("_rocm_C::rdna_hint_flex_i8gemm_rdna2")
    def _rdna_hint_flex_i8gemm_rdna2_fake(*args) -> None:
        return

    @register_fake("_rocm_C::rdna_hint_flex_moe_transform_rdna2")
    def _rdna_hint_flex_moe_transform_rdna2_fake(*args) -> None:
        return

    @register_fake("_rocm_C::rdna_hint_flex_moe_gemm_rdna2")
    def _rdna_hint_flex_moe_gemm_rdna2_fake(*args) -> None:
        return

    @register_fake("_rocm_C::rdna_hint_flex_act_quant_rdna2")
    def _rdna_hint_flex_act_quant_rdna2_fake(
        x: torch.Tensor,
        col_scale: torch.Tensor,
        had: torch.Tensor,
        transform: bool,
        xq: torch.Tensor,
        sx: torch.Tensor,
        sumq: torch.Tensor,
    ) -> None:
        return

    @register_fake("_rocm_C::rdna_hint_flex_gemv_i8_rdna2")
    def _rdna_hint_flex_gemv_i8_rdna2_fake(
        xq: torch.Tensor,
        sx: torch.Tensor,
        sumq: torch.Tensor,
        codes: torch.Tensor,
        code_off: torch.Tensor,
        blk_params: torch.Tensor,
        param_off: torch.Tensor,
        row_consts: torch.Tensor,
        row_nbits: torch.Tensor,
        row_block: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        return

    @register_fake("_rocm_C::rdna_hint_flex_gemv_rdna2")
    def _rdna_hint_flex_gemv_rdna2_fake(
        x: torch.Tensor,
        codes: torch.Tensor,
        code_off: torch.Tensor,
        blk_params: torch.Tensor,
        param_off: torch.Tensor,
        row_consts: torch.Tensor,
        row_nbits: torch.Tensor,
        row_block: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        return

    @register_fake("_rocm_C::rdna_hint_flex_dequant_rdna2")
    def _rdna_hint_flex_dequant_rdna2_fake(
        codes: torch.Tensor,
        code_off: torch.Tensor,
        blk_params: torch.Tensor,
        param_off: torch.Tensor,
        row_consts: torch.Tensor,
        row_nbits: torch.Tensor,
        row_block: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        return

    @register_fake("_rocm_C::rdna_hint_flex_act_transform_rdna2")
    def _rdna_hint_flex_act_transform_rdna2_fake(
        x: torch.Tensor,
        col_scale: torch.Tensor,
        had: torch.Tensor,
        out: torch.Tensor,
        pair_interleaved: bool = False,
        silu_mul: bool = False,
    ) -> None:
        return


# Own guards: a _rocm_C built before these ops existed still has the ops above, and
# register_fake on a missing op raises at import, which would break every model.
if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "hi2_moe_transform_rdna2"
):

    @register_fake("_rocm_C::hi2_moe_transform_rdna2")
    def _hi2_moe_transform_rdna2_fake(*args) -> None:
        return

    @register_fake("_rocm_C::hi2_moe_swiglu_transform_rdna2")
    def _hi2_moe_swiglu_transform_rdna2_fake(*args) -> None:
        return

    @register_fake("_rocm_C::hi2_moe_gemm_rdna2")
    def _hi2_moe_gemm_rdna2_fake(*args) -> None:
        return

    if hasattr(torch.ops._rocm_C, "hi2_moe_prefill_rdna2"):

        @register_fake("_rocm_C::hi2_moe_prefill_rdna2")
        def _hi2_moe_prefill_rdna2_fake(*args) -> None:
            return

    @register_fake("_rocm_C::hi2_moe_reduce_rdna2")
    def _hi2_moe_reduce_rdna2_fake(*args) -> None:
        return

    for _hi2_a8_op in (
        "hi2_moe_transform_i8_rdna2",
        "hi2_moe_swiglu_transform_i8_rdna2",
        "hi2_moe_gemm_a8_rdna2",
        "hi2_moe_prefill_a8_rdna2",
        "hi2_moe_forward_a8_rdna2",
        "hi2v5_transform_i8_rdna2",
        "hi2v5_transform_i8_batched_rdna2",
        "hi2v5_dense_gemm_a8_rdna2",
        "hi2v5_int8row_lookup_rdna2",
        "hi2v5_gate_sigmoid_mul_rdna2",
        "hi2v6_dense_gemm_a8_rdna2",
        "hi2v6_moe_gemm_a8_rdna2",
        "hi2v6_moe_prefill_a8_rdna2",
        "hi2v6_moe_forward_a8_rdna2",
        "gemm_w8a8_i8_prequant_rdna2",
        "gemm_w8a8_i8_prequant_multiseg_rdna2",
    ):
        if hasattr(torch.ops._rocm_C, _hi2_a8_op):

            @register_fake(f"_rocm_C::{_hi2_a8_op}")
            def _hi2_a8_fake(*args) -> None:
                return


def hi2v5_transform_i8_rdna2(
    x: torch.Tensor,
    inv_col_scale: torch.Tensor,
    col_seed: int,
    col_off: int,
    rot_in: int,
    out_i8: torch.Tensor,
    out_sc: torch.Tensor,
) -> None:
    torch.ops._rocm_C.hi2v5_transform_i8_rdna2(
        x, inv_col_scale, col_seed, col_off, rot_in, out_i8, out_sc
    )


def hi2v5_transform_i8_batched_rdna2(
    x: torch.Tensor,
    inv_col_scales: torch.Tensor,
    col_seed: int,
    col_off: int,
    rot_in: int,
    out_i8: torch.Tensor,
    out_sc: torch.Tensor,
) -> None:
    torch.ops._rocm_C.hi2v5_transform_i8_batched_rdna2(
        x, inv_col_scales, col_seed, col_off, rot_in, out_i8, out_sc
    )


def hi2v5_gate_sigmoid_mul_rdna2(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    out: torch.Tensor,
) -> None:
    torch.ops._rocm_C.hi2v5_gate_sigmoid_mul_rdna2(x, gate_weight, out)


def hi2v5_dense_gemm_a8_rdna2(
    x_i8: torch.Tensor,
    x_sc: torch.Tensor,
    codes: torch.Tensor,
    block_off: torch.Tensor,
    block_nbits: torch.Tensor,
    row_scale: torch.Tensor,
    cb2_i8: torch.Tensor,
    cb3_i8: torch.Tensor,
    cb4_i8: torch.Tensor,
    out: torch.Tensor,
    out_col_off: int = 0,
) -> None:
    torch.ops._rocm_C.hi2v5_dense_gemm_a8_rdna2(
        x_i8,
        x_sc,
        codes,
        block_off,
        block_nbits,
        row_scale,
        cb2_i8,
        cb3_i8,
        cb4_i8,
        out,
        out_col_off,
    )


def hi2v5_int8row_lookup_rdna2(
    weight_i8: torch.Tensor,
    scale_f16: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    start: int = 0,
    end: int = -1,
) -> None:
    torch.ops._rocm_C.hi2v5_int8row_lookup_rdna2(
        weight_i8, scale_f16, ids, out, start, end
    )


def hi2v6_dense_gemm_a8_rdna2(
    x_i8: torch.Tensor,
    x_sc: torch.Tensor,
    codes: torch.Tensor,
    tile_off: torch.Tensor,
    tile_code_id: torch.Tensor,
    row_scale: torch.Tensor,
    cb3_a: torch.Tensor,
    cb3_b: torch.Tensor,
    uniform_cid: int,
    out: torch.Tensor,
    out_col_off: int = 0,
    apply_row_scale: bool = True,
) -> None:
    torch.ops._rocm_C.hi2v6_dense_gemm_a8_rdna2(
        x_i8,
        x_sc,
        codes,
        tile_off,
        tile_code_id,
        row_scale,
        cb3_a,
        cb3_b,
        uniform_cid,
        out,
        out_col_off,
        apply_row_scale,
    )


def hi2v6_moe_gemm_a8_rdna2(
    x_i8: torch.Tensor,
    x_sc: torch.Tensor,
    x_src_div: int,
    flat_expert_ids: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    ntpp: torch.Tensor,
    codes: torch.Tensor,
    tile_off: torch.Tensor,
    tile_code_id: torch.Tensor,
    row_scale: torch.Tensor,
    part_off: torch.Tensor,
    cb3_a: torch.Tensor,
    cb3_b: torch.Tensor,
    uniform_cid: int,
    block_size_m: int,
    num_experts: int,
    num_parts: int,
    rows_per_part: int,
    k: int,
    out: torch.Tensor,
) -> None:
    torch.ops._rocm_C.hi2v6_moe_gemm_a8_rdna2(
        x_i8,
        x_sc,
        x_src_div,
        flat_expert_ids,
        sorted_ids,
        expert_ids,
        ntpp,
        codes,
        tile_off,
        tile_code_id,
        row_scale,
        part_off,
        cb3_a,
        cb3_b,
        uniform_cid,
        block_size_m,
        num_experts,
        num_parts,
        rows_per_part,
        k,
        out,
    )


def hi2v6_moe_prefill_a8_rdna2(
    x_i8: torch.Tensor,
    x_sc: torch.Tensor,
    x_src_div: int,
    sorted_ids: torch.Tensor,
    cta_info: torch.Tensor,
    codes: torch.Tensor,
    tile_off: torch.Tensor,
    tile_code_id: torch.Tensor,
    row_scale: torch.Tensor,
    part_off: torch.Tensor,
    cb3_a: torch.Tensor,
    cb3_b: torch.Tensor,
    uniform_cid: int,
    num_experts: int,
    num_parts: int,
    rows_per_part: int,
    k: int,
    out: torch.Tensor,
) -> None:
    torch.ops._rocm_C.hi2v6_moe_prefill_a8_rdna2(
        x_i8,
        x_sc,
        x_src_div,
        sorted_ids,
        cta_info,
        codes,
        tile_off,
        tile_code_id,
        row_scale,
        part_off,
        cb3_a,
        cb3_b,
        uniform_cid,
        num_experts,
        num_parts,
        rows_per_part,
        k,
        out,
    )


def hi2v6_moe_forward_a8_rdna2(
    x: torch.Tensor,
    flat_expert_ids: torch.Tensor,
    topk_w: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    ntpp: torch.Tensor,
    cta_info: torch.Tensor,
    w13: dict[str, torch.Tensor],
    w2: dict[str, torch.Tensor],
    w13_col_off: int,
    w13_act_offset: int,
    w2_col_off: int,
    w2_act_offset: int,
    block_size_m: int,
    num_experts: int,
    inter_dim: int,
    hidden_dim: int,
    k13: int,
    k2: int,
    gate_cap: float,
    up_cap: float,
    act_mode: int,
    act_i8: torch.Tensor,
    act_sc: torch.Tensor,
    inter_f16: torch.Tensor,
    out: torch.Tensor,
) -> None:
    torch.ops._rocm_C.hi2v6_moe_forward_a8_rdna2(
        x,
        flat_expert_ids,
        topk_w,
        sorted_ids,
        expert_ids,
        ntpp,
        cta_info,
        w13["codes"],
        w13["tile_off"],
        w13["tile_code_id"],
        w13["row_scale"],
        w13["part_off"],
        w13["cb3_a"],
        w13["cb3_b"],
        int(w13["uniform_cid"]),
        w2["codes"],
        w2["tile_off"],
        w2["tile_code_id"],
        w2["row_scale"],
        w2["part_off"],
        w2["cb3_a"],
        w2["cb3_b"],
        int(w2["uniform_cid"]),
        w13_col_off,
        w13_act_offset,
        w2_col_off,
        w2_act_offset,
        block_size_m,
        num_experts,
        inter_dim,
        hidden_dim,
        k13,
        k2,
        gate_cap,
        up_cap,
        act_mode,
        act_i8,
        act_sc,
        inter_f16,
        out,
    )


def fitq_decode_tiles_rdna2(
    streams: torch.Tensor,
    code_id: int,
    out_u8: torch.Tensor,
) -> None:
    """Decode FITQ trellis tiles [num_tiles, W] u32 -> [num_tiles, 16, 16] uint8."""
    torch.ops._rocm_C.fitq_decode_tiles_rdna2(streams, code_id, out_u8)


def fitq_unrotate_plain8_rdna2(
    u8: torch.Tensor,
    s_row: torch.Tensor,
    sign_in: torch.Tensor,
    rot_in: int,
    out_signs: torch.Tensor,
    rot_out: int,
    out_f16: torch.Tensor,
) -> None:
    """Unrotate FITQ plain8 weight matrix into fp16."""
    torch.ops._rocm_C.fitq_unrotate_plain8_rdna2(
        u8, s_row, sign_in, rot_in, out_signs, rot_out, out_f16
    )


def fitq_moe_transform_i8_rdna2(
    x: torch.Tensor,
    sign_in: torch.Tensor,
    rot_in: int,
    out_i8: torch.Tensor,
    out_sc: torch.Tensor,
    out_sum: torch.Tensor,
) -> None:
    """Apply FITQ Hadamard input rotation and symmetric per-token INT8 quant."""
    torch.ops._rocm_C.fitq_moe_transform_i8_rdna2(
        x, sign_in, rot_in, out_i8, out_sc, out_sum
    )


def fitq_moe_swiglu_transform_i8_rdna2(
    gu_f16: torch.Tensor,
    local_eids: torch.Tensor,
    w13_out_signs: torch.Tensor,
    w13_rot_out: int,
    w2_sign_in: torch.Tensor,
    w2_rot_in: int,
    out_i8: torch.Tensor,
    out_sc: torch.Tensor,
    out_sum: torch.Tensor,
) -> None:
    """Fused w13 output unrotation + SwiGLU + w2 input rotation/INT8 quant."""
    torch.ops._rocm_C.fitq_moe_swiglu_transform_i8_rdna2(
        gu_f16,
        local_eids,
        w13_out_signs,
        w13_rot_out,
        w2_sign_in,
        w2_rot_in,
        out_i8,
        out_sc,
        out_sum,
    )


def fitq_moe_gemm_a8_rdna2(
    x_i8: torch.Tensor,
    x_sc: torch.Tensor,
    x_sum: torch.Tensor,
    x_src_div: int,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    ntpp: torch.Tensor,
    w: dict[str, Any],
    block_size_m: int,
    n: int,
    k: int,
    out: torch.Tensor,
) -> None:
    """Single-launch zero-LDS FITQ A8 sdot4 decode GEMM."""
    torch.ops._rocm_C.fitq_moe_gemm_a8_rdna2(
        x_i8,
        x_sc,
        x_sum,
        x_src_div,
        sorted_ids,
        expert_ids,
        ntpp,
        w["streams"],
        w["expert_off"],
        w["expert_code"],
        w["eff_scale"],
        out,
        block_size_m,
        n,
        k,
    )


def fitq_moe_prefill_a8_rdna2(
    x_i8: torch.Tensor,
    x_sc: torch.Tensor,
    x_sum: torch.Tensor,
    x_src_div: int,
    sorted_ids: torch.Tensor,
    cta_info: torch.Tensor,
    w: dict[str, Any],
    n: int,
    k: int,
    out: torch.Tensor,
) -> None:
    """Tiled LDS FITQ A8 sdot4 prefill GEMM."""
    torch.ops._rocm_C.fitq_moe_prefill_a8_rdna2(
        x_i8,
        x_sc,
        x_sum,
        x_src_div,
        sorted_ids,
        cta_info,
        w["streams"],
        w["expert_off"],
        w["expert_code"],
        w["eff_scale"],
        out,
        n,
        k,
    )


def fitq_moe_unrot_reduce_rdna2(
    rows: torch.Tensor,
    local_eids: torch.Tensor,
    topk_w: torch.Tensor,
    w2_out_signs: torch.Tensor,
    w2_rot_out: int,
    out: torch.Tensor,
) -> None:
    """Fused w2 output unrotation and top-k weighted reduction."""
    torch.ops._rocm_C.fitq_moe_unrot_reduce_rdna2(
        rows, local_eids, topk_w, w2_out_signs, w2_rot_out, out
    )


def fitq_map_eids_rdna2(
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    out_local_eids: torch.Tensor,
) -> None:
    """Map global topk expert IDs to local EP IDs on GPU in one launch."""
    torch.ops._rocm_C.fitq_map_eids_rdna2(topk_ids, expert_map, out_local_eids)


def fitq_moe_decode_splitk_a8_rdna2(
    x_i8: torch.Tensor,
    x_sc: torch.Tensor,
    x_sum: torch.Tensor,
    x_src_div: int,
    local_eids: torch.Tensor,
    w: dict[str, Any],
    n: int,
    k: int,
    out: torch.Tensor,
) -> None:
    """Direct-pair Split-K=4 FITQ A8 sdot4 decode GEMM (no moe_align)."""
    torch.ops._rocm_C.fitq_moe_decode_splitk_a8_rdna2(
        x_i8,
        x_sc,
        x_sum,
        x_src_div,
        local_eids,
        w["streams"],
        w["expert_off"],
        w["expert_code"],
        w["eff_scale"],
        out,
        n,
        k,
    )


if hasattr(torch.ops, "_rocm_C"):
    for _fitq_op in (
        "fitq_decode_tiles_rdna2",
        "fitq_unrotate_plain8_rdna2",
        "fitq_moe_transform_i8_rdna2",
        "fitq_moe_swiglu_transform_i8_rdna2",
        "fitq_moe_gemm_a8_rdna2",
        "fitq_moe_prefill_a8_rdna2",
        "fitq_moe_unrot_reduce_rdna2",
        "fitq_map_eids_rdna2",
        "fitq_moe_decode_splitk_a8_rdna2",
    ):
        if hasattr(torch.ops._rocm_C, _fitq_op):

            @register_fake(f"_rocm_C::{_fitq_op}")
            def _fitq_fake(*args) -> None:
                return


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "rdna_hint_flex_dense_gemm_rdna2"
):

    @register_fake("_rocm_C::rdna_hint_flex_dense_gemm_rdna2")
    def _rdna_hint_flex_dense_gemm_rdna2_fake(
        x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, design: int = -1
    ) -> None:
        return


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "gemm_w8a8_i8_rdna2"):

    @register_fake("_rocm_C::gemm_w8a8_i8_rdna2")
    def _gemm_w8a8_i8_rdna2_fake(
        x: torch.Tensor,
        w_i8: torch.Tensor,
        w_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        design: int = -1,
        w_colsum: torch.Tensor | None = None,
        asym: bool = False,
        shift: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return x.new_empty((x.shape[0], w_i8.shape[0]))


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "rdna_hc_up_gate_mix_prefill_i8"
):

    @register_fake("_rocm_C::rdna_hc_up_gate_mix_prefill_i8")
    def _rdna_hc_up_gate_mix_prefill_i8_fake(
        dai: torch.Tensor,
        w_up_i8: torch.Tensor,
        w_up_scale: torch.Tensor,
        xn: torch.Tensor,
        lora_rank: int,
        hc_count: int,
        w_colsum: torch.Tensor | None = None,
        asym: bool = False,
        shift: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        rot: int = 0,
    ) -> torch.Tensor:
        return xn.new_empty((dai.shape[0], xn.shape[1] // hc_count))


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "se_gate_mul_f16_rdna2"
):

    @register_fake("_rocm_C::se_gate_mul_f16_rdna2")
    def _se_gate_mul_f16_rdna2_fake(
        x: torch.Tensor,
        w_gate: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        return None


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "se_prefill_w8a8_rdna2"
):

    @register_fake("_rocm_C::se_prefill_w8a8_rdna2")
    def _se_prefill_w8a8_rdna2_fake(
        x: torch.Tensor,
        w1_i8: torch.Tensor,
        s1: torch.Tensor,
        b1: torch.Tensor | None,
        w1_colsum: torch.Tensor | None,
        shift1: torch.Tensor | None,
        w2_i8: torch.Tensor,
        s2: torch.Tensor,
        b2: torch.Tensor | None,
        w2_colsum: torch.Tensor | None,
        shift2: torch.Tensor | None,
        w_gate: torch.Tensor,
        asym: bool = False,
        x_i8_out: torch.Tensor | None = None,
        x_scale_out: torch.Tensor | None = None,
        x_base_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return x.new_empty((x.shape[0], w2_i8.shape[0]))


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "w8a8_quant_act_rdna2"):

    @register_fake("_rocm_C::w8a8_quant_act_rdna2")
    def _w8a8_quant_act_rdna2_fake(
        x: torch.Tensor,
        asym: bool = False,
        shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m, k = x.shape
        return (
            x.new_empty((m, k), dtype=torch.int8),
            x.new_empty((m,), dtype=torch.float32),
            x.new_empty((m,), dtype=torch.float32),
        )


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "gdn_gated_rms_norm_quant_rdna2"
):

    @register_fake("_rocm_C::gdn_gated_rms_norm_quant_rdna2")
    def _gdn_gated_rms_norm_quant_rdna2_fake(
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        act_is_sigmoid: int = 0,
        asym: bool = False,
        shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m, hv, v = x.shape
        return (
            x.new_empty((m, hv * v), dtype=torch.int8),
            x.new_empty((m,), dtype=torch.float32),
            x.new_empty((m,), dtype=torch.float32),
        )


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "qsa_gate_mul_quant_rdna2"
):

    @register_fake("_rocm_C::qsa_gate_mul_quant_rdna2")
    def _qsa_gate_mul_quant_rdna2_fake(
        x: torch.Tensor,
        gate: torch.Tensor,
        asym: bool = False,
        shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m, k = x.shape
        return (
            x.new_empty((m, k), dtype=torch.int8),
            x.new_empty((m,), dtype=torch.float32),
            x.new_empty((m,), dtype=torch.float32),
        )


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "qsa_gate_mul_f16_rdna2"
):

    @register_fake("_rocm_C::qsa_gate_mul_f16_rdna2")
    def _qsa_gate_mul_f16_rdna2_fake(
        x: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        return x.new_empty(x.shape)


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "rdna_hc_down_up_mix_prefill_i8"
):

    @register_fake("_rocm_C::rdna_hc_down_up_mix_prefill_i8")
    def _rdna_hc_down_up_mix_prefill_i8_fake(
        y_i8: torch.Tensor,
        y_scale: torch.Tensor,
        y_base: torch.Tensor,
        w_down_i8: torch.Tensor,
        w_down_scale: torch.Tensor,
        w_down_bias: torch.Tensor | None,
        w_down_colsum: torch.Tensor | None,
        asym_down: bool,
        w_up_i8: torch.Tensor,
        w_up_scale: torch.Tensor,
        xn: torch.Tensor,
        lora_rank: int,
        hc_count: int,
        w_up_colsum: torch.Tensor | None = None,
        asym_up: bool = False,
        up_shift: torch.Tensor | None = None,
        up_bias: torch.Tensor | None = None,
        rot: int = 0,
        inj_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return xn.new_empty((y_i8.shape[0], xn.shape[1] // hc_count))


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "gemm_skinny_n_f16_rdna2"
):

    @register_fake("_rocm_C::gemm_skinny_n_f16_rdna2")
    def _gemm_skinny_n_f16_rdna2_fake(
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return x.new_empty((x.shape[0], w.shape[0]))


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "rdna_hint_flex_gemv2_rdna2"
):

    @register_fake("_rocm_C::rdna_hint_flex_gemv2_rdna2")
    def _rdna_hint_flex_gemv2_rdna2_fake(
        x: torch.Tensor,
        codes: torch.Tensor,
        code_off: torch.Tensor,
        blk_params: torch.Tensor,
        param_off: torch.Tensor,
        row_consts: torch.Tensor,
        row_nbits: torch.Tensor,
        row_block: torch.Tensor,
        out: torch.Tensor,
        mt: int,
        rpw: int,
        wpb: int,
        x_pi: bool,
    ) -> None:
        return


def moe_mxfp4_gemm_rdna2(
    a: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_size_m: int,
    mul_topk_weight: bool,
    output_topk: int,
) -> None:
    torch.ops._rocm_C.moe_mxfp4_gemm_rdna2(
        a,
        c,
        b_q_weight,
        b_scales,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
    )


def moe_nvfp4_gemm_rdna2(
    a: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    b_globals: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_size_m: int,
    mul_topk_weight: bool,
    output_topk: int,
) -> None:
    torch.ops._rocm_C.moe_nvfp4_gemm_rdna2(
        a,
        c,
        b_q_weight,
        b_scales,
        b_globals,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
    )


def moe_mxfp8_gemm_rdna2(
    a: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_size_m: int,
    mul_topk_weight: bool,
    output_topk: int,
) -> None:
    torch.ops._rocm_C.moe_mxfp8_gemm_rdna2(
        a,
        c,
        b_q_weight,
        b_scales,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
    )


def moe_prefill_cta_rdna2(
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_experts: int,
    block_size_m: int,
) -> torch.Tensor:
    """Work list (int32 [blocks, 4]) of the prefill expert GEMMs below for a layout
    padded to ``block_size_m`` rows per expert block."""
    return torch.ops._rocm_C.moe_prefill_cta_rdna2(
        expert_ids, num_tokens_post_padded, num_experts, block_size_m
    )


def moe_nvfp4_bm_rdna2(
    a: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    b_globals: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    cta_info: torch.Tensor,
    top_k: int,
    mul_topk_weight: bool,
    output_topk: int,
) -> None:
    torch.ops._rocm_C.moe_nvfp4_bm_rdna2(
        a,
        c,
        b_q_weight,
        b_scales,
        b_globals,
        topk_weights,
        sorted_token_ids,
        cta_info,
        top_k,
        mul_topk_weight,
        output_topk,
    )


def moe_mxfp8_bm_rdna2(
    a: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    cta_info: torch.Tensor,
    top_k: int,
    mul_topk_weight: bool,
    output_topk: int,
) -> None:
    torch.ops._rocm_C.moe_mxfp8_bm_rdna2(
        a,
        c,
        b_q_weight,
        b_scales,
        topk_weights,
        sorted_token_ids,
        cta_info,
        top_k,
        mul_topk_weight,
        output_topk,
    )


def moe_prefill_act_quant_rdna2(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """fp16 [rows, K] -> (int8 [rows, K], fp32 [rows, K / 32]): per (row, 32 K) absmax
    / 127 scales, K permuted inside every 8-K word (input of moe_nvfp4_bm_i8_rdna2)."""
    return torch.ops._rocm_C.moe_prefill_act_quant_rdna2(a)


def moe_nvfp4_bm_i8_rdna2(
    a8: torch.Tensor,
    sa: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    b_globals: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    cta_info: torch.Tensor,
    top_k: int,
    mul_topk_weight: bool,
    output_topk: int,
) -> None:
    torch.ops._rocm_C.moe_nvfp4_bm_i8_rdna2(
        a8,
        sa,
        c,
        b_q_weight,
        b_scales,
        b_globals,
        topk_weights,
        sorted_token_ids,
        cta_info,
        top_k,
        mul_topk_weight,
        output_topk,
    )


def moe_nvfp4_gemm_swiglu_rdna2(
    gate_up: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    b_globals: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_size_m: int,
    mul_topk_weight: bool,
    output_topk: int,
    gate_cap: float,
    up_cap: float,
) -> None:
    """`moe_nvfp4_gemm_rdna2` on the activations ``swiglu(gate_up)``: ``gate_up`` is the
    ``[rows, 2K]`` ``[gate | up]`` output of the first GEMM and the softcapped SwiGLU
    (the arithmetic of ``inkling2_glue_swiglu``, rounded to fp16) is applied while the
    kernel loads its activation tile."""
    torch.ops._rocm_C.moe_nvfp4_gemm_swiglu_rdna2(
        gate_up,
        c,
        b_q_weight,
        b_scales,
        b_globals,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
        gate_cap,
        up_cap,
    )


def moe_mxfp8_gemm_swiglu_rdna2(
    gate_up: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_size_m: int,
    mul_topk_weight: bool,
    output_topk: int,
    gate_cap: float,
    up_cap: float,
) -> None:
    """`moe_mxfp8_gemm_rdna2` on ``swiglu(gate_up)`` (see
    `moe_nvfp4_gemm_swiglu_rdna2`)."""
    torch.ops._rocm_C.moe_mxfp8_gemm_swiglu_rdna2(
        gate_up,
        c,
        b_q_weight,
        b_scales,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
        gate_cap,
        up_cap,
    )


def moe_nvfp4_gemm_hybrid_rdna2(
    a: torch.Tensor,
    c: torch.Tensor,
    dev_q_weight: torch.Tensor,
    dev_scales: torch.Tensor,
    dev_globals: torch.Tensor,
    host_q_weight: torch.Tensor,
    host_scales: torch.Tensor,
    host_globals: torch.Tensor,
    resident_map: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_size_m: int,
    mul_topk_weight: bool,
    output_topk: int,
) -> None:
    torch.ops._rocm_C.moe_nvfp4_gemm_hybrid_rdna2(
        a,
        c,
        dev_q_weight,
        dev_scales,
        dev_globals,
        host_q_weight,
        host_scales,
        host_globals,
        resident_map,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
    )


def moe_nvfp4_gemm_swiglu_hybrid_rdna2(
    gate_up: torch.Tensor,
    c: torch.Tensor,
    dev_q_weight: torch.Tensor,
    dev_scales: torch.Tensor,
    dev_globals: torch.Tensor,
    host_q_weight: torch.Tensor,
    host_scales: torch.Tensor,
    host_globals: torch.Tensor,
    resident_map: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_size_m: int,
    mul_topk_weight: bool,
    output_topk: int,
    gate_cap: float,
    up_cap: float,
) -> None:
    torch.ops._rocm_C.moe_nvfp4_gemm_swiglu_hybrid_rdna2(
        gate_up,
        c,
        dev_q_weight,
        dev_scales,
        dev_globals,
        host_q_weight,
        host_scales,
        host_globals,
        resident_map,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
        gate_cap,
        up_cap,
    )


def moe_mxfp8_gemm_hybrid_rdna2(
    a: torch.Tensor,
    c: torch.Tensor,
    dev_q_weight: torch.Tensor,
    dev_scales: torch.Tensor,
    host_q_weight: torch.Tensor,
    host_scales: torch.Tensor,
    resident_map: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_size_m: int,
    mul_topk_weight: bool,
    output_topk: int,
) -> None:
    torch.ops._rocm_C.moe_mxfp8_gemm_hybrid_rdna2(
        a,
        c,
        dev_q_weight,
        dev_scales,
        host_q_weight,
        host_scales,
        resident_map,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
    )


def moe_mxfp8_gemm_swiglu_hybrid_rdna2(
    gate_up: torch.Tensor,
    c: torch.Tensor,
    dev_q_weight: torch.Tensor,
    dev_scales: torch.Tensor,
    host_q_weight: torch.Tensor,
    host_scales: torch.Tensor,
    resident_map: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_size_m: int,
    mul_topk_weight: bool,
    output_topk: int,
    gate_cap: float,
    up_cap: float,
) -> None:
    torch.ops._rocm_C.moe_mxfp8_gemm_swiglu_hybrid_rdna2(
        gate_up,
        c,
        dev_q_weight,
        dev_scales,
        host_q_weight,
        host_scales,
        resident_map,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
        gate_cap,
        up_cap,
    )


_INKLING2_MAX_SPLITS = 256  # kI2MaxSplits of csrc/rocm/inkling2_attn_rdna2.cu

#: ``VLLM_INKLING2_DECODE_FUSED`` picks the decode kernel of `inkling2_attention`
#: (``docs/rdna2/inkling2-attn-kernels.md`` section 11): ``1`` (default) runs the
#: q_len == 1 requests of sliding-window layers in the fused kernel (all splits of a
#: (request, q head) in one CTA, merged in LDS: one launch, no partial rows, no combine
#: launch), ``0`` restores the shipped split-K decode kernel + combine launch for every
#: layer, ``2`` also fuses the full-attention layers of a single-request batch (faster
#: than split-K + combine at every depth for one request, 2x slower at depth for two or
#: more; checked end to end up to 28k of context only: opt-in).  Read once at import
#: (the split factors are baked into a captured CUDA graph).
_INKLING2_DECODE_FUSED = os.environ.get("VLLM_INKLING2_DECODE_FUSED", "1")

#: ``VLLM_INKLING2_PREFILL_ATTN_TILE`` picks the tile kernel of `inkling2_attention`, the
#: one that serves every request of two or more query tokens (prefill chunks, draft
#: verification; ``docs/rdna2/inkling2-attn-kernels.md`` section 12): ``1`` (default) runs
#: the pipelined kernel (four CTAs per WGP, K / V loads hidden behind the other half of
#: the tile, the probabilities kept in registers, bank-conflict free V tile, bias / mask
#: work skipped on the interior tiles of a long context): the same fp32 operations in
#: the same order, so bit-identical outputs, and 1.4x-1.5x faster per visit at 16k-144k
#: of context (sliding layers of at most 32 query tokens keep the shipped kernel, which
#: is 1-11% faster there); ``0`` restores the shipped kernel for every call.  Read once
#: at import (a captured CUDA graph bakes the kernel in).
_INKLING2_PREFILL_ATTN_TILE = os.environ.get("VLLM_INKLING2_PREFILL_ATTN_TILE", "1")


def inkling2_attention_workspace_numel(
    num_reqs: int,
    num_tokens: int,
    num_q_heads: int,
    splits_decode: int,
    splits_tile: int,
) -> int:
    """fp32 elements of the split-K workspace used by `inkling2_attention`.

    A decode request (one query token) keeps `splits_decode` partials (none with
    `splits_decode == 0`, the fused decode kernel), every token of a multi-token
    request keeps `splits_tile` partials; a partial is a 128-wide fp32 accumulator
    plus the (max, sum) softmax state per q head.
    """
    rows = splits_decode * num_reqs + splits_tile * num_tokens
    return rows * num_q_heads * (128 + 2)


def inkling2_attention_splits(
    num_reqs: int,
    num_kv_heads: int,
    window: int,
    max_seq_len: int,
    max_query_len: int,
) -> tuple[int, int]:
    """Split-K factors `(splits_decode, splits_tile)` for `inkling2_attention`.

    Upper bounds: the kernels split every request into at most that many
    partials and use fewer when the context is short, so a CUDA graph captured
    with the bounds for `max_seq_len` serves every shorter sequence.  Decode
    waves stream 16-key super-tiles (512 B per key and kv head); ~256 waves
    saturate DRAM on a V620 and keep the latency chain of a short window at
    two super-tiles per wave (measured sweeps: docs/rdna2/inkling2-attn-kernels.md).
    A tile CTA owns 16 query tokens of one kv head and the GPU wants ~144 CTAs.

    `splits_decode == 0` selects the fused decode kernel (see
    ``VLLM_INKLING2_DECODE_FUSED``): it is returned for sliding-window layers,
    whose window of ~1k keys is a single short DRAM burst that a split-K kernel
    pays two launches for.
    """
    cap = _INKLING2_MAX_SPLITS
    # keys a request can attend: the window (+ super-tile slack) or the context
    keys = window + 16 if window > 0 else max_seq_len
    groups = max(num_reqs * num_kv_heads, 1)
    mode = _INKLING2_DECODE_FUSED
    fused = mode not in ("", "0") and (window > 0 or (mode == "2" and num_reqs == 1))
    splits_decode = (
        0 if fused else min(max(-(-256 // groups), 1), max(-(-keys // 16) // 2, 1), cap)
    )
    tiles = -(-max_query_len // 16)
    ctas = tiles * groups
    splits_tile = 1
    if max_query_len > 1 and ctas < 144:
        key_tiles = -(-(keys + 16) // 64)
        splits_tile = min(max(-(-144 // ctas), 1), max(key_tiles // 4, 1), 16)
    return splits_decode, splits_tile


def inkling2_sconv_static(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    conv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    stream_offset: int,
    num_kv_heads: int,
    block_size: int,
    write_state: bool,
) -> None:
    """Static short conv over the paged conv state (``[blocks, H, S, W]`` fp16 ring).

    ``write_state`` writes this step's raw inputs back from the same kernel and is
    only valid when no request has more than one token; larger chunks follow this op
    with ``inkling2_conv_state_write``.
    """
    torch.ops._rocm_C.inkling2_sconv_static(
        x,
        weight,
        out,
        conv_cache,
        block_table,
        seq_idx,
        query_start_loc,
        seq_lens,
        stream_offset,
        num_kv_heads,
        block_size,
        write_state,
    )


def inkling2_sconv_dynamic(
    x: torch.Tensor,
    static_weight: torch.Tensor,
    dyn: torch.Tensor,
    out: torch.Tensor,
    conv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    stream_offset: int,
    num_kv_heads: int,
    block_size: int,
    write_state: bool,
) -> None:
    torch.ops._rocm_C.inkling2_sconv_dynamic(
        x,
        static_weight,
        dyn,
        out,
        conv_cache,
        block_table,
        seq_idx,
        query_start_loc,
        seq_lens,
        stream_offset,
        num_kv_heads,
        block_size,
        write_state,
    )


def inkling2_conv_state_write(
    x: torch.Tensor,
    conv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    stream_offset: int,
    num_kv_heads: int,
    block_size: int,
) -> None:
    """Write the raw inputs of one stream into the conv state ring (the last
    ``S`` positions of every (block, chunk) intersection), after the op that read
    the history of this step."""
    torch.ops._rocm_C.inkling2_conv_state_write(
        x,
        conv_cache,
        block_table,
        seq_idx,
        query_start_loc,
        seq_lens,
        stream_offset,
        num_kv_heads,
        block_size,
    )


def inkling2_kv_prep(
    xk: torch.Tensor,
    xv: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    k_dyn: torch.Tensor | None,
    v_dyn: torch.Tensor | None,
    conv_cache: torch.Tensor,
    conv_block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    k_stream_offset: int,
    v_stream_offset: int,
    conv_block_size: int,
    write_state: bool,
    k_clip: float,
    rms_eps: float,
) -> None:
    torch.ops._rocm_C.inkling2_kv_prep(
        xk,
        xv,
        k_weight,
        v_weight,
        k_dyn,
        v_dyn,
        conv_cache,
        conv_block_table,
        seq_idx,
        query_start_loc,
        seq_lens,
        kv_cache,
        kv_slot_mapping,
        k_stream_offset,
        v_stream_offset,
        conv_block_size,
        write_state,
        k_clip,
        rms_eps,
    )


def inkling2_attention(
    q: torch.Tensor,
    rel: torch.Tensor,
    sink: torch.Tensor,
    gate: torch.Tensor | None,
    q_scale: torch.Tensor,
    rel_scale: torch.Tensor,
    rel_proj_t: torch.Tensor,
    positions: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
    window: int,
    rel_extent: int,
    log_scale: bool,
    log_alpha: float,
    log_n_floor: float,
    q_clip: float,
    rel_clip: float,
    max_query_len: int,
    splits_decode: int,
    splits_tile: int,
    *,
    tile_impl: int | None = None,
) -> None:
    """``tile_impl``: 0 = shipped tile kernel, 1 = pipelined tile kernel; ``None`` takes
    ``VLLM_INKLING2_PREFILL_ATTN_TILE``, except that a sliding layer of at most 32 query
    tokens (two query tiles: a few key tiles per CTA, latency bound) keeps the shipped
    kernel (``docs/rdna2/inkling2-attn-kernels.md`` section 12.3)."""
    if tile_impl is None:
        small_sliding = window > 0 and max_query_len <= 32
        tile_impl = (
            0 if _INKLING2_PREFILL_ATTN_TILE in ("", "0") or small_sliding else 1
        )
    torch.ops._rocm_C.inkling2_attention(
        q,
        rel,
        sink,
        gate,
        q_scale,
        rel_scale,
        rel_proj_t,
        positions,
        kv_cache,
        block_table,
        seq_lens,
        query_start_loc,
        out,
        workspace,
        window,
        rel_extent,
        log_scale,
        log_alpha,
        log_n_floor,
        q_clip,
        rel_clip,
        max_query_len,
        splits_decode,
        splits_tile,
        tile_impl,
    )


def inkling2_dspark_store_taps(
    srcs: list[torch.Tensor], dst: torch.Tensor, num_rows: int
) -> None:
    """dst[row, t * H:(t + 1) * H] = bf16(srcs[t][row]) for up to 4 taps.

    The sources are fp32 / fp16 / bf16 [rows, H] tensors of one dtype; dst is a
    bf16 [rows, taps * H] buffer.
    """
    torch.ops._rocm_C.inkling2_dspark_store_taps(srcs, dst, num_rows)


def inkling2_dspark_mix_rms(
    taps: torch.Tensor,
    fuse_weight: torch.Tensor,
    norm_w: torch.Tensor,
    out: torch.Tensor,
    qsl: torch.Tensor | None,
    num_rejected: torch.Tensor | None,
    num_rows: int,
    alpha_row0: int,
    eps: float,
) -> None:
    """DFlare mix + RMSNorm: out[l, i] = rmsnorm(sum_t softmax(fuse_weight[row0
    + l])[t] * tap_t[src(i)]) * norm_w[l] with fp32 math, fp16 output.

    With qsl / num_rejected, src(i) = qsl[i + 1] - num_rejected[i] - 1 (the last
    committed row of request i); otherwise src(i) = i.
    """
    torch.ops._rocm_C.inkling2_dspark_mix_rms(
        taps, fuse_weight, norm_w, out, qsl, num_rejected, num_rows, alpha_row0, eps
    )


def inkling2_dspark_embed_block(
    ids: torch.Tensor,
    embed: torch.Tensor,
    embed_norm_w: torch.Tensor,
    mask_embed: torch.Tensor,
    in_norm_w: torch.Tensor,
    resid: torch.Tensor,
    xn: torch.Tensor,
    num_rows: int,
    block: int,
    eps: float,
) -> None:
    """Draft block input: row % block == 0 -> embed_norm(embed[id]), else
    mask_embed; resid (fp32) = row, xn (fp16) = rmsnorm(row) * in_norm_w."""
    torch.ops._rocm_C.inkling2_dspark_embed_block(
        ids, embed, embed_norm_w, mask_embed, in_norm_w, resid, xn, num_rows, block, eps
    )


def inkling2_dspark_add_rmsnorm(
    resid: torch.Tensor,
    delta: torch.Tensor,
    norm_w: torch.Tensor,
    out: torch.Tensor,
    num_rows: int,
    splits: int,
    eps: float,
) -> None:
    """Resid += delta; out = rmsnorm(resid) * norm_w. delta is fp16 [rows, H]
    (splits == 0) or fp32 split-K partials [splits, rows, H]."""
    torch.ops._rocm_C.inkling2_dspark_add_rmsnorm(
        resid, delta, norm_w, out, num_rows, splits, eps
    )


def inkling2_dspark_silu_mul(
    gu: torch.Tensor, out: torch.Tensor, num_rows: int
) -> None:
    """out[t, j] = silu(gu[t, 2j]) * gu[t, 2j + 1] (gate / up interleaved)."""
    torch.ops._rocm_C.inkling2_dspark_silu_mul(gu, out, num_rows)


def inkling2_dspark_gather_rows(
    src: torch.Tensor, idx: torch.Tensor, dst: torch.Tensor, num_rows: int
) -> None:
    """dst[i] = src[idx[i]] for fp16 rows (idx is int64)."""
    torch.ops._rocm_C.inkling2_dspark_gather_rows(src, idx, dst, num_rows)


def inkling2_dspark_gemv(
    x: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor,
    x_index: torch.Tensor | None,
    num_rows: int,
    splits: int = 0,
    variant: int = 0,
    w_row_ids: torch.Tensor | None = None,
) -> None:
    """Skinny fp16 GEMM out = x @ w.T for num_rows <= 32 (fp32 accumulation).

    splits == 0 writes fp16 out [rows, N]; splits > 0 writes the fp32 partial
    sums over K / splits into out [splits, rows, N] (the consumer adds them).
    x_index (int64) gathers the activation rows; w_row_ids (int32/int64) gathers
    the weight rows directly from w; variant forces rows per wave.
    """
    if w_row_ids is None:
        torch.ops._rocm_C.inkling2_dspark_gemv(
            x, w, out, x_index, num_rows, splits, variant
        )
    else:
        torch.ops._rocm_C.inkling2_dspark_gemv(
            x, w, out, x_index, num_rows, splits, variant, w_row_ids
        )


def inkling2_dspark_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor,
    num_rows: int,
    design: int,
    w_row_ids: torch.Tensor | None = None,
) -> None:
    """Dense fp16 GEMM out = x @ w.T on rdna_hint_flex design 0..5 (no rocBLAS),
    with optional zero-copy weight row gather ``w_row_ids``."""
    if w_row_ids is None:
        torch.ops._rocm_C.inkling2_dspark_gemm(x, w, out, num_rows, design)
    else:
        torch.ops._rocm_C.inkling2_dspark_gemm(x, w, out, num_rows, design, w_row_ids)


def inkling2_dspark_qkv_prep(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    inv_freq: torch.Tensor,
    q_out: torch.Tensor | None,
    kv_cache: torch.Tensor,
    num_tokens: int,
    q_heads: int,
    kv_heads: int,
    eps: float,
) -> None:
    """Per-head Q/K RMSNorm + neox RoPE (float64 angles) + paged KV write."""
    torch.ops._rocm_C.inkling2_dspark_qkv_prep(
        qkv,
        positions,
        slots,
        q_norm_w,
        k_norm_w,
        inv_freq,
        q_out,
        kv_cache,
        num_tokens,
        q_heads,
        kv_heads,
        eps,
    )


def inkling2_dspark_attention_part_numel(
    num_reqs: int, kv_heads: int, num_splits: int
) -> int:
    """fp32 elements of the split scratch used by `inkling2_dspark_attention`."""
    return num_reqs * kv_heads * num_splits * 24 * 130


def inkling2_dspark_attention(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    part: torch.Tensor,
    num_reqs: int,
    window: int,
    splits: int,
) -> None:
    """Bidirectional attention of 8-row draft blocks over the paged cache."""
    torch.ops._rocm_C.inkling2_dspark_attention(
        q, kv_cache, block_table, seq_lens, out, part, num_reqs, window, splits
    )


def inkling2_dspark_markov_step(
    prev: torch.Tensor,
    prev_stride: int,
    state: torch.Tensor,
    w1: torch.Tensor,
    wt: torch.Tensor,
    bias: torch.Tensor,
    ctx_h: torch.Tensor,
    ctx_f: torch.Tensor,
    latent: torch.Tensor,
    num_reqs: int,
    step: int,
    nsteps: int,
    first: bool,
) -> None:
    """One Markov recurrence step: updates state (fp32), writes latent (fp16)."""
    torch.ops._rocm_C.inkling2_dspark_markov_step(
        prev,
        prev_stride,
        state,
        w1,
        wt,
        bias,
        ctx_h,
        ctx_f,
        latent,
        num_reqs,
        step,
        nsteps,
        first,
    )


def inkling2_dspark_head_logits(
    base: torch.Tensor,
    latent: torch.Tensor,
    fold_w: torch.Tensor,
    fold_b: torch.Tensor,
    logits: torch.Tensor,
    num_reqs: int,
    step: int,
    nsteps: int,
    softcap: float,
) -> None:
    """Logits = softcap * tanh((base + fold_b + fold_w @ latent) / softcap)."""
    torch.ops._rocm_C.inkling2_dspark_head_logits(
        base, latent, fold_w, fold_b, logits, num_reqs, step, nsteps, softcap
    )


def inkling2_dspark_fold_bias(
    head: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    """out[v] = head[v] . b in fp32 (the bias of the folded hidden_out)."""
    torch.ops._rocm_C.inkling2_dspark_fold_bias(head, b, out)


def inkling2_dspark_argmax(
    logits: torch.Tensor,
    out: torch.Tensor,
    num_rows: int,
    vocab: int,
    token_map: torch.Tensor | None = None,
) -> None:
    """out[r] = argmax(logits[r, :vocab]) for fp16 rows (NaN as -inf, lowest index
    on ties), optionally remapped through ``token_map``; out is an int64 vector,
    possibly a strided column of a token table."""
    if token_map is None:
        torch.ops._rocm_C.inkling2_dspark_argmax(logits, out, num_rows, vocab)
    else:
        torch.ops._rocm_C.inkling2_dspark_argmax(
            logits, out, num_rows, vocab, token_map
        )


def inkling2_dspark_argmax_partial(
    logits: torch.Tensor,
    part: torch.Tensor,
    num_rows: int,
    vocab: int,
    first_id: int,
    token_map: torch.Tensor | None = None,
) -> None:
    """The (value, id) partial of one vocabulary shard: ``part[r]`` is the fp32 maximum
    of ``logits[r, :vocab]`` and ``part[num_rows + r]`` the int32 bits of ``token_map``
    (or ``first_id`` plus the lowest index) of that maximum (NaN as -inf)."""
    if token_map is None:
        torch.ops._rocm_C.inkling2_dspark_argmax_partial(
            logits, part, num_rows, vocab, first_id
        )
    else:
        torch.ops._rocm_C.inkling2_dspark_argmax_partial(
            logits, part, num_rows, vocab, first_id, token_map
        )


def inkling2_dspark_prepare_inputs(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    is_padding: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    query_slot_mapping: torch.Tensor,
    context_positions: torch.Tensor,
    context_slot_mapping: torch.Tensor,
    sample_indices: torch.Tensor,
    sample_pos: torch.Tensor,
    sample_idx_mapping: torch.Tensor,
    out_temperature: torch.Tensor,
    out_seeds: torch.Tensor,
    target_positions: torch.Tensor,
    target_query_start_loc: torch.Tensor,
    idx_mapping: torch.Tensor,
    last_sampled: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    parallel_drafting_token_id: int,
    num_query_per_req: int,
    num_speculative_steps: int,
    max_num_reqs: int,
    max_num_tokens: int,
    max_model_len: int,
    num_reqs: int,
    max_tokens_per_req: int,
    sample_from_anchor: bool,
) -> None:
    """HIP port of the runner's ``prepare_dflash_inputs`` (single-rank context): the
    query block, context positions / slots and sample rows of every request from the
    target batch, and the inert padding of all buffers up to their maxima."""
    torch.ops._rocm_C.inkling2_dspark_prepare_inputs(
        input_ids,
        positions,
        is_padding,
        query_start_loc,
        seq_lens,
        query_slot_mapping,
        context_positions,
        context_slot_mapping,
        sample_indices,
        sample_pos,
        sample_idx_mapping,
        out_temperature,
        out_seeds,
        target_positions,
        target_query_start_loc,
        idx_mapping,
        last_sampled,
        next_prefill_tokens,
        num_sampled,
        num_rejected,
        temperature,
        seeds,
        block_table,
        block_size,
        parallel_drafting_token_id,
        num_query_per_req,
        num_speculative_steps,
        max_num_reqs,
        max_num_tokens,
        max_model_len,
        num_reqs,
        max_tokens_per_req,
        sample_from_anchor,
    )


def inkling2_vit_gather_patches(
    raw: torch.Tensor, out: torch.Tensor, mode: int
) -> None:
    """Raw 40x40x3 cells [cells, 40, 40, 3] (fp16/bf16, 0..255, -1 padding) ->
    fp16 patch rows out [4 cells, kpad] (columns >= 1200 zeroed).  mode 0:
    2 raw / 255 - 1 (the transformers processor); mode 1: CLIP normalisation
    rounded to bf16 and mapped back to [-1, 1] (the NVIDIA vLLM reference)."""
    torch.ops._rocm_C.inkling2_vit_gather_patches(raw, out, mode)


def inkling2_vit_gemm(
    a: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor,
    bias: torch.Tensor | None,
    epilogue: int,
) -> None:
    """Out = epilogue(a @ w.T) for fp16 a [M, K], w [N, K] (fp32 accumulation).

    Epilogue 0 plain fp16, 1 + fp32 bias, 2 exact GELU(+ bias), 3 exact GELU, 4 plain
    fp32 out."""
    torch.ops._rocm_C.inkling2_vit_gemm(a, w, out, bias, epilogue)


def inkling2_vit_gemm_residual(
    a: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
    gamma: torch.Tensor,
    res: torch.Tensor,
) -> None:
    """Res (fp32 [M, N]) += gamma * (a @ w.T + bias), in place."""
    torch.ops._rocm_C.inkling2_vit_gemm_residual(a, w, bias, gamma, res)


def inkling2_vit_embed(
    emb: torch.Tensor,
    pos: torch.Tensor,
    cls: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    meta: torch.Tensor,
    h: torch.Tensor,
    eps: float,
) -> None:
    """Patch-embedding rows + bilinear position embedding (or the CLS row) per token,
    then LayerNorm: h [T, D] fp32; meta is the int32 [n_img, 4] image table."""
    torch.ops._rocm_C.inkling2_vit_embed(emb, pos, cls, ln_w, ln_b, meta, h, eps)


def inkling2_vit_layernorm(
    h: torch.Tensor, w: torch.Tensor, b: torch.Tensor, out: torch.Tensor, eps: float
) -> None:
    """LayerNorm of fp32 rows h [T, D] into fp16 out."""
    torch.ops._rocm_C.inkling2_vit_layernorm(h, w, b, out, eps)


def inkling2_vit_rope_tables(
    meta: torch.Tensor, inv_freq: torch.Tensor, cs: torch.Tensor
) -> None:
    """Axial 2-D RoPE (cos, sin) per token and pair: cs [T, 32, 2] fp32."""
    torch.ops._rocm_C.inkling2_vit_rope_tables(meta, inv_freq, cs)


def inkling2_vit_rope_qk(qkv: torch.Tensor, cs: torch.Tensor) -> None:
    """Rotate q and k of the fused qkv rows [T, 3 D] (fp16) in place."""
    torch.ops._rocm_C.inkling2_vit_rope_qk(qkv, cs)


def qwen_vit_rope_qk_rdna2(
    qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> None:
    """Apply NeoX 2D RoPE in place to Q and K inside packed qkv [S, 3, H, D]."""
    torch.ops._rocm_C.qwen_vit_rope_qk_rdna2(qkv, cos, sin)


def qwen_vit_attention_rdna2(
    qkv: torch.Tensor, cu_seqlens: torch.Tensor, out: torch.Tensor, scale: float
) -> None:
    """Bidirectional varlen ViT attention over packed qkv [S, 3, H, D] on gfx1030."""
    torch.ops._rocm_C.qwen_vit_attention_rdna2(qkv, cu_seqlens, out, scale)


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "qwen_vit_rope_qk_rdna2"
):

    @register_fake("_rocm_C::qwen_vit_rope_qk_rdna2")
    def _qwen_vit_rope_qk_rdna2_fake(
        qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> None:
        return None

    @register_fake("_rocm_C::qwen_vit_attention_rdna2")
    def _qwen_vit_attention_rdna2_fake(
        qkv: torch.Tensor,
        cu_seqlens: torch.Tensor,
        out: torch.Tensor,
        scale: float,
    ) -> None:
        return None


def inkling2_vit_attention(
    qkv: torch.Tensor,
    out: torch.Tensor,
    meta: torch.Tensor,
    blk_prefix: torch.Tensor,
    num_qblocks: int,
) -> None:
    """Bidirectional attention per image (head_dim 64, scale 1/8) over packed qkv
    rows; blk_prefix [n_img + 1] counts the 64-row query blocks."""
    torch.ops._rocm_C.inkling2_vit_attention(qkv, out, meta, blk_prefix, num_qblocks)


def inkling2_vit_pool(h: torch.Tensor, meta: torch.Tensor, out: torch.Tensor) -> None:
    """Non-CLS rows of the fp32 hidden h [T, D] -> fp16 out [T - n_img, D]."""
    torch.ops._rocm_C.inkling2_vit_pool(h, meta, out)


def inkling2_linear_grouped(
    xs: list[torch.Tensor],
    w: torch.Tensor,
    outs: list[torch.Tensor],
    seg_x: list[int],
    seg_n: list[int],
    seg_act: list[int] | None = None,
    seg_p: list[float] | None = None,
    seg_valid: list[int] | None = None,
    variant: int = -1,
) -> None:
    """Segmented fp16 linear on gfx1030: outs[i] = act(xs[seg_x[i]] @ W_i^T).

    W_i are consecutive row blocks of w [N, K] with seg_n[i] rows. xs are fp16
    [M, K] (unit column stride, row stride a multiple of 8); outs[i] is fp16 or
    fp32 [M, seg_n[i]]. seg_act: 0 none, 1 sigmoid, 2 tanh, 3 softcap(seg_p);
    columns >= seg_valid[i] are written as -inf. See
    docs/rdna2/inkling2-linear-kernels.md.
    """
    torch.ops._rocm_C.inkling2_linear_grouped(
        xs,
        w,
        outs,
        seg_x,
        seg_n,
        seg_act or [],
        seg_p or [],
        seg_valid or [],
        variant,
    )


def inkling2_linear_f32w(
    xs: list[torch.Tensor],
    w: torch.Tensor,
    outs: list[torch.Tensor],
    seg_x: list[int],
    seg_n: list[int],
    seg_act: list[int] | None = None,
    variant: int = -1,
) -> None:
    """Segmented fp32-weight linear (router, controller gates): fp16 xs, fp32
    w [N, K] and outs [M, seg_n[i]], fp32 FMA accumulation."""
    torch.ops._rocm_C.inkling2_linear_f32w(
        xs, w, outs, seg_x, seg_n, seg_act or [], variant
    )


def inkling2_linear_lm_head(
    x: torch.Tensor,
    w: torch.Tensor,
    logits: torch.Tensor | None,
    part_val: torch.Tensor | None,
    part_idx: torch.Tensor | None,
    softcap: float,
    n_valid: int = -1,
    col_base: int = 0,
    variant: int = -1,
) -> None:
    """logits[M, N] fp32 = softcap * tanh(x @ w^T / softcap), columns >= n_valid
    -inf; optional per-block argmax partials part_val fp32 / part_idx int32
    [M, P] (indices offset by col_base). M <= 16 with partials writes no logits
    when logits is None."""
    torch.ops._rocm_C.inkling2_linear_lm_head(
        x, w, logits, part_val, part_idx, softcap, n_valid, col_base, variant
    )


def inkling2_linear_argmax_partial(
    logits: torch.Tensor,
    part_val: torch.Tensor,
    part_idx: torch.Tensor,
    n: int,
    col_base: int = 0,
) -> None:
    torch.ops._rocm_C.inkling2_linear_argmax_partial(
        logits, part_val, part_idx, n, col_base
    )


def inkling2_linear_argmax_reduce(
    part_val: torch.Tensor, part_idx: torch.Tensor, out: torch.Tensor
) -> None:
    torch.ops._rocm_C.inkling2_linear_argmax_reduce(part_val, part_idx, out)


def inkling2_glue_attn_res(
    blocks: torch.Tensor,
    n_blocks: int,
    x0: torch.Tensor,
    query: torch.Tensor,
    out: torch.Tensor,
    *,
    x1: torch.Tensor | None = None,
    partial_out: torch.Tensor | None = None,
    append: torch.Tensor | None = None,
    norm_w: torch.Tensor | None = None,
    norm_out2: torch.Tensor | None = None,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> None:
    """Block / message attention residual of Inkling-2-Mini (one CTA per token).

    Stack = ``blocks[:, :n_blocks]``, then ``append`` (if given), then the
    partial state ``x0 (+ x1)``.  Every state is RMS-normalised without a
    weight; ``out[:, q] = sum_j softmax_j(query[q] . s_j * H**-0.5) * s_j``
    over the normalised states.  ``append`` is also copied into
    ``blocks[:, n_blocks]`` and ``partial_out`` receives ``x0 (+ x1)``.

    Args:
        blocks: ``[T, S, H]`` fp32 block states (written at slot ``n_blocks``
            when ``append`` is given; an empty tensor when unused).
        n_blocks: number of stored states that take part (``S >= n_blocks``).
        x0: ``[T, H]`` fp32 partial state (row stride a multiple of 4).
        query: ``[Q, H]`` fp32 learned queries, ``Q`` in {1, 3, 4}.
        out: ``[T, Q, H]``: fp32 (raw result) or fp16 (with ``norm_w``).
        x1: optional ``[T, H]`` fp32 added to ``x0`` (lazy residual add).
        partial_out: optional ``[T, H]`` fp32 receiving ``x0 + x1``.
        append: optional ``[T, H]`` fp32 state inserted before the partial.
        norm_w: optional ``[1 or Q, H]`` fp16 / fp32 RMSNorm weight; the
            result is then normalised per query and written as fp16.
        norm_out2: optional ``[T, H]`` fp32 or bf16 secondary norm output
            (``Q == 1`` with ``norm_w``), written in the same launch.
        eps: epsilon of the unweighted state norm.
        norm_eps: epsilon of the weighted output norm.

    """
    if norm_out2 is not None:
        torch.ops._rocm_C.inkling2_glue_attn_res_dual(
            blocks,
            n_blocks,
            x0,
            x1,
            partial_out,
            append,
            query,
            norm_w,
            out,
            norm_out2,
            eps,
            norm_eps,
        )
        return
    torch.ops._rocm_C.inkling2_glue_attn_res(
        blocks,
        n_blocks,
        x0,
        x1,
        partial_out,
        append,
        query,
        norm_w,
        out,
        eps,
        norm_eps,
    )


def inkling2_glue_attn_res_sconv(
    blocks: torch.Tensor,
    n_blocks: int,
    x0: torch.Tensor | None,
    conv_x: torch.Tensor,
    conv_w: torch.Tensor,
    conv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    stream_offset: int,
    num_kv_heads: int,
    block_size: int,
    write_state: bool,
    query: torch.Tensor,
    out: torch.Tensor,
    *,
    sconv_out: torch.Tensor | None = None,
    partial_out: torch.Tensor | None = None,
    append: torch.Tensor | None = None,
    norm_w: torch.Tensor | None = None,
    norm_out2: torch.Tensor | None = None,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> None:
    """Static depthwise short-conv fused into the ``inkling2_glue_attn_res`` prologue.

    Computes the 4-tap depthwise conv of ``conv_x [T, H]`` fp16 in an isolated
    register prologue (optionally writing ``conv_cache`` when ``write_state`` is
    True, and optionally storing ``sconv_out [T, H]`` fp32), forms the partial
    state ``x0 + conv`` (or ``conv`` alone when ``x0`` is None), and executes
    ``attn_res`` (+ optional ``norm_out2`` fp32/bf16) in one launch.
    """
    torch.ops._rocm_C.inkling2_glue_attn_res_sconv(
        blocks,
        n_blocks,
        x0,
        conv_x,
        conv_w,
        conv_cache,
        block_table,
        seq_idx,
        query_start_loc,
        seq_lens,
        stream_offset,
        num_kv_heads,
        block_size,
        write_state,
        sconv_out,
        partial_out,
        append,
        query,
        norm_w,
        out,
        norm_out2,
        eps,
        norm_eps,
    )


def inkling2_fuse_attn_res_conv(
    blocks: torch.Tensor,
    n_blocks: int,
    x0: torch.Tensor | None,
    conv_x: torch.Tensor,
    conv_w: torch.Tensor,
    conv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    stream_offset: int,
    num_kv_heads: int,
    block_size: int,
    query: torch.Tensor,
    out: torch.Tensor,
    *,
    x1_out: torch.Tensor | None = None,
    partial_out: torch.Tensor | None = None,
    append: torch.Tensor | None = None,
    norm_w: torch.Tensor | None = None,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> None:
    """``inkling2_sconv_static(conv_x, ..., write_state=True)`` +
    ``inkling2_glue_attn_res`` in ONE launch, bit-identical: the conv result is the
    lazy residual ``x1`` of attn_res (partial state ``x0 + conv``; with ``x0=None``
    the conv result alone) and is stored only when ``x1_out`` is given.  Valid for
    batches of single-token requests (``conv_writes_in_op``); the conv state is
    written by this op.  ``conv_x`` is the ``[T, H]`` fp16 conv input (MLP / o_proj
    output), ``conv_w`` the ``[H, 1, 4]`` fp32 conv weight, ``conv_cache`` the fp16
    paged state and ``query`` is ``[Q, H]`` (``Q`` = 1, or 3 with ``x0``); the other
    arguments are those of ``inkling2_glue_attn_res`` and ``inkling2_sconv_static``.
    """
    torch.ops._rocm_C.inkling2_fuse_attn_res_conv(
        blocks,
        n_blocks,
        x0,
        conv_x,
        conv_w,
        conv_cache,
        block_table,
        seq_idx,
        query_start_loc,
        seq_lens,
        stream_offset,
        num_kv_heads,
        block_size,
        x1_out,
        partial_out,
        append,
        query,
        norm_w,
        out,
        eps,
        norm_eps,
    )


def inkling2_fuse_msgs_fill(
    blocks: torch.Tensor,
    n_blocks: int,
    x0: torch.Tensor,
    x1: torch.Tensor,
    queries: torch.Tensor,
    out: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    """The message ``inkling2_glue_attn_res`` (4 queries, fp32 result) of every layer
    of a loop pass in one launch: ``out[:, j] = attn_res(blocks, n_blocks, x0, x1=x1,
    queries[j])`` for ``queries [L, 4, H]`` and ``out [T, L, 4, H]``."""
    torch.ops._rocm_C.inkling2_fuse_msgs_fill(
        blocks, n_blocks, x0, x1, queries, out, eps
    )


def inkling2_glue_msg_gate_down(
    h: torch.Tensor,
    m: torch.Tensor,
    wd: torch.Tensor,
    d: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    """MessageGate step 1 for ``G`` gate streams: ``d = fp16(down([nh, nm]))``.

    ``nh`` / ``nm`` are the unweighted RMS norms of ``h`` and ``m``, rounded
    to fp16; the fp16 projection accumulates in fp32 (V_DOT2) and rounds to
    fp16.

    Args:
        h: ``[T, G or 1, H]`` fp32 hidden (``G == 1`` broadcasts to all gates).
        m: ``[T, G, H]`` fp32 messages.
        wd: ``[G, R, 2H]`` contiguous fp16 down projection weights.
        d: ``[G, T, R]`` contiguous fp16 output.
        eps: epsilon of the unweighted norms.

    """
    torch.ops._rocm_C.inkling2_glue_msg_gate_down(h, m, wd, d, eps)


def inkling2_glue_msg_gate_mix(
    h: torch.Tensor,
    m: torch.Tensor,
    d: torch.Tensor,
    wf: torch.Tensor,
    wg: torch.Tensor,
    out: torch.Tensor,
    *,
    norm_w: torch.Tensor | None = None,
    scratch: torch.Tensor | None = None,
    partials: torch.Tensor | None = None,
    counters: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> None:
    """MessageGate step 2: ``out = (1 - tanh(Wf d)) * h + tanh(Wg d) * m``.

    With an fp16 ``out`` the result is also RMS-normalised with ``norm_w``
    (weighted, fp16 output); the cross-CTA reduction needs ``scratch``,
    ``partials`` and ``counters`` (zero on entry, left zero on exit).

    Args:
        h: ``[T, G or 1, H]`` fp32 hidden.
        m: ``[T, G, H]`` fp32 messages.
        d: ``[G, T, R]`` fp16 output of ``inkling2_glue_msg_gate_down``.
        wf: forget weights, r-major: fp32 ``[G, R, H]`` or fp16 pair-interleaved
            ``[G, R/2, H, 2]`` (``w.view(H, R // 2, 2).permute(1, 0, 2)``).
        wg: gain weights in the same layout as ``wf``.
        out: ``[G, T, H]`` fp32 (plain mix) or fp16 (mix + norm).
        norm_w: ``[1 or G, H]`` RMSNorm weight (required for fp16 ``out``).
        scratch: fp32 ``[>= G*T*H]`` scratch (fp16 ``out`` only).
        partials: fp32 ``[>= G*T*ceil(H/128)]`` scratch (fp16 ``out`` only).
        counters: int32 ``[>= G*ceil(T/TB)]``, zero-initialised once
            (``G*T`` always suffices).
        norm_eps: epsilon of the weighted output norm.

    """
    torch.ops._rocm_C.inkling2_glue_msg_gate_mix(
        h, m, d, wf, wg, norm_w, out, scratch, partials, counters, norm_eps
    )


def inkling2_glue_msg_gate_down_mix(
    h: torch.Tensor,
    m: torch.Tensor,
    wd: torch.Tensor,
    d: torch.Tensor,
    wf: torch.Tensor,
    wg: torch.Tensor,
    out: torch.Tensor,
    *,
    norm_w: torch.Tensor | None = None,
    scratch: torch.Tensor | None = None,
    partials: torch.Tensor | None = None,
    counters: torch.Tensor | None = None,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> None:
    """Fused MessageGate (``msg_gate_down`` + ``msg_gate_mix``) in one launch
    when the grid fits one CTA per CU (deadlock-free), falling back to separate
    ``down`` + ``mix`` otherwise."""
    torch.ops._rocm_C.inkling2_glue_msg_gate_down_mix(
        h, m, wd, d, wf, wg, norm_w, out, scratch, partials, counters, eps, norm_eps
    )


def inkling2_glue_rms_norm(
    x: torch.Tensor,
    out: torch.Tensor,
    *,
    weight: torch.Tensor | None = None,
    x1: torch.Tensor | None = None,
    sum_out: torch.Tensor | None = None,
    eps: float = 1e-6,
    round_fp16: bool = False,
) -> None:
    """``out = weight * rms_norm(x + x1)`` (fp32 math, no weight: plain norm).

    Args:
        x: ``[T, H]`` fp16 / fp32.
        out: ``[T, H]`` fp16 / fp32.
        weight: optional ``[H]`` fp16 / fp32 weight (applied after the norm).
        x1: optional ``[T, H]`` fp32 addend (the lazy residual add).
        sum_out: optional ``[T, H]`` fp32 receiving ``x + x1``.
        eps: norm epsilon.
        round_fp16: round the result to fp16 even when ``out`` is fp32.

    """
    torch.ops._rocm_C.inkling2_glue_rms_norm(
        x, x1, weight, out, sum_out, eps, round_fp16
    )


def inkling2_glue_embed_norm(
    ids: torch.Tensor,
    table: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    """``out[t] = fp16(weight * rms_norm(table[ids[t]]))`` (ids clamped)."""
    torch.ops._rocm_C.inkling2_glue_embed_norm(ids, table, weight, out, eps)


def inkling2_glue_embed_lookup(
    ids: torch.Tensor,
    table: torch.Tensor,
    out: torch.Tensor,
    vocab_first: int,
    vocab_total: int,
) -> None:
    """``out[t] = table[clamp(ids[t], 0, vocab_total - 1) - vocab_first]`` when that
    row is in the shard ``table`` (the ids ``[vocab_first, vocab_first + rows)``),
    zeros otherwise: this rank's part of a vocabulary-sharded embedding (fp16)."""
    torch.ops._rocm_C.inkling2_glue_embed_lookup(
        ids, table, out, vocab_first, vocab_total
    )


def inkling2_glue_moe_route_sizes(
    num_tokens: int, num_experts: int, top_k: int, block_size_m: int
) -> tuple[int, int, int]:
    """Exact sizes of ``sorted_ids``, ``expert_ids`` and ``counters``.

    Same as ``moe_align_block_size``: ``numel + E * (BM - 1)`` padded rows
    (``min(numel * BM, ...)`` when ``numel < E``), one expert id per block,
    and ``num_tokens + 1`` int32 counters (zero-initialised once).
    """
    numel = num_tokens * top_k
    max_padded = numel + num_experts * (block_size_m - 1)
    if numel < num_experts:
        max_padded = min(numel * block_size_m, max_padded)
    return max_padded, -(-max_padded // block_size_m), num_tokens + 1


def inkling2_glue_moe_route(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    bias: torch.Tensor,
    logits: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    post_pad: torch.Tensor,
    counters: torch.Tensor,
    block_size_m: int,
    route_scale: float,
    *,
    zero1: torch.Tensor | None = None,
    zero2: torch.Tensor | None = None,
) -> None:
    """Router GEMV + sigmoid + biased top-k + weight normalisation + align.

    ``scores = sigmoid(x @ gate_w^T)``; the top-k experts of ``scores + bias``
    (lowest id wins ties) are selected, their ``scores`` are normalised to sum
    to one and multiplied by ``route_scale``.  The routed rows are laid out
    in expert blocks exactly like ``moe_align_block_size`` (stable order
    inside an expert, ``numel`` as pad id, ``-1`` for unused blocks).
    ``zero1`` / ``zero2`` (fp16) are zero-filled by the same launch.

    Args:
        x: ``[T, H]`` fp16.
        gate_w: ``[E, H]`` fp32 (FMA) or fp16 (V_DOT2), contiguous.
        bias: ``[E]`` fp32 selection bias.
        logits: ``[T, E]`` fp32 output (pre-sigmoid).
        topk_weights: ``[T, K]`` fp32 output.
        topk_ids: ``[T, K]`` int32 output.
        sorted_ids: int32 output, ``inkling2_glue_moe_route_sizes()[0]`` long.
        expert_ids: int32 output, ``inkling2_glue_moe_route_sizes()[1]`` long.
        post_pad: int32 ``[1]`` output (padded row count).
        counters: int32 ``[>= T + 1]``, zero on entry and on exit.
        block_size_m: 1, 2, 4 or 8.
        route_scale: routed scaling factor.
        zero1: optional fp16 buffer to zero (``numel % 8 == 0``).
        zero2: optional second fp16 buffer to zero.

    """
    torch.ops._rocm_C.inkling2_glue_moe_route(
        x,
        gate_w,
        bias,
        logits,
        topk_weights,
        topk_ids,
        sorted_ids,
        expert_ids,
        post_pad,
        counters,
        zero1,
        zero2,
        block_size_m,
        route_scale,
    )


def inkling2_glue_swiglu(
    gate_up: torch.Tensor, out: torch.Tensor, gate_cap: float, up_cap: float
) -> None:
    """``out = tanh(g/gc)*gc * sigmoid(g) * (tanh(u/uc)*uc)`` for ``[g | u]``.

    Args:
        gate_up: ``[R, 2I]`` contiguous fp16 (gate columns first).
        out: ``[R, I]`` contiguous fp16.
        gate_cap: softcap of the gate branch.
        up_cap: softcap of the up branch.

    """
    torch.ops._rocm_C.inkling2_glue_swiglu(gate_up, out, gate_cap, up_cap)


def inkling2_glue_copy_states(src: torch.Tensor, dst: torch.Tensor) -> None:
    """Copy a persistent fp32 state ``[T, H]`` / ``[T, P, H]`` into ``dst``.

    Snapshots rows that a later layer overwrites while an even later layer still
    reads them (the previous pass's block states of the loop core).

    Args:
        src: fp32 ``[T, H]`` or ``[T, P, H]``, unit stride on ``H``, other
            strides and the base pointer 16-byte aligned (multiples of 4
            elements).
        dst: fp32 tensor of the same shape (own strides), must not alias
            ``src``.

    """
    torch.ops._rocm_C.inkling2_glue_copy_states(src, dst)


def inkling2_glue_loopcd_blend(
    x0: torch.Tensor,
    prev_x0: torch.Tensor,
    prev_x1: torch.Tensor,
    omega: torch.Tensor,
    *,
    x1: torch.Tensor | None = None,
    blk: torch.Tensor | None = None,
    prev_blk: torch.Tensor | None = None,
    omega_blk: torch.Tensor | None = None,
) -> None:
    """In-place LoopCD hidden-state and block-state extrapolation on RDNA2.

    Tokens with ``omega[t] == 0`` are an exact 0-ULP no-op (neither ``x0`` nor
    ``x1`` is read or written).
    """
    torch.ops._rocm_C.inkling2_glue_loopcd_blend(
        x0, x1, prev_x0, prev_x1, blk, prev_blk, omega, omega_blk
    )


def inkling2_glue_loopcd_readout(
    blocks: torch.Tensor,
    n_blocks: int,
    x0: torch.Tensor,
    query: torch.Tensor,
    norm_w: torch.Tensor,
    out: torch.Tensor,
    *,
    x1: torch.Tensor | None = None,
    gate_flag: torch.Tensor | None = None,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> None:
    """Skip-coda normalized ``Q=1`` ``attn_res`` readout for LoopCD-Logits."""
    torch.ops._rocm_C.inkling2_glue_loopcd_readout(
        blocks,
        n_blocks,
        x0,
        x1,
        query,
        norm_w,
        out,
        gate_flag,
        eps,
        norm_eps,
    )


def inkling2_loopcd_prepare_hidden(
    omega_out: torch.Tensor,
    omega_blk_out: torch.Tensor,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    prefill_len: torch.Tensor,
    req_alpha: torch.Tensor,
    req_mode: torch.Tensor,
    req_blend_blk: torch.Tensor,
    num_tokens_padded: int,
) -> None:
    """Populate ``omega_out`` and ``omega_blk_out`` on GPU for LoopCD-Hidden."""
    torch.ops._rocm_C.inkling2_loopcd_prepare_hidden(
        omega_out,
        omega_blk_out,
        idx_mapping,
        query_start_loc,
        seq_lens,
        prefill_len,
        req_alpha,
        req_mode,
        req_blend_blk,
        num_tokens_padded,
    )


def inkling2_loopcd_logits(
    z_final: torch.Tensor,
    z_first: torch.Tensor,
    omega: torch.Tensor,
    log_beta: torch.Tensor,
    adaptive: torch.Tensor,
    *,
    stats_scratch: torch.Tensor | None = None,
) -> None:
    """Fused 2-pass contrastive logits update in place for LoopCD-Logits."""
    if stats_scratch is None:
        stats_scratch = torch.empty(
            (z_final.shape[0], 32, 2),
            dtype=torch.float32,
            device=z_final.device,
        )
    torch.ops._rocm_C.inkling2_loopcd_logits(
        z_final, z_first, omega, log_beta, adaptive, stats_scratch
    )


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "moe_mxfp4_gemm_rdna2"):

    @register_fake("_rocm_C::moe_mxfp4_gemm_rdna2")
    def _moe_mxfp4_gemm_rdna2_fake(
        a: torch.Tensor,
        c: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_scales: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        top_k: int,
        block_size_m: int,
        mul_topk_weight: bool,
        output_topk: int,
    ) -> None:
        return


def exl3_gemm_rdna2(
    a: torch.Tensor,
    c: torch.Tensor,
    trellis: torch.Tensor,
    bits: int,
    cb: int,
) -> None:
    if isinstance(a, FakeTensor):
        return  # dynamo trace: skip (FakeTensor side handled by register_fake)
    torch.ops._rocm_C.exl3_gemm_rdna2(a, c, trellis, bits, cb)


exl3_gemm_rdna2 = torch._dynamo.allow_in_graph(exl3_gemm_rdna2)


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "exl3_gemm_rdna2"):

    @register_fake("_rocm_C::exl3_gemm_rdna2")
    def _exl3_gemm_rdna2_fake(
        a: torch.Tensor,
        c: torch.Tensor,
        trellis: torch.Tensor,
        bits: int,
        cb: int,
    ) -> None:
        return


def moe_exl3_gemm_rdna2(
    a: torch.Tensor,
    c: torch.Tensor,
    trellis: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_size_m: int,
    mul_topk_weight: bool,
    output_topk: int,
    bits: int,
    cb: int,
) -> None:
    torch.ops._rocm_C.moe_exl3_gemm_rdna2(
        a,
        c,
        trellis,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
        bits,
        cb,
    )


moe_exl3_gemm_rdna2 = torch._dynamo.allow_in_graph(moe_exl3_gemm_rdna2)


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "moe_exl3_gemm_rdna2"):

    @register_fake("_rocm_C::moe_exl3_gemm_rdna2")
    def _moe_exl3_gemm_rdna2_fake(
        a: torch.Tensor,
        c: torch.Tensor,
        trellis: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        top_k: int,
        block_size_m: int,
        mul_topk_weight: bool,
        output_topk: int,
        bits: int,
        cb: int,
    ) -> None:
        return


def exl3_hadamard_128(
    input_tensor: torch.Tensor,
    output: torch.Tensor,
    pre_scale: torch.Tensor = None,
    post_scale: torch.Tensor = None,
    scale: float = 1.0,
) -> None:
    """EXL3 Hadamard-128: y = H(x) * (scale/sqrt(128)), suh pre / svh post.

    Outside the K-dot (wiki kernels/exl3.md). Port of exllamav3 had_r_128.
    """
    torch.ops._rocm_C.exl3_hadamard_128(
        input_tensor, output, pre_scale, post_scale, scale
    )


exl3_hadamard_128 = torch._dynamo.allow_in_graph(exl3_hadamard_128)


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "exl3_hadamard_128"):

    @register_fake("_rocm_C::exl3_hadamard_128")
    def _exl3_hadamard_128_fake(
        input_tensor: torch.Tensor,
        output: torch.Tensor,
        pre_scale: torch.Tensor = None,
        post_scale: torch.Tensor = None,
        scale: float = 1.0,
    ) -> None:
        return


def exl3_dequant_bits6_mul1(
    trellis: torch.Tensor,
    out: torch.Tensor,
) -> None:
    torch.ops._rocm_C.exl3_dequant_bits6_mul1(trellis, out)


def exl3_decode_trellis_rdna2(
    trellis: torch.Tensor,
    out: torch.Tensor,
    bits: int,
    cb: int,
) -> None:
    if isinstance(trellis, FakeTensor):
        return
    torch.ops._rocm_C.exl3_decode_trellis_rdna2(trellis, out, bits, cb)


exl3_decode_trellis_rdna2 = torch._dynamo.allow_in_graph(exl3_decode_trellis_rdna2)


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "exl3_decode_trellis_rdna2"
):

    @register_fake("_rocm_C::exl3_decode_trellis_rdna2")
    def _exl3_decode_trellis_rdna2_fake(
        trellis: torch.Tensor,
        out: torch.Tensor,
        bits: int,
        cb: int,
    ) -> None:
        return


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "exl3_dequant_bits6_mul1"
):

    @register_fake("_rocm_C::exl3_dequant_bits6_mul1")
    def _exl3_dequant_bits6_mul1_fake(
        trellis: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        return


def gemm_w8a8_fp8_dense(
    a_q: torch.Tensor,
    a_scale: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    c: torch.Tensor,
    group_size: int,
) -> None:
    torch.ops._rocm_C.gemm_w8a8_fp8_dense(
        a_q, a_scale, b_q_weight, b_scales, c, group_size
    )


def gptq_gemm_rdna3(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_qzeros: torch.Tensor,
    b_scales: torch.Tensor,
    use_v2_format: bool,
) -> torch.Tensor:
    return torch.ops._rocm_C.gptq_gemm_rdna3(
        a, b_q_weight, b_qzeros, b_scales, use_v2_format
    )


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "gptq_gemm_rdna3"):

    @register_fake("_rocm_C::gptq_gemm_rdna3")
    def _gptq_gemm_rdna3_fake(
        a: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_qzeros: torch.Tensor,
        b_scales: torch.Tensor,
        use_v2_format: bool,
    ) -> torch.Tensor:
        return torch.empty(
            (a.size(0), b_q_weight.size(1)), dtype=a.dtype, device=a.device
        )


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "gptq_gemm_rdna3_wmma"):

    @register_fake("_rocm_C::gptq_gemm_rdna3_wmma")
    def _gptq_gemm_rdna3_wmma_fake(
        a: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_qzeros: torch.Tensor,
        b_scales: torch.Tensor,
        use_v2_format: bool,
    ) -> torch.Tensor:
        return torch.empty(
            (a.size(0), b_q_weight.size(1)), dtype=a.dtype, device=a.device
        )


def moe_gptq_gemm_rdna3(
    a: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    b_qzeros: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_size_m: int,
    mul_topk_weight: bool,
    output_topk: int = 0,
) -> None:
    torch.ops._rocm_C.moe_gptq_gemm_rdna3(
        a,
        c,
        b_q_weight,
        b_scales,
        b_qzeros,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        block_size_m,
        mul_topk_weight,
        output_topk,
    )


# cutlass
def cutlass_scaled_mm_supports_fp4(cuda_device_capability: int) -> bool:
    return torch.ops._C.cutlass_scaled_mm_supports_fp4(cuda_device_capability)


def mxfp4_experts_quant_supported(cuda_device_capability: int) -> bool:
    try:
        return torch.ops._C.mxfp4_experts_quant_supported(cuda_device_capability)
    except AttributeError:
        # Return False on builds where the CUDA helper is not available.
        return False


def cutlass_scaled_fp4_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    block_scale_a: torch.Tensor,
    block_scale_b: torch.Tensor,
    alpha: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    assert a.ndim == 2 and b.ndim == 2
    m, n = a.shape[0], b.shape[0]
    out = torch.empty((m, n), dtype=out_dtype, device=a.device)
    torch.ops._C.cutlass_scaled_fp4_mm(
        out, a, b, block_scale_a, block_scale_b, alpha, bias
    )
    return out


def cutlass_scaled_mm_supports_fp8(cuda_device_capability: int) -> bool:
    return torch.ops._C.cutlass_scaled_mm_supports_fp8(cuda_device_capability)


def cutlass_scaled_mm_supports_block_fp8(cuda_device_capability: int) -> bool:
    return torch.ops._C.cutlass_scaled_mm_supports_block_fp8(cuda_device_capability)


def cutlass_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """`cutlass_scaled_mm` implements a fused version of
        `output = torch.mm((scale_a * a), (scale_b * b)).to(out_dtype)`
    where scale_a * a and scale_b * b are implemented using numpy-style
    broadcasting.

    In order to support blockwise scaling like found in DeepSeek V3 we also
    support extended "group" broadcast rules. We extend the numpy-style
    broadcasting rules with the following rule:
        "if the extent of a dimension in the source shape is between 1 and
        corresponding extent in the target shape we repeat each element along
        that dimension  src_shape[dim] // target_shape[dim] times consecutively"
    example if we have:
          a = [[1, 2], and target_shape = (2, 4)
               [3, 4]]
    then we would expand a to:
          a = [[1, 1, 2, 2],
               [3, 3, 4, 4]]
    currently we only support the case:
        scale_a.shape * [1, 128] == a.shape
        scale_b.shape * [128, 128] == b.shape
    """
    assert out_dtype is torch.bfloat16 or out_dtype is torch.float16
    assert bias is None or bias.numel() == b.shape[1] and bias.dtype == out_dtype

    # Massage the input to be 2D
    target_shape = (*a.shape[:-1], b.shape[1])
    a = a.view(-1, a.shape[-1])

    cutlass_compatible_b = b.shape[0] % 16 == 0 and b.shape[1] % 16 == 0
    if current_platform.is_rocm() or not cutlass_compatible_b:
        from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (  # noqa
            triton_scaled_mm,
        )

        out = triton_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias)
    else:
        out = torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)
        torch.ops._C.cutlass_scaled_mm(out, a, b, scale_a, scale_b, bias)

    return out.view(*target_shape)


def cutlass_scaled_mm_azp(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    azp_adj: torch.Tensor,
    azp: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Args:
    azp_adj: In the per-tensor case, this should include the azp.
        Always per-channel.
    azp: Only set in the per-token case. Per-token if set.

    """
    assert b.shape[0] % 16 == 0 and b.shape[1] % 16 == 0
    assert out_dtype is torch.bfloat16 or out_dtype is torch.float16
    assert bias is None or bias.numel() == b.shape[1] and bias.dtype == out_dtype

    # Massage the input to be 2D
    target_shape = (*a.shape[:-1], b.shape[1])
    a = a.view(-1, a.shape[-1])
    assert azp is None or azp.numel() == a.shape[0]

    out = torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)
    torch.ops._C.cutlass_scaled_mm_azp(out, a, b, scale_a, scale_b, azp_adj, azp, bias)
    return out.view(*target_shape)


def cutlass_group_gemm_supported(cuda_device_capability: int) -> bool:
    if cuda_device_capability < 90 or cuda_device_capability >= 110:
        return False
    try:
        return torch.ops._C.cutlass_group_gemm_supported(cuda_device_capability)
    except AttributeError:
        # Return False on non-CUDA platforms where it is not available
        return False


def get_cutlass_moe_mm_data(
    topk_ids: torch.Tensor,
    expert_offsets: torch.Tensor,
    problem_sizes1: torch.Tensor,
    problem_sizes2: torch.Tensor,
    input_permutation: torch.Tensor,
    output_permutation: torch.Tensor,
    num_experts: int,
    n: int,
    k: int,
    blockscale_offsets: torch.Tensor | None = None,
    is_gated: bool = True,
    sorted_expert_ids: torch.Tensor | None = None,
):
    """Prepare data necessary to perform CUTLASS grouped matrix multiplications
    used in CUTLASS-based fused MoE.

    The function takes in topk_ids (token-expert mapping) and uses it to
    compute:
    - expert_offsets: Indices that mark at which token index each expert begins
                      its computation after the input is sorted with
                      input_permutation. The number of tokens computed with
                      expert E is expert_offsets[E + 1] - expert_offsets[E]
    - problem_sizes1, problem_sizes2: MxNxK sizes of each expert's
                                      multiplication in two grouped MMs used in
                                      the fused MoE operation.
    - input_permutation: Permutation that must be used to shuffle the input
                         before executing the MMs.
    - output_permutation: Permutation that must be used to shuffle the output
                          after executing the MMs.
    - blockscale_offsets: Optional argument passed for fp4 moe. Indices that
                          mark at which block scale index each expert begins
                          its computation. The number of block scale rows
                          computed with expert E is blockscale_offsets[E + 1] -
                          blockscale_offsets[E]
    - is_gated: Whether the activation is gated (gate + up). When True, the
                first GEMM N dimension is 2*n; when False, it is n.
    - sorted_expert_ids: Optional expert ID for each row after sorting, used to
                         skip expert-offset searches in MXFP4 conversion.
    """
    return torch.ops._C.get_cutlass_moe_mm_data(
        topk_ids,
        expert_offsets,
        problem_sizes1,
        problem_sizes2,
        input_permutation,
        output_permutation,
        num_experts,
        n,
        k,
        blockscale_offsets,
        is_gated,
        sorted_expert_ids,
    )


def get_cutlass_moe_mm_problem_sizes_from_expert_offsets(
    expert_first_token_offset: torch.Tensor,
    problem_sizes1: torch.Tensor,
    problem_sizes2: torch.Tensor,
    n: int,
    k: int,
    swap_ab: bool,
):
    """Compute per-expert (M, N, K) problem sizes from expert_first_token_offset"""
    return torch.ops._C.get_cutlass_moe_mm_problem_sizes_from_expert_offsets(
        expert_first_token_offset,
        problem_sizes1,
        problem_sizes2,
        n,
        k,
        swap_ab,
    )


def shuffle_rows(input_tensor: torch.Tensor, dst2src_map: torch.Tensor):
    """Shuffle and expand the input tensor according to the dst2src_map and store the result in output_tensor.
    This is used in MoE to permute the input tensor before performing grouped matrix multiplications.
    """
    num_tokens_permuted = dst2src_map.shape[0]
    output_tensor = torch.empty(
        (num_tokens_permuted, input_tensor.shape[1]),
        device=input_tensor.device,
        dtype=input_tensor.dtype,
    )
    torch.ops._moe_C.shuffle_rows(input_tensor, dst2src_map, output_tensor)
    return output_tensor


def get_cutlass_batched_moe_mm_data(
    expert_offsets: torch.Tensor,
    problem_sizes1: torch.Tensor,
    problem_sizes2: torch.Tensor,
    expert_num_tokens: torch.Tensor,
    num_local_experts: int,
    padded_m: int,
    n: int,
    k: int,
):
    """Prepare data necessary to perform CUTLASS grouped matrix multiplications
    used in CUTLASS-based fused MoE.

    The function takes in expert_num_tokens (token count per expert) and
    non_zero_expert_idxs (consecutive indices of experts with non-zero token
    counts) and uses them to compute:
    - expert_offsets: Indices that mark at which token index each expert begins
                      its computation.
    - problem_sizes1, problem_sizes2: MxNxK sizes of each expert's
                                      multiplication in two grouped MMs used in
                                      the fused MoE operation.
    """
    return torch.ops._C.get_cutlass_batched_moe_mm_data(
        expert_offsets,
        problem_sizes1,
        problem_sizes2,
        expert_num_tokens,
        num_local_experts,
        padded_m,
        n,
        k,
    )


def cutlass_moe_mm(
    out_tensors: torch.Tensor,
    a_tensors: torch.Tensor,
    b_tensors: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    expert_offsets: torch.Tensor,
    problem_sizes: torch.Tensor,
    a_strides: torch.Tensor,
    b_strides: torch.Tensor,
    c_strides: torch.Tensor,
    per_act_token: bool,
    per_out_ch: bool,
):
    """A single grouped matrix multiplication used in CUTLASS-based fused MoE.
    The function executes fp8-quantized OUT = AB matrix multiplication.

    - expert_offsets: Indices that mark at which token index each expert begins
                      its computation. The number of tokens computed with
                      expert E is expert_offsets[E + 1] - expert_offsets[E]
    - problem_sizes: MxNxK sizes of each expert's multiplication in two grouped
                     MMs used in the fused MoE operation.
    - a/b/c_strides: The data strides passed to grouped matrix multiplication.
    """
    return torch.ops._C.cutlass_moe_mm(
        out_tensors,
        a_tensors,
        b_tensors,
        a_scales,
        b_scales,
        expert_offsets,
        problem_sizes,
        a_strides,
        b_strides,
        c_strides,
        per_act_token,
        per_out_ch,
    )


def cutlass_fp4_moe_mm(
    out_tensors: torch.Tensor,
    a_tensors: torch.Tensor,
    b_tensors: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    alphas: torch.Tensor,
    problem_sizes: torch.Tensor,
    expert_offsets: torch.Tensor,
    sf_offsets: torch.Tensor,
):
    """An FP4 Blockscaled Group Gemm that takes in  a_tensors, b_tensors and runs
    the gemms for each combination based on the specified problem sizes.

    This is used as the MoE gemm during NVFP4 Quantized MoERunner forward.
    - a/b_tensors: the NVFP4 a_ptrs and b_ptrs tensors which are quantized
                     input and expert weights.
    - a_/b_scales: The blockscales in FP8-E4M3 precision
    - expert_offsets/sf_offsets: Indices that mark at which token index
                    each expert begins its computation. The number of tokens
                    computed with expert E is expert_offsets[E + 1] -
                    expert_offsets[E] And the sf_size per expert is
                    sf_offset[E+1] - sf_offset[E]
    - problem_sizes: MxNxK sizes of each expert's multiplication in two grouped
                     MMs used in the fused MoE operation.
    """
    return torch.ops._C.cutlass_fp4_group_mm(
        out_tensors,
        a_tensors,
        b_tensors,
        a_scales,
        b_scales,
        alphas,
        problem_sizes,
        expert_offsets,
        sf_offsets,
    )


def cutlass_mxfp4_moe_mm(
    out_tensors: torch.Tensor,
    a_tensors: torch.Tensor,
    b_tensors: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    problem_sizes: torch.Tensor,
    expert_offsets: torch.Tensor,
    sf_offsets: torch.Tensor,
):
    """An MXFP4 Blockscaled Group Gemm for MoE (MXFP4 x MXFP4).

    Uses mx_float4_t types with E8M0 scale factors and 32-element blocks.
    - a/b_tensors: MXFP4 packed activations/weights (uint8, 2 E2M1 per byte)
    - a_/b_scales: E8M0 blockscales (uint8, stored in swizzled layout)
    - Epilogue uses scalar alpha=1, beta=0 inside the CUDA op (no global scales).
    - expert_offsets/sf_offsets: expert boundary indices
    - problem_sizes: (num_experts, 3) with (M, N, K) per expert
    """
    return torch.ops._C.cutlass_mxfp4_group_mm(
        out_tensors,
        a_tensors,
        b_tensors,
        a_scales,
        b_scales,
        problem_sizes,
        expert_offsets,
        sf_offsets,
    )


# gptq_marlin
def gptq_marlin_repack(
    b_q_weight: torch.Tensor,
    size_k: int,
    size_n: int,
    num_bits: int,
) -> torch.Tensor:
    return torch.ops._C.gptq_marlin_repack(b_q_weight, size_k, size_n, num_bits)


if hasattr(torch.ops._C, "gptq_marlin_repack"):

    @register_fake("_C::gptq_marlin_repack")
    def _gptq_marlin_repack_fake(
        b_q_weight: torch.Tensor,
        size_k: torch.SymInt,
        size_n: torch.SymInt,
        num_bits: int,
    ) -> torch.Tensor:
        pack_factor = 32 // num_bits
        marlin_tile_size = 16
        return torch.empty(
            (size_k // marlin_tile_size, size_n * marlin_tile_size // pack_factor),
            dtype=b_q_weight.dtype,
            device=b_q_weight.device,
        )


# awq_marlin
def awq_marlin_repack(
    b_q_weight: torch.Tensor,
    size_k: int,
    size_n: int,
    num_bits: int,
) -> torch.Tensor:
    return torch.ops._C.awq_marlin_repack(b_q_weight, size_k, size_n, num_bits)


if hasattr(torch.ops._C, "awq_marlin_repack"):

    @register_fake("_C::awq_marlin_repack")
    def _awq_marlin_repack_fake(
        b_q_weight: torch.Tensor,
        size_k: torch.SymInt,
        size_n: torch.SymInt,
        num_bits: int,
    ) -> torch.Tensor:
        pack_factor = 32 // num_bits
        marlin_tile_size = 16
        return torch.empty(
            (size_k // marlin_tile_size, size_n * marlin_tile_size // pack_factor),
            dtype=b_q_weight.dtype,
            device=b_q_weight.device,
        )


def gptq_marlin_moe_repack(
    b_q_weight: torch.Tensor,
    size_k: int,
    size_n: int,
    num_bits: int,
) -> torch.Tensor:
    num_experts = b_q_weight.shape[0]
    assert size_k % 16 == 0
    output = torch.empty(
        (num_experts, size_k // 16, size_n * (num_bits // 2)),
        device=b_q_weight.device,
        dtype=b_q_weight.dtype,
    )
    for e in range(num_experts):
        output[e] = torch.ops._C.gptq_marlin_repack(
            b_q_weight[e], size_k, size_n, num_bits
        )
    return output


def awq_marlin_moe_repack(
    b_q_weight: torch.Tensor,
    size_k: int,
    size_n: int,
    num_bits: int,
) -> torch.Tensor:
    num_experts = b_q_weight.shape[0]
    assert size_k % 16 == 0
    output = torch.empty(
        (num_experts, size_k // 16, size_n * (num_bits // 2)),
        device=b_q_weight.device,
        dtype=b_q_weight.dtype,
    )
    for e in range(num_experts):
        output[e] = torch.ops._C.awq_marlin_repack(
            b_q_weight[e], size_k, size_n, num_bits
        )
    return output


def marlin_gemm(
    a: torch.Tensor,
    c: torch.Tensor | None,
    b_q_weight: torch.Tensor,
    b_bias: torch.Tensor | None,
    b_scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    b_zeros: torch.Tensor | None,
    workspace: torch.Tensor,
    b_q_type: ScalarType,
    size_m: int,
    size_n: int,
    size_k: int,
    use_atomic_add: bool = False,
    use_fp32_reduce: bool = False,
    is_zp_float: bool = False,
) -> torch.Tensor:
    return torch.ops._C.marlin_gemm(
        a,
        c,
        b_q_weight,
        b_bias,
        b_scales,
        global_scale,
        b_zeros,
        workspace,
        b_q_type.id,
        size_m,
        size_n,
        size_k,
        use_atomic_add,
        use_fp32_reduce,
        is_zp_float,
    )


if hasattr(torch.ops._C, "marlin_gemm"):

    @register_fake("_C::marlin_gemm")
    def _marlin_gemm_fake(
        a: torch.Tensor,
        c: torch.Tensor | None,
        b_q_weight: torch.Tensor,
        b_bias: torch.Tensor | None,
        b_scales: torch.Tensor,
        global_scale: torch.Tensor | None,
        b_zeros: torch.Tensor | None,
        workspace: torch.Tensor,
        b_q_type_id: int,
        size_m: torch.SymInt,
        size_n: torch.SymInt,
        size_k: torch.SymInt,
        use_atomic_add: bool = False,
        use_fp32_reduce: bool = False,
        is_zp_float: bool = False,
    ) -> torch.Tensor:
        return torch.empty((size_m, size_n), device=a.device, dtype=a.dtype)


# machete
def machete_supported_schedules(
    a_type: torch.dtype,
    b_type: ScalarType,
    group_scales_type: torch.dtype | None,
    group_zeros_type: torch.dtype | None = None,
    channel_scales_type: torch.dtype | None = None,
    token_scales_type: torch.dtype | None = None,
    out_type: torch.dtype | None = None,
) -> list[str]:
    return torch.ops._C.machete_supported_schedules(
        a_type,
        b_type.id,
        group_scales_type,
        group_zeros_type,
        channel_scales_type,
        token_scales_type,
        out_type,
    )


def machete_mm(
    a: torch.Tensor,
    # b_q Should be the tensor returned by machete_prepack_B
    b_q: torch.Tensor,
    b_type: ScalarType,
    out_type: torch.dtype | None = None,
    b_group_scales: torch.Tensor | None = None,
    b_group_zeros: torch.Tensor | None = None,
    b_group_size: int | None = None,
    b_channel_scales: torch.Tensor | None = None,
    a_token_scales: torch.Tensor | None = None,
    schedule: str | None = None,
) -> torch.Tensor:
    return torch.ops._C.machete_mm(
        a,
        b_q,
        b_type.id,
        out_type,
        b_group_scales,
        b_group_zeros,
        b_group_size,
        b_channel_scales,
        a_token_scales,
        schedule,
    )


if hasattr(torch.ops._C, "machete_mm"):

    @register_fake("_C::machete_mm")
    def machete_mm_fake(
        a: torch.Tensor,
        # b_q Should be the tensor returned by machete_prepack_B
        b_q: torch.Tensor,
        b_type: ScalarType,
        out_type: torch.dtype | None = None,
        b_group_scales: torch.Tensor | None = None,
        b_group_zeros: torch.Tensor | None = None,
        b_group_size: int | None = None,
        b_channel_scales: torch.Tensor | None = None,
        a_token_scales: torch.Tensor | None = None,
        schedule: str | None = None,
    ) -> torch.Tensor:
        m = a.size(0)
        n = b_q.size(1)
        return torch.empty((m, n), device=a.device, dtype=a.dtype)


def machete_prepack_B(
    b_q_weight: torch.Tensor,
    a_type: torch.dtype,
    b_type: ScalarType,
    group_scales_type: torch.dtype | None,
) -> torch.Tensor:
    return torch.ops._C.machete_prepack_B(
        b_q_weight, a_type, b_type.id, group_scales_type
    )


if hasattr(torch.ops._C, "machete_prepack_B"):

    @register_fake("_C::machete_prepack_B")
    def machete_prepack_B_fake(
        b_q_weight: torch.Tensor,
        a_type: torch.dtype,
        b_type: ScalarType,
        group_scales_type: torch.dtype | None,
    ) -> torch.Tensor:
        return torch.empty_like(b_q_weight, memory_format=torch.contiguous_format)


# CUTLASS W4A8
def cutlass_w4a8_mm(
    a: torch.Tensor,
    # b_q Should be the tensor returned by cutlass_encode_and_reorder_int4b
    b_q: torch.Tensor,
    b_group_scales: torch.Tensor,
    b_group_size: int,
    b_channel_scales: torch.Tensor,
    a_token_scales: torch.Tensor,
    out_type: torch.dtype | None = None,
    maybe_schedule: str | None = None,
) -> torch.Tensor:
    return torch.ops._C.cutlass_w4a8_mm(
        a,
        b_q,
        b_group_scales,
        b_group_size,
        b_channel_scales,
        a_token_scales,
        out_type,
        maybe_schedule,
    )


if hasattr(torch.ops._C, "cutlass_w4a8_mm"):

    @register_fake("_C::cutlass_w4a8_mm")
    def cutlass_w4a8_mm_fake(
        a: torch.Tensor,
        # b_q Should be the tensor returned by cutlass_encode_and_reorder_int4b
        b_q: torch.Tensor,
        b_group_scales: torch.Tensor,
        b_group_size: int,
        b_channel_scales: torch.Tensor,
        a_token_scales: torch.Tensor,
        out_type: torch.dtype | None = None,
        maybe_schedule: str | None = None,
    ) -> torch.Tensor:
        m = a.size(0)
        n = b_q.size(1)
        out_dtype = out_type if out_type is not None else torch.bfloat16
        return torch.empty((m, n), device=a.device, dtype=out_dtype)


def cutlass_pack_scale_fp8(scales: torch.Tensor) -> torch.Tensor:
    return torch.ops._C.cutlass_pack_scale_fp8(scales)


if hasattr(torch.ops._C, "cutlass_pack_scale_fp8"):

    @register_fake("_C::cutlass_pack_scale_fp8")
    def cutlass_pack_scale_fp8_fake(scales: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(scales, memory_format=torch.contiguous_format)


def cutlass_encode_and_reorder_int4b(b: torch.Tensor) -> torch.Tensor:
    return torch.ops._C.cutlass_encode_and_reorder_int4b(b)


if hasattr(torch.ops._C, "cutlass_encode_and_reorder_int4b"):

    @register_fake("_C::cutlass_encode_and_reorder_int4b")
    def cutlass_encode_and_reorder_int4b_fake(b: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(b, memory_format=torch.contiguous_format)


def cutlass_w4a8_moe_mm(
    out_tensors: torch.Tensor,
    a_tensors: torch.Tensor,
    b_tensors: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    b_group_scales: torch.Tensor,
    b_group_size: int,
    expert_offsets: torch.Tensor,
    problem_sizes: torch.Tensor,
    a_strides: torch.Tensor,
    b_strides: torch.Tensor,
    c_strides: torch.Tensor,
    group_scale_strides: torch.Tensor,
    maybe_schedule: str | None = None,
) -> None:
    """Executes the CUTLASS-based fused-MoE grouped matrix multiplication for the
    W4A8 quantization scheme. Uses group-wise quantization (INT4 -> FP8)
    and both per-channel + per-token scaling in the epilogue.

    Args:
        out_tensors:
            Output buffer for all experts (updated in-place).
        a_tensors:
            FP8 (E4M3FN) activations for all experts.
        b_tensors:
            INT4-packed weight matrix for all experts, packed to INT32
        a_scales:
            Per-token FP8 activation scales, applied in the epilogue.
        b_scales:
            Per-channel FP8 weight scales for each expert, applied in the epilogue.
        b_group_scales:
            FP8 scale values for group-wise INT4 weight blocks.
        b_group_size:
            Number of elements grouped under each entry of b_group_scales.
        expert_offsets:
            Cumulative token offsets
        problem_sizes:
            Per-expert (M, N, K) GEMM sizes used by the grouped GEMM launcher.
        a_strides:
            Strides describing the memory layout of a_tensors.
        b_strides:
            Strides describing the memory layout of b_tensors.
        c_strides:
            Strides describing the memory layout of out_tensors.
        group_scale_strides:
            Strides describing the memory layout of b_group_scales.
        maybe_schedule:
            Optional override to choose a specific kernel or epilogue schedule.

    Returns:
        out_tensors updated in-place with the dequantized INT4xFP8 grouped GEMM result.

    """
    return torch.ops._C.cutlass_w4a8_moe_mm(
        out_tensors,
        a_tensors,
        b_tensors,
        a_scales,
        b_scales,
        b_group_scales,
        b_group_size,
        expert_offsets,
        problem_sizes,
        a_strides,
        b_strides,
        c_strides,
        group_scale_strides,
        maybe_schedule,
    )


def cutlass_encode_and_reorder_int4b_grouped(
    b_tensors: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops._C.cutlass_encode_and_reorder_int4b_grouped(b_tensors)


if hasattr(torch.ops._C, "cutlass_encode_and_reorder_int4b_grouped"):

    @register_fake("_C::cutlass_encode_and_reorder_int4b_grouped")
    def cutlass_encode_and_reorder_int4b_grouped_fake(b: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(b, memory_format=torch.contiguous_format)


# fp4
def scaled_fp4_quant(
    input: torch.Tensor,
    input_global_scale: torch.Tensor,
    is_sf_swizzled_layout: bool = True,
    backend: str = "none",
    padded_n: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize input tensor to FP4 and return quantized tensor and scale.

    This function quantizes the last dimension of the given tensor `input`. For
    every 16 consecutive elements, a single dynamically computed scaling factor
    is shared. This scaling factor is quantized using the `input_global_scale`
    and is stored in a swizzled layout (see
    https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-scale-factor-b-layout-4x).

    Args:
        input: The input tensor to be quantized to FP4
        input_global_scale: A scalar scaling factor for the entire tensor.
        is_sf_swizzled_layout: Whether to store the scaling factors in the
            swizzled layout (default `True`).
        backend: Quantization kernel backend to dispatch to. For `"trtllm"`
            backends the 8x4 scale-factor layout is selected for small
            batches (m <= 32) instead of the 128x4 layout.
        padded_n: Optional padded K dimension. When provided, the quantized
            output and scale tensors are allocated for ``padded_n``

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The output tensor in FP4 but every
            two values are packed into a uint8 and float8_e4m3 scaling factors
            in the sizzled layout.

    """
    assert not current_platform.is_rocm()
    assert input.ndim >= 1, f"input.ndim needs to be >= 1, but got {input.ndim}."
    other_dims = 1 if input.ndim == 1 else -1
    input = input.reshape(other_dims, input.shape[-1])
    m, n = input.shape
    block_size = 16

    assert n % block_size == 0, f"last dim has to be multiple of 16, but got {n}."
    assert input.dtype in (torch.float16, torch.bfloat16), (
        f"input.dtype needs to be fp16 or bf16 but got {input.dtype}."
    )
    if padded_n is not None:
        assert padded_n >= n, f"padded_n must be >= n, got padded_n={padded_n}, n={n}."
        assert padded_n % block_size == 0, (
            f"padded_n has to be a multiple of {block_size}, but got {padded_n}."
        )

    use_8x4_sf_layout = True if "trtllm" in backend and m <= 32 else False  # noqa: SIM210
    if use_8x4_sf_layout and padded_n is not None and padded_n != n:
        # TODO: support this case
        raise ValueError("padded_n is not supported with TRTLLM 8x4 scale layout.")
    if use_8x4_sf_layout:
        output, output_scale = flashinfer_quant_nvfp4_8x4_sf_layout(
            input, input_global_scale
        )
    else:
        # Pre-allocate and call .out variant (same behavior as old in-place API)
        output, output_scale = create_fp4_output_tensors(
            m,
            n,
            input.device,
            is_sf_swizzled_layout,
            padded_n=padded_n,
        )
        torch.ops._C.scaled_fp4_quant.out(
            input,
            input_global_scale,
            is_sf_swizzled_layout,
            output=output,
            output_scale=output_scale,
        )

    output_scale = output_scale.view(torch.float8_e4m3fn)
    return output, output_scale


def scaled_fp4_experts_quant(
    input_tensor: torch.Tensor,
    input_global_scale: torch.Tensor,
    expert_offsets: torch.Tensor,
    blockscale_offsets: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize input tensor to NVFP4 and return quantized tensor and scale, for
    packed MoE Inputs.

    Args:
        input_tensor: The input tensor to be quantized to NVFP4
        input_global_scale: A scalar scaling factor for the entire tensor.
        expert_offsets: The expert offsets tensor
        blockscale_offsets: The blockscale offsets tensor
        topk: The number of experts each token is routed to
    Outputs:
        output: The quantized tensor in NVFP4
        output_scales: The blockscale tensor in FP8-E4M3

    """
    assert not current_platform.is_rocm()
    assert input_tensor.ndim == 2, (
        f"input.ndim needs to be == 2, but got {input_tensor.ndim}."
    )

    # Control the maximum number of tokens per expert supported by the
    # NVFP4 MoE Expert Quantization. This is used to prevent the kernel
    # from running out of memory. This value can also be increased to support
    # larger models.
    MAX_TOKENS_PER_EXPERT = envs.VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE
    m_numtopk, k = input_tensor.shape

    assert m_numtopk <= MAX_TOKENS_PER_EXPERT * topk, (
        f"m_numtopk must be less than MAX_TOKENS_PER_EXPERT("
        f"{MAX_TOKENS_PER_EXPERT})"
        f" for cutlass_moe_fp4, observed m_numtopk = {m_numtopk}. Use"
        f" VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE to set this value."
    )
    scales_k = k // 16
    padded_k = (scales_k + (4 - 1)) // 4

    # output is uint8 and packed fp4 values
    output = torch.empty(
        m_numtopk, k // 2, device=input_tensor.device, dtype=torch.uint8
    )
    output_scales = torch.empty(
        MAX_TOKENS_PER_EXPERT * topk,
        padded_k,
        dtype=torch.int32,
        device=input_tensor.device,
    )
    torch.ops._C.scaled_fp4_experts_quant(
        output,
        output_scales,
        input_tensor,
        input_global_scale,
        expert_offsets,
        blockscale_offsets,
    )
    output_scales = output_scales.view(torch.float8_e4m3fn)
    return output, output_scales


def silu_and_mul_scaled_fp4_experts_quant(
    input_tensor: torch.Tensor,
    input_global_scale: torch.Tensor,
    expert_offsets: torch.Tensor,
    blockscale_offsets: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SiLU+Mul+NVFP4 quantization for MoE intermediate activations.

    Args:
        input_tensor: The input tensor with gate || up layout [m_topk, k*2]
        input_global_scale: A per-expert scaling factor [n_experts]
        expert_offsets: The expert offsets tensor [n_experts+1]
        blockscale_offsets: The blockscale offsets tensor [n_experts+1]
        topk: Number of top-k experts selected
    Outputs:
        output: The quantized tensor in NVFP4 [m_topk, k/2]
        output_scales: The blockscale tensor in FP8-E4M3

    """
    assert not current_platform.is_rocm()
    assert input_tensor.ndim == 2, (
        f"input.ndim needs to be == 2, but got {input_tensor.ndim}."
    )

    # Control the maximum number of tokens per expert supported by the
    # NVFP4 MoE Expert Quantization. This is used to prevent the kernel
    # from running out of memory. This value can also be increased to support
    # larger models.
    MAX_TOKENS_PER_EXPERT = envs.VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE
    m_numtopk, k_times_2 = input_tensor.shape
    assert k_times_2 % 2 == 0, "input width must be even (gate || up layout)"
    k = k_times_2 // 2

    assert m_numtopk <= MAX_TOKENS_PER_EXPERT * topk, (
        f"m_numtopk must be less than MAX_TOKENS_PER_EXPERT("
        f"{MAX_TOKENS_PER_EXPERT})"
        f" for cutlass_moe_fp4, observed m_numtopk = {m_numtopk}. Use"
        f" VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE to set this value."
    )
    scales_k = k // 16
    padded_k = (scales_k + (4 - 1)) // 4

    # output is uint8 and packed fp4 values
    output = torch.empty(
        m_numtopk, k // 2, device=input_tensor.device, dtype=torch.uint8
    )
    output_scales = torch.empty(
        MAX_TOKENS_PER_EXPERT * topk,
        padded_k,
        dtype=torch.int32,
        device=input_tensor.device,
    )
    torch.ops._C.silu_and_mul_scaled_fp4_experts_quant(
        output,
        output_scales,
        input_tensor,
        input_global_scale,
        expert_offsets,
        blockscale_offsets,
    )
    output_scales = output_scales.view(torch.float8_e4m3fn)
    return output, output_scales


def mxfp4_experts_quant(
    input_tensor: torch.Tensor,
    expert_offsets: torch.Tensor,
    blockscale_offsets: torch.Tensor,
    n_experts: int,
    topk: int,
    sorted_expert_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize input tensor to MXFP4 for packed MoE inputs.
    Uses 32-element blocks with E8M0 (power-of-two) scale factors.
    MXFP4 has no global scale - only block-level E8M0 scale factors.

    Args:
        input_tensor: [m_topk, k] BF16/FP16 activations
        expert_offsets: [n_experts+1] token boundaries per expert
        blockscale_offsets: [n_experts+1] SF row boundaries per expert
        n_experts: number of experts
        topk: number of top-k experts
        sorted_expert_ids: Optional expert ID per sorted row; skips offset
            lookup in the CUDA kernel when provided.

    Returns:
        output: [m_topk, k//2] packed E2M1 values (uint8)
        output_scales: E8M0 blockscales in swizzled layout (uint8 view)

    """
    assert not current_platform.is_rocm()
    assert input_tensor.ndim == 2

    MAX_TOKENS_PER_EXPERT = envs.VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE
    m_numtopk, k = input_tensor.shape

    assert m_numtopk <= MAX_TOKENS_PER_EXPERT * topk, (
        f"m_numtopk must be less than MAX_TOKENS_PER_EXPERT("
        f"{MAX_TOKENS_PER_EXPERT})"
        f" for cutlass_moe_mxfp4, observed m_numtopk = {m_numtopk}. Use"
        f" VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE to set this value."
    )
    scales_k = k // 32
    padded_k = (scales_k + (4 - 1)) // 4

    output = torch.empty(
        m_numtopk, k // 2, device=input_tensor.device, dtype=torch.uint8
    )
    output_scales = torch.empty(
        MAX_TOKENS_PER_EXPERT * topk,
        padded_k,
        dtype=torch.int32,
        device=input_tensor.device,
    )
    torch.ops._C.mxfp4_experts_quant(
        output,
        output_scales,
        input_tensor,
        expert_offsets,
        blockscale_offsets,
        n_experts,
        sorted_expert_ids,
    )
    # E8M0 SFs are stored as uint8
    output_scales = output_scales.view(torch.uint8)
    return output, output_scales


def silu_and_mul_mxfp4_experts_quant(
    input_tensor: torch.Tensor,
    expert_offsets: torch.Tensor,
    blockscale_offsets: torch.Tensor,
    n_experts: int,
    topk: int,
    sorted_expert_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SiLU+Mul+MXFP4 quantization for MoE intermediate activations.
    MXFP4 has no global scale - only block-level E8M0 scale factors.

    Args:
        input_tensor: [m_topk, 2*k] BF16/FP16 gate||up activations
        expert_offsets: [n_experts+1] token boundaries per expert
        blockscale_offsets: [n_experts+1] SF row boundaries per expert
        n_experts: number of experts
        topk: number of top-k experts
        sorted_expert_ids: Optional expert ID per sorted row; skips offset
            lookup in the CUDA kernel when provided.

    Returns:
        output: [m_topk, k//2] packed E2M1 values (uint8)
        output_scales: E8M0 blockscales in swizzled layout (uint8 view)

    """
    assert not current_platform.is_rocm()
    assert input_tensor.ndim == 2

    MAX_TOKENS_PER_EXPERT = envs.VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE
    m_numtopk, k_times_2 = input_tensor.shape
    assert k_times_2 % 2 == 0, "input width must be even (gate || up layout)"
    k = k_times_2 // 2

    assert m_numtopk <= MAX_TOKENS_PER_EXPERT * topk
    scales_k = k // 32
    padded_k = (scales_k + (4 - 1)) // 4

    output = torch.empty(
        m_numtopk, k // 2, device=input_tensor.device, dtype=torch.uint8
    )
    output_scales = torch.empty(
        MAX_TOKENS_PER_EXPERT * topk,
        padded_k,
        dtype=torch.int32,
        device=input_tensor.device,
    )
    torch.ops._C.silu_and_mul_mxfp4_experts_quant(
        output,
        output_scales,
        input_tensor,
        expert_offsets,
        blockscale_offsets,
        n_experts,
        sorted_expert_ids,
    )
    output_scales = output_scales.view(torch.uint8)
    return output, output_scales


# fp8
def scaled_fp8_quant(
    input: torch.Tensor,
    scale: torch.Tensor | None = None,
    num_token_padding: int | None = None,
    scale_ub: torch.Tensor | None = None,
    use_per_token_if_dynamic: bool = False,
    output: torch.Tensor | None = None,
    group_shape: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize input tensor to FP8 and return quantized tensor and scale.

    This function supports both static and dynamic quantization: If you
    provide the scale, it will use static scaling and if you omit it,
    the scale will be determined dynamically. The function also allows
    optional padding of the output tensors for downstream kernels that
    will benefit from padding.

    Args:
        input: The input tensor to be quantized to FP8 (must be 2D: [M, N])
        scale: Optional scaling factor for the FP8 quantization. Supports:
            - 0D or [1]: per-tensor scaling
            - 1D: requires explicit group_shape to disambiguate per-channel
              vs per-token (use (-1, 1) for per-channel, (1, -1) for per-token)
            - 2D [M/group_m, N/group_n]: group scaling (e.g. [M, N/128] for
              DeepSeek-style (1,128) groups, or [M/128, N/128] for (128,128))
        scale_ub: Optional upper bound for scaling factor in dynamic
            per token case
        num_token_padding: If specified, pad the first dimension
            of the output to at least this value.
        use_per_token_if_dynamic: Whether to do per_tensor or per_token
            in the dynamic quantization case.
        output: Optional tensor to write the quantized result into. A new
            tensor is allocated when omitted.
        group_shape: Optional tuple (group_m, group_n) specifying the group
            shape for static quantization. Use -1 for "full extent" (e.g.,
            (-1, -1) for per-tensor, (-1, 1) for per-channel, etc.)
            Required for 1D scales; optional for 2D scales.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The output tensor in FP8 and
            scaling factor.

    """
    # This code assumes batch_dim and num_tokens are flattened
    assert input.ndim == 2
    shape: tuple[int, int] | torch.Size = input.shape
    # For ROCm on MI300, the output fp8 dtype is torch.float_e3m3fnuz
    out_dtype: torch.dtype = current_platform.fp8_dtype()
    if num_token_padding:
        shape = (max(num_token_padding, input.shape[0]), shape[1])
    if output is None:
        output = torch.empty(shape, device=input.device, dtype=out_dtype)
    else:
        assert num_token_padding is None, "padding not supported if output passed in"
        assert output.dtype == out_dtype

    if scale is None:
        if use_per_token_if_dynamic:
            scale = torch.empty((shape[0], 1), device=input.device, dtype=torch.float32)
            torch.ops._C.dynamic_per_token_scaled_fp8_quant(
                output, input, scale, scale_ub
            )
        else:
            scale = torch.empty(1, device=input.device, dtype=torch.float32)
            torch.ops._C.dynamic_scaled_fp8_quant(output, input, scale)
    else:
        torch.ops._C.static_scaled_fp8_quant(output, input, scale, group_shape)

    return output, scale


# int8
def scaled_int8_quant(
    input: torch.Tensor,
    scale: torch.Tensor | None = None,
    azp: torch.Tensor | None = None,
    symmetric: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize the input tensor to int8 and return the quantized tensor and scale, and maybe azp.

    Args:
        input: The input tensor to be quantized to int8.
        scale: Optional scaling factor for the int8 quantization.
            When not provided, we invoke dynamic-per-token quantization.
        azp: Optional zero-point for the int8 quantization.
            Must be provided for asymmetric quantization if `scale` is provided.
        symmetric: Whether to use symmetric quantization (scale only, azp ignored).

    Returns:
        Output int8 tensor, scales, and optionally azp.

    """
    if current_platform.is_xpu():
        # XPU has no _C int8 quant op; use the torch.compile reference.
        if not symmetric:
            raise NotImplementedError(
                "asymmetric int8 activation quantization is unsupported on XPU"
            )
        if scale is not None:
            q = (input.to(torch.float32) / scale).round().clamp(-128, 127)
            return q.to(torch.int8), scale, None

        from vllm._xpu_ops import xpu_ops

        q, scales, _ = xpu_ops.dynamic_per_token_int8_quant_ref(
            input.contiguous(), True, 8
        )
        return q, scales.reshape(-1, 1).to(torch.float32), None

    output = torch.empty_like(input, dtype=torch.int8)
    if scale is not None:
        # static-per-tensor quantization.
        assert symmetric == (azp is None), (
            "azp must only be provided for asymmetric quantization."
        )
        torch.ops._C.static_scaled_int8_quant(output, input, scale, azp)
        return output, scale, azp

    # dynamic-per-token quantization.
    input_scales = torch.empty(
        (input.numel() // input.shape[-1], 1), device=input.device, dtype=torch.float32
    )
    input_azp = None if symmetric else torch.empty_like(input_scales, dtype=torch.int32)
    torch.ops._C.dynamic_scaled_int8_quant(
        output, input.contiguous(), input_scales, input_azp
    )
    return output, input_scales, input_azp


# mamba
def selective_scan_fwd(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D_: torch.Tensor | None,
    z_: torch.Tensor | None,
    delta_bias_: torch.Tensor | None,
    delta_softplus: bool,
    query_start_loc: torch.Tensor | None,
    cache_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    ssm_states: torch.Tensor,
    null_block_id: int,
    block_size: int = 1024,
    block_idx_first_scheduled_token: torch.Tensor | None = None,
    block_idx_last_scheduled_token: torch.Tensor | None = None,
    initial_state_idx: torch.Tensor | None = None,
    cu_chunk_seqlen: torch.Tensor | None = None,
    last_chunk_indices: torch.Tensor | None = None,
):
    torch.ops._C.selective_scan_fwd(
        u,
        delta,
        A,
        B,
        C,
        D_,
        z_,
        delta_bias_,
        delta_softplus,
        query_start_loc,
        cache_indices,
        has_initial_state,
        ssm_states,
        null_block_id,
        block_size,
        block_idx_first_scheduled_token,
        block_idx_last_scheduled_token,
        initial_state_idx,
        cu_chunk_seqlen,
        last_chunk_indices,
    )


# ROCm skinny gemms
def LLMM1(a: torch.Tensor, b: torch.Tensor, rows_per_block: int) -> torch.Tensor:
    return torch.ops._rocm_C.LLMM1(a, b, rows_per_block)


def wvSplitK(
    a: torch.Tensor, b: torch.Tensor, cu_count: int, bias: torch.Tensor = None
) -> torch.Tensor:
    return torch.ops._rocm_C.wvSplitK(a, b, bias, cu_count)


def rdna_ar_init(
    rank: int,
    world: int,
    device_ids: torch.Tensor,
    max_bytes: int,
    shm_name: str,
    gate_bytes: int = 0,
) -> torch.Tensor:
    return torch.ops._rocm_C.rdna_ar_init(
        rank, world, device_ids, max_bytes, shm_name, gate_bytes
    )


def rdna_ar_connect(handle: int, handles: torch.Tensor) -> None:
    torch.ops._rocm_C.rdna_ar_connect(handle, handles)


def rdna_ar_can(handle: int, t: torch.Tensor) -> bool:
    return torch.ops._rocm_C.rdna_ar_can(handle, t)


def rdna_ar_all_reduce(handle: int, t: torch.Tensor) -> torch.Tensor:
    return torch.ops._rocm_C.rdna_ar_all_reduce(handle, t)


def rdna_ar_hier_init(
    handle: int,
    island_of_rank: torch.Tensor,
    owners: int,
    min_kb: int,
    algo: int,
    blocks: int,
    gate_kb: int,
) -> None:
    torch.ops._rocm_C.rdna_ar_hier_init(
        handle, island_of_rank, owners, min_kb, algo, blocks, gate_kb
    )


def rdna_ar_all_reduce_algo(
    handle: int, t: torch.Tensor, algo: int, blocks: int
) -> torch.Tensor:
    return torch.ops._rocm_C.rdna_ar_all_reduce_algo(handle, t, algo, blocks)


def rdna_ar_can_all_gather(handle: int, t: torch.Tensor) -> bool:
    return torch.ops._rocm_C.rdna_ar_can_all_gather(handle, t)


def rdna_ar_all_gather(handle: int, t: torch.Tensor) -> torch.Tensor:
    return torch.ops._rocm_C.rdna_ar_all_gather(handle, t)


def rdna_ar_can_argmax(handle: int, vals: torch.Tensor, idx: torch.Tensor) -> bool:
    return torch.ops._rocm_C.rdna_ar_can_argmax(handle, vals, idx)


def rdna_ar_argmax(handle: int, vals: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return torch.ops._rocm_C.rdna_ar_argmax(handle, vals, idx)


def rdna_ar_timed_out(handle: int) -> bool:
    return torch.ops._rocm_C.rdna_ar_timed_out(handle)


def rdna_ar_timeout_info(handle: int) -> int:
    # T44b abort record; layout from leapdragon/vllm-rdna2-qwen (Aron Hsiao).
    return torch.ops._rocm_C.rdna_ar_timeout_info(handle)


def rdna_ar_slow_info(handle: int) -> int:
    # Last one-shot wait past ~2 s that completed (late peer), or 0.
    return torch.ops._rocm_C.rdna_ar_slow_info(handle)


def wvSplitK_int4_g(
    weight: torch.Tensor,
    activation: torch.Tensor,
    scale: torch.Tensor,
    cu_count: int,
    group_size: int,
    zero_points: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    # NOTE: the kernel is weight-major; `weight` is the packed int4 operand
    # (in_a, [out_features, K/2]) and `activation` is in_b ([num_tokens, K]).
    return torch.ops._rocm_C.wvSplitK_int4_g(
        weight, activation, scale, zero_points, bias, cu_count, group_size
    )


def gemv_f16_rdna2(
    x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """gfx1030 fp16 skinny GEMM, M <= 8 tokens: x[M,K] . w[N,K]^T (+bias)."""
    return torch.ops._rocm_C.gemv_f16_rdna2(x, w, bias)


def gemv_f32acc_rdna2(
    x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None, out_fp32: bool
) -> torch.Tensor:
    """gfx10x bf16/fp16 skinny GEMM, M <= 8: x[M,K] . w[N,K]^T (+bias).

    fp32 FMA in a fixed order: bit-identical run to run and independent of M.
    Output in x's dtype, or fp32 with ``out_fp32`` (MoE router logits).
    """
    return torch.ops._rocm_C.gemv_f32acc_rdna2(x, w, bias, out_fp32)


def gemv_i8_rdna2(
    x: torch.Tensor,
    w: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """gfx1030 int8 weight-only skinny GEMM, M <= 8."""
    return torch.ops._rocm_C.gemv_i8_rdna2(x, w, scale, bias)


def gemm_w8a8_i8_rdna2(
    x: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    design: int = -1,
    w_colsum: torch.Tensor | None = None,
    asym: bool = False,
    shift: torch.Tensor | None = None,
) -> torch.Tensor:
    """gfx1030 native W8A8 sdot4 dense prefill GEMM (per-channel int8 w)."""
    return torch.ops._rocm_C.gemm_w8a8_i8_rdna2(
        x, w_i8, w_scale, bias, design, w_colsum, asym, shift
    )


def gemm_w8a8_i8_prequant_rdna2(
    x_i8: torch.Tensor,
    x_sc: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale_f32: torch.Tensor,
    out: torch.Tensor,
    out_col_off: int = 0,
    design: int = -1,
) -> None:
    """gfx1030 W8A8 prefill/GEMV GEMM writing into pre-allocated out[:, off:]."""
    torch.ops._rocm_C.gemm_w8a8_i8_prequant_rdna2(
        x_i8, x_sc, w_i8, w_scale_f32, out, out_col_off, design
    )


def gemm_w8a8_i8_prequant_multiseg_rdna2(
    x_i8_all: torch.Tensor,
    x_sc_all: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale_f32: torch.Tensor,
    out: torch.Tensor,
    end0: int,
    end1: int,
) -> None:
    """gfx1030 multi-segment W8A8 prequant GEMV/GEMM writing into out."""
    torch.ops._rocm_C.gemm_w8a8_i8_prequant_multiseg_rdna2(
        x_i8_all, x_sc_all, w_i8, w_scale_f32, out, end0, end1
    )


def gemm_w8a8_i8_prequant_act_rdna2(
    a_i8: torch.Tensor,
    a_scale: torch.Tensor,
    a_base: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    design: int = -1,
    w_colsum: torch.Tensor | None = None,
    asym: bool = False,
) -> torch.Tensor:
    """gfx1030 native W8A8 sdot4 GEMM consuming pre-quantized int8 activations."""
    return torch.ops._rocm_C.gemm_w8a8_i8_prequant_act_rdna2(
        a_i8, a_scale, a_base, w_i8, w_scale, bias, design, w_colsum, asym
    )


def rdna_hc_up_gate_mix_prefill_i8(
    dai: torch.Tensor,
    w_up_i8: torch.Tensor,
    w_up_scale: torch.Tensor,
    xn: torch.Tensor,
    lora_rank: int,
    hc_count: int,
    w_colsum: torch.Tensor | None = None,
    asym: bool = False,
    shift: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    rot: int = 0,
    inj_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """gfx1030 native W8A8 sdot4 HC up-GEMM + sigmoid + gated mean."""
    return torch.ops._rocm_C.rdna_hc_up_gate_mix_prefill_i8(
        dai,
        w_up_i8,
        w_up_scale,
        xn,
        lora_rank,
        hc_count,
        w_colsum,
        asym,
        shift,
        bias,
        rot,
        inj_out,
    )


def se_gate_mul_f16_rdna2(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """gfx1030 fused in-place out[m] *= sigmoid(dot(x[m], w_gate))."""
    torch.ops._rocm_C.se_gate_mul_f16_rdna2(x, w_gate, out)


def w8a8_quant_act_rdna2(
    x: torch.Tensor,
    asym: bool = False,
    shift: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """gfx1030 per-token int8 activation quantization for W8A8 prefill."""
    return torch.ops._rocm_C.w8a8_quant_act_rdna2(x, asym, shift)


def gdn_gated_rms_norm_quant_rdna2(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    act_is_sigmoid: int = 0,
    asym: bool = False,
    shift: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """gfx1030 fused GDN gated RMSNorm + per-token int8 quant."""
    return torch.ops._rocm_C.gdn_gated_rms_norm_quant_rdna2(
        x, z, weight, eps, act_is_sigmoid, asym, shift
    )


def qsa_gate_mul_quant_rdna2(
    x: torch.Tensor,
    gate: torch.Tensor,
    asym: bool = False,
    shift: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """gfx1030 fused QSA x * sigmoid(gate) + per-token int8 quant."""
    return torch.ops._rocm_C.qsa_gate_mul_quant_rdna2(x, gate, asym, shift)


def qsa_gate_mul_f16_rdna2(
    x: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """gfx1030 native HIP QSA x * sigmoid(gate) -> fp16."""
    return torch.ops._rocm_C.qsa_gate_mul_f16_rdna2(x, gate)


def rdna_hc_down_up_mix_prefill_i8(
    y_i8: torch.Tensor,
    y_scale: torch.Tensor,
    y_base: torch.Tensor,
    w_down_i8: torch.Tensor,
    w_down_scale: torch.Tensor,
    w_down_bias: torch.Tensor | None,
    w_down_colsum: torch.Tensor | None,
    asym_down: bool,
    w_up_i8: torch.Tensor,
    w_up_scale: torch.Tensor,
    xn: torch.Tensor,
    lora_rank: int,
    hc_count: int,
    w_up_colsum: torch.Tensor | None = None,
    asym_up: bool = False,
    up_shift: torch.Tensor | None = None,
    up_bias: torch.Tensor | None = None,
    rot: int = 0,
    inj_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """gfx1030 fused HC down split-K + silu/rot/quant + HC up mix."""
    return torch.ops._rocm_C.rdna_hc_down_up_mix_prefill_i8(
        y_i8,
        y_scale,
        y_base,
        w_down_i8,
        w_down_scale,
        w_down_bias,
        w_down_colsum,
        asym_down,
        w_up_i8,
        w_up_scale,
        xn,
        lora_rank,
        hc_count,
        w_up_colsum,
        asym_up,
        up_shift,
        up_bias,
        rot,
        inj_out,
    )


def se_prefill_w8a8_rdna2(
    x: torch.Tensor,
    w1_i8: torch.Tensor,
    s1: torch.Tensor,
    b1: torch.Tensor | None,
    w1_colsum: torch.Tensor | None,
    shift1: torch.Tensor | None,
    w2_i8: torch.Tensor,
    s2: torch.Tensor,
    b2: torch.Tensor | None,
    w2_colsum: torch.Tensor | None,
    shift2: torch.Tensor | None,
    w_gate: torch.Tensor,
    asym: bool = False,
    x_i8_out: torch.Tensor | None = None,
    x_scale_out: torch.Tensor | None = None,
    x_base_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """gfx1030 fused W8A8 shared expert prefill."""
    return torch.ops._rocm_C.se_prefill_w8a8_rdna2(
        x,
        w1_i8,
        s1,
        b1,
        w1_colsum,
        shift1,
        w2_i8,
        s2,
        b2,
        w2_colsum,
        shift2,
        w_gate,
        asym,
        x_i8_out,
        x_scale_out,
        x_base_out,
    )


def gemm_skinny_n_f16_rdna2(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """gfx1030 exact fp16 v_dot2 GEMM for skinny N (1..32) and K % 64 == 0."""
    return torch.ops._rocm_C.gemm_skinny_n_f16_rdna2(x, w, bias)


def rdna_gemv_act(
    x, w, scale, act_cols, act_scale, inj_cols
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops._rocm_C.rdna_gemv_act(x, w, scale, act_cols, act_scale, inj_cols)


def rdna_hc_up_gate_mix(lora, w, scale, xn, hc_count) -> torch.Tensor:
    return torch.ops._rocm_C.rdna_hc_up_gate_mix(lora, w, scale, xn, hc_count)


def rdna_hc_up_gate_mix_prefill(dai, w_up, xn, lora_rank, hc_count) -> torch.Tensor:
    return torch.ops._rocm_C.rdna_hc_up_gate_mix_prefill(
        dai, w_up, xn, lora_rank, hc_count
    )


def rdna_hc_mix_prefill(
    xn, w_down, w_up, lora_rank, hc_count
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops._rocm_C.rdna_hc_mix_prefill(xn, w_down, w_up, lora_rank, hc_count)


def rdna_hc_mix_prefill_i8(
    xn, w_down_i8, s_down, w_up_i8, s_up, lora_rank, hc_count
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops._rocm_C.rdna_hc_mix_prefill_i8(
        xn, w_down_i8, s_down, w_up_i8, s_up, lora_rank, hc_count
    )


def rdna_gemm_smallm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """fp16 y = x @ w.T for up to 32 rows through one ticketed split-K kernel."""
    return torch.ops._rocm_C.rdna_gemm_smallm(x, w)


def rdna_gemm_w8a16_smallm(
    x: torch.Tensor,
    w_i8: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact fp16 A x int8 W tiled GEMM for up to 64 rows."""
    return torch.ops._rocm_C.rdna_gemm_w8a16_smallm(x, w_i8, scale, bias)


def rdna_se_gate_up_tile(x, w, w_gate) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared-expert gate_up for 8 < M <= 32: (silu(g) * u, sigmoid gate)."""
    return torch.ops._rocm_C.rdna_se_gate_up_tile(x, w, w_gate)


def rdna_se_gate_up_tile_i8(
    x, w_i8, scale, w_gate
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared-expert W8A16 gate_up tile for M <= 64."""
    return torch.ops._rocm_C.rdna_se_gate_up_tile_i8(x, w_i8, scale, w_gate)


def rdna_se_down_tile(act, w, gate) -> torch.Tensor:
    """Shared-expert down for 8 < M <= 32: gate[m] * (act[m] @ w.T), fp16."""
    return torch.ops._rocm_C.rdna_se_down_tile(act, w, gate)


def rdna_se_down_tile_i8(act, w_i8, scale, gate) -> torch.Tensor:
    """Shared-expert W8A16 down tile for M <= 64."""
    return torch.ops._rocm_C.rdna_se_down_tile_i8(act, w_i8, scale, gate)


def rdna_se_gate_up_silu(x, w, scale, w_gate) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops._rocm_C.rdna_se_gate_up_silu(x, w, scale, w_gate)


def rdna_se_down_gated(act, w, scale, gate) -> torch.Tensor:
    return torch.ops._rocm_C.rdna_se_down_gated(act, w, scale, gate)


def rdna_moe_route_zero(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None,
    zero1: torch.Tensor,
    zero2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """moe_align_block_size for <= 1024 routed entries, plus zero1/zero2 = 0.

    One launch instead of align + count_and_sort + two fills. Invalid ids
    (negative, >= num_experts, or unmapped by ``expert_map``) are skipped.
    The order of tokens inside an expert is the flat index.
    """
    return torch.ops._rocm_C.rdna_moe_route_zero(
        topk_ids, block_size, num_experts, expert_map, zero1, zero2
    )


def rdna_moe_route_zero_stats(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None,
    zero1: torch.Tensor,
    zero2: torch.Tensor,
    is_padding: torch.Tensor | None,
    state: torch.Tensor,
    ring: torch.Tensor | None,
    gseq: torch.Tensor | None,
    hist: torch.Tensor | None,
    owner: torch.Tensor,
    edges: torch.Tensor,
    layer_pos: int,
    sample_mask: int,
    ranks: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``rdna_moe_route_zero`` plus the EPLB load counters, one launch.

    One extra CTA counts the call's expert histogram into ``state`` / ``ring`` /
    ``hist`` (layout: ``rdna_eplb_stats.py``) while CTA 0 routes.
    """
    return torch.ops._rocm_C.rdna_moe_route_zero_stats(
        topk_ids,
        block_size,
        num_experts,
        expert_map,
        zero1,
        zero2,
        is_padding,
        state,
        ring,
        gseq,
        hist,
        owner,
        edges,
        layer_pos,
        sample_mask,
        ranks,
    )


def rdna_eplb_stats(
    topk_ids: torch.Tensor,
    is_padding: torch.Tensor | None,
    state: torch.Tensor,
    ring: torch.Tensor | None,
    gseq: torch.Tensor | None,
    hist: torch.Tensor | None,
    owner: torch.Tensor,
    edges: torch.Tensor,
    layer_pos: int,
    sample_mask: int,
    ranks: int,
    num_experts: int,
) -> None:
    """The EPLB load counters alone (calls the routing CTA does not take)."""
    torch.ops._rocm_C.rdna_eplb_stats(
        topk_ids,
        is_padding,
        state,
        ring,
        gseq,
        hist,
        owner,
        edges,
        layer_pos,
        sample_mask,
        ranks,
        num_experts,
    )


def moe_skinny_int4_decode(
    input: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    act_buf: torch.Tensor,
    output: torch.Tensor,
    group_size: int,
    expert_map: torch.Tensor | None = None,
) -> None:
    """Small-batch W4A16 MoE decode: gate_up+silu*mul then weighted down.

    gfx10x skinny GEMV pair; sequential moe_wna16 packing; symmetric int4
    only. expert_map (int32, EP) is applied in-kernel.
    See csrc/rocm/skinny_gemms_int4.cu and rocm_moe_skinny.py.
    """
    torch.ops._rocm_C.moe_skinny_int4_decode(
        input,
        w13,
        w13_scale,
        w2,
        w2_scale,
        topk_weights,
        topk_ids,
        act_buf,
        output,
        group_size,
        expert_map,
    )


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "wvSplitK_int4_g"):

    @register_fake("_rocm_C::wvSplitK_int4_g")
    def _wvSplitK_int4_g_fake(
        in_a: torch.Tensor,  # packed int4 weight [out_features, K/2]
        in_b: torch.Tensor,  # activation [num_tokens, K]
        in_scale: torch.Tensor,
        in_zero_points: torch.Tensor | None,
        in_bias: torch.Tensor | None,
        CuCount: int,
        group_size: int,
    ) -> torch.Tensor:
        # Kernel returns {in_b.size(0), in_a.size(0)} = [num_tokens, out_features].
        num_tokens = in_b.size(0)
        out_features = in_a.size(0)
        return torch.empty(
            (num_tokens, out_features), dtype=in_b.dtype, device=in_b.device
        )


def mxfp4_w4a8_gemv_rdna3(
    a: torch.Tensor,
    b_q: torch.Tensor,
    b_scale: torch.Tensor,
) -> torch.Tensor:
    # a: [M, K] fp16/bf16 with 1 <= M <= 8; b_q: [N, K/2] uint8 E2M1;
    # b_scale: [N, K/32] uint8 E8M0. Returns [M, N] in a.dtype.
    return torch.ops._rocm_C.mxfp4_w4a8_gemv_rdna3(a, b_q, b_scale)


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "mxfp4_w4a8_gemv_rdna3"
):

    @register_fake("_rocm_C::mxfp4_w4a8_gemv_rdna3")
    def _mxfp4_w4a8_gemv_rdna3_fake(
        a: torch.Tensor,
        b_q: torch.Tensor,
        b_scale: torch.Tensor,
    ) -> torch.Tensor:
        return torch.empty((a.size(0), b_q.size(0)), dtype=a.dtype, device=a.device)


def wvSplitKrc(
    a: torch.Tensor, b: torch.Tensor, cu_count: int, bias: torch.Tensor = None
) -> torch.Tensor:
    return torch.ops._rocm_C.wvSplitKrc(a, b, bias, cu_count)


def wvSplitKQ(
    a: torch.Tensor,
    b: torch.Tensor,
    out_dtype: torch.dtype,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    cu_count: int,
    bias: torch.Tensor = None,
) -> torch.Tensor:
    out = torch.empty((b.shape[0], a.shape[0]), dtype=out_dtype, device=b.device)
    torch.ops._rocm_C.wvSplitKQ(a, b, bias, out, scale_a, scale_b, cu_count)
    return out


# moe
def moe_sum(
    input: torch.Tensor,
    output: torch.Tensor,
    topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
):
    torch.ops._moe_C.moe_sum(input, output, topk_ids, expert_map)


def moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    expert_map: torch.Tensor | None = None,
    scatter_idx: torch.Tensor | None = None,
) -> None:
    if current_platform.is_xpu():
        if scatter_idx is not None:
            raise NotImplementedError("scatter_idx is not supported on XPU")
        torch.ops._moe_C.moe_align_block_size(
            topk_ids,
            num_experts,
            block_size,
            sorted_token_ids,
            experts_ids,
            num_tokens_post_pad,
            expert_map,
        )
        return
    torch.ops._moe_C.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        expert_map,
        scatter_idx,
    )


def fused_globalize_align_block_size(
    topk_idx: torch.Tensor,
    psum: torch.Tensor,
    rank_expert_offset: int,
    global_num_experts: int,
    local_num_experts: int,
    block_size: int,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    scatter_idx: torch.Tensor | None = None,
) -> None:
    torch.ops._moe_C.fused_globalize_align_block_size(
        topk_idx,
        psum,
        rank_expert_offset,
        global_num_experts,
        local_num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        scatter_idx,
    )


def batched_moe_align_block_size(
    max_tokens_per_batch: int,
    block_size: int,
    expert_num_tokens: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
) -> None:
    torch.ops._moe_C.batched_moe_align_block_size(
        max_tokens_per_batch,
        block_size,
        expert_num_tokens,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
    )


def moe_lora_align_block_size(
    topk_ids: torch.Tensor,
    token_lora_mapping: torch.Tensor,
    num_experts: int,
    block_size: int,
    max_loras: int,
    max_num_tokens_padded: int,
    max_num_m_blocks: int,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    adapter_enabled: torch.Tensor,
    lora_ids: torch.Tensor,
    expert_map: torch.Tensor | None = None,
) -> None:
    torch.ops._moe_C.moe_lora_align_block_size(
        topk_ids,
        token_lora_mapping,
        num_experts,
        block_size,
        max_loras,
        max_num_tokens_padded,
        max_num_m_blocks,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        adapter_enabled,
        lora_ids,
        expert_map,
    )


def moe_wna16_gemm(
    input: torch.Tensor,
    output: torch.Tensor,
    b_qweight: torch.Tensor,
    b_scales: torch.Tensor,
    b_qzeros: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    top_k: int,
    BLOCK_SIZE_M: int,
    BLOCK_SIZE_N: int,
    BLOCK_SIZE_K: int,
    bit: int,
) -> torch.Tensor:
    if not current_platform.is_cuda():
        raise NotImplementedError(
            "The optimized moe_wna16_gemm kernel is only available on CUDA platforms"
        )
    torch.ops._moe_C.moe_wna16_gemm(
        input,
        output,
        b_qweight,
        b_scales,
        b_qzeros,
        topk_weights,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        top_k,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        bit,
    )


def lut_b_moe_gemm_supported() -> bool:
    """Whether the Rubin (SM107) LUT-B MoE GEMM was compiled."""
    return current_platform.is_cuda() and hasattr(torch.ops._moe_C, "lut_b_moe_gemm")


def lut_b_moe_gemm(
    a: torch.Tensor,
    a_scales: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    topk_weights: torch.Tensor | None,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
) -> None:
    """Grouped GEMM of MXFP8 activations with LUT-B expert weights.

    ``c[i] = a[sorted_token_ids[i] // top_k] @ W[expert].T`` for each routed
    row ``i`` (scaled by ``topk_weights[i]`` when given), using routing
    aligned to blocks of 128 by ``moe_align_block_size``. ``b`` holds the
    weights in the kernel tile layout from ``lut_b_to_sm107_tiles``.
    """
    torch.ops._moe_C.lut_b_moe_gemm(
        a,
        a_scales,
        b,
        c,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
    )


def fp32_router_gemm(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
) -> torch.Tensor:
    output = torch.empty(
        hidden_states.shape[0],
        router_weight.shape[0],
        device=hidden_states.device,
        dtype=torch.float32,
    )
    torch.ops._C.fp32_router_gemm(output, hidden_states, router_weight)
    return output


def topk_softmax(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    e_score_correction_bias: torch.Tensor | None = None,
    is_padding: torch.Tensor | None = None,
) -> None:
    torch.ops._moe_C.topk_softmax(
        topk_weights,
        topk_ids,
        token_expert_indices,
        gating_output,
        renormalize,
        e_score_correction_bias,
        is_padding,
    )


def topk_sigmoid(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    e_score_correction_bias: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
    is_padding: torch.Tensor | None = None,
) -> None:
    torch.ops._moe_C.topk_sigmoid(
        topk_weights,
        topk_ids,
        token_expert_indices,
        gating_output,
        renormalize,
        e_score_correction_bias,
        routed_scaling_factor,
        is_padding,
    )


def muse_spark_routing(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    logits: torch.Tensor,
    bias: torch.Tensor,
    multiplier: float,
    route_scale: float,
    division_eps: float,
    is_padding: torch.Tensor | None = None,
) -> None:
    torch.ops._moe_C.muse_spark_routing(
        topk_weights,
        topk_ids,
        logits,
        bias,
        multiplier,
        route_scale,
        division_eps,
        is_padding,
    )


def topk_hash_softplus_sqrt(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    routed_scaling_factor: float = 1.0,
    e_score_correction_bias: torch.Tensor | None = None,
    input_tokens: torch.Tensor | None = None,
    hash_indices_table: torch.Tensor | None = None,
    is_padding: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
) -> None:
    torch.ops._moe_C.topk_softplus_sqrt(
        topk_weights,
        topk_indices,
        token_expert_indices,
        gating_output,
        renormalize,
        routed_scaling_factor,
        e_score_correction_bias,
        input_tokens,
        hash_indices_table,
        is_padding,
        bias_vl,
        image_sentinel_lo,
    )


def grouped_topk(
    scores: torch.Tensor,
    num_expert_group: int,
    topk_group: int,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    bias: torch.Tensor,
    scoring_func: int = 0,
    is_padding: torch.Tensor | None = None,
):
    """Perform grouped top-k routing for mixture of experts.

    Args:
        scores: Raw inputs (logits if scoring_func=1, scores if scoring_func=0)
        num_expert_group: Number of expert groups
        topk_group: Number of groups to select
        topk: Number of experts to select per token
        renormalize: Whether to renormalize the output weights
        routed_scaling_factor: Scaling factor for routing weights
        bias: Bias tensor (e_score_correction_bias). Always fused in kernel.
        scoring_func: 0=none (no activation), 1=sigmoid
        is_padding: Optional CUDA token mask; padded rows get zero weights and -1 IDs.

    """
    if not (current_platform.is_cuda() or current_platform.is_xpu()):
        raise NotImplementedError(
            "The fused grouped_topk kernel is only available on CUDA and XPU platforms"
        )
    if scores.shape[0] == 0:
        return (
            scores.new_empty((0, topk), dtype=torch.float32),
            scores.new_empty((0, topk), dtype=torch.int32),
        )
    # XPU provides its own operator with the original eight-argument schema.
    if current_platform.is_xpu():
        if is_padding is not None:
            raise NotImplementedError("Fused grouped padding is only supported on CUDA")
        return torch.ops._moe_C.grouped_topk(
            scores,
            num_expert_group,
            topk_group,
            topk,
            renormalize,
            routed_scaling_factor,
            bias,
            scoring_func,
        )
    return torch.ops._moe_C.grouped_topk(
        scores,
        num_expert_group,
        topk_group,
        topk,
        renormalize,
        routed_scaling_factor,
        bias,
        scoring_func,
        is_padding,
    )


if hasattr(torch.ops, "_moe_C") and hasattr(torch.ops._moe_C, "grouped_topk"):

    @register_fake("_moe_C::grouped_topk")
    def _grouped_topk_fake(
        scores: torch.Tensor,
        num_expert_group: int,
        topk_group: int,
        topk: int,
        renormalize: bool,
        routed_scaling_factor: float,
        bias: torch.Tensor,
        scoring_func: int = 0,
        is_padding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = scores.size(0)
        return (
            scores.new_empty((num_tokens, topk), dtype=torch.float32),
            scores.new_empty((num_tokens, topk), dtype=torch.int32),
        )


def moe_wna16_marlin_gemm(
    input: torch.Tensor,
    output: torch.Tensor | None,
    b_qweight: torch.Tensor,
    b_bias: torch.Tensor | None,
    b_scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    b_qzeros: torch.Tensor | None,
    workspace: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_past_padded: torch.Tensor,
    topk_weights: torch.Tensor,
    moe_block_size: int,
    top_k: int,
    mul_topk_weights: bool,
    b_q_type: ScalarType,
    size_m: int,
    size_n: int,
    size_k: int,
    use_atomic_add: bool,
    use_fp32_reduce: bool,
    is_zp_float: bool,
    thread_k: int = -1,
    thread_n: int = -1,
    blocks_per_sm: int = -1,
) -> torch.Tensor:
    return torch.ops._moe_C.moe_wna16_marlin_gemm(
        input,
        output,
        b_qweight,
        b_bias,
        b_scales,
        global_scale,
        b_qzeros,
        workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_past_padded,
        topk_weights,
        moe_block_size,
        top_k,
        mul_topk_weights,
        b_q_type.id,
        size_m,
        size_n,
        size_k,
        use_atomic_add,
        use_fp32_reduce,
        is_zp_float,
        thread_k,
        thread_n,
        blocks_per_sm,
    )


if hasattr(torch.ops, "_moe_C") and hasattr(torch.ops._moe_C, "moe_wna16_marlin_gemm"):

    @register_fake("_moe_C::moe_wna16_marlin_gemm")
    def moe_wna16_marlin_gemm_fake(
        input: torch.Tensor,
        output: torch.Tensor | None,
        b_qweight: torch.Tensor,
        b_bias: torch.Tensor | None,
        b_scales: torch.Tensor,
        global_scale: torch.Tensor | None,
        b_qzeros: torch.Tensor | None,
        workspace: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_past_padded: torch.Tensor,
        topk_weights: torch.Tensor,
        moe_block_size: int,
        top_k: int,
        mul_topk_weights: bool,
        b_q_type: ScalarType,
        size_m: int,
        size_n: int,
        size_k: int,
        use_atomic_add: bool,
        use_fp32_reduce: bool,
        is_zp_float: bool,
    ):
        return torch.empty(
            (size_m * top_k, size_n), dtype=input.dtype, device=input.device
        )


def reshape_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    interleaved_v: bool = False,
) -> None:
    torch.ops._C_cache_ops.reshape_and_cache(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        kv_cache_dtype,
        k_scale,
        v_scale,
        interleaved_v,
    )


def reshape_and_cache_flash(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        kv_cache_dtype,
        k_scale,
        v_scale,
    )


def reshape_and_cache_int4_fp16_rdna2(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    use_rht: bool | None = None,
) -> None:
    """Write K/V into a packed INT4 + half2(scale, min) KV cache.

    ``cache`` is the ``[2, pages, slots, heads, record_bytes]`` view of the
    packed cache; the writer quantizes each record to INT4 (with optional
    Wave32 RHT on Key) and stores per-32-channel metadata in the record tail.
    """
    if use_rht is None:
        from vllm.v1.attention.ops.int4_fp16_kv_layout import int4_kv_rht_enabled

        use_rht = int4_kv_rht_enabled()
    torch.ops._rocm_C.reshape_and_cache_int4_fp16_rdna2(
        key,
        value,
        cache,
        slot_mapping,
        use_rht,
    )


def reshape_and_cache_int8_fp16_rdna2(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write K/V into a packed asymmetric INT8 + half2(scale, zero) KV cache."""
    torch.ops._rocm_C.reshape_and_cache_int8_fp16_rdna2(
        key,
        value,
        cache,
        slot_mapping,
    )


def fused_qknorm_rope_cache(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    norm_weight_bias: float = 0.0,
    kv_cache_dtype: str = "auto",
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse per-head RMSNorm, partial NeoX RoPE and KV insertion.

    Norm weights may be FP32 independently of QKV. A zero rotary dimension
    skips RoPE; norm outputs are rounded to QKV dtype before rotation.
    """
    if rotary_dim < 0 or rotary_dim > head_dim or rotary_dim % 8:
        raise ValueError("rotary_dim must be a multiple of 8 in [0, head_dim]")
    q = qkv.new_empty((qkv.shape[0], num_q_heads * head_dim))
    k = qkv.new_empty((qkv.shape[0], num_kv_heads * head_dim))
    v = torch.empty_like(k)
    cos, sin = cos_sin_cache.chunk(2, dim=-1)
    torch.ops._C.fused_qknorm_rope_cache(
        q,
        k,
        v,
        qkv,
        q_weight,
        k_weight,
        cos,
        sin,
        positions,
        slot_mapping,
        key_cache,
        value_cache,
        head_dim,
        num_q_heads,
        num_kv_heads,
        rotary_dim // 2,
        eps,
        norm_weight_bias,
        kv_cache_dtype,
        k_scale,
        v_scale,
    )
    return q, k, v


def fused_muse_spark_qknorm_rope_kv_insert(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    cos_sin_cache: torch.Tensor | None = None,
    rotary_dim: int = 0,
    slot_mapping: torch.Tensor | None = None,
    kv_cache: torch.Tensor | None = None,
    block_size: int = 0,
    kv_cache_dtype: str = "auto",
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    q_fp8_out: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
) -> None:
    """In-place weightless QK RMSNorm + GPT-J RoPE, optionally writing k/v to cache.

    When ``kv_cache`` is given, the caller must skip the attention layer's own KV write.
    With ``q_fp8_out``, write scaled E4M3 Q there instead of rewriting Q in ``qkv``.
    """
    torch.ops._C.fused_muse_spark_qknorm_rope_kv_insert(
        qkv,
        positions,
        num_heads,
        num_kv_heads,
        head_dim,
        eps,
        cos_sin_cache,
        rotary_dim,
        slot_mapping,
        kv_cache,
        block_size,
        kv_cache_dtype,
        k_scale,
        v_scale,
        q_fp8_out,
        q_scale,
    )


def fused_minimax_m3_qknorm_rope_kv_insert(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    rotary_dim: int,
    eps: float,
    index_q_norm_weight: torch.Tensor | None = None,
    index_k_norm_weight: torch.Tensor | None = None,
    num_index_heads: int = 0,
    slot_mapping: torch.Tensor | None = None,
    index_slot_mapping: torch.Tensor | None = None,
    kv_cache: torch.Tensor | None = None,
    index_cache: torch.Tensor | None = None,
    block_size: int = 0,
    q_out: torch.Tensor | None = None,
    index_q_out: torch.Tensor | None = None,
    kv_cache_dtype: str = "auto",
    skip_index_branch: bool = False,
    q_fp8_out: torch.Tensor | None = None,
    q_fp8_scale: float = 1.0,
    kv_k_scale: torch.Tensor | None = None,
    kv_v_scale: torch.Tensor | None = None,
    write_qkv: bool = True,
) -> None:
    """Fused MiniMax-M3 attention pre-processing (in-place).

    Applies Gemma RMSNorm + partial NeoX RoPE to ``qkv`` in place. ``qkv`` is a
    single fused tensor:

    - dense layer (``num_index_heads == 0``): ``[q | k | v]``;
    - sparse layer (``num_index_heads > 0``): ``[q | k | v | index_q |
      index_k]`` — the index branch is read straight out of ``qkv``.

    When ``kv_cache`` is given, also scatter-inserts the normed/roped k & v
    into the paged KV cache by ``slot_mapping`` and, on sparse layers, the
    index key into ``index_cache`` by ``index_slot_mapping``.
    ``kv_cache_dtype`` selects the cache storage/conversion path; a dense
    layer's insert stores exactly what ``reshape_and_cache_flash`` would with
    unit k/v scales. If ``index_slot_mapping`` is omitted, ``slot_mapping`` is
    used for both caches.

    If ``q_out`` / ``index_q_out`` (contiguous ``[N, nq*128]`` / ``[N,
    niq*128]``) are given, the normed/roped q / index_q are written there
    instead of in place — folding the de-interleave into this kernel's store so
    callers skip a separate ``.contiguous()`` copy before the SM100 sparse
    attention's flat TMA descriptor.

    If ``q_fp8_out`` is given, the same normalized q is also written in FP8
    E4M3 using ``q_fp8_scale`` as its dequantization scale. Without ``q_out``,
    q is then written only in FP8 and the q slice of ``qkv`` is left as is.

    ``kv_cache_dtype="nvfp4"`` quantizes k/v into the packed HND
    ``[num_blocks, 2 * num_kv_heads, block_size, 72]`` uint8 cache using the
    device dequantization scales ``kv_k_scale``/``kv_v_scale``. Slot
    ``2 * head + side`` (K = 0, V = 1) holds that head's E2M1 data followed by
    its E4M3 block scales, so every head is one contiguous run of the page.

    When ``skip_index_branch`` is true, sparse rows still keep their packed
    ``[index_q | index_k]`` tail, but the kernel only processes the main q/k/v
    branches and main KV cache. This is used by MiniMax-M3 index-topk reuse
    layers that consume top-k block ids selected by an earlier sparse layer.

    ``write_qkv=False`` needs ``q_fp8_out`` without ``q_out``, for callers that
    read only the FP8 q, ``index_q_out`` and the caches: k and index_k need not
    be rewritten in ``qkv``. The persistent kernel (SM80+, ``rotary_dim`` 64)
    skips those stores; the fallback kernel may still make them.
    """
    torch.ops._C.fused_minimax_m3_qknorm_rope_kv_insert(
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        num_heads,
        num_kv_heads,
        rotary_dim,
        eps,
        index_q_norm_weight,
        index_k_norm_weight,
        num_index_heads,
        slot_mapping,
        index_slot_mapping,
        kv_cache,
        index_cache,
        block_size,
        q_out,
        index_q_out,
        kv_cache_dtype,
        skip_index_branch,
        q_fp8_out,
        q_fp8_scale,
        kv_k_scale,
        kv_v_scale,
        write_qkv,
    )


def fused_minimax_m3_dspark_context_kv(
    all_kv: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_offsets: torch.Tensor,
    k_scale: torch.Tensor,
    scale_offsets: torch.Tensor,
    rotary_dim: int,
    eps: float,
    kv_cache_dtype: str,
) -> None:
    """Store the MiniMax-M3 DSpark draft's context K/V for every layer.

    ``all_kv`` ``[N, L, 2, nkv, 128]`` holds each layer's K and V. K gets the
    layer's Gemma RMSNorm (``k_norm_weight[L, 128]``) and partial NeoX RoPE;
    both are stored like ``reshape_and_cache_flash`` into the layers' caches.
    Layer ``l``'s cache is ``kv_cache`` (layer 0, ``[nb, nkv, bs, 2 * 128]``)
    shifted by ``cache_offsets[l]`` elements; its fp8 k/v scales are
    ``k_scale`` (layer 0's) shifted by ``scale_offsets[0, l]`` /
    ``scale_offsets[1, l]`` floats. Slots < 0 are skipped.
    """
    torch.ops._C.fused_minimax_m3_dspark_context_kv(
        all_kv,
        k_norm_weight,
        cos_sin_cache,
        positions,
        slot_mapping,
        kv_cache,
        cache_offsets,
        k_scale,
        scale_offsets,
        rotary_dim,
        eps,
        kv_cache_dtype,
    )


def fused_kda_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor | None = None,
    lower_bound: float | None = None,
    output_gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-5,
) -> torch.Tensor:
    if out is None:
        out = torch.empty(
            1,
            x.shape[0],
            raw_g.shape[2],
            raw_g.shape[3],
            dtype=x.dtype,
            device=x.device,
        )
    torch.ops._C.fused_kda_decode(
        x,
        weight,
        bias,
        conv_state,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        state_indices,
        state,
        out,
        lower_bound,
        output_gate,
        norm_weight,
        norm_eps,
    )
    return out


def fused_gdn_decode_post_conv_mtp(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    state: torch.Tensor,
    output_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor | None = None,
    scale: float = 128**-0.5,
    norm_eps: float = 1e-5,
    output_gate_activation: str = "silu",
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(output_gate)
    torch.ops._C.fused_gdn_decode_post_conv_mtp(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        state_indices,
        cu_seqlens,
        num_accepted_tokens,
        state,
        output_gate,
        norm_weight,
        out,
        scale,
        norm_eps,
        output_gate_activation,
    )
    return out


def concat_and_cache_mla(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str,
    scale: torch.Tensor,
    skip_scale: bool = False,
) -> None:
    torch.ops._C_cache_ops.concat_and_cache_mla(
        kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale, skip_scale
    )


def concat_and_cache_mla_grouped(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache_ptrs: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    block_stride: int,
    entry_stride: int,
    kv_scales: torch.Tensor | None = None,
    kv_cache_dtype: str = "auto",
) -> None:
    torch.ops._C_cache_ops.concat_and_cache_mla_grouped(
        kv_c,
        k_pe,
        kv_cache_ptrs,
        slot_mapping,
        block_size,
        block_stride,
        entry_stride,
        kv_scales,
        kv_cache_dtype,
    )


def kimi_k3_attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
) -> torch.Tensor:
    output = torch.empty_like(prefix)
    torch.ops._C.kimi_k3_attn_res(
        prefix,
        delta,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        output,
        num_blocks,
        block_write_idx,
        eps,
        output_norm_eps,
    )
    return output


def concat_and_cache_mla_rope_fused(
    positions: torch.Tensor,
    q_pe: torch.Tensor,
    k_pe: torch.Tensor,
    kv_c: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    slot_mapping: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_cache_dtype: str,
    kv_cache_scale: torch.Tensor,
) -> None:
    torch.ops._C_cache_ops.concat_and_cache_mla_rope_fused(
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        is_neox,
        slot_mapping,
        kv_cache,
        kv_cache_dtype,
        kv_cache_scale,
    )


def swap_blocks(
    src: torch.Tensor,
    dst: torch.Tensor,
    block_size_in_bytes: int,
    block_mapping: torch.Tensor,
) -> None:
    """Copy specific blocks from one tensor to another.

    This method assumes each of the two input tensors is composed of
    consecutive contiguous blocks, of size block_size_in_bytes.
    i.e. the memory layout for each tensor is:
    [block0] [block1] ... [block N]

    block_mapping determines the subset of blocks to copy of the source tensor,
    and their matching destination block number on the destination tensor.
    block_mapping is expected to be a tensor of shape (num_blocks_to_copy, 2)
    where each block_mapping[i] represents a single copy operation, copying
    block `block_mapping[i][0]` from the source tensor
    to block `block_mapping[i][1]` on the destination tensor.
    block_mapping should have dtype int64.

    The source and the destination tensors can be either on cpu or gpu,
    but not both on cpu.
    the block mapping tensor must on cpu.
    """
    torch.ops._C_cache_ops.swap_blocks(src, dst, block_size_in_bytes, block_mapping)


def swap_blocks_batch(
    src_ptrs: torch.Tensor,
    dst_ptrs: torch.Tensor,
    sizes: torch.Tensor,
    is_src_access_order_any: bool = False,
) -> None:
    """Batch version of swap_blocks: submit all copies in a single driver call.

    Each entry specifies a raw pointer copy: src_ptrs[i] -> dst_ptrs[i]
    of sizes[i] bytes. All three tensors must be CPU tensors with the
    platform-appropriate pointer dtype: int64 on CUDA/ROCm (required by
    cache_kernels.cu) and uint64 on XPU (required by the XPU DMA engine).
    On CUDA 12.8+ this uses cuMemcpyBatchAsync for minimal submission
    overhead; on older CUDA it falls back to a loop of cudaMemcpyAsync.

    is_src_access_order_any: if True, pass CU_MEMCPY_SRC_ACCESS_ORDER_ANY to
        cuMemcpyBatchAsync, letting the DMA engine prefetch source bytes
        out of stream order. Only safe when no GPU stream is concurrently
        writing to the source. Defaults to False (STREAM ordering), which
        is always safe.
    """
    if current_platform.is_xpu():
        torch.ops._C_cache_ops.swap_blocks_batch(src_ptrs, dst_ptrs, sizes)
    else:
        torch.ops._C_cache_ops.swap_blocks_batch(
            src_ptrs, dst_ptrs, sizes, is_src_access_order_any
        )


def convert_fp8(
    output: torch.Tensor, input: torch.Tensor, scale: float = 1.0, kv_dtype: str = "fp8"
) -> None:
    torch.ops._C_cache_ops.convert_fp8(output, input, scale, kv_dtype)


def gather_and_maybe_dequant_cache(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    token_to_seq: torch.Tensor,
    num_tokens: int,
    kv_cache_dtype: str,
    scale: torch.Tensor,
    seq_starts: torch.Tensor | None = None,
) -> None:
    torch.ops._C_cache_ops.gather_and_maybe_dequant_cache(
        src_cache,
        dst,
        block_table,
        cu_seq_lens,
        token_to_seq,
        num_tokens,
        kv_cache_dtype,
        scale,
        seq_starts,
    )


def cp_gather_cache(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    batch_size: int,
    seq_starts: torch.Tensor | None = None,
) -> None:
    torch.ops._C_cache_ops.cp_gather_cache(
        src_cache, dst, block_table, cu_seq_lens, batch_size, seq_starts
    )


def cp_gather_and_upconvert_fp8_kv_cache(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    workspace_starts: torch.Tensor,
    batch_size: int,
    seq_starts: torch.Tensor | None = None,
    host_cache: torch.Tensor | None = None,
    host_row_ids: torch.Tensor | None = None,
    device_row_ids: torch.Tensor | None = None,
) -> None:
    """Gather and upconvert FP8 KV cache to BF16 workspace.

    Args:
        src_cache: FP8 KV cache [num_blocks, block_size, 656]
        dst: BF16 output workspace [total_tokens, 576]
        block_table: Block indices [num_reqs, max_blocks]
        workspace_starts: Workspace start offsets [num_reqs]
        batch_size: Number of requests
        seq_starts: Optional source sequence offsets [num_reqs]
        host_cache: Optional pinned host rows used for non-resident entries
        host_row_ids: Host source row for each remapped cache row
        device_row_ids: Device source row, or -1, for each remapped cache row

    """
    torch.ops._C_cache_ops.cp_gather_and_upconvert_fp8_kv_cache(
        src_cache,
        dst,
        block_table,
        workspace_starts,
        batch_size,
        seq_starts,
        host_cache,
        host_row_ids,
        device_row_ids,
    )


def cp_gather_and_upconvert_nvfp4_kv_cache(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    workspace_starts: torch.Tensor,
    batch_size: int,
    seq_starts: torch.Tensor | None = None,
) -> None:
    """Gather and upconvert an nvfp4_ds_mla KV cache to a BF16 workspace.

    Args:
        src_cache: NVFP4 KV cache [num_blocks, block_size, 352] (uint8)
        dst: BF16 output workspace [total_tokens, 576]
        block_table: Block indices [num_reqs, max_blocks]
        workspace_starts: Workspace start offsets [num_reqs]
        batch_size: Number of requests
        seq_starts: Per-request token offset into the context to start
            reading from [num_reqs]; None reads from the first token.

    """
    torch.ops._C_cache_ops.cp_gather_and_upconvert_nvfp4_kv_cache(
        src_cache,
        dst,
        block_table,
        workspace_starts,
        batch_size,
        seq_starts,
    )


def concat_mla_q(
    ql_nope: torch.Tensor,
    q_pe: torch.Tensor,
    q_out: torch.Tensor,
) -> None:
    """Concatenate query nope and rope for MLA/DSA attention.

    Args:
        ql_nope: Query nope component [num_tokens, num_heads, nope_dim]
        q_pe: Query rope component [num_tokens, num_heads, rope_dim]
        q_out: Output tensor [num_tokens, num_heads, nope_dim + rope_dim]

    """
    torch.ops._C_cache_ops.concat_mla_q(ql_nope, q_pe, q_out)


def indexer_k_quant_and_cache(
    k: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    quant_block_size: int,
    kv_cache_dtype: str,
) -> None:
    torch.ops._C_cache_ops.indexer_k_quant_and_cache(
        k, kv_cache, slot_mapping, quant_block_size, kv_cache_dtype
    )


def top_k_per_row_prefill(
    logits: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    raw_topk_indices: torch.Tensor,
    num_rows: int,
    stride0: int,
    stride1: int,
    topk_tokens: int,
) -> None:
    torch.ops._C.top_k_per_row_prefill(
        logits,
        cu_seqlen_ks,
        cu_seqlen_ke,
        raw_topk_indices,
        num_rows,
        stride0,
        stride1,
        topk_tokens,
    )


def top_k_per_row_decode(
    logits: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor,
    raw_topk_indices: torch.Tensor,
    num_rows: int,
    stride0: int,
    stride1: int,
    topk_tokens: int,
) -> None:
    torch.ops._C.top_k_per_row_decode(
        logits,
        next_n,
        seq_lens,
        raw_topk_indices,
        num_rows,
        stride0,
        stride1,
        topk_tokens,
    )


def cp_gather_indexer_k_quant_cache(
    kv_cache: torch.Tensor,
    dst_k: torch.Tensor,
    dst_scale: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
) -> None:
    torch.ops._C_cache_ops.cp_gather_indexer_k_quant_cache(
        kv_cache, dst_k, dst_scale, block_table, cu_seq_lens
    )


def get_device_attribute(attribute: int, device: int) -> int:
    return torch.ops._C_cuda_utils.get_device_attribute(attribute, device)


def get_max_shared_memory_per_block_device_attribute(device: int) -> int:
    # ruff: noqa: E501
    return torch.ops._C_cuda_utils.get_max_shared_memory_per_block_device_attribute(
        device
    )


# custom ar
def init_custom_ar(
    ipc_tensors: list[torch.Tensor],
    rank_data: torch.Tensor,
    rank: int,
    fully_connected: bool,
) -> int:
    return torch.ops._C_custom_ar.init_custom_ar(
        ipc_tensors, rank_data, rank, fully_connected
    )


def all_reduce(
    fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    reg_buffer: int,
    reg_buffer_sz_bytes: int,
) -> None:
    torch.ops._C_custom_ar.all_reduce(fa, inp, out, reg_buffer, reg_buffer_sz_bytes)


def custom_all_gather(
    fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    reg_buffer: int,
    reg_buffer_sz_bytes: int,
) -> None:
    torch.ops._C_custom_ar.custom_all_gather(
        fa, inp, out, reg_buffer, reg_buffer_sz_bytes
    )


def mnnvl_lamport_all_gather(
    fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    local_buffer: int,
    multicast_buffer: int,
    epoch_buffer: int,
    stage_sz_bytes: int,
) -> None:
    torch.ops._C_custom_ar.mnnvl_lamport_all_gather(
        fa,
        inp,
        out,
        local_buffer,
        multicast_buffer,
        epoch_buffer,
        stage_sz_bytes,
    )


def custom_reduce_scatter(
    fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    reg_buffer: int,
    reg_buffer_sz_bytes: int,
) -> None:
    torch.ops._C_custom_ar.custom_reduce_scatter(
        fa, inp, out, reg_buffer, reg_buffer_sz_bytes
    )


def mnnvl_lamport_reduce_scatter(
    fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    local_buffer: int,
    epoch_buffer: int,
    stage_sz_bytes: int,
) -> None:
    torch.ops._C_custom_ar.mnnvl_lamport_reduce_scatter(
        fa, inp, out, local_buffer, epoch_buffer, stage_sz_bytes
    )


def mnnvl_multimem_reduce_scatter(
    fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    local_buffer: int,
    multicast_buffer: int,
    stage_sz_bytes: int,
    block_limit: int,
) -> None:
    torch.ops._C_custom_ar.mnnvl_multimem_reduce_scatter(
        fa,
        inp,
        out,
        local_buffer,
        multicast_buffer,
        stage_sz_bytes,
        block_limit,
    )


def dispose(fa: int) -> None:
    torch.ops._C_custom_ar.dispose(fa)


def meta_size() -> int:
    return torch.ops._C_custom_ar.meta_size()


def register_buffer(fa: int, ipc_tensors: list[int]) -> None:
    return torch.ops._C_custom_ar.register_buffer(fa, ipc_tensors)


def get_graph_buffer_ipc_meta(fa: int) -> tuple[list[int], list[int]]:
    return torch.ops._C_custom_ar.get_graph_buffer_ipc_meta(fa)


def register_graph_buffers(
    fa: int, handles: list[list[int]], offsets: list[list[int]]
) -> None:
    torch.ops._C_custom_ar.register_graph_buffers(fa, handles, offsets)


def allocate_shared_buffer_and_handle(size: int) -> tuple[int, torch.Tensor]:
    return torch.ops._C_custom_ar.allocate_shared_buffer_and_handle(size)


def open_mem_handle(mem_handle: torch.Tensor):
    return torch.ops._C_custom_ar.open_mem_handle(mem_handle)


def free_shared_buffer(ptr: int) -> None:
    torch.ops._C_custom_ar.free_shared_buffer(ptr)


# quick all reduce
def init_custom_qr(rank: int, world_size: int, qr_max_size: int | None = None) -> int:
    return torch.ops._C_custom_ar.init_custom_qr(rank, world_size, qr_max_size)


def qr_destroy(fa: int) -> None:
    torch.ops._C_custom_ar.qr_destroy(fa)


def qr_all_reduce(
    fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    quant_level: int,
    cast_bf2half: bool = False,
) -> None:
    torch.ops._C_custom_ar.qr_all_reduce(fa, inp, out, quant_level, cast_bf2half)


def qr_get_handle(fa: int) -> torch.Tensor:
    return torch.ops._C_custom_ar.qr_get_handle(fa)


def qr_open_handles(fa: int, handles: list[torch.Tensor]) -> None:
    return torch.ops._C_custom_ar.qr_open_handles(fa, handles)


def qr_max_size() -> int:
    return torch.ops._C_custom_ar.qr_max_size()


def sm100_cutlass_mla_decode(
    out: torch.Tensor,
    lse: torch.Tensor,
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_c_and_k_pe_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    workspace: torch.Tensor,
    scale: float,
    num_kv_splits: int,
) -> torch.Tensor:
    torch.ops._C.sm100_cutlass_mla_decode(
        out,
        lse,
        q_nope,
        q_pe,
        kv_c_and_k_pe_cache,
        seq_lens,
        page_table,
        workspace,
        scale,
        num_kv_splits,
    )
    return out


def sm100_cutlass_mla_get_workspace_size(
    max_seq_len: int, num_batches: int, sm_count: int, num_kv_splits: int
) -> int:
    return torch.ops._C.sm100_cutlass_mla_get_workspace_size(
        max_seq_len, num_batches, sm_count, num_kv_splits
    )


def dsv3_fused_a_gemm(
    output: torch.Tensor,
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    enable_pdl: bool = False,
) -> None:
    """Low-latency fused-A-style GEMM (SM 9.0+, BF16, 1-16 tokens).

    Computes ``output = mat_a @ mat_b`` for the compiled Kimi K3 and
    DeepSeek V3 projection shapes. ``mat_a`` and ``output`` are row-major;
    ``mat_b`` is the column-major transposed weight. ``enable_pdl`` permits
    programmatic dependent launch for callers that have validated it.

    Requires SM 9.0+.
    """
    torch.ops._C.dsv3_fused_a_gemm(output, mat_a, mat_b, enable_pdl)


def hadacore_transform(x: torch.Tensor, inplace: bool = True) -> torch.Tensor:
    """Perform Hadamard transforms using [Hadacore](https://arxiv.org/abs/2412.08832)
    kernels. Note that these kernels exploit the recursive properties of
    Sylvester Hadamards, and therefore do not require transform weight data

    Note that sylvester hadamard transforms are also symmetric, which means that
    this function is also applies the (transpose <=> inverse) transform.

    Args:
        x: value to be transformed inplace
        inplace: modify value in place

    Returns:
        value after transformation

    """
    return torch.ops._C.hadacore_transform(x, inplace)


if hasattr(torch.ops._C, "hadacore_transform"):

    @register_fake("_C::hadacore_transform")
    def _hadacore_transform_fake(x: torch.Tensor, inplace: bool) -> torch.Tensor:
        return torch.empty_like(x) if not inplace else x


if hasattr(torch.ops._C, "minimax_allreduce_rms_qk"):

    @register_fake("_C::minimax_allreduce_rms_qk")
    def _minimax_allreduce_rms_qk_fake(
        qkv: torch.Tensor,
        norm_weight_q: torch.Tensor,
        norm_weight_k: torch.Tensor,
        workspace: torch.Tensor,
        q_size: int,
        kv_size: int,
        rank: int,
        nranks: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        token_num = qkv.shape[0]
        return (
            torch.empty([token_num, q_size], dtype=qkv.dtype, device=qkv.device),
            torch.empty([token_num, kv_size], dtype=qkv.dtype, device=qkv.device),
        )


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "moe_nvfp4_gemm_rdna2"):

    @register_fake("_rocm_C::moe_nvfp4_gemm_rdna2")
    def _moe_nvfp4_gemm_rdna2_fake(
        a: torch.Tensor,
        c: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_scales: torch.Tensor,
        b_globals: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        top_k: int,
        block_size_m: int,
        mul_topk_weight: bool,
        output_topk: int,
    ) -> None:
        return


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "moe_mxfp8_gemm_rdna2"):

    @register_fake("_rocm_C::moe_mxfp8_gemm_rdna2")
    def _moe_mxfp8_gemm_rdna2_fake(
        a: torch.Tensor,
        c: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_scales: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        top_k: int,
        block_size_m: int,
        mul_topk_weight: bool,
        output_topk: int,
    ) -> None:
        return


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "moe_nvfp4_gemm_hybrid_rdna2"
):

    @register_fake("_rocm_C::moe_nvfp4_gemm_hybrid_rdna2")
    def _moe_nvfp4_gemm_hybrid_rdna2_fake(
        a: torch.Tensor,
        c: torch.Tensor,
        dev_q_weight: torch.Tensor,
        dev_scales: torch.Tensor,
        dev_globals: torch.Tensor,
        host_q_weight: torch.Tensor,
        host_scales: torch.Tensor,
        host_globals: torch.Tensor,
        resident_map: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        top_k: int,
        block_size_m: int,
        mul_topk_weight: bool,
        output_topk: int,
    ) -> None:
        return


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "moe_nvfp4_gemm_swiglu_hybrid_rdna2"
):

    @register_fake("_rocm_C::moe_nvfp4_gemm_swiglu_hybrid_rdna2")
    def _moe_nvfp4_gemm_swiglu_hybrid_rdna2_fake(
        gate_up: torch.Tensor,
        c: torch.Tensor,
        dev_q_weight: torch.Tensor,
        dev_scales: torch.Tensor,
        dev_globals: torch.Tensor,
        host_q_weight: torch.Tensor,
        host_scales: torch.Tensor,
        host_globals: torch.Tensor,
        resident_map: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        top_k: int,
        block_size_m: int,
        mul_topk_weight: bool,
        output_topk: int,
        gate_cap: float,
        up_cap: float,
    ) -> None:
        return


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "moe_mxfp8_gemm_hybrid_rdna2"
):

    @register_fake("_rocm_C::moe_mxfp8_gemm_hybrid_rdna2")
    def _moe_mxfp8_gemm_hybrid_rdna2_fake(
        a: torch.Tensor,
        c: torch.Tensor,
        dev_q_weight: torch.Tensor,
        dev_scales: torch.Tensor,
        host_q_weight: torch.Tensor,
        host_scales: torch.Tensor,
        resident_map: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        top_k: int,
        block_size_m: int,
        mul_topk_weight: bool,
        output_topk: int,
    ) -> None:
        return


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "moe_mxfp8_gemm_swiglu_hybrid_rdna2"
):

    @register_fake("_rocm_C::moe_mxfp8_gemm_swiglu_hybrid_rdna2")
    def _moe_mxfp8_gemm_swiglu_hybrid_rdna2_fake(
        gate_up: torch.Tensor,
        c: torch.Tensor,
        dev_q_weight: torch.Tensor,
        dev_scales: torch.Tensor,
        host_q_weight: torch.Tensor,
        host_scales: torch.Tensor,
        resident_map: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        top_k: int,
        block_size_m: int,
        mul_topk_weight: bool,
        output_topk: int,
        gate_cap: float,
        up_cap: float,
    ) -> None:
        return


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "moe_prefill_cta_rdna2"
):

    @register_fake("_rocm_C::moe_prefill_cta_rdna2")
    def _moe_prefill_cta_rdna2_fake(
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        num_experts: int,
        block_size_m: int,
    ) -> torch.Tensor:
        rows = 32 // block_size_m
        return expert_ids.new_empty(
            ((expert_ids.shape[0] + rows - 1) // rows + num_experts, 4)
        )

    @register_fake("_rocm_C::moe_nvfp4_bm_rdna2")
    def _moe_nvfp4_bm_rdna2_fake(
        a: torch.Tensor,
        c: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_scales: torch.Tensor,
        b_globals: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        cta_info: torch.Tensor,
        top_k: int,
        mul_topk_weight: bool,
        output_topk: int,
    ) -> None:
        return

    @register_fake("_rocm_C::moe_mxfp8_bm_rdna2")
    def _moe_mxfp8_bm_rdna2_fake(
        a: torch.Tensor,
        c: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_scales: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        cta_info: torch.Tensor,
        top_k: int,
        mul_topk_weight: bool,
        output_topk: int,
    ) -> None:
        return

    @register_fake("_rocm_C::moe_prefill_act_quant_rdna2")
    def _moe_prefill_act_quant_rdna2_fake(
        a: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, k = a.shape
        return a.new_empty((rows, k), dtype=torch.int8), a.new_empty(
            (rows, k // 32), dtype=torch.float32
        )

    @register_fake("_rocm_C::moe_nvfp4_bm_i8_rdna2")
    def _moe_nvfp4_bm_i8_rdna2_fake(
        a8: torch.Tensor,
        sa: torch.Tensor,
        c: torch.Tensor,
        b_q_weight: torch.Tensor,
        b_scales: torch.Tensor,
        b_globals: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_token_ids: torch.Tensor,
        cta_info: torch.Tensor,
        top_k: int,
        mul_topk_weight: bool,
        output_topk: int,
    ) -> None:
        return


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "inkling2_attention"):

    @register_fake("_rocm_C::inkling2_sconv_static")
    def _inkling2_sconv_static_fake(
        x: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        conv_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_idx: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        stream_offset: int,
        num_kv_heads: int,
        block_size: int,
        write_state: bool,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_sconv_dynamic")
    def _inkling2_sconv_dynamic_fake(
        x: torch.Tensor,
        static_weight: torch.Tensor,
        dyn: torch.Tensor,
        out: torch.Tensor,
        conv_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_idx: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        stream_offset: int,
        num_kv_heads: int,
        block_size: int,
        write_state: bool,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_conv_state_write")
    def _inkling2_conv_state_write_fake(
        x: torch.Tensor,
        conv_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_idx: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        stream_offset: int,
        num_kv_heads: int,
        block_size: int,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_kv_prep")
    def _inkling2_kv_prep_fake(
        xk: torch.Tensor,
        xv: torch.Tensor,
        k_weight: torch.Tensor,
        v_weight: torch.Tensor,
        k_dyn: torch.Tensor | None,
        v_dyn: torch.Tensor | None,
        conv_cache: torch.Tensor,
        conv_block_table: torch.Tensor,
        seq_idx: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        kv_cache: torch.Tensor,
        kv_slot_mapping: torch.Tensor,
        k_stream_offset: int,
        v_stream_offset: int,
        conv_block_size: int,
        write_state: bool,
        k_clip: float,
        rms_eps: float,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_attention")
    def _inkling2_attention_fake(
        q: torch.Tensor,
        rel: torch.Tensor,
        sink: torch.Tensor,
        gate: torch.Tensor | None,
        q_scale: torch.Tensor,
        rel_scale: torch.Tensor,
        rel_proj_t: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor,
        workspace: torch.Tensor,
        window: int,
        rel_extent: int,
        log_scale: bool,
        log_alpha: float,
        log_n_floor: float,
        q_clip: float,
        rel_clip: float,
        max_query_len: int,
        splits_decode: int,
        splits_tile: int,
        tile_impl: int,
    ) -> None:
        return


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "inkling2_dspark_argmax"
):

    @register_fake("_rocm_C::inkling2_dspark_store_taps")
    def _inkling2_dspark_store_taps_fake(
        srcs: list[torch.Tensor], dst: torch.Tensor, num_rows: int
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_dspark_mix_rms")
    def _inkling2_dspark_mix_rms_fake(
        taps: torch.Tensor,
        fuse_weight: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        qsl: torch.Tensor | None,
        num_rejected: torch.Tensor | None,
        num_rows: int,
        alpha_row0: int,
        eps: float,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_dspark_embed_block")
    def _inkling2_dspark_embed_block_fake(
        ids: torch.Tensor,
        embed: torch.Tensor,
        embed_norm_w: torch.Tensor,
        mask_embed: torch.Tensor,
        in_norm_w: torch.Tensor,
        resid: torch.Tensor,
        xn: torch.Tensor,
        num_rows: int,
        block: int,
        eps: float,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_dspark_add_rmsnorm")
    def _inkling2_dspark_add_rmsnorm_fake(
        resid: torch.Tensor,
        delta: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        num_rows: int,
        splits: int,
        eps: float,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_dspark_silu_mul")
    def _inkling2_dspark_silu_mul_fake(
        gu: torch.Tensor, out: torch.Tensor, num_rows: int
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_dspark_gather_rows")
    def _inkling2_dspark_gather_rows_fake(
        src: torch.Tensor, idx: torch.Tensor, dst: torch.Tensor, num_rows: int
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_dspark_gemv")
    def _inkling2_dspark_gemv_fake(
        x: torch.Tensor,
        w: torch.Tensor,
        out: torch.Tensor,
        x_index: torch.Tensor | None,
        num_rows: int,
        splits: int = 0,
        variant: int = 0,
        w_row_ids: torch.Tensor | None = None,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_dspark_gemm")
    def _inkling2_dspark_gemm_fake(
        x: torch.Tensor,
        w: torch.Tensor,
        out: torch.Tensor,
        num_rows: int,
        design: int,
        w_row_ids: torch.Tensor | None = None,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_dspark_qkv_prep")
    def _inkling2_dspark_qkv_prep_fake(
        qkv: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        inv_freq: torch.Tensor,
        q_out: torch.Tensor | None,
        kv_cache: torch.Tensor,
        num_tokens: int,
        q_heads: int,
        kv_heads: int,
        eps: float,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_dspark_attention")
    def _inkling2_dspark_attention_fake(
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        out: torch.Tensor,
        part: torch.Tensor,
        num_reqs: int,
        window: int,
        splits: int,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_dspark_markov_step")
    def _inkling2_dspark_markov_step_fake(
        prev: torch.Tensor,
        prev_stride: int,
        state: torch.Tensor,
        w1: torch.Tensor,
        wt: torch.Tensor,
        bias: torch.Tensor,
        ctx_h: torch.Tensor,
        ctx_f: torch.Tensor,
        latent: torch.Tensor,
        num_reqs: int,
        step: int,
        nsteps: int,
        first: bool,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_dspark_head_logits")
    def _inkling2_dspark_head_logits_fake(
        base: torch.Tensor,
        latent: torch.Tensor,
        fold_w: torch.Tensor,
        fold_b: torch.Tensor,
        logits: torch.Tensor,
        num_reqs: int,
        step: int,
        nsteps: int,
        softcap: float,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_dspark_fold_bias")
    def _inkling2_dspark_fold_bias_fake(
        head: torch.Tensor, b: torch.Tensor, out: torch.Tensor
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_dspark_argmax")
    def _inkling2_dspark_argmax_fake(
        logits: torch.Tensor,
        out: torch.Tensor,
        num_rows: int,
        vocab: int,
        token_map: torch.Tensor | None = None,
    ) -> None:
        return

    if hasattr(torch.ops._rocm_C, "inkling2_dspark_argmax_partial"):

        @register_fake("_rocm_C::inkling2_dspark_argmax_partial")
        def _inkling2_dspark_argmax_partial_fake(
            logits: torch.Tensor,
            part: torch.Tensor,
            num_rows: int,
            vocab: int,
            first_id: int,
            token_map: torch.Tensor | None = None,
        ) -> None:
            return

    @register_fake("_rocm_C::inkling2_dspark_prepare_inputs")
    def _inkling2_dspark_prepare_inputs_fake(
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_padding: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        query_slot_mapping: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor,
        sample_indices: torch.Tensor,
        sample_pos: torch.Tensor,
        sample_idx_mapping: torch.Tensor,
        out_temperature: torch.Tensor,
        out_seeds: torch.Tensor,
        target_positions: torch.Tensor,
        target_query_start_loc: torch.Tensor,
        idx_mapping: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        parallel_drafting_token_id: int,
        num_query_per_req: int,
        num_speculative_steps: int,
        max_num_reqs: int,
        max_num_tokens: int,
        max_model_len: int,
        num_reqs: int,
        max_tokens_per_req: int,
        sample_from_anchor: bool,
    ) -> None:
        return


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "inkling2_linear_argmax_reduce"
):

    @register_fake("_rocm_C::inkling2_linear_grouped")
    def _inkling2_linear_grouped_fake(
        xs: list[torch.Tensor],
        w: torch.Tensor,
        outs: list[torch.Tensor],
        seg_x: list[int],
        seg_n: list[int],
        seg_act: list[int],
        seg_p: list[float],
        seg_valid: list[int],
        variant: int = -1,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_linear_f32w")
    def _inkling2_linear_f32w_fake(
        xs: list[torch.Tensor],
        w: torch.Tensor,
        outs: list[torch.Tensor],
        seg_x: list[int],
        seg_n: list[int],
        seg_act: list[int],
        variant: int = -1,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_linear_lm_head")
    def _inkling2_linear_lm_head_fake(
        x: torch.Tensor,
        w: torch.Tensor,
        logits: torch.Tensor | None,
        part_val: torch.Tensor | None,
        part_idx: torch.Tensor | None,
        softcap: float,
        n_valid: int,
        col_base: int,
        variant: int = -1,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_linear_argmax_partial")
    def _inkling2_linear_argmax_partial_fake(
        logits: torch.Tensor,
        part_val: torch.Tensor,
        part_idx: torch.Tensor,
        n: int,
        col_base: int,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_linear_argmax_reduce")
    def _inkling2_linear_argmax_reduce_fake(
        part_val: torch.Tensor, part_idx: torch.Tensor, out: torch.Tensor
    ) -> None:
        return


if hasattr(torch.ops, "_rocm_C") and hasattr(
    torch.ops._rocm_C, "inkling2_fuse_msgs_fill"
):

    @register_fake("_rocm_C::inkling2_fuse_attn_res_conv")
    def _inkling2_fuse_attn_res_conv_fake(
        blocks: torch.Tensor,
        n_blocks: int,
        x0: torch.Tensor | None,
        conv_x: torch.Tensor,
        conv_w: torch.Tensor,
        conv_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_idx: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        stream_offset: int,
        num_kv_heads: int,
        block_size: int,
        x1_out: torch.Tensor | None,
        partial_out: torch.Tensor | None,
        append: torch.Tensor | None,
        query: torch.Tensor,
        norm_w: torch.Tensor | None,
        out: torch.Tensor,
        eps: float,
        norm_eps: float,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_fuse_msgs_fill")
    def _inkling2_fuse_msgs_fill_fake(
        blocks: torch.Tensor,
        n_blocks: int,
        x0: torch.Tensor,
        x1: torch.Tensor,
        queries: torch.Tensor,
        out: torch.Tensor,
        eps: float,
    ) -> None:
        return


if hasattr(torch.ops, "_rocm_C") and hasattr(torch.ops._rocm_C, "inkling2_glue_swiglu"):

    @register_fake("_rocm_C::inkling2_glue_attn_res")
    def _inkling2_glue_attn_res_fake(
        blocks: torch.Tensor,
        n_blocks: int,
        x0: torch.Tensor,
        x1: torch.Tensor | None,
        partial_out: torch.Tensor | None,
        append: torch.Tensor | None,
        query: torch.Tensor,
        norm_w: torch.Tensor | None,
        out: torch.Tensor,
        eps: float,
        norm_eps: float,
    ) -> None:
        return

    if hasattr(torch.ops._rocm_C, "inkling2_glue_attn_res_dual"):

        @register_fake("_rocm_C::inkling2_glue_attn_res_dual")
        def _inkling2_glue_attn_res_dual_fake(
            blocks: torch.Tensor,
            n_blocks: int,
            x0: torch.Tensor,
            x1: torch.Tensor | None,
            partial_out: torch.Tensor | None,
            append: torch.Tensor | None,
            query: torch.Tensor,
            norm_w: torch.Tensor | None,
            out: torch.Tensor,
            norm_out2: torch.Tensor | None,
            eps: float,
            norm_eps: float,
        ) -> None:
            return

    if hasattr(torch.ops._rocm_C, "inkling2_glue_attn_res_sconv"):

        @register_fake("_rocm_C::inkling2_glue_attn_res_sconv")
        def _inkling2_glue_attn_res_sconv_fake(
            blocks: torch.Tensor,
            n_blocks: int,
            x0: torch.Tensor | None,
            conv_x: torch.Tensor,
            conv_w: torch.Tensor,
            conv_cache: torch.Tensor,
            block_table: torch.Tensor,
            seq_idx: torch.Tensor,
            query_start_loc: torch.Tensor,
            seq_lens: torch.Tensor,
            stream_offset: int,
            num_kv_heads: int,
            block_size: int,
            write_state: bool,
            sconv_out: torch.Tensor | None,
            partial_out: torch.Tensor | None,
            append: torch.Tensor | None,
            query: torch.Tensor,
            norm_w: torch.Tensor | None,
            out: torch.Tensor,
            norm_out2: torch.Tensor | None,
            eps: float,
            norm_eps: float,
        ) -> None:
            return

    @register_fake("_rocm_C::inkling2_glue_msg_gate_down")
    def _inkling2_glue_msg_gate_down_fake(
        h: torch.Tensor,
        m: torch.Tensor,
        wd: torch.Tensor,
        d: torch.Tensor,
        eps: float,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_glue_msg_gate_mix")
    def _inkling2_glue_msg_gate_mix_fake(
        h: torch.Tensor,
        m: torch.Tensor,
        d: torch.Tensor,
        wf: torch.Tensor,
        wg: torch.Tensor,
        norm_w: torch.Tensor | None,
        out: torch.Tensor,
        scratch: torch.Tensor | None,
        partials: torch.Tensor | None,
        counters: torch.Tensor | None,
        norm_eps: float,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_glue_msg_gate_down_mix")
    def _inkling2_glue_msg_gate_down_mix_fake(
        h: torch.Tensor,
        m: torch.Tensor,
        wd: torch.Tensor,
        d: torch.Tensor,
        wf: torch.Tensor,
        wg: torch.Tensor,
        norm_w: torch.Tensor | None,
        out: torch.Tensor,
        scratch: torch.Tensor | None,
        partials: torch.Tensor | None,
        counters: torch.Tensor | None,
        eps: float,
        norm_eps: float,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_glue_rms_norm")
    def _inkling2_glue_rms_norm_fake(
        x: torch.Tensor,
        x1: torch.Tensor | None,
        weight: torch.Tensor | None,
        out: torch.Tensor,
        sum_out: torch.Tensor | None,
        eps: float,
        round_fp16: bool,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_glue_embed_norm")
    def _inkling2_glue_embed_norm_fake(
        ids: torch.Tensor,
        table: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor,
        eps: float,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_glue_embed_lookup")
    def _inkling2_glue_embed_lookup_fake(
        ids: torch.Tensor,
        table: torch.Tensor,
        out: torch.Tensor,
        vocab_first: int,
        vocab_total: int,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_glue_moe_route")
    def _inkling2_glue_moe_route_fake(
        x: torch.Tensor,
        gate_w: torch.Tensor,
        bias: torch.Tensor,
        logits: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        sorted_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        post_pad: torch.Tensor,
        counters: torch.Tensor,
        zero1: torch.Tensor | None,
        zero2: torch.Tensor | None,
        block_size_m: int,
        route_scale: float,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_glue_swiglu")
    def _inkling2_glue_swiglu_fake(
        gate_up: torch.Tensor,
        out: torch.Tensor,
        gate_cap: float,
        up_cap: float,
    ) -> None:
        return

    @register_fake("_rocm_C::inkling2_glue_copy_states")
    def _inkling2_glue_copy_states_fake(src: torch.Tensor, dst: torch.Tensor) -> None:
        return

    if hasattr(torch.ops._rocm_C, "inkling2_glue_loopcd_blend"):

        @register_fake("_rocm_C::inkling2_glue_loopcd_blend")
        def _inkling2_glue_loopcd_blend_fake(
            x0: torch.Tensor,
            x1: torch.Tensor | None,
            prev_x0: torch.Tensor,
            prev_x1: torch.Tensor,
            blk: torch.Tensor | None,
            prev_blk: torch.Tensor | None,
            omega: torch.Tensor,
            omega_blk: torch.Tensor | None,
        ) -> None:
            return

    if hasattr(torch.ops._rocm_C, "inkling2_glue_loopcd_readout"):

        @register_fake("_rocm_C::inkling2_glue_loopcd_readout")
        def _inkling2_glue_loopcd_readout_fake(
            blocks: torch.Tensor,
            n_blocks: int,
            x0: torch.Tensor,
            x1: torch.Tensor | None,
            query: torch.Tensor,
            norm_w: torch.Tensor,
            out: torch.Tensor,
            gate_flag: torch.Tensor | None,
            eps: float,
            norm_eps: float,
        ) -> None:
            return

    if hasattr(torch.ops._rocm_C, "inkling2_loopcd_prepare_hidden"):

        @register_fake("_rocm_C::inkling2_loopcd_prepare_hidden")
        def _inkling2_loopcd_prepare_hidden_fake(
            omega_out: torch.Tensor,
            omega_blk_out: torch.Tensor,
            idx_mapping: torch.Tensor,
            query_start_loc: torch.Tensor,
            seq_lens: torch.Tensor,
            prefill_len: torch.Tensor,
            req_alpha: torch.Tensor,
            req_mode: torch.Tensor,
            req_blend_blk: torch.Tensor,
            num_tokens_padded: int,
        ) -> None:
            return

    if hasattr(torch.ops._rocm_C, "inkling2_loopcd_logits"):

        @register_fake("_rocm_C::inkling2_loopcd_logits")
        def _inkling2_loopcd_logits_fake(
            z_final: torch.Tensor,
            z_first: torch.Tensor,
            omega: torch.Tensor,
            log_beta: torch.Tensor,
            adaptive: torch.Tensor,
            stats_scratch: torch.Tensor,
        ) -> None:
            return


# ── HYV4-Flash RDNA2 (gfx1030) wrappers & fake-tensor shapes ────────────────


def sigmoid_gate_mul_rdna2(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return torch.ops._rocm_C.sigmoid_gate_mul_rdna2(x, gate)


def hy4_linear_f32_rdna2(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.ops._rocm_C.hy4_linear_f32_rdna2(x, weight)


def hy4_mla_bmm_f16_rdna2(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    torch.ops._rocm_C.hy4_mla_bmm_f16_rdna2(a, b, out)


def gather_lookback_rdna2(
    lookback: torch.Tensor,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    all_token_ids: torch.Tensor,
    num_reqs: int,
) -> None:
    torch.ops._rocm_C.gather_lookback_rdna2(
        lookback, idx_mapping, query_start_loc, positions, all_token_ids, num_reqs
    )


def hy4_ihc_post_rdna2(
    x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor
) -> torch.Tensor:
    return torch.ops._rocm_C.hy4_ihc_post_rdna2(x, residual, post)


def hy4_ihc_boundary_rdna2(
    residual: torch.Tensor,
    prev_x: torch.Tensor,
    prev_post: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_w: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    hc_magnitude: float,
) -> list[torch.Tensor]:
    return torch.ops._rocm_C.hy4_ihc_boundary_rdna2(
        residual,
        prev_x,
        prev_post,
        fn,
        hc_scale,
        hc_base,
        rms_w,
        rms_eps,
        hc_eps,
        hc_magnitude,
    )


def hy4_ihc_head_rdna2(
    x: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    return torch.ops._rocm_C.hy4_ihc_head_rdna2(
        x, fn, hc_scale, hc_base, rms_eps, hc_eps
    )


def engram_hash_ids_rdna2(
    input_ids: torch.Tensor,
    token_map: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    lookback_token_ids: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    visual_ids: torch.Tensor,
    num_actual_tokens: int,
    pad_id: int,
    layout_pad_token_id: int,
    dead_id: int,
) -> torch.Tensor:
    return torch.ops._rocm_C.engram_hash_ids_rdna2(
        input_ids,
        token_map,
        query_start_loc,
        seq_lens,
        lookback_token_ids,
        multipliers,
        primes,
        offsets,
        visual_ids,
        num_actual_tokens,
        pad_id,
        layout_pad_token_id,
        dead_id,
    )


def engram_uva_lookup_dequant_norm_rdna2(
    weight_uva: torch.Tensor,
    scale_uva: torch.Tensor | None,
    hashes: torch.Tensor,
    head_start: int,
    head_end: int,
    vocab_start: int,
    gamma: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.ops._rocm_C.engram_uva_lookup_dequant_norm_rdna2(
        weight_uva, scale_uva, hashes, head_start, head_end, vocab_start, gamma, eps
    )


def engram_gated_update_rdna2(
    hidden: torch.Tensor,
    proj: torch.Tensor,
    hashes: torch.Tensor,
    key_norm: torch.Tensor,
    query_norm: torch.Tensor,
    pre_gamma: torch.Tensor,
    hc_scales: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.ops._rocm_C.engram_gated_update_rdna2(
        hidden, proj, hashes, key_norm, query_norm, pre_gamma, hc_scales, eps
    )


def indexpool_prepare_groups_rdna2(
    keys: torch.Tensor,
    positions: torch.Tensor,
    tail: torch.Tensor,
    tail_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    num_actual_tokens: int,
    ratio: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return torch.ops._rocm_C.indexpool_prepare_groups_rdna2(
        keys,
        positions,
        tail,
        tail_table,
        query_start_loc,
        seq_lens,
        num_actual_tokens,
        ratio,
    )


def indexpool_write_tails_rdna2(
    keys: torch.Tensor,
    positions: torch.Tensor,
    tail: torch.Tensor,
    tail_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
) -> None:
    torch.ops._rocm_C.indexpool_write_tails_rdna2(
        keys, positions, tail, tail_table, query_start_loc, seq_lens
    )


def indexpool_quantize_query_rdna2(
    query: torch.Tensor,
    head_weights: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    padded_heads: int,
    three: bool,
    interleaved: bool,
    s0: int,
    s1: int,
    s2: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops._rocm_C.indexpool_quantize_query_rdna2(
        query,
        head_weights,
        positions,
        inv_freq,
        padded_heads,
        three,
        interleaved,
        s0,
        s1,
        s2,
    )


def indexpool_pool_quantize_write_rdna2(
    values: torch.Tensor,
    gates: torch.Tensor,
    ape: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    group_positions: torch.Tensor,
    inv_freq: torch.Tensor,
    cache: torch.Tensor,
    table: torch.Tensor,
    owners: torch.Tensor,
    groups: torch.Tensor,
    active: torch.Tensor,
    mx_scales: bool,
    three: bool,
    interleaved: bool,
    s0: int,
    s1: int,
    s2: int,
) -> None:
    torch.ops._rocm_C.indexpool_pool_quantize_write_rdna2(
        values,
        gates,
        ape,
        norm_w,
        eps,
        group_positions,
        inv_freq,
        cache,
        table,
        owners,
        groups,
        active,
        mx_scales,
        three,
        interleaved,
        s0,
        s1,
        s2,
    )


def indexpool_expand_groups_rdna2(
    logits: torch.Tensor,
    upper: torch.Tensor,
    budget: int,
    logical: torch.Tensor,
    active: torch.Tensor,
    ratio: int,
    out: torch.Tensor,
) -> None:
    torch.ops._rocm_C.indexpool_expand_groups_rdna2(
        logits, upper, budget, logical, active, ratio, out
    )


def sparse_mla_fp16_rdna2(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    topk_indices: torch.Tensor | None,
    attn_sink: torch.Tensor,
    sm_scale: float,
    sliding_window: int,
    num_actual_tokens: int,
) -> torch.Tensor:
    return torch.ops._rocm_C.sparse_mla_fp16_rdna2(
        q_nope,
        q_pe,
        kv_cache,
        block_table,
        query_start_loc,
        seq_lens,
        topk_indices,
        attn_sink,
        sm_scale,
        sliding_window,
        num_actual_tokens,
    )


def dfly_prepare_inputs_rdna2(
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
    torch.ops._rocm_C.dfly_prepare_inputs_rdna2(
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
        mask_token_id,
        query_width,
        num_reqs,
        padded_batch,
    )


def dfly_write_query_slots_rdna2(
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    active: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    max_model_len: torch.Tensor,
    query_width: int,
    padded_batch: int,
    pad_slot_id: int,
) -> None:
    torch.ops._rocm_C.dfly_write_query_slots_rdna2(
        slot_mapping,
        positions,
        active,
        block_table,
        block_size,
        max_model_len,
        query_width,
        padded_batch,
        pad_slot_id,
    )


def dfly_build_reuse_indices_rdna2(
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
    torch.ops._rocm_C.dfly_build_reuse_indices_rdna2(
        out,
        snapshots,
        layer_snapshot_slots,
        active,
        source_rows,
        anchors,
        target_topk,
        local_window,
        query_width,
        padded_batch,
    )


if current_platform.is_rocm() and hasattr(torch.ops, "_rocm_C"):
    if hasattr(torch.ops._rocm_C, "sigmoid_gate_mul_rdna2"):

        @register_fake("_rocm_C::sigmoid_gate_mul_rdna2")
        def _sigmoid_gate_mul_rdna2_fake(
            x: torch.Tensor, gate: torch.Tensor
        ) -> torch.Tensor:
            return torch.empty_like(x)

    if hasattr(torch.ops._rocm_C, "hy4_linear_f32_rdna2"):

        @register_fake("_rocm_C::hy4_linear_f32_rdna2")
        def _hy4_linear_f32_rdna2_fake(
            x: torch.Tensor, weight: torch.Tensor
        ) -> torch.Tensor:
            return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)

    if hasattr(torch.ops._rocm_C, "hy4_mla_bmm_f16_rdna2"):

        @register_fake("_rocm_C::hy4_mla_bmm_f16_rdna2")
        def _hy4_mla_bmm_f16_rdna2_fake(
            a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
        ) -> None:
            return

    if hasattr(torch.ops._rocm_C, "gather_lookback_rdna2"):

        @register_fake("_rocm_C::gather_lookback_rdna2")
        def _gather_lookback_rdna2_fake(
            lookback: torch.Tensor,
            idx_mapping: torch.Tensor,
            query_start_loc: torch.Tensor,
            positions: torch.Tensor,
            all_token_ids: torch.Tensor,
            num_reqs: int,
        ) -> None:
            return

    if hasattr(torch.ops._rocm_C, "hy4_ihc_post_rdna2"):

        @register_fake("_rocm_C::hy4_ihc_post_rdna2")
        def _hy4_ihc_post_rdna2_fake(
            x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor
        ) -> torch.Tensor:
            return torch.empty_like(residual)

    if hasattr(torch.ops._rocm_C, "hy4_ihc_boundary_rdna2"):

        @register_fake("_rocm_C::hy4_ihc_boundary_rdna2")
        def _hy4_ihc_boundary_rdna2_fake(
            residual: torch.Tensor,
            prev_x: torch.Tensor,
            prev_post: torch.Tensor,
            fn: torch.Tensor,
            hc_scale: torch.Tensor,
            hc_base: torch.Tensor,
            rms_w: torch.Tensor,
            rms_eps: float,
            hc_eps: float,
            hc_magnitude: float,
        ) -> list[torch.Tensor]:
            t, h = residual.shape[0], residual.shape[2]
            return [
                torch.empty_like(residual),
                residual.new_empty((t, h)),
                residual.new_empty((t, residual.shape[1]), dtype=torch.float32),
            ]

    if hasattr(torch.ops._rocm_C, "hy4_ihc_head_rdna2"):

        @register_fake("_rocm_C::hy4_ihc_head_rdna2")
        def _hy4_ihc_head_rdna2_fake(
            x: torch.Tensor,
            fn: torch.Tensor,
            hc_scale: torch.Tensor,
            hc_base: torch.Tensor,
            rms_eps: float,
            hc_eps: float,
        ) -> torch.Tensor:
            return x.new_empty((x.shape[0], x.shape[2]))

    if hasattr(torch.ops._rocm_C, "engram_hash_ids_rdna2"):

        @register_fake("_rocm_C::engram_hash_ids_rdna2")
        def _engram_hash_ids_rdna2_fake(
            input_ids: torch.Tensor,
            token_map: torch.Tensor,
            query_start_loc: torch.Tensor,
            seq_lens: torch.Tensor,
            lookback_token_ids: torch.Tensor,
            multipliers: torch.Tensor,
            primes: torch.Tensor,
            offsets: torch.Tensor,
            visual_ids: torch.Tensor,
            num_actual_tokens: int,
            pad_id: int,
            layout_pad_token_id: int,
            dead_id: int,
        ) -> torch.Tensor:
            return input_ids.new_empty(
                (multipliers.shape[0], input_ids.shape[0], offsets.shape[1]),
                dtype=torch.int32,
            )

    if hasattr(torch.ops._rocm_C, "engram_uva_lookup_dequant_norm_rdna2"):

        @register_fake("_rocm_C::engram_uva_lookup_dequant_norm_rdna2")
        def _engram_uva_lookup_dequant_norm_rdna2_fake(
            weight_uva: torch.Tensor,
            scale_uva: torch.Tensor | None,
            hashes: torch.Tensor,
            head_start: int,
            head_end: int,
            vocab_start: int,
            gamma: torch.Tensor,
            eps: float,
        ) -> torch.Tensor:
            local_cols = head_end - head_start
            return gamma.new_empty((hashes.shape[0], local_cols * weight_uva.shape[1]))

    if hasattr(torch.ops._rocm_C, "engram_gated_update_rdna2"):

        @register_fake("_rocm_C::engram_gated_update_rdna2")
        def _engram_gated_update_rdna2_fake(
            hidden: torch.Tensor,
            proj: torch.Tensor,
            hashes: torch.Tensor,
            key_norm: torch.Tensor,
            query_norm: torch.Tensor,
            pre_gamma: torch.Tensor,
            hc_scales: torch.Tensor,
            eps: float,
        ) -> torch.Tensor:
            return torch.empty_like(hidden)

    if hasattr(torch.ops._rocm_C, "indexpool_prepare_groups_rdna2"):

        @register_fake("_rocm_C::indexpool_prepare_groups_rdna2")
        def _indexpool_prepare_groups_rdna2_fake(
            keys: torch.Tensor,
            positions: torch.Tensor,
            tail: torch.Tensor,
            tail_table: torch.Tensor,
            query_start_loc: torch.Tensor,
            seq_lens: torch.Tensor,
            num_actual_tokens: int,
            ratio: int,
        ) -> tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]:
            batch = seq_lens.shape[0]
            slots = (num_actual_tokens + batch * (ratio - 1)) // ratio
            gpos_shape = (3, slots) if positions.ndim == 2 else (slots,)
            return (
                keys.new_empty((slots, ratio, 128)),
                keys.new_empty(gpos_shape, dtype=torch.int64),
                keys.new_empty((slots,), dtype=torch.int32),
                keys.new_empty((slots,), dtype=torch.int64),
                keys.new_empty((slots,), dtype=torch.bool),
                keys.new_empty((num_actual_tokens,), dtype=torch.int64),
                keys.new_empty((num_actual_tokens,), dtype=torch.int64),
                keys.new_empty((num_actual_tokens,), dtype=torch.int32),
                keys.new_empty((num_actual_tokens,), dtype=torch.bool),
            )

    if hasattr(torch.ops._rocm_C, "indexpool_write_tails_rdna2"):

        @register_fake("_rocm_C::indexpool_write_tails_rdna2")
        def _indexpool_write_tails_rdna2_fake(
            keys: torch.Tensor,
            positions: torch.Tensor,
            tail: torch.Tensor,
            tail_table: torch.Tensor,
            query_start_loc: torch.Tensor,
            seq_lens: torch.Tensor,
        ) -> None:
            return

    if hasattr(torch.ops._rocm_C, "indexpool_quantize_query_rdna2"):

        @register_fake("_rocm_C::indexpool_quantize_query_rdna2")
        def _indexpool_quantize_query_rdna2_fake(
            query: torch.Tensor,
            head_weights: torch.Tensor,
            positions: torch.Tensor,
            inv_freq: torch.Tensor,
            padded_heads: int,
            three: bool,
            interleaved: bool,
            s0: int,
            s1: int,
            s2: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            t = query.shape[0]
            return (
                query.new_empty((t, padded_heads, 128), dtype=torch.uint8),
                query.new_empty((t, padded_heads), dtype=torch.float32),
            )

    if hasattr(torch.ops._rocm_C, "indexpool_pool_quantize_write_rdna2"):

        @register_fake("_rocm_C::indexpool_pool_quantize_write_rdna2")
        def _indexpool_pool_quantize_write_rdna2_fake(
            values: torch.Tensor,
            gates: torch.Tensor,
            ape: torch.Tensor,
            norm_w: torch.Tensor,
            eps: float,
            group_positions: torch.Tensor,
            inv_freq: torch.Tensor,
            cache: torch.Tensor,
            table: torch.Tensor,
            owners: torch.Tensor,
            groups: torch.Tensor,
            active: torch.Tensor,
            mx_scales: bool,
            three: bool,
            interleaved: bool,
            s0: int,
            s1: int,
            s2: int,
        ) -> None:
            return

    if hasattr(torch.ops._rocm_C, "indexpool_expand_groups_rdna2"):

        @register_fake("_rocm_C::indexpool_expand_groups_rdna2")
        def _indexpool_expand_groups_rdna2_fake(
            logits: torch.Tensor,
            upper: torch.Tensor,
            budget: int,
            logical: torch.Tensor,
            active: torch.Tensor,
            ratio: int,
            out: torch.Tensor,
        ) -> None:
            return

    if hasattr(torch.ops._rocm_C, "sparse_mla_fp16_rdna2"):

        @register_fake("_rocm_C::sparse_mla_fp16_rdna2")
        def _sparse_mla_fp16_rdna2_fake(
            q_nope: torch.Tensor,
            q_pe: torch.Tensor,
            kv_cache: torch.Tensor,
            block_table: torch.Tensor,
            query_start_loc: torch.Tensor,
            seq_lens: torch.Tensor,
            topk_indices: torch.Tensor | None,
            attn_sink: torch.Tensor,
            sm_scale: float,
            sliding_window: int,
            num_actual_tokens: int,
        ) -> torch.Tensor:
            return torch.empty_like(q_nope)

    if hasattr(torch.ops._rocm_C, "dfly_prepare_inputs_rdna2"):

        @register_fake("_rocm_C::dfly_prepare_inputs_rdna2")
        def _dfly_prepare_inputs_rdna2_fake(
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
            return

    if hasattr(torch.ops._rocm_C, "dfly_write_query_slots_rdna2"):

        @register_fake("_rocm_C::dfly_write_query_slots_rdna2")
        def _dfly_write_query_slots_rdna2_fake(
            slot_mapping: torch.Tensor,
            positions: torch.Tensor,
            active: torch.Tensor,
            block_table: torch.Tensor,
            block_size: int,
            max_model_len: torch.Tensor,
            query_width: int,
            padded_batch: int,
            pad_slot_id: int,
        ) -> None:
            return

    if hasattr(torch.ops._rocm_C, "dfly_build_reuse_indices_rdna2"):

        @register_fake("_rocm_C::dfly_build_reuse_indices_rdna2")
        def _dfly_build_reuse_indices_rdna2_fake(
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
            return

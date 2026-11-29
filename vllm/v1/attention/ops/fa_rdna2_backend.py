# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Python entry points for the FA-RDNA2 kernels (gfx1030).

Thin wrappers over the ``torch.ops._rocm_C.fa_rdna2_*`` ops built from
``csrc/rocm/fa_rdna2.cu``. Each op writes the attention output into ``out``
([num_tokens, H_q, D], contiguous); when ``out`` is omitted a new tensor
with Q's dtype is allocated. The GQA prefill op accepts FP16 or BF16 Q/KV/O;
the other ops remain FP16. ``scale`` defaults to ``D ** -0.5``.

Usage:
    from vllm.v1.attention.ops import fa_rdna2_backend as fa
    out = fa.fa_rdna2_decode_paged(Q, key_cache, value_cache, block_table,
                                   seq_lens, block_size, kv_splits=16)
"""

import torch

from vllm.v1.attention.ops.int4_fp16_kv_layout import int4_kv_rht_enabled


def _prepare(
    Q: torch.Tensor, scale: float | None, out: torch.Tensor | None
) -> tuple[float, torch.Tensor]:
    if scale is None:
        scale = Q.shape[-1] ** -0.5
    if out is None:
        out = torch.empty(Q.shape, dtype=Q.dtype, device=Q.device)
    return float(scale), out


def int4_fp16_kernels_available() -> bool:
    return all(
        hasattr(torch.ops._rocm_C, name)
        for name in (
            "reshape_and_cache_int4_fp16_rdna2",
            "fa_rdna2_paged_int4_fp16_block",
        )
    )


def int8_fp16_kernels_available() -> bool:
    return all(
        hasattr(torch.ops._rocm_C, name)
        for name in (
            "reshape_and_cache_int8_fp16_rdna2",
            "fa_rdna2_paged_int8_fp16_block",
        )
    )


def reshape_and_cache_int4_fp16_rdna2(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    use_rht: bool | None = None,
) -> None:
    """Write into inline uint8 [2, pages, block_size, heads, record_bytes]."""
    if use_rht is None:
        use_rht = int4_kv_rht_enabled()
    torch.ops._rocm_C.reshape_and_cache_int4_fp16_rdna2(
        key, value, cache, slot_mapping, use_rht
    )


def reshape_and_cache_int8_fp16_rdna2(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write into inline uint8 [2, pages, block_size, heads, record_bytes]."""
    torch.ops._rocm_C.reshape_and_cache_int8_fp16_rdna2(key, value, cache, slot_mapping)


def fa_rdna2_paged_int4_fp16_block(
    Q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    block_table: torch.Tensor,
    cu_query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    kv_splits: int = 16,
    sliding_window: int = 0,
    scale: float | None = None,
    decode: bool = True,
    out: torch.Tensor | None = None,
    use_rht: bool | None = None,
) -> torch.Tensor:
    """Read INT4 payloads and packed half2(scale, min) words.

    Payloads are uint8 [pages, heads, block_size, D/2]. Scale words are
    int32 [pages, heads, block_size, D/32] packing half2(scale, min).
    All cache views may carry padded page strides. Queries and output are FP16.
    """
    if use_rht is None:
        use_rht = int4_kv_rht_enabled()
    scale, out = _prepare(Q, scale, out)
    torch.ops._rocm_C.fa_rdna2_paged_int4_fp16_block(
        Q,
        key_cache,
        value_cache,
        k_scale,
        v_scale,
        block_table,
        cu_query_lens,
        seq_lens,
        block_size,
        kv_splits,
        sliding_window,
        scale,
        decode,
        out,
        use_rht,
    )
    return out


def fa_rdna2_paged_int8_fp16_block(
    Q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    block_table: torch.Tensor,
    cu_query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    kv_splits: int = 16,
    sliding_window: int = 0,
    scale: float | None = None,
    decode: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Read INT8 payloads and packed half2(scale, zero) words via sdot4.

    Payloads are int8 [pages, heads, block_size, D]. Scale words are
    int32 [pages, heads, block_size, D/32] packing half2(scale, zero).
    All cache views may carry padded page strides. Queries and output are FP16.
    """
    scale, out = _prepare(Q, scale, out)
    torch.ops._rocm_C.fa_rdna2_paged_int8_fp16_block(
        Q,
        key_cache,
        value_cache,
        k_scale,
        v_scale,
        block_table,
        cu_query_lens,
        seq_lens,
        block_size,
        kv_splits,
        sliding_window,
        scale,
        decode,
        out,
    )
    return out


def fa_rdna2_decode_paged(
    Q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int = 16,
    kv_splits: int = 8,
    sliding_window: int = 0,
    scale: float | None = None,
    out: torch.Tensor | None = None,
    cu_query_lens: torch.Tensor | None = None,
) -> torch.Tensor:
    """FA2 split-K decode from the paged cache, one CTA group per query token.

    Args:
        Q: [num_tokens, H_q, D] fp16 queries; one per sequence unless
            cu_query_lens is given.
        key_cache: [num_blocks, H_kv, D/x, block_size, x] fp16 paged K cache.
        value_cache: 5D fp16 view of the paged V cache
            (see rdna_attn._reinterpret_v_to_5d).
        block_table: [num_seqs, max_blocks] int32 block indices.
        seq_lens: [num_seqs] int32 KV length per sequence.
        block_size: Physical block size.
        kv_splits: Number of split-K CTAs per (token, head), 1..16.
        sliding_window: Window size (0 = none).
        scale: Softmax scale; defaults to D ** -0.5.
        out: Optional output buffer shaped like Q.
        cu_query_lens: Optional [num_seqs + 1] int32 cumulative query
            lengths for multi-token queries (spec-decode verify, short
            extends). Sequence s then owns queries cu[s]..cu[s+1]-1, which
            are its last positions (causal); tokens past cu[-1] get zeros.

    Returns:
        The attention output ([num_tokens, H_q, D] fp16), i.e. ``out``.

    """
    scale, out = _prepare(Q, scale, out)
    torch.ops._rocm_C.fa_rdna2_decode_paged(
        Q,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        block_size,
        kv_splits,
        sliding_window,
        scale,
        out,
        cu_query_lens,
    )
    return out


def fa_rdna2_prefill_paged_varlen(
    Q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int = 16,
    causal: bool = True,
    sliding_window: int = 0,
    scale: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """FA2 varlen prefill (HEAD_DIM 128/256), one CTA per (q block, head).

    Args:
        Q: [num_tokens, H_q, D] fp16 queries of all sequences.
        key_cache: [num_blocks, H_kv, D/x, block_size, x] fp16 paged K cache.
        value_cache: 5D fp16 view of the paged V cache.
        block_table: [num_seqs, max_blocks] int32 block indices.
        cu_query_lens: [num_seqs + 1] int32 cumulative query lengths.
        seq_lens: [num_seqs] int32 KV length per sequence (prefix + query).
        block_size: Physical block size.
        causal: Apply the causal mask.
        sliding_window: Window size (0 = none).
        scale: Softmax scale; defaults to D ** -0.5.
        out: Optional output buffer shaped like Q.

    Returns:
        The attention output ([num_tokens, H_q, D] fp16), i.e. ``out``.

    """
    scale, out = _prepare(Q, scale, out)
    torch.ops._rocm_C.fa_rdna2_prefill_paged_varlen(
        Q,
        key_cache,
        value_cache,
        block_table,
        cu_query_lens,
        seq_lens,
        block_size,
        int(causal),
        sliding_window,
        scale,
        out,
    )
    return out


def fa_rdna2_prefill_paged_varlen_short(
    Q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int = 16,
    causal: bool = True,
    sliding_window: int = 0,
    scale: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """HEAD_DIM=128 varlen prefill tuned for KV < 4096 (BR=32, 256 threads).

    Arguments and return value as fa_rdna2_prefill_paged_varlen.
    """
    scale, out = _prepare(Q, scale, out)
    torch.ops._rocm_C.fa_rdna2_prefill_paged_varlen_short(
        Q,
        key_cache,
        value_cache,
        block_table,
        cu_query_lens,
        seq_lens,
        block_size,
        int(causal),
        sliding_window,
        scale,
        out,
    )
    return out


def fa_rdna2_prefill_paged_varlen_splitk(
    Q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int = 16,
    causal: bool = True,
    kv_splits: int = 4,
    sliding_window: int = 0,
    scale: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Varlen prefill with the KV range split over kv_splits CTAs (1..16).

    A reduction kernel merges the per-split partial O/M/L. Other arguments
    and the return value as fa_rdna2_prefill_paged_varlen.
    """
    scale, out = _prepare(Q, scale, out)
    torch.ops._rocm_C.fa_rdna2_prefill_paged_varlen_splitk(
        Q,
        key_cache,
        value_cache,
        block_table,
        cu_query_lens,
        seq_lens,
        block_size,
        int(causal),
        int(kv_splits),
        sliding_window,
        scale,
        out,
    )
    return out


def fa_rdna2_prefill_paged_varlen_gqa(
    Q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int = 16,
    causal: bool = True,
    sliding_window: int = 0,
    scale: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Varlen prefill (HEAD_DIM 128/256) with O and the softmax in registers.

    A CTA takes 16 query rows. BF16 groups divisible by four use four heads
    and four query positions per CTA; FP16 uses two heads and eight positions
    for even groups, or one head and 16 positions for odd groups. BF16 Q/KV/O
    and non-causal symmetric sliding windows are supported.
    """
    scale, out = _prepare(Q, scale, out)
    torch.ops._rocm_C.fa_rdna2_prefill_paged_varlen_gqa(
        Q,
        key_cache,
        value_cache,
        block_table,
        cu_query_lens,
        seq_lens,
        block_size,
        int(causal),
        sliding_window,
        scale,
        out,
    )
    return out

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HIP-side QSA (Qwen Sparse Attention) decode kernels for Qwen4Exp on gfx1030.

HIP replacement for the QSA decode Triton kernels in
``vllm/models/qwen4_exp/amd/ops/qsa.py``:

- ``qsa_store_cache_rows_rdna2`` mirrors ``_store_qsa_rows_kernel``.
- ``qsa_compress_groups_rdna2`` mirrors ``_compress_qsa_groups_kernel``.
- ``qsa_mqa_paged_rdna2`` mirrors ``_qsa_mqa_paged_kernel`` (fp16, arbitrary
  head count, request-indirected page table, ``compress_ratio`` visibility).

The sparse splitk attention (``_qsa_sparse_paged_gqa_splitk_kernel`` and
``_qsa_merge_splitk_kernel``) is left to the Triton path for now; it
only fires at prefill (M >> 8) and the prefill cudagraph story on
gfx1030 is still being worked through.

Gated by ``VLLM_RDNA_QSA_HIP=1`` and ``on_gfx10x()``. Default on since
2026-10-16 (faster than Triton at every served shape).
"""

import os as _os

import torch

from vllm import _custom_ops as ops
from vllm.envs import VLLM_RDNA_QSA_DECODE_MODE, VLLM_RDNA_QSA_HIP
from vllm.logger import init_logger
from vllm.platforms.rocm import on_gfx10x

logger = init_logger(__name__)

_DEBUG = _os.environ.get("VLLM_QSA_RDNA2_DEBUG", "0") == "1"


def qsa_decode_mode() -> str:
    """Which fused HIP QSA decode the non-monokernel path may use.

    ``auto`` picks the kernel that matches the cache layout, ``int4`` requires
    the packed-int4 fused decode, ``int8`` requires the packed-int8 fused
    decode, ``off`` disables the fused decode. The Triton kernels cannot read
    the packed record layouts, so a deployment that needs a packed decode must
    have the native kernel.
    """
    mode = (VLLM_RDNA_QSA_DECODE_MODE or "auto").strip().lower()
    if mode not in ("auto", "int4", "int8", "off"):
        raise ValueError(
            "VLLM_RDNA_QSA_DECODE_MODE must be one of 'auto', 'int4', 'int8', 'off'"
        )
    return mode


def qsa_use_rdna2(dtype: torch.dtype | None = None) -> bool:
    """True iff the fp16 HIP QSA decode path is enabled for this process.

    The HIP kernels implement fp16 only; ``dtype`` (when given) additionally
    gates on the caller's tensor dtype so a bf16 model keeps the Triton path.
    """
    mode = qsa_decode_mode()
    if mode in ("off", "int4", "int8"):
        return False
    return (
        bool(VLLM_RDNA_QSA_HIP)
        and on_gfx10x()
        and (dtype is None or dtype == torch.float16)
    )


def qsa_use_rdna2_int4() -> bool:
    """True iff the native packed-INT4 QSA decode is available.

    The packed ``int4_fp16_block`` record layout has no Triton counterpart,
    so the packed path is only available when the HIP kernel is compiled in.
    Callers must refuse rather than fall back: reading a packed record as
    fp16 yields finite, plausible, silently wrong numbers.
    """
    if qsa_decode_mode() == "off":
        return False
    return (
        bool(VLLM_RDNA_QSA_HIP)
        and on_gfx10x()
        and hasattr(ops, "qsa_sparse_paged_attention_int4_rdna2")
    )


def qsa_use_rdna2_int8() -> bool:
    """True iff the native packed-INT8 QSA decode is available."""
    if qsa_decode_mode() == "off":
        return False
    return (
        bool(VLLM_RDNA_QSA_HIP)
        and on_gfx10x()
        and hasattr(ops, "qsa_sparse_paged_attention_int8_rdna2")
    )


# ---------------------------------------------------------------------------
# HIP-side implementations. Forward to the matching ``_rocm_C::`` op.
# Output buffers are allocated here (mirror the Triton helpers).
# ---------------------------------------------------------------------------


def qsa_store_cache_rows(
    rows: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    page_size: int,
    width: int,
) -> None:
    """Scatter ``rows`` into the paged ``cache`` at ``slots``.

    Mirrors ``_store_qsa_rows_kernel`` (out-of-place via the same
    in-place ``cache`` arg). ``cache`` is mutated.
    """
    ops.qsa_store_cache_rows_rdna2(rows, slots, cache, page_size, width)


def qsa_compress_groups(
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
    """Average ``compress_ratio`` consecutive keys into one pooled key.

    Writes ``pooled`` and ``first_positions`` (the RoPE-position tail of
    the leading member of each group). Mirrors
    ``_compress_qsa_groups_kernel``.
    """
    ops.qsa_compress_groups_rdna2(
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
        compress_ratio,
        compressor_state_size,
        head_dim,
        bool(load_rope_positions),
    )


def qsa_mqa_paged(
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
    """MQA paged indexer logits (mirrors the Triton ``qsa_mqa_paged``).

    Returns ``(logits [rows, num_columns] fp32, visible_blocks [rows] int32)``;
    ``logits`` is ``-inf`` outside each row's visible compressed-column range.
    """
    return ops.qsa_mqa_paged_rdna2(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        compress_ratio,
        num_columns,
        float(score_scale),
    )


def qsa_expand_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
    canonical_order: bool = False,
) -> torch.Tensor:
    """Expand compressed block indices and compact the causal tail.

    Mirrors the Triton ``expand_qsa_block_indices_cuda``; returns
    ``[rows, token_topk + compress_ratio - 1]`` int32 with ``-1`` for slots
    that are neither an expanded block entry nor a valid tail entry.
    """
    return ops.qsa_expand_indices_rdna2(
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        compress_ratio,
        token_topk,
        out,
        canonical_order,
    )


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse GQA attention over paged K/V (mirrors the Triton entry point).

    Split-K with fp32 partials merged by log-sum-exp; returns ``out``
    (``[rows, heads, head_dim]`` in ``q``'s dtype).
    """
    return ops.qsa_sparse_paged_attention_rdna2(
        q, k_cache, v_cache, logical_indices, block_table, token_to_req, out
    )


def qsa_sparse_paged_attention_int4(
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

    ``k_cache``/``v_cache`` are the payload views ``[pages, heads, slots,
    D/2]`` and ``k_scale``/``v_scale`` the int32 metadata views ``[pages,
    heads, slots, D/32]``; the metadata words are a window onto the tail of
    the same physical records.
    """
    return ops.qsa_sparse_paged_attention_int4_rdna2(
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


def qsa_sparse_paged_attention_int8(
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
    """Sparse GQA attention over a packed INT8 + half2(scale, zero) KV cache."""
    return ops.qsa_sparse_paged_attention_int8_rdna2(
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


__all__ = [
    "qsa_compress_groups",
    "qsa_compress_groups_with_ratio_compat",
    "qsa_expand_indices",
    "qsa_mqa_paged",
    "qsa_sparse_paged_attention",
    "qsa_sparse_paged_attention_int4",
    "qsa_sparse_paged_attention_int8",
    "qsa_store_cache_rows",
    "qsa_store_cache_rows_compat",
    "qsa_use_rdna2",
]


# ---------------------------------------------------------------------------
# Drop-in replacements for the Triton helpers in ``ops/qsa.py``. These expose
# the same signatures as the Triton entry points so callers can route via the
# ``qsa_use_rdna2()`` gate without changing call sites. The shape checks are
# the RDNA2 kernel's responsibility (TORCH_CHECK inside the .cu).
# ---------------------------------------------------------------------------


_ACTIVE_LOGGED: set[str] = set()


def _log_active(what: str) -> None:
    """One line per process when a HIP QSA route first runs (the env gate is
    read in the workers; this shows it reached them)."""
    if what not in _ACTIVE_LOGGED:
        _ACTIVE_LOGGED.add(what)
        logger.info("QSA HIP path (VLLM_RDNA_QSA_HIP=1): %s active", what)


def qsa_store_cache_rows_compat(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Drop-in replacement for ``ops.qsa.qsa_store_cache_rows``.

    Bridges the RDNA2 wrapper's ``(rows, slots, cache, page_size, width)``
    ordering to the Triton's ``(cache, slot_mapping, rows)``. The
    3D->2D head flatten matches the Triton helper so callers can pass
    either ``[N, D]`` or ``[N, 1, D]`` rows.
    """
    if rows.ndim == 3:
        rows = rows[:, 0]
    if not rows.shape[0]:
        return
    page_size = cache.shape[1]
    width = cache.shape[3]
    ops.qsa_store_cache_rows_rdna2(rows, slot_mapping, cache, page_size, width)
    _log_active("qsa_store_cache_rows_rdna2")


def qsa_compress_groups_with_ratio_compat(
    raw_keys: torch.Tensor,
    raw_positions: torch.Tensor,
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in replacement for ``ops.qsa.qsa_compress_groups_with_ratio``.

    Allocates ``pooled`` and ``first_positions`` (the Triton helper does
    this internally) and forwards to ``qsa_compress_groups_rdna2``.
    Returns ``(pooled, first_positions)`` to match the Triton contract.
    """
    rows = token_to_req.numel()
    head_dim = raw_keys.shape[2]
    pooled = torch.empty(
        (rows, 1, head_dim),
        dtype=raw_keys.dtype,
        device=raw_keys.device,
    )
    first_positions = torch.empty((rows, 3), dtype=torch.int64, device=raw_keys.device)
    if not rows:
        return pooled, first_positions

    if rope_cache is None:
        # The host wrapper reads the rope buffer's strides even when
        # load_rope_positions=False (and TORCH_CHECK requires int64), so pass an
        # empty 4-D int64 placeholder rather than aliasing the fp16 cache.
        rope_cache_arg = torch.empty(
            (0, compressor_state_cache.shape[1], 1, 3),
            dtype=torch.int64,
            device=raw_keys.device,
        )
        load_rope_positions = False
    else:
        rope_cache_arg = rope_cache
        load_rope_positions = True

    pre_first = first_positions.clone() if _DEBUG else None
    pre_pooled = pooled.clone() if _DEBUG else None
    compressor_state_size = compressor_state_cache.shape[1]
    ops.qsa_compress_groups_rdna2(
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache_arg,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        pooled,
        first_positions,
        compress_ratio,
        compressor_state_size,
        head_dim,
        bool(load_rope_positions),
    )
    _log_active("qsa_compress_groups_rdna2")
    if _DEBUG:
        torch.accelerator.synchronize()
        changed = int((first_positions != pre_first).any(dim=1).sum())
        pooled_changed = int((pooled != pre_pooled).any(dim=2).sum())
        logger.info(
            "[QSA-DBG] rows=%d rk_rows=%d fp_rows=%d pooled_rows=%d "
            "fp_changed=%d pooled_changed=%d fp1=%d min=%d max=%d "
            "pooled_absmax=%.3f rp_min=%d rp_max=%d cs=%d hd=%d load_rope=%s "
            "s_cs=%s s_rope=%s s_rk=%s s_rp=%s s_pooled=%s s_fp=%s",
            rows,
            raw_keys.shape[0],
            first_positions.shape[0],
            pooled.shape[0],
            changed,
            pooled_changed,
            first_positions.shape[1],
            int(first_positions.min()),
            int(first_positions.max()),
            float(pooled.abs().max()),
            int(raw_positions.min()),
            int(raw_positions.max()),
            compressor_state_size,
            head_dim,
            load_rope_positions,
            list(compressor_state_cache.stride()),
            list(rope_cache_arg.stride()),
            list(raw_keys.stride()),
            list(raw_positions.stride()),
            list(pooled.stride()),
            list(first_positions.stride()),
        )
        if int(first_positions.max()) > 1_000_000 or int(first_positions.min()) < 0:
            _qsa_dump_bad_rows(
                first_positions,
                raw_positions,
                rope_cache_arg,
                compressor_state_block_table,
                token_to_req,
                query_start_loc,
                logical_positions,
                compressed_slots,
                compress_ratio,
                compressor_state_size,
                load_rope_positions,
            )
    return pooled, first_positions


def _qsa_dump_bad_rows(
    first_positions: torch.Tensor,
    raw_positions: torch.Tensor,
    rope_cache: torch.Tensor,
    state_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    compressor_state_size: int,
    load_rope_positions: bool,
) -> None:
    """Recompute the Triton first-position math and diff against the kernel."""
    dev = logical_positions.device
    rows = token_to_req.numel()
    arange = torch.arange(rows, device=dev)
    req = token_to_req.to(torch.int64)
    qsl = query_start_loc.to(torch.int64)
    n_req = qsl.shape[0] - 1
    q_start = qsl[req.clamp(0, n_req - 1)]
    q_end = qsl[req.clamp(0, n_req - 1) + 1]
    end_pos = logical_positions
    chunk_start = end_pos - (arange - q_start)
    first_pos = end_pos - compress_ratio + 1
    from_raw = first_pos >= chunk_start
    raw_row = q_start + first_pos - chunk_start
    valid_row = (
        (req >= 0)
        & (req < n_req)
        & (arange >= q_start)
        & (arange < q_end)
        & (end_pos >= compress_ratio - 1)
        & (compressed_slots >= 0)
    )
    raw_ok = (
        valid_row
        & from_raw
        & (raw_row >= q_start)
        & (raw_row < q_end)
        & (raw_row < rows)
    )
    rp = raw_positions.reshape(rows, -1)
    exp_raw = torch.zeros((rows, 3), dtype=torch.int64, device=dev)
    exp_raw[raw_ok] = rp[raw_row[raw_ok]][:, :3]
    blk = state_table[req.clamp(0, n_req - 1), 0].to(torch.int64)
    tok = first_pos % compressor_state_size
    n_blocks = rope_cache.shape[0]
    blk_ok = (blk >= 0) & (blk < n_blocks)
    state_ok = valid_row & (~from_raw) & blk_ok
    exp_state = torch.zeros((rows, 3), dtype=torch.int64, device=dev)
    if state_ok.any():
        idx = torch.nonzero(state_ok).squeeze(1)
        exp_state[idx] = rope_cache[blk[idx], tok[idx], 0, :]
    if load_rope_positions:
        expected = torch.where(from_raw.unsqueeze(1), exp_raw, exp_state)
        expected = torch.where(
            valid_row.unsqueeze(1), expected, torch.zeros_like(expected)
        )
    else:
        expected = torch.where(
            valid_row.unsqueeze(1),
            first_pos.unsqueeze(1).expand(-1, 3),
            torch.zeros((rows, 3), dtype=torch.int64, device=dev),
        )
    mismatch = (expected != first_positions).any(dim=1)
    n_bad = int(mismatch.sum())
    logger.info(
        "[QSA-DBG-BAD] rows=%d mismatched=%d from_raw=%d state_path=%d "
        "blk_min=%d blk_max=%d n_blocks=%d load_rope=%s",
        rows,
        n_bad,
        int(from_raw.sum()),
        int(state_ok.sum()),
        int(blk.min()),
        int(blk.max()),
        n_blocks,
        load_rope_positions,
    )
    bad_idx = torch.nonzero(mismatch).squeeze(1)[:4]
    for i in bad_idx.tolist():
        logger.info(
            "[QSA-DBG-BAD] row=%d got=%s expected=%s first_pos=%d "
            "chunk_start=%d from_raw=%s raw_row=%d blk=%d tok=%d "
            "raw_pos_row=%s ring=%s",
            i,
            first_positions[i].tolist(),
            expected[i].tolist(),
            int(first_pos[i]),
            int(chunk_start[i]),
            bool(from_raw[i]),
            int(raw_row[i]),
            int(blk[i]),
            int(tok[i]),
            rp[int(raw_row[i])].tolist(),
            rope_cache[int(blk[i]), int(tok[i]), 0, :].tolist(),
        )
    good_idx = torch.nonzero(~mismatch).squeeze(1)[:8]
    logger.info(
        "[QSA-DBG-BAD] matched rows: %s ... last=%s",
        good_idx.tolist(),
        torch.nonzero(~mismatch).squeeze(1)[-4:].tolist(),
    )

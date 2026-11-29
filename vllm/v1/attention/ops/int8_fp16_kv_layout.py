# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ``int8_fp16_block`` KV cache layout, in one place.

A packed asymmetric INT8 record with per-32-channel ``half2(scale, zero)``::

    record_bytes = head_size + 4 * (head_size // 32)
    record = [ head_size int8 payload bytes , head_size // 32 int32 words ]

* payload: ``head_size`` signed ``int8`` codes in ``[-127, 127]``.
* metadata word: ``half2(scale, zero)`` -- low 16 bits are ``half(scale)``,
  high 16 bits are ``half(zero)``.
* one metadata word covers 32 contiguous head-dimension channels.
* dequant: ``value = float(q) * scale + zero``.

For ``head_size=128``, ``record_bytes=144``; for ``head_size=256``,
``record_bytes=288`` (exact 16-byte multiples for vectorized ``uint4`` loads
and stores). The metadata words are a window onto the tail of the same
physical records, not an independent allocation.
"""

from __future__ import annotations

from typing import Literal

import torch

INT8_FP16_BLOCK: Literal["int8_fp16_block"] = "int8_fp16_block"

#: Head-dimension channels that share one (scale, zero) metadata word.
SCALE_GROUP_CHANNELS = 32


def int8_fp16_record_bytes(head_size: int) -> int:
    """Bytes one packed INT8 record occupies for ``head_size`` channels."""
    return head_size + 4 * (head_size // SCALE_GROUP_CHANNELS)


def int8_fp16_cache_view(
    kv_cache: torch.Tensor, num_kv_heads: int, head_size: int
) -> torch.Tensor:
    """Normalize a packed cache to ``[2, blocks, slots, heads, record_bytes]``.

    Accepts ``torch.uint8`` or ``torch.int8`` framework cache tensors shaped
    ``[blocks, 2, slots, heads * record_bytes]`` and validates non-overlapping
    ``side_outer``, ``page_outer``, or ``slot_outer`` strides.
    """
    if head_size <= 0 or head_size % SCALE_GROUP_CHANNELS != 0:
        raise ValueError(
            "invalid int8_fp16_block head_size: "
            f"head_size={head_size} must be a positive multiple of "
            f"{SCALE_GROUP_CHANNELS}"
        )
    record_bytes = int8_fp16_record_bytes(head_size)
    if (
        kv_cache.dtype not in (torch.uint8, torch.int8)
        or kv_cache.ndim != 4
        or kv_cache.shape[1] != 2
        or kv_cache.shape[-1] != num_kv_heads * record_bytes
        or kv_cache.stride(-1) != 1
    ):
        raise ValueError(
            "invalid int8_fp16_block cache geometry: "
            f"dtype={kv_cache.dtype} shape={tuple(kv_cache.shape)} "
            f"stride={kv_cache.stride()} num_kv_heads={num_kv_heads} "
            f"record_bytes={record_bytes}"
        )
    view = kv_cache.unflatten(-1, (num_kv_heads, record_bytes)).transpose(0, 1)
    s0, s1, s2, s3, s4 = view.stride()
    page_span = view.shape[2] * s2
    side_outer = s1 >= page_span and s0 >= view.shape[1] * s1
    page_outer = s0 >= page_span and s1 >= 2 * s0
    slot_outer = s0 >= num_kv_heads * s3 and s2 >= 2 * s0 and s1 >= page_span
    if not (
        s4 == 1
        and s3 >= record_bytes
        and s2 >= num_kv_heads * s3
        and (side_outer or page_outer or slot_outer)
    ):
        raise ValueError(
            "invalid int8_fp16_block cache strides: "
            f"shape={tuple(view.shape)} stride={view.stride()} "
            f"record_bytes={record_bytes} page_span={page_span} "
            f"side_outer={side_outer} page_outer={page_outer} slot_outer={slot_outer}"
        )
    return view


def int8_fp16_read_views(
    cache: torch.Tensor, head_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``[pages, heads, slots, payload/scale]`` views, keeping strides.

    ``cache`` is ``[2, pages, slots, heads, record_bytes]``. Returns
    ``(key, value, k_scale, v_scale)`` where payloads are ``torch.int8``
    ``[pages, heads, block_size, head_size]`` and scales are ``torch.int32``
    ``[pages, heads, block_size, head_size // 32]``.
    """
    data_bytes = head_size
    sides = cache.unbind(0)
    payloads = tuple(
        side[..., :data_bytes].view(torch.int8).permute(0, 2, 1, 3) for side in sides
    )
    scales = tuple(
        side[..., data_bytes:].view(torch.int32).permute(0, 2, 1, 3) for side in sides
    )
    return payloads[0], payloads[1], scales[0], scales[1]

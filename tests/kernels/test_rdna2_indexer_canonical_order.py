# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Canonical column order of the sparse-attention indexer top-k on gfx10x.

With ``VLLM_RDNA2_MOE_DETERMINISTIC=1`` the radix top-k picks a fixed *set*
of columns, but the order it writes them in can still vary between runs.
The sparse attention kernels sum over the columns in the order given, so the
order changes the output bits. ``_canonicalize_indexer_columns`` sorts each
row's valid columns ascending and keeps the ``-1`` padding at the end.

CPU only.
"""

import pytest
import torch

from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
    _canonicalize_indexer_columns,
)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_sorts_valid_prefix_and_keeps_padding_last(dtype):
    idx = torch.tensor(
        [[7, 3, -1, 5, -1], [0, 1, 2, 3, 4], [-1, -1, -1, -1, -1], [9, -1, 2, -1, 4]],
        dtype=dtype,
    )
    _canonicalize_indexer_columns(idx)
    expected = torch.tensor(
        [[3, 5, 7, -1, -1], [0, 1, 2, 3, 4], [-1, -1, -1, -1, -1], [2, 4, 9, -1, -1]],
        dtype=dtype,
    )
    assert torch.equal(idx, expected)


def test_result_depends_only_on_selected_set():
    g = torch.Generator().manual_seed(0)
    rows, k, n = 64, 512, 200_000
    base = torch.stack([torch.randperm(n, generator=g)[:k] for _ in range(rows)])
    base[:, -37:] = -1  # short rows are padded with -1
    a = base.clone().to(torch.int32)
    perm = torch.stack([torch.randperm(k, generator=g) for _ in range(rows)])
    b = torch.gather(base, 1, perm).to(torch.int32)
    _canonicalize_indexer_columns(a)
    _canonicalize_indexer_columns(b)
    assert torch.equal(a, b)
    valid = a[:, : k - 37]
    assert bool((valid[:, 1:] > valid[:, :-1]).all())
    assert bool((a[:, k - 37 :] == -1).all())


def test_in_place_on_a_view():
    buf = torch.full((4, 8), -1, dtype=torch.int32)
    buf[:, :3] = torch.tensor([[5, 1, 3]] * 4, dtype=torch.int32)
    _canonicalize_indexer_columns(buf[:, :6])
    assert buf[0, :3].tolist() == [1, 3, 5]
    assert bool((buf[:, 3:] == -1).all())

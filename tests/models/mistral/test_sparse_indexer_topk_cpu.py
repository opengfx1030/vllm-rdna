# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU golden for the Mistral-5 sparse indexer's decode top-k selection stage
(ticket 08).

The full ``SparseAttnIndexer.forward`` is not CPU-runnable at the DSA indexer's
production width -- ``forward_cpu`` hard-caps ``topk_tokens == 512`` at
``sparse_attn_indexer.py:1571/:1655``, and ``Mistral5Indexer`` disables the
K-cache insert on CPU -- so per the OQ-5 ruling this golden mirrors the
SELECTION stage instead: a self-built explicit fp32 reference versus the
in-tree, CPU-runnable ``SparseIndexerTopk("torch")`` selector (the pure-torch
representative of the selection semantics the ROCm/Triton decode path runs),
plus an fp8 e4m3 quantize/dequantize round-trip for the index-query stage (the
in-tree ``per_token_group_quant_fp8`` op is CUDA/Triton-only).

Deterministic (seeded), exact where the math is exact (set equality on crafted
distinct scores -- no tie-break dependence), no mocks, no skips. Same authority
conventions as the GDP golden (``test_gdp_recurrence_cpu.py``) and the deepseek
CPU golden (``test_deepseek_v4_cpu_kernels.py``).
"""

import pytest
import torch

from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk

# e4m3fn precision: 3 mantissa bits -> half-ULP relative rounding error is
# 2**-4; subnormal spacing is 2**-9, so the absolute floor in the scaled domain
# is 2**-10.
_E4M3FN_MAX = 448.0
_E4M3_HALF_ULP = 2.0**-4
_E4M3_SUBNORMAL_FLOOR = 2.0**-10


def _crafted_distinct_logits(num_rows: int, width: int, seed: int) -> torch.Tensor:
    """Seeded logits with provably distinct values: a permutation of
    ``num_rows * width`` distinct ranks, so the top-k cut in every row is
    unambiguous (no tie-break dependence between the selector's masked-topk and
    the reference's stable sort) and the selection is non-trivial (each row sees
    a random subset of the ranks). The values are crafted, not a realistic score
    distribution -- the golden tests the SELECTION logic, which is
    distribution-independent."""
    gen = torch.Generator().manual_seed(seed)
    ranks = torch.randperm(num_rows * width, generator=gen).to(torch.float32)
    return (ranks / float(num_rows * width)).view(num_rows, width)


def _reference_decode_topk(
    logits: torch.Tensor, seq_lens: torch.Tensor, topk_tokens: int
) -> torch.Tensor:
    """Explicit fp32 reference for the decode top-k stage: per row, select the
    ``topk_tokens`` highest-scoring columns within ``[0, row_end)`` via a stable
    descending sort (deterministic tie-break: lower column wins), and -1-fill
    everything past the selected count. Deliberately a different mechanism from
    the in-tree selector's masked-fill + topk, so agreement is a real golden
    rather than a tautology."""
    num_rows = logits.shape[0]
    out = torch.full((num_rows, topk_tokens), -1, dtype=torch.int32)
    for r in range(num_rows):
        row_end = int(seq_lens[r].item())
        row = logits[r, :row_end]
        k = min(topk_tokens, row_end)
        order = torch.argsort(row, descending=True, stable=True)
        out[r, :k] = order[:k].to(torch.int32)
    return out


def _run_in_tree_selector(
    logits: torch.Tensor, seq_lens: torch.Tensor, topk_tokens: int
) -> torch.Tensor:
    """Run the in-tree CPU-runnable decode top-k stage -- ``SparseIndexerTopk``
    with the pure-torch backend -- into a -1-filled buffer."""
    topk_indices = torch.full((logits.shape[0], topk_tokens), -1, dtype=torch.int32)
    SparseIndexerTopk(backend="torch").forward(
        logits, seq_lens, 1, topk_indices, topk_tokens, logits.shape[1]
    )
    return topk_indices


def _assert_topk_indices_equal_unordered(
    actual: torch.Tensor, expected: torch.Tensor
) -> None:
    """Compare the selected token sets per row without requiring a deterministic
    order (mirrors the minimax top-k golden convention)."""
    assert actual.shape == expected.shape
    for a_row, e_row in zip(actual.tolist(), expected.tolist()):
        assert set(a_row) == set(e_row)


# (num_rows, per-row seq lens, topk_tokens). The nano case scales the production
# width proportionally (few tokens, small dims); the production case runs the
# real topk=2048 the DSA indexer selects. One row per case is shorter than topk
# to exercise the -1 fill, and the rest are longer so the selection is
# non-trivial.
_CASES = [
    pytest.param(4, [8, 12, 5, 8], 8, id="nano-topk8"),
    pytest.param(4, [4096, 3000, 2048, 1500], 2048, id="production-topk2048"),
]


@pytest.mark.parametrize("num_rows,seq_lens,topk_tokens", _CASES)
def test_sparse_indexer_topk_selection_matches_reference(
    num_rows, seq_lens, topk_tokens
):
    """The in-tree decode top-k stage selects the identical per-row token set as
    an independent explicit fp32 reference, on crafted distinct scores. Rows
    shorter than topk are -1-filled on both sides; longer rows exercise a real
    (non-trivial) selection."""
    width = max(seq_lens)
    logits = _crafted_distinct_logits(num_rows, width, seed=0)
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32)

    in_tree = _run_in_tree_selector(logits, seq_lens_t, topk_tokens)
    reference = _reference_decode_topk(logits, seq_lens_t, topk_tokens)
    _assert_topk_indices_equal_unordered(in_tree, reference)


def test_fp8_e4m3_index_quant_dequant_round_trip():
    """The indexer quantizes its index query q to fp8 e4m3 per token group
    (ue8m0 power-of-two scale) before the logits op. This golden checks the
    quantize -> dequantize round-trip preserves values within e4m3's precision
    (half-ULP relative error 2**-4, subnormal absolute floor 2**-10), using the
    same scale convention the in-tree kernel uses. The in-tree op is
    CUDA/Triton-only, so the round-trip is self-built (OQ-5)."""
    torch.manual_seed(0)
    n_groups, group_size = 4, 128  # nano-scaled indexer geometry
    q = torch.randn(n_groups, group_size, dtype=torch.float32) * 2.0

    # Mirror the in-tree scale rule: per-group amax -> ue8m0 power-of-two.
    amax = q.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
    scale = torch.exp2(torch.ceil(torch.log2(amax * (1.0 / _E4M3FN_MAX))))
    q_fp8 = (q / scale).clamp(-_E4M3FN_MAX, _E4M3FN_MAX).to(torch.float8_e4m3fn)
    q_dequant = q_fp8.float() * scale

    torch.testing.assert_close(
        q_dequant,
        q,
        rtol=_E4M3_HALF_ULP,
        atol=(scale * _E4M3_SUBNORMAL_FLOOR).max().item(),
    )
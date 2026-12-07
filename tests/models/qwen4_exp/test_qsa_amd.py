# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.models.qwen4_exp.amd import (
    model as _qwen4_exp_model,  # noqa: F401
)
from vllm.models.qwen4_exp.amd import ple_layer as ple_layer_module
from vllm.models.qwen4_exp.amd import qsa_indexer
from vllm.models.qwen4_exp.amd.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.amd.ops.qsa_prepare import (
    qsa_prepare,
    supports_fused_pre_indexer,
)
from vllm.models.qwen4_exp.amd.qsa_indexer import (
    QSAIndexer,
    apply_qsa_rmsnorm,
    apply_qsa_rope,
)
from vllm.platforms import current_platform
from vllm.platforms.rocm import on_gfx10x
from vllm.triton_utils import HAS_TRITON

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="AMD QSA requires ROCm",
)

requires_qsa_kernels = pytest.mark.skipif(
    not HAS_TRITON,
    reason="AMD QSA kernels require Triton",
)


@requires_qsa_kernels
@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("slack,force_chunk", [(0, False), (4096, True)])
def test_qsa_prefill_bounds_scoring_to_live_context(
    monkeypatch, prefill, slack, force_chunk
):
    """Unused cache capacity must not change selection or inflate prefill logits."""
    torch.manual_seed(620)
    q = torch.randn(5, 4, 128, device="cuda", dtype=torch.bfloat16).abs()
    cache = torch.randn(256, 256, 1, 128, device="cuda", dtype=torch.bfloat16).abs()
    table = torch.randperm(256, device="cuda").int().reshape(2, 128)
    requests = torch.tensor([0, 0, 1, 1, 1], device="cuda", dtype=torch.int32)
    positions = torch.tensor(
        [29, 30, 2096, 2097, 2098], device="cuda", dtype=torch.int32
    )
    lengths = torch.tensor([31, 2099], device="cuda", dtype=torch.int32)
    expected = qsa_ops.qsa_select_paged_tokens(
        q, cache, table, requests, positions, lengths, 2048, 4
    )
    widths = []
    original = qsa_ops.qsa_mqa_paged

    def score(*args, **kwargs):
        result = original(*args, **kwargs)
        widths.append(result[0].shape[1])
        return result

    monkeypatch.setattr(qsa_ops, "qsa_mqa_paged", score)
    if force_chunk:
        monkeypatch.setattr(qsa_ops, "_LOGITS_WORKSPACE_BYTES", 1)
    indexer = SimpleNamespace(
        compressed_key_cache=SimpleNamespace(kv_cache=cache),
        token_topk=2048,
        compress_ratio=4,
        _mono_qsa=None,  # --monokernel off
    )
    metadata = SimpleNamespace(
        block_table=table,
        token_to_req=requests,
        logical_positions=positions,
        seq_lens=lengths,
        max_seq_len=2099 + slack,
        num_prefills=int(prefill),
    )
    actual = QSAIndexer._select(indexer, q, metadata, None)
    torch.testing.assert_close(actual.sort().values, expected.sort().values)
    if prefill:
        assert max(widths) <= math.ceil(math.ceil(metadata.max_seq_len / 4) / 64) * 64
    else:
        assert set(widths) == {32768}
    if force_chunk:
        assert len(widths) == len(q)


def test_ple_ngram_embedding_custom_op_uses_resident_weight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer_name = "model.layers.0.ple"
    layer = ple_layer_module.Qwen4ExpPLELayer.__new__(ple_layer_module.Qwen4ExpPLELayer)
    torch.nn.Module.__init__(layer)
    layer.ple_embedding = torch.nn.Module()
    layer.ple_embedding.ngram_embedding = torch.nn.Embedding(8, 3)
    context = SimpleNamespace(no_compile_layers={layer_name: layer})
    monkeypatch.setattr(ple_layer_module, "get_forward_context", lambda: context)

    ngram_ids = torch.tensor([[0, 1], [2, 3]])
    output = torch.empty(2, 6)
    ple_layer_module.qwen4_exp_amd_ple_ngram_embedding(
        ngram_ids,
        output,
        layer_name,
    )

    expected = layer.ple_embedding.ngram_embedding(ngram_ids).flatten(-2)
    torch.testing.assert_close(output, expected)


def _qsa_sparse_paged_attention_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    output = torch.zeros_like(q)
    repeats = q.shape[1] // k_cache.shape[2]
    page_size = k_cache.shape[1]
    for row in range(q.shape[0]):
        logical = logical_indices[row]
        logical = logical[logical >= 0].long()
        if not logical.numel():
            continue
        request = token_to_req[row].long()
        pages = block_table[request, logical // page_size].long()
        offsets = logical % page_size
        keys = k_cache[pages, offsets].repeat_interleave(repeats, dim=1)
        values = v_cache[pages, offsets].repeat_interleave(repeats, dim=1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), keys.float())
        probabilities = torch.softmax(scores * softmax_scale, dim=-1)
        output[row] = torch.einsum("hk,khd->hd", probabilities, values.float()).to(
            q.dtype
        )
    return output


def test_qsa_rope_uses_platform_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    # RDNA takes the fused rotary_embedding fast path; check the generic one.
    monkeypatch.setattr(
        "vllm.models.qwen4_exp.amd.qsa_indexer.on_rdna_family", lambda: False
    )
    tensor = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)
    positions = torch.tensor([0, 1])
    calls = []

    def apply_rotary_emb(
        rotary_input: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        calls.append((rotary_input, cos, sin))
        return rotary_input + 1

    rotary_emb = SimpleNamespace(
        rotary_dim=2,
        apply_rotary_emb=apply_rotary_emb,
        _match_cos_sin_cache_dtype=lambda _: torch.zeros(2, 4),
    )

    output = apply_qsa_rope(rotary_emb, positions, tensor)

    assert len(calls) == 1
    torch.testing.assert_close(output[..., :2], tensor[..., :2] + 1)
    torch.testing.assert_close(output[..., 2:], tensor[..., 2:])


def test_qsa_rmsnorm_uses_portable_implementation(default_vllm_config) -> None:
    norm = GemmaRMSNorm(4, eps=1e-6)
    norm.weight.data.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]))
    tensor = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    output = apply_qsa_rmsnorm(norm, tensor)

    torch.testing.assert_close(output, norm.forward_native(tensor))


def _make_attn(*, use_fused: bool) -> SimpleNamespace:
    """The main-attention fields the fused QSA prepare reads from its owner."""
    return SimpleNamespace(
        use_fused_qsa_prepare=use_fused,
        kv_cache=torch.zeros(1, 2, 16, 8),
        kv_cache_dtype="auto",
        q_norm=GemmaRMSNorm(4, eps=1e-6),
        k_norm=GemmaRMSNorm(4, eps=1e-6),
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )


def _make_indexer(
    monkeypatch: pytest.MonkeyPatch, *, use_fused: bool, num_tokens: int = 2
) -> QSAIndexer:
    """A QSAIndexer whose unfused path runs for real, with no projection weights.

    Both branches have to be reachable: a fused-path test is only meaningful if
    the unfused one it replaces would otherwise have executed.
    """
    heads, head_dim = 2, 4
    indexer = QSAIndexer.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.index_n_heads = heads
    indexer.index_kv_heads = 1
    indexer.index_head_dim = head_dim
    indexer.compress_ratio = 2
    indexer.indexer_dtype = torch.bfloat16
    indexer.use_fused_pre_indexer = use_fused
    indexer.skip_topk = True
    # The merged forward reads both hooks unguarded; neither is built here.
    indexer._mono_qsa = None
    indexer._hip_qsa = None
    indexer.index_qk_proj = lambda hidden_states: (
        torch.zeros(hidden_states.shape[0], (heads + 1) * head_dim),
        None,
    )
    indexer.q_layernorm = GemmaRMSNorm(head_dim, eps=1e-6)
    indexer.k_layernorm = GemmaRMSNorm(head_dim, eps=1e-6)
    indexer.rotary_emb = SimpleNamespace(
        cos_sin_cache=torch.zeros(16, head_dim),
        rotary_dim=head_dim // 2,
        apply_rotary_emb=lambda tensor, cos, sin: tensor,
        _match_cos_sin_cache_dtype=lambda _: torch.zeros(16, head_dim),
    )
    # The raw cache's full width carries the MRoPE position tail that the fused
    # kernel writes; key_cache is only the leading key columns.
    indexer.raw_key_cache = SimpleNamespace(
        kv_cache=torch.zeros(1, 4, 1, head_dim + 12),
        key_cache=torch.zeros(1, 4, 1, head_dim),
        cache_rope_positions=True,
        rope_position_offset=head_dim,
    )
    indexer.compressed_key_cache = SimpleNamespace(
        kv_cache=torch.zeros(1, 2, 1, head_dim)
    )
    raw_metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        slot_mapping=torch.arange(num_tokens),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
        logical_positions=torch.arange(num_tokens),
        token_to_req=torch.zeros(num_tokens, dtype=torch.int32),
    )
    compressed_metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        slot_mapping=torch.arange(num_tokens),
        k_work_metadata=torch.zeros(1, 2, dtype=torch.int32),
    )
    monkeypatch.setattr(
        indexer, "_metadata", lambda: (raw_metadata, compressed_metadata)
    )
    indexer.test_metadata = (raw_metadata, compressed_metadata)
    return indexer


@pytest.mark.usefixtures("default_vllm_config")
def test_qsa_fused_prepare_replaces_the_unfused_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    indexer = _make_indexer(monkeypatch, use_fused=True)
    attn = _make_attn(use_fused=True)
    calls = []
    main_outputs = (torch.empty(0), torch.empty(0))

    def fake_prepare(*args, **kwargs):
        calls.append((args, kwargs))
        return main_outputs

    monkeypatch.setattr(qsa_indexer, "qsa_prepare", fake_prepare)
    monkeypatch.setattr(
        QSAIndexer,
        "_update_and_compress",
        lambda *args, **kwargs: pytest.fail("fused path ran the unfused chain"),
    )
    rows = torch.tensor([[3, 1, -1], [5, 2, 0]], dtype=torch.int32)
    qkv = torch.zeros(4, 16)
    slot_mapping = torch.arange(4)
    gate_out = torch.empty(4, 1, 4)

    actual, actual_main = QSAIndexer.forward(
        indexer,
        torch.zeros(2, 8),
        torch.tensor([7, 8]),
        rows,
        attn=attn,
        qkv=qkv,
        slot_mapping=slot_mapping,
        gate_out=gate_out,
    )

    assert actual is rows
    assert actual_main is main_outputs
    assert len(calls) == 1
    args, kwargs = calls[0]
    passed = inspect.signature(qsa_prepare).bind(*args, **kwargs).arguments
    _, compressed_metadata = indexer.test_metadata
    # The kernel addresses the raw cache at its full width and writes the MRoPE
    # position tail itself, so it needs kv_cache, not the key_cache view.
    assert passed["state_cache"] is indexer.raw_key_cache.kv_cache
    assert passed["compressed_cache"] is indexer.compressed_key_cache.kv_cache
    assert passed["k_work_metadata"] is compressed_metadata.k_work_metadata
    assert passed["compress_ratio"] == indexer.compress_ratio
    assert passed["rope_pos_offset"] == indexer.index_head_dim
    # Main attention: only the real tokens, the vLLM cache viewed per token,
    # and the gate landing in the caller's buffer.
    assert passed["main_qkv"].shape[0] == 2
    assert passed["main_qkv"].data_ptr() == qkv.data_ptr()
    assert passed["main_slot_mapping"].shape == (2,)
    assert passed["main_kv_cache"].shape == (1, 16, 2, 8)
    assert passed["main_kv_cache"].data_ptr() == attn.kv_cache.data_ptr()
    assert passed["main_gate_out"].shape[0] == 2
    assert passed["main_gate_out"].data_ptr() == gate_out.data_ptr()
    assert passed["main_q_norm_weight"] is attn.q_norm.weight
    assert passed["main_k_norm_weight"] is attn.k_norm.weight


@pytest.mark.usefixtures("default_vllm_config")
def test_qsa_unsupported_config_keeps_the_unfused_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    indexer = _make_indexer(monkeypatch, use_fused=False)
    monkeypatch.setattr(
        qsa_indexer,
        "qsa_prepare",
        lambda *args, **kwargs: pytest.fail("unfused path ran the fused kernel"),
    )
    updates = []
    monkeypatch.setattr(
        QSAIndexer,
        "_update_and_compress",
        lambda *args, **kwargs: updates.append(args),
    )
    rows = torch.tensor([[3, 1, -1], [5, 2, 0]], dtype=torch.int32)

    actual, main_outputs = QSAIndexer.forward(
        indexer,
        torch.zeros(2, 8),
        torch.tensor([7, 8]),
        rows,
        attn=_make_attn(use_fused=False),
    )

    assert actual is rows
    assert main_outputs is None
    assert len(updates) == 1


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        pytest.param({}, True, id="qwen3_8_flash_next"),
        pytest.param({"is_neox_style": False}, False, id="not-neox"),
        pytest.param({"rotary_dim": 128}, False, id="rotary-dim"),
        pytest.param({"mrope_interleaved": False}, False, id="mrope-not-interleaved"),
        pytest.param({"mrope_section": (11, 11, 10, 0)}, False, id="mrope-section-len"),
    ],
)
def test_fused_pre_indexer_gate_is_config_shaped(overrides, expected) -> None:
    # Qwen3.8-Flash-Next's indexer geometry, which both vendors satisfy.
    rotary = SimpleNamespace(
        rotary_dim=64,
        is_neox_style=True,
        mrope_section=(11, 11, 10),
        mrope_interleaved=True,
    )
    for name, value in overrides.items():
        setattr(rotary, name, value)

    assert (
        supports_fused_pre_indexer(
            rotary, head_dim=128, num_kv_heads=1, compress_ratio=4
        )
        is expected
    )


@pytest.mark.parametrize(
    ("use_rdna2", "block_topk", "canonical_order"),
    [
        # The HIP expansion sorts the radix top-k's unordered block ids so
        # attention reduces them in a fixed order; its sort holds 512 ids.
        pytest.param(True, 2, True, id="rdna2"),
        pytest.param(True, 512, True, id="rdna2-512-blocks"),
        pytest.param(True, 513, False, id="rdna2-513-blocks"),
        pytest.param(False, 2, False, id="triton"),
    ],
)
def test_qsa_selection_uses_portable_topk_on_rocm(
    monkeypatch: pytest.MonkeyPatch,
    use_rdna2: bool,
    block_topk: int,
    canonical_order: bool,
) -> None:
    rows = 2
    compress_ratio = 4
    token_topk = block_topk * compress_ratio
    blocks = torch.empty((rows, block_topk), dtype=torch.int32)
    visible_blocks = torch.tensor([4, 6], dtype=torch.int32)
    logits = torch.empty((rows, 8), dtype=torch.float32)
    selection_output = torch.empty(
        (rows, token_topk + compress_ratio - 1), dtype=torch.int32
    )
    topk_call: dict[str, Any] = {}
    expand_call: dict[str, Any] = {}

    monkeypatch.setattr(
        qsa_ops,
        "qsa_mqa_paged",
        lambda *args, **kwargs: (logits, visible_blocks),
    )
    monkeypatch.setattr(qsa_ops.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(
        qsa_ops.qsa_rdna2, "qsa_use_rdna2", lambda dtype=None: use_rdna2
    )

    def top_k_per_row_decode(
        topk_logits,
        next_n,
        seq_lens,
        raw_topk_indices,
        num_rows,
        stride0,
        stride1,
        topk_tokens,
    ) -> None:
        topk_call.update(
            logits=topk_logits,
            next_n=next_n,
            seq_lens=seq_lens,
            raw_topk_indices=raw_topk_indices,
            num_rows=num_rows,
            strides=(stride0, stride1),
            topk_tokens=topk_tokens,
        )
        raw_topk_indices.zero_()

    def expand_qsa_block_indices(*args, **kwargs) -> None:
        expand_call.update(kwargs)
        args[-1].fill_(-1)

    monkeypatch.setattr(qsa_ops.ops, "top_k_per_row_decode", top_k_per_row_decode)
    monkeypatch.setattr(
        qsa_ops,
        "expand_qsa_block_indices_cuda",
        expand_qsa_block_indices,
    )

    output = qsa_ops.qsa_select_paged_tokens(
        torch.empty((rows, 1, 1)),
        torch.empty((1, 4, 1, 1)),
        torch.empty((1, 2), dtype=torch.int32),
        torch.zeros(rows, dtype=torch.int32),
        torch.arange(rows, dtype=torch.int32),
        torch.tensor([8], dtype=torch.int32),
        token_topk,
        compress_ratio,
        selection_output,
    )

    assert output is selection_output
    assert torch.all(output == -1)
    assert topk_call["logits"] is logits
    assert topk_call["next_n"] == 1
    assert topk_call["seq_lens"] is visible_blocks
    assert topk_call["raw_topk_indices"].shape == blocks.shape
    assert topk_call["num_rows"] == rows
    assert topk_call["strides"] == (logits.stride(0), logits.stride(1))
    assert topk_call["topk_tokens"] == block_topk
    assert expand_call == {"canonical_order": canonical_order}


@requires_qsa_kernels
@pytest.mark.parametrize("use_fp8", [False, True])
@pytest.mark.parametrize(
    "num_rows,num_query_heads,num_kv_heads,page_size",
    [
        pytest.param(1, 24, 2, 1792, id="tp1_split64"),
        pytest.param(16, 12, 1, 1792, id="tp2_split32"),
        pytest.param(32, 6, 1, 1024, id="tp4_split8"),
        pytest.param(257, 6, 1, 1024, id="tp4_split4"),
        pytest.param(513, 6, 1, 1024, id="tp4_split1"),
    ],
)
def test_qsa_sparse_paged_attention_matches_reference(
    num_rows: int,
    num_query_heads: int,
    num_kv_heads: int,
    page_size: int,
    use_fp8: bool,
) -> None:
    torch.manual_seed(2)
    head_dim = 256
    num_requests = 2
    num_selected_pages = 64
    num_pages_per_request = num_selected_pages + 1
    num_cache_blocks = num_requests * num_pages_per_request
    indexer_budget = 2048
    indexer_compress_ratio = 4
    selection_width = indexer_budget + indexer_compress_ratio - 1
    q = torch.randn(
        num_rows, num_query_heads, head_dim, device="cuda", dtype=torch.bfloat16
    )
    kv_cache = torch.randn(
        num_cache_blocks,
        page_size,
        num_kv_heads,
        2 * head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    if use_fp8:
        fp8_dtype = current_platform.fp8_dtype()
        # The kernel's contract is that the cache already holds values in
        # the attention dtype's numeric space; quantize the stored cache and
        # have the reference consume the stored (quantized) values upcast
        # to float, not the original bf16 — the fp8 cast is lossy.
        kv_stored = kv_cache.to(fp8_dtype)
        k_cache, v_cache = kv_stored.split(head_dim, dim=-1)
        ref_k, ref_v = k_cache.float(), v_cache.float()
    else:
        k_cache, v_cache = kv_cache.split(head_dim, dim=-1)
        ref_k, ref_v = k_cache, v_cache
    block_table = (
        torch.randperm(num_cache_blocks, device="cuda")
        .reshape(num_requests, num_pages_per_request)
        .to(torch.int32)
    )
    rows_per_request = math.ceil(num_rows / num_requests)
    row_indices = torch.arange(num_rows, device="cuda", dtype=torch.int32)
    token_to_req = row_indices // rows_per_request
    request_row_counts = torch.tensor(
        [rows_per_request, num_rows - rows_per_request],
        device="cuda",
        dtype=torch.int32,
    )

    context_length = num_pages_per_request * page_size - 1
    block_topk = indexer_budget // indexer_compress_ratio
    compressed_blocks_per_page = page_size // indexer_compress_ratio
    selection = torch.arange(block_topk, device="cuda")
    selected_pages = selection % num_selected_pages
    selected_offsets = selection // num_selected_pages
    row_shifts = 2 * row_indices.unsqueeze(1)
    selected_offsets = (selected_offsets + row_shifts) % compressed_blocks_per_page
    block_indices = (selected_pages * compressed_blocks_per_page + selected_offsets).to(
        torch.int32
    )
    rows_within_request = row_indices % rows_per_request
    query_positions = (
        context_length - request_row_counts[token_to_req.long()] + rows_within_request
    ).to(torch.int64)
    sequence_lengths = torch.full(
        (num_requests,), context_length, device="cuda", dtype=torch.int32
    )
    logical_indices = qsa_ops.expand_qsa_block_indices_cuda(
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        indexer_compress_ratio,
        indexer_budget,
    )
    assert logical_indices.shape == (num_rows, selection_width)

    actual = qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
    )
    expected = _qsa_sparse_paged_attention_reference(
        q,
        ref_k,
        ref_v,
        logical_indices,
        block_table,
        token_to_req,
        q.shape[-1] ** -0.5,
    )

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@requires_qsa_kernels
@pytest.mark.parametrize("is_neox_style", [True, False])
def test_qsa_rope_multimodal_uses_hip_mrope(
    is_neox_style: bool, default_vllm_config, monkeypatch
) -> None:
    """2-D (multimodal) positions must match ``triton_mrope`` on gfx1030."""
    if not on_gfx10x():
        pytest.skip("HIP M-RoPE kernel is gfx1030-only")
    from vllm.model_executor.layers.rotary_embedding.mrope import (
        MRotaryEmbedding,
        triton_mrope,
    )

    head_dim, rotary_dim = 256, 64
    rope = MRotaryEmbedding(
        head_size=head_dim,
        rotary_dim=rotary_dim,
        max_position_embeddings=64,
        base=10000.0,
        is_neox_style=is_neox_style,
        dtype=torch.float16,
        mrope_section=[11, 11, 10],
        mrope_interleaved=True,
    ).cuda()

    torch.manual_seed(0)
    num_tokens, num_heads = 6, 4
    positions = torch.randint(0, 16, (3, num_tokens), device="cuda")
    tensor = torch.randn(
        num_tokens, num_heads, head_dim, dtype=torch.float16, device="cuda"
    )

    cos, sin = rope._match_cos_sin_cache_dtype(tensor)[positions].chunk(2, dim=-1)
    reference, _ = triton_mrope(
        tensor.clone().reshape(num_tokens, -1),
        tensor.new_empty((num_tokens, head_dim)),
        cos,
        sin,
        rope.mrope_section,
        head_dim,
        rotary_dim,
        rope.mrope_interleaved,
        rope.is_neox_style,
    )

    def _no_triton(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("Triton M-RoPE must not run on gfx1030")

    monkeypatch.setattr(
        "vllm.models.qwen4_exp.amd.qsa_indexer.triton_mrope", _no_triton
    )
    output = apply_qsa_rope(rope, positions, tensor)
    torch.testing.assert_close(
        output.reshape(num_tokens, -1), reference, atol=1e-3, rtol=1e-2
    )


@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "fp8_e4m3"])
def test_qsa_impl_constructs_with_fp8_kv(kv_cache_dtype: str) -> None:
    """QSA accepts FP8 KV cache dtypes without probing FlashAttention."""
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAImpl

    impl = Qwen4ExpQSAImpl(
        num_heads=24,
        head_size=128,
        scale=0.088,
        num_kv_heads=2,
        kv_cache_dtype=kv_cache_dtype,
    )
    assert impl.kv_cache_dtype == kv_cache_dtype


def test_mono_qsa_epilogue_accepts_1d_positions_with_mrope_config(
    default_vllm_config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MTP passes 1-D positions even when vision-cap configures MRoPE; the HIP
    epilogue gate must dispatch with sec_h=sec_w=0 instead of returning None."""
    from vllm.models.qwen4_exp.amd.mono.rdna2 import qsa as mono_qsa

    calls: list[tuple[int, int, tuple[int, ...]]] = []

    def _fake_epilogue(
        qk,
        q,
        qw,
        kw,
        q_eps,
        k_eps,
        norm_beta,
        cache,
        positions,
        rotary_dim,
        sec_h,
        sec_w,
        *rest,
    ):
        calls.append((sec_h, sec_w, tuple(positions.shape)))

    monkeypatch.setattr(mono_qsa, "_has_hip_epilogue", lambda: True)
    monkeypatch.setattr(
        torch.ops._rocm_C,
        "mono_qsa_epilogue_rdna2",
        _fake_epilogue,
        raising=False,
    )

    n = 4
    qk = torch.zeros((n, 5 * 128), dtype=torch.float16)
    q_norm = GemmaRMSNorm(128, eps=1e-6).to(dtype=torch.float16)
    k_norm = GemmaRMSNorm(128, eps=1e-6).to(dtype=torch.float16)
    cache = torch.zeros((64, 64), dtype=torch.float16)
    rotary_emb = SimpleNamespace(
        mrope_section=[11, 11, 10],
        mrope_interleaved=True,
        is_neox_style=True,
        rotary_dim=64,
        _match_cos_sin_cache_dtype=lambda _: cache,
    )
    raw_meta = SimpleNamespace(
        max_query_len=4,
        block_table=torch.zeros((1, 4), dtype=torch.int32),
        token_to_req=torch.zeros((n,), dtype=torch.int32),
        query_start_loc=torch.tensor([0, n], dtype=torch.int32),
        logical_positions=torch.arange(n, dtype=torch.int32),
        slot_mapping=torch.arange(n, dtype=torch.int64),
    )
    comp_meta = SimpleNamespace(slot_mapping=torch.arange(n, dtype=torch.int64))
    c_cache = torch.zeros((1, 16, 1, 128), dtype=torch.float16)
    r_cache = torch.zeros((1, 16, 1, 128), dtype=torch.float16)
    p_cache = torch.zeros((1, 16, 3), dtype=torch.int64)

    # 1-D positions (MTP) must dispatch with sec_h=sec_w=0.
    pos_1d = torch.arange(n, dtype=torch.int64)
    out_1d = mono_qsa.epilogue(
        q_norm,
        k_norm,
        rotary_emb,
        qk,
        pos_1d,
        raw_meta,
        comp_meta,
        4,
        c_cache,
        r_cache,
        p_cache,
    )
    assert out_1d is not None
    assert out_1d.shape == (n, 4, 128)
    assert calls[-1] == (0, 0, (n,))

    # 2-D interleaved positions (target) must dispatch with sec_h=11, sec_w=10.
    pos_2d = torch.arange(3 * n, dtype=torch.int64).view(3, n)
    out_2d = mono_qsa.epilogue(
        q_norm,
        k_norm,
        rotary_emb,
        qk,
        pos_2d,
        raw_meta,
        comp_meta,
        4,
        c_cache,
        r_cache,
        p_cache,
    )
    assert out_2d is not None
    assert calls[-1] == (11, 10, (3, n))

    # 2-D non-interleaved MRoPE must still return None.
    rotary_emb.mrope_interleaved = False
    assert (
        mono_qsa.epilogue(
            q_norm,
            k_norm,
            rotary_emb,
            qk,
            pos_2d,
            raw_meta,
            comp_meta,
            4,
            c_cache,
            r_cache,
            p_cache,
        )
        is None
    )


@pytest.mark.parametrize(
    ("language_model_only", "mrope_interleaved", "dtype", "expected"),
    [
        (False, True, torch.float16, True),
        (False, True, torch.bfloat16, True),
        (True, False, torch.float16, True),
        (False, False, torch.float16, False),
        (False, True, torch.float32, False),
    ],
)
def test_qsa_fused_qk_norm_rope_gate_supports_interleaved_mrope(
    default_vllm_config,
    monkeypatch: pytest.MonkeyPatch,
    language_model_only: bool,
    mrope_interleaved: bool,
    dtype: torch.dtype,
    expected: bool,
) -> None:
    """Qwen4ExpQSAAttention enables fused QK-norm+RoPE+gate when vision-cap
    clears language_model_only as long as rotary_emb uses interleaved MRoPE
    in FP16/BF16."""
    from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding
    from vllm.models.qwen4_exp.amd import qsa as amd_qsa

    rope = MRotaryEmbedding(
        head_size=256,
        rotary_dim=64,
        max_position_embeddings=128,
        base=10000.0,
        is_neox_style=True,
        dtype=dtype,
        mrope_section=[11, 11, 10],
        mrope_interleaved=mrope_interleaved,
    )
    monkeypatch.setattr(amd_qsa, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(amd_qsa, "get_rope", lambda **kwargs: rope)
    monkeypatch.setattr(
        amd_qsa, "QKVParallelLinear", lambda *a, **kw: torch.nn.Identity()
    )
    monkeypatch.setattr(
        amd_qsa, "RowParallelLinear", lambda *a, **kw: torch.nn.Identity()
    )
    monkeypatch.setattr(
        amd_qsa,
        "QSAIndexer",
        lambda **kw: SimpleNamespace(use_fused_pre_indexer=False, output_width=2048),
    )

    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto", kv_cache_dtype_skip_layers=[]),
        model_config=SimpleNamespace(
            dtype=torch.float16,
            multimodal_config=SimpleNamespace(
                language_model_only=language_model_only,
                is_multimodal_pruning_enabled=lambda: False,
            ),
            hf_config=SimpleNamespace(),
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
        compilation_config=SimpleNamespace(static_forward_context={}),
        speculative_config=None,
        additional_config=None,
    )
    text_cfg = SimpleNamespace(
        hidden_size=2560,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        is_causal=True,
        max_position_embeddings=128,
        rope_parameters={},
        rms_norm_eps=1e-6,
    )
    attn = amd_qsa.Qwen4ExpQSAAttention(
        vllm_config=vllm_config,
        config=text_cfg,
        layer_id=0,
        prefix="model.layers.0.self_attn",
    )
    assert attn.use_fused_qk_norm_rope_gate is expected


def test_qsa_select_paged_tokens_skips_topk_workspace_on_rocm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ROCm uses ops.top_k_per_row_decode and must not allocate the 1 MiB
    CUDA-only topk_workspace buffer."""
    alloc_shapes: list[tuple[int, ...]] = []
    orig_empty = torch.empty

    def _tracking_empty(size, *args, **kwargs):
        if isinstance(size, (tuple, list)):
            alloc_shapes.append(tuple(size))
        return orig_empty(size, *args, **kwargs)

    monkeypatch.setattr(qsa_ops.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(torch, "empty", _tracking_empty)
    monkeypatch.setattr(
        qsa_ops,
        "qsa_mqa_paged",
        lambda q, *a, **kw: (
            orig_empty((q.shape[0], 64), dtype=torch.float32),
            torch.full((q.shape[0],), 64, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(qsa_ops.ops, "top_k_per_row_decode", lambda *a, **kw: None)
    monkeypatch.setattr(qsa_ops, "expand_qsa_block_indices_cuda", lambda *a, **kw: None)

    q = orig_empty((4, 4, 128), dtype=torch.float16)
    k_cache = orig_empty((1, 64, 1, 128), dtype=torch.float16)
    page_table = torch.zeros((1, 4), dtype=torch.int32)
    token_to_req = torch.zeros((4,), dtype=torch.int32)
    query_pos = torch.arange(4, dtype=torch.int32)
    seq_lens = torch.tensor([64], dtype=torch.int32)
    out = orig_empty((4, 256 + 4 - 1), dtype=torch.int32)

    qsa_ops.qsa_select_paged_tokens(
        q, k_cache, page_table, token_to_req, query_pos, seq_lens, 256, 4, out
    )
    assert (qsa_ops._TOPK_WORKSPACE_BYTES,) not in alloc_shapes


@pytest.mark.parametrize("is_circular", [True, False])
def test_qsa_indexer_builder_update_draft_decode_metadata_in_place(
    monkeypatch: pytest.MonkeyPatch,
    is_circular: bool,
) -> None:
    """QSAIndexerMetadataBuilder enables in-place draft decode metadata update
    on RDNA2 and passes num_mapped_tokens=-1 with common_slot_mapping into
    build_qsa_metadata_rdna2."""
    from vllm.models.qwen4_exp.common import qsa_indexer as common_qsa_idx
    from vllm.v1.kv_cache_interface import CircularBufferSpec, MLAAttentionSpec

    monkeypatch.setattr(common_qsa_idx, "on_rdna2_hip", lambda: True)
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        torch.ops._rocm_C,
        "build_qsa_metadata_rdna2",
        lambda *args: calls.append(args),
        raising=False,
    )

    spec = (
        CircularBufferSpec(
            block_size=8,
            num_kv_heads=1,
            head_size=128,
            head_size_v=0,
            dtype=torch.float16,
        )
        if is_circular
        else MLAAttentionSpec(
            block_size=1024,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float16,
            tokens_per_state=4,
        )
    )
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32, max_num_seqs=8),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=None,
    )
    builder = common_qsa_idx.QSAIndexerMetadataBuilder(
        kv_cache_spec=spec,
        layer_names=["mtp.layers.48.self_attn.indexer.cache"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )
    assert builder.supports_draft_decode_metadata_update is True

    num_reqs = 4
    num_tokens = 4
    qsl = torch.arange(num_reqs + 1, dtype=torch.int32)
    common = SimpleNamespace(
        num_reqs=num_reqs,
        num_actual_tokens=num_tokens,
        max_query_len=1,
        max_seq_len=32,
        query_start_loc=qsl,
        query_start_loc_cpu=qsl,
        seq_lens=torch.full((num_reqs,), 16, dtype=torch.int32),
        slot_mapping=torch.arange(num_tokens, dtype=torch.int64),
        block_table_tensor=torch.ones((num_reqs, 4), dtype=torch.int32),
    )
    monkeypatch.setattr(
        common_qsa_idx,
        "build_qsa_metadata",
        lambda c, t2r, lp, vb, sm, **kw: (
            t2r[:num_tokens],
            lp[:num_tokens],
            vb[:num_tokens],
            sm[:num_tokens],
        ),
    )
    meta = builder.build(0, common)
    assert meta.common_slot_mapping is common.slot_mapping

    builder.update_draft_decode_metadata(meta)
    assert len(calls) == 1
    args = calls[0]
    assert args[0] is meta.query_start_loc
    assert args[1] is meta.seq_lens
    assert args[2] is common.slot_mapping
    assert args[3] is meta.block_table
    assert args[4] is meta.token_to_req
    assert args[5] is meta.logical_positions
    assert args[6] is meta.visible_blocks
    assert args[7] is meta.slot_mapping
    assert args[9] == num_reqs
    assert args[10] == -1  # on-device num_mapped_tokens sentinel
    assert args[11] == num_tokens
    if is_circular:
        assert args[8] is None
        assert args[18] == 8
    else:
        assert args[8] is meta.k_work_metadata
        assert args[17] == 4
        assert args[18] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("is_circular", [True, False])
def test_qsa_indexer_builder_update_draft_decode_metadata_gpu_parity(
    is_circular: bool,
) -> None:
    """Real-GPU parity: update_draft_decode_metadata matches fresh build()
    bit-for-bit after advancing seq_lens and slot_mapping in place, including
    when trailing CUDA-graph padded requests have zero tokens."""
    from vllm.models.qwen4_exp.common import qsa_indexer as common_qsa_idx
    from vllm.v1.kv_cache_interface import CircularBufferSpec, MLAAttentionSpec

    if not (
        common_qsa_idx.on_rdna2_hip()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "build_qsa_metadata_rdna2")
    ):
        pytest.skip("RDNA2 build_qsa_metadata_rdna2 not available")

    device = torch.device("cuda")
    spec = (
        CircularBufferSpec(
            block_size=8,
            num_kv_heads=1,
            head_size=128,
            head_size_v=0,
            dtype=torch.float16,
        )
        if is_circular
        else MLAAttentionSpec(
            block_size=1024,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float16,
            tokens_per_state=4,
        )
    )
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32, max_num_seqs=8),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=None,
    )
    builder = common_qsa_idx.QSAIndexerMetadataBuilder(
        kv_cache_spec=spec,
        layer_names=["mtp.layers.48.self_attn.indexer.cache"],
        vllm_config=vllm_config,
        device=device,
    )
    ref_builder = common_qsa_idx.QSAIndexerMetadataBuilder(
        kv_cache_spec=spec,
        layer_names=["mtp.layers.48.self_attn.indexer.cache"],
        vllm_config=vllm_config,
        device=device,
    )
    assert builder.supports_draft_decode_metadata_update is True

    # 2 active requests padded to 4 (matching CUDA graph padding).
    qsl_cpu = torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32)
    qsl = qsl_cpu.to(device)
    seq_lens = torch.tensor([16, 25, 0, 0], dtype=torch.int32, device=device)
    slot_mapping = torch.tensor([100, 200, -1, -1], dtype=torch.int64, device=device)
    block_table = torch.tensor(
        [[1, 2, 0, 0], [3, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        dtype=torch.int32,
        device=device,
    )
    common = SimpleNamespace(
        num_reqs=4,
        num_actual_tokens=4,
        max_query_len=1,
        max_seq_len=64,
        query_start_loc=qsl,
        query_start_loc_cpu=qsl_cpu,
        seq_lens=seq_lens,
        slot_mapping=slot_mapping,
        block_table_tensor=block_table,
    )
    meta = builder.build(0, common)

    # Simulate draft step k -> k+1 in-place buffer updates.
    seq_lens[:2] += 1
    slot_mapping[:2] += 1
    builder.update_draft_decode_metadata(meta)

    ref_meta = ref_builder.build(0, common)
    assert torch.equal(meta.token_to_req, ref_meta.token_to_req)
    assert torch.equal(meta.logical_positions, ref_meta.logical_positions)
    assert torch.equal(meta.visible_blocks, ref_meta.visible_blocks)
    assert torch.equal(meta.slot_mapping, ref_meta.slot_mapping)
    # Padded tail rows must remain unmapped (-1).
    assert meta.slot_mapping[2:].tolist() == [-1, -1]
    if not is_circular:
        assert torch.equal(meta.k_work_metadata, ref_meta.k_work_metadata)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the plumbing around the HIP serving path of Inkling-2.

``test_serving_path_gpu.py`` runs the kernels.  This file pins what needs no GPU: the
guard that refuses shapes the native kernels were not written for, the selection of the
path, the bound of the split-K workspace over every batch shape the split policy can
produce, the aliasing of the persistent workspace views and the launch count of the
same-step prefix-cache fix.

    env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES= \
        PYTHONPATH=$TREE:$TFM_MAIN pytest \
        tests/models/inkling2_loop/test_serving_path_cpu.py -q
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm.models.inkling2_loop.amd.glue")
pytest.importorskip("transformers")

from paged_harness import text_config  # noqa: E402

from vllm import _custom_ops as ops  # noqa: E402
from vllm.models.inkling2_loop.amd import attention as attention_mod  # noqa: E402
from vllm.models.inkling2_loop.amd import glue as glue_mod  # noqa: E402
from vllm.models.inkling2_loop.amd import moe as moe_mod  # noqa: E402
from vllm.models.inkling2_loop.amd import state as state_mod  # noqa: E402
from vllm.models.inkling2_loop.configs import Inkling2LoopTextConfig  # noqa: E402

# attention shapes of the native kernels (head_dim 128, d_rel 16, GQA group 3)
HIP_SHAPE = {"head_dim": 128, "d_rel": 16, "num_heads": 6, "num_kv_heads": 2}


def test_inkling2_mini_shapes_are_supported():
    glue_mod.check_kernel_shapes(Inkling2LoopTextConfig())  # the real model's defaults
    glue_mod.check_kernel_shapes(text_config(**HIP_SHAPE))
    # odd q-head counts per rank (e.g. 3/1 at TP=8, 9/3) are supported with even
    # sink row-stride padding
    glue_mod.check_kernel_shapes(
        text_config(**{**HIP_SHAPE, "num_heads": 3, "num_kv_heads": 1})
    )
    glue_mod.check_kernel_shapes(
        text_config(**{**HIP_SHAPE, "num_heads": 9, "num_kv_heads": 3})
    )


def test_the_default_tiny_checkpoint_is_refused_with_every_reason():
    with pytest.raises(ValueError, match="VLLM_INKLING2_PATH=reference") as err:
        glue_mod.check_kernel_shapes(text_config())  # head_dim 32, d_rel 8, 4 / 2 heads
    for needle in ("head_dim=32", "swa_head_dim=32", "d_rel=8"):
        assert needle in str(err.value)


@pytest.mark.parametrize(
    ("overrides", "needle"),
    [
        ({"head_dim": 64}, "head_dim=64"),
        ({"d_rel": 8}, "d_rel=8"),
        ({"conv_kernel": 3}, "sconv_kernel_size=3"),
        ({"num_heads": 10, "num_kv_heads": 2}, "full heads 10/2"),  # group 5
        ({"hidden_size": 4128}, "hidden_size=4128"),
        ({"loop_gate_rank": 15}, "loop_gate_rank=15"),
        ({"n_routed_experts": 256}, "256 experts"),
        ({"num_experts_per_tok": 17}, "top-17"),
    ],
)
def test_each_unsupported_shape_is_named(overrides, needle):
    with pytest.raises(ValueError, match="does not support this config") as err:
        glue_mod.check_kernel_shapes(text_config(**{**HIP_SHAPE, **overrides}))
    assert needle in str(err.value)


def test_a_full_attention_layer_zero_is_refused():
    cfg = Inkling2LoopTextConfig(local_layer_ids=[1, 2, 3, 4])
    assert not cfg.is_sliding_layer(0)
    with pytest.raises(ValueError, match="does not support this config") as err:
        glue_mod.check_kernel_shapes(cfg)
    assert "layer 0 is a full-attention layer" in str(err.value)


def test_path_selection(monkeypatch):
    env = state_mod.PATH_ENV
    monkeypatch.delenv(env, raising=False)
    assert not state_mod.use_hip_ops("cpu")  # the CPU harness runs the reference
    assert state_mod.use_hip_ops("cuda")  # serving on a GPU runs the kernels
    monkeypatch.setenv(env, "reference")
    assert not state_mod.use_hip_ops("cuda")
    monkeypatch.setenv(env, "hip")
    assert state_mod.use_hip_ops("cuda")
    with pytest.raises(RuntimeError, match="needs a ROCm device"):
        state_mod.use_hip_ops("cpu")  # no silent fallback to torch
    monkeypatch.setenv(env, "triton")
    with pytest.raises(ValueError, match="must be 'hip' or 'reference'"):
        state_mod.use_hip_ops("cuda")


def test_conv_ops_write_the_state_themselves_for_disjoint_ring_chunks(monkeypatch):
    # default ring_rows = 4 (no speculative drafts): only q_len == 1 writes in-op
    assert attention_mod.conv_writes_in_op(SimpleNamespace(max_query_len=1))
    for max_q in (2, 3, 16, 4096):
        assert not attention_mod.conv_writes_in_op(SimpleNamespace(max_query_len=max_q))
    # K = 2 scheduled drafts -> ring_rows = 4 + 2 = 6: q_len <= 3 writes in-op
    for max_q in (1, 2, 3):
        assert attention_mod.conv_writes_in_op(
            SimpleNamespace(max_query_len=max_q), ring_rows=6, kernel_size=4
        )
    for max_q in (4, 8, 16, 4096):
        assert not attention_mod.conv_writes_in_op(
            SimpleNamespace(max_query_len=max_q), ring_rows=6, kernel_size=4
        )
    # K = 7 scheduled drafts -> ring_rows = 4 + 7 = 11: q_len <= 8 writes in-op
    assert attention_mod.conv_writes_in_op(
        SimpleNamespace(max_query_len=8), ring_rows=11, kernel_size=4
    )
    assert not attention_mod.conv_writes_in_op(
        SimpleNamespace(max_query_len=9), ring_rows=11, kernel_size=4
    )
    # piecewise graphs never bake in-op writes (they replay arbitrary chunk lengths)
    monkeypatch.setattr(attention_mod, "_tracing_piecewise_graph", lambda: True)
    assert not attention_mod.conv_writes_in_op(
        SimpleNamespace(max_query_len=1), ring_rows=11, kernel_size=4
    )


def test_serving_attention_split_policy_fuses_short_verify_and_skips_dead_decode(
    monkeypatch,
):
    monkeypatch.setattr(ops, "_INKLING2_DECODE_FUSED", "1")
    # SWA decode and verify (q <= 8, window = 512 / 1024) at any context -> (0, 0)
    for window in (512, 1024):
        for max_q in (1, 2, 3, 8):
            for ctx in (64, 16384, 131072):
                assert attention_mod.attention_splits_hip(
                    4, 8, window, ctx, max_q, uniform_multi_q=(max_q > 1)
                ) == (0, 0, None)
    # Full attention at short context (max_seq_len <= 1024, q <= 8) -> (0, 0)
    assert attention_mod.attention_splits_hip(
        2, 4, 0, 1024, 3, uniform_multi_q=True
    ) == (0, 0, None)
    # Full attention verify at long context (uniform q = 3) -> skips dead decode launch
    sd, st, tile_impl = attention_splits_hip_res = attention_mod.attention_splits_hip(
        2, 4, 0, 32768, 3, uniform_multi_q=True
    )
    del attention_splits_hip_res
    assert sd == 1 and st >= 1 and tile_impl is not None and (tile_impl & 2) != 0
    # Mixed batch (q = 1 + q > 1, uniform_multi_q = False) keeps decode splits
    sd_m, st_m, tile_m = attention_mod.attention_splits_hip(
        4, 4, 0, 32768, 64, uniform_multi_q=False
    )
    assert sd_m >= 1 and st_m >= 1 and tile_m is None


# -- the split-K workspace bound ----------------------------------------------------
_REQS = (*range(1, 40), 47, 63, 64, 100, 127, 128, 200, 255, 256, 257, 512, 1024)
_WINDOWS = (0, 1, 16, 64, 1024, 5000)
_MAX_SEQ = (1, 16, 17, 100, 1024, 4096, 1 << 17, 1 << 20)
_MAX_Q = (1, 2, 15, 16, 17, 31, 32, 33, 64, 100, 128, 256, 512, 1024, 8192)


def _rows_used(nkv: int, reqs: int, window: int, max_seq: int, max_q: int) -> int:
    """Split-K partial rows the kernels use in the worst batch of that shape: every
    request decodes (``splits_decode`` rows each) or carries ``max_q`` tokens
    (``splits_tile`` rows per token); a split factor of 1 needs no rows."""
    sd, st = ops.inkling2_attention_splits(reqs, nkv, window, max_seq, max_q)
    tokens = reqs * max_q
    return (sd * reqs if sd > 1 else 0) + (st * tokens if st > 1 and max_q > 1 else 0)


@pytest.mark.parametrize("group", [1, 2, 3, 4])
@pytest.mark.parametrize("nkv", [1, 2, 3, 4, 8, 16])
def test_attention_workspace_bound_covers_every_split_configuration(nkv, group):
    nh = nkv * group
    bound_rows = glue_mod.attention_workspace_numel(nh, nkv) // (nh * 130)
    worst = 0
    for reqs, window, max_seq, max_q in itertools.product(
        _REQS, _WINDOWS, _MAX_SEQ, _MAX_Q
    ):
        worst = max(worst, _rows_used(nkv, reqs, window, max_seq, max_q))
    assert worst <= bound_rows, (worst, bound_rows)
    # not a wildly loose bound either (the real model's is 8 MB of fp32)
    assert bound_rows <= 1.1 * worst + 64, (worst, bound_rows)


def test_attention_workspace_of_the_real_model_is_small():
    numel = glue_mod.attention_workspace_numel(24, 8)
    assert numel * 4 < 9 * 2**20


# -- persistent workspace --------------------------------------------------------------
def _extent(t: torch.Tensor) -> tuple[int, int]:
    lo = t.data_ptr()
    last = sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
    return lo, lo + (last + 1) * t.element_size()


_ALIAS_GROUPS = [
    {"x16", "hq", "hk", "hv", "x16_g1", "norm3", "norm1"},
    {"msgs", "msgs_qkv", "msgs_mlp"},
    {"raw", "raw3", "raw1"},
    {"d", "d1"},
]


def test_workspace_views_alias_only_what_they_should():
    cfg = text_config(
        **HIP_SHAPE,
        num_hidden_layers=8,
        loop_start=2,
        loop_end=6,
        loop_num_passes=3,
    )
    glue_mod.check_kernel_shapes(cfg)
    ws = glue_mod.Inkling2GlueWorkspace(cfg, 48, "cpu")
    v = ws.bind(37)
    views = {k: t for k, t in vars(v).items() if isinstance(t, torch.Tensor)}
    group_of = {n: i for i, g in enumerate(_ALIAS_GROUPS) for n in g}
    names = sorted(views)
    for a, b in itertools.combinations(names, 2):
        if a in group_of and group_of.get(b) == group_of[a]:
            continue
        (lo_a, hi_a), (lo_b, hi_b) = _extent(views[a]), _extent(views[b])
        assert hi_a <= lo_b or hi_b <= lo_a, f"{a} and {b} overlap"
    # the three layernorm outputs are three different rows of one buffer
    assert views["hq"].data_ptr() < views["hk"].data_ptr() < views["hv"].data_ptr()
    for name in [
        "hid",
        "res",
        "attn_c",
        "mlp_c",
        "moe_out",
        "o_out",
        "hq",
        "hk",
        "hv",
        "x16",
        "raw",
        "msgs",
        "d",
        "g_scratch",
        "g_part",
    ]:
        assert views[name].is_contiguous(), name
    for name, t in views.items():
        assert t.data_ptr() % 16 == 0, f"{name} is not 16-byte aligned"
    assert tuple(views["blk"].shape) == (37, ws.S, cfg.hidden_size)
    with pytest.raises(ValueError, match="exceed"):
        ws.bind(49)


@pytest.mark.parametrize("max_tokens", [1, 16])
def test_workspace_segment_pads_odd_width_to_even_row_stride(max_tokens):
    cfg = text_config(**{**HIP_SHAPE, "num_heads": 3, "num_kv_heads": 1})
    glue_mod.check_kernel_shapes(cfg)
    ws = glue_mod.Inkling2GlueWorkspace(cfg, max_tokens, "cpu")
    sink = ws.segment("sink", 3)
    assert sink.shape == (max_tokens, 3)
    assert sink.stride() == (4, 1)
    assert sink.stride(0) % 2 == 0
    assert sink[:1].shape == (1, 3)
    assert sink[:1].stride() == (4, 1)
    assert ws.segment("sink", 3) is sink

    q = ws.segment("q", 384)
    assert q.shape == (max_tokens, 384)
    assert q.stride() == (384, 1)
    assert q.is_contiguous()

    assert any(t is sink for t in ws.tensors())
    assert ws.nbytes() > 0


def test_workspace_moe_scratch_is_per_chunk():
    cfg = text_config(**HIP_SHAPE)
    ws = glue_mod.Inkling2GlueWorkspace(cfg, 4096, "cpu")
    assert ws.moe_chunk == glue_mod.MAX_MOE_TOKENS
    views = ws.moe_views(glue_mod.MAX_MOE_TOKENS, 8)
    n_pad, n_blk, _ = ops.inkling2_glue_moe_route_sizes(
        glue_mod.MAX_MOE_TOKENS, ws.E, ws.K, 8
    )
    assert views.sorted_ids.numel() == n_pad and views.expert_ids.numel() == n_blk
    assert views.gu.shape == (glue_mod.MAX_MOE_TOKENS * ws.K, 2 * ws.I)
    assert ws.moe_views(glue_mod.MAX_MOE_TOKENS, 8) is views  # memoised
    # a step of 4096 tokens is routed as four chunks of the same scratch
    assert ws.f32["logits"].numel() == glue_mod.MAX_MOE_TOKENS * ws.E


# ---------------------------------------------------------------------------
# expert GEMM block rows, MXFP8 scale range, default decode graph sizes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_moe_block_rows_policy(fmt):
    def policy(tokens):
        return moe_mod.Inkling2LoopMoE._default_block_size_m(
            SimpleNamespace(quant_format=fmt), tokens, 8
        )

    rows = [policy(t) for t in range(1, 2049)]
    assert set(rows) <= {1, 2, 4, 8}  # the widths the router and the kernels have
    assert rows == sorted(rows)  # more tokens never narrow the blocks
    assert rows[0] == 1 and rows[-1] == 8
    # a verify step of up to 4 rows: one-row blocks, except that with
    # VLLM_INKLING2_FUSE_GLUE (the default) both NVFP4 and MXFP8 use two-row
    # blocks from 2 rows on
    two_row_from_2 = moe_mod.FUSE_GLUE
    assert {policy(t) for t in range(2, 5)} == ({2} if two_row_from_2 else {1})
    assert policy(1) == 1
    # 5..8 rows (a 4-way draft step, five or more requests) were 8-row blocks: the
    # 5 -> 8 cliff
    assert {policy(t) for t in range(5, 9)} == {2}
    if moe_mod.FUSE_GLUE:
        prev_bm4 = moe_mod._SPEC_BM4_MIN
        try:
            moe_mod._SPEC_BM4_MIN = 8
            assert [policy(t) for t in (1, 7, 8, 12, 256)] == [1, 2, 4, 4, 8]
        finally:
            moe_mod._SPEC_BM4_MIN = prev_bm4


def test_repack_mxfp8_refuses_scales_outside_the_exact_range():
    lo, hi = moe_mod.MXFP8_SCALE_RANGE
    w = torch.zeros(1, 8, 32, dtype=torch.uint8)
    for scale in (lo, 118, hi):
        moe_mod.repack_mxfp8(w, torch.full((1, 8, 1), scale, dtype=torch.uint8))
    for scale in (0, lo - 1, hi + 1, 255):
        with pytest.raises(ValueError, match="MXFP8 scale bytes"):
            moe_mod.repack_mxfp8(w, torch.full((1, 8, 1), scale, dtype=torch.uint8))


def _default_decode_sizes(
    monkeypatch, architectures, *, rdna=True, max_num_seqs=8, k=0, **compilation
):
    """`decode_cudagraph_capture_request_sizes` resolved for a model of
    ``architectures`` (and, with ``k``, a draft of k tokens) without explicit sizes."""
    from unittest.mock import MagicMock

    from vllm.config import CompilationConfig, CUDAGraphMode, SchedulerConfig
    from vllm.config import vllm as vllm_config_mod
    from vllm.config.vllm import VllmConfig
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_rocm", lambda: rdna)
    monkeypatch.setattr("vllm.platforms.rdna.on_rdna_family", lambda: rdna)
    vllm_config_mod.dense_decode_cudagraph_architectures.cache_clear()
    try:
        compilation_config = CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE, **compilation
        )
        config = MagicMock(spec=VllmConfig)
        config.compilation_config = compilation_config
        config.scheduler_config = SchedulerConfig.default_factory(
            max_num_seqs=max_num_seqs, max_num_batched_tokens=2048
        )
        config.model_config = MagicMock()
        config.model_config.enforce_eager = False
        config.model_config.architectures = list(architectures)
        config.model_config.hf_text_config = None
        config.performance_mode = None
        config.diffusion_config = None
        config.speculative_config = (
            SimpleNamespace(
                method="eagle3",
                num_speculative_tokens=k,
                num_speculative_tokens_per_batch_size=None,
                uses_dynamic_speculative_decoding=lambda: False,
                use_multi_module_mtp=lambda: False,
                use_gemma4_mtp=lambda: False,
                enable_adaptive_verification=False,
                speculator_config=SimpleNamespace(uses_adaptive_num_tokens=False),
            )
            if k
            else None
        )
        config.num_speculative_tokens = k
        config.uniform_decode_query_len = 1 + k
        config.get_decode_cudagraph_query_lens = lambda q: (
            VllmConfig.get_decode_cudagraph_query_lens(config, q)
        )
        config.get_draft_decode_cudagraph_request_sizes = lambda: (
            VllmConfig.get_draft_decode_cudagraph_request_sizes(config)
        )
        config._split_cudagraph_capture_sizes = lambda *args: (
            VllmConfig._split_cudagraph_capture_sizes(config, *args)
        )
        VllmConfig._set_cudagraph_sizes(config)
        return compilation_config.decode_cudagraph_capture_request_sizes
    finally:
        vllm_config_mod.dense_decode_cudagraph_architectures.cache_clear()


_INKLING = ["Inkling2LoopForConditionalGeneration"]


@pytest.mark.parametrize("k", [0, 7])
def test_inkling2_default_decode_graph_sizes_are_dense(monkeypatch, k):
    # a padded row runs a whole expert row: no 5-in-8 padding by default
    assert _default_decode_sizes(monkeypatch, _INKLING, k=k) == list(range(1, 9))
    wide = _default_decode_sizes(monkeypatch, _INKLING, max_num_seqs=64, k=k)
    assert wide[:16] == list(range(1, 17)) and wide == sorted(set(wide))
    assert wide[-1] == 64 and len(wide) < 40


def test_inkling2_default_decode_graph_sizes_are_gated(monkeypatch):
    # other architectures, and Inkling-2 off RDNA, keep the shared-size defaults
    for architectures, rdna in ((["LlamaForCausalLM"], True), (_INKLING, False)):
        sizes = _default_decode_sizes(monkeypatch, architectures, rdna=rdna)
        assert 5 not in sizes and sizes == [1, 2, 4, 8]
    # explicit sizes win
    explicit = _default_decode_sizes(
        monkeypatch, _INKLING, decode_cudagraph_capture_request_sizes=[1, 4]
    )
    assert explicit == [1, 4]

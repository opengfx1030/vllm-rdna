# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU + gfx1030 GPU parity tests for HI2 v5.0 (``hi2v5``)."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from vllm import _custom_ops as ops
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
)
from vllm.model_executor.layers.quantization.hi2 import HI2Config
from vllm.model_executor.layers.quantization.hi2_v5_embedding import (
    HI2V5Int8RowEmbeddingMethod,
)
from vllm.model_executor.layers.quantization.hi2_v5_linear import (
    HI2V5LinearMethod,
    hi2v5_kernels_available,
)
from vllm.model_executor.layers.quantization.hi2_v5_moe import (
    HI2V5MoEMethod,
    hi2v5_moe_kernels_available,
)
from vllm.model_executor.layers.quantization.utils import hi2_v5_utils as hv5
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.models.qwen4_exp.common.hi2v5_ple_embedding import (
    Qwen4ExpPLEHI2V5Int8RowEmbeddingMethod,
)


def _make_synthetic_linear_v5(
    r: int,
    k: int,
    block_nbits: list[int],
    *,
    seed: int = 0,
    with_col_scale: bool = True,
    with_cb_tables: bool = True,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_blocks = math.ceil(r / hv5.ROW_GROUP_V5)
    assert len(block_nbits) == n_blocks

    codes_parts: list[torch.Tensor] = []
    bo = [0]
    for blk_idx, nb in enumerate(block_nbits):
        r0 = blk_idx * hv5.ROW_GROUP_V5
        br = min(hv5.ROW_GROUP_V5, r - r0)
        if nb == 8:
            c = torch.randint(-127, 128, (br, k), generator=g, dtype=torch.int8)
        else:
            c = torch.randint(0, 1 << nb, (br, k), generator=g, dtype=torch.uint8)
        w = hv5.pack_codes_v5(c, nb).reshape(-1)
        codes_parts.append(w)
        bo.append(bo[-1] + int(w.numel()))

    out: dict[str, torch.Tensor] = {
        "codes": torch.cat(codes_parts),
        "block_off": torch.tensor(bo, dtype=torch.int32),
        "block_nbits": torch.tensor(block_nbits, dtype=torch.uint8),
        "row_scale": (0.015 + 0.02 * torch.rand(r, generator=g)).to(torch.float32),
    }
    if with_col_scale:
        out["col_scale"] = (0.75 + 0.5 * torch.rand(k, generator=g)).to(torch.float16)
    if with_cb_tables:
        for nb in (2, 3, 4):
            # Signed symmetric codebook values in [-127, 127], strictly sorted
            lvls = 1 << nb
            vals = torch.linspace(-127, 127, lvls).round().to(torch.int8)
            out[f"cb{nb}"] = vals
    return out


def _make_synthetic_stack_v5(
    experts: int,
    parts: int,
    rows_per_part: int,
    k: int,
    nbits_pattern: list[int],
    *,
    seed: int = 0,
    with_col_scale: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    blocks_per_part = math.ceil(rows_per_part / hv5.ROW_GROUP_V5)
    codes_parts: list[torch.Tensor] = []
    bo = [0]
    bn: list[int] = []
    po = [0]
    total_rows = 0

    idx = 0
    for _e in range(experts):
        for _p in range(parts):
            for gl in range(blocks_per_part):
                br = min(hv5.ROW_GROUP_V5, rows_per_part - gl * hv5.ROW_GROUP_V5)
                nb = nbits_pattern[idx % len(nbits_pattern)]
                idx += 1
                c = torch.randint(0, 1 << nb, (br, k), generator=g, dtype=torch.uint8)
                w = hv5.pack_codes_v5(c, nb).reshape(-1)
                codes_parts.append(w)
                bo.append(bo[-1] + int(w.numel()))
                bn.append(nb)
            total_rows += rows_per_part
            po.append(total_rows)

    out: dict[str, torch.Tensor] = {
        "codes": torch.cat(codes_parts),
        "block_off": torch.tensor(bo, dtype=torch.int32),
        "block_nbits": torch.tensor(bn, dtype=torch.uint8),
        "row_scale": (0.01 + 0.015 * torch.rand(total_rows, generator=g)).to(
            torch.float32
        ),
        "part_off": torch.tensor(po, dtype=torch.int32),
    }
    if with_col_scale:
        out["col_scale"] = (0.8 + 0.4 * torch.rand((experts, k), generator=g)).to(
            torch.float16
        )
    return out


def test_hi2v5_pack_unpack_and_plain8_rejects_minus128():
    g = torch.Generator(device="cpu").manual_seed(42)
    for nb in (2, 3, 4):
        codes = torch.randint(0, 1 << nb, (8, 256), generator=g, dtype=torch.uint8)
        words = hv5.pack_codes_v5(codes, nb)
        rt = hv5.unpack_codes_v5(words, nb)
        assert torch.equal(codes, rt)

    codes8 = torch.randint(-127, 128, (8, 256), generator=g, dtype=torch.int8)
    words8 = hv5.pack_codes_v5(codes8, 8)
    rt8 = hv5.unpack_codes_v5(words8, 8)
    assert torch.equal(codes8, rt8)

    bad8 = codes8.clone()
    bad8[0, 0] = -128
    with pytest.raises(ValueError, match=r"plain8|127"):
        hv5.pack_codes_v5(bad8, 8)


def test_hi2v5_default_gauss_lm_i8_matches_normative_spec():
    expected_cb2 = [-127, -38, 38, 127]
    expected_cb3 = [-127, -79, -45, -14, 14, 45, 79, 127]
    expected_cb4 = [
        -127,
        -96,
        -75,
        -58,
        -44,
        -31,
        -18,
        -6,
        6,
        18,
        31,
        44,
        58,
        75,
        96,
        127,
    ]
    assert hv5.codebook_i8_v5(2, "gauss_lm_i8").tolist() == expected_cb2
    assert hv5.codebook_i8_v5(3, "gauss_lm_i8").tolist() == expected_cb3
    assert hv5.codebook_i8_v5(4, "gauss_lm_i8").tolist() == expected_cb4

    packed = hv5.pack_codebooks_i8_v5(None, None, None, "cpu", codebook="gauss_lm_i8")
    assert int(packed["cb2_i8"][0].item()) & 0xFFFFFFFF == 0x7F26DA81
    assert [int(w) & 0xFFFFFFFF for w in packed["cb3_i8"].tolist()] == [
        0x7F4F2D0E,
        0x81B1D3F2,
    ]
    assert packed["cb4_i8"].view(torch.int8).tolist() == expected_cb4


def test_hi2v5_config_discovery_and_ple_payload(tmp_path):
    q_pfx = "model.language_model.layers.0.self_attn.q_proj"
    n_pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    shard = "model-00001.safetensors"
    wmap = {
        "model.language_model.embed_tokens.hi2v5_row_i8": shard,
        "model.language_model.embed_tokens.hi2v5_row_scale": shard,
        f"{q_pfx}.hi2v5_codes": shard,
        f"{q_pfx}.hi2v5_block_off": shard,
        f"{q_pfx}.hi2v5_block_nbits": shard,
        f"{q_pfx}.hi2v5_row_scale": shard,
        f"{n_pfx}.shard_0.hi2v5_row_i8": shard,
        f"{n_pfx}.shard_0.hi2v5_row_scale": shard,
        f"{n_pfx}.shard_1.hi2v5_row_i8": shard,
        f"{n_pfx}.shard_1.hi2v5_row_scale": shard,
        "lm_head.hi2v5_codes": shard,
        "lm_head.hi2v5_block_off": shard,
        "lm_head.hi2v5_block_nbits": shard,
        "lm_head.hi2v5_row_scale": shard,
    }
    save_file(
        {
            f"{n_pfx}.shard_0.hi2v5_row_i8": torch.zeros((10, 128), dtype=torch.int8),
            f"{n_pfx}.shard_0.hi2v5_row_scale": torch.ones((10,), dtype=torch.float16),
            f"{n_pfx}.shard_1.hi2v5_row_i8": torch.zeros((6, 128), dtype=torch.int8),
            f"{n_pfx}.shard_1.hi2v5_row_scale": torch.ones((6,), dtype=torch.float16),
        },
        str(tmp_path / shard),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": wmap})
    )

    cfg = HI2Config.from_config({"quant_method": "hi2", "format_version": "5.0"})
    cfg.maybe_update_config(str(tmp_path))

    assert cfg.hi2v5_ple_payload is not None
    assert cfg.hi2v5_ple_payload["rows"] == 16
    assert cfg.hi2v5_ple_payload["width"] == 128
    assert [s["start"] for s in cfg.hi2v5_ple_payload["shards"]] == [0, 10]

    emb_layer = object.__new__(VocabParallelEmbedding)
    assert isinstance(
        cfg.get_quant_method(emb_layer, "language_model.model.embed_tokens"),
        HI2V5Int8RowEmbeddingMethod,
    )
    lm_layer = object.__new__(ParallelLMHead)
    assert isinstance(
        cfg.get_quant_method(lm_layer, "language_model.lm_head"),
        HI2V5LinearMethod,
    )


@pytest.mark.skipif(
    not hi2v5_kernels_available(), reason="requires gfx1030 HI2 v5 HIP kernels"
)
@pytest.mark.parametrize("rot_in", [128, 256, 512])
@pytest.mark.parametrize("with_cs", [False, True])
@pytest.mark.parametrize("col_off", [0, 256])
def test_hi2v5_transform_i8_gpu_parity(rot_in: int, with_cs: bool, col_off: int):
    device = torch.device("cuda:0")
    torch.manual_seed(123 + rot_in)
    m, k = 11, rot_in * 3
    x = torch.randn((m, k), dtype=torch.float16, device=device)
    cs = (
        (0.7 + 0.6 * torch.rand(k, dtype=torch.float16, device=device))
        if with_cs
        else None
    )
    inv_cs = (
        (1.0 / cs.float()).to(torch.float16).contiguous()
        if cs is not None
        else torch.empty(0, dtype=torch.float16, device=device)
    )

    out_i8 = torch.empty((m, k), dtype=torch.int8, device=device)
    out_sc = torch.empty((m,), dtype=torch.float32, device=device)
    ops.hi2v5_transform_i8_rdna2(
        x, inv_cs, hv5.SEED_COL, col_off, rot_in, out_i8, out_sc
    )
    got = out_i8.float() * out_sc.unsqueeze(-1)

    x_rot = hv5.rot_activation_1d_v5(
        x.cpu(),
        None if cs is None else cs.cpu(),
        rot_in=rot_in,
        col_seed=hv5.SEED_COL,
        col_off=col_off,
    )
    ref_i8, ref_sc = hv5.quantize_activation_a8_pertok(x_rot)
    ref = (ref_i8.float() * ref_sc).to(device)

    cos = F.cosine_similarity(got.reshape(-1), ref.reshape(-1), dim=0)
    assert float(cos) > 0.9999
    assert float((got - ref).abs().max()) <= float(ref_sc.max()) * 1.5 + 1e-3


@pytest.mark.skipif(
    not hi2v5_kernels_available(), reason="requires gfx1030 HI2 v5 HIP kernels"
)
@pytest.mark.parametrize("m", [1, 2, 4, 8, 17, 65])
@pytest.mark.parametrize(
    "block_nbits",
    [
        [8, 8, 8],
        [4, 4, 4],
        [2, 3, 4],
    ],
)
def test_hi2v5_dense_gemm_gpu_parity(m: int, block_nbits: list[int]):
    device = torch.device("cuda:0")
    torch.manual_seed(77)
    r, k = 130, 512  # Non-64-aligned R=130 exercises tail row mask in block 2
    t = _make_synthetic_linear_v5(
        r, k, block_nbits, seed=10 + m, with_col_scale=True, with_cb_tables=True
    )
    dev_t = {
        kk: vv.to(device)
        for kk, vv in hv5.to_a8_blane_dense(t, codebook="gauss_lm_i8").items()
    }
    x = torch.randn((m, k), dtype=torch.float16, device=device)

    # Pre-quantize activation once to check exact GEMM arithmetic
    x_i8 = torch.empty((m, k), dtype=torch.int8, device=device)
    x_sc = torch.empty((m,), dtype=torch.float32, device=device)
    inv_cs = (1.0 / dev_t["col_scale"].float()).to(torch.float16).contiguous()
    ops.hi2v5_transform_i8_rdna2(x, inv_cs, hv5.SEED_COL, 0, 128, x_i8, x_sc)

    out = torch.empty((m, r), dtype=torch.float16, device=device)
    ops.hi2v5_dense_gemm_a8_rdna2(
        x_i8,
        x_sc,
        dev_t["codes"],
        dev_t["block_off"],
        dev_t["block_nbits"],
        dev_t["row_scale"],
        dev_t["cb2_i8"],
        dev_t["cb3_i8"],
        dev_t["cb4_i8"],
        out,
    )

    w_deq = hv5.dequantize_linear_v5(t, codebook="gauss_lm_i8").to(device)
    exact = F.linear(x_i8.float() * x_sc.unsqueeze(-1), w_deq).half()
    torch.testing.assert_close(out, exact, atol=2e-2, rtol=1e-2)

    # End-to-end check vs pure PyTorch reference
    ref = hv5.reference_linear_v5(x.cpu(), t, codebook="gauss_lm_i8", rot_in=128).to(
        device
    )
    cos = F.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0)
    assert float(cos) > 0.9995


@pytest.mark.skipif(
    not hi2v5_kernels_available(), reason="requires gfx1030 HI2 v5 HIP kernels"
)
def test_hi2v5_dense_default_gauss_lm_i8_gpu_parity():
    device = torch.device("cuda:0")
    torch.manual_seed(99)
    m, r, k = 4, 192, 512
    t = _make_synthetic_linear_v5(
        r, k, [2, 3, 4], seed=99, with_col_scale=True, with_cb_tables=False
    )
    dev_t = {
        kk: vv.to(device)
        for kk, vv in hv5.to_a8_blane_dense(t, codebook="gauss_lm_i8").items()
    }
    x = torch.randn((m, k), dtype=torch.float16, device=device)

    x_i8 = torch.empty((m, k), dtype=torch.int8, device=device)
    x_sc = torch.empty((m,), dtype=torch.float32, device=device)
    inv_cs = (1.0 / dev_t["col_scale"].float()).to(torch.float16).contiguous()
    ops.hi2v5_transform_i8_rdna2(x, inv_cs, hv5.SEED_COL, 0, 128, x_i8, x_sc)

    out = torch.empty((m, r), dtype=torch.float16, device=device)
    ops.hi2v5_dense_gemm_a8_rdna2(
        x_i8,
        x_sc,
        dev_t["codes"],
        dev_t["block_off"],
        dev_t["block_nbits"],
        dev_t["row_scale"],
        dev_t["cb2_i8"],
        dev_t["cb3_i8"],
        dev_t["cb4_i8"],
        out,
    )

    t_explicit = dict(t)
    t_explicit["cb2"] = torch.tensor([-127, -38, 38, 127], dtype=torch.int8)
    t_explicit["cb3"] = torch.tensor(
        [-127, -79, -45, -14, 14, 45, 79, 127], dtype=torch.int8
    )
    t_explicit["cb4"] = torch.tensor(
        [
            -127,
            -96,
            -75,
            -58,
            -44,
            -31,
            -18,
            -6,
            6,
            18,
            31,
            44,
            58,
            75,
            96,
            127,
        ],
        dtype=torch.int8,
    )
    w_ref = hv5.dequantize_linear_v5(t_explicit, codebook="gauss_lm_i8").to(device)
    exact = F.linear(x_i8.float() * x_sc.unsqueeze(-1), w_ref).half()
    torch.testing.assert_close(out, exact, atol=2e-2, rtol=1e-2)


@pytest.mark.skipif(
    not hi2v5_kernels_available(), reason="requires gfx1030 HI2 v5 HIP kernels"
)
def test_hi2v5_parallel_lm_head_and_row_parallel_mock():
    device = torch.device("cuda:0")
    torch.manual_seed(9)
    # Mock ParallelLMHead with vocab padding (org_vocab=128, padded_per_part=192)
    t_head = _make_synthetic_linear_v5(
        128, 256, [8, 8], seed=21, with_col_scale=False, with_cb_tables=False
    )
    head = object.__new__(ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.tp_rank = 0
    head.tp_size = 1
    head.org_vocab_size = 128
    head.num_embeddings_per_partition = 192
    head.embedding_dim = 256
    head.shard_indices = SimpleNamespace(
        org_vocab_start_index=0, org_vocab_end_index=128
    )

    m_head = HI2V5LinearMethod(rot_in=128)
    m_head.create_weights(head, 256, [192], 256, 192, torch.float16)
    head.to(device)
    for k, v in t_head.items():
        getattr(head, f"hi2v5_{k}").weight_loader(getattr(head, f"hi2v5_{k}"), v)
    m_head.process_weights_after_loading(head)

    x = torch.randn((3, 256), dtype=torch.float16, device=device)
    logits = m_head.apply(head, x)
    assert logits.shape == (3, 192)
    assert torch.equal(
        logits[:, 128:], torch.zeros((3, 64), dtype=torch.float16, device=device)
    )
    ref = hv5.reference_linear_v5(x.cpu(), t_head, rot_in=128).to(device)
    torch.testing.assert_close(logits[:, :128], ref, atol=3e-2, rtol=2e-2)


@pytest.mark.skipif(
    not hi2v5_moe_kernels_available(), reason="requires gfx1030 HI2 A8 MoE HIP kernels"
)
@pytest.mark.parametrize("tokens", [2, 24])
def test_hi2v5_moe_forward_gpu_parity(tokens: int):
    device = torch.device("cuda:0")
    torch.manual_seed(55)
    num_experts, top_k, hidden, inter = 8, 2, 256, 128
    w13 = _make_synthetic_stack_v5(
        num_experts, 2, inter, hidden, [4, 4, 3, 2], seed=30, with_col_scale=False
    )
    w2 = _make_synthetic_stack_v5(
        num_experts, 1, hidden, inter, [4, 3], seed=31, with_col_scale=True
    )
    w13["row_scale"] *= 0.05
    w2["row_scale"] *= 0.05

    class _DummyRouted:
        layer_name = "test.experts"
        activation = "silu"
        swiglu_limit = None

    dummy_moe_cfg = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(use_ep=False),
        tp_rank=0,
        tp_size=1,
        swiglu_limit=None,
    )
    method = HI2V5MoEMethod(dummy_moe_cfg, codebook="gauss_lm_i8", rot_in=128)
    layer: Any = _DummyRouted()
    layer._hi2v5_staging = {
        "gate_up": {k: v.clone() for k, v in w13.items()},
        "down": {k: v.clone() for k, v in w2.items()},
    }
    layer._hi2v5_weights = {}
    layer._hi2v5_col_off = {}
    layer._hi2v5_act_offset = {}
    layer._hi2v5_k = {}
    layer._hi2v5_max_tiles64 = {}
    layer._hi2v5_max_tiles128 = {}
    layer._hi2v5_max_tiles512 = {}
    layer._hi2v5_hidden_size = hidden
    layer._hi2v5_inter_per_part = inter
    layer._hi2v5_num_experts = num_experts
    layer._hi2v5_processed = False
    layer.w13_weight = torch.empty(1, device=device)
    layer.register_buffer = lambda name, tensor, persistent=False: setattr(
        layer, name, tensor
    )

    method.process_weights_after_loading(layer)

    x = torch.randn((tokens, hidden), dtype=torch.float16, device=device)
    topk_ids = torch.randint(
        0, num_experts, (tokens, top_k), device=device, dtype=torch.int32
    )
    topk_w = torch.softmax(torch.randn((tokens, top_k), device=device), dim=-1).to(
        torch.float32
    )

    out = method.apply(layer, x, topk_w, topk_ids, None, None)
    ref = hv5.reference_moe_v5(
        x.cpu(),
        w13,
        w2,
        topk_w.cpu(),
        topk_ids.cpu(),
        codebook="gauss_lm_i8",
        rot_in=128,
    ).to(device)
    cos = F.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0)
    assert float(cos) > 0.9995
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU/ROCm device")
def test_hi2v5_int8row_embedding_and_ple_lookup(tmp_path):
    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(99)

    # 1. VocabParallelEmbedding int8row test
    rows_i8 = torch.randint(-127, 128, (64, 128), generator=g, dtype=torch.int8)
    rows_sc = (0.01 + 0.02 * torch.rand(64, generator=g)).to(torch.float16)

    emb_layer = object.__new__(VocabParallelEmbedding)
    torch.nn.Module.__init__(emb_layer)
    emb_layer.num_embeddings_per_partition = 32
    emb_layer.embedding_dim = 128
    emb_layer.org_vocab_size = 64
    emb_layer.shard_indices = SimpleNamespace(
        org_vocab_start_index=32, org_vocab_end_index=64
    )
    emb_method = HI2V5Int8RowEmbeddingMethod()
    emb_method.create_weights(emb_layer, 128, [32], 128, 32, torch.float16)
    emb_layer.to(device)
    emb_layer.hi2v5_row_i8.weight_loader(emb_layer.hi2v5_row_i8, rows_i8)
    emb_layer.hi2v5_row_scale.weight_loader(emb_layer.hi2v5_row_scale, rows_sc)

    local_idx = torch.tensor([0, 5, 31], device=device, dtype=torch.long)
    got_emb = emb_method.embedding(emb_layer, local_idx)
    ref_emb = (
        (
            rows_i8[32:64][local_idx.cpu()].float()
            * rows_sc[32:64][local_idx.cpu()].float().unsqueeze(-1)
        )
        .to(torch.float16)
        .to(device)
    )
    torch.testing.assert_close(got_emb, ref_emb, atol=1e-3, rtol=1e-3)

    # 2. Qwen4ExpPLEHI2V5Int8RowEmbeddingMethod multi-shard safetensors + Triton lookup
    sh0_i8 = torch.randint(-127, 128, (100, 128), generator=g, dtype=torch.int8)
    sh0_sc = (0.01 + 0.03 * torch.rand(100, generator=g)).to(torch.float16)
    sh1_i8 = torch.randint(-127, 128, (80, 128), generator=g, dtype=torch.int8)
    sh1_sc = (0.01 + 0.03 * torch.rand(80, generator=g)).to(torch.float16)

    f0 = str(tmp_path / "shard0.safetensors")
    f1 = str(tmp_path / "shard1.safetensors")
    pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    save_file(
        {
            f"{pfx}.shard_0.hi2v5_row_i8": sh0_i8,
            f"{pfx}.shard_0.hi2v5_row_scale": sh0_sc,
        },
        f0,
    )
    save_file(
        {
            f"{pfx}.shard_1.hi2v5_row_i8": sh1_i8,
            f"{pfx}.shard_1.hi2v5_row_scale": sh1_sc,
        },
        f1,
    )
    payload = {
        "prefix": pfx,
        "rows": 180,
        "width": 128,
        "shards": [
            {
                "start": 0,
                "rows": 100,
                "i8_file": f0,
                "i8_key": f"{pfx}.shard_0.hi2v5_row_i8",
                "scale_file": f0,
                "scale_key": f"{pfx}.shard_0.hi2v5_row_scale",
            },
            {
                "start": 100,
                "rows": 80,
                "i8_file": f1,
                "i8_key": f"{pfx}.shard_1.hi2v5_row_i8",
                "scale_file": f1,
                "scale_key": f"{pfx}.shard_1.hi2v5_row_scale",
            },
        ],
    }

    ple_method = Qwen4ExpPLEHI2V5Int8RowEmbeddingMethod(payload)
    ple_layer = SimpleNamespace(
        shard_indices=SimpleNamespace(
            org_vocab_start_index=50, org_vocab_end_index=150
        ),
        params_dtype=torch.float16,
        _params={},
    )
    ple_layer.allocate_embedding_weight = lambda n, c, dt: torch.empty(
        (n, c), dtype=dt, device="cpu"
    )
    ple_layer.register_parameter = lambda name, p: setattr(ple_layer, name, p)

    ple_method.create_weights(ple_layer, 128, [100], 128, 180, torch.float16)
    ple_method.process_weights_after_loading(ple_layer)

    # Mirror UVA device pointers directly onto GPU for Triton kernel verification
    ple_layer._uva_weight = ple_layer.weight.data.to(device)
    ple_layer._uva_scale = ple_layer.weight_scale.data.to(device)
    ids = torch.tensor([50, 99, 100, 149, 10], device=device, dtype=torch.int64)
    out = torch.empty((ids.numel(), 128), dtype=torch.float16, device=device)
    ple_method.lookup_from_pinned(ple_layer, ids, out)

    full_i8 = torch.cat([sh0_i8, sh1_i8], dim=0)
    full_sc = torch.cat([sh0_sc, sh1_sc], dim=0)
    expected = (
        full_i8[ids.cpu()].float() * full_sc[ids.cpu()].float().unsqueeze(-1)
    ).to(torch.float16)
    expected[-1].zero_()  # id=10 is outside rank partition [50, 150)
    torch.testing.assert_close(out, expected.to(device), atol=1e-3, rtol=1e-3)


def test_hi2v5_cb4_i8_field_and_per_slice_stack_cpu():
    q_pfx = "model.language_model.layers.0.self_attn.q_proj"
    e_pfx = "model.language_model.layers.0.mlp.experts.gate_up"
    cfg = HI2Config.from_config({"quant_method": "hi2", "format_version": "5.0"})
    cfg.set_v5_checkpoint_tensor_names(
        [
            f"{q_pfx}.hi2v5_codes",
            f"{q_pfx}.hi2v5_block_off",
            f"{q_pfx}.hi2v5_block_nbits",
            f"{q_pfx}.hi2v5_row_scale",
            f"{q_pfx}.hi2v5_cb4_i8",
            f"{e_pfx}.hi2v5_codes",
            f"{e_pfx}.hi2v5_block_off",
            f"{e_pfx}.hi2v5_block_nbits",
            f"{e_pfx}.hi2v5_row_scale",
            f"{e_pfx}.hi2v5_part_off",
            f"{e_pfx}.hi2v5_cb4_i8",
        ]
    )
    assert cfg._v5_modules is not None
    assert "cb4_i8" in cfg._v5_modules["layers.0.self_attn.q_proj"]
    assert "cb4_i8" in cfg._v5_modules["layers.0.mlp.experts.gate_up"]

    # to_a8_blane_dense handles both cb4_i8 and cb4 identically
    t_lin = _make_synthetic_linear_v5(
        64, 128, [4], seed=5, with_col_scale=False, with_cb_tables=False
    )
    custom_cb4 = torch.tensor(
        [-127, -104, -82, -64, -48, -34, -20, -7, 7, 20, 34, 48, 64, 82, 104, 127],
        dtype=torch.int8,
    )
    a_cb4 = hv5.to_a8_blane_dense({**t_lin, "cb4": custom_cb4})
    a_cb4_i8 = hv5.to_a8_blane_dense({**t_lin, "cb4_i8": custom_cb4})
    assert torch.equal(a_cb4["cb4_i8"], a_cb4_i8["cb4_i8"])

    # 2-D per-slice stacked cb4_i8 survives canonicalize -> slice -> pack
    w13 = _make_synthetic_stack_v5(4, 2, 64, 128, [4], seed=6)
    g = torch.Generator(device="cpu").manual_seed(17)
    cb_2d = torch.randint(-120, 121, (8, 16), generator=g, dtype=torch.int8)
    w13["cb4_i8"] = cb_2d
    can = hv5.canonicalize_stack_v5(w13)
    assert can["cb4"].shape == (8, 16)
    sl, _, _ = hv5.slice_stack_v5(
        can, "w13", parts=2, rows_per_part=64, k=128, lo=0, hi=64, experts=4
    )
    bufs = hv5.adapt_v5_stack_to_a8_buffers(sl, codebook="gauss_lm_i8")
    assert bufs["cb4_i8"].shape == (8, 4)
    # Distinct slices stay distinct after packing
    assert not torch.equal(bufs["cb4_i8"][0], bufs["cb4_i8"][1])


@pytest.mark.skipif(
    not hi2v5_kernels_available(), reason="requires gfx1030 HI2 v5 HIP kernels"
)
def test_hi2v5_dense_cb4_i8_gpu_parity():
    device = torch.device("cuda:0")
    t_lin = _make_synthetic_linear_v5(
        128, 256, [4, 4], seed=33, with_col_scale=True, with_cb_tables=False
    )
    custom_cb4 = torch.tensor(
        [-127, -108, -86, -68, -50, -35, -21, -8, 8, 21, 35, 50, 68, 86, 108, 127],
        dtype=torch.int8,
    )
    t_with_i8 = {**t_lin, "cb4_i8": custom_cb4}

    lin = object.__new__(torch.nn.Module)
    torch.nn.Module.__init__(lin)
    lin.tp_rank = 0
    lin.tp_size = 1
    lin.output_size = 128
    lin.output_size_per_partition = 128
    method = HI2V5LinearMethod(optional_fields={"col_scale", "cb4_i8"}, rot_in=128)
    method.create_weights(lin, 256, [128], 256, 128, torch.float16)
    lin.to(device)
    for k, v in t_with_i8.items():
        getattr(lin, f"hi2v5_{k}").weight_loader(getattr(lin, f"hi2v5_{k}"), v)
    method.process_weights_after_loading(lin)

    x = torch.randn((5, 256), dtype=torch.float16, device=device)
    out = method.apply(lin, x)
    # Exact kernel check with pre-quantized activation (matches test_hi2v5_dense_gemm)
    x_i8 = torch.empty((5, 256), dtype=torch.int8, device=device)
    x_sc = torch.empty((5,), dtype=torch.float32, device=device)
    inv_cs = (1.0 / t_with_i8["col_scale"].to(device).float()).half().contiguous()
    ops.hi2v5_transform_i8_rdna2(x, inv_cs, hv5.SEED_COL, 0, 128, x_i8, x_sc)
    w_deq = hv5.dequantize_linear_v5(t_with_i8, codebook="gauss_lm_i8").to(device)
    exact = F.linear(x_i8.float() * x_sc.unsqueeze(-1), w_deq).half()
    torch.testing.assert_close(out, exact, atol=2e-2, rtol=1e-2)
    ref = hv5.reference_linear_v5(x.cpu(), t_with_i8, rot_in=128).to(device)
    cos = F.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0)
    assert float(cos) > 0.9995


@pytest.mark.skipif(
    not hi2v5_moe_kernels_available(), reason="requires gfx1030 HI2 A8 MoE HIP kernels"
)
def test_hi2v5_moe_per_slice_cb4_i8_gpu_parity():
    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(81)
    num_experts, top_k, hidden, inter = 6, 2, 256, 128
    w13 = _make_synthetic_stack_v5(num_experts, 2, inter, hidden, [4], seed=40)
    w2 = _make_synthetic_stack_v5(
        num_experts, 1, hidden, inter, [4], seed=41, with_col_scale=True
    )
    w13["row_scale"] *= 0.05
    w2["row_scale"] *= 0.05

    base4 = hv5.codebook_i8_v5(4, "gauss_lm_i8", "cpu").to(torch.int32)
    cb13 = (
        (base4.unsqueeze(0) + torch.arange(num_experts * 2).unsqueeze(1) - 5)
        .clamp(-127, 127)
        .to(torch.int8)
    )
    cb2 = (
        (base4.unsqueeze(0) + (torch.arange(num_experts) * 2).unsqueeze(1) - 4)
        .clamp(-127, 127)
        .to(torch.int8)
    )
    w13["cb4_i8"] = cb13
    w2["cb4_i8"] = cb2

    class _DummyRouted:
        layer_name = "test.experts_cb_i8"
        activation = "silu"
        swiglu_limit = None

    dummy_moe_cfg = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(use_ep=False),
        tp_rank=0,
        tp_size=1,
        swiglu_limit=None,
    )
    method = HI2V5MoEMethod(dummy_moe_cfg, codebook="gauss_lm_i8", rot_in=128)
    layer: Any = _DummyRouted()
    layer._hi2v5_staging = {
        "gate_up": {k: v.clone() for k, v in w13.items()},
        "down": {k: v.clone() for k, v in w2.items()},
    }
    layer._hi2v5_weights = {}
    layer._hi2v5_col_off = {}
    layer._hi2v5_act_offset = {}
    layer._hi2v5_k = {}
    layer._hi2v5_max_tiles64 = {}
    layer._hi2v5_max_tiles128 = {}
    layer._hi2v5_max_tiles512 = {}
    layer._hi2v5_hidden_size = hidden
    layer._hi2v5_inter_per_part = inter
    layer._hi2v5_num_experts = num_experts
    layer._hi2v5_processed = False
    layer.w13_weight = torch.empty(1, device=device)
    layer.register_buffer = lambda name, tensor, persistent=False: setattr(
        layer, name, tensor
    )

    method.process_weights_after_loading(layer)

    x = torch.randn((8, hidden), generator=g, dtype=torch.float16).to(device)
    topk_ids = torch.randint(
        0, num_experts, (8, top_k), generator=g, dtype=torch.int32
    ).to(device)
    topk_w = torch.softmax(torch.randn((8, top_k), generator=g), dim=-1).to(
        device=device, dtype=torch.float32
    )

    out = method.apply(layer, x, topk_w, topk_ids, None, None)
    ref = hv5.reference_moe_v5(
        x.cpu(),
        w13,
        w2,
        topk_w.cpu(),
        topk_ids.cpu(),
        codebook="gauss_lm_i8",
        rot_in=128,
    ).to(device)
    cos = F.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0)
    assert float(cos) > 0.9995
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(
    not hi2v5_kernels_available()
    or not hasattr(torch.ops._rocm_C, "gemm_w8a8_i8_prequant_rdna2"),
    reason="requires gfx1030 gemm_w8a8_i8_prequant_rdna2 kernel",
)
@pytest.mark.parametrize("m", [9, 12, 24, 64, 512])
def test_hi2v5_plain8_prequant_w8a8_and_col_off_gpu(m: int):
    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(101 + m)
    k = 256
    r0, r1 = 128, 192
    t0 = _make_synthetic_linear_v5(
        r0, k, [8, 8], seed=11 + m, with_col_scale=False, with_cb_tables=False
    )
    t1 = _make_synthetic_linear_v5(
        r1, k, [8, 8, 8], seed=29 + m, with_col_scale=True, with_cb_tables=False
    )
    t0["row_scale"] *= 0.05
    t1["row_scale"] *= 0.05

    method = HI2V5LinearMethod(
        optional_fields=frozenset({"col_scale"}), rot_in=128, use_kernels=True
    )
    layer: Any = object.__new__(MergedColumnParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.tp_rank = 0
    layer.tp_size = 1
    layer.output_sizes = [r0, r1]
    layer.prefix = "test.plain8_merged"
    method.create_weights(layer, k, [r0, r1], k, r0 + r1, torch.float16)
    for sid, part in ((0, t0), (1, t1)):
        for fld, val in part.items():
            param = getattr(layer, f"hi2v5_{fld}")
            param.weight_loader(param, val, shard_id=sid)
    layer.to(device)
    method.process_weights_after_loading(layer)

    assert len(layer._hi2v5_segments) == 2
    assert all(s["is_plain8"] for s in layer._hi2v5_segments)

    x = torch.randn((m, k), generator=g, dtype=torch.float16).to(device)
    out = method.apply(layer, x)
    ref0 = hv5.reference_linear_v5(x.cpu(), t0, rot_in=128).to(device)
    ref1 = hv5.reference_linear_v5(x.cpu(), t1, rot_in=128).to(device)
    ref = torch.cat([ref0, ref1], dim=-1)
    cos = F.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0)
    assert float(cos) > 0.999
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=2e-2)


@pytest.mark.skipif(
    not hi2v5_moe_kernels_available(), reason="requires gfx1030 HI2 A8 MoE HIP kernels"
)
@pytest.mark.parametrize("tokens", [1, 8, 24, 32, 64])
def test_hi2v5_moe_ep4_direct_and_prefill_gpu(tokens: int):
    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(211 + tokens)
    global_experts, ep_size, top_k = 16, 4, 4
    local_experts = global_experts // ep_size
    hidden, inter = 256, 128
    w13 = _make_synthetic_stack_v5(global_experts, 2, inter, hidden, [4], seed=61)
    w2 = _make_synthetic_stack_v5(
        global_experts, 1, hidden, inter, [4], seed=62, with_col_scale=True
    )
    w13["row_scale"] *= 0.05
    w2["row_scale"] *= 0.05

    x = torch.randn((tokens, hidden), generator=g, dtype=torch.float16).to(device)
    # Include both active and remote-only tokens for EP ranks.
    if tokens == 1:
        topk_ids = torch.tensor([[0, 4, 8, 12]], dtype=torch.int32, device=device)
    else:
        topk_ids = torch.stack(
            [torch.randperm(global_experts, generator=g)[:top_k] for _ in range(tokens)]
        ).to(device=device, dtype=torch.int32)
        topk_ids[0] = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    topk_w = torch.softmax(torch.randn((tokens, top_k), generator=g), dim=-1).to(
        device=device, dtype=torch.float32
    )

    class _DummyRouted:
        activation = "silu"
        swiglu_limit = None

    out_total = torch.zeros((tokens, hidden), dtype=torch.float16, device=device)
    for ep_rank in range(ep_size):
        emap = torch.full((global_experts,), -1, dtype=torch.int32)
        lo_e = ep_rank * local_experts
        emap[lo_e : lo_e + local_experts] = torch.arange(
            local_experts, dtype=torch.int32
        )
        dummy_moe_cfg = SimpleNamespace(
            moe_parallel_config=SimpleNamespace(use_ep=True),
            tp_rank=0,
            tp_size=1,
            ep_rank=ep_rank,
            ep_size=ep_size,
            swiglu_limit=None,
        )
        method = HI2V5MoEMethod(dummy_moe_cfg, codebook="gauss_lm_i8", rot_in=128)
        layer: Any = _DummyRouted()
        layer.layer_name = f"test.ep_rank{ep_rank}"
        layer.global_num_experts = global_experts
        layer.expert_map = emap.to(device)
        layer._hi2v5_staging = {
            "gate_up": {k: v.clone() for k, v in w13.items()},
            "down": {k: v.clone() for k, v in w2.items()},
        }
        layer._hi2v5_weights = {}
        layer._hi2v5_col_off = {}
        layer._hi2v5_act_offset = {}
        layer._hi2v5_k = {}
        layer._hi2v5_max_tiles64 = {}
        layer._hi2v5_max_tiles128 = {}
        layer._hi2v5_max_tiles512 = {}
        layer._hi2v5_hidden_size = hidden
        layer._hi2v5_inter_per_part = inter
        layer._hi2v5_num_experts = local_experts
        layer._hi2v5_processed = False
        layer.w13_weight = torch.empty(1, device=device)
        layer.register_buffer = lambda name, tensor, persistent=False, _l=layer: (
            setattr(_l, name, tensor)
        )

        method.process_weights_after_loading(layer)
        out_total = out_total + method.apply(layer, x, topk_w, topk_ids, None, None)

    ref = hv5.reference_moe_v5(
        x.cpu(),
        w13,
        w2,
        topk_w.cpu(),
        topk_ids.cpu(),
        codebook="gauss_lm_i8",
        rot_in=128,
    ).to(device)
    cos = F.cosine_similarity(
        out_total.float().reshape(-1), ref.float().reshape(-1), dim=0
    )
    assert float(cos) > 0.9995
    torch.testing.assert_close(out_total, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not hasattr(torch.ops._rocm_C, "hi2v5_int8row_lookup_rdna2"),
    reason="requires gfx1030 hi2v5_int8row_lookup_rdna2 kernel",
)
@pytest.mark.parametrize("use_pinned", [False, True])
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_hi2v5_int8row_lookup_cuda_and_pinned_gpu(
    use_pinned: bool, id_dtype: torch.dtype
):
    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(303)
    v_local, width = 120, 256
    start, end = 50, 170
    w_i8_cpu = torch.randint(-127, 128, (v_local, width), generator=g, dtype=torch.int8)
    sc_cpu = (0.01 + 0.05 * torch.rand(v_local, generator=g)).to(torch.float16)

    if use_pinned:
        w_src = torch.empty(
            w_i8_cpu.shape, dtype=torch.int8, device="cpu", pin_memory=True
        )
        w_src.copy_(w_i8_cpu)
        s_src = torch.empty(
            sc_cpu.shape, dtype=torch.float16, device="cpu", pin_memory=True
        )
        s_src.copy_(sc_cpu)
    else:
        w_src = w_i8_cpu.to(device)
        s_src = sc_cpu.to(device)

    ids_cpu = torch.tensor([50, 77, 169, 10, 170, -1, 100], dtype=id_dtype)
    ids_dev = ids_cpu.to(device)
    out = torch.empty((ids_cpu.numel(), width), dtype=torch.float16, device=device)
    ops.hi2v5_int8row_lookup_rdna2(w_src, s_src, ids_dev, out, start, end)

    expected = torch.zeros((ids_cpu.numel(), width), dtype=torch.float16)
    for idx, tok in enumerate(ids_cpu.tolist()):
        if start <= tok < end:
            loc = tok - start
            expected[idx] = (w_i8_cpu[loc].float() * sc_cpu[loc].float()).to(
                torch.float16
            )
    torch.testing.assert_close(out, expected.to(device), atol=1e-3, rtol=1e-3)


def test_hi2v5_ple_disk_table_and_worker_regex(tmp_path):
    import numpy as np

    from vllm.models.qwen4_exp.common.hi2v5_ple_embedding import (
        Hi2v5NgramTable,
    )
    from vllm.v1.ple_offload.worker import _ple_disk_shard_of

    pfx = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
    assert _ple_disk_shard_of(f"{pfx}.shard_0.weight") == pfx
    assert _ple_disk_shard_of(f"{pfx}.shard_3.hi2v5_row_i8") == pfx
    assert _ple_disk_shard_of(f"{pfx}.shard_3.hi2v5_row_scale") == pfx
    assert _ple_disk_shard_of(f"{pfx}.layer_multipliers") is None

    g = torch.Generator(device="cpu").manual_seed(404)
    sh0_i8 = torch.randint(-127, 128, (64, 160), generator=g, dtype=torch.int8)
    sh0_sc = (0.01 + 0.03 * torch.rand(64, generator=g)).to(torch.float16)
    sh1_i8 = torch.randint(-127, 128, (40, 160), generator=g, dtype=torch.int8)
    sh1_sc = (0.01 + 0.03 * torch.rand(40, generator=g)).to(torch.float16)

    f0 = str(tmp_path / "ple0.safetensors")
    f1 = str(tmp_path / "ple1.safetensors")
    save_file(
        {
            f"{pfx}.shard_0.hi2v5_row_i8": sh0_i8,
            f"{pfx}.shard_0.hi2v5_row_scale": sh0_sc,
        },
        f0,
    )
    save_file(
        {
            f"{pfx}.shard_1.hi2v5_row_i8": sh1_i8,
            f"{pfx}.shard_1.hi2v5_row_scale": sh1_sc,
        },
        f1,
    )
    payload = {
        "prefix": pfx,
        "rows": 104,
        "width": 160,
        "shards": [
            {
                "start": 0,
                "rows": 64,
                "i8_file": f0,
                "i8_key": f"{pfx}.shard_0.hi2v5_row_i8",
                "scale_file": f0,
                "scale_key": f"{pfx}.shard_0.hi2v5_row_scale",
            },
            {
                "start": 64,
                "rows": 40,
                "i8_file": f1,
                "i8_key": f"{pfx}.shard_1.hi2v5_row_i8",
                "scale_file": f1,
                "scale_key": f"{pfx}.shard_1.hi2v5_row_scale",
            },
        ],
    }
    tbl = Hi2v5NgramTable(payload)
    tbl.populate_page_tables()
    ids = torch.tensor([0, 63, 64, 103, 12, 103], dtype=torch.int64)
    full_i8 = torch.cat([sh0_i8, sh1_i8], dim=0)
    full_sc = torch.cat([sh0_sc, sh1_sc], dim=0)
    expected = full_i8[ids].float() * full_sc[ids].float().unsqueeze(-1)

    out_np = np.empty((ids.numel(), 160), dtype=np.float32)
    tbl.gather_rows_small(ids.numpy(), out_np)
    torch.testing.assert_close(torch.from_numpy(out_np), expected, atol=1e-4, rtol=1e-4)

    out_t = torch.empty((ids.numel(), 160), dtype=torch.float16)
    tbl.gather_into(ids, out_t)
    torch.testing.assert_close(out_t, expected.to(torch.float16), atol=1e-3, rtol=1e-3)

    # Exercise large gather_into branch (> 1024 ids) as well
    many_ids = torch.randint(0, 104, (1200,), generator=g, dtype=torch.int64)
    out_many = torch.empty((1200, 160), dtype=torch.float16)
    tbl.gather_into(many_ids, out_many)
    expected_many = (
        full_i8[many_ids].float() * full_sc[many_ids].float().unsqueeze(-1)
    ).to(torch.float16)
    torch.testing.assert_close(out_many, expected_many, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU/ROCm device")
def test_hi2v5_ple_disk_offload_embedding_stage_gpu(tmp_path):
    from vllm.models.qwen4_exp.common.hi2v5_ple_embedding import (
        Hi2v5NgramTable,
        Qwen4ExpPLEHI2V5DiskOffloadEmbedding,
    )

    device = torch.device("cuda:0")
    pfx = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
    g = torch.Generator(device="cpu").manual_seed(505)
    w_i8 = torch.randint(-127, 128, (80, 160), generator=g, dtype=torch.int8)
    w_sc = (0.01 + 0.03 * torch.rand(80, generator=g)).to(torch.float16)
    f0 = str(tmp_path / "ple_disk.safetensors")
    save_file(
        {f"{pfx}.shard_0.hi2v5_row_i8": w_i8, f"{pfx}.shard_0.hi2v5_row_scale": w_sc},
        f0,
    )
    payload = {
        "prefix": pfx,
        "rows": 80,
        "width": 160,
        "shards": [
            {
                "start": 0,
                "rows": 80,
                "i8_file": f0,
                "i8_key": f"{pfx}.shard_0.hi2v5_row_i8",
                "scale_file": f0,
                "scale_key": f"{pfx}.shard_0.hi2v5_row_scale",
            }
        ],
    }
    emb: Any = object.__new__(Qwen4ExpPLEHI2V5DiskOffloadEmbedding)
    torch.nn.Module.__init__(emb)
    emb._table = Hi2v5NgramTable(payload)
    emb._num_ngram_heads = 4
    emb.embedding_dim = 160
    emb._output_dim = 4 * 160
    emb._host_ids = torch.empty(
        (16, 4), dtype=torch.int64, device="cpu", pin_memory=True
    )
    emb._host_rows = torch.empty(
        (16, 4, 160), dtype=torch.float16, device="cpu", pin_memory=True
    )
    emb._gpu_rows = torch.zeros((16, 4, 160), dtype=torch.float16, device=device)

    for ids in (
        torch.tensor([[1, 2, 3, 4], [79, 0, 5, 6]], dtype=torch.int64, device=device),
        torch.randint(0, 80, (12, 4), generator=g, dtype=torch.int64).to(device),
    ):
        ntok = ids.shape[0]
        emb.stage_ids(ids, ntok)
        out = emb.staged_rows(ntok)
        exp = (
            (w_i8[ids.cpu()].float() * w_sc[ids.cpu()].float().unsqueeze(-1))
            .to(torch.float16)
            .reshape(ntok, 4 * 160)
        )
        torch.testing.assert_close(out, exp.to(device), atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not hasattr(torch.ops._rocm_C, "gemm_w8a8_i8_prequant_rdna2"),
    reason="requires gfx1030 gemm_w8a8_i8_prequant_rdna2 kernel",
)
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 23, 24, 64])
@pytest.mark.parametrize("n", [128, 512, 1024, 2048])
def test_gemm_w8a8_i8_prequant_gemv_and_gemm_gpu(m: int, n: int):
    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(404 + m * 17 + n)
    k = 1024
    col_off = 64
    x_i8 = torch.randint(-127, 128, (m, k), generator=g, dtype=torch.int8).to(device)
    x_sc = (0.01 + 0.05 * torch.rand(m, generator=g)).to(dtype=torch.float32).to(device)
    w_i8 = torch.randint(-127, 128, (n, k), generator=g, dtype=torch.int8).to(device)
    w_sc = (
        (0.005 + 0.02 * torch.rand(n, generator=g)).to(dtype=torch.float32).to(device)
    )

    out = torch.full((m, n + col_off), -9.0, dtype=torch.float16, device=device)
    ops.gemm_w8a8_i8_prequant_rdna2(x_i8, x_sc, w_i8, w_sc, out, col_off, -1)

    ref = (
        (x_i8.float() @ w_i8.float().t()) * (x_sc.unsqueeze(1) * w_sc.unsqueeze(0))
    ).to(torch.float16)
    torch.testing.assert_close(out[:, col_off:], ref, atol=2e-2, rtol=1e-2)
    assert torch.all(out[:, :col_off] == -9.0)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not hasattr(torch.ops._rocm_C, "hi2v5_transform_i8_batched_rdna2")
    or not hasattr(torch.ops._rocm_C, "gemm_w8a8_i8_prequant_multiseg_rdna2"),
    reason="requires gfx1030 batched transform and multiseg W8A8 kernels",
)
@pytest.mark.parametrize("seg_rows", [(512, 512), (2048, 128, 128)])
@pytest.mark.parametrize("m", [1, 3, 8, 9, 12, 13, 16, 23, 24, 64])
def test_hi2v5_multiseg_batched_transform_and_gemm_gpu(
    seg_rows: tuple[int, ...], m: int
):
    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(505 + len(seg_rows) * 19 + m)
    k = 2048
    s_cnt = len(seg_rows)
    col_seed = 305419896
    col_off = 0
    rot_in = 128

    x = (0.2 * torch.randn((m, k), generator=g)).to(dtype=torch.float16).to(device)
    inv_cs = (
        (0.5 + torch.rand((s_cnt, k), generator=g)).to(dtype=torch.float16).to(device)
    )
    n_tot = sum(seg_rows)
    w_i8 = torch.randint(-127, 128, (n_tot, k), generator=g, dtype=torch.int8).to(
        device
    )
    w_sc = (
        (0.005 + 0.02 * torch.rand(n_tot, generator=g))
        .to(dtype=torch.float32)
        .to(device)
    )

    x_i8_all = torch.empty((s_cnt, m, k), dtype=torch.int8, device=device)
    x_sc_all = torch.empty((s_cnt, m), dtype=torch.float32, device=device)
    out = torch.empty((m, n_tot), dtype=torch.float16, device=device)
    end0 = seg_rows[0]
    end1 = seg_rows[0] + seg_rows[1]
    ops.hi2v5_transform_i8_batched_rdna2(
        x, inv_cs, col_seed, col_off, rot_in, x_i8_all, x_sc_all
    )
    ops.gemm_w8a8_i8_prequant_multiseg_rdna2(
        x_i8_all, x_sc_all, w_i8, w_sc, out, end0, end1
    )

    ref_parts = []
    r0 = 0
    for s, rn in enumerate(seg_rows):
        xi8 = torch.empty((m, k), dtype=torch.int8, device=device)
        xsc = torch.empty((m,), dtype=torch.float32, device=device)
        ops.hi2v5_transform_i8_rdna2(x, inv_cs[s], col_seed, col_off, rot_in, xi8, xsc)
        torch.testing.assert_close(x_i8_all[s], xi8)
        torch.testing.assert_close(x_sc_all[s], xsc)
        yo = torch.empty((m, rn), dtype=torch.float16, device=device)
        ops.gemm_w8a8_i8_prequant_rdna2(
            xi8, xsc, w_i8[r0 : r0 + rn], w_sc[r0 : r0 + rn], yo, 0, -1
        )
        ref_parts.append(yo)
        r0 += rn
    ref = torch.cat(ref_parts, dim=-1)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=1e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not hasattr(torch.ops._rocm_C, "hi2v5_gate_sigmoid_mul_rdna2"),
    reason="requires gfx1030 hi2v5_gate_sigmoid_mul_rdna2 kernel",
)
@pytest.mark.parametrize("m", [1, 3, 8, 24, 64])
def test_hi2v5_gate_sigmoid_mul_gpu(m: int):
    import torch.nn.functional as F

    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(606 + m)
    h = 2048
    x = (0.25 * torch.randn((m, h), generator=g)).to(dtype=torch.float16, device=device)
    w = (0.1 * torch.randn((1, h), generator=g)).to(dtype=torch.float16, device=device)
    out = (0.5 * torch.randn((m, h), generator=g)).to(
        dtype=torch.float16, device=device
    )
    expected = (F.sigmoid(x.float() @ w.float().t()) * out.float()).to(torch.float16)

    ops.hi2v5_gate_sigmoid_mul_rdna2(x, w, out)
    torch.testing.assert_close(out, expected, atol=2e-3, rtol=2e-3)

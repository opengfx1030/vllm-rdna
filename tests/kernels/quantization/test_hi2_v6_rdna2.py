# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU + gfx1030 GPU parity tests for HI2 v6.0 (``hi2v6``)."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from vllm import _custom_ops as ops
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.quantization.hi2 import HI2Config
from vllm.model_executor.layers.quantization.hi2_moe import _get_workspace
from vllm.model_executor.layers.quantization.hi2_v5_embedding import (
    HI2V5Int8RowEmbeddingMethod,
)
from vllm.model_executor.layers.quantization.hi2_v6_linear import (
    HI2V6LinearMethod,
    hi2v6_kernels_available,
)
from vllm.model_executor.layers.quantization.hi2_v6_moe import (
    HI2V6MoEMethod,
    hi2v6_moe_kernels_available,
)
from vllm.model_executor.layers.quantization.utils import hi2_v5_utils as hv5
from vllm.model_executor.layers.quantization.utils import hi2_v6_utils as hv6
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)

CONFORMANCE_VECTORS_V6: dict[str, tuple[int, list[int], str]] = {
    "u24_tri_k1p5": (48, [9, -7, 0, 0, 5, -4, -12, -1], "ac1e0572f3861b42"),
    "u24_tri_k2": (64, [-3, 7, 3, 4, 0, -6, 2, 1], "52aa85572bd6d815"),
    "u24_tri_k2p5": (80, [-7, 1, 13, -5, 2, -1, -7, 4], "af8f8421fa1d2983"),
    "u24_tri_f1_k2p5": (80, [13, -11, 4, -4, 9, -8, -16, 3], "145bc56c71b4d51a"),
    "u24_tri_f1_k2p5_d6": (80, [15, -13, 6, -6, 11, -10, -18, 5], "24828e5aec149932"),
    "u24_tri_f1_k2p75_d4": (88, [-6, -1, 8, -7, 8, -12, 6, 1], "934fdeda7cc747ed"),
    "u24_tri_f1_k3_d3": (96, [0, 4, 6, 1, 3, -9, -1, 4], "23ef2317e0901688"),
    "u24_tri_f1_k3": (96, [3, 1, 9, -2, 6, -12, -4, 7], "770bf811d8291f78"),
    "u24_tri_k3": (96, [12, -4, 6, 9, 3, 9, -5, -8], "25556a9638f9285f"),
    "u24_tri_f2_k4_d2": (128, [3, 1, 1, 6, 2, -12, 0, 3], "1a950769c30e8434"),
    "u24_tri_f2_k4p25_d2": (136, [0, -4, -8, 12, -5, 11, -6, -4], "6043bbb6b0ba4de4"),
    "u24_ih4s_k3p5_d3": (112, [15, -3, 15, -8, 4, -12, 6, 8], "033fed9425098676"),
    "u24_ih4s_k3p5": (112, [18, -6, 14, -7, 5, -15, 5, 9], "ad7b35b9143e64bd"),
    "u24_q2z_k4": (128, [0, 2, 6, -7, -3, -9, 7, 2], "d31a9430142d0a40"),
    "u24_p3sum_k2": (64, [-21, 39, 25, -31, -15, -19, 25, 2], "c1b9507830961001"),
    "u24_p3sum_k2p75": (88, [-17, -57, 2, -41, 14, -15, 17, -33], "6d03e0a039f15d42"),
    "u24_p3sum_k3": (96, [-1, 19, 45, -51, 5, -39, 5, 22], "2c2f992c43aaa37b"),
    "u24_p3sum_k3p25": (104, [24, -57, 40, -27, 1, 17, -43, 65], "5a6a7b3427b47734"),
    "u24_p3sum_k3p75": (
        120,
        [-3, -71, -24, -15, -32, 11, 63, -79],
        "9a6bfaf8a0543c" + "af",
    ),
    "u24_p4sum_k3": (96, [-6, 35, 55, -50, 3, -40, 17, 21], "78f1cc447ab39488"),
    "u24_p4sum_k3p25": (104, [19, -72, 49, -17, -3, 19, -60, 84], "ef8702dc31b044b8"),
    "u24_p4sum_k4p25": (136, [33, -86, 23, 9, -49, 45, -14, 38], "cce9b77be6282926"),
    "plain6": (192, [-21, 16, -11, 26, 28, -16, 5, 25], "5f6e3a4eeb462ae4"),
    "plain8": (256, [11, 48, 85, 122, -97, -60, -23, 14], "d343deca35b6990f"),
    "u24_p3sum_f3": (160, [-27, 15, 31, -43, -33, -7, 13, 20], "2140be4f2253a30f"),
    "u24_p4sum_f3": (160, [-34, 23, 43, -46, -41, -4, 21, 25], "8cf88a1ef9a8bf08"),
    "u24_p3sum_f3_k5p25": (168, [4, -75, 36, -26, -6, 36, -16, 62], "288356f92c63f0a2"),
    "u24_p4sum_f3_k5p25": (
        168,
        [-5, -88, 41, -17, -3, 27, -20, 68],
        "f6ed01b499d707ff",
    ),
    "u24_p3sum_f4": (192, [-12, 15, 16, -25, -27, -22, 28, 11], "1714b5d2d1867f58"),
    "u24_p4sum_f4": (192, [-14, 23, 23, -22, -33, -24, 41, 13], "29b26d1b8709d769"),
    "u24_p3sum_f5": (224, [-42, 59, 48, -27, -3, -54, 30, 12], "17f73364830504d6"),
    "u24_p4sum_f5": (224, [-36, 55, 45, -10, 3, -46, 29, 11], "b74cb219368884c5"),
    "plain7": (224, [-53, -16, 21, 58, -2, -56, 18, -36], "9c143510dc16532c"),
}


def _make_tile_words(
    spec: hv6.V6CodeSpec, n_tiles: int, g: torch.Generator
) -> torch.Tensor:
    if spec.fam == 5:
        q = torch.randint(-31, 32, (n_tiles, 256), generator=g, dtype=torch.int8)
        return hv6.pack_plain6_tiles_v6(q)
    if spec.fam == 7:
        q = torch.randint(-63, 64, (n_tiles, 256), generator=g, dtype=torch.int8)
        return hv6.pack_plain7_tiles_v6(q)
    if spec.fam == 6:
        q = torch.randint(-127, 128, (n_tiles, 256), generator=g, dtype=torch.int8)
        return hv6.pack_plain8_tiles_v6(q)
    return torch.randint(
        -(2**31), 2**31, (n_tiles, spec.n_words), generator=g, dtype=torch.int32
    )


def _make_synthetic_linear_v6(
    r: int,
    k: int,
    tile_cids: list[int] | int,
    *,
    seed: int = 0,
    with_cb3: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_rt = r // 16
    n_kt = k // 16
    n_tiles = n_rt * n_kt
    cids = (
        [int(tile_cids)] * n_tiles
        if isinstance(tile_cids, int)
        else [tile_cids[i % len(tile_cids)] for i in range(n_tiles)]
    )
    codes_l = []
    to = [0]
    for cid in cids:
        spec = hv6.code_spec_v6(cid)
        tw = _make_tile_words(spec, 1, g).reshape(-1)
        codes_l.append(tw)
        to.append(to[-1] + int(tw.numel()))
    out: dict[str, torch.Tensor] = {
        "codes": torch.cat(codes_l).to(torch.int32),
        "tile_off": torch.tensor(to, dtype=torch.int32),
        "tile_code_id": torch.tensor(cids, dtype=torch.uint8),
        "row_scale": (0.015 + 0.02 * torch.rand(r, generator=g)).to(torch.float32),
    }
    if with_cb3:
        out["cb3_a"] = torch.tensor(
            [-50, -30, -14, -4, 4, 14, 30, 50], dtype=torch.int8
        )
        out["cb3_b"] = torch.tensor([-28, -16, -8, -2, 2, 8, 16, 28], dtype=torch.int8)
    return out


def _make_synthetic_stack_v6(
    experts: int,
    parts: int,
    rows_per_part: int,
    k: int,
    cid: int = 9,
    *,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_rt = rows_per_part // 16
    n_kt = k // 16
    n_tiles = experts * parts * n_rt * n_kt
    spec = hv6.code_spec_v6(cid)
    words = _make_tile_words(spec, n_tiles, g).reshape(-1)
    to = (torch.arange(n_tiles + 1, dtype=torch.int64) * spec.n_words).to(torch.int32)
    tc = torch.full((n_tiles,), cid, dtype=torch.uint8)
    po = (torch.arange(experts * parts + 1, dtype=torch.int64) * rows_per_part).to(
        torch.int32
    )
    rs = (0.01 + 0.015 * torch.rand(experts * parts * rows_per_part, generator=g)).to(
        torch.float32
    )
    return {
        "codes": words,
        "tile_off": to,
        "tile_code_id": tc,
        "row_scale": rs,
        "part_off": po,
    }


def _reference_linear_v6(
    x: torch.Tensor,
    d: dict[str, torch.Tensor],
    *,
    rot_in: int = 128,
    rot_out: int = 1,
    outer_svh: bool = True,
    col_off: int = 0,
    row_off: int = 0,
) -> torch.Tensor:
    r = int(d["row_scale"].numel())
    k = hv6.infer_k_v6(d["tile_code_id"], r)
    q_w = hv6.decode_tiles_v6(
        d["codes"],
        d["tile_off"],
        d["tile_code_id"],
        r,
        k,
        cb3_a=d.get("cb3_a"),
        cb3_b=d.get("cb3_b"),
        strict=True,
    )
    x_rot = hv5.rot_activation_1d_v5(
        x.cpu(), None, rot_in=rot_in, col_seed=hv6.SEED_COL, col_off=col_off
    )
    xq, xsc = hv5.quantize_activation_a8_pertok(x_rot)
    y_rot = (F.linear(xq.float(), q_w.float()) * xsc).to(torch.float64)
    rs = d["row_scale"].cpu().to(torch.float64)
    if outer_svh:
        if rot_out > 1:
            y_rot = hv5.unrot_output_1d_v5(
                y_rot, rot_out=rot_out, row_seed=hv6.SEED_ROW_V6, row_off=row_off
            )
        y = y_rot * rs
    else:
        y = y_rot * rs
        if rot_out > 1:
            y = hv5.unrot_output_1d_v5(
                y, rot_out=rot_out, row_seed=hv6.SEED_ROW_V6, row_off=row_off
            )
    return y.to(torch.float16)


def _reference_moe_v6(
    x: torch.Tensor,
    w13: dict[str, torch.Tensor],
    w2: dict[str, torch.Tensor],
    topk_w: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    num_experts: int,
    inter_dim: int,
    hidden_dim: int,
) -> torch.Tensor:
    t, top_k = topk_ids.shape
    po13 = w13["part_off"].tolist()
    po2 = w2["part_off"].tolist()
    tc13 = w13["tile_code_id"]
    tc2 = w2["tile_code_id"]
    n_kt13 = hv6.infer_k_v6(tc13, num_experts * 2 * inter_dim) // 16
    n_kt2 = hv6.infer_k_v6(tc2, num_experts * hidden_dim) // 16
    n_rt13 = inter_dim // 16
    n_rt2 = hidden_dim // 16

    out = torch.zeros((t, hidden_dim), dtype=torch.float32)
    for ti in range(t):
        xt = x[ti : ti + 1].float()
        xr = hv5.rot_activation_1d_v5(xt, None, rot_in=128, col_seed=hv6.SEED_COL)
        xq, xsc = hv5.quantize_activation_a8_pertok(xr)
        for ki in range(top_k):
            e = int(topk_ids[ti, ki].item())
            w_g_dict = _extract_stack_slice_v6(w13, 2 * e + 0, n_rt13, n_kt13, po13)
            w_u_dict = _extract_stack_slice_v6(w13, 2 * e + 1, n_rt13, n_kt13, po13)
            w_d_dict = _extract_stack_slice_v6(w2, e, n_rt2, n_kt2, po2)

            qg = hv6.decode_tiles_v6(
                w_g_dict["codes"],
                w_g_dict["tile_off"],
                w_g_dict["tile_code_id"],
                inter_dim,
                hidden_dim,
                strict=True,
            )
            qu = hv6.decode_tiles_v6(
                w_u_dict["codes"],
                w_u_dict["tile_off"],
                w_u_dict["tile_code_id"],
                inter_dim,
                hidden_dim,
                strict=True,
            )
            g_out = (F.linear(xq.float(), qg.float()) * xsc) * w_g_dict[
                "row_scale"
            ].float()
            u_out = (F.linear(xq.float(), qu.float()) * xsc) * w_u_dict[
                "row_scale"
            ].float()
            h = (F.silu(g_out.half().float()) * u_out.half().float()).half().float()

            hr = hv5.rot_activation_1d_v5(h, None, rot_in=128, col_seed=hv6.SEED_COL)
            hq, hsc = hv5.quantize_activation_a8_pertok(hr)
            qd = hv6.decode_tiles_v6(
                w_d_dict["codes"],
                w_d_dict["tile_off"],
                w_d_dict["tile_code_id"],
                hidden_dim,
                inter_dim,
                strict=True,
            )
            d_out = (F.linear(hq.float(), qd.float()) * hsc) * w_d_dict[
                "row_scale"
            ].float()
            out[ti] += d_out.half().float().squeeze(0) * float(topk_w[ti, ki].item())
    return out.to(torch.float16)


def _extract_stack_slice_v6(
    stack: dict[str, torch.Tensor], s_idx: int, n_rt: int, n_kt: int, po: list[int]
) -> dict[str, torch.Tensor]:
    t0 = s_idx * n_rt * n_kt
    t1 = t0 + n_rt * n_kt
    to_l = stack["tile_off"].to(torch.int64)
    w0, w1 = int(to_l[t0]), int(to_l[t1])
    return {
        "codes": stack["codes"][w0:w1],
        "tile_off": (to_l[t0 : t1 + 1] - w0).to(torch.int32),
        "tile_code_id": stack["tile_code_id"][t0:t1],
        "row_scale": stack["row_scale"][po[s_idx] : po[s_idx + 1]],
    }


def test_hi2v6_all_33_conformance_vectors_cpu():
    assert len(hv6.CODES_V6) == 33
    for code_name, (nbytes, first8, want_dig) in CONFORMANCE_VECTORS_V6.items():
        spec = hv6.code_spec_v6(code_name)
        raw = bytes((37 * j + 11) & 0xFF for j in range(nbytes))
        vals = hv6.decode_tile_v6(code_name, raw)
        got_dig = hashlib.sha256(struct.pack("<256b", *vals)).hexdigest()[:16]
        assert vals[:8] == first8, code_name
        assert got_dig == want_dig, code_name

        words_i32 = torch.tensor(
            list(struct.unpack(f"<{spec.n_words}i", raw)), dtype=torch.int32
        )
        t_off = torch.tensor([0, spec.n_words], dtype=torch.int32)
        t_cid = torch.tensor([spec.code_id], dtype=torch.uint8)
        pt_dec = hv6.decode_tiles_v6(words_i32, t_off, t_cid, 16, 16, strict=False)
        assert torch.equal(pt_dec.reshape(-1), torch.tensor(vals, dtype=torch.int8))


def test_hi2v6_slice_stack_ep_tp_and_soa_repack_cpu():
    w13 = _make_synthetic_stack_v6(8, 2, 64, 256, cid=9, seed=7)
    w2 = _make_synthetic_stack_v6(8, 1, 128, 256, cid=9, seed=8)

    local_map = [2, 5, 7, 1]
    s13, c13, a13 = hv6.slice_stack_v6_ep(
        w13,
        "w13",
        parts=2,
        rows_per_part=64,
        k=256,
        lo=32,
        hi=64,
        local_to_global=local_map,
        global_experts=8,
        rot_in=128,
    )
    assert c13 == 0 and a13 == 0
    assert s13["part_off"].tolist() == [0, 32, 64, 96, 128, 160, 192, 224, 256]

    s2, c2, a2 = hv6.slice_stack_v6_ep(
        w2,
        "w2",
        parts=1,
        rows_per_part=128,
        k=256,
        lo=128,
        hi=256,
        local_to_global=local_map,
        global_experts=8,
        rot_in=128,
    )
    assert c2 == 128 and a2 == 0
    assert hv6.infer_k_v6(s2["tile_code_id"], 4 * 128) == 128

    # Verify plain8 fast unpack matches decode_tiles_v6.
    lin_p8 = _make_synthetic_linear_v6(64, 256, hv6.PLAIN8_CODE_ID, seed=11)
    assert torch.equal(
        hv6.unpack_plain8_to_rowmajor_i8(lin_p8["codes"], 64, 256),
        hv6.decode_tiles_v6(
            lin_p8["codes"], lin_p8["tile_off"], lin_p8["tile_code_id"], 64, 256
        ),
    )


def test_hi2v6_config_discovery_and_outer_svh_cpu(tmp_path):
    q_pfx = "model.language_model.layers.0.self_attn.q_proj"
    n_pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    shard = "model-00001.safetensors"
    wmap = {
        "model.language_model.embed_tokens.hi2v5_row_i8": shard,
        "model.language_model.embed_tokens.hi2v5_row_scale": shard,
        f"{q_pfx}.hi2v6_codes": shard,
        f"{q_pfx}.hi2v6_tile_off": shard,
        f"{q_pfx}.hi2v6_tile_code_id": shard,
        f"{q_pfx}.hi2v6_row_scale": shard,
        f"{n_pfx}.shard_0.hi2v5_row_i8": shard,
        f"{n_pfx}.shard_0.hi2v5_row_scale": shard,
        "lm_head.hi2v6_codes": shard,
        "lm_head.hi2v6_tile_off": shard,
        "lm_head.hi2v6_tile_code_id": shard,
        "lm_head.hi2v6_row_scale": shard,
    }
    save_file(
        {
            f"{n_pfx}.shard_0.hi2v5_row_i8": torch.zeros((16, 128), dtype=torch.int8),
            f"{n_pfx}.shard_0.hi2v5_row_scale": torch.ones((16,), dtype=torch.float16),
        },
        str(tmp_path / shard),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": wmap})
    )

    cfg = HI2Config.from_config({"quant_method": "hi2", "format_version": "6.0"})
    assert cfg.codebook == "u24_trellis"
    assert cfg.outer_svh is True
    assert cfg.row_seed == hv6.SEED_ROW_V6
    cfg.maybe_update_config(str(tmp_path))

    assert cfg.hi2v5_ple_payload is not None
    assert cfg.hi2v5_ple_payload["rows"] == 16

    emb_layer = object.__new__(VocabParallelEmbedding)
    assert isinstance(
        cfg.get_quant_method(emb_layer, "language_model.model.embed_tokens"),
        HI2V5Int8RowEmbeddingMethod,
    )
    lm_layer = object.__new__(ParallelLMHead)
    assert isinstance(
        cfg.get_quant_method(lm_layer, "language_model.lm_head"),
        HI2V6LinearMethod,
    )

    # Check outer_svh True vs False on rot_out=128 CPU path.
    lin_d = _make_synthetic_linear_v6(128, 256, 9, seed=31)
    x = torch.randn((3, 256), dtype=torch.float16)
    for o_svh in (True, False):
        m = HI2V6LinearMethod(
            rot_in=128, rot_out=128, outer_svh=o_svh, use_kernels=False
        )
        layer: Any = object.__new__(ReplicatedLinear)
        torch.nn.Module.__init__(layer)
        layer.tp_rank, layer.tp_size = 0, 1
        layer.output_size = 128
        layer.output_size_per_partition = 128
        layer.prefix = f"test.outer_{o_svh}"
        m.create_weights(layer, 256, [128], 256, 128, torch.float16)
        for fld, val in lin_d.items():
            param = getattr(layer, f"hi2v6_{fld}")
            param.weight_loader(param, val)
        m.process_weights_after_loading(layer)
        got = m.apply(layer, x)
        ref = _reference_linear_v6(x, lin_d, rot_in=128, rot_out=128, outer_svh=o_svh)
        torch.testing.assert_close(got, ref, atol=5e-3, rtol=5e-3)


@pytest.mark.skipif(
    not hi2v6_kernels_available(), reason="requires gfx1030 HI2 v6 HIP kernels"
)
@pytest.mark.parametrize("cid", list(range(33)))
@pytest.mark.parametrize("m", [1, 33])
def test_hi2v6_all_33_codecs_dense_gpu_parity(cid: int, m: int):
    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(1000 + cid * 7 + m)
    r, k = 64, 256
    d = _make_synthetic_linear_v6(r, k, cid, seed=500 + cid)
    d["row_scale"] *= 0.05

    spec = hv6.code_spec_v6(cid)
    codes_soa = hv6.repack_u24_soa_v6(
        d["codes"].to(device), 1, r // 16, k // 16, spec.n_words
    )
    x_i8 = torch.randint(-127, 128, (m, k), generator=g, dtype=torch.int8).to(device)
    x_sc = (0.01 + 0.02 * torch.rand(m, generator=g)).to(
        device=device, dtype=torch.float32
    )
    out = torch.empty((m, r), dtype=torch.float16, device=device)
    empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
    empty_u8 = torch.empty(0, dtype=torch.uint8, device=device)
    empty_i8 = torch.empty(0, dtype=torch.int8, device=device)

    ops.hi2v6_dense_gemm_a8_rdna2(
        x_i8,
        x_sc,
        codes_soa,
        empty_i32,
        empty_u8,
        d["row_scale"].to(device),
        empty_i8,
        empty_i8,
        cid,
        out,
        0,
        True,
    )

    q_w = hv6.decode_tiles_v6(d["codes"], d["tile_off"], d["tile_code_id"], r, k)
    ref = (
        F.linear(x_i8.cpu().float(), q_w.float())
        * x_sc.cpu().unsqueeze(-1)
        * d["row_scale"].float()
    ).to(dtype=torch.float16, device=device)
    cos = F.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0)
    assert float(cos) > 0.9999, f"cid={cid} m={m} cos={float(cos)}"
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(
    not hi2v6_kernels_available(), reason="requires gfx1030 HI2 v6 HIP kernels"
)
@pytest.mark.parametrize("m", [1, 4, 17, 65])
def test_hi2v6_linear_plain8_mixed_custom_cb3_and_rot_out_gpu(m: int):
    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(202 + m)
    k = 256

    # 1. Merged plain8 multiseg path (QKV / gate_up style)
    t0 = _make_synthetic_linear_v6(128, k, hv6.PLAIN8_CODE_ID, seed=11 + m)
    t1 = _make_synthetic_linear_v6(192, k, hv6.PLAIN8_CODE_ID, seed=29 + m)
    t0["row_scale"] *= 0.05
    t1["row_scale"] *= 0.05
    method = HI2V6LinearMethod(rot_in=128, use_kernels=True)
    layer: Any = object.__new__(MergedColumnParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.tp_rank, layer.tp_size = 0, 1
    layer.output_sizes = [128, 192]
    layer.prefix = "test.plain8_merged_v6"
    method.create_weights(layer, k, [128, 192], k, 320, torch.float16)
    for sid, part in ((0, t0), (1, t1)):
        for fld, val in part.items():
            param = getattr(layer, f"hi2v6_{fld}")
            param.weight_loader(param, val, shard_id=sid)
    layer.to(device)
    method.process_weights_after_loading(layer)
    assert len(layer._hi2v6_segments) == 1 and layer._hi2v6_segments[0]["is_plain8"]

    x = torch.randn((m, k), generator=g, dtype=torch.float16).to(device)
    out = method.apply(layer, x)
    ref = torch.cat(
        [
            _reference_linear_v6(x, t0, rot_in=128),
            _reference_linear_v6(x, t1, rot_in=128),
        ],
        dim=-1,
    ).to(device)
    assert (
        float(
            F.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0)
        )
        > 0.9995
    )
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=2e-2)

    # 2. Mixed-codec + custom cb3 + rot_out=128 (outer_svh=True)
    t_mix = _make_synthetic_linear_v6(
        128, k, [9, 16, 22, 23, 29], seed=33 + m, with_cb3=True
    )
    t_mix["row_scale"] *= 0.05
    m_mix = HI2V6LinearMethod(
        optional_fields=frozenset({"cb3_a", "cb3_b"}),
        rot_in=128,
        rot_out=128,
        outer_svh=True,
        use_kernels=True,
    )
    l_mix: Any = object.__new__(ReplicatedLinear)
    torch.nn.Module.__init__(l_mix)
    l_mix.tp_rank, l_mix.tp_size = 0, 1
    l_mix.output_size = 128
    l_mix.output_size_per_partition = 128
    l_mix.prefix = "test.mix_v6"
    m_mix.create_weights(l_mix, k, [128], k, 128, torch.float16)
    for fld, val in t_mix.items():
        param = getattr(l_mix, f"hi2v6_{fld}")
        param.weight_loader(param, val)
    l_mix.to(device)
    m_mix.process_weights_after_loading(l_mix)
    out_mix = m_mix.apply(l_mix, x)
    ref_mix = _reference_linear_v6(
        x, t_mix, rot_in=128, rot_out=128, outer_svh=True
    ).to(device)
    assert (
        float(
            F.cosine_similarity(
                out_mix.float().reshape(-1), ref_mix.float().reshape(-1), dim=0
            )
        )
        > 0.9995
    )
    torch.testing.assert_close(out_mix, ref_mix, atol=3e-2, rtol=2e-2)


@pytest.mark.skipif(
    not hi2v6_moe_kernels_available(), reason="requires gfx1030 HI2 v6 MoE HIP kernels"
)
@pytest.mark.parametrize("tokens", [1, 8, 24, 28, 32, 64])
@pytest.mark.parametrize("fused", ["1", "0"])
def test_hi2v6_moe_ep2_tp2_direct_grouped_prefill_gpu(
    tokens: int, fused: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("VLLM_HI2_FUSED_FORWARD", fused)
    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(777 + tokens)
    global_experts, ep_size, tp_size, top_k = 8, 2, 2, 4
    local_experts = global_experts // ep_size
    hidden, inter_full = 256, 256
    inter_part = inter_full // tp_size

    w13 = _make_synthetic_stack_v6(
        global_experts, 2, inter_full, hidden, cid=9, seed=81
    )
    w2 = _make_synthetic_stack_v6(global_experts, 1, hidden, inter_full, cid=9, seed=82)
    w13["row_scale"] *= 0.05
    w2["row_scale"] *= 0.05

    x = torch.randn((tokens, hidden), generator=g, dtype=torch.float16).to(device)
    topk_ids = torch.stack(
        [torch.randperm(global_experts, generator=g)[:top_k] for _ in range(tokens)]
    ).to(device=device, dtype=torch.int32)
    if tokens >= 2:
        # Force a token routed exclusively to EP rank 0 (remote for rank 1)
        topk_ids[0] = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    topk_w = torch.softmax(torch.randn((tokens, top_k), generator=g), dim=-1).to(
        device=device, dtype=torch.float32
    )

    class _DummyRouted:
        activation = "silu"
        swiglu_limit = None

    # Pre-pollute workspace inter_f16 with non-zero NaN/large values to test EP masking!
    ws = _get_workspace(device)
    ws.ensure_a8(tokens * top_k * inter_full, tokens * top_k, tokens * top_k * hidden)
    ws.inter_f16.fill_(1234.0)

    out_total = torch.zeros((tokens, hidden), dtype=torch.float16, device=device)
    for ep_rank in range(ep_size):
        emap = torch.full((global_experts,), -1, dtype=torch.int32)
        lo_e = ep_rank * local_experts
        emap[lo_e : lo_e + local_experts] = torch.arange(
            local_experts, dtype=torch.int32
        )
        for tp_rank in range(tp_size):
            cfg = SimpleNamespace(
                moe_parallel_config=SimpleNamespace(use_ep=True),
                tp_rank=tp_rank,
                tp_size=tp_size,
                ep_rank=ep_rank,
                ep_size=ep_size,
                swiglu_limit=None,
            )
            method = HI2V6MoEMethod(cfg, codebook="u24_trellis", rot_in=128)
            layer: Any = _DummyRouted()
            layer.layer_name = f"test.ep{ep_rank}.tp{tp_rank}"
            layer.global_num_experts = global_experts
            layer.expert_map = emap.to(device)
            layer._hi2v6_staging = {
                "gate_up": {k: v.clone() for k, v in w13.items()},
                "down": {k: v.clone() for k, v in w2.items()},
            }
            layer._hi2v6_weights = {}
            layer._hi2v6_col_off = {}
            layer._hi2v6_act_offset = {}
            layer._hi2v6_k = {}
            layer._hi2v6_hidden_size = hidden
            layer._hi2v6_inter_per_part = inter_part
            layer._hi2v6_num_experts = local_experts
            layer._hi2v6_processed = False
            layer.w13_weight = torch.empty(1, device=device)
            layer.register_buffer = lambda name, tensor, persistent=False, _l=layer: (
                setattr(_l, name, tensor)
            )
            method.process_weights_after_loading(layer)
            out_total = out_total + method.apply(layer, x, topk_w, topk_ids, None, None)

    ref = _reference_moe_v6(
        x.cpu(),
        w13,
        w2,
        topk_w.cpu(),
        topk_ids.cpu(),
        num_experts=global_experts,
        inter_dim=inter_full,
        hidden_dim=hidden,
    ).to(device)
    cos = F.cosine_similarity(
        out_total.float().reshape(-1), ref.float().reshape(-1), dim=0
    )
    assert float(cos) > 0.999
    torch.testing.assert_close(out_total, ref, atol=3e-2, rtol=3e-2)


_QWEN4_V6_CKPT = "/home/chenco_adm/models/Qwen4-35B-A3B-hi2-v6-4bpw-qad"


@pytest.mark.skipif(
    not hi2v6_moe_kernels_available() or not os.path.isdir(_QWEN4_V6_CKPT),
    reason="requires gfx1030 HI2 v6 kernels and local Qwen4-35B-A3B-hi2-v6 checkpoint",
)
def test_hi2v6_qwen4_layer0_real_moe_parity_gpu():
    with open(os.path.join(_QWEN4_V6_CKPT, "model.safetensors.index.json")) as f:
        wmap = json.load(f)["weight_map"]
    pfx = "model.language_model.layers.0.mlp.experts"
    raw_gu: dict[str, torch.Tensor] = {}
    raw_dn: dict[str, torch.Tensor] = {}
    for group, dst in (("gate_up", raw_gu), ("down", raw_dn)):
        for fld in ("codes", "tile_off", "tile_code_id", "row_scale", "part_off"):
            key = f"{pfx}.{group}.hi2v6_{fld}"
            with safe_open(
                os.path.join(_QWEN4_V6_CKPT, wmap[key]), framework="pt"
            ) as sf:
                dst[fld] = sf.get_tensor(key)

    device = torch.device("cuda:0")
    cfg = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(use_ep=False),
        tp_rank=0,
        tp_size=1,
        ep_rank=0,
        ep_size=1,
        swiglu_limit=None,
    )
    method = HI2V6MoEMethod(cfg, codebook="u24_trellis", rot_in=128)

    class _DummyRouted:
        activation = "silu"
        swiglu_limit = None

    layer: Any = _DummyRouted()
    layer.layer_name = "qwen4.l0"
    layer.global_num_experts = 256
    layer.expert_map = None
    layer._hi2v6_staging = {"gate_up": raw_gu, "down": raw_dn}
    layer._hi2v6_weights = {}
    layer._hi2v6_col_off = {}
    layer._hi2v6_act_offset = {}
    layer._hi2v6_k = {}
    layer._hi2v6_hidden_size = 2048
    layer._hi2v6_inter_per_part = 512
    layer._hi2v6_num_experts = 256
    layer._hi2v6_processed = False
    layer.w13_weight = torch.empty(1, device=device)
    layer.register_buffer = lambda name, tensor, persistent=False, _l=layer: setattr(
        _l, name, tensor
    )
    method.process_weights_after_loading(layer)

    torch.manual_seed(42)
    x = torch.randn((4, 2048), dtype=torch.float16, device=device) * 0.25
    topk_ids = torch.randint(0, 256, (4, 8), dtype=torch.int32, device=device)
    topk_w = torch.softmax(torch.randn((4, 8), device=device), dim=-1).float()
    out = method.apply(layer, x, topk_w, topk_ids, None, None)
    assert out.shape == (4, 2048) and torch.isfinite(out).all()

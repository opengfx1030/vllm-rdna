# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Normative vector conformance & gfx1030 GPU parity tests for FITQ."""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.quantization import (
    QUANTIZATION_METHODS,
    get_quantization_config,
)
from vllm.model_executor.layers.quantization.fitq import FITQConfig
from vllm.model_executor.layers.quantization.fitq_moe import (
    FITQMoEMethod,
    fitq_kernels_available,
)
from vllm.model_executor.model_loader import _LOAD_FORMAT_TO_MODEL_LOADER
from vllm.model_executor.model_loader.fitq_reader import (
    CODE_NAME_TO_ID,
    CODE_WORDS,
    FORMAT_MAGIC,
    FitqReader,
)
from vllm.models.qwen4_exp.common.fitq_ple_embedding import (
    Qwen4ExpPLEFITQInt8RowEmbeddingMethod,
)

requires_fitq_gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() and fitq_kernels_available()),
    reason="requires gfx1030 GPU with compiled FITQ _rocm_C kernels",
)

# Normative 256-value vectors from Morrowmake FITQ FORMAT.md §6.8.
_VECTORS_256 = {
    "t2": {
        "words": [
            0x87985AA5,
            0x155B24A3,
            0x4820F4C4,
            0x81B3AC98,
            0x703A0788,
            0x29A8E24D,
            0x89CA4F1D,
            0xC5186E29,
            0xD37862A7,
            0x3AB14B11,
            0x69BF3DF8,
            0x4E0F25F8,
            0xFCBE64A0,
            0x3565EA15,
            0x8CC6CEC6,
            0xF6DAAD69,
        ],
        "q64": [
            18,
            167,
            117,
            147,
            24,
            207,
            108,
            84,
            92,
            96,
            125,
            129,
            82,
            183,
            223,
            66,
            54,
            76,
            73,
            41,
            142,
            204,
            104,
            135,
            168,
            135,
            16,
            89,
            222,
            27,
            166,
            134,
            120,
            120,
            85,
            160,
            32,
            40,
            111,
            57,
            120,
            105,
            44,
            59,
            184,
            162,
            184,
            105,
            174,
            0,
            65,
            115,
            102,
            133,
            77,
            121,
            176,
            99,
            91,
            170,
            56,
            9,
            66,
            40,
        ],
        "sum": 32953,
        "check": 0x0043D88E,
    },
    "t2p5": {
        "words": [
            0x87985AA5,
            0x155B24A3,
            0x4820F4C4,
            0x81B3AC98,
            0x703A0788,
            0x29A8E24D,
            0x89CA4F1D,
            0xC5186E29,
            0xD37862A7,
            0x3AB14B11,
            0x69BF3DF8,
            0x4E0F25F8,
            0xFCBE64A0,
            0x3565EA15,
            0x8CC6CEC6,
            0xF6DAAD69,
            0xCD8C4692,
            0xEE9AA39D,
            0xE7C283C9,
            0x40C4FA94,
        ],
        "q64": [
            148,
            86,
            115,
            106,
            90,
            81,
            219,
            165,
            106,
            71,
            83,
            228,
            130,
            106,
            159,
            126,
            120,
            112,
            72,
            65,
            108,
            16,
            148,
            83,
            84,
            174,
            128,
            106,
            32,
            195,
            98,
            79,
            170,
            143,
            121,
            73,
            72,
            104,
            148,
            220,
            112,
            229,
            148,
            222,
            128,
            116,
            104,
            124,
            206,
            62,
            121,
            104,
            54,
            80,
            63,
            122,
            66,
            0,
            246,
            183,
            104,
            105,
            100,
            44,
        ],
        "sum": 31815,
        "check": 0x003F11F1,
    },
    "t3": {
        "words": [
            0x87985AA5,
            0x155B24A3,
            0x4820F4C4,
            0x81B3AC98,
            0x703A0788,
            0x29A8E24D,
            0x89CA4F1D,
            0xC5186E29,
            0xD37862A7,
            0x3AB14B11,
            0x69BF3DF8,
            0x4E0F25F8,
            0xFCBE64A0,
            0x3565EA15,
            0x8CC6CEC6,
            0xF6DAAD69,
            0xCD8C4692,
            0xEE9AA39D,
            0xE7C283C9,
            0x40C4FA94,
            0x2D54BEBF,
            0xEAE37C3E,
            0x29FB2F0C,
            0xCF4BA921,
        ],
        "q64": [
            246,
            172,
            230,
            149,
            124,
            140,
            148,
            104,
            18,
            62,
            26,
            238,
            182,
            120,
            57,
            90,
            204,
            109,
            185,
            117,
            72,
            174,
            144,
            199,
            214,
            54,
            122,
            117,
            184,
            162,
            184,
            105,
            162,
            150,
            128,
            88,
            112,
            183,
            35,
            139,
            206,
            122,
            24,
            166,
            84,
            183,
            206,
            126,
            72,
            211,
            110,
            115,
            58,
            118,
            135,
            102,
            148,
            156,
            155,
            117,
            90,
            60,
            165,
            180,
        ],
        "sum": 33981,
        "check": 0x0040FF36,
    },
    "t3p5": {
        "words": [
            0x87985AA5,
            0x155B24A3,
            0x4820F4C4,
            0x81B3AC98,
            0x703A0788,
            0x29A8E24D,
            0x89CA4F1D,
            0xC5186E29,
            0xD37862A7,
            0x3AB14B11,
            0x69BF3DF8,
            0x4E0F25F8,
            0xFCBE64A0,
            0x3565EA15,
            0x8CC6CEC6,
            0xF6DAAD69,
            0xCD8C4692,
            0xEE9AA39D,
            0xE7C283C9,
            0x40C4FA94,
            0x2D54BEBF,
            0xEAE37C3E,
            0x29FB2F0C,
            0xCF4BA921,
            0xF79556D6,
            0xF4B8B651,
            0xAC2E0A68,
            0xC104A7F9,
        ],
        "q64": [
            6,
            14,
            24,
            21,
            13,
            13,
            39,
            31,
            21,
            26,
            26,
            18,
            26,
            27,
            29,
            20,
            19,
            25,
            33,
            13,
            21,
            31,
            15,
            29,
            20,
            23,
            26,
            20,
            8,
            20,
            21,
            25,
            29,
            17,
            21,
            28,
            26,
            39,
            20,
            27,
            21,
            17,
            13,
            9,
            33,
            21,
            13,
            19,
            21,
            17,
            24,
            20,
            24,
            31,
            24,
            27,
            16,
            15,
            25,
            27,
            28,
            22,
            22,
            16,
        ],
        "sum": 5395,
        "check": 0x000A6906,
    },
    "t4": {
        "words": [
            0x87985AA5,
            0x155B24A3,
            0x4820F4C4,
            0x81B3AC98,
            0x703A0788,
            0x29A8E24D,
            0x89CA4F1D,
            0xC5186E29,
            0xD37862A7,
            0x3AB14B11,
            0x69BF3DF8,
            0x4E0F25F8,
            0xFCBE64A0,
            0x3565EA15,
            0x8CC6CEC6,
            0xF6DAAD69,
            0xCD8C4692,
            0xEE9AA39D,
            0xE7C283C9,
            0x40C4FA94,
            0x2D54BEBF,
            0xEAE37C3E,
            0x29FB2F0C,
            0xCF4BA921,
            0xF79556D6,
            0xF4B8B651,
            0xAC2E0A68,
            0xC104A7F9,
            0xEA8E0D84,
            0x4CED9B7B,
            0x0FD213FA,
            0xF803D0AC,
        ],
        "q64": [
            32,
            31,
            20,
            36,
            16,
            31,
            45,
            43,
            21,
            28,
            22,
            14,
            34,
            26,
            31,
            39,
            36,
            29,
            31,
            33,
            37,
            17,
            30,
            40,
            17,
            39,
            31,
            23,
            26,
            39,
            26,
            25,
            25,
            39,
            42,
            34,
            14,
            12,
            24,
            22,
            22,
            26,
            25,
            23,
            48,
            36,
            36,
            47,
            17,
            25,
            20,
            27,
            18,
            30,
            11,
            20,
            31,
            52,
            29,
            33,
            36,
            39,
            31,
            13,
        ],
        "sum": 7444,
        "check": 0x000E8E63,
    },
    "t5": {
        "words": [
            0x87985AA5,
            0x155B24A3,
            0x4820F4C4,
            0x81B3AC98,
            0x703A0788,
            0x29A8E24D,
            0x89CA4F1D,
            0xC5186E29,
            0xD37862A7,
            0x3AB14B11,
            0x69BF3DF8,
            0x4E0F25F8,
            0xFCBE64A0,
            0x3565EA15,
            0x8CC6CEC6,
            0xF6DAAD69,
            0xCD8C4692,
            0xEE9AA39D,
            0xE7C283C9,
            0x40C4FA94,
            0x2D54BEBF,
            0xEAE37C3E,
            0x29FB2F0C,
            0xCF4BA921,
            0xF79556D6,
            0xF4B8B651,
            0xAC2E0A68,
            0xC104A7F9,
            0xEA8E0D84,
            0x4CED9B7B,
            0x0FD213FA,
            0xF803D0AC,
            0xC0D42547,
            0xCBE00859,
            0x9782E8AC,
            0x9876B107,
            0x8498B3AC,
            0xCF42219A,
            0xE555A062,
            0x7A60D10E,
        ],
        "q64": [
            110,
            134,
            108,
            163,
            78,
            108,
            139,
            131,
            103,
            133,
            102,
            98,
            125,
            116,
            113,
            143,
            135,
            89,
            106,
            149,
            107,
            68,
            88,
            140,
            66,
            131,
            122,
            109,
            121,
            159,
            121,
            101,
            112,
            122,
            164,
            88,
            38,
            97,
            96,
            72,
            137,
            146,
            128,
            95,
            193,
            161,
            110,
            175,
            110,
            96,
            101,
            122,
            105,
            137,
            56,
            115,
            122,
            181,
            165,
            139,
            119,
            129,
            118,
            78,
        ],
        "sum": 29464,
        "check": 0x00395CEA,
    },
    "t6": {
        "words": [
            0x87985AA5,
            0x155B24A3,
            0x4820F4C4,
            0x81B3AC98,
            0x703A0788,
            0x29A8E24D,
            0x89CA4F1D,
            0xC5186E29,
            0xD37862A7,
            0x3AB14B11,
            0x69BF3DF8,
            0x4E0F25F8,
            0xFCBE64A0,
            0x3565EA15,
            0x8CC6CEC6,
            0xF6DAAD69,
            0xCD8C4692,
            0xEE9AA39D,
            0xE7C283C9,
            0x40C4FA94,
            0x2D54BEBF,
            0xEAE37C3E,
            0x29FB2F0C,
            0xCF4BA921,
            0xF79556D6,
            0xF4B8B651,
            0xAC2E0A68,
            0xC104A7F9,
            0xEA8E0D84,
            0x4CED9B7B,
            0x0FD213FA,
            0xF803D0AC,
            0xC0D42547,
            0xCBE00859,
            0x9782E8AC,
            0x9876B107,
            0x8498B3AC,
            0xCF42219A,
            0xE555A062,
            0x7A60D10E,
            0x686504EE,
            0xD7ECB2D2,
            0x776C9329,
            0x4431F40D,
            0x2CBD43F5,
            0x1CB79314,
            0x3479EBBE,
            0x28CBC819,
        ],
        "q64": [
            102,
            110,
            116,
            167,
            91,
            120,
            156,
            160,
            107,
            121,
            118,
            98,
            131,
            118,
            119,
            150,
            155,
            77,
            98,
            121,
            136,
            92,
            124,
            154,
            64,
            154,
            120,
            60,
            99,
            169,
            108,
            64,
            129,
            150,
            148,
            127,
            57,
            81,
            111,
            78,
            130,
            140,
            109,
            90,
            153,
            133,
            138,
            182,
            104,
            113,
            113,
            135,
            56,
            94,
            73,
            86,
            111,
            187,
            149,
            177,
            118,
            138,
            88,
            72,
        ],
        "sum": 29236,
        "check": 0x0038D490,
    },
}


def _np_fwht(x: np.ndarray, b: int) -> np.ndarray:
    m, n = x.shape
    y = x.reshape(m, n // b, b)
    h = 1
    while h < b:
        y = y.reshape(m, n // b, b // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = np.stack((a + c, a - c), axis=3)
        h *= 2
    return y.reshape(m, n) / math.sqrt(b)


def _pack_sign_bits_np(bits_01: np.ndarray) -> torch.Tensor:
    n = bits_01.size
    nw = (n + 31) // 32
    words = np.zeros(nw, dtype=np.uint32)
    for i in range(n):
        if bits_01[i]:
            words[i >> 5] |= np.uint32(1 << (i & 31))
    return torch.from_numpy(words.view(np.int32).copy())


def test_fitq_registrations():
    assert "fitq" in QUANTIZATION_METHODS
    assert get_quantization_config("fitq") is FITQConfig
    assert "fitq" in _LOAD_FORMAT_TO_MODEL_LOADER


@requires_fitq_gpu
@pytest.mark.parametrize("code_name", list(_VECTORS_256.keys()))
def test_fitq_decode_tiles_normative_vectors(code_name: str):
    vec = _VECTORS_256[code_name]
    cid = CODE_NAME_TO_ID[code_name]
    w_arr = np.array(vec["words"], dtype=np.uint32).view(np.int32)
    # Test multi-tile launch (7 tiles > 4 tiles/CTA)
    tiles = torch.from_numpy(w_arr).unsqueeze(0).repeat(7, 1).cuda()
    out_u8 = torch.empty((7, 16, 16), dtype=torch.uint8, device="cuda")
    ops.fitq_decode_tiles_rdna2(tiles, cid, out_u8)
    out_cpu = out_u8.cpu().numpy()
    for t_idx in range(7):
        flat = out_cpu[t_idx].reshape(256).astype(np.int64)
        assert flat[:64].tolist() == vec["q64"]
        assert int(flat.sum()) == vec["sum"]
        chk = int((np.arange(1, 257, dtype=np.int64) * flat).sum()) & 0xFFFFFFFF
        assert chk == vec["check"]


@requires_fitq_gpu
@pytest.mark.parametrize(
    "rows,cols,rot_in,rot_out",
    [
        (64, 256, 64, 1),
        (128, 640, 128, 128),
        (128, 2560, 512, 128),
        (128, 2048, 2048, 64),
        (96, 512, 512, 1),
    ],
)
def test_fitq_unrotate_plain8_parity(rows: int, cols: int, rot_in: int, rot_out: int):
    rng = np.random.default_rng(42 + rows + cols)
    u8 = rng.integers(0, 256, size=(rows, cols), dtype=np.uint8)
    s_row = (rng.uniform(0.01, 0.05, size=(rows,))).astype(np.float16)
    sig_in_b = rng.integers(0, 2, size=(cols,), dtype=np.uint8)
    sig_out_b = rng.integers(0, 2, size=(rows,), dtype=np.uint8)

    ref = (u8.astype(np.float64) - 128.0) * s_row.astype(np.float64)[:, None]
    if rot_in > 1:
        ref = _np_fwht(ref, rot_in) * np.where(sig_in_b, -1.0, 1.0)[None, :]
    if rot_out > 1:
        ref = np.ascontiguousarray(_np_fwht(np.ascontiguousarray(ref.T), rot_out).T)
        ref *= np.where(sig_out_b, -1.0, 1.0)[:, None]
    ref_f16 = torch.from_numpy(ref.astype(np.float32)).to(torch.float16)

    u8_d = torch.from_numpy(u8).cuda()
    sr_d = torch.from_numpy(s_row).cuda()
    sin_d = (
        _pack_sign_bits_np(sig_in_b).cuda()
        if rot_in > 1
        else torch.empty(0, dtype=torch.int32, device="cuda")
    )
    sout_d = (
        _pack_sign_bits_np(sig_out_b).cuda()
        if rot_out > 1
        else torch.empty(0, dtype=torch.int32, device="cuda")
    )
    out_d = torch.empty((rows, cols), dtype=torch.float16, device="cuda")
    ops.fitq_unrotate_plain8_rdna2(u8_d, sr_d, sin_d, rot_in, sout_d, rot_out, out_d)
    torch.testing.assert_close(out_d.cpu(), ref_f16, atol=4e-3, rtol=2e-3)


@requires_fitq_gpu
@pytest.mark.parametrize("rot_in", [1, 128, 512, 2048])
def test_fitq_moe_transform_i8_parity(rot_in: int):
    rng = np.random.default_rng(100 + rot_in)
    T, K = 5, 2048 if rot_in == 2048 else 2560
    x = torch.from_numpy(rng.normal(0.0, 0.5, size=(T, K)).astype(np.float16)).cuda()
    sig_b = rng.integers(0, 2, size=(K,), dtype=np.uint8)
    sin_d = (
        _pack_sign_bits_np(sig_b).cuda()
        if rot_in > 1
        else torch.empty(0, dtype=torch.int32, device="cuda")
    )

    out_i8 = torch.empty((T, K), dtype=torch.int8, device="cuda")
    out_sc = torch.empty((T,), dtype=torch.float32, device="cuda")
    out_sum = torch.empty((T,), dtype=torch.int32, device="cuda")
    ops.fitq_moe_transform_i8_rdna2(x, sin_d, rot_in, out_i8, out_sc, out_sum)

    x_np = x.cpu().numpy().astype(np.float64)
    if rot_in > 1:
        x_np = _np_fwht(x_np * np.where(sig_b, -1.0, 1.0)[None, :], rot_in)
    amax = np.maximum(np.abs(x_np).max(axis=1), 1e-8)
    assert np.allclose(out_sc.cpu().numpy(), amax / 127.0, rtol=1e-4, atol=1e-5)
    assert torch.equal(out_sum.cpu(), out_i8.cpu().to(torch.int32).sum(dim=1))


@requires_fitq_gpu
@pytest.mark.parametrize(
    "w13_rot_out,w2_rot_in,inter", [(128, 128, 640), (64, 512, 512)]
)
def test_fitq_moe_swiglu_transform_i8_parity(
    w13_rot_out: int, w2_rot_in: int, inter: int
):
    rng = np.random.default_rng(77 + w13_rot_out + w2_rot_in)
    P, E = 6, 3
    gu = torch.from_numpy(
        rng.normal(0.0, 0.4, size=(P, 2 * inter)).astype(np.float16)
    ).cuda()
    eids = torch.tensor([0, -1, 2, 1, -1, 0], dtype=torch.int32, device="cuda")
    osig = torch.stack(
        [_pack_sign_bits_np(rng.integers(0, 2, size=2 * inter)) for _ in range(E)]
    ).cuda()
    isig = torch.stack(
        [_pack_sign_bits_np(rng.integers(0, 2, size=inter)) for _ in range(E)]
    ).cuda()

    out_i8 = torch.empty((P, inter), dtype=torch.int8, device="cuda")
    out_sc = torch.empty((P,), dtype=torch.float32, device="cuda")
    out_sum = torch.empty((P,), dtype=torch.int32, device="cuda")
    ops.fitq_moe_swiglu_transform_i8_rdna2(
        gu, eids, osig, w13_rot_out, isig, w2_rot_in, out_i8, out_sc, out_sum
    )

    assert out_sc[1].item() == 0.0 and out_sum[1].item() == 0
    assert out_sc[4].item() == 0.0 and out_sum[4].item() == 0
    for p_idx in (0, 2, 3, 5):
        assert out_sc[p_idx].item() > 0.0
        assert int(out_sum[p_idx].item()) == int(
            out_i8[p_idx].cpu().to(torch.int32).sum().item()
        )


class _DummyRoutedLayer(torch.nn.Module):
    def __init__(
        self,
        hidden: int,
        inter: int,
        global_e: int,
        local_e: int,
        expert_map: torch.Tensor | None,
    ):
        super().__init__()
        self.layer_name = "dummy_fitq_moe"
        self.activation = "silu"
        self.global_num_experts = global_e
        self._fitq_local_experts = local_e
        self._fitq_hidden_size = hidden
        self._fitq_inter_per_part = inter
        self.expert_map = expert_map
        self._fitq_weights: dict[str, dict] = {}
        self._fitq_processed = True


@requires_fitq_gpu
@pytest.mark.parametrize(
    "use_ep,tokens", [(False, 1), (False, 4), (False, 24), (True, 2), (True, 20)]
)
def test_fitq_moe_end_to_end_ep1_and_ep4(use_ep: bool, tokens: int):
    rng = np.random.default_rng(2026 + tokens + int(use_ep))
    hidden, inter, top_k = 2560, 640, 4
    global_e = 16
    if use_ep:
        local_e = 4
        emap_np = np.full((global_e,), -1, dtype=np.int32)
        # Assign global experts 4..7 to this EP rank
        emap_np[4:8] = np.arange(local_e, dtype=np.int32)
        expert_map = torch.from_numpy(emap_np).cuda()
    else:
        local_e = 6
        global_e = 6
        expert_map = None

    moe_cfg = FusedMoEConfig(
        num_experts=global_e,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=inter,
        num_local_experts=local_e,
        num_logical_experts=global_e,
        activation=MoEActivation.SILU,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.float16,
    )
    method = FITQMoEMethod(moe_cfg)
    layer = _DummyRoutedLayer(hidden, inter, global_e, local_e, expert_map)

    codes_pool = ["t3", "t3p5", "t4", "t5", "t6"]

    def _build_stage(
        rows: int, cols: int, rot_in: int, rot_out: int, shared_in: bool
    ) -> dict:
        chunks, offs, codes, effs, osigs, isigs = [], [], [], [], [], []
        cur = 0
        shared_sin = _pack_sign_bits_np(rng.integers(0, 2, size=cols))
        for le in range(local_e):
            cname = codes_pool[(le + rows) % len(codes_pool)]
            cid = CODE_NAME_TO_ID[cname]
            nw = CODE_WORDS[cid]
            nt = (rows // 16) * (cols // 16)
            words = rng.integers(0, 1 << 31, size=(nt * nw,), dtype=np.int32)
            chunks.append(torch.from_numpy(words))
            offs.append(cur)
            cur += nt * nw
            codes.append(cid)
            effs.append(
                torch.from_numpy(
                    rng.uniform(0.002, 0.006, size=(rows,)).astype(np.float32)
                )
            )
            osigs.append(_pack_sign_bits_np(rng.integers(0, 2, size=rows)))
            if not shared_in:
                isigs.append(_pack_sign_bits_np(rng.integers(0, 2, size=cols)))
        return {
            "streams": torch.cat(chunks).cuda(),
            "expert_off": torch.tensor(offs, dtype=torch.int64, device="cuda"),
            "expert_code": torch.tensor(codes, dtype=torch.int32, device="cuda"),
            "eff_scale": torch.stack(effs).cuda(),
            "out_signs": torch.stack(osigs).cuda(),
            "sign_in": (shared_sin.cuda() if shared_in else torch.stack(isigs).cuda()),
            "rot_in": rot_in,
            "rot_out": rot_out,
            "n": rows,
            "k": cols,
        }

    layer._fitq_weights["w13"] = _build_stage(
        2 * inter, hidden, 512, 128, shared_in=True
    )
    layer._fitq_weights["w2"] = _build_stage(hidden, inter, 128, 128, shared_in=False)

    x = torch.from_numpy(
        rng.normal(0.0, 0.4, size=(tokens, hidden)).astype(np.float16)
    ).cuda()
    if use_ep:
        ids_np = np.zeros((tokens, top_k), dtype=np.int64)
        for t in range(tokens):
            ids_np[t] = rng.choice(global_e, size=top_k, replace=False)
        topk_ids = torch.from_numpy(ids_np).cuda()
    else:
        topk_ids = torch.stack(
            [torch.randperm(global_e, device="cuda")[:top_k] for _ in range(tokens)]
        )
    topk_weights = torch.softmax(
        torch.randn(tokens, top_k, device="cuda"), dim=-1
    ).float()

    out_gpu = method.apply(layer, x, topk_weights, topk_ids, None, None)
    old = os.environ.get("VLLM_FITQ_REF")
    os.environ["VLLM_FITQ_REF"] = "1"
    try:
        out_ref = method.apply(layer, x, topk_weights, topk_ids, None, None)
    finally:
        if old is None:
            os.environ.pop("VLLM_FITQ_REF", None)
        else:
            os.environ["VLLM_FITQ_REF"] = old

    cos = F.cosine_similarity(
        out_gpu.float().flatten(), out_ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.9999


@requires_fitq_gpu
def test_fitq_reader_and_ple_int8row_lookup(tmp_path: Path):
    # Build minimal synthetic .fitq with 2 int8row shards totaling 64 rows, width=160
    width = 160
    rng = np.random.default_rng(999)
    u8_0 = rng.integers(0, 256, size=(32, width), dtype=np.uint8)
    sc_0 = rng.uniform(0.01, 0.04, size=(32,)).astype(np.float16)
    u8_1 = rng.integers(0, 256, size=(32, width), dtype=np.uint8)
    sc_1 = rng.uniform(0.01, 0.04, size=(32,)).astype(np.float16)

    payload = bytearray()

    def _add(b: bytes) -> tuple[int, int]:
        while len(payload) % 64:
            payload.append(0)
        off = len(payload)
        payload.extend(b)
        return off, len(b)

    k0 = (
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    )
    k1 = (
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"
    )
    s0_part = list(_add(sc_0.tobytes()))
    u0_part = list(_add(u8_0.tobytes()))
    s1_part = list(_add(sc_1.tobytes()))
    u1_part = list(_add(u8_1.tobytes()))
    tensors = {
        k0: {
            "kind": "int8row",
            "layer": 1,
            "role": "table",
            "shape": [32, width],
            "parts": {
                "scale": s0_part,
                "u8": u0_part,
            },
        },
        k1: {
            "kind": "int8row",
            "layer": 1,
            "role": "table",
            "shape": [32, width],
            "parts": {
                "scale": s1_part,
                "u8": u1_part,
            },
        },
    }
    hbytes = json.dumps(
        {"format": "FITQ", "version": 1, "meta": {}, "tensors": tensors}
    ).encode("utf-8")
    pad0 = (-(16 + len(hbytes))) % 64
    fpath = tmp_path / "test_ple.fitq"
    with open(fpath, "wb") as f:
        f.write(FORMAT_MAGIC)
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        f.write(b"\x00" * pad0)
        f.write(payload)

    with FitqReader(fpath) as r:
        assert len(r.tensors) == 2
        d0 = r.decode_int8row_chunk(k0, 0, 32, torch.float16)
        assert d0.shape == (32, width)

    payload_desc = {
        "path": str(fpath),
        "rows": 64,
        "width": width,
        "shards": [
            {
                "start": 0,
                "rows": 32,
                "width": width,
                "scale_off": 16 + len(hbytes) + pad0 + s0_part[0],
                "u8_off": 16 + len(hbytes) + pad0 + u0_part[0],
            },
            {
                "start": 32,
                "rows": 32,
                "width": width,
                "scale_off": 16 + len(hbytes) + pad0 + s1_part[0],
                "u8_off": 16 + len(hbytes) + pad0 + u1_part[0],
            },
        ],
    }
    ple_method = Qwen4ExpPLEFITQInt8RowEmbeddingMethod(payload_desc)
    dummy_layer = SimpleNamespace(
        params_dtype=torch.float16,
        shard_indices=SimpleNamespace(org_vocab_start_index=16, org_vocab_end_index=48),
        allocate_embedding_weight=lambda n, c, dt: torch.empty(
            (n, c), dtype=dt, pin_memory=True
        ),
    )
    dummy_layer.register_parameter = lambda k, v: setattr(dummy_layer, k, v)
    ple_method.create_weights(dummy_layer, width, [32], width, 64, torch.float16)
    ple_method.process_weights_after_loading(dummy_layer)

    ids = torch.tensor([16, 31, 32, 47, 5], dtype=torch.int64, device="cuda")
    dummy_layer._uva_weight = dummy_layer.weight.data.cuda()
    dummy_layer._uva_scale = dummy_layer.weight_scale.data.cuda()
    out = torch.empty((5, width), dtype=torch.float16, device="cuda")
    ple_method.lookup_from_pinned(dummy_layer, ids, out)

    full_u8 = np.concatenate([u8_0, u8_1], axis=0).astype(np.float32)
    full_sc = np.concatenate([sc_0, sc_1], axis=0).astype(np.float32)[:, None]
    exp = ((full_u8 - 128.0) * full_sc)[np.array([16, 31, 32, 47, 0])]
    exp[4] = 0.0
    assert (out.cpu().float() - torch.from_numpy(exp)).abs().max().item() <= 2e-2


@requires_fitq_gpu
def test_fitq_map_eids_and_splitk_decode_exact_and_prefill_tail():
    rng = np.random.default_rng(777)
    emap_np = np.array([-1, 0, -1, 1, 2, -1, 3, -1], dtype=np.int32)
    emap = torch.from_numpy(emap_np).cuda()
    raw_ids = np.array([-1, 0, 1, 3, 4, 6, 7, 8, 2, 5], dtype=np.int64)
    exp = np.array([-1, -1, 0, 1, 2, 3, -1, -1, -1, -1], dtype=np.int32)
    for dt in (torch.int32, torch.int64):
        ids_t = torch.from_numpy(raw_ids).to(dt).cuda()
        out_le = torch.full((len(raw_ids),), 99, dtype=torch.int32, device="cuda")
        ops.fitq_map_eids_rdna2(ids_t, emap, out_le)
        assert torch.equal(out_le.cpu(), torch.from_numpy(exp))

    # Split-K=4 direct-pair decode matches moe_align gemm_a8(bm=1) across
    # all 7 codes; K=192 also verifies non-128-multiple prefill K tail.
    tokens, top_k, n_rows, k_cols = 3, 4, 128, 192
    local_e = 7
    chunks, offs, codes, effs = [], [], [], []
    cur = 0
    for le in range(local_e):
        nw = CODE_WORDS[le]
        nt = (n_rows // 16) * (k_cols // 16)
        words = rng.integers(0, 1 << 31, size=(nt * nw,), dtype=np.int32)
        chunks.append(torch.from_numpy(words))
        offs.append(cur)
        cur += nt * nw
        codes.append(le)
        effs.append(
            torch.from_numpy(
                rng.uniform(0.002, 0.006, size=(n_rows,)).astype(np.float32)
            )
        )
    w = {
        "streams": torch.cat(chunks).cuda(),
        "expert_off": torch.tensor(offs, dtype=torch.int64, device="cuda"),
        "expert_code": torch.tensor(codes, dtype=torch.int32, device="cuda"),
        "eff_scale": torch.stack(effs).cuda(),
    }
    x_i8 = torch.from_numpy(
        rng.integers(-64, 64, size=(tokens, k_cols), dtype=np.int8)
    ).cuda()
    x_sc = torch.from_numpy(
        rng.uniform(0.01, 0.05, size=(tokens,)).astype(np.float32)
    ).cuda()
    x_sum = x_i8.sum(dim=1, dtype=torch.int32).contiguous()
    pairs = tokens * top_k
    local_eids = torch.tensor(
        [0, -1, 1, 2, 3, 4, -1, 5, 6, 0, 2, -1], dtype=torch.int32, device="cuda"
    )
    out_splitk = torch.empty((pairs, n_rows), dtype=torch.float16, device="cuda")
    ops.fitq_moe_decode_splitk_a8_rdna2(
        x_i8, x_sc, x_sum, top_k, local_eids, w, n_rows, k_cols, out_splitk
    )

    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    sorted_ids, expert_ids, ntpp = moe_align_block_size(
        local_eids.view(pairs, 1),
        1,
        local_e,
        pad_sorted_ids=True,
        ignore_invalid_experts=True,
    )
    out_bm1 = torch.zeros_like(out_splitk)
    ops.fitq_moe_gemm_a8_rdna2(
        x_i8,
        x_sc,
        x_sum,
        top_k,
        sorted_ids,
        expert_ids,
        ntpp,
        w,
        1,
        n_rows,
        k_cols,
        out_bm1,
    )
    assert torch.equal(out_splitk, out_bm1)

    s8, e8, n8 = moe_align_block_size(
        local_eids.view(pairs, 1),
        8,
        local_e,
        pad_sorted_ids=True,
        ignore_invalid_experts=True,
    )
    cta = ops.moe_prefill_cta_rdna2(e8, n8, local_e, 8)
    out_prefill = torch.zeros_like(out_splitk)
    ops.fitq_moe_prefill_a8_rdna2(
        x_i8, x_sc, x_sum, top_k, s8, cta, w, n_rows, k_cols, out_prefill
    )
    assert torch.equal(out_prefill, out_bm1)


@requires_fitq_gpu
@pytest.mark.parametrize("splitk_max,prefill_min", [(999, 999), (0, 999), (0, 1)])
def test_fitq_moe_dispatch_paths_parity(splitk_max: int, prefill_min: int):
    rng = np.random.default_rng(991)
    hidden, inter, top_k, local_e, tokens = 512, 256, 4, 4, 20
    emap = torch.arange(local_e, dtype=torch.int32, device="cuda")
    moe_cfg = FusedMoEConfig(
        num_experts=local_e,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=inter,
        num_local_experts=local_e,
        num_logical_experts=local_e,
        activation=MoEActivation.SILU,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.float16,
    )
    method = FITQMoEMethod(moe_cfg)
    method.splitk_max_tokens = splitk_max
    method.prefill_min_tokens = prefill_min

    class _L(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_name = "dispatch_test"
            self.global_num_experts = local_e
            self.expert_map = emap
            self.activation = "silu"
            self._fitq_hidden_size = hidden
            self._fitq_inter_per_part = inter
            self._fitq_local_experts = local_e
            self._fitq_weights: dict[str, dict[str, Any]] = {}
            self._fitq_processed = True

    layer = _L()

    def _mk(rows: int, cols: int, shared_in: bool) -> dict[str, Any]:
        offs, chunks, codes, effs, osigs = [], [], [], [], []
        cur = 0
        for le in range(local_e):
            cid = le + 2  # t3..t5
            nw = CODE_WORDS[cid]
            nt = (rows // 16) * (cols // 16)
            chunks.append(
                torch.from_numpy(
                    rng.integers(0, 1 << 31, size=(nt * nw,), dtype=np.int32)
                )
            )
            offs.append(cur)
            cur += nt * nw
            codes.append(cid)
            effs.append(
                torch.from_numpy(
                    rng.uniform(0.002, 0.006, size=(rows,)).astype(np.float32)
                )
            )
            b = rng.integers(0, 2, size=rows, dtype=np.uint8)
            osigs.append(
                torch.from_numpy(np.packbits(b, bitorder="little").view(np.int32))
            )
        sb_in = rng.integers(0, 2, size=cols, dtype=np.uint8)
        sin_t = torch.from_numpy(np.packbits(sb_in, bitorder="little").view(np.int32))
        return {
            "streams": torch.cat(chunks).cuda(),
            "expert_off": torch.tensor(offs, dtype=torch.int64, device="cuda"),
            "expert_code": torch.tensor(codes, dtype=torch.int32, device="cuda"),
            "eff_scale": torch.stack(effs).cuda(),
            "out_signs": torch.stack(osigs).cuda(),
            "sign_in": (
                sin_t.cuda()
                if shared_in
                else sin_t.unsqueeze(0).expand(local_e, -1).contiguous().cuda()
            ),
            "rot_in": 128,
            "rot_out": 128,
            "n": rows,
            "k": cols,
        }

    layer._fitq_weights["w13"] = _mk(2 * inter, hidden, shared_in=True)
    layer._fitq_weights["w2"] = _mk(hidden, inter, shared_in=False)
    x = torch.from_numpy(
        rng.normal(0.0, 0.4, size=(tokens, hidden)).astype(np.float16)
    ).cuda()
    ids = torch.stack(
        [torch.randperm(local_e, device="cuda")[:top_k] for _ in range(tokens)]
    )
    w = torch.softmax(torch.randn(tokens, top_k, device="cuda"), dim=-1).float()
    out = method.apply(layer, x, w, ids, None, None)
    os.environ["VLLM_FITQ_REF"] = "1"
    try:
        ref = method.apply(layer, x, w, ids, None, None)
    finally:
        os.environ.pop("VLLM_FITQ_REF", None)
    cos = F.cosine_similarity(
        out.float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    assert cos >= 0.9999


def _write_synthetic_fitq(
    fpath: Path,
    *,
    meta: dict[str, Any],
    tensors: dict[str, dict[str, Any]],
    payload: bytes,
) -> None:
    hbytes = json.dumps(
        {"format": "FITQ", "version": 1, "meta": meta, "tensors": tensors}
    ).encode("utf-8")
    pad0 = (-(16 + len(hbytes))) % 64
    with open(fpath, "wb") as f:
        f.write(FORMAT_MAGIC)
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        f.write(b"\x00" * pad0)
        f.write(payload)


def _add_fitq_payload_chunk(payload: bytearray, data: bytes) -> list[int]:
    while len(payload) % 64:
        payload.append(0)
    off = len(payload)
    payload.extend(data)
    return [off, len(data)]


@requires_fitq_gpu
@pytest.mark.parametrize("rot_in", [512, 4096])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
def test_fitq_decode_packed_dense(tmp_path: Path, rot_in: int, out_dtype: torch.dtype):
    from vllm.model_executor.model_loader.fitq_loader import _decode_packed
    from vllm.model_executor.model_loader.fitq_reader import CODE_CENTRE_256

    rng = np.random.default_rng(700 + rot_in)
    rows, cols = 64, rot_in
    cid = CODE_NAME_TO_ID["t6"]
    nw = CODE_WORDS[cid]
    nt = (rows // 16) * (cols // 16)
    streams_u32 = rng.integers(0, 1 << 31, size=(nt, nw), dtype=np.uint32)
    srow_f16 = rng.uniform(0.01, 0.05, size=(rows,)).astype(np.float16)
    unit = 0.036778420209884644
    centre = CODE_CENTRE_256[cid] / 256.0
    sig_in_bits = rng.integers(0, 2, size=cols, dtype=np.uint8)
    sig_in_u32 = np.packbits(sig_in_bits, bitorder="little").view(np.uint32)

    payload = bytearray()
    tensors = {
        "DRAFT.in.fc": {
            "kind": "signs",
            "parts": {"bits": _add_fitq_payload_chunk(payload, sig_in_u32.tobytes())},
        },
        "fc.weight": {
            "kind": "packed",
            "code": "t6",
            "shape": [rows, cols],
            "rot_in": rot_in,
            "rot_out": 1,
            "centre": centre,
            "unit": unit,
            "sign_in": "DRAFT.in.fc",
            "parts": {
                "streams": _add_fitq_payload_chunk(payload, streams_u32.tobytes()),
                "s_row": _add_fitq_payload_chunk(payload, srow_f16.tobytes()),
            },
        },
    }
    fpath = tmp_path / "packed_dense.fitq"
    _write_synthetic_fitq(fpath, meta={}, tensors=tensors, payload=bytes(payload))

    with FitqReader(fpath) as reader:
        got = _decode_packed(
            reader, "fc.weight", device=torch.device("cuda"), out_dtype=out_dtype
        )

    assert got.device.type == "cpu"
    assert got.dtype == out_dtype
    assert got.shape == (rows, cols)

    q_tiles = torch.empty((nt, 16, 16), dtype=torch.uint8, device="cuda")
    ops.fitq_decode_tiles_rdna2(
        torch.from_numpy(streams_u32.view(np.int32).copy()).cuda(), cid, q_tiles
    )
    q_mat = (
        q_tiles.cpu()
        .view(rows // 16, cols // 16, 16, 16)
        .permute(0, 2, 1, 3)
        .reshape(rows, cols)
        .numpy()
        .astype(np.float64)
    )
    eff = srow_f16.astype(np.float64)[:, None] * unit
    ref = (q_mat - centre) * eff
    ref = _np_fwht(ref, rot_in) * np.where(sig_in_bits, -1.0, 1.0)[None, :]
    ref_t = torch.from_numpy(ref).to(out_dtype)

    cos = F.cosine_similarity(
        got.float().reshape(-1), ref_t.float().reshape(-1), dim=0
    ).item()
    assert cos > (0.9999 if out_dtype == torch.bfloat16 else 0.99999)


def test_fitq_get_draft_load_config():
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader.utils import get_draft_load_config

    fitq_lc = LoadConfig(load_format="fitq")
    cfg = SimpleNamespace(load_config=fitq_lc, speculative_config=None)
    draft_lc = get_draft_load_config(cfg)  # type: ignore[arg-type]
    assert draft_lc.load_format == "auto"
    assert fitq_lc.load_format == "fitq"

    explicit_lc = LoadConfig(load_format="safetensors")
    cfg2 = SimpleNamespace(
        load_config=fitq_lc,
        speculative_config=SimpleNamespace(draft_load_config=explicit_lc),
    )
    assert get_draft_load_config(cfg2) is explicit_lc  # type: ignore[arg-type]


@requires_fitq_gpu
def test_fitq_drafter_load_weights(tmp_path: Path):
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader.fitq_loader import FITQModelLoader

    rng = np.random.default_rng(1337)
    rows, cols = 64, 512
    cid = CODE_NAME_TO_ID["t6"]
    nw = CODE_WORDS[cid]
    nt = (rows // 16) * (cols // 16)
    streams_u32 = rng.integers(0, 1 << 31, size=(nt, nw), dtype=np.uint32)
    srow_f16 = rng.uniform(0.01, 0.05, size=(rows,)).astype(np.float16)
    sig_bits = rng.integers(0, 2, size=cols, dtype=np.uint8)
    sig_u32 = np.packbits(sig_bits, bitorder="little").view(np.uint32)
    norm_bf16 = torch.from_numpy(
        rng.normal(1.0, 0.1, size=(rows,)).astype(np.float32)
    ).to(torch.bfloat16)

    payload = bytearray()
    tensors = {
        "DRAFT.in.fc": {
            "kind": "signs",
            "parts": {"bits": _add_fitq_payload_chunk(payload, sig_u32.tobytes())},
        },
        "fc.weight": {
            "kind": "packed",
            "code": "t6",
            "shape": [rows, cols],
            "rot_in": 512,
            "rot_out": 1,
            "centre": 112.5,
            "unit": 0.036778420209884644,
            "sign_in": "DRAFT.in.fc",
            "parts": {
                "streams": _add_fitq_payload_chunk(payload, streams_u32.tobytes()),
                "s_row": _add_fitq_payload_chunk(payload, srow_f16.tobytes()),
            },
        },
        "norm.weight": {
            "kind": "exact",
            "dtype": "BF16",
            "shape": [rows],
            "parts": {
                "data": _add_fitq_payload_chunk(
                    payload, norm_bf16.view(torch.uint16).numpy().tobytes()
                )
            },
        },
    }
    fpath = tmp_path / "drafter.fitq"
    _write_synthetic_fitq(
        fpath,
        meta={"drafter": {"linear": "t6"}},
        tensors=tensors,
        payload=bytes(payload),
    )

    class _DummyDraft(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Module()
            self.model.embed_tokens.weight = torch.nn.Parameter(
                torch.zeros(16, rows, dtype=torch.bfloat16), requires_grad=False
            )
            self.model.fc = torch.nn.Module()
            self.model.fc.weight = torch.nn.Parameter(
                torch.zeros(rows, cols, dtype=torch.bfloat16), requires_grad=False
            )
            self.model.norm = torch.nn.Module()
            self.model.norm.weight = torch.nn.Parameter(
                torch.zeros(rows, dtype=torch.bfloat16), requires_grad=False
            )
            self.lm_head = torch.nn.Module()
            self.lm_head.weight = torch.nn.Parameter(
                torch.zeros(16, rows, dtype=torch.bfloat16), requires_grad=False
            )

        def load_weights(self, weights):
            loaded: set[str] = set()
            params = dict(self.named_parameters())
            for name, w in weights:
                vname = f"model.{name}" if "lm_head" not in name else name
                params[vname].data.copy_(w)
                loaded.add(vname)
            return loaded

    dummy = _DummyDraft().cuda()
    loader = FITQModelLoader(LoadConfig(load_format="auto"))
    loader._cached_target_device = torch.device("cuda")
    mcfg = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        dtype=torch.bfloat16,
        hf_text_config=SimpleNamespace(num_hidden_layers=1, ple_layer_ids=None),
    )
    loader.load_weights(dummy, mcfg)  # type: ignore[arg-type]
    assert torch.equal(dummy.model.norm.weight.cpu(), norm_bf16)
    assert dummy.model.fc.weight.abs().sum().item() > 0.0

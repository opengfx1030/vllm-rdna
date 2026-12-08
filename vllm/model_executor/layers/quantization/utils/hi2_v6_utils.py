# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HI2 v6.0 (``hi2v6``) codec registry, wire slicing, SoA repacking, and oracle.

Normative specification: 16x16 tiles packed with RDNA2-native ``u24`` zero-mean
vector trellis codecs (1.5-7.0 bpw) plus ``plain6``/``plain7``/``plain8`` and
per-row ``row_scale`` (``outer_svh=true/false``), with FWHT-{128,256,512} +
symmetric per-token INT8 activations (``a8_pertok``).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import torch

from vllm.model_executor.layers.quantization.utils import hi2_v5_utils as hv5

__all__ = [
    "CODEBOOKS_V6",
    "CODES_V6",
    "CODE_ID_TO_NAME",
    "CODE_ID_TO_SPEC",
    "CODE_NAME_TO_ID",
    "DEFAULT_CB3_A",
    "DEFAULT_CB3_B",
    "DEFAULT_CB4_A",
    "DEFAULT_CB4_B",
    "FIELDS_V6",
    "OPTIONAL_FIELDS_V6",
    "SEED_COL",
    "SEED_ROW_V6",
    "STACK_FIELDS_V6",
    "STACK_GROUPS_V6",
    "SUPPORTED_ROT_IN_V6",
    "SUPPORTED_ROT_OUT_V6",
    "TILE_ELEMS_V6",
    "TILE_H_V6",
    "TILE_W_V6",
    "U24_K0",
    "U24_K1",
    "V6CodeSpec",
    "canonicalize_linear_v6",
    "canonicalize_stack_v6",
    "code_spec_v6",
    "concat_linear_v6",
    "decode_tile_v6",
    "decode_tiles_v6",
    "dequantize_linear_v6",
    "infer_k_v6",
    "pack_cb3_words_v6",
    "pack_plain6_tiles_v6",
    "pack_plain7_tiles_v6",
    "pack_plain8_tiles_v6",
    "repack_u24_soa_v6",
    "scale_cb3_table",
    "slice_linear_v6",
    "slice_stack_v6_ep",
    "unpack_plain6_tiles_v6",
    "unpack_plain7_tiles_v6",
    "unpack_plain8_tiles_v6",
    "unpack_plain8_to_rowmajor_i8",
]

TILE_H_V6 = 16
TILE_W_V6 = 16
TILE_ELEMS_V6 = TILE_H_V6 * TILE_W_V6

SEED_COL = hv5.SEED_COL
SEED_ROW_V6 = 0x9E3779B9
CODEBOOKS_V6 = ("u24_trellis",)
SUPPORTED_ROT_IN_V6 = (128, 256, 512)
SUPPORTED_ROT_OUT_V6 = (1, 128)

FIELDS_V6 = ("codes", "tile_off", "tile_code_id", "row_scale")
OPTIONAL_FIELDS_V6 = ("cb3_a", "cb3_b")
STACK_FIELDS_V6 = FIELDS_V6 + ("part_off",) + OPTIONAL_FIELDS_V6
STACK_GROUPS_V6 = hv5.STACK_GROUPS_V5

U24_K0: tuple[int, int, int, int] = (0x9C08B7, 0x21C301, 0xBE79B1, 0x93FDED)
U24_K1: tuple[int, int, int, int] = (0xA3BAE7, 0x541CA5, 0x64AA37, 0xB0A0D3)

DEFAULT_CB3_A: tuple[int, ...] = (-38, -20, -10, -3, 3, 10, 20, 38)
DEFAULT_CB3_B: tuple[int, ...] = (-21, -11, -5, -1, 1, 5, 11, 21)
DEFAULT_CB4_A: tuple[int, ...] = (
    -54,
    -40,
    -30,
    -23,
    -17,
    -12,
    -7,
    -2,
    2,
    7,
    12,
    17,
    23,
    30,
    40,
    54,
)
DEFAULT_CB4_B: tuple[int, ...] = (
    -26,
    -18,
    -14,
    -10,
    -7,
    -5,
    -3,
    -1,
    1,
    3,
    5,
    7,
    10,
    14,
    18,
    26,
)

# Normative code registry:
# (code_id, name, n_words, ks_c, f_bits, fam, delta, bpw, sigma_c, default_g,
#  hip_mode_id, cb_pct)
# fam: 0=u24_tri, 1=u24_ih4s, 2=u24_q2z, 3=u24_p3sum, 4=u24_p4sum, 5=plain6,
#      6=plain8, 7=plain7
_CODE_DEFS: tuple[
    tuple[int, str, int, int, int, int, int, float, float, float, int, int], ...
] = (
    (0, "u24_tri_k1p5", 12, 6, 0, 0, 0, 1.50, 5.196, 1.00, 11, 100),
    (1, "u24_tri_k2", 16, 8, 0, 0, 0, 2.00, 5.196, 1.00, 1, 100),
    (2, "u24_tri_k2p5", 20, 10, 0, 0, 0, 2.50, 5.196, 1.00, 2, 100),
    (3, "u24_tri_f1_k2p5", 20, 6, 1, 0, 4, 2.50, 6.557, 1.15, 6, 100),
    (4, "u24_tri_f1_k2p5_d6", 20, 6, 1, 0, 6, 2.50, 7.937, 1.15, 8, 100),
    (5, "u24_tri_f1_k2p75_d4", 22, 7, 1, 0, 4, 2.75, 6.557, 1.15, 12, 100),
    (6, "u24_tri_f1_k3_d3", 24, 8, 1, 0, 3, 3.00, 6.000, 1.15, 7, 100),
    (7, "u24_tri_f1_k3", 24, 8, 1, 0, 6, 3.00, 7.937, 1.15, 3, 100),
    (8, "u24_tri_k3", 24, 12, 0, 0, 0, 3.00, 5.196, 1.00, 0, 100),
    (9, "u24_tri_f2_k4_d2", 32, 8, 2, 0, 2, 4.00, 6.856, 1.25, 13, 100),
    (10, "u24_tri_f2_k4p25_d2", 34, 9, 2, 0, 2, 4.25, 6.856, 1.25, 14, 100),
    (11, "u24_ih4s_k3p5_d3", 28, 6, 2, 1, 3, 3.50, 11.445, 1.15, 15, 100),
    (12, "u24_ih4s_k3p5", 28, 6, 2, 1, 4, 3.50, 12.649, 1.15, 4, 100),
    (13, "u24_q2z_k4", 32, 8, 2, 2, 4, 4.00, 7.681, 1.20, 5, 100),
    (14, "u24_p3sum_k2", 16, 8, 0, 3, 0, 2.00, 26.749, 1.05, 9, 100),
    (15, "u24_p3sum_k2p75", 22, 7, 1, 3, 16, 2.75, 31.169, 1.15, 16, 100),
    (16, "u24_p3sum_k3", 24, 8, 1, 3, 20, 3.00, 33.399, 1.15, 10, 100),
    (17, "u24_p3sum_k3p25", 26, 9, 1, 3, 16, 3.25, 31.169, 1.20, 17, 100),
    (18, "u24_p3sum_k3p75", 30, 7, 2, 3, 10, 3.75, 34.864, 1.25, 18, 100),
    (19, "u24_p4sum_k3", 24, 8, 1, 4, 20, 3.00, 37.901, 1.15, 19, 100),
    (20, "u24_p4sum_k3p25", 26, 9, 1, 4, 16, 3.25, 35.951, 1.20, 20, 100),
    (21, "u24_p4sum_k4p25", 34, 9, 2, 4, 10, 4.25, 39.205, 1.30, 21, 100),
    (22, "plain6", 48, 0, 0, 5, 0, 6.00, 17.900, 1.00, 0, 100),
    (23, "plain8", 64, 0, 0, 6, 0, 8.00, 73.320, 1.00, 0, 100),
    (24, "u24_p3sum_f3", 40, 8, 3, 3, 6, 5.00, 28.866, 1.35, 22, 100),
    (25, "u24_p4sum_f3", 40, 8, 3, 4, 8, 5.00, 36.447, 1.25, 23, 100),
    (26, "u24_p3sum_f3_k5p25", 42, 9, 3, 3, 6, 5.25, 34.605, 1.40, 24, 125),
    (27, "u24_p4sum_f3_k5p25", 42, 9, 3, 4, 8, 5.25, 36.447, 1.30, 25, 100),
    (28, "u24_p3sum_f4", 48, 8, 4, 3, 3, 6.00, 28.788, 1.45, 26, 100),
    (29, "u24_p4sum_f4", 48, 8, 4, 4, 4, 6.00, 36.337, 1.35, 27, 100),
    (30, "u24_p3sum_f5", 56, 8, 5, 3, 2, 7.00, 42.149, 1.50, 28, 150),
    (31, "u24_p4sum_f5", 56, 8, 5, 4, 2, 7.00, 36.309, 1.40, 29, 100),
    (32, "plain7", 56, 0, 0, 7, 0, 7.00, 36.660, 1.00, 0, 100),
)

PLAIN8_CODE_ID = 23


@dataclass(frozen=True)
class V6CodeSpec:
    """Descriptor for one normative HI2 v6.0 tile codec."""

    code_id: int
    name: str
    n_words: int
    ks_c: int
    f_bits: int
    fam: int
    delta: int
    bpw: float
    sigma_c: float
    default_g: float
    hip_mode_id: int
    cb_pct: int = 100


CODES_V6: dict[str, V6CodeSpec] = {row[1]: V6CodeSpec(*row) for row in _CODE_DEFS}
CODE_ID_TO_SPEC: dict[int, V6CodeSpec] = {
    row[0]: V6CodeSpec(*row) for row in _CODE_DEFS
}
CODE_NAME_TO_ID: dict[str, int] = {row[1]: row[0] for row in _CODE_DEFS}
CODE_ID_TO_NAME: dict[int, str] = {row[0]: row[1] for row in _CODE_DEFS}


def scale_cb3_table(vals: tuple[int, ...], cb_pct: int) -> tuple[int, ...]:
    """Scale SGPR CB3 table matching the normative HI2 v6 spec."""
    if cb_pct == 100:
        return vals
    factor = cb_pct / 100.0
    return tuple(max(-127, min(127, round(v * factor))) for v in vals)


def code_spec_v6(code: str | int) -> V6CodeSpec:
    if isinstance(code, int):
        if code not in CODE_ID_TO_SPEC:
            raise ValueError(f"hi2v6: unknown code_id={code}")
        return CODE_ID_TO_SPEC[code]
    if code not in CODES_V6:
        raise ValueError(f"hi2v6: unknown code_name={code!r}")
    return CODES_V6[code]


def _unpack_bytes_le_i64(words: torch.Tensor) -> torch.Tensor:
    u = words.to(torch.int64) & 0xFFFFFFFF
    return torch.stack([(u >> (8 * b)) & 0xFF for b in range(4)], dim=-1)


def _pack_bytes_le_i32(b4: torch.Tensor) -> torch.Tensor:
    u = b4.to(torch.int64) & 0xFF
    w = u[..., 0] | (u[..., 1] << 8) | (u[..., 2] << 16) | (u[..., 3] << 24)
    return torch.where(w >= (1 << 31), w - (1 << 32), w).to(torch.int32)


def _stream_bit(words: list[int], total_bits: int, pos: int) -> int:
    idx = pos % total_bits
    return (words[idx >> 5] >> (31 - (idx & 31))) & 1


def _to_i8_tuple(word: int) -> tuple[int, int, int, int]:
    vals = []
    for lane in range(4):
        b = (word >> (8 * lane)) & 0xFF
        vals.append(b - 256 if b >= 128 else b)
    return (vals[0], vals[1], vals[2], vals[3])


def _fine_word_scalar(wf: list[int], fb: int, t: int) -> int:
    if fb <= 0:
        return 0
    bit_pos = t * fb
    wi = bit_pos >> 3
    sb = bit_pos & 7
    lo_b = min(fb, 8 - sb)
    lo_m = ((1 << lo_b) - 1) * 0x01010101
    val = (wf[wi] >> sb) & lo_m
    if lo_b < fb:
        hi_m = (((1 << (fb - lo_b)) - 1) << lo_b) * 0x01010101
        val |= (wf[wi + 1] << lo_b) & hi_m
    return val


def _unpack_fine_words_batch(
    w_fine: torch.Tensor, fb: int, t_idx: torch.Tensor
) -> torch.Tensor:
    m = w_fine.shape[0]
    dev = w_fine.device
    if fb <= 0:
        return torch.zeros((m, 64), dtype=torch.int64, device=dev)
    bit_pos = t_idx * fb
    wi = bit_pos >> 3
    sb = bit_pos & 7
    lo_b = (8 - sb).clamp(max=fb)
    lo_m = ((1 << lo_b) - 1) * 0x01010101
    hi_b = (fb - lo_b).clamp(min=0)
    hi_m = (((1 << hi_b) - 1) << lo_b) * 0x01010101
    w0 = w_fine[:, wi]
    w1 = w_fine[:, (wi + 1).clamp(max=w_fine.shape[1] - 1)]
    return ((w0 >> sb[None, :]) & lo_m[None, :]) | (
        (w1 << lo_b[None, :]) & hi_m[None, :]
    )


def decode_tile_v6(
    code_name: str | int,
    raw_bytes: bytes,
    *,
    cb3_a: tuple[int, ...] | None = None,
    cb3_b: tuple[int, ...] | None = None,
) -> list[int]:
    """Reference byte-level decoder matching HI2 v6 spec bit-for-bit."""
    spec = code_spec_v6(code_name)
    total_words = spec.n_words
    if len(raw_bytes) != total_words * 4:
        raise ValueError(
            f"hi2v6: expected {total_words * 4} bytes, got {len(raw_bytes)}"
        )
    words = list(struct.unpack(f"<{total_words}I", raw_bytes))
    if spec.fam == 5:
        out_p6: list[int] = []
        for g in range(16):
            w0, w1, w2 = words[3 * g], words[3 * g + 1], words[3 * g + 2]
            u0 = w0 & 0x3F3F3F3F
            u1 = ((w0 >> 6) & 0x03030303) | ((w1 & 0x0F0F0F0F) << 2)
            u2 = ((w1 >> 4) & 0x0F0F0F0F) | ((w2 & 0x03030303) << 4)
            u3 = (w2 >> 2) & 0x3F3F3F3F
            for u in (u0, u1, u2, u3):
                q_w = (((u | 0x80808080) - 0x20202020) & 0xFFFFFFFF) ^ 0x80808080
                out_p6.extend(_to_i8_tuple(q_w))
        return out_p6
    if spec.fam == 7:
        out_p7: list[int] = []
        for g in range(8):
            ws = words[7 * g : 7 * g + 7]
            us = [
                ws[0] & 0x7F7F7F7F,
                ((ws[0] >> 7) & 0x01010101) | ((ws[1] << 1) & 0x7E7E7E7E),
                ((ws[1] >> 6) & 0x03030303) | ((ws[2] << 2) & 0x7C7C7C7C),
                ((ws[2] >> 5) & 0x07070707) | ((ws[3] << 3) & 0x78787878),
                ((ws[3] >> 4) & 0x0F0F0F0F) | ((ws[4] << 4) & 0x70707070),
                ((ws[4] >> 3) & 0x1F1F1F1F) | ((ws[5] << 5) & 0x60606060),
                ((ws[5] >> 2) & 0x3F3F3F3F) | ((ws[6] << 6) & 0x40404040),
                (ws[6] >> 1) & 0x7F7F7F7F,
            ]
            for u in us:
                q_w = (((u | 0x80808080) - 0x40404040) & 0xFFFFFFFF) ^ 0x80808080
                out_p7.extend(_to_i8_tuple(q_w))
        return out_p7
    if spec.fam == 6:
        out_p8: list[int] = []
        for word in words:
            out_p8.extend(max(-127, v) for v in _to_i8_tuple(word))
        return out_p8

    ks_c = spec.ks_c
    fb = spec.f_bits
    fam = spec.fam
    delta = spec.delta
    c_a = cb3_a if cb3_a is not None else scale_cb3_table(DEFAULT_CB3_A, spec.cb_pct)
    c_b = cb3_b if cb3_b is not None else scale_cb3_table(DEFAULT_CB3_B, spec.cb_pct)
    wc = (64 * ks_c + 31) // 32
    bc = 64 * ks_c
    wf = words[wc:]
    out: list[int] = []
    for t in range(64):
        end_pos = (t + 1) * ks_c
        x = 0
        for off in range(24):
            x = (x << 1) | _stream_bit(words[:wc], bc, end_pos - 24 + off)
        p = t & 3
        a = (x * U24_K0[p]) & 0xFFFFFFFF
        fw = _fine_word_scalar(wf, fb, t)
        sym = (1 << fb) - 1 if fb > 0 else 0
        bias_asym = 1 << (fb - 1) if fb >= 3 else 0
        if fam == 0:
            hi = (a >> 4) & 0x0F0F0F0F
            lo = a & 0x0F0F0F0F
            hi_t = (hi + fw * (2 * delta) + 0x80808080) & 0xFFFFFFFF
            lo_t = (lo + (delta * sym) * 0x01010101) & 0xFFFFFFFF
            out.extend(_to_i8_tuple((hi_t - lo_t) ^ 0x80808080))
        elif fam == 1:
            b = (x * U24_K1[p]) & 0xFFFFFFFF
            pos = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
            neg = (b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F)
            hi_t = (pos + fw * (2 * delta) + 0x80808080) & 0xFFFFFFFF
            lo_t = (neg + (delta * sym) * 0x01010101) & 0xFFFFFFFF
            out.extend(_to_i8_tuple((hi_t - lo_t) ^ 0x80808080))
        elif fam == 2:
            c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
            r = (c + (fw << 2)) & 0xFFFFFFFF
            out.extend(_to_i8_tuple(((r | 0x80808080) - 0x15151515) ^ 0x80808080))
        else:
            for lane in range(4):
                bk = (a >> (8 * lane)) & 0xFF
                val = (
                    int(c_a[(bk >> 5) & 7]) + int(c_b[(bk >> 1) & 7])
                    if fam == 3
                    else DEFAULT_CB4_A[(bk >> 4) & 15] + DEFAULT_CB4_B[bk & 15]
                )
                if fb >= 3:
                    val += delta * (((fw >> (8 * lane)) & 0xFF) - bias_asym)
                elif fb > 0:
                    val += delta * (2 * ((fw >> (8 * lane)) & 0xFF) - sym)
                out.append(int(max(-127, min(127, val))))
    return out


def pack_plain6_tiles_v6(q_i8: torch.Tensor) -> torch.Tensor:
    if q_i8.shape[-1] != TILE_ELEMS_V6:
        raise ValueError(f"plain6 expects 256 weights/tile, got {q_i8.shape[-1]}")
    qi = q_i8.to(torch.int64)
    if int(qi.min()) < -31 or int(qi.max()) > 31:
        raise ValueError("plain6 weights must lie in [-31, +31]")
    c = (qi + 32).reshape(*q_i8.shape[:-1], 16, 4, 4)
    b0 = (c[..., 0, :] & 0x3F) | ((c[..., 1, :] & 0x03) << 6)
    b1 = ((c[..., 1, :] >> 2) & 0x0F) | ((c[..., 2, :] & 0x0F) << 4)
    b2 = ((c[..., 2, :] >> 4) & 0x03) | ((c[..., 3, :] & 0x3F) << 2)
    return torch.stack(
        [_pack_bytes_le_i32(b0), _pack_bytes_le_i32(b1), _pack_bytes_le_i32(b2)], dim=-1
    ).reshape(*q_i8.shape[:-1], 48)


def unpack_plain6_tiles_v6(
    words_i32: torch.Tensor, *, strict: bool = True
) -> torch.Tensor:
    if words_i32.shape[-1] != 48:
        raise ValueError(f"plain6 expects 48 words/tile, got {words_i32.shape[-1]}")
    grp = words_i32.to(torch.int64).reshape(*words_i32.shape[:-1], 16, 3) & 0xFFFFFFFF
    w0, w1, w2 = grp[..., 0], grp[..., 1], grp[..., 2]
    u0 = w0 & 0x3F3F3F3F
    u1 = ((w0 >> 6) & 0x03030303) | ((w1 & 0x0F0F0F0F) << 2)
    u2 = ((w1 >> 4) & 0x0F0F0F0F) | ((w2 & 0x03030303) << 4)
    u3 = (w2 >> 2) & 0x3F3F3F3F
    u_stack = torch.stack([u0, u1, u2, u3], dim=-1)
    qw = (((u_stack | 0x80808080) - 0x20202020) & 0xFFFFFFFF) ^ 0x80808080
    lanes = _unpack_bytes_le_i64(qw.to(torch.int64))
    signed = torch.where(lanes >= 128, lanes - 256, lanes)
    if strict and int(signed.min()) < -31:
        raise ValueError("plain6 wire payload contains invalid -32 code")
    return signed.reshape(*words_i32.shape[:-1], TILE_ELEMS_V6).to(torch.int8)


def pack_plain7_tiles_v6(q_i8: torch.Tensor) -> torch.Tensor:
    if q_i8.shape[-1] != TILE_ELEMS_V6:
        raise ValueError(f"plain7 expects 256 weights/tile, got {q_i8.shape[-1]}")
    qi = q_i8.to(torch.int64)
    if int(qi.min()) < -63 or int(qi.max()) > 63:
        raise ValueError("plain7 weights must lie in [-63, +63]")
    c = (qi + 64).reshape(*q_i8.shape[:-1], 8, 8, 4)
    b0 = (c[..., 0, :] & 0x7F) | ((c[..., 1, :] & 0x01) << 7)
    b1 = ((c[..., 1, :] >> 1) & 0x3F) | ((c[..., 2, :] & 0x03) << 6)
    b2 = ((c[..., 2, :] >> 2) & 0x1F) | ((c[..., 3, :] & 0x07) << 5)
    b3 = ((c[..., 3, :] >> 3) & 0x0F) | ((c[..., 4, :] & 0x0F) << 4)
    b4 = ((c[..., 4, :] >> 4) & 0x07) | ((c[..., 5, :] & 0x1F) << 3)
    b5 = ((c[..., 5, :] >> 5) & 0x03) | ((c[..., 6, :] & 0x3F) << 2)
    b6 = ((c[..., 6, :] >> 6) & 0x01) | ((c[..., 7, :] & 0x7F) << 1)
    ws = [_pack_bytes_le_i32(b) for b in (b0, b1, b2, b3, b4, b5, b6)]
    return torch.stack(ws, dim=-1).reshape(*q_i8.shape[:-1], 56)


def unpack_plain7_tiles_v6(
    words_i32: torch.Tensor, *, strict: bool = True
) -> torch.Tensor:
    if words_i32.shape[-1] != 56:
        raise ValueError(f"plain7 expects 56 words/tile, got {words_i32.shape[-1]}")
    grp = words_i32.to(torch.int64).reshape(*words_i32.shape[:-1], 8, 7) & 0xFFFFFFFF
    ws = [grp[..., i] for i in range(7)]
    u0 = ws[0] & 0x7F7F7F7F
    u1 = ((ws[0] >> 7) & 0x01010101) | ((ws[1] << 1) & 0x7E7E7E7E)
    u2 = ((ws[1] >> 6) & 0x03030303) | ((ws[2] << 2) & 0x7C7C7C7C)
    u3 = ((ws[2] >> 5) & 0x07070707) | ((ws[3] << 3) & 0x78787878)
    u4 = ((ws[3] >> 4) & 0x0F0F0F0F) | ((ws[4] << 4) & 0x70707070)
    u5 = ((ws[4] >> 3) & 0x1F1F1F1F) | ((ws[5] << 5) & 0x60606060)
    u6 = ((ws[5] >> 2) & 0x3F3F3F3F) | ((ws[6] << 6) & 0x40404040)
    u7 = (ws[6] >> 1) & 0x7F7F7F7F
    u_stack = torch.stack([u0, u1, u2, u3, u4, u5, u6, u7], dim=-1)
    qw = (((u_stack | 0x80808080) - 0x40404040) & 0xFFFFFFFF) ^ 0x80808080
    lanes = _unpack_bytes_le_i64(qw.to(torch.int64))
    signed = torch.where(lanes >= 128, lanes - 256, lanes)
    if strict and int(signed.min()) < -63:
        raise ValueError("plain7 wire payload contains invalid -64 code")
    return signed.reshape(*words_i32.shape[:-1], TILE_ELEMS_V6).to(torch.int8)


def pack_plain8_tiles_v6(q_i8: torch.Tensor) -> torch.Tensor:
    if q_i8.shape[-1] != TILE_ELEMS_V6:
        raise ValueError(f"plain8 expects 256 weights/tile, got {q_i8.shape[-1]}")
    qi = q_i8.to(torch.int64)
    if int(qi.min()) < -127 or int(qi.max()) > 127:
        raise ValueError("plain8 weights must lie in [-127, +127]")
    lanes = (qi & 0xFF).reshape(*q_i8.shape[:-1], 64, 4)
    return _pack_bytes_le_i32(lanes)


def unpack_plain8_tiles_v6(
    words_i32: torch.Tensor, *, strict: bool = True
) -> torch.Tensor:
    if words_i32.shape[-1] != 64:
        raise ValueError(f"plain8 expects 64 words/tile, got {words_i32.shape[-1]}")
    lanes = _unpack_bytes_le_i64(words_i32)
    signed = torch.where(lanes >= 128, lanes - 256, lanes)
    if strict and int(signed.min()) < -127:
        raise ValueError("plain8 wire payload contains invalid -128 byte")
    return (
        signed.clamp(-127, 127)
        .reshape(*words_i32.shape[:-1], TILE_ELEMS_V6)
        .to(torch.int8)
    )


def _decode_u24_tile_batch_v6(
    spec: V6CodeSpec,
    words_i32: torch.Tensor,
    *,
    cb3_a: torch.Tensor | None = None,
    cb3_b: torch.Tensor | None = None,
) -> torch.Tensor:
    m = words_i32.shape[0]
    dev = words_i32.device
    ks_c = spec.ks_c
    fb = spec.f_bits
    fam = spec.fam
    delta = spec.delta
    wc = (64 * ks_c + 31) // 32
    bc = 64 * ks_c

    wu = words_i32.to(torch.int64) & 0xFFFFFFFF
    w_coarse = wu[:, :wc]
    w_fine = wu[:, wc:]

    t_idx = torch.arange(64, device=dev, dtype=torch.int64)
    off = torch.arange(24, device=dev, dtype=torch.int64)
    bit_pos = ((t_idx[:, None] + 1) * ks_c - 24 + off[None, :]) % bc
    w_sel = w_coarse[:, bit_pos >> 5]
    sh_sel = 31 - (bit_pos & 31)
    bits = (w_sel >> sh_sel[None, :, :]) & 1
    weights_pow2 = (1 << (23 - off)).to(torch.int64)
    x = (bits * weights_pow2[None, None, :]).sum(dim=-1)

    k0 = torch.tensor(U24_K0, dtype=torch.int64, device=dev)[t_idx & 3]
    a = (x * k0[None, :]) & 0xFFFFFFFF

    fw = _unpack_fine_words_batch(w_fine, fb, t_idx)
    sym = (1 << fb) - 1 if fb > 0 else 0
    bias_asym = 1 << (fb - 1) if fb >= 3 else 0

    if fam == 0:
        hi = (a >> 4) & 0x0F0F0F0F
        lo = a & 0x0F0F0F0F
        hi_t = (hi + fw * (2 * delta) + 0x80808080) & 0xFFFFFFFF
        lo_t = (lo + (delta * sym) * 0x01010101) & 0xFFFFFFFF
        qw = ((hi_t - lo_t) & 0xFFFFFFFF) ^ 0x80808080
        lanes = _unpack_bytes_le_i64(qw)
        signed = torch.where(lanes >= 128, lanes - 256, lanes)
        return signed.reshape(m, TILE_ELEMS_V6).to(torch.int8)

    if fam == 1:
        k1 = torch.tensor(U24_K1, dtype=torch.int64, device=dev)[t_idx & 3]
        b = (x * k1[None, :]) & 0xFFFFFFFF
        pos = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
        neg = (b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F)
        hi_t = (pos + fw * (2 * delta) + 0x80808080) & 0xFFFFFFFF
        lo_t = (neg + (delta * sym) * 0x01010101) & 0xFFFFFFFF
        qw = ((hi_t - lo_t) & 0xFFFFFFFF) ^ 0x80808080
        lanes = _unpack_bytes_le_i64(qw)
        signed = torch.where(lanes >= 128, lanes - 256, lanes)
        return signed.reshape(m, TILE_ELEMS_V6).to(torch.int8)

    if fam == 2:
        c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
        r = (c + (fw << 2)) & 0xFFFFFFFF
        qw = (((r | 0x80808080) - 0x15151515) & 0xFFFFFFFF) ^ 0x80808080
        lanes = _unpack_bytes_le_i64(qw)
        signed = torch.where(lanes >= 128, lanes - 256, lanes)
        return signed.reshape(m, TILE_ELEMS_V6).to(torch.int8)

    a_lanes = _unpack_bytes_le_i64(a)
    if fam == 3:
        ca = (
            cb3_a.to(device=dev, dtype=torch.int64)
            if cb3_a is not None and cb3_a.numel() > 0
            else torch.tensor(
                scale_cb3_table(DEFAULT_CB3_A, spec.cb_pct),
                dtype=torch.int64,
                device=dev,
            )
        )
        cb = (
            cb3_b.to(device=dev, dtype=torch.int64)
            if cb3_b is not None and cb3_b.numel() > 0
            else torch.tensor(
                scale_cb3_table(DEFAULT_CB3_B, spec.cb_pct),
                dtype=torch.int64,
                device=dev,
            )
        )
        val = ca[(a_lanes >> 5) & 7] + cb[(a_lanes >> 1) & 7]
    else:
        ca4 = torch.tensor(DEFAULT_CB4_A, dtype=torch.int64, device=dev)
        cb4 = torch.tensor(DEFAULT_CB4_B, dtype=torch.int64, device=dev)
        val = ca4[(a_lanes >> 4) & 15] + cb4[a_lanes & 15]
    if fb >= 3:
        fw_lanes = _unpack_bytes_le_i64(fw)
        val = val + delta * (fw_lanes - bias_asym)
    elif fb > 0:
        fw_lanes = _unpack_bytes_le_i64(fw)
        val = val + delta * (2 * fw_lanes - sym)
    return val.clamp(-127, 127).reshape(m, TILE_ELEMS_V6).to(torch.int8)


def decode_tiles_v6(
    codes: torch.Tensor,
    tile_off: torch.Tensor,
    tile_code_id: torch.Tensor,
    rows: int,
    cols: int,
    *,
    cb3_a: torch.Tensor | None = None,
    cb3_b: torch.Tensor | None = None,
    strict: bool = True,
) -> torch.Tensor:
    """Decode flat container into ``int8[rows, cols]``."""
    if rows <= 0 or rows % TILE_H_V6 or cols <= 0 or cols % TILE_W_V6:
        raise ValueError(
            f"hi2v6: shape {(rows, cols)} must be positive multiples of 16x16"
        )
    n_rt = rows // TILE_H_V6
    n_kt = cols // TILE_W_V6
    n_tiles = n_rt * n_kt
    to_l = tile_off.to(torch.int64)
    tc_l = tile_code_id.to(torch.int64)
    if tc_l.shape != (n_tiles,) or to_l.shape != (n_tiles + 1,):
        raise ValueError(
            f"hi2v6: invalid tile index shapes: tile_off={tuple(to_l.shape)}, "
            f"tile_code_id={tuple(tc_l.shape)}, expected {n_tiles} tiles"
        )
    if int(to_l[0]) != 0 or int(to_l[-1]) != codes.numel():
        raise ValueError("hi2v6: invalid tile_off bounds vs codes length")

    dev = codes.device
    tiles_i8 = torch.empty((n_tiles, TILE_ELEMS_V6), dtype=torch.int8, device=dev)
    for cid in sorted({int(x) for x in tc_l.tolist()}):
        spec = code_spec_v6(cid)
        idx = torch.nonzero(tc_l == cid, as_tuple=False).reshape(-1)
        starts = to_l[idx]
        ends = to_l[idx + 1]
        if not bool(((ends - starts) == spec.n_words).all()):
            raise ValueError(
                f"hi2v6: tile word length mismatch for {spec.name} "
                f"(expected {spec.n_words})"
            )
        w_offsets = (
            starts[:, None]
            + torch.arange(spec.n_words, device=dev, dtype=torch.int64)[None, :]
        )
        tile_words = codes[w_offsets]
        if spec.fam == 5:
            dec = unpack_plain6_tiles_v6(tile_words, strict=strict)
        elif spec.fam == 6:
            dec = unpack_plain8_tiles_v6(tile_words, strict=strict)
        elif spec.fam == 7:
            dec = unpack_plain7_tiles_v6(tile_words, strict=strict)
        else:
            dec = _decode_u24_tile_batch_v6(spec, tile_words, cb3_a=cb3_a, cb3_b=cb3_b)
        tiles_i8.index_copy_(0, idx, dec)

    return (
        tiles_i8.reshape(n_rt, n_kt, TILE_H_V6, TILE_W_V6)
        .permute(0, 2, 1, 3)
        .reshape(rows, cols)
    )


def dequantize_linear_v6(
    t: dict[str, torch.Tensor],
    *,
    rot_in: int = 128,
    rot_out: int = 1,
    outer_svh: bool = True,
    col_seed: int = SEED_COL,
    row_seed: int = SEED_ROW_V6,
    col_off: int = 0,
    row_off: int = 0,
    r_override: int | None = None,
) -> torch.Tensor:
    """Dequantize a linear ``HI2 v6.0`` tensor dict to float32 ``[R, K]``."""
    rs = t["row_scale"].to(torch.float64)
    r = int(r_override) if r_override is not None else int(rs.numel())
    k = infer_k_v6(t["tile_code_id"], r)
    w = decode_tiles_v6(
        t["codes"],
        t["tile_off"],
        t["tile_code_id"],
        r,
        k,
        cb3_a=t.get("cb3_a"),
        cb3_b=t.get("cb3_b"),
        strict=True,
    ).to(torch.float64)
    if outer_svh:
        if rot_out > 1:
            w = hv5.unrot_output_1d_v5(
                w.T, rot_out=rot_out, row_seed=row_seed, row_off=row_off
            ).T
        w = w * rs.unsqueeze(-1)
    else:
        w = w * rs.unsqueeze(-1)
        if rot_out > 1:
            w = hv5.unrot_output_1d_v5(
                w.T, rot_out=rot_out, row_seed=row_seed, row_off=row_off
            ).T
    w = hv5._fwht_tile_oracle(w, rot_in) * hv5._pw_sgn(k, col_seed, col_off, w.device)
    return w.to(torch.float32)


def infer_k_v6(tile_code_id: torch.Tensor, r: int) -> int:
    if r <= 0 or r % TILE_H_V6:
        raise ValueError(f"hi2v6: invalid row count R={r} (must be multiple of 16)")
    n_rt = r // TILE_H_V6
    n_tiles = int(tile_code_id.numel())
    if n_tiles <= 0 or n_tiles % n_rt:
        raise ValueError(
            f"hi2v6: tile_code_id len {n_tiles} not divisible by n_rt={n_rt}"
        )
    return (n_tiles // n_rt) * TILE_W_V6


def canonicalize_linear_v6(d: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {
        "codes": d["codes"].reshape(-1).to(torch.int32).contiguous(),
        "tile_off": d["tile_off"].reshape(-1).to(torch.int32).contiguous(),
        "tile_code_id": d["tile_code_id"].reshape(-1).to(torch.uint8).contiguous(),
        "row_scale": d["row_scale"].reshape(-1).to(torch.float32).contiguous(),
    }
    for k in OPTIONAL_FIELDS_V6:
        if k in d and d[k] is not None and d[k].numel() > 0:
            out[k] = d[k].reshape(-1).to(torch.int8).contiguous()
    return out


def canonicalize_stack_v6(d: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {
        "codes": d["codes"].reshape(-1).to(torch.int32).contiguous(),
        "tile_off": d["tile_off"].reshape(-1).to(torch.int32).contiguous(),
        "tile_code_id": d["tile_code_id"].reshape(-1).to(torch.uint8).contiguous(),
        "row_scale": d["row_scale"].reshape(-1).to(torch.float32).contiguous(),
        "part_off": d["part_off"].reshape(-1).to(torch.int32).contiguous(),
    }
    for k in OPTIONAL_FIELDS_V6:
        if k in d and d[k] is not None and d[k].numel() > 0:
            v = d[k].to(torch.int8).contiguous()
            out[k] = v if v.ndim == 2 else v.reshape(-1, 8)
    return out


def _gather_code_spans(
    codes: torch.Tensor,
    tile_off: torch.Tensor,
    tile_code_id: torch.Tensor,
    sel_tile_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather flattened tile words and rebuild 0-based ``tile_off``."""
    dev = codes.device
    to_l = tile_off.to(torch.int64)
    tc_sel = tile_code_id.to(torch.uint8)[sel_tile_idx].contiguous()
    starts = to_l[sel_tile_idx]
    ends = to_l[sel_tile_idx + 1]
    lens = ends - starts
    if tc_sel.numel() == 0:
        return (
            torch.empty(0, dtype=codes.dtype, device=dev),
            torch.zeros(1, dtype=torch.int32, device=dev),
            tc_sel,
        )
    min_len = int(lens.min().item())
    max_len = int(lens.max().item())
    if min_len == max_len:
        # Uniform word width across selected tiles: fast vectorized gather.
        w_off = (
            starts[:, None]
            + torch.arange(min_len, device=dev, dtype=torch.int64)[None, :]
        )
        new_codes = codes[w_off].reshape(-1).contiguous()
        new_to = (
            torch.arange(tc_sel.numel() + 1, device=dev, dtype=torch.int64) * min_len
        ).to(torch.int32)
        return new_codes, new_to, tc_sel

    cum = torch.cumsum(lens, dim=0)
    new_to = torch.empty((tc_sel.numel() + 1,), dtype=torch.int32, device=dev)
    new_to[0] = 0
    new_to[1:] = cum.to(torch.int32)
    total = int(cum[-1].item())
    tile_repeat = torch.repeat_interleave(
        torch.arange(tc_sel.numel(), device=dev, dtype=torch.int64), lens
    )
    in_tile_off = (
        torch.arange(total, device=dev, dtype=torch.int64) - (cum - lens)[tile_repeat]
    )
    src_idx = starts[tile_repeat] + in_tile_off
    return codes[src_idx].contiguous(), new_to, tc_sel


def slice_linear_v6(
    t: dict[str, torch.Tensor],
    *,
    r_lo: int | None = None,
    r_hi: int | None = None,
    k_lo: int | None = None,
    k_hi: int | None = None,
    rot_in: int = 128,
) -> dict[str, torch.Tensor]:
    """Slice a dense ``HI2V6`` tensor along output rows (% 16) or K columns (% 16)."""
    r = int(t["row_scale"].numel())
    k = infer_k_v6(t["tile_code_id"], r)
    r0 = 0 if r_lo is None else int(r_lo)
    r1 = r if r_hi is None else int(r_hi)
    c0 = 0 if k_lo is None else int(k_lo)
    c1 = k if k_hi is None else int(k_hi)
    if r0 == 0 and r1 == r and c0 == 0 and c1 == k:
        return dict(t)
    if r0 < 0 or r1 > r or r0 >= r1 or (r0 % TILE_H_V6) != 0 or (r1 % TILE_H_V6) != 0:
        raise ValueError(
            f"hi2v6: invalid row slice [{r0}, {r1}) for R={r} (must align to 16)"
        )
    if c0 < 0 or c1 > k or c0 >= c1 or (c0 % TILE_W_V6) != 0 or (c1 % TILE_W_V6) != 0:
        raise ValueError(
            f"hi2v6: invalid col slice [{c0}, {c1}) for K={k} (must align to 16)"
        )
    if (c1 - c0) % rot_in != 0:
        raise ValueError(
            f"hi2v6: sliced K={c1 - c0} must remain divisible by rot_in={rot_in}"
        )

    n_rt = r // TILE_H_V6
    n_kt = k // TILE_W_V6
    rt0, rt1 = r0 // TILE_H_V6, r1 // TILE_H_V6
    kt0, kt1 = c0 // TILE_W_V6, c1 // TILE_W_V6
    grid_idx = (
        torch.arange(n_rt * n_kt, device=t["codes"].device, dtype=torch.int64)
        .view(n_rt, n_kt)[rt0:rt1, kt0:kt1]
        .reshape(-1)
    )
    new_codes, new_to, new_tc = _gather_code_spans(
        t["codes"], t["tile_off"], t["tile_code_id"], grid_idx
    )
    out: dict[str, torch.Tensor] = {
        "codes": new_codes,
        "tile_off": new_to,
        "tile_code_id": new_tc,
        "row_scale": t["row_scale"][r0:r1].contiguous(),
    }
    for key in OPTIONAL_FIELDS_V6:
        if t.get(key) is not None:
            out[key] = t[key].contiguous()
    return out


def concat_linear_v6(parts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Concatenate row-partitioned linear ``HI2V6`` dicts along rows."""
    if not parts:
        raise ValueError("hi2v6: empty linear partition list")
    if len(parts) == 1:
        return parts[0]

    dev = parts[0]["codes"].device
    codes_l = [p["codes"] for p in parts]
    tc_l = [p["tile_code_id"] for p in parts]
    rs_l = [p["row_scale"] for p in parts]
    to_l = [torch.zeros(1, dtype=torch.int64, device=dev)]
    off = 0
    for p in parts:
        po = p["tile_off"].to(torch.int64)
        to_l.append(po[1:] + off)
        off += int(po[-1].item())

    out: dict[str, torch.Tensor] = {
        "codes": torch.cat(codes_l),
        "tile_off": torch.cat(to_l).to(torch.int32),
        "tile_code_id": torch.cat(tc_l),
        "row_scale": torch.cat(rs_l),
    }
    for key in OPTIONAL_FIELDS_V6:
        if parts[0].get(key) is not None:
            out[key] = parts[0][key].contiguous()
    return out


def slice_stack_v6_ep(
    t: dict[str, torch.Tensor],
    stage: str,
    *,
    parts: int,
    rows_per_part: int,
    k: int,
    lo: int,
    hi: int,
    local_to_global: list[int],
    global_experts: int,
    rot_in: int = 128,
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Slice a stacked ``hi2v6`` MoE container for an EP+TP rank."""
    dev = t["codes"].device
    po = t["part_off"].to(torch.int64)
    if po.numel() != global_experts * parts + 1:
        raise ValueError(
            f"hi2v6: part_off length {po.numel()} != {global_experts * parts + 1}"
        )
    if rows_per_part % TILE_H_V6 or k % TILE_W_V6:
        raise ValueError("hi2v6: MoE rows_per_part and k must be multiples of 16")
    n_rt_full = rows_per_part // TILE_H_V6
    n_kt_full = k // TILE_W_V6
    tc = t["tile_code_id"].reshape(-1)
    to = t["tile_off"].reshape(-1)
    if tc.numel() != global_experts * parts * n_rt_full * n_kt_full:
        raise ValueError(
            f"hi2v6: tile_code_id length {tc.numel()} != "
            f"{global_experts * parts * n_rt_full * n_kt_full}"
        )
    local_experts = len(local_to_global)
    exp_idx = torch.tensor(local_to_global, dtype=torch.int64, device=dev)

    if stage == "w13":
        if parts != 2:
            raise ValueError(f"hi2v6: w13 expects parts=2, got {parts}")
        if (
            lo < 0
            or hi > rows_per_part
            or lo >= hi
            or (lo % TILE_H_V6) != 0
            or (hi % TILE_H_V6) != 0
        ):
            raise ValueError(
                f"hi2v6: w13 slice [{lo}, {hi}) invalid for "
                f"rows_per_part={rows_per_part}"
            )
        rt0, rt1 = lo // TILE_H_V6, hi // TILE_H_V6
        kt0, kt1 = 0, n_kt_full
        r_slice = hi - lo
        col_off = 0
        act_offset = 0
    elif stage == "w2":
        if parts != 1:
            raise ValueError(f"hi2v6: w2 expects parts=1, got {parts}")
        if lo < 0 or hi > k or lo >= hi:
            raise ValueError(f"hi2v6: w2 slice [{lo}, {hi}) invalid for K={k}")
        tile_lo = (lo // rot_in) * rot_in
        tile_hi = ((hi + rot_in - 1) // rot_in) * rot_in
        if tile_hi > k:
            raise ValueError(
                f"hi2v6: aligned w2 slice [{tile_lo}, {tile_hi}) exceeds K={k}"
            )
        rt0, rt1 = 0, n_rt_full
        kt0, kt1 = tile_lo // TILE_W_V6, tile_hi // TILE_W_V6
        r_slice = rows_per_part
        col_off = tile_lo
        act_offset = lo - tile_lo
    else:
        raise ValueError(f"hi2v6: unsupported stage {stage!r}")

    # Row scales are laid out [global_experts, parts, rows_per_part].
    rs_view = t["row_scale"].view(global_experts, parts, rows_per_part)
    rs_sel = rs_view.index_select(0, exp_idx)
    if stage == "w13":
        rs_sel = rs_sel[:, :, lo:hi]
    new_rs = rs_sel.reshape(-1).contiguous()

    # Check uniform-codec fast path across the whole tensor.
    first_cid = int(tc[0].item())
    first_spec = code_spec_v6(first_cid)
    if t["codes"].numel() == tc.numel() * first_spec.n_words and bool(
        (tc == first_cid).all().item()
    ):
        nw = first_spec.n_words
        c_view = t["codes"].view(global_experts, parts, n_rt_full, n_kt_full, nw)
        c_sub = c_view.index_select(0, exp_idx)[:, :, rt0:rt1, kt0:kt1, :].contiguous()
        n_tiles_new = local_experts * parts * (rt1 - rt0) * (kt1 - kt0)
        new_codes = c_sub.reshape(-1)
        new_to = (torch.arange(n_tiles_new + 1, device=dev, dtype=torch.int64) * nw).to(
            torch.int32
        )
        new_tc = torch.full((n_tiles_new,), first_cid, dtype=torch.uint8, device=dev)
    else:
        tile_grid = torch.arange(tc.numel(), device=dev, dtype=torch.int64).view(
            global_experts, parts, n_rt_full, n_kt_full
        )
        sel_idx = (
            tile_grid.index_select(0, exp_idx)[:, :, rt0:rt1, kt0:kt1]
            .reshape(-1)
            .contiguous()
        )
        new_codes, new_to, new_tc = _gather_code_spans(t["codes"], to, tc, sel_idx)

    new_po = (
        torch.arange(local_experts * parts + 1, device=dev, dtype=torch.int64) * r_slice
    ).to(torch.int32)

    out: dict[str, torch.Tensor] = {
        "codes": new_codes,
        "tile_off": new_to,
        "tile_code_id": new_tc,
        "row_scale": new_rs,
        "part_off": new_po,
    }
    slice_indices = [g * parts + p for g in local_to_global for p in range(parts)]
    s_idx_t = torch.tensor(slice_indices, dtype=torch.long, device=dev)
    for key in OPTIONAL_FIELDS_V6:
        val = t.get(key)
        if val is not None and val.numel() > 0:
            if val.ndim == 2 and val.shape[0] == global_experts * parts:
                out[key] = val.index_select(0, s_idx_t).contiguous()
            else:
                out[key] = val.contiguous()
    return out, col_off, act_offset


def unpack_plain8_to_rowmajor_i8(
    codes: torch.Tensor, rows: int, k: int
) -> torch.Tensor:
    """Zero-loop unpack uniform ``plain8`` (``cid=23``) tiles to ``int8[rows, k]``."""
    n_rt = rows // TILE_H_V6
    n_kt = k // TILE_W_V6
    expected = n_rt * n_kt * 64
    if codes.numel() != expected:
        raise ValueError(
            f"hi2v6: plain8 codes len {codes.numel()} != expected {expected}"
        )
    w_i8 = (
        codes.contiguous()
        .view(torch.int8)
        .view(n_rt, n_kt, TILE_H_V6, TILE_W_V6)
        .permute(0, 2, 1, 3)
        .reshape(rows, k)
        .contiguous()
    )
    return w_i8


def repack_u24_soa_v6(
    codes: torch.Tensor, n_slices: int, n_rt: int, n_kt: int, n_words: int
) -> torch.Tensor:
    """Repack uniform AoS ``[S, n_rt, n_kt, W]`` to SoA ``[S, n_rt, W, n_kt]``."""
    expected = n_slices * n_rt * n_kt * n_words
    if codes.numel() != expected:
        raise ValueError(
            f"hi2v6: u24 SoA repack len {codes.numel()} != expected {expected}"
        )
    return (
        codes.contiguous()
        .view(n_slices, n_rt, n_kt, n_words)
        .permute(0, 1, 3, 2)
        .contiguous()
        .reshape(-1)
    )


def pack_cb3_words_v6(
    cb3: torch.Tensor | None,
    default_vals: tuple[int, ...],
    *,
    cb_pct: int = 100,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Pack ``int8[..., 8]`` CB3 table into ``int32[..., 2]`` words."""
    if cb3 is not None and cb3.numel() > 0:
        tab = cb3.to(device=device, dtype=torch.int8)
        if tab.ndim == 1:
            bytes_u8 = tab.contiguous().view(torch.uint8).reshape(2, 4)
            return _pack_bytes_le_i32(bytes_u8).reshape(2).contiguous()
        s_cnt = int(tab.shape[0])
        bytes_u8 = tab.contiguous().view(torch.uint8).reshape(s_cnt, 2, 4)
        return _pack_bytes_le_i32(bytes_u8).reshape(s_cnt, 2).contiguous()

    vals = scale_cb3_table(default_vals, cb_pct)
    tab = torch.tensor(vals, dtype=torch.int8, device=device)
    bytes_u8 = tab.view(torch.uint8).reshape(2, 4)
    return _pack_bytes_le_i32(bytes_u8).reshape(2).contiguous()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HI2 v5.0 (``hi2v5``) pure-PyTorch wire codec, transforms, and reference oracle.

This module intentionally has zero ``vllm`` imports so it can be unit-tested
standalone and used as the reference oracle for the RDNA2 HIP kernels.

Wire format summary (see ``hi2/docs/format-spec-v5.md``):
  * Block-row uniform storage (``ROW_GROUP_V5 = 64`` rows per block):
    - ``codes``: int32 flat words, byte-lane-interleaved in ``{2, 3, 4, 8}`` bits.
    - ``block_off``: int32 ``[G_R + 1]`` cumulative word offsets.
    - ``block_nbits``: uint8 ``[G_R]`` bit width per 64-row block.
    - ``row_scale``: float32 ``[R]`` pre-folded by ``max(|cb_i8|) / 127`` (for 2/3/4b)
      or ``absmax / 127`` (``plain8`` 8b, codes in ``[-127, +127]``, no ``-128``).
    - Optional ``col_scale`` (fp16 ``[K]`` or ``[E, K]`` — forbidden on MoE ``w13``).
    - Optional custom ``cb2`` ``int8[4]``, ``cb3`` ``int8[8]``, ``cb4`` ``int8[16]``
      (normative ``gauss_lm_i8`` or ``uniform_sym_i8`` otherwise).
  * Row tables (unrotated ``int8row``):
    - ``hi2v5_row_i8``: int8 ``[R, K]`` (``-128`` forbidden)
    - ``hi2v5_row_scale``: float16 ``[R]``
  * Activations: FWHT-``{128, 256, 512}`` + sym per-token ``int8`` (``a8_pertok``).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

__all__ = [
    "CODEBOOKS_V5",
    "FIELDS_V5",
    "NBITS_V5",
    "OPTIONAL_FIELDS_V5",
    "QUANT_NBITS_V5",
    "ROW_GROUP_V5",
    "SEED_COL",
    "SEED_ROW",
    "STACK_FIELDS_V5",
    "STACK_GROUPS_V5",
    "SUPPORTED_ROT_IN_V5",
    "SUPPORTED_ROT_OUT_V5",
    "adapt_v5_stack_to_a8_buffers",
    "canonicalize_stack_v5",
    "codebook_i8_v5",
    "dequantize_linear_v5",
    "infer_k_v5",
    "pack_codebooks_i8_v5",
    "reference_linear_v5",
    "reference_moe_v5",
    "rot_activation_1d_v5",
    "slice_linear_v5",
    "slice_stack_v5",
    "to_a8_blane_dense",
    "unpack_codes_v5",
    "unrot_output_1d_v5",
]

ROW_GROUP_V5 = 64
SEED_COL = 0x12345678
SEED_ROW = 0x87654321
_HASH_MUL = 2654435761
QUANT_NBITS_V5 = (2, 3, 4)
NBITS_V5 = (2, 3, 4, 8)
CODEBOOKS_V5 = ("gauss_lm_i8", "uniform_sym_i8")
SUPPORTED_ROT_IN_V5 = (128, 256, 512)
SUPPORTED_ROT_OUT_V5 = (1, 128)

_GAUSS_LM_I8: dict[int, tuple[int, ...]] = {
    2: (-127, -48, 48, 127),
    3: (-127, -79, -46, -15, 15, 46, 79, 127),
    4: (
        -127,
        -99,
        -77,
        -60,
        -45,
        -32,
        -19,
        -6,
        6,
        19,
        32,
        45,
        60,
        77,
        99,
        127,
    ),
}
_UNIFORM_DELTA = {2: 0.9957, 3: 0.5860, 4: 0.3352}

FIELDS_V5 = ("codes", "block_off", "block_nbits", "row_scale")
OPTIONAL_FIELDS_V5 = ("col_scale", "cb2", "cb3", "cb4", "cb2_i8", "cb3_i8", "cb4_i8")
STACK_FIELDS_V5 = FIELDS_V5 + OPTIONAL_FIELDS_V5 + ("part_off",)

STACK_GROUPS_V5: dict[str, tuple[str, int]] = {
    "gate_up": ("w13", 2),
    "down": ("w2", 1),
}


def _get_cb(t: dict[str, Any], nb: int) -> torch.Tensor | None:
    """Return optional int8 codebook for bit width ``nb`` (``cb{nb}_i8``/``cb{nb}``)."""
    for key in (f"cb{nb}_i8", f"cb{nb}"):
        val = t.get(key)
        if val is not None and val.numel() > 0:
            return val
    return None


def row_words_v5(k: int, nbits: int) -> int:
    if nbits not in NBITS_V5:
        raise ValueError(f"hi2v5: unsupported nbits={nbits}")
    if (k * nbits) % 32:
        raise ValueError(f"hi2v5: K={k} * nbits={nbits} not divisible by 32")
    return (k * nbits) // 32


def codebook_i8_v5(
    nbits: int,
    kind: str = "gauss_lm_i8",
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    if nbits not in QUANT_NBITS_V5:
        raise ValueError(
            f"hi2v5: codebook nbits must be in {QUANT_NBITS_V5}, got {nbits}"
        )
    if kind not in CODEBOOKS_V5:
        raise ValueError(f"hi2v5: codebook must be in {CODEBOOKS_V5}, got {kind!r}")
    if kind == "gauss_lm_i8":
        return torch.tensor(_GAUSS_LM_I8[nbits], dtype=torch.int8, device=device)
    k = 1 << nbits
    raw = (torch.arange(k, dtype=torch.float64) - (k - 1) / 2.0) * _UNIFORM_DELTA[nbits]
    max_abs = float(raw.abs().max().clamp_min(1e-12))
    return (
        (raw / max_abs * 127.0)
        .round()
        .clamp(-127.0, 127.0)
        .to(dtype=torch.int8, device=device)
    )


def _unpack_bytes_le(words: torch.Tensor) -> torch.Tensor:
    u = words.to(torch.int64) & 0xFFFFFFFF
    return torch.stack([(u >> (8 * b)) & 0xFF for b in range(4)], dim=-1)


def _pack_bytes_le_i32(b4: torch.Tensor) -> torch.Tensor:
    u = b4.to(torch.int64) & 0xFF
    w = u[..., 0] | (u[..., 1] << 8) | (u[..., 2] << 16) | (u[..., 3] << 24)
    return torch.where(w >= (1 << 31), w - (1 << 32), w).to(torch.int32)


def from_sm3(sm: torch.Tensor) -> torch.Tensor:
    sign = (sm >> 2) & 0x1
    mag = sm & 0x3
    return torch.where(sign != 0, 3 - mag, 4 + mag)


def unpack_codes_v5(words: torch.Tensor, nbits: int) -> torch.Tensor:
    """Unpack byte-lane-interleaved ``hi2v5`` words back into uint8/int8 codes."""
    if nbits not in NBITS_V5:
        raise ValueError(f"hi2v5: nbits must be in {NBITS_V5}, got {nbits}")
    nw = words.shape[-1]
    if nbits == 2:
        lanes = _unpack_bytes_le(words)
        qs = torch.stack([(lanes >> (2 * q)) & 0x3 for q in range(4)], dim=-2)
        return qs.reshape(*words.shape[:-1], nw * 16).to(torch.uint8)
    if nbits == 3:
        if nw % 3:
            raise ValueError(f"hi2v5: {nw} words is not a multiple of 3 for 3-bit")
        g = nw // 3
        grp = words.reshape(*words.shape[:-1], g, 3)
        b0 = _unpack_bytes_le(grp[..., 0])
        b1 = _unpack_bytes_le(grp[..., 1])
        b2 = _unpack_bytes_le(grp[..., 2])
        q0 = b0 & 0x7
        q1 = (b0 >> 3) & 0x7
        q2 = ((b0 >> 6) & 0x3) | ((b1 & 0x1) << 2)
        q3 = (b1 >> 1) & 0x7
        q4 = (b1 >> 4) & 0x7
        q5 = ((b1 >> 7) & 0x1) | ((b2 & 0x3) << 1)
        q6 = (b2 >> 2) & 0x7
        q7 = (b2 >> 5) & 0x7
        sm = torch.stack([q0, q1, q2, q3, q4, q5, q6, q7], dim=-2)
        return from_sm3(sm).reshape(*words.shape[:-1], g * 32).to(torch.uint8)
    if nbits == 4:
        lanes = _unpack_bytes_le(words)
        qs = torch.stack([lanes & 0xF, (lanes >> 4) & 0xF], dim=-2)
        return qs.reshape(*words.shape[:-1], nw * 8).to(torch.uint8)
    lanes = _unpack_bytes_le(words)
    signed = torch.where(lanes >= 128, lanes - 256, lanes)
    if int(signed.min()) < -127:
        raise ValueError("hi2v5: plain8 payload contains invalid -128 byte")
    return signed.reshape(*words.shape[:-1], nw * 4).to(torch.int8)


def pack_codes_v5(codes: torch.Tensor, nbits: int) -> torch.Tensor:
    """Pack uint8 (2/3/4b) or int8 (8b plain8) codes into byte-lane ``int32`` words."""
    if nbits not in NBITS_V5:
        raise ValueError(f"hi2v5: nbits must be in {NBITS_V5}, got {nbits}")
    k = codes.shape[-1]
    if (k * nbits) % 32:
        raise ValueError(f"hi2v5: K={k} * nbits={nbits} not divisible by 32")
    if nbits == 8:
        c_i64 = codes.to(torch.int64)
        if int(c_i64.min()) < -127 or int(c_i64.max()) > 127:
            raise ValueError("hi2v5: plain8 codes must lie in [-127, +127]")
        return _pack_bytes_le_i32((c_i64 & 0xFF).reshape(*codes.shape[:-1], k // 4, 4))
    if nbits == 4:
        c = codes.to(torch.int64).reshape(*codes.shape[:-1], k // 8, 2, 4)
        return _pack_bytes_le_i32(c[..., 0, :] | (c[..., 1, :] << 4))
    if nbits == 2:
        c = codes.to(torch.int64).reshape(*codes.shape[:-1], k // 16, 4, 4)
        return _pack_bytes_le_i32(
            c[..., 0, :]
            | (c[..., 1, :] << 2)
            | (c[..., 2, :] << 4)
            | (c[..., 3, :] << 6)
        )
    # 3-bit sign-magnitude interleaved across (w0, w1, w2)
    c = codes.to(torch.int64)
    sign = (c < 4).to(torch.int64)
    mag = torch.where(sign != 0, 3 - c, c - 4)
    sm = ((sign << 2) | mag).reshape(*codes.shape[:-1], k // 32, 8, 4)
    q = [sm[..., j, :] for j in range(8)]
    b0 = q[0] | (q[1] << 3) | ((q[2] & 0x3) << 6)
    b1 = (q[2] >> 2) | (q[3] << 1) | (q[4] << 4) | ((q[5] & 0x1) << 7)
    b2 = (q[5] >> 1) | (q[6] << 2) | (q[7] << 5)
    return torch.stack(
        [_pack_bytes_le_i32(b0), _pack_bytes_le_i32(b1), _pack_bytes_le_i32(b2)],
        dim=-1,
    ).reshape(*codes.shape[:-1], (k * 3) // 32)


def _pw_sgn(length: int, seed: int, off: int, device: torch.device) -> torch.Tensor:
    idx = (torch.arange(length, dtype=torch.int64, device=device) + off) & 0xFFFFFFFF
    h = ((int(seed) ^ idx) * _HASH_MUL) & 0xFFFFFFFF
    return torch.where((h >> 31) != 0, -1.0, 1.0).to(torch.float64)


def _fwht_tile_oracle(x: torch.Tensor, tile: int) -> torch.Tensor:
    orig = x.shape
    z = x.reshape(-1, tile).to(torch.float64)
    n = 1
    while n < tile:
        z = z.view(-1, tile // (2 * n), 2, n)
        a = z[:, :, 0, :]
        b = z[:, :, 1, :]
        z = torch.stack([a + b, a - b], dim=2).reshape(-1, tile)
        n *= 2
    return (z * (1.0 / math.sqrt(tile))).reshape(orig)


def rot_activation_1d_v5(
    x: torch.Tensor,
    col_scale: torch.Tensor | None = None,
    *,
    rot_in: int = 128,
    col_seed: int = SEED_COL,
    col_off: int = 0,
) -> torch.Tensor:
    if rot_in not in SUPPORTED_ROT_IN_V5:
        raise ValueError(f"hi2v5: rot_in={rot_in} not in {SUPPORTED_ROT_IN_V5}")
    xd = x.to(torch.float64)
    if col_scale is not None and col_scale.numel() > 0:
        xd = xd / col_scale.to(xd.device, dtype=torch.float64)
    sgn = _pw_sgn(xd.shape[-1], col_seed, col_off, xd.device)
    return _fwht_tile_oracle(xd * sgn, rot_in)


def unrot_output_1d_v5(
    y: torch.Tensor,
    *,
    rot_out: int = 1,
    row_seed: int = SEED_ROW,
    row_off: int = 0,
) -> torch.Tensor:
    if rot_out == 1:
        return y
    if rot_out not in SUPPORTED_ROT_OUT_V5:
        raise ValueError(f"hi2v5: rot_out={rot_out} not in {SUPPORTED_ROT_OUT_V5}")
    yd = y.to(torch.float64)
    sgn = _pw_sgn(yd.shape[-1], row_seed, row_off, yd.device)
    return _fwht_tile_oracle(yd, rot_out) * sgn


def quantize_activation_a8_pertok(
    x_rot: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric int8 quantization: returns ``(x_i8, x_sc [..., 1])``."""
    xf = x_rot.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    sc = amax / 127.0
    inv = torch.where(amax > 0, 127.0 / amax.clamp_min(1e-30), torch.zeros_like(amax))
    q = torch.round(xf * inv).clamp(-127, 127).to(torch.int8)
    return q, sc


def infer_k_v5(block_off: torch.Tensor, block_nbits: torch.Tensor, r: int) -> int:
    bn0 = int(block_nbits[0])
    br0 = min(ROW_GROUP_V5, r)
    words0 = int(block_off[1]) - int(block_off[0])
    return (words0 // br0) * 32 // bn0


def slice_linear_v5(
    t: dict[str, torch.Tensor],
    *,
    r_lo: int | None = None,
    r_hi: int | None = None,
    k_lo: int | None = None,
    k_hi: int | None = None,
    rot_in: int = 128,
) -> dict[str, torch.Tensor]:
    """Slice a dense ``HI2V5`` tensor along output rows (% 64) or K columns."""
    r = int(t["row_scale"].numel())
    bo = t["block_off"].to(torch.int64)
    bn = t["block_nbits"].to(torch.uint8)
    k = infer_k_v5(bo, bn, r)
    r0 = 0 if r_lo is None else int(r_lo)
    r1 = r if r_hi is None else int(r_hi)
    c0 = 0 if k_lo is None else int(k_lo)
    c1 = k if k_hi is None else int(k_hi)
    if r0 == 0 and r1 == r and c0 == 0 and c1 == k:
        return dict(t)
    if r0 < 0 or r1 > r or r0 >= r1:
        raise ValueError(f"hi2v5: invalid row slice [{r0}, {r1}) for R={r}")
    if r0 % ROW_GROUP_V5 != 0:
        raise ValueError(f"hi2v5: r_lo={r0} must be a multiple of {ROW_GROUP_V5}")
    if r1 != r and r1 % ROW_GROUP_V5 != 0:
        raise ValueError(
            f"hi2v5: r_hi={r1} must be a multiple of {ROW_GROUP_V5} or R={r}"
        )
    if c0 % rot_in != 0 or c1 % rot_in != 0 or c0 < 0 or c1 > k or c0 >= c1:
        raise ValueError(f"hi2v5: col slice [{c0}, {c1}) must align to rot_in={rot_in}")

    g0 = r0 // ROW_GROUP_V5
    g1 = math.ceil(r1 / ROW_GROUP_V5)
    bn_sub = bn[g0:g1].contiguous()
    codes = t["codes"].reshape(-1)
    bo_new = [0]
    pieces: list[torch.Tensor] = []
    for g in range(g0, g1):
        nb = int(bn[g])
        gr0 = g * ROW_GROUP_V5
        gr1 = min(r, gr0 + ROW_GROUP_V5)
        br = gr1 - gr0
        wr_full = row_words_v5(k, nb)
        blk = codes[int(bo[g]) : int(bo[g + 1])].reshape(br, wr_full)
        if c0 != 0 or c1 != k:
            w_lo = (c0 * nb) // 32
            w_hi = (c1 * nb) // 32
            blk = blk[:, w_lo:w_hi]
        blk_flat = blk.contiguous().reshape(-1)
        pieces.append(blk_flat)
        bo_new.append(bo_new[-1] + int(blk_flat.numel()))

    out = {
        "codes": torch.cat(pieces) if pieces else codes.new_empty(0),
        "block_off": torch.tensor(bo_new, dtype=torch.int32, device=codes.device),
        "block_nbits": bn_sub,
        "row_scale": t["row_scale"][r0:r1].contiguous(),
    }
    if t.get("col_scale") is not None and t["col_scale"].numel() > 0:
        out["col_scale"] = t["col_scale"][c0:c1].contiguous()
    for nb in QUANT_NBITS_V5:
        cb = _get_cb(t, nb)
        if cb is not None:
            out[f"cb{nb}"] = cb.contiguous()
    return out


def canonicalize_stack_v5(t: dict[str, Any]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {
        "codes": t["codes"].reshape(-1).to(torch.int32).contiguous(),
        "block_off": t["block_off"].reshape(-1).to(torch.int64).to(torch.int32),
        "block_nbits": t["block_nbits"].reshape(-1).to(torch.uint8).contiguous(),
        "row_scale": t["row_scale"].reshape(-1).to(torch.float32).contiguous(),
        "part_off": t["part_off"].reshape(-1).to(torch.int64).to(torch.int32),
    }
    if t.get("col_scale") is not None:
        cs = t["col_scale"]
        out["col_scale"] = cs.reshape(cs.shape[0], -1).to(torch.float16).contiguous()
    for nb in QUANT_NBITS_V5:
        cb = _get_cb(t, nb)
        if cb is not None:
            n_lvl = 1 << nb
            if cb.ndim == 2:
                out[f"cb{nb}"] = cb.reshape(-1, n_lvl).to(torch.int8).contiguous()
            else:
                out[f"cb{nb}"] = cb.reshape(n_lvl).to(torch.int8).contiguous()
    return out


def slice_stack_v5(
    t: dict[str, torch.Tensor],
    stage: str,
    *,
    parts: int,
    rows_per_part: int,
    k: int,
    lo: int,
    hi: int,
    experts: int,
    rot_in: int = 128,
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Slice a stacked ``hi2v5`` MoE container for a TP rank."""
    po = t["part_off"].to(torch.int64)
    bo = t["block_off"].to(torch.int64)
    bn = t["block_nbits"].to(torch.uint8)
    codes = t["codes"].reshape(-1)
    rs = t["row_scale"]
    if po.numel() != experts * parts + 1:
        raise ValueError(
            f"hi2v5: part_off length {po.numel()} != {experts * parts + 1}"
        )
    actual_rpp = int(po[1] - po[0])
    if actual_rpp != rows_per_part:
        raise ValueError(
            f"hi2v5: {stage} rows_per_part={actual_rpp} != {rows_per_part}"
        )

    blocks_per_part = math.ceil(rows_per_part / ROW_GROUP_V5)
    total_parts = experts * parts

    if stage == "w13":
        if lo == 0 and hi == rows_per_part:
            return dict(t), 0, 0
        if lo % ROW_GROUP_V5 != 0:
            raise ValueError(
                f"hi2v5: w13 TP slice lo={lo} must align to {ROW_GROUP_V5}"
            )
        if hi != rows_per_part and hi % ROW_GROUP_V5 != 0:
            raise ValueError(
                f"hi2v5: w13 TP slice hi={hi} must align to {ROW_GROUP_V5}"
            )
        g_lo = lo // ROW_GROUP_V5
        g_hi = math.ceil(hi / ROW_GROUP_V5)
        nrows = hi - lo
        c_chunks, rs_chunks, bn_chunks, bo_parts = [], [], [], [0]
        off = 0
        for p_idx in range(total_parts):
            r0_p = int(po[p_idx])
            g_base = p_idx * blocks_per_part
            for g_l in range(g_lo, g_hi):
                g = g_base + g_l
                c0_w, c1_w = int(bo[g]), int(bo[g + 1])
                c_chunks.append(codes[c0_w:c1_w])
                off += c1_w - c0_w
                bo_parts.append(off)
                bn_chunks.append(bn[g : g + 1])
            rs_chunks.append(rs[r0_p + lo : r0_p + hi])
        out: dict[str, torch.Tensor] = {
            "codes": torch.cat(c_chunks),
            "block_off": torch.tensor(bo_parts, dtype=torch.int32, device=codes.device),
            "block_nbits": torch.cat(bn_chunks),
            "row_scale": torch.cat(rs_chunks),
            "part_off": torch.cumsum(
                torch.tensor(
                    [0] + [nrows] * total_parts, dtype=torch.int64, device=codes.device
                ),
                0,
            ).to(torch.int32),
        }
        if t.get("col_scale") is not None:
            out["col_scale"] = t["col_scale"].contiguous()
        for nb in QUANT_NBITS_V5:
            cb = _get_cb(t, nb)
            if cb is not None:
                out[f"cb{nb}"] = cb.contiguous()
        return out, 0, 0

    if stage != "w2":
        raise ValueError(f"hi2v5: unknown stage {stage!r}")
    tile_lo = (lo // rot_in) * rot_in
    tile_hi = ((hi + rot_in - 1) // rot_in) * rot_in
    col_off = tile_lo
    act_offset = lo - tile_lo
    if tile_lo == 0 and tile_hi == k:
        return dict(t), col_off, act_offset

    c_chunks, bn_sub_l, bo_parts = [], [], [0]
    off = 0
    for p_idx in range(total_parts):
        g_base = p_idx * blocks_per_part
        for g_l in range(blocks_per_part):
            g = g_base + g_l
            nb = int(bn[g])
            br = min(ROW_GROUP_V5, rows_per_part - g_l * ROW_GROUP_V5)
            wr = row_words_v5(k, nb)
            blk = codes[int(bo[g]) : int(bo[g + 1])].reshape(br, wr)
            w_lo = (tile_lo * nb) // 32
            w_hi = (tile_hi * nb) // 32
            sub = blk[:, w_lo:w_hi].contiguous().reshape(-1)
            c_chunks.append(sub)
            off += int(sub.numel())
            bo_parts.append(off)
            bn_sub_l.append(bn[g : g + 1])
    out = {
        "codes": torch.cat(c_chunks),
        "block_off": torch.tensor(bo_parts, dtype=torch.int32, device=codes.device),
        "block_nbits": torch.cat(bn_sub_l),
        "row_scale": rs.contiguous(),
        "part_off": t["part_off"].to(torch.int32).contiguous(),
    }
    if t.get("col_scale") is not None:
        out["col_scale"] = t["col_scale"][:, tile_lo:tile_hi].contiguous()
    for nb in QUANT_NBITS_V5:
        cb = _get_cb(t, nb)
        if cb is not None:
            out[f"cb{nb}"] = cb.contiguous()
    return out, col_off, act_offset


def select_experts_stack_v5(
    t: dict[str, torch.Tensor],
    local_to_global: list[int],
    *,
    parts: int,
    rows_per_part: int,
    global_experts: int,
) -> dict[str, torch.Tensor]:
    """Extract only the ``local_to_global`` experts from a stacked HI2 v5 dict."""
    if local_to_global == list(range(global_experts)):
        return t

    po = t["part_off"].to(torch.int64)
    bo = t["block_off"].to(torch.int64)
    bn = t["block_nbits"].to(torch.uint8)
    codes = t["codes"].reshape(-1)
    rs = t["row_scale"]
    if po.numel() != global_experts * parts + 1:
        raise ValueError(
            f"hi2v5: part_off length {po.numel()} != {global_experts * parts + 1}"
        )
    actual_rpp = int(po[1] - po[0])
    if actual_rpp != rows_per_part:
        raise ValueError(f"hi2v5: rows_per_part={actual_rpp} != {rows_per_part}")

    blocks_per_part = math.ceil(rows_per_part / ROW_GROUP_V5)
    c_chunks: list[torch.Tensor] = []
    bn_chunks: list[torch.Tensor] = []
    rs_chunks: list[torch.Tensor] = []
    bo_parts: list[int] = [0]
    slice_indices: list[int] = []
    off = 0
    for g_id in local_to_global:
        for pt in range(parts):
            p_idx = g_id * parts + pt
            slice_indices.append(p_idx)
            g_start = p_idx * blocks_per_part
            g_end = g_start + blocks_per_part
            w_start = int(bo[g_start])
            w_end = int(bo[g_end])
            c_chunks.append(codes[w_start:w_end])
            for g in range(g_start + 1, g_end + 1):
                bo_parts.append(off + (int(bo[g]) - w_start))
            off += w_end - w_start
            bn_chunks.append(bn[g_start:g_end])
            rs_chunks.append(rs[int(po[p_idx]) : int(po[p_idx + 1])])

    local_slices = len(local_to_global) * parts
    out: dict[str, torch.Tensor] = {
        "codes": torch.cat(c_chunks).contiguous() if c_chunks else codes.new_empty(0),
        "block_off": torch.tensor(bo_parts, dtype=torch.int32, device=codes.device),
        "block_nbits": torch.cat(bn_chunks).contiguous(),
        "row_scale": torch.cat(rs_chunks).contiguous(),
        "part_off": torch.cumsum(
            torch.tensor(
                [0] + [rows_per_part] * local_slices,
                dtype=torch.int64,
                device=codes.device,
            ),
            0,
        ).to(torch.int32),
    }
    if t.get("col_scale") is not None:
        idx_t = torch.tensor(
            local_to_global, dtype=torch.long, device=t["col_scale"].device
        )
        out["col_scale"] = t["col_scale"].index_select(0, idx_t).contiguous()
    for nb in QUANT_NBITS_V5:
        cb = _get_cb(t, nb)
        if cb is not None:
            if cb.ndim == 2:
                s_idx_t = torch.tensor(
                    slice_indices, dtype=torch.long, device=cb.device
                )
                out[f"cb{nb}"] = cb.index_select(0, s_idx_t).contiguous()
            else:
                out[f"cb{nb}"] = cb.contiguous()
    return out


def slice_stack_v5_ep(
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
    """Slice a stacked ``hi2v5`` MoE container for an EP+TP rank."""
    selected = select_experts_stack_v5(
        t,
        local_to_global,
        parts=parts,
        rows_per_part=rows_per_part,
        global_experts=global_experts,
    )
    return slice_stack_v5(
        selected,
        stage,
        parts=parts,
        rows_per_part=rows_per_part,
        k=k,
        lo=lo,
        hi=hi,
        experts=len(local_to_global),
        rot_in=rot_in,
    )


def pack_codebooks_i8_v5(
    cb2: torch.Tensor | None,
    cb3: torch.Tensor | None,
    cb4: torch.Tensor | None,
    device: torch.device | str,
    *,
    codebook: str = "gauss_lm_i8",
) -> dict[str, torch.Tensor]:
    """Pack ``int8`` codebooks into 32-bit words for ``sdot4``/``v_perm_b32``.

    Supports 1-D ``(2**nb,)`` codebooks (returning ``(words,)``) as well as 2-D
    per-slice ``(S, 2**nb)`` stacked codebooks (returning ``(S,)`` for 2-bit or
    ``(S, words)`` for 3/4-bit).
    """
    raw = {2: cb2, 3: cb3, 4: cb4}
    out: dict[str, torch.Tensor] = {}
    perm3 = torch.tensor([4, 5, 6, 7, 3, 2, 1, 0], device=device)
    for nb in QUANT_NBITS_V5:
        n_lvl = 1 << nb
        src = raw[nb]
        if src is not None and src.ndim == 2:
            s_cnt = int(src.shape[0])
            tab = src.to(device=device, dtype=torch.int8).reshape(s_cnt, n_lvl)
            if nb == 3:
                tab = tab[:, perm3]
            bytes_u8 = tab.contiguous().view(torch.uint8).reshape(s_cnt, n_lvl // 4, 4)
            words = _pack_bytes_le_i32(bytes_u8)
            out[f"cb{nb}_i8"] = (
                words.reshape(s_cnt).contiguous()
                if nb == 2
                else words.reshape(s_cnt, n_lvl // 4).contiguous()
            )
            continue

        tab = (
            codebook_i8_v5(nb, kind=codebook, device=device)
            if (src is None or src.numel() == 0)
            else src.to(device=device, dtype=torch.int8).reshape(n_lvl)
        )
        bytes_u8 = (
            (tab[perm3] if nb == 3 else tab)
            .contiguous()
            .view(torch.uint8)
            .reshape(n_lvl // 4, 4)
        )
        words = _pack_bytes_le_i32(bytes_u8)
        out[f"cb{nb}_i8"] = words.reshape(n_lvl // 4).contiguous()
    return out


def to_a8_blane_dense(
    t: dict[str, torch.Tensor],
    *,
    codebook: str = "gauss_lm_i8",
) -> dict[str, torch.Tensor]:
    """Move dense ``hi2v5`` buffers + packed codebooks onto target device."""
    codes = t["codes"].reshape(-1).to(torch.int32).contiguous()
    dev = codes.device
    bo = t["block_off"].reshape(-1).to(device=dev, dtype=torch.int32).contiguous()
    bn = t["block_nbits"].reshape(-1).to(device=dev, dtype=torch.uint8).contiguous()
    rs = t["row_scale"].reshape(-1).to(device=dev, dtype=torch.float32).contiguous()
    cbs = pack_codebooks_i8_v5(
        _get_cb(t, 2), _get_cb(t, 3), _get_cb(t, 4), dev, codebook=codebook
    )
    out = {
        "codes": codes,
        "block_off": bo,
        "block_nbits": bn,
        "row_scale": rs,
        **cbs,
    }
    if t.get("col_scale") is not None and t["col_scale"].numel() > 0:
        out["col_scale"] = (
            t["col_scale"].to(device=dev, dtype=torch.float16).contiguous()
        )
    return out


def adapt_v5_stack_to_a8_buffers(
    t: dict[str, torch.Tensor],
    *,
    codebook: str = "gauss_lm_i8",
) -> dict[str, torch.Tensor]:
    """Adapt stacked ``hi2v5`` MoE (2/3/4b ``R_GROUP=64``) to ``hi2_rdna2`` A8 buffers.

    Zero quantization conversion needed: ``hi2v5`` byte-lane codes and ``int8``
    codebooks + ``float32 row_scale`` map verbatim into ``kcodes_i8`` / ``row_scale_i8``
    for ``hi2_moe_forward_a8_rdna2``.
    """
    codes = t["codes"].contiguous()
    dev = codes.device
    bo = t["block_off"].to(torch.int64).tolist()
    bn = t["block_nbits"].to(torch.int64).tolist()
    po = t["part_off"].to(torch.int64).tolist()
    rs = t["row_scale"].to(device=dev, dtype=torch.float32).contiguous()

    total_slices = len(po) - 1
    rows_per_part = po[1] - po[0]
    blocks_per_part = math.ceil(rows_per_part / ROW_GROUP_V5)
    if len(bn) != total_slices * blocks_per_part:
        raise ValueError(
            f"hi2v5 stack: block_nbits len {len(bn)} != "
            f"{total_slices * blocks_per_part}"
        )
    k = infer_k_v5(t["block_off"], t["block_nbits"], int(po[-1]))
    ng3, nw4, nw2 = k // 32, k // 8, k // 16

    # Expand block_nbits -> per-row nbits (reject plain8 inside routed MoE stack)
    bn_t = t["block_nbits"].to(device=dev, dtype=torch.int64)
    if bool((bn_t == 8).any()):
        raise ValueError(
            "hi2v5: plain8 (8-bit) blocks inside routed MoE experts are unsupported"
        )

    # Group rows per slice into [nb==3 | nb==4 | nb==2]
    row_nb_parts = []
    for s in range(total_slices):
        g_base = s * blocks_per_part
        for g_l in range(blocks_per_part):
            br = min(ROW_GROUP_V5, rows_per_part - g_l * ROW_GROUP_V5)
            row_nb_parts.append(bn_t[g_base + g_l].expand(br))
    row_nb = torch.cat(row_nb_parts)
    pri = torch.where(row_nb == 3, 0, torch.where(row_nb == 4, 1, 2)).view(
        total_slices, rows_per_part
    )
    local_perm = torch.argsort(pri, dim=1, stable=True)
    po_t = t["part_off"].to(device=dev, dtype=torch.int64)
    global_perm = (po_t[:-1].unsqueeze(1) + local_perm).reshape(-1)
    row_id = local_perm.reshape(-1).to(torch.uint16).contiguous()
    row_scale_i8 = rs[global_perm].contiguous()

    c3_l = (pri == 0).sum(dim=1, dtype=torch.int32)
    c4_l = (pri == 1).sum(dim=1, dtype=torch.int32)
    c2_l = (pri == 2).sum(dim=1, dtype=torch.int32)
    width_off = torch.stack(
        [torch.zeros_like(c3_l), c3_l, c3_l + c4_l, c3_l + c4_l + c2_l], dim=1
    ).contiguous()

    # Fast uniform 4-bit path (the 4bpw default) vs mixed-width scatter into kcodes_i8
    wo_list = width_off.tolist()
    bucket_off_rows: list[list[int]] = []
    off = 0
    for s in range(total_slices):
        c3, c4, c2 = (
            wo_list[s][1],
            wo_list[s][2] - wo_list[s][1],
            wo_list[s][3] - wo_list[s][2],
        )
        w3 = ng3 * 3 * ((c3 + 3) & ~3)
        w4 = nw4 * ((c4 + 3) & ~3)
        w2 = nw2 * ((c2 + 3) & ~3)
        bucket_off_rows.append([off, off + w3, off + w3 + w4, off + w3 + w4 + w2])
        off += w3 + w4 + w2

    kcodes_i8 = torch.zeros(off, dtype=torch.int32, device=dev)
    all_4b = bool((bn_t == 4).all())
    if all_4b and (rows_per_part % 4 == 0):
        c4_p = (rows_per_part + 3) & ~3
        kcodes_i8.view(total_slices, c4_p, nw4)[:, :rows_per_part, :] = codes.view(
            total_slices, rows_per_part, nw4
        )
        # Transpose [total_slices, c4_p, nw4] -> [total_slices, nw4, c4_p]
        kcodes_i8 = (
            kcodes_i8.view(total_slices, c4_p, nw4)
            .transpose(1, 2)
            .contiguous()
            .reshape(-1)
        )
    else:
        for s in range(total_slices):
            g_base = s * blocks_per_part
            # Gather uncompressed rows per block in slice order
            rows_3, rows_4, rows_2 = [], [], []
            for g_l in range(blocks_per_part):
                g = g_base + g_l
                nb = bn[g]
                br = min(ROW_GROUP_V5, rows_per_part - g_l * ROW_GROUP_V5)
                wr = row_words_v5(k, nb)
                blk = codes[bo[g] : bo[g + 1]].reshape(br, wr)
                if nb == 3:
                    rows_3.append(blk)
                elif nb == 4:
                    rows_4.append(blk)
                else:
                    rows_2.append(blk)
            b0, b1, b2, b3 = bucket_off_rows[s]
            c3, c4, c2 = (
                wo_list[s][1],
                wo_list[s][2] - wo_list[s][1],
                wo_list[s][3] - wo_list[s][2],
            )
            if c3 > 0:
                c3_p = (c3 + 3) & ~3
                m3 = torch.cat(rows_3, dim=0).view(c3, ng3, 3)
                kcodes_i8[b0:b1].view(ng3, 3, c3_p)[:, :, :c3].copy_(
                    m3.permute(1, 2, 0)
                )
            if c4 > 0:
                c4_p = (c4 + 3) & ~3
                m4 = torch.cat(rows_4, dim=0)
                kcodes_i8[b1:b2].view(nw4, c4_p)[:, :c4].copy_(m4.transpose(0, 1))
            if c2 > 0:
                c2_p = (c2 + 3) & ~3
                m2 = torch.cat(rows_2, dim=0)
                kcodes_i8[b2:b3].view(nw2, c2_p)[:, :c2].copy_(m2.transpose(0, 1))

    for nb in QUANT_NBITS_V5:
        cb = _get_cb(t, nb)
        if cb is not None and cb.ndim == 2 and cb.shape[0] != total_slices:
            raise ValueError(
                f"hi2v5 stack: cb{nb} slice count {cb.shape[0]} != {total_slices}"
            )
    cbs = pack_codebooks_i8_v5(
        _get_cb(t, 2), _get_cb(t, 3), _get_cb(t, 4), dev, codebook=codebook
    )
    cb2_i8 = (
        cbs["cb2_i8"].contiguous()
        if cbs["cb2_i8"].numel() == total_slices
        else cbs["cb2_i8"].reshape(1).expand(total_slices).contiguous()
    )
    cb3_i8 = (
        cbs["cb3_i8"].contiguous()
        if cbs["cb3_i8"].ndim == 2
        else cbs["cb3_i8"].unsqueeze(0).expand(total_slices, 2).contiguous()
    )
    cb4_i8 = (
        cbs["cb4_i8"].contiguous()
        if cbs["cb4_i8"].ndim == 2
        else cbs["cb4_i8"].unsqueeze(0).expand(total_slices, 4).contiguous()
    )
    out = {
        "kcodes_i8": kcodes_i8.contiguous(),
        "bucket_off": torch.tensor(bucket_off_rows, dtype=torch.int32, device=dev),
        "row_scale_i8": row_scale_i8,
        "part_off": t["part_off"].to(device=dev, dtype=torch.int32).contiguous(),
        "row_id": row_id,
        "width_off": width_off,
        "cb2_i8": cb2_i8,
        "cb3_i8": cb3_i8,
        "cb4_i8": cb4_i8,
    }
    if t.get("col_scale") is not None:
        out["col_scale"] = (
            t["col_scale"].to(device=dev, dtype=torch.float16).contiguous()
        )
    return out


def dequantize_linear_v5(
    t: dict[str, torch.Tensor],
    *,
    codebook: str = "gauss_lm_i8",
    r_override: int | None = None,
) -> torch.Tensor:
    """Dequantize a ``hi2v5`` container into ``[R, K]`` float32 stored weight."""
    bo = t["block_off"].to(torch.int64).tolist()
    bn = t["block_nbits"].to(torch.int64).tolist()
    rs = t["row_scale"].to(torch.float32)
    r = int(rs.numel()) if r_override is None else int(r_override)
    k = infer_k_v5(t["block_off"], t["block_nbits"], r)
    codes = t["codes"].reshape(-1)
    dev = codes.device
    w_rot = torch.empty((r, k), dtype=torch.float32, device=dev)
    cb_cache = {
        nb: codebook_i8_v5(nb, codebook, dev).float()
        if (cb := _get_cb(t, nb)) is None
        else cb.to(dev, dtype=torch.float32)
        for nb in QUANT_NBITS_V5
    }
    for g, nb in enumerate(bn):
        r0 = g * ROW_GROUP_V5
        br = min(ROW_GROUP_V5, r - r0)
        wr = row_words_v5(k, nb)
        raw_c = unpack_codes_v5(codes[bo[g] : bo[g + 1]].reshape(br, wr), nb)
        qv = raw_c.float() if nb == 8 else cb_cache[nb][raw_c.to(torch.int64)]
        w_rot[r0 : r0 + br] = rs[r0 : r0 + br].unsqueeze(-1) * qv
    return w_rot


def reference_linear_v5(
    x: torch.Tensor,
    t: dict[str, torch.Tensor],
    *,
    codebook: str = "gauss_lm_i8",
    rot_in: int = 128,
    rot_out: int = 1,
    col_seed: int = SEED_COL,
    row_seed: int = SEED_ROW,
    col_off: int = 0,
    row_off: int = 0,
    act_mode: str = "a8_pertok",
) -> torch.Tensor:
    cs = t.get("col_scale")
    x_rot = rot_activation_1d_v5(
        x, cs, rot_in=rot_in, col_seed=col_seed, col_off=col_off
    )
    if act_mode == "a8_pertok":
        xq, x_sc = quantize_activation_a8_pertok(x_rot)
        xr = xq.float() * x_sc
    else:
        xr = x_rot.float()
    w = dequantize_linear_v5(t, codebook=codebook)
    y = F.linear(xr, w)
    if rot_out > 1:
        y = unrot_output_1d_v5(
            y, rot_out=rot_out, row_seed=row_seed, row_off=row_off
        ).float()
    return y.to(torch.float16)


def reference_moe_v5(
    x: torch.Tensor,
    w13_stack: dict[str, torch.Tensor],
    w2_stack: dict[str, torch.Tensor],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    codebook: str = "gauss_lm_i8",
    rot_in: int = 128,
    rot_out_w2: int = 1,
    act_mode: str = "a8_pertok",
) -> torch.Tensor:
    tokens, hidden = x.shape
    num_experts = int(w2_stack["part_off"].numel()) - 1
    out = torch.zeros((tokens, hidden), dtype=torch.float32, device=x.device)
    bo13, bn13 = w13_stack["block_off"], w13_stack["block_nbits"]
    po13 = w13_stack["part_off"].tolist()
    bo2, bn2 = w2_stack["block_off"], w2_stack["block_nbits"]
    po2 = w2_stack["part_off"].tolist()
    inter = po13[1] - po13[0]
    b_p13 = math.ceil(inter / ROW_GROUP_V5)
    b_p2 = math.ceil(hidden / ROW_GROUP_V5)

    def _slice_cb(stack: dict[str, torch.Tensor], slice_idx: int) -> dict[str, Any]:
        out_cb: dict[str, Any] = {}
        for nb in QUANT_NBITS_V5:
            cb = _get_cb(stack, nb)
            if cb is not None:
                out_cb[f"cb{nb}"] = cb[slice_idx] if cb.ndim == 2 else cb
        return out_cb

    for e in range(num_experts):
        hits = (topk_ids == e).nonzero(as_tuple=False)
        if hits.numel() == 0:
            continue
        t_idx = hits[:, 0]
        k_idx = hits[:, 1]
        weights_e = topk_weights[t_idx, k_idx].float().unsqueeze(-1)
        # w13 slice (2 parts: gate, up)
        g_s = 2 * e * b_p13
        g_m = g_s + b_p13
        g_e = 2 * (e + 1) * b_p13
        t1 = {
            "codes": w13_stack["codes"],
            "block_off": bo13[g_s : g_m + 1],
            "block_nbits": bn13[g_s:g_m],
            "row_scale": w13_stack["row_scale"][po13[2 * e] : po13[2 * e + 1]],
            **_slice_cb(w13_stack, 2 * e),
        }
        t3 = {
            "codes": w13_stack["codes"],
            "block_off": bo13[g_m : g_e + 1],
            "block_nbits": bn13[g_m:g_e],
            "row_scale": w13_stack["row_scale"][po13[2 * e + 1] : po13[2 * e + 2]],
            **_slice_cb(w13_stack, 2 * e + 1),
        }
        w13 = torch.cat(
            [
                dequantize_linear_v5(t1, codebook=codebook, r_override=inter),
                dequantize_linear_v5(t3, codebook=codebook, r_override=inter),
            ],
            dim=0,
        )
        x_e = rot_activation_1d_v5(x[t_idx], None, rot_in=rot_in)
        if act_mode == "a8_pertok":
            xq, xsc = quantize_activation_a8_pertok(x_e)
            x_e = xq.float() * xsc
        gu = F.linear(x_e.float(), w13)
        inter_act = F.silu(gu[:, :inter]) * gu[:, inter:]

        g2_s, g2_e = e * b_p2, (e + 1) * b_p2
        cs2 = None if w2_stack.get("col_scale") is None else w2_stack["col_scale"][e]
        t2 = {
            "codes": w2_stack["codes"],
            "block_off": bo2[g2_s : g2_e + 1],
            "block_nbits": bn2[g2_s:g2_e],
            "row_scale": w2_stack["row_scale"][po2[e] : po2[e + 1]],
            "col_scale": cs2,
            **_slice_cb(w2_stack, e),
        }
        w2 = dequantize_linear_v5(t2, codebook=codebook, r_override=hidden)
        a2 = rot_activation_1d_v5(inter_act, cs2, rot_in=rot_in)
        if act_mode == "a8_pertok":
            aq, asc = quantize_activation_a8_pertok(a2)
            a2 = aq.float() * asc
        y2 = F.linear(a2.float(), w2)
        if rot_out_w2 > 1:
            y2 = unrot_output_1d_v5(y2, rot_out=rot_out_w2).float()
        out.index_add_(0, t_idx, (y2 * weights_e).float())
    return out.to(torch.float16)

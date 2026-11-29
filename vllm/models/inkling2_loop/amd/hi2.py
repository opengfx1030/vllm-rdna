# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HI2 v4.0/v4.1 (``rdna_hint_flex_v4``) routed experts for Inkling-2-Mini.

This module intentionally has zero ``vllm`` imports (only Python stdlib + PyTorch
+ ``regex``) so it can be unit-tested standalone and used as the reference oracle
for the RDNA2 HIP kernels.

Wire format summary (see ``hi2/docs/format-spec-v4.md``):
  * ``codes``: int32 flat words. In the serialized checkpoint, INT2 holds
    16 2-bit codes/word (LSB-first), INT4 holds 8 4-bit codes/word (LSB-first),
    and INT3 holds 3 words per 32 weights in interleaved ``(w0, w1, s)`` triplets.
    At load time, :func:`repack_int3_soa` converts each INT3 row in-place to
    plane-major SoA (``[w0[0..ng-1], w1[0..ng-1], s[0..ng-1]]``) for coalesced
    wave32 loads on gfx1030.
  * ``code_off``: int32 ``[R + 1]`` starting at ``0``.
  * ``row_scale``: float16 ``[R]`` (one hoisted scale per output row).
  * ``row_nbits``: uint8 ``[R]`` with entries in ``{2, 3, 4}``.
  * ``part_off``: int32 ``[E * P + 1]`` row bounds per ``(expert, part)``.
  * Optional ``col_scale``: float16 ``[E, K]``.
  * Optional ``cb2`` ``[E*P, 4]``, ``cb3`` ``[E*P, 8]``, ``cb4`` ``[E*P, 16]`` fp16
    codebook overrides (normative ``gauss_lm`` or ``uniform_sym`` otherwise).
  * Activation rotation: mandatory 1D FWHT-128 with Knuth multiplicative-hash
    Rademacher signs ``SEED_COL = 0x12345678`` keyed by global column offset.
"""

from __future__ import annotations

from typing import Any

import regex as re
import torch
import torch.nn.functional as F

__all__ = [
    "FIELDS",
    "K_MULTIPLE",
    "OPTIONAL_FIELDS",
    "SEED_COL",
    "STACK_FIELDS",
    "STACK_GROUPS",
    "canonicalize_stack",
    "codebook_fp16",
    "dequantize_stored_rows",
    "part_rows",
    "parse_tensor_name",
    "reference_moe",
    "repack_int3_soa",
    "rot_activation_1d",
    "slice_stack",
    "softcapped_swiglu",
    "validate_stack",
]

TILE = 128
K_MULTIPLE = TILE
SEED_COL = 0x12345678
_HASH_MUL = 2654435761
NBITS = (2, 3, 4)
CODEBOOKS = ("gauss_lm", "uniform_sym")

_GAUSS_LM_U16: dict[int, tuple[int, ...]] = {
    2: (0xBE0B, 0xB73F, 0x373F, 0x3E0B),
    3: (0xC04E, 0xBD60, 0xBA0C, 0xB3D8, 0x33D8, 0x3A0C, 0x3D60, 0x404E),
    4: (
        0xC177,
        0xC023,
        0xBE78,
        0xBD06,
        0xBB89,
        0xB940,
        0xB635,
        0xB01B,
        0x301B,
        0x3635,
        0x3940,
        0x3B89,
        0x3D06,
        0x3E78,
        0x4023,
        0x4177,
    ),
}
_UNIFORM_DELTA = {2: 0.9957, 3: 0.5860, 4: 0.3352}

FIELDS = ("codes", "code_off", "row_scale", "row_nbits")
OPTIONAL_FIELDS = ("col_scale", "cb2", "cb3", "cb4")
STACK_FIELDS = FIELDS + OPTIONAL_FIELDS + ("part_off",)

STACK_GROUPS: dict[str, tuple[str, int]] = {
    "gate_up": ("w13", 2),
    "down": ("w2", 1),
}

_HI2_V4_STACK_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\."
    r"(gate_up|down)\.hi2v4_(\w+)$"
)


def parse_tensor_name(name: str) -> tuple[int, str, str] | None:
    """``(layer, group, field)`` of a stacked HI2 v4 expert tensor, else ``None``."""
    m = _HI2_V4_STACK_RE.match(name)
    if m is None:
        return None
    return int(m.group(1)), m.group(2), m.group(3)


def codebook_fp16(
    nbits: int,
    kind: str = "gauss_lm",
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Normative 1-D ``fp16[2**nbits]`` codebook levels in ascending order."""
    if nbits not in NBITS:
        raise ValueError(f"hi2v4: nbits must be in {NBITS}, got {nbits}")
    if kind not in CODEBOOKS:
        raise ValueError(f"hi2v4: codebook must be in {CODEBOOKS}, got {kind!r}")
    if kind == "gauss_lm":
        raw = torch.tensor(_GAUSS_LM_U16[nbits], dtype=torch.uint16)
        return raw.view(torch.float16).to(device)
    k = 1 << nbits
    grid = (torch.arange(k, dtype=torch.float64) - (k - 1) / 2.0) * _UNIFORM_DELTA[
        nbits
    ]
    return grid.to(dtype=torch.float16, device=device)


def canonicalize_stack(t: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Dtypes and shapes the kernels read; one copy of mmap inputs."""
    out: dict[str, torch.Tensor] = {
        "codes": t["codes"].reshape(-1).to(torch.int32).contiguous(),
        "code_off": t["code_off"].reshape(-1).to(torch.int64).to(torch.int32),
        "row_scale": t["row_scale"].reshape(-1).to(torch.float16).contiguous(),
        "row_nbits": t["row_nbits"].reshape(-1).to(torch.uint8).contiguous(),
        "part_off": t["part_off"].reshape(-1).to(torch.int64).to(torch.int32),
    }
    if t.get("col_scale") is not None:
        cs = t["col_scale"]
        out["col_scale"] = cs.reshape(cs.shape[0], -1).to(torch.float16).contiguous()
    for nb in NBITS:
        key = f"cb{nb}"
        if t.get(key) is not None:
            out[key] = t[key].reshape(-1, 1 << nb).to(torch.float16).contiguous()
    return out


def infer_k(t: dict[str, torch.Tensor]) -> int:
    nb0 = int(t["row_nbits"][0])
    w0 = int(t["code_off"][1]) - int(t["code_off"][0])
    if nb0 not in NBITS or (w0 * 32) % nb0:
        raise ValueError(f"hi2v4: invalid row 0 width={nb0}, words={w0}")
    return (w0 * 32) // nb0


def part_rows(t: dict[str, torch.Tensor], part: int) -> tuple[int, int]:
    """Row range ``[r0, r1)`` of stack part ``part`` (expert-major, part order)."""
    po = t["part_off"].to(torch.int64)
    return int(po[part]), int(po[part + 1])


def validate_stack(
    t: dict[str, torch.Tensor],
    parts: int,
    k: int | None = None,
    experts: int | None = None,
) -> None:
    """Validate shapes and rederive ``code_off`` strictly from ``row_nbits``."""
    part_off = t["part_off"].to(torch.int64)
    if part_off.numel() < 2 or int(part_off[0]) != 0 or (part_off.numel() - 1) % parts:
        raise ValueError(
            f"hi2v4: invalid part_off length {part_off.numel()} for parts={parts}"
        )
    e = (part_off.numel() - 1) // parts
    if experts is not None and e != experts:
        raise ValueError(f"hi2v4 stack has {e} experts, expected {experts}")
    r = int(t["row_nbits"].numel())
    if r == 0:
        raise ValueError("hi2v4 stack has 0 rows")
    if t["row_scale"].numel() != r or t["code_off"].numel() != r + 1:
        raise ValueError("hi2v4 stack row buffers do not have R rows")
    if int(part_off[-1]) != r or bool((part_off[1:] < part_off[:-1]).any()):
        raise ValueError("hi2v4 stack part_off does not cover R rows")
    counts = (part_off[1:] - part_off[:-1]).reshape(e, parts)
    if counts.numel() > 1 and bool((counts != counts[0, 0]).any()):
        raise ValueError("hi2v4 stack expert parts have different row counts")

    kk = infer_k(t)
    if k is not None and kk != k:
        raise ValueError(f"hi2v4 stack has K={kk}, expected K={k}")
    if kk <= 0 or kk % K_MULTIPLE:
        raise ValueError(
            f"hi2v4 stack K={kk} is not a positive multiple of {K_MULTIPLE}"
        )

    nb = t["row_nbits"].to(torch.int64)
    if not bool(torch.isin(nb, torch.tensor(NBITS, device=nb.device)).all()):
        raise ValueError(f"hi2v4 stack row_nbits outside {NBITS}")
    co = t["code_off"].to(torch.int64)
    if int(co[0]) != 0 or int(co[-1]) != t["codes"].numel():
        raise ValueError("hi2v4 stack code_off does not match codes buffer")
    if not torch.equal(co[1:] - co[:-1], (kk * nb) // 32):
        raise ValueError("hi2v4 stack code_off strides do not match row_nbits")
    if t.get("col_scale") is not None and tuple(t["col_scale"].shape) != (e, kk):
        raise ValueError(
            f"hi2v4 stack col_scale {tuple(t['col_scale'].shape)} != {(e, kk)}"
        )
    for nbits in NBITS:
        key = f"cb{nbits}"
        if t.get(key) is not None and tuple(t[key].shape) != (e * parts, 1 << nbits):
            raise ValueError(
                f"hi2v4 stack {key} {tuple(t[key].shape)} != {(e * parts, 1 << nbits)}"
            )


def _select_cols(
    part: dict[str, torch.Tensor], k0: int, k1: int
) -> dict[str, torch.Tensor]:
    """Columns ``[k0, k1)`` of a flat v4 container; bounds must be 128-aligned."""
    if k0 % K_MULTIPLE or k1 % K_MULTIPLE or not 0 <= k0 < k1:
        raise ValueError(f"hi2v4 column slice [{k0}, {k1}) is not {K_MULTIPLE}-aligned")
    r = int(part["row_nbits"].numel())
    nb = part["row_nbits"].to(torch.int64)
    co = part["code_off"].to(torch.int64)
    w_lo = (k0 * nb) // 32
    w_n = ((k1 - k0) * nb) // 32
    dev = part["codes"].device
    new_co = torch.zeros(r + 1, dtype=torch.int64, device=dev)
    new_co[1:] = torch.cumsum(w_n, 0)
    codes = torch.empty(int(new_co[-1]), dtype=part["codes"].dtype, device=dev)
    for nbits in sorted(set(nb.tolist())):
        rows = (nb == nbits).nonzero().flatten()
        if rows.numel() == 0:
            continue
        wn = int(w_n[rows[0]])
        ar = torch.arange(wn, device=dev)
        for off in range(0, rows.numel(), 65536):
            r_blk = rows[off : off + 65536]
            src = (co[r_blk] + w_lo[r_blk]).unsqueeze(1) + ar
            dst = new_co[r_blk].unsqueeze(1) + ar
            codes[dst.reshape(-1)] = part["codes"][src.reshape(-1)]
    out = dict(part)
    out["codes"] = codes
    out["code_off"] = new_co.to(torch.int32)
    return out


def slice_stack(
    t: dict[str, torch.Tensor],
    stage: str,
    *,
    parts: int,
    rows_per_part: int,
    k: int,
    lo: int,
    hi: int,
    experts: int,
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Rank slice of a validated HI2 v4 stack.

    Returns ``(sliced_stack, col_off, act_offset)``:
      * ``stage == "w13"`` (``parts == 2``): selects rows ``[lo, hi)`` of each
        expert part (K is full hidden size, ``col_off = 0, act_offset = 0``).
      * ``stage == "w2"`` (``parts == 1``): slices columns covering all
        128-wide FWHT tiles touching ``[lo, hi)``, i.e. ``[tile_lo, tile_hi)``
        where ``tile_lo = (lo // 128) * 128`` and
        ``tile_hi = ((hi + 127) // 128) * 128``.
        Because 1D FWHT-128 is orthogonal and linear, zero-padding the rank's
        local ``[lo, hi)`` activation at ``act_offset = lo - tile_lo`` inside
        ``[tile_lo, tile_hi)`` gives the exact TP partial product.
    """
    validate_stack(t, parts, k, experts)
    po = t["part_off"].to(torch.int64)
    e = (po.numel() - 1) // parts
    actual_rpp = int(po[1] - po[0])
    if actual_rpp != rows_per_part:
        raise ValueError(
            f"hi2v4: {stage} part has {actual_rpp} rows, expected {rows_per_part}"
        )
    dev = t["codes"].device
    if stage == "w13":
        if parts != 2:
            raise ValueError("hi2v4: w13 stack must have 2 parts")
        if lo == 0 and hi == rows_per_part:
            return dict(t), 0, 0
        co = t["code_off"].to(torch.int64)
        po_list = po.cpu().tolist()
        co_list = co.cpu().tolist()
        code_chunks, rs_chunks, nb_chunks, co_bases = [], [], [], []
        total = 0
        nrows = hi - lo
        for part_idx in range(2 * e):
            r0 = po_list[part_idx]
            s0, s1 = r0 + lo, r0 + hi
            c0, c1 = co_list[s0], co_list[s1]
            code_chunks.append(t["codes"][c0:c1])
            rs_chunks.append(t["row_scale"][s0:s1])
            nb_chunks.append(t["row_nbits"][s0:s1])
            co_bases.append(co[s0:s1] - c0 + total)
            total += c1 - c0
        out = {
            "codes": torch.cat(code_chunks),
            "code_off": torch.cat(
                co_bases + [torch.tensor([total], dtype=torch.int64, device=dev)]
            ).to(torch.int32),
            "row_scale": torch.cat(rs_chunks),
            "row_nbits": torch.cat(nb_chunks),
            "part_off": torch.cumsum(
                torch.tensor([0] + [nrows] * (2 * e), dtype=torch.int64, device=dev), 0
            ).to(torch.int32),
        }
        if t.get("col_scale") is not None:
            out["col_scale"] = t["col_scale"].contiguous()
        for nbits in NBITS:
            key = f"cb{nbits}"
            if t.get(key) is not None:
                out[key] = t[key].contiguous()
        return out, 0, 0

    if stage != "w2":
        raise ValueError(f"hi2v4: unknown stage {stage!r}")
    if parts != 1:
        raise ValueError("hi2v4: w2 stack must have 1 part")

    tile_lo = (lo // TILE) * TILE
    tile_hi = ((hi + TILE - 1) // TILE) * TILE
    col_off = tile_lo
    act_offset = lo - tile_lo
    if tile_lo == 0 and tile_hi == k:
        return dict(t), col_off, act_offset

    out = _select_cols(t, tile_lo, tile_hi)
    out["part_off"] = t["part_off"].to(torch.int32).contiguous()
    if t.get("col_scale") is not None:
        out["col_scale"] = t["col_scale"][:, tile_lo:tile_hi].contiguous()
    for nbits in NBITS:
        key = f"cb{nbits}"
        if t.get(key) is not None:
            out[key] = t[key].contiguous()
    return out, col_off, act_offset


def repack_int3_soa(t: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Repack INT3 rows from interleaved ``(w0, w1, s)`` triplets into plane-major
    SoA ``[w0[0..ng-1], w1[0..ng-1], s[0..ng-1]]`` for coalesced wave32 loads."""
    nb = t["row_nbits"]
    rows3 = (nb == 3).nonzero().flatten()
    if rows3.numel() == 0:
        return t
    k = infer_k(t)
    ng = k // 32
    codes = t["codes"].clone()
    co = t["code_off"].to(torch.int64)
    ar = torch.arange(ng * 3, device=codes.device)
    for off in range(0, rows3.numel(), 65536):
        r_blk = rows3[off : off + 65536]
        widx = co[r_blk].unsqueeze(1) + ar
        grp = codes[widx].view(r_blk.numel(), ng, 3)
        soa = torch.cat([grp[:, :, 0], grp[:, :, 1], grp[:, :, 2]], dim=1)
        codes[widx.reshape(-1)] = soa.reshape(-1)
    out = dict(t)
    out["codes"] = codes
    return out


# ---------------------------------------------------------------------------
# Pure-torch reference decode & MoE oracle (accepts interleaved or SoA)
# ---------------------------------------------------------------------------


def _unpack_lsb(words: torch.Tensor, nbits: int) -> torch.Tensor:
    per = 32 // nbits
    mask = (1 << nbits) - 1
    shifts = torch.arange(0, 32, nbits, dtype=torch.int64, device=words.device)
    u = words.to(torch.int64) & 0xFFFFFFFF
    return ((u.unsqueeze(-1) >> shifts) & mask).reshape(
        *words.shape[:-1], words.shape[-1] * per
    )


def _unpack_int3(words: torch.Tensor, *, int3_soa: bool) -> torch.Tensor:
    nw = words.shape[-1]
    ng = nw // 3
    if int3_soa:
        w0 = words[..., :ng]
        w1 = words[..., ng : 2 * ng]
        w2 = words[..., 2 * ng :]
    else:
        grp = words.reshape(*words.shape[:-1], ng, 3)
        w0 = grp[..., 0]
        w1 = grp[..., 1]
        w2 = grp[..., 2]
    mag0 = _unpack_lsb(w0, 2)  # [..., ng * 16]
    mag1 = _unpack_lsb(w1, 2)  # [..., ng * 16]
    shape0 = (*words.shape[:-1], ng, 16)
    mag = torch.stack(
        [mag0.reshape(shape0), mag1.reshape(shape0)],
        dim=-2,
    ).reshape(*words.shape[:-1], ng, 32)
    shifts = torch.arange(32, dtype=torch.int64, device=words.device)
    sign = (((w2.to(torch.int64) & 0xFFFFFFFF).unsqueeze(-1) >> shifts) & 1).bool()
    return torch.where(sign, 3 - mag, 4 + mag).reshape(*words.shape[:-1], ng * 32)


def _pw_sgn(
    length: int, col_seed: int, col_off: int, device: torch.device
) -> torch.Tensor:
    idx = (
        torch.arange(length, dtype=torch.int64, device=device) + col_off
    ) & 0xFFFFFFFF
    h = ((int(col_seed) ^ idx) * _HASH_MUL) & 0xFFFFFFFF
    return torch.where((h >> 31) != 0, -1.0, 1.0).to(torch.float64)


def _fwht_128_oracle(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    z = x.reshape(-1, TILE).to(torch.float64)
    n = 1
    while n < TILE:
        z = z.view(-1, TILE // (2 * n), 2, n)
        a = z[:, :, 0, :]
        b = z[:, :, 1, :]
        z = torch.stack([a + b, a - b], dim=2).reshape(-1, TILE)
        n *= 2
    return (z * (1.0 / (TILE**0.5))).reshape(orig)


def rot_activation_1d(
    x: torch.Tensor,
    col_scale: torch.Tensor | None = None,
    col_seed: int = SEED_COL,
    col_off: int = 0,
) -> torch.Tensor:
    """Reference ``1D FWHT-128`` on last dim of ``x`` (float64 internal)."""
    xd = x.to(torch.float64)
    if col_scale is not None and col_scale.numel() > 0:
        xd = xd / col_scale.to(xd.device, dtype=torch.float64)
    sgn = _pw_sgn(xd.shape[-1], col_seed, col_off, xd.device)
    return _fwht_128_oracle(xd * sgn)


def dequantize_stored_rows(
    t: dict[str, torch.Tensor],
    r0: int,
    r1: int,
    part_idx: int,
    *,
    codebook: str = "gauss_lm",
    int3_soa: bool = False,
) -> torch.Tensor:
    """Decode rows ``[r0, r1)`` (stored FWHT-128 domain) as float64 ``[r1-r0, K]``."""
    k = infer_k(t)
    dev = t["codes"].device
    nrows = r1 - r0
    out = torch.zeros(nrows, k, dtype=torch.float64, device=dev)
    nb_all = t["row_nbits"][r0:r1].to(torch.int64)
    co_all = t["code_off"][r0:r1].to(torch.int64)
    rs_all = t["row_scale"][r0:r1]

    for nbits in sorted(set(nb_all.tolist())):
        idx = (nb_all == nbits).nonzero().flatten()
        if idx.numel() == 0:
            continue
        wr = (k * nbits) // 32
        widx = co_all[idx].unsqueeze(1) + torch.arange(wr, device=dev)
        words = t["codes"][widx]
        if nbits == 3:
            codes = _unpack_int3(words, int3_soa=int3_soa)
        else:
            codes = _unpack_lsb(words, nbits)
        cb_key = f"cb{nbits}"
        if t.get(cb_key) is not None and t[cb_key].numel() > 0:
            cb = t[cb_key][part_idx].to(dev, dtype=torch.float16).float()
        else:
            cb = codebook_fp16(nbits, kind=codebook, device=dev).float()
        sc = rs_all[idx].float().unsqueeze(-1)
        out[idx] = (sc * cb[codes]).to(torch.float16).to(torch.float64)
    return out


def softcapped_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
) -> torch.Tensor:
    out_dtype = gate.dtype
    g, u = gate.float(), up.float()
    out = (
        torch.tanh(g / gate_softcap)
        * gate_softcap
        * torch.sigmoid(g)
        * (torch.tanh(u / up_softcap) * up_softcap)
    )
    return out.to(out_dtype)


def reference_moe(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    w13: dict[str, torch.Tensor],
    w2: dict[str, torch.Tensor],
    gate_softcap: float,
    up_softcap: float,
    *,
    experts: int,
    col_seed: int = SEED_COL,
    w13_col_off: int = 0,
    w2_col_off: int = 0,
    w2_act_offset: int = 0,
    codebook: str = "gauss_lm",
    int3_soa: bool = False,
) -> torch.Tensor:
    """Pure-torch HI2 v4 MoE reference matching stored domain + optional TP padding."""
    final = torch.zeros(
        hidden_states.shape, dtype=torch.float32, device=hidden_states.device
    )
    po13 = w13["part_off"].to(torch.int64)
    po2 = w2["part_off"].to(torch.int64)
    cs13 = w13.get("col_scale")
    if cs13 is not None and cs13.numel() == 0:
        cs13 = None
    cs2 = w2.get("col_scale")
    if cs2 is not None and cs2.numel() == 0:
        cs2 = None
    k2 = infer_k(w2)

    for e in torch.unique(top_k_index).tolist():
        if e < 0 or e >= experts:
            continue
        top_k_pos, token_idx = torch.where((top_k_index == e).t())
        if token_idx.numel() == 0:
            continue
        x = hidden_states[token_idx]
        x_rot = rot_activation_1d(
            x,
            None if cs13 is None else cs13[e],
            col_seed=col_seed,
            col_off=w13_col_off,
        ).float()

        w_gate = dequantize_stored_rows(
            w13,
            int(po13[2 * e]),
            int(po13[2 * e + 1]),
            2 * e,
            codebook=codebook,
            int3_soa=int3_soa,
        ).float()
        w_up = dequantize_stored_rows(
            w13,
            int(po13[2 * e + 1]),
            int(po13[2 * e + 2]),
            2 * e + 1,
            codebook=codebook,
            int3_soa=int3_soa,
        ).float()
        gate = F.linear(x_rot, w_gate)
        up = F.linear(x_rot, w_up)
        act = softcapped_swiglu(gate, up, gate_softcap, up_softcap)

        act_len = act.shape[-1]
        if w2_act_offset > 0 or act_len < k2:
            act_pad = act.new_zeros(act.shape[0], k2)
            act_pad[:, w2_act_offset : w2_act_offset + act_len] = act
        else:
            act_pad = act
        act_rot = rot_activation_1d(
            act_pad,
            None if cs2 is None else cs2[e],
            col_seed=col_seed,
            col_off=w2_col_off,
        ).float()
        w_down = dequantize_stored_rows(
            w2,
            int(po2[e]),
            int(po2[e + 1]),
            e,
            codebook=codebook,
            int3_soa=int3_soa,
        ).float()
        cur = F.linear(act_rot, w_down)
        cur = cur * top_k_weights[token_idx, top_k_pos, None].float()
        final.index_add_(0, token_idx, cur)
    return final.to(hidden_states.dtype)

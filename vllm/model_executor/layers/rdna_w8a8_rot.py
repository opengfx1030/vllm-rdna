# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-Hadamard (H64) rotation for the RDNA2 W8A8 hyper-connection path.

The silu output that feeds the HC up-GEMM is rotated in 64-channel blocks with
a normalized Hadamard transform. The transform is orthogonal, so an unquantized
matmul is unchanged, but the per-row int8 scale now sees channels of similar
magnitude instead of a few large ones next to many small ones; the asymmetric
quantization error on that input roughly halves.

The weight is rotated once at load (``make_shadow``) and the activation inside
``hc_silu_quant_k``, so the GEMM keeps its shape, its K tiling and its VGPR
budget: the runtime cost is a handful of shuffles in the quantizer.

``VLLM_RDNA_W8A8_ROT`` selects the block size (64, the only one with a HIP
transform; 0 disables). Only the HC up weight is rotated, and only its
consumers know about it: the rotated weight is marked with
``weight_i8_rot``, so an unrotated checkpoint keeps the old numerics.
"""

import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

BLOCK = 64
FULL = 65  # sign-flipped D*H64 + cross-block Householder across all R/64 blocks

_rot_raw = os.environ.get("VLLM_RDNA_W8A8_ROT", "full").strip().lower()
if _rot_raw in ("full", "65"):
    ROT = FULL
elif _rot_raw == "64":
    ROT = BLOCK
else:
    ROT = 0


_logged = [False]


def enabled(prefix: str, k: int) -> bool:
    """Whether a `[N, K]` weight with this module prefix is rotated."""
    on = ROT in (BLOCK, FULL) and "input_mix_weight_up" in prefix and k % BLOCK == 0
    if on and not _logged[0]:
        _logged[0] = True
        label = "full D*H64+Householder" if ROT == FULL else f"{BLOCK}-wide H64"
        logger.info("rdna w8a8 rot: rotating the HC up weights with %s", label)
    return on


_rot: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ptr_to_key: dict[int, str] = {}


def register(
    key: str,
    weight_i8: torch.Tensor,
    weight_i8_scale: torch.Tensor,
    weight_i8_colsum: torch.Tensor,
) -> None:
    """Record the rotated int8 copy of one layer's weight (load time)."""
    _rot[key] = (weight_i8, weight_i8_scale, weight_i8_colsum)


def register_key(weight_i8: torch.Tensor, key: str) -> None:
    """Map a shadowed weight tensor's data pointer to its module prefix."""
    if key:
        _ptr_to_key[int(weight_i8.data_ptr())] = key


def key_for(weight_i8: torch.Tensor | None, key: str = "") -> str:
    """Resolve module prefix from explicit `key` or `weight_i8`'s pointer."""
    if key:
        return key
    if weight_i8 is not None:
        return _ptr_to_key.get(int(weight_i8.data_ptr()), "")
    return ""


def select(
    key: str,
    weight_i8: torch.Tensor | None,
    weight_i8_scale: torch.Tensor | None,
    weight_i8_colsum: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, int]:
    """int8 (weight, scale, colsum, rot) to use for `key`'s prefill GEMM.

    Resolved inside the op, not at the call site: the piecewise graph then
    looks identical whether or not the weights were rotated, so toggling
    ``VLLM_RDNA_W8A8_ROT`` cannot collide with a cached graph.
    """
    hit = _rot.get(key) if key else None
    if hit is None:
        return weight_i8, weight_i8_scale, weight_i8_colsum, 0
    return hit[0], hit[1], hit[2], ROT


def _rot_signs(k: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    idx = torch.arange(k, dtype=torch.int64, device=device)
    h = (idx * 0x9E3779B1) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return torch.where((h & 1) == 1, -1.0, 1.0).to(dtype)


def _hadamard(x: torch.Tensor, block: int) -> torch.Tensor:
    if x.shape[-1] % block:
        raise ValueError(f"H{block} rotation needs a multiple of {block} columns")
    lead = x.shape[:-1]
    y = x.reshape(-1, block).clone()
    h = 1
    while h < block:
        v = y.view(-1, block // (2 * h), 2, h)
        a, b = v[:, :, 0, :], v[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, block)
        h *= 2
    y *= 1.0 / (block**0.5)
    return y.view(*lead, block * (x.shape[-1] // block))


def h64(x: torch.Tensor) -> torch.Tensor:
    """Normalized Hadamard transform on 64-wide blocks of the last dimension."""
    return _hadamard(x, BLOCK)


def rotate(x: torch.Tensor, mode: int = ROT) -> torch.Tensor:
    """Apply the configured orthogonal rotation (`64`: H64, `65`: D*H64+Householder)."""
    if mode == BLOCK:
        return h64(x)
    if mode == FULL:
        k = x.shape[-1]
        if k % BLOCK:
            raise ValueError(f"Full rotation needs a multiple of {BLOCK} columns")
        signs = _rot_signs(k, x.device, x.dtype)
        y = h64(x * signs)
        nblk = k // BLOCK
        if nblk > 1:
            lead = x.shape[:-1]
            yb = y.view(*lead, nblk, BLOCK)
            yb = yb - (2.0 / nblk) * yb.sum(dim=-2, keepdim=True)
            y = yb.reshape(*lead, k)
        return y
    return x


def clear() -> None:
    """Release rotated INT8 shadow caches and pointer mappings."""
    _rot.clear()
    _ptr_to_key.clear()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-channel activation shift for the RDNA2 W8A8 prefill paths.

The per-token int8 scale cannot fix channel-structured error. A static
per-input-channel mean ``z`` centres every row before quantization
(``x' = x - z``) and the exact term ``z W^T`` is folded into the layer bias,
so the GEMM output is unchanged up to the quantizer. ``z`` is calibrated once
per checkpoint from a corpus and then reused.

Capture (one boot, writes ``z_rank<r>.pt``):
    VLLM_RDNA_W8A8_CALIB=capture:/path/dir
Apply (serving):
    VLLM_RDNA_W8A8_SHIFT=/path/dir
"""

import os

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers import rdna_w8a8_rot as rdna_rot

logger = init_logger(__name__)

_CALIB = os.environ.get("VLLM_RDNA_W8A8_CALIB", "")
_SHIFT_DIR = os.environ.get("VLLM_RDNA_W8A8_SHIFT", "")
_CALIB_TOKENS = int(os.environ.get("VLLM_RDNA_W8A8_CALIB_TOKENS", "12000") or 0)

_state: dict = {}
_done = [False]
_map: dict[str, torch.Tensor] | None = None
_map_loaded = [False]
_bias: dict = {}


def _tp_rank() -> int:
    try:
        from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

        return int(get_tensor_model_parallel_rank())
    except Exception:  # not initialized (tests, CPU import)
        return 0


def capture() -> bool:
    return _CALIB.startswith("capture:")


def apply() -> bool:
    return bool(_SHIFT_DIR)


def observe(key: str, x: torch.Tensor) -> None:
    """Accumulate the per-channel mean for one layer input (prefill only)."""
    if not capture() or not key or _done[0] or x.dtype != torch.float16:
        return
    m = int(x.shape[0])
    # Keep the reduction on the GPU; only the final division leaves.
    _state.setdefault(key, [torch.zeros(x.shape[-1], device=x.device), 0])
    st = _state[key]
    st[0] = st[0] + x.float().sum(0)
    st[1] += m
    # Every layer sees the same tokens; wait until one key has the full budget
    # so the dump contains every layer rather than the first few calls.
    if max(v[1] for v in _state.values()) >= _CALIB_TOKENS:
        _dump()


def _dump() -> None:
    _done[0] = True
    out = _CALIB.split(":", 1)[1]
    os.makedirs(out, exist_ok=True)
    z = {k: (v[0] / max(v[1], 1)).cpu() for k, v in _state.items()}
    path = os.path.join(out, f"z_rank{_tp_rank()}.pt")
    torch.save(z, path)
    logger.info("rdna w8a8 shift: wrote %d layer means to %s", len(z), path)


def _shifts() -> dict[str, torch.Tensor]:
    global _map
    if not _map_loaded[0]:
        _map_loaded[0] = True
        _map = {}
        if _SHIFT_DIR:
            rank = _tp_rank()
            for name in (f"z_rank{rank}.pt", "z_rank0.pt"):
                path = os.path.join(_SHIFT_DIR, name)
                if os.path.exists(path):
                    _map = torch.load(path, map_location="cpu")
                    logger.info(
                        "rdna w8a8 shift: loaded %d layer means from %s",
                        len(_map),
                        path,
                    )
                    break
    return _map if _map is not None else {}


def shift_for(key: str, device: torch.device | None = None) -> torch.Tensor | None:
    if not apply() or not key:
        return None
    shifts = _shifts()
    z = shifts.get(key)
    if z is not None and device is not None and z.device != device:
        z = z.to(device)
        shifts[key] = z
    return z


def bias_for(
    key: str,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    dtype: torch.dtype,
    rot: int = 0,
) -> torch.Tensor | None:
    """``z W^T`` (+ the layer's own bias), cached per (key, weight, dtype).

    ``rot`` is the block size of the weight rotation, if any; ``z`` is rotated
    the same way so that ``(z R) (W R)^T = z W^T`` still holds.
    """
    z = shift_for(key)
    if z is None:
        return bias
    ck = (key, int(w_i8.data_ptr()), dtype, rot)
    out = _bias.get(ck)
    if out is None:
        zz = z.to(w_i8.device, torch.float32)
        if rot:
            zz = rdna_rot.rotate(zz, rot)
        n = w_i8.shape[0]
        out = torch.empty(n, dtype=torch.float32, device=w_i8.device)
        for i in range(0, n, 8192):
            j = min(i + 8192, n)
            wi = w_i8[i:j].float() * w_scale[i:j].float()[:, None]
            out[i:j] = zz @ wi.T
        if bias is not None:
            out = out + bias.float()
        out = out.to(dtype).contiguous()
        _bias[ck] = out
    return out

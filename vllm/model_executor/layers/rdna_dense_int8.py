# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""T45: int8 weight-only shadow copies of the dense fp16 projections for gfx1030 decode.

On Qwen3.8-Flash-Next only the routed experts are quantised; the GDN/QSA
projections, router, shared expert, hyper-connections and lm_head are fp16 and
stream ~2.1 GB per rank per forward -- the largest remaining per-step cost after
T43/T44. Weight-only int8 with a per-output-channel symmetric scale halves the
bytes at negligible accuracy cost. The fp16 weight is kept for prefill (rocBLAS,
M > 8); the shadow is used only where the decode GEMV would run.

Enabled with VLLM_RDNA_DENSE_INT8=1 on gfx10x (off by default until validated).
VLLM_RDNA_DENSE_INT8_MIN_ROWS (default 64) skips tiny layers.

VLLM_RDNA_DENSE_INT8_ONLY=1 additionally RELEASES the fp16 weight once its shadow exists
(the parameter becomes a 0-element placeholder), so the int8 copy is the only resident
copy: ~2 GB/rank less than shadow+fp16. Prefill-shaped calls (M > 8) then dequantise the
shadow on the fly (`dequant`) into a transient fp16 [N, K] for the rocBLAS GEMM -- a
per-call cost of one N*K*3-byte pass, ~0.3 % of a 2048-token chunk. Layers whose shadow
is skipped (tiny / K % 16 != 0) keep their fp16 weight and are unaffected.

The dequant runs the gfx1030 HIP kernel `dequant_i8_f16_rdna2`
(csrc/rocm/dequant_i8_f16_rdna2.cu) by default, bit-identical to the
`torch.mul` it replaces. VLLM_RDNA_DENSE_INT8_DEQUANT_HIP=0 restores `torch.mul`
for the rollback A/B.
"""

import os

import torch

from vllm.logger import init_logger

# Register torch.ops.vllm.rdna_* eagerly. With the torch.compile cache enabled a cached
# graph that calls these ops is loaded and run before any forward pass has executed the
# lazy imports at the call sites -> "'_OpNamespace' 'vllm' object has no attribute
# 'rdna_hc_mix'" (2026-08-30). Importing the module is what registers the ops.
from vllm.model_executor.layers import rdna_ops  # noqa: F401
from vllm.model_executor.layers import rdna_w8a8_rot as rdna_rot

logger = init_logger(__name__)

_ENABLED: bool | None = None
_ONLY: bool | None = None


def enabled() -> bool:
    global _ENABLED
    if _ENABLED is None:
        from vllm.platforms import current_platform

        on = (
            os.getenv("VLLM_RDNA_DENSE_INT8", "0") == "1" and current_platform.is_rocm()
        )
        if on:
            from vllm.platforms.rocm import on_gfx10x

            on = on_gfx10x()
        _ENABLED = on
    return _ENABLED


def only_mode() -> bool:
    """True when the fp16 weight is released after shadowing.

    Enabled with VLLM_RDNA_DENSE_INT8_ONLY=1.
    """
    global _ONLY
    if _ONLY is None:
        _ONLY = enabled() and os.getenv("VLLM_RDNA_DENSE_INT8_ONLY", "0") == "1"
    return _ONLY


def is_released(weight: torch.Tensor) -> bool:
    """A released fp16 weight is the 0-element placeholder from `make_shadow`."""
    return weight.numel() == 0


_SCRATCH: dict[tuple[torch.device, int, int], torch.Tensor] = {}
_MAX_NEED: dict[torch.device, int] = {}
_CAPTURED_KEYS: set[tuple[torch.device, int, int]] = set()
_PINNED_SCRATCH: list[torch.Tensor] = []


def clear_scratch() -> None:
    """Release persistent per-device FP16 dequant scratch buffers."""
    _SCRATCH.clear()
    _MAX_NEED.clear()
    _CAPTURED_KEYS.clear()
    _PINNED_SCRATCH.clear()


_DEQUANT_HIP: bool | None = None
_DEQUANT_HIP_AVAIL: bool | None = None


def _dequant_hip_enabled() -> bool:
    """VLLM_RDNA_DENSE_INT8_DEQUANT_HIP=0 restores the torch.mul fallback."""
    global _DEQUANT_HIP
    if _DEQUANT_HIP is None:
        _DEQUANT_HIP = os.getenv("VLLM_RDNA_DENSE_INT8_DEQUANT_HIP", "1") != "0"
    return _DEQUANT_HIP


def _dequant_hip_available() -> bool:
    global _DEQUANT_HIP_AVAIL
    if _DEQUANT_HIP_AVAIL is None:
        from vllm.platforms.rdna import on_rdna2

        available = False
        if on_rdna2():
            import vllm._custom_ops  # noqa: F401

            available = hasattr(
                getattr(torch.ops, "_rocm_C", None), "dequant_i8_f16_rdna2"
            )
        _DEQUANT_HIP_AVAIL = available
        logger.info(
            "dense int8 prefill dequant: %s",
            "HIP dequant_i8_f16_rdna2" if available else "torch.mul",
        )
    return _DEQUANT_HIP_AVAIL


def _dequant_hip_ok(weight_i8: torch.Tensor, scale: torch.Tensor) -> bool:
    """True when the HIP kernel covers this call; everything else uses torch.mul."""
    return (
        _dequant_hip_enabled()
        and weight_i8.is_cuda
        and weight_i8.dim() == 2
        and weight_i8.dtype == torch.int8
        and weight_i8.is_contiguous()
        and scale.dtype == torch.float16
        and scale.is_contiguous()
        and scale.device == weight_i8.device
        and weight_i8.shape[1] % 16 == 0
        and weight_i8.data_ptr() % 16 == 0
        and _dequant_hip_available()
    )


def dequant(
    weight_i8: torch.Tensor, scale: torch.Tensor, *, slot: int = 0
) -> torch.Tensor:
    """fp16 [N, K] view of the per-channel int8 shadow, in a persistent scratch.

    One flat buffer per `(device, stream, slot)` is allocated and grown on
    demand so prefill never churns short-lived N*K*2-byte temporaries through
    the caching allocator (that churn fragmented it and OOMed a full-vocab
    logits allocation at 96 %) and concurrent auxiliary streams (e.g.
    `SharedExpertsRunner`) never race with the main stream. Sequential callers
    on the same stream share `slot=0` and must consume the result before the
    next dequant on the same `(stream, slot)`; callers that keep two
    dequantised weights live concurrently must pass distinct `slot` values.
    Buffers observed during HIP/CUDA graph capture are retained in
    `_PINNED_SCRATCH` if later resized eagerly, and graph capture never stores
    capture-pool allocations in `_SCRATCH`.
    """
    n, k = weight_i8.shape
    need = n * k
    dev = weight_i8.device
    if weight_i8.is_cuda:
        cur_stream = torch.cuda.current_stream(dev)
        stream_id = int(cur_stream.cuda_stream)
        is_default_stream = stream_id == int(torch.cuda.default_stream(dev).cuda_stream)
        capturing = torch.cuda.is_current_stream_capturing()
    else:
        stream_id = 0
        is_default_stream = True
        capturing = False
    key = (dev, stream_id, slot)
    flat = _SCRATCH.get(key)
    if capturing:
        if flat is not None and flat.numel() >= need:
            _CAPTURED_KEYS.add(key)
            buf = flat.narrow(0, 0, need).view(n, k)
        else:
            # Never cache a graph-private capture-pool tensor in global _SCRATCH.
            buf = torch.empty((n, k), dtype=torch.float16, device=dev)
    else:
        if flat is None or flat.numel() < need:
            if flat is not None and key in _CAPTURED_KEYS:
                _PINNED_SCRATCH.append(flat)
                _CAPTURED_KEYS.discard(key)
            alloc = (
                max(need, _MAX_NEED.get(dev, 0))
                if (slot == 0 and is_default_stream)
                else need
            )
            flat = torch.empty(alloc, dtype=torch.float16, device=dev)
            _SCRATCH[key] = flat
        buf = flat.narrow(0, 0, need).view(n, k)
    if _dequant_hip_ok(weight_i8, scale):
        torch.ops._rocm_C.dequant_i8_f16_rdna2(weight_i8, scale, buf)
    else:
        torch.mul(weight_i8, scale[:, None], out=buf)
    return buf


def linear_released(
    x: torch.Tensor,
    weight_i8: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    block_rows: int = 8192,
) -> torch.Tensor:
    """X @ dequant(weight_i8)^T + bias, dequantising `block_rows` rows at a time.

    A whole-weight temporary for the lm_head is 318 MB/rank; freed at once it
    stays reserved in the caching allocator in a size the following full-vocab
    logits cannot reuse, which OOMed a prompt_logprobs request at 96 %
    utilisation. 42 MB blocks fragment nothing.
    """
    n = weight_i8.shape[0]
    if n <= block_rows:
        return torch.nn.functional.linear(x, dequant(weight_i8, scale), bias)
    out = x.new_empty((*x.shape[:-1], n))
    for i in range(0, n, block_rows):
        j = min(i + block_rows, n)
        out[..., i:j] = torch.nn.functional.linear(
            x, dequant(weight_i8[i:j], scale[i:j]), None if bias is None else bias[i:j]
        )
    return out


def weight_for_gemm(
    weight: torch.Tensor,
    weight_i8: torch.Tensor | None,
    scale: torch.Tensor | None,
    *,
    slot: int = 0,
) -> torch.Tensor:
    """fp16 weight for a prefill-shaped GEMM: the real one or a dequantised shadow."""
    if weight_i8 is not None and is_released(weight):
        return dequant(weight_i8, scale, slot=slot)
    return weight


def _is_excluded(prefix: str) -> bool:
    """Return True if ``prefix`` matches any excluded substring in env config.

    Defaults to ``kv_b_proj`` so MLA latent KV decompression weights remain
    accessible for weight absorption in ``only_mode()``.
    """
    if not prefix:
        return False
    raw = os.getenv("VLLM_RDNA_DENSE_INT8_EXCLUDE", "kv_b_proj")
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    return any(tok in prefix for tok in tokens)


@torch.no_grad()
def make_shadow(layer: torch.nn.Module) -> None:
    """Attach `weight_i8` / `weight_i8_scale` to a layer with fp16 [N, K] `weight`."""
    if not enabled():
        return
    w = getattr(layer, "weight", None)
    if w is None or w.dtype != torch.float16 or w.dim() != 2 or not w.is_cuda:
        return
    n, k = w.shape
    if k % 16 != 0 or n < int(os.getenv("VLLM_RDNA_DENSE_INT8_MIN_ROWS", "64")):
        return
    prefix = getattr(layer, "prefix", "")
    if _is_excluded(prefix):
        return
    # Cap rows at 8192 (linear_released default block_rows) so lm_head
    # reserves one 42 MB block up front rather than 318 MB.
    _MAX_NEED[w.device] = max(_MAX_NEED.get(w.device, 0), min(n, 8192) * k)
    # Row chunks with the same per-element math: the whole-matrix fp16/fp32
    # temporaries peaked at ~6 GiB for a vocab-sized weight (2.4 GiB for one
    # fp32 copy), more than a full TP1 x PP3 stage has left.
    rot = rdna_rot.enabled(prefix, k)
    scale = torch.empty(n, dtype=torch.float32, device=w.device)
    q = torch.empty((n, k), dtype=torch.int8, device=w.device)
    if rot:
        # Second int8 copy in the rotated basis (see rdna_w8a8_rot). Only the
        # HC prefill up-GEMM reads it; decode keeps the unrotated weight.
        q_rot = torch.empty_like(q)
        scale_rot = torch.empty_like(scale)
    rows = max(1, (64 << 20) // (k * 4))
    for i in range(0, n, rows):
        wi = w[i : i + rows].float()
        si = wi.abs().amax(dim=1).clamp_min(1e-8) / 127.0
        scale[i : i + rows] = si
        q[i : i + rows] = torch.round(wi / si[:, None]).clamp_(-127, 127)
        if rot:
            wr = rdna_rot.rotate(wi)
            sr = wr.abs().amax(dim=1).clamp_min(1e-8) / 127.0
            scale_rot[i : i + rows] = sr
            q_rot[i : i + rows] = torch.round(wr / sr[:, None]).clamp_(-127, 127)
    layer.weight_i8 = q
    layer.weight_i8_scale = scale.to(torch.float16).contiguous()
    rdna_rot.register_key(q, prefix)
    if rot:
        rdna_rot.register(
            prefix,
            q_rot,
            scale_rot.to(torch.float16).contiguous(),
            q_rot.sum(dim=1, dtype=torch.int32),
        )
    # Per-output-column int8 sum, consumed by the asymmetric W8A8 prefill
    # quantizer to add the activation zero-point term back (int32 [N]).
    layer.weight_i8_colsum = q.sum(dim=1, dtype=torch.int32)
    if only_mode():
        # Release the fp16 copy: keep the Parameter object (loader attrs, registration)
        # but drop its storage. Every consumer of `weight` on the fp16 path goes through
        # rdna_ops.*, which dequantises the shadow when it sees the placeholder.
        layer.weight.data = w.new_empty((0,))


def apply(layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None):
    """Return the int8-GEMV result for decode-shaped x, or None to fall through."""
    w8 = getattr(layer, "weight_i8", None)
    if w8 is None or x.dtype != torch.float16:
        return None
    n = x.numel() // x.size(-1)
    if not (0 < n <= 8):
        return None
    if bias is not None and (bias.dtype != torch.float16 or not bias.is_contiguous()):
        return None
    from vllm import _custom_ops as ops

    x_view = x.reshape(-1, x.size(-1)).contiguous()
    out = ops.gemv_i8_rdna2(x_view, w8, layer.weight_i8_scale, bias)
    return out.reshape(*x.shape[:-1], w8.shape[0])

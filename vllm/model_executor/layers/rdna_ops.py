# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""T46: opaque custom ops with *runtime* decode/prefill dispatch for gfx1030.

torch.compile traces the model once for a dynamic token range, so a Python
branch like `if 0 < n <= 8` is decided at trace time and the decode kernels
never run inside the compiled graph (boot 6/8 of T45: only the hyper-connection
linears, which sit outside the traced region, took the int8 path). Wrapping the
decision in a custom op makes it a runtime choice on the real batch size.

  rdna_dense_gemm   int8-shadow GEMV for decode, fp16 rocBLAS for prefill
  rdna_hc_mix       hyper-connection mix: 2 fused kernels for decode; prefill
                     runs fused HIP kernels (VLLM_RDNA_HC_PREFILL_FUSED=0: torch)
  rdna_shared_expert shared expert (gate_up+silu*mul, down*sigmoid(gate)):
                     2 kernels for M <= 32 (int8 shadows: M <= 8) / torch
"""

import os

import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.model_executor.layers import rdna_w8a8_calib as calib
from vllm.model_executor.layers import rdna_w8a8_rot as rdna_rot
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_DECODE_MAX = 8
# Extended int8 decode GEMV/HC/SE row cap (M = 1..32, covering c=4..8 capture
# sizes M=12, 24 without dequantizing weight_i8 to fp16 + rocBLAS).
_DECODE_I8_MAX = int(os.environ.get("VLLM_RDNA_DECODE_I8_MAX", "32") or 8)
_HC_I8_MAX = int(os.environ.get("VLLM_RDNA_HC_I8_MAX", "16") or 8)
# Native W8A16 (exact fp16 A x int8 W) tiled kernels for multi-request decode
# batches (M = 8..64, e.g. Dynamic-K verify M=10, 12, 15, 16, 18, 21, 24, 30, 40):
# beats gemv_i8_rdna2 on 9/10 shapes at M=8 and 10/10 for M>=9 with zero
# activation quant loss.
_W8A16_DENSE_MIN = 8
_W8A16_TILE_MAX = 64
# Native W8A8 sdot4 dense prefill GEMM (csrc/rocm/gemm_w8a8_i8_rdna2.cu).
# Opt-in via VLLM_RDNA_DENSE_W8A8_PREFILL=1 for M >= _W8A8_PREFILL_MIN.
_W8A8_PREFILL_MIN = int(os.environ.get("VLLM_RDNA_DENSE_W8A8_MIN_ROWS", "64") or 64)
_W8A8_PREFILL_EN = os.environ.get("VLLM_RDNA_DENSE_W8A8_PREFILL", "0") == "1"
_HC_W8A8_DOWN_EN = os.environ.get("VLLM_RDNA_HC_W8A8_DOWN", "0") == "1"
_HC_W8A8_UP_EN = os.environ.get("VLLM_RDNA_HC_W8A8_UP", "0") == "1"
# Dynamic per-token int8 activation scale. Asymmetric (row min/max + zero point,
# added back through the int8 weight column sum) by default; set to 0 for the old
# symmetric absmax rule. Only the prefill activation quantizer is affected.
_W8A8_ASYM = os.environ.get("VLLM_RDNA_W8A8_ASYM", "1") != "0"
_hc_up_asym = os.environ.get("VLLM_RDNA_HC_W8A8_UP_ASYM")
_HC_UP_ASYM = _W8A8_ASYM if _hc_up_asym is None else _hc_up_asym != "0"
# Comma-separated substrings of module prefixes to keep on the exact fp16
# prefill path (dequant + rocBLAS) instead of W8A8 sdot4. Evaluated inside the
# opaque custom ops so toggling it does not invalidate piecewise compile caches.
_excl_raw = os.environ.get("VLLM_RDNA_W8A8_EXCLUDE", "lm_head").strip()
_W8A8_EXCLUDE = (
    ()
    if _excl_raw.lower() in ("", "0", "none")
    else tuple(p.strip() for p in _excl_raw.split(",") if p.strip())
)
_W8A8_EXCLUDE_CACHE: dict[str, bool] = {}
_W8A8_PREFILL_AVAIL: bool | None = None


def _w8a8_excluded(key: str) -> bool:
    if not _W8A8_EXCLUDE or not key:
        return False
    hit = _W8A8_EXCLUDE_CACHE.get(key)
    if hit is None:
        hit = any(pat in key for pat in _W8A8_EXCLUDE)
        _W8A8_EXCLUDE_CACHE[key] = hit
    return hit


def _w8a8_op_available() -> bool:
    global _W8A8_PREFILL_AVAIL
    if _W8A8_PREFILL_AVAIL is None:
        import vllm._custom_ops  # noqa: F401
        from vllm.platforms.rocm import on_gfx10x

        _W8A8_PREFILL_AVAIL = on_gfx10x() and hasattr(
            torch.ops._rocm_C, "gemm_w8a8_i8_rdna2"
        )
        logger.info(
            "rdna_dense_gemm W8A8 sdot4 prefill: %s",
            "active" if _W8A8_PREFILL_AVAIL else "unavailable",
        )
    return _W8A8_PREFILL_AVAIL


def _w8a8_prefill_ok(x: torch.Tensor, weight_i8: torch.Tensor) -> bool:
    if not _W8A8_PREFILL_EN:
        return False
    return (
        _w8a8_op_available()
        and x.dtype == torch.float16
        and _ntok(x) >= _W8A8_PREFILL_MIN
        and x.size(-1) % 64 == 0
        and weight_i8.dtype == torch.int8
    )


# Shared-expert fused kernels cover MTP verify batches (fp16 weights). 8 keeps
# the torch path above the exact-MT range; 0 turns the fused kernels off.
_SE_DECODE_MAX = int(os.environ.get("VLLM_RDNA_SE_DECODE_MAX", "32") or 0)
# Above this many rows VLLM_RDNA_HIP_PREFILL_GEMM moves the shared-expert and
# HC GEMMs to the dense HIP kernel; up to it (decode, MTP verify) the SE tile
# kernels serve (same bound as utils._RDNA_HIP_PREFILL_MIN_ROWS).
_HIP_PREFILL_MIN_ROWS = 32
# From this many tokens up (fp16 weights) the gate_up half runs as one split-K
# GEMM with a silu*mul epilogue instead of a wave per output pair; 0 keeps the
# wave-per-pair kernel for every M.
_SE_TILE_MIN = int(os.environ.get("VLLM_RDNA_SE_TILE_MIN", "9") or 0)
# The down half of the tile path: one split-K GEMM with the expert-gate multiply
# as its epilogue instead of a wave per output row. 0 keeps the wave kernel.
_SE_DOWN_TILE = os.environ.get("VLLM_RDNA_SE_DOWN_TILE", "1") != "0"


def _ntok(x: torch.Tensor) -> int:
    return x.numel() // x.size(-1)


# ---------------------------------------------------------------- dense int8 shadow
# Per-(capturing, stream) 1-entry cache of pre-quantized W8A8 activations for
# shared block_input consumers (MLP shared_expert -> router gate; QSA qkv_proj
# -> index_qk_proj). Cleared at every HC boundary to prevent stale data_ptr
# reuse across layers; gated on shift is None and x._version match.
_PREQUANT_CACHE: dict[
    tuple[bool, int],
    tuple[
        torch.Tensor,
        int,
        int,
        int,
        int,
        bool,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
    ],
] = {}


def _prequant_key(device: torch.device) -> tuple[bool, int]:
    return (
        torch.cuda.is_current_stream_capturing(),
        torch.cuda.current_stream(device).cuda_stream,
    )


def _tensor_version(t: torch.Tensor) -> int:
    return -1 if t.is_inference() else t._version


def _invalidate_prequant_cache(device: torch.device) -> None:
    if _PREQUANT_CACHE:
        _PREQUANT_CACHE.pop(_prequant_key(device), None)


def _rdna_dense_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_i8: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    colsum: torch.Tensor | None = None,
    key: str = "",
) -> torch.Tensor:
    n = _ntok(x)
    key = rdna_rot.key_for(weight_i8, key)
    if (
        _W8A16_DENSE_MIN <= n <= _W8A16_TILE_MAX
        and (n < _W8A8_PREFILL_MIN or not _W8A8_PREFILL_EN or _w8a8_excluded(key))
        and x.dtype == torch.float16
        and weight_i8.dtype == torch.int8
        and weight_i8.is_contiguous()
        and scale.dtype == torch.float16
        and scale.is_contiguous()
        and weight_i8.shape[1] % 32 == 0
        and weight_i8.shape[0] % 4 == 0
        and weight_i8.data_ptr() % 16 == 0
        and (bias is None or (bias.dtype == torch.float16 and bias.is_contiguous()))
        and hasattr(torch.ops._rocm_C, "rdna_gemm_w8a16_smallm")
    ):
        from vllm import _custom_ops as ops

        x2 = x.reshape(-1, x.size(-1)).contiguous()
        if x2.data_ptr() % 16 == 0:
            out = ops.rdna_gemm_w8a16_smallm(x2, weight_i8, scale, bias)
            return out.reshape(*x.shape[:-1], weight_i8.shape[0])
    if 0 < n <= _DECODE_I8_MAX and x.dtype == torch.float16:
        from vllm import _custom_ops as ops

        x2 = x.reshape(-1, x.size(-1)).contiguous()
        if n <= 32:
            out = ops.gemv_i8_rdna2(x2, weight_i8, scale, bias)
        else:
            out = torch.empty((n, weight_i8.shape[0]), dtype=x2.dtype, device=x2.device)
            for s in range(0, n, 32):
                e = min(s + 32, n)
                out[s:e] = ops.gemv_i8_rdna2(x2[s:e], weight_i8, scale, bias)
        return out.reshape(*x.shape[:-1], weight_i8.shape[0])
    if _w8a8_prefill_ok(x, weight_i8) and not _w8a8_excluded(key):
        from vllm import _custom_ops as ops

        x2 = x.reshape(-1, x.size(-1)).contiguous()
        calib.observe(key, x2)
        z = calib.shift_for(key, weight_i8.device)
        b = calib.bias_for(key, weight_i8, scale, bias, torch.float16)
        asym = _W8A8_ASYM and colsum is not None
        if z is None and not calib.capture() and x.is_contiguous():
            ck = _prequant_key(x2.device)
            hit = _PREQUANT_CACHE.get(ck)
            m, k = x2.shape
            ver = _tensor_version(x2)
            if (
                hit is not None
                and hit[1] == x2.data_ptr()
                and hit[2] == ver
                and hit[3] == m
                and hit[4] == k
                and hit[5] == asym
            ):
                if hit[9]:
                    _PREQUANT_CACHE.pop(ck, None)
                out = ops.gemm_w8a8_i8_prequant_act_rdna2(
                    hit[6],
                    hit[7],
                    hit[8],
                    weight_i8,
                    scale,
                    b,
                    w_colsum=colsum,
                    asym=asym,
                )
                return out.reshape(*x.shape[:-1], weight_i8.shape[0])
            if (
                not ck[0]
                and k == 2560
                and hasattr(torch.ops._rocm_C, "w8a8_quant_act_rdna2")
            ):
                a_i8, a_sc, a_base = ops.w8a8_quant_act_rdna2(x2, asym=asym)
                _PREQUANT_CACHE[ck] = (
                    x2,
                    x2.data_ptr(),
                    ver,
                    m,
                    k,
                    asym,
                    a_i8,
                    a_sc,
                    a_base,
                    False,
                )
                out = ops.gemm_w8a8_i8_prequant_act_rdna2(
                    a_i8,
                    a_sc,
                    a_base,
                    weight_i8,
                    scale,
                    b,
                    w_colsum=colsum,
                    asym=asym,
                )
                return out.reshape(*x.shape[:-1], weight_i8.shape[0])
        out = ops.gemm_w8a8_i8_rdna2(
            x2,
            weight_i8,
            scale,
            b,
            w_colsum=colsum,
            asym=asym,
            shift=z,
        )
        return out.reshape(*x.shape[:-1], weight_i8.shape[0])
    from vllm.model_executor.layers.rdna_dense_int8 import is_released, linear_released

    if is_released(weight):
        return linear_released(x, weight_i8, scale, bias)
    return F.linear(x, weight, bias)


def _rdna_dense_gemm_fake(x, weight, weight_i8, scale, bias, colsum=None, key=""):
    return x.new_empty((*x.shape[:-1], weight_i8.shape[0]))


def _rdna_gdn_norm_out_proj(
    x: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    act_is_sigmoid: int,
    weight: torch.Tensor,
    weight_i8: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    colsum: torch.Tensor | None = None,
    key: str = "",
) -> torch.Tensor:
    """Fused GDN gated RMSNorm + out_proj (W8A8 prefill norm+quant, decode GEMV)."""
    m, hv, v = x.shape
    k = hv * v
    key = rdna_rot.key_for(weight_i8, key)
    if (
        m >= _W8A8_PREFILL_MIN
        and _W8A8_PREFILL_EN
        and _w8a8_op_available()
        and not _w8a8_excluded(key)
        and not calib.capture()
        and x.dtype == torch.float16
        and z.dtype == torch.float16
        and norm_weight.dtype == torch.float16
        and v == 128
        and k % 64 == 0
        and weight_i8.dtype == torch.int8
        and z.stride(2) == 1
        and z.stride(1) == v
        and hasattr(torch.ops._rocm_C, "gdn_gated_rms_norm_quant_rdna2")
    ):
        from vllm import _custom_ops as ops

        x_c = x.contiguous()
        asym = _W8A8_ASYM and colsum is not None
        z_shift = calib.shift_for(key, weight_i8.device)
        b = calib.bias_for(key, weight_i8, scale, bias, torch.float16)
        y_i8, y_sc, y_base = ops.gdn_gated_rms_norm_quant_rdna2(
            x_c, z, norm_weight, eps, act_is_sigmoid, asym, z_shift
        )
        return ops.gemm_w8a8_i8_prequant_act_rdna2(
            y_i8,
            y_sc,
            y_base,
            weight_i8,
            scale,
            b,
            w_colsum=colsum,
            asym=asym,
        )

    x_c = x.contiguous()
    norm_out = torch.empty_like(x_c)
    z_arg = (
        z
        if (z.dim() == 3 and z.stride(2) == 1 and z.stride(1) == v)
        else z.reshape(-1, v).contiguous()
    )
    torch.ops._rocm_C.gated_rms_norm(
        norm_out.view(-1, v),
        x_c.view(-1, v),
        z_arg,
        norm_weight,
        eps,
        act_is_sigmoid,
    )
    return _rdna_dense_gemm(
        norm_out.view(m, k), weight, weight_i8, scale, bias, colsum, key
    )


def _rdna_gdn_norm_out_proj_fake(
    x,
    z,
    norm_weight,
    eps,
    act_is_sigmoid,
    weight,
    weight_i8,
    scale,
    bias,
    colsum=None,
    key="",
):
    return x.new_empty((x.shape[0], weight_i8.shape[0]))


def _rdna_qsa_gate_o_proj(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    weight_i8: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor | None,
    colsum: torch.Tensor | None = None,
    key: str = "",
) -> torch.Tensor:
    """Fused QSA output gate (x * sigmoid(gate)) + o_proj.

    Prefill (M >= _W8A8_PREFILL_MIN) quantizes x * sigmoid(gate) directly into
    int8 for gemm_w8a8_i8_prequant_act_rdna2; decode / W8A8-excluded / calibration
    capture runs native HIP fp16 mul_sigmoid + _rdna_dense_gemm (zero Triton).
    """
    m, k = x.shape
    key = rdna_rot.key_for(weight_i8, key)
    if (
        m >= _W8A8_PREFILL_MIN
        and _W8A8_PREFILL_EN
        and _w8a8_op_available()
        and not _w8a8_excluded(key)
        and not calib.capture()
        and x.dtype == torch.float16
        and gate.dtype == torch.float16
        and k % 64 == 0
        and weight_i8.dtype == torch.int8
        and hasattr(torch.ops._rocm_C, "qsa_gate_mul_quant_rdna2")
    ):
        from vllm import _custom_ops as ops

        x_c = x.contiguous()
        g_c = gate.contiguous()
        asym = _W8A8_ASYM and colsum is not None
        z_shift = calib.shift_for(key, weight_i8.device)
        b = calib.bias_for(key, weight_i8, scale, bias, torch.float16)
        y_i8, y_sc, y_base = ops.qsa_gate_mul_quant_rdna2(x_c, g_c, asym, z_shift)
        return ops.gemm_w8a8_i8_prequant_act_rdna2(
            y_i8,
            y_sc,
            y_base,
            weight_i8,
            scale,
            b,
            w_colsum=colsum,
            asym=asym,
        )

    if (
        x.dtype == torch.float16
        and gate.dtype == torch.float16
        and k % 8 == 0
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "qsa_gate_mul_f16_rdna2")
    ):
        from vllm import _custom_ops as ops

        gated = ops.qsa_gate_mul_f16_rdna2(x.contiguous(), gate.contiguous())
    else:
        gated = x * torch.sigmoid(gate)
    return _rdna_dense_gemm(gated, weight, weight_i8, scale, bias, colsum, key)


def _rdna_qsa_gate_o_proj_fake(
    x,
    gate,
    weight,
    weight_i8,
    scale,
    bias,
    colsum=None,
    key="",
):
    return x.new_empty((x.shape[0], weight_i8.shape[0]))


# ---------------------------------------------------------------- hyper-connection mix
def _hc_inj_cols(w_down: torch.Tensor, lora_rank: int, hc_count: int) -> int:
    """Width of the injection logits in the down projection (0 without them)."""
    # injection width = hc_count columns at offset lora_rank (eager split),
    # in a packed w_down of [hc_lowrank + hc_count + pad] rows — the 12-row
    # alignment pad is NOT injection (the Oct-era stale binary returned the
    # full padded buffer, which started this chase; the Dec source returns
    # min(kHC, N-R) dense and a rebuild of _rocm_C is the real fix).
    return max(0, min(hc_count, w_down.shape[0] - lora_rank))


def _rdna_hc_mix(
    xn: torch.Tensor,
    w_down: torch.Tensor,
    w_down_i8: torch.Tensor | None,
    s_down: torch.Tensor | None,
    w_up: torch.Tensor,
    w_up_i8: torch.Tensor | None,
    s_up: torch.Tensor | None,
    lora_rank: int,
    hc_count: int,
    w_down_colsum: torch.Tensor | None = None,
    w_up_colsum: torch.Tensor | None = None,
    down_key: str = "",
    up_key: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (block_input [M, H], injection [M, n_inj]).

    ``injection`` holds the raw HC injection logits, columns
    ``lora_rank:lora_rank + n_inj`` of the down projection (n_inj is 0 for a
    down weight without injection rows). It is a separate contiguous tensor:
    the caller needs no strided slice, which a compiled piecewise graph would
    have to copy (and which it specializes on the trace-time stride of).
    """
    n = _ntok(xn)
    _invalidate_prequant_cache(xn.device)
    down_key = rdna_rot.key_for(w_down_i8, down_key)
    use_hc_w8a16 = (
        w_down_i8 is not None
        and s_down is not None
        and w_up_i8 is not None
        and s_up is not None
        and hasattr(torch.ops._rocm_C, "rdna_hc_mix_prefill_i8")
    )
    hc_max = (
        _DECODE_MAX
        if use_hc_w8a16
        else (_HC_I8_MAX if w_down_i8 is not None else _DECODE_MAX)
    )
    if 0 < n <= hc_max and xn.dtype == torch.float16 and xn.is_contiguous():
        from vllm import _custom_ops as ops

        wd, sd = (w_down_i8, s_down) if w_down_i8 is not None else (w_down, None)
        wu, su = (w_up_i8, s_up) if w_up_i8 is not None else (w_up, None)
        n_inj = _hc_inj_cols(wd, lora_rank, hc_count)
        lora, inj = ops.rdna_gemv_act(xn, wd, sd, lora_rank, 1.0 / hc_count, n_inj)
        block_input = ops.rdna_hc_up_gate_mix(lora, wu, su, xn, hc_count)
        # rdna_gemv_act returns inj as a strided column slice of its lora
        # buffer; the fake (and every other return path) promises a dense
        # tensor, so materialize it here or inductor's stride guard fails.
        return block_input, inj.contiguous()
    # prefill / fallback: the original op sequence
    from vllm.model_executor.layers.rdna_dense_int8 import weight_for_gemm
    from vllm.models.qwen4_exp.amd.ops.hc import hc_gate_mix, hc_silu

    calib.observe(down_key, xn)
    if (
        _HC_W8A8_DOWN_EN
        and w_down_i8 is not None
        and s_down is not None
        and _w8a8_op_available()
        and xn.dtype == torch.float16
        and n >= _W8A8_PREFILL_MIN
        and xn.size(-1) % 64 == 0
        and w_down_i8.dtype == torch.int8
    ):
        from vllm import _custom_ops as ops

        zd = calib.shift_for(down_key, w_down_i8.device)
        bd = calib.bias_for(down_key, w_down_i8, s_down, None, torch.float16)
        dai = ops.gemm_w8a8_i8_rdna2(
            xn,
            w_down_i8,
            s_down,
            bd,
            w_colsum=w_down_colsum,
            asym=_W8A8_ASYM and w_down_colsum is not None,
            shift=zd,
        )
        if (
            _HC_W8A8_UP_EN
            and w_up_i8 is not None
            and s_up is not None
            and hasattr(torch.ops._rocm_C, "rdna_hc_up_gate_mix_prefill_i8")
            and hc_count == 4
            and xn.is_contiguous()
            and lora_rank % 64 == 0
            and w_up_i8.shape[1] == lora_rank
            and w_up_i8.shape[0] == xn.shape[1]
            and xn.shape[1] % (32 * hc_count) == 0
            and dai.stride(0) % 8 == 0
        ):
            if calib.capture() and up_key:
                calib.observe(
                    up_key,
                    F.silu(dai[:, :lora_rank].float() / hc_count).to(dai.dtype),
                )
            # The prefill GEMM reads the rotated copy of the up weight when
            # the loader built one (see rdna_w8a8_rot); decode and the
            # fallbacks below always use the plain `w_up_i8`/`s_up`.
            wu, su, cu, up_rot = rdna_rot.select(up_key, w_up_i8, s_up, w_up_colsum)
            assert wu is not None and su is not None
            block_input = ops.rdna_hc_up_gate_mix_prefill_i8(
                dai,
                wu,
                su,
                xn,
                lora_rank,
                hc_count,
                w_colsum=cu,
                asym=_HC_UP_ASYM and cu is not None,
                shift=calib.shift_for(up_key, wu.device),
                bias=calib.bias_for(up_key, wu, su, None, torch.float32, up_rot),
                rot=up_rot,
            )
        else:
            w_up = weight_for_gemm(w_up, w_up_i8, s_up)
            if (
                _HC_PREFILL_FUSED
                and _hc_fused_available()
                and hc_count == 4
                and xn.dtype == torch.float16
                and xn.dim() == 2
                and xn.is_contiguous()
                and w_up.dtype == torch.float16
                and w_up.is_contiguous()
                and lora_rank % 32 == 0
                and w_up.shape[1] == lora_rank
                and w_up.shape[0] == xn.shape[1]
                and xn.shape[1] % (32 * hc_count) == 0
                and dai.stride(0) % 8 == 0
            ):
                block_input = ops.rdna_hc_up_gate_mix_prefill(
                    dai, w_up, xn, lora_rank, hc_count
                )
            else:
                lora = hc_silu(dai[:, :lora_rank].contiguous(), hc_count)
                gate = _linear_padded_m(lora, w_up)
                block_input = hc_gate_mix(xn, gate, hc_count)
        inj = dai[
            :, lora_rank : lora_rank + _hc_inj_cols(w_down_i8, lora_rank, hc_count)
        ]
        return block_input, inj.contiguous()

    if (
        use_hc_w8a16
        and hc_count == 4
        and xn.dtype == torch.float16
        and xn.dim() == 2
        and xn.is_contiguous()
        and xn.data_ptr() % 16 == 0
        and xn.size(-1) % (32 * hc_count) == 0
        and lora_rank % 32 == 0
        and w_down_i8 is not None
        and s_down is not None
        and w_up_i8 is not None
        and s_up is not None
        and w_down_i8.dtype == torch.int8
        and w_up_i8.dtype == torch.int8
        and w_down_i8.is_contiguous()
        and w_up_i8.is_contiguous()
        and w_down_i8.data_ptr() % 16 == 0
        and w_up_i8.data_ptr() % 16 == 0
        and w_down_i8.shape[1] == xn.shape[1]
        and w_down_i8.shape[0] >= lora_rank
        and w_down_i8.shape[0] % 4 == 0
        and w_up_i8.shape[0] == xn.shape[1]
        and w_up_i8.shape[1] == lora_rank
        and s_down.dtype == torch.float16
        and s_down.is_contiguous()
        and s_up.dtype == torch.float16
        and s_up.is_contiguous()
    ):
        from vllm import _custom_ops as ops

        out = ops.rdna_hc_mix_prefill_i8(
            xn, w_down_i8, s_down, w_up_i8, s_up, lora_rank, hc_count
        )
        # same strided-slice kernel family as the fused prefill above
        return out[0], out[1].contiguous()

    # Both w_down and w_up can be live together (e.g. rdna_hc_mix_prefill),
    # so dequantize them into distinct scratch slots.
    w_down = weight_for_gemm(w_down, w_down_i8, s_down, slot=0)
    w_up = weight_for_gemm(w_up, w_up_i8, s_up, slot=1)
    if _HC_PREFILL_FUSED and _hc_fused_prefill_ok(
        xn, w_down, w_up, lora_rank, hc_count
    ):
        from vllm import _custom_ops as ops

        if _HC_PREFILL_FUSED == 2:
            # the fused prefill kernel returns inj as a strided column slice
            # of its dai buffer — same fake-contract issue as the decode path
            out = ops.rdna_hc_mix_prefill(xn, w_down, w_up, lora_rank, hc_count)
            return out[0], out[1].contiguous()
        dai = _linear_padded_m(xn, w_down)
        block_input = ops.rdna_hc_up_gate_mix_prefill(
            dai, w_up, xn, lora_rank, hc_count
        )
    else:
        dai = _linear_padded_m(xn, w_down)
        lora = hc_silu(dai[:, :lora_rank].contiguous(), hc_count)
        gate = _linear_padded_m(lora, w_up)
        block_input = hc_gate_mix(xn, gate, hc_count)
    inj = dai[:, lora_rank : lora_rank + _hc_inj_cols(w_down, lora_rank, hc_count)]
    return block_input, inj.contiguous()


# Pad the GEMM row count (tokens) of the prefill HC GEMMs to a multiple of
# this. TunableOp rows are keyed by the exact row count, and a mixed
# prefill/decode step has an arbitrary one (chunk + decode tokens). Off a
# tuned row, rocBLAS's heuristic runs the skinny down GEMM (N=336, K=10240) at
# ~4 TF/s (0.89 ms at M=512 vs 0.21 ms tuned) -- ~60 ms per 512-token step
# over 97 HC mixes. Padding maps every row count onto the 64-step rows shipped
# in tunableop/<profile>/. 0 disables.
_HC_PAD_M = int(os.environ.get("VLLM_RDNA_HC_PAD_M", "64") or 0)


# Prefill (M > 8) HC mix kernels (csrc/rocm/hc_prefill_rdna2.cu):
#   0  torch: rocBLAS down, Triton silu, rocBLAS up writing the [M, 4H] gate,
#      Triton gate mix
#   1  rocBLAS down + one fused silu/up-GEMM/sigmoid/mix kernel (no gate tensor)
#   2  split-K HIP down GEMM + the fused kernel (default; the ops exist only in
#      gfx1030 builds, elsewhere this falls back to 0)
_HC_PREFILL_FUSED = int(os.environ.get("VLLM_RDNA_HC_PREFILL_FUSED", "2") or 0)
_HC_FUSED_AVAILABLE: bool | None = None


def _hc_fused_available() -> bool:
    global _HC_FUSED_AVAILABLE
    if _HC_FUSED_AVAILABLE is None:
        import vllm._custom_ops  # noqa: F401  (loads _rocm_C)
        from vllm.platforms.rocm import on_gfx10x

        _HC_FUSED_AVAILABLE = on_gfx10x() and hasattr(
            torch.ops._rocm_C, "rdna_hc_mix_prefill"
        )
        logger.info(
            "rdna_hc_mix prefill: %s",
            f"fused HIP mode {_HC_PREFILL_FUSED}"
            if _HC_FUSED_AVAILABLE and _HC_PREFILL_FUSED
            else "torch",
        )
    return _HC_FUSED_AVAILABLE


def _hc_fused_prefill_ok(
    xn: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    lora_rank: int,
    hc_count: int,
) -> bool:
    return (
        _hc_fused_available()
        and hc_count == 4
        and xn.dtype == torch.float16
        and xn.dim() == 2
        and xn.is_contiguous()
        and w_down.dtype == torch.float16
        and w_up.dtype == torch.float16
        and w_down.is_contiguous()
        and w_up.is_contiguous()
        and lora_rank % 32 == 0
        and w_up.shape[1] == lora_rank
        and w_up.shape[0] == xn.shape[1]
        and xn.shape[1] % (32 * hc_count) == 0
        and w_down.shape[1] == xn.shape[1]
        and w_down.shape[0] % 8 == 0
    )


def _hip_prefill_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """X @ weight.T on the batch-invariant dense HIP GEMM when
    VLLM_RDNA_HIP_PREFILL_GEMM is on (gfx1030, fp16, more rows than the decode
    GEMVs take); None when it does not apply."""
    from vllm.model_executor.layers import utils

    if not (
        utils._RDNA_HIP_PREFILL_GEMM
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and x.numel() // max(1, x.size(-1)) > _HIP_PREFILL_MIN_ROWS
    ):
        return None
    from vllm.platforms.rocm import on_gfx1030

    if not on_gfx1030():
        return None
    return utils._rdna_hip_prefill_gemm(x, weight, None)


def _linear_padded_m(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = _hip_prefill_linear(x, weight)
    if out is not None:
        return out
    m = x.shape[0]
    if _HC_PAD_M <= 0 or x.dim() != 2 or m % _HC_PAD_M == 0:
        return F.linear(x, weight)
    mp = (m + _HC_PAD_M - 1) // _HC_PAD_M * _HC_PAD_M
    xp = x.new_empty((mp, x.shape[1]))
    xp[:m].copy_(x)
    xp[m:].zero_()
    return F.linear(xp, weight)[:m]


def _rdna_hc_mix_fake(
    xn,
    w_down,
    w_down_i8,
    s_down,
    w_up,
    w_up_i8,
    s_up,
    lora_rank,
    hc_count,
    w_down_colsum=None,
    w_up_colsum=None,
    down_key="",
    up_key="",
):
    m = xn.shape[0]
    wd = w_down_i8 if w_down_i8 is not None else w_down
    # inj width follows the real paths' geometry helper, not hc_count — the
    # fake must agree with the real output for checkpoints where the two
    # differ (found by the Qwen4-on-branch boot, attempt 4 cold compile).
    n_inj = _hc_inj_cols(wd, lora_rank, hc_count)
    return (
        xn.new_empty((m, xn.shape[1] // hc_count)),
        xn.new_empty((m, n_inj)),
    )


# ---------------------------------------------------------------- shared expert
def _rdna_shared_expert(
    x: torch.Tensor,
    w1: torch.Tensor,
    w1_i8: torch.Tensor | None,
    s1: torch.Tensor | None,
    w2: torch.Tensor,
    w2_i8: torch.Tensor | None,
    s2: torch.Tensor | None,
    w_gate: torch.Tensor,
    w1_colsum: torch.Tensor | None = None,
    w2_colsum: torch.Tensor | None = None,
    gu_key: str = "",
    down_key: str = "",
) -> torch.Tensor:
    """Per-rank partial of sigmoid(w_gate.x) * down(silu(gate)*up); caller reduces."""
    n = _ntok(x)
    use_se_w8a16 = (
        w1_i8 is not None
        and s1 is not None
        and w2_i8 is not None
        and s2 is not None
        and hasattr(torch.ops._rocm_C, "rdna_se_gate_up_tile_i8")
        and hasattr(torch.ops._rocm_C, "rdna_se_down_tile_i8")
    )
    if (
        use_se_w8a16
        and _DECODE_MAX < n <= _W8A16_TILE_MAX
        and (n < _W8A8_PREFILL_MIN or not _W8A8_PREFILL_EN)
        and x.dtype == torch.float16
        and x.dim() == 2
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w1_i8 is not None
        and s1 is not None
        and w2_i8 is not None
        and s2 is not None
        and w1_i8.dtype == torch.int8
        and w2_i8.dtype == torch.int8
        and w1_i8.is_contiguous()
        and w2_i8.is_contiguous()
        and w1_i8.data_ptr() % 16 == 0
        and w2_i8.data_ptr() % 16 == 0
        and w1_i8.shape[0] % 32 == 0
        and w1_i8.shape[0] // 32 + 1 <= 128
        and w1_i8.shape[1] == x.size(1)
        and w1_i8.shape[1] % 32 == 0
        and w2_i8.shape[1] == w1_i8.shape[0] // 2
        and w2_i8.shape[1] % 32 == 0
        and w2_i8.shape[0] % 4 == 0
        and s1.dtype == torch.float16
        and s1.is_contiguous()
        and s2.dtype == torch.float16
        and s2.is_contiguous()
        and w_gate.dtype == torch.float16
        and w_gate.is_contiguous()
        and w_gate.numel() == x.size(1)
        and w_gate.data_ptr() % 16 == 0
    ):
        from vllm import _custom_ops as ops

        act, gate = ops.rdna_se_gate_up_tile_i8(x, w1_i8, s1, w_gate)
        return ops.rdna_se_down_tile_i8(act, w2_i8, s2, gate)
    se_max = _DECODE_I8_MAX if w1_i8 is not None else _SE_DECODE_MAX
    if w1_i8 is None and w2_i8 is None and w2.shape[-1] % 32 == 0:
        # Beyond the GEMV rows the split-K tile kernels and rocBLAS both give a
        # token a result that depends on its batch; the dense HIP GEMM does not.
        hip_gu = _hip_prefill_linear(x, w1) if n > _HIP_PREFILL_MIN_ROWS else None
        if hip_gu is not None:
            half = hip_gu.shape[-1] // 2
            act = F.silu(hip_gu[..., :half]) * hip_gu[..., half:]
            out = _hip_prefill_linear(act, w2)
            gate = _hip_prefill_linear(x, w_gate.reshape(1, -1))
            if out is not None and gate is not None:
                return torch.sigmoid(gate) * out
    if (
        0 < n <= se_max
        and x.dtype == torch.float16
        and x.dim() == 2
        and x.is_contiguous()
    ):
        from vllm import _custom_ops as ops

        a, sa = (w1_i8, s1) if w1_i8 is not None else (w1, None)
        b, sb = (w2_i8, s2) if w2_i8 is not None else (w2, None)
        if (
            w1_i8 is None
            and 0 < _SE_TILE_MIN <= n
            and w1.shape[0] % 32 == 0
            and w1.shape[0] <= 4064  # one arrival ticket per 16-row tile
            and w1.shape[1] % 32 == 0
        ):
            act, gate = ops.rdna_se_gate_up_tile(x, w1, w_gate)
            if (
                _SE_DOWN_TILE
                and w2_i8 is None
                and w2.shape[1] % 32 == 0
                and w2.shape[0] % 4 == 0
            ):
                return ops.rdna_se_down_tile(act, w2, gate)
        else:
            act, gate = ops.rdna_se_gate_up_silu(x, a, sa, w_gate)
        return ops.rdna_se_down_gated(act, b, sb, gate)
    if (
        w1_i8 is not None
        and w2_i8 is not None
        and s1 is not None
        and s2 is not None
        and _w8a8_prefill_ok(x, w1_i8)
        and w2_i8.size(-1) % 32 == 0
        and not (_w8a8_excluded(gu_key) and _w8a8_excluded(down_key))
    ):
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.rdna_dense_int8 import weight_for_gemm

        x2 = x.reshape(-1, x.size(-1)).contiguous()
        if (
            not calib.capture()
            and not _w8a8_excluded(gu_key)
            and not _w8a8_excluded(down_key)
            and w_gate.dtype == torch.float16
            and w_gate.numel() == x2.size(-1)
            and hasattr(torch.ops._rocm_C, "se_prefill_w8a8_rdna2")
        ):
            z1 = calib.shift_for(gu_key, w1_i8.device)
            asym1 = _W8A8_ASYM and w1_colsum is not None
            x_i8_out = x_sc_out = x_base_out = None
            if z1 is None and x.is_contiguous() and x2.size(-1) == 2560:
                m_se, k_se = x2.shape
                x_i8_out = torch.empty((m_se, k_se), dtype=torch.int8, device=x2.device)
                x_sc_out = torch.empty((m_se,), dtype=torch.float32, device=x2.device)
                x_base_out = torch.empty((m_se,), dtype=torch.float32, device=x2.device)
            out = ops.se_prefill_w8a8_rdna2(
                x2,
                w1_i8,
                s1,
                calib.bias_for(gu_key, w1_i8, s1, None, torch.float16),
                w1_colsum if _W8A8_ASYM else None,
                z1,
                w2_i8,
                s2,
                calib.bias_for(down_key, w2_i8, s2, None, torch.float16),
                w2_colsum if _W8A8_ASYM else None,
                calib.shift_for(down_key, w2_i8.device),
                w_gate.reshape(-1).contiguous(),
                _W8A8_ASYM,
                x_i8_out,
                x_sc_out,
                x_base_out,
            )
            if x_i8_out is not None:
                _PREQUANT_CACHE[_prequant_key(x2.device)] = (
                    x2,
                    x2.data_ptr(),
                    _tensor_version(x2),
                    x2.shape[0],
                    x2.shape[1],
                    asym1,
                    x_i8_out,
                    x_sc_out,
                    x_base_out,
                    True,
                )
            return out.reshape(*x.shape[:-1], out.shape[-1])
        if not _w8a8_excluded(gu_key):
            calib.observe(gu_key, x2)
            gu = ops.gemm_w8a8_i8_rdna2(
                x2,
                w1_i8,
                s1,
                calib.bias_for(gu_key, w1_i8, s1, None, torch.float16),
                w_colsum=w1_colsum,
                asym=_W8A8_ASYM and w1_colsum is not None,
                shift=calib.shift_for(gu_key, w1_i8.device),
            )
        else:
            gu = F.linear(x2, weight_for_gemm(w1, w1_i8, s1))
        half = gu.shape[-1] // 2
        act = (F.silu(gu[..., :half]) * gu[..., half:]).contiguous()
        if not _w8a8_excluded(down_key):
            calib.observe(down_key, act)
            out = ops.gemm_w8a8_i8_rdna2(
                act,
                w2_i8,
                s2,
                calib.bias_for(down_key, w2_i8, s2, None, torch.float16),
                w_colsum=w2_colsum,
                asym=_W8A8_ASYM and w2_colsum is not None,
                shift=calib.shift_for(down_key, w2_i8.device),
            )
        else:
            out = F.linear(act, weight_for_gemm(w2, w2_i8, s2))
        if (
            x2.size(-1) % 8 == 0
            and w_gate.dtype == torch.float16
            and hasattr(torch.ops._rocm_C, "se_gate_mul_f16_rdna2")
        ):
            ops.se_gate_mul_f16_rdna2(x2, w_gate.reshape(-1).contiguous(), out)
            return out.reshape(*x.shape[:-1], out.shape[-1])
        out = out.reshape(*x.shape[:-1], out.shape[-1])
        return torch.sigmoid(F.linear(x, w_gate.reshape(1, -1))) * out
    from vllm.model_executor.layers.rdna_dense_int8 import weight_for_gemm

    # Consume w1 before dequantizing w2 so both fit on the default scratch slot.
    gu = F.linear(x, weight_for_gemm(w1, w1_i8, s1))
    half = gu.shape[-1] // 2
    act = F.silu(gu[..., :half]) * gu[..., half:]
    out = F.linear(act, weight_for_gemm(w2, w2_i8, s2))
    if (
        _w8a8_op_available()
        and x.dtype == torch.float16
        and out.dtype == torch.float16
        and w_gate.dtype == torch.float16
        and x.size(-1) % 8 == 0
        and out.size(-1) == x.size(-1)
        and w_gate.numel() == x.size(-1)
        and hasattr(torch.ops._rocm_C, "se_gate_mul_f16_rdna2")
    ):
        from vllm import _custom_ops as ops

        x2 = x.reshape(-1, x.size(-1)).contiguous()
        out2 = out.reshape(-1, out.size(-1)).contiguous()
        ops.se_gate_mul_f16_rdna2(x2, w_gate.reshape(-1).contiguous(), out2)
        return out2.reshape(*x.shape[:-1], out.shape[-1])
    return torch.sigmoid(F.linear(x, w_gate.reshape(1, -1))) * out


def _rdna_shared_expert_fake(
    x,
    w1,
    w1_i8,
    s1,
    w2,
    w2_i8,
    s2,
    w_gate,
    w1_colsum=None,
    w2_colsum=None,
    gu_key="",
    down_key="",
):
    n_out = w2_i8.shape[0] if w2_i8 is not None else w2.shape[0]
    return x.new_empty((*x.shape[:-1], n_out))


_HC_COMBINE_QUANT_EN = os.environ.get("VLLM_RDNA_HC_COMBINE_QUANT", "1") != "0"
_HC_QUANT_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_hc_quant_scratch(
    device: torch.device, m: int, dim: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if torch.cuda.is_current_stream_capturing():
        return (
            torch.empty((m, dim), dtype=torch.int8, device=device),
            torch.empty((m,), dtype=torch.float32, device=device),
            torch.empty((m,), dtype=torch.float32, device=device),
        )
    idx = device.index or 0
    buf = _HC_QUANT_SCRATCH.get(idx)
    if buf is None or buf[0].shape[0] < m or buf[0].shape[1] != dim:
        y_i8 = torch.empty((m, dim), dtype=torch.int8, device=device)
        y_sc = torch.empty((m,), dtype=torch.float32, device=device)
        y_base = torch.empty((m,), dtype=torch.float32, device=device)
        _HC_QUANT_SCRATCH[idx] = (y_i8, y_sc, y_base)
        return y_i8, y_sc, y_base
    return buf[0][:m], buf[1][:m], buf[2][:m]


def _rdna_hc_combine_mix(
    residual: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    w_down: torch.Tensor,
    w_down_i8: torch.Tensor | None,
    s_down: torch.Tensor | None,
    w_up: torch.Tensor,
    w_up_i8: torch.Tensor | None,
    s_up: torch.Tensor | None,
    lora_rank: int,
    hc_count: int,
    w_down_colsum: torch.Tensor | None = None,
    w_up_colsum: torch.Tensor | None = None,
    down_key: str = "",
    up_key: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = _ntok(residual)
    _invalidate_prequant_cache(residual.device)
    if (
        _HC_COMBINE_QUANT_EN
        and _HC_W8A8_DOWN_EN
        and not calib.capture()
        and w_down_i8 is not None
        and s_down is not None
        and _w8a8_op_available()
        and hasattr(torch.ops._rocm_C, "hc_combine_norm_quant_rdna2")
        and hasattr(torch.ops._rocm_C, "gemm_w8a8_i8_prequant_act_rdna2")
        and residual.dtype == torch.float16
        and residual.is_contiguous()
        and prev_block_output.is_contiguous()
        and prev_injection.dim() == 2
        and prev_injection.stride(1) == 1
        and norm_weight.is_contiguous()
        and hc_count == 4
        and residual.size(-1) == 10240
        and n >= _W8A8_PREFILL_MIN
        and w_down_i8.dtype == torch.int8
    ):
        from vllm import _custom_ops as ops

        down_key = rdna_rot.key_for(w_down_i8, down_key)
        asym_down = _W8A8_ASYM and w_down_colsum is not None
        zd = calib.shift_for(down_key, w_down_i8.device)
        bd = calib.bias_for(down_key, w_down_i8, s_down, None, torch.float16)

        out = torch.empty_like(residual)
        xn = torch.empty_like(residual)
        y_i8, y_sc, y_base = _get_hc_quant_scratch(residual.device, n, 10240)
        ops.hc_combine_norm_quant_rdna2(
            residual,
            prev_block_output,
            prev_injection,
            norm_weight,
            zd,
            out,
            xn,
            y_i8,
            y_sc,
            y_base,
            hc_count,
            eps,
            asym_down,
        )
        inj_cols = _hc_inj_cols(w_down_i8, lora_rank, hc_count)
        if (
            _HC_W8A8_UP_EN
            and w_up_i8 is not None
            and s_up is not None
            and hasattr(torch.ops._rocm_C, "rdna_hc_down_up_mix_prefill_i8")
            and lora_rank % 64 == 0
            and w_down_i8.shape[0] % 8 == 0
            and w_up_i8.shape[1] == lora_rank
            and w_up_i8.shape[0] == xn.shape[1]
        ):
            wu, su, cu, up_rot = rdna_rot.select(up_key, w_up_i8, s_up, w_up_colsum)
            assert wu is not None and su is not None
            inj = torch.empty(
                (n, inj_cols), dtype=residual.dtype, device=residual.device
            )
            block_input = ops.rdna_hc_down_up_mix_prefill_i8(
                y_i8,
                y_sc,
                y_base,
                w_down_i8,
                s_down,
                bd,
                w_down_colsum if asym_down else None,
                asym_down,
                wu,
                su,
                xn,
                lora_rank,
                hc_count,
                w_up_colsum=cu,
                asym_up=_HC_UP_ASYM and cu is not None,
                up_shift=calib.shift_for(up_key, wu.device),
                up_bias=calib.bias_for(up_key, wu, su, None, torch.float32, up_rot),
                rot=up_rot,
                inj_out=inj if inj_cols > 0 else None,
            )
            return out, block_input, inj
        dai = ops.gemm_w8a8_i8_prequant_act_rdna2(
            y_i8,
            y_sc,
            y_base,
            w_down_i8,
            s_down,
            bd,
            w_colsum=w_down_colsum,
            asym=asym_down,
        )
        if (
            _HC_W8A8_UP_EN
            and w_up_i8 is not None
            and s_up is not None
            and hasattr(torch.ops._rocm_C, "rdna_hc_up_gate_mix_prefill_i8")
            and lora_rank % 64 == 0
            and w_up_i8.shape[1] == lora_rank
            and w_up_i8.shape[0] == xn.shape[1]
            and dai.stride(0) % 8 == 0
        ):
            wu, su, cu, up_rot = rdna_rot.select(up_key, w_up_i8, s_up, w_up_colsum)
            assert wu is not None and su is not None
            inj = torch.empty((n, inj_cols), dtype=dai.dtype, device=dai.device)
            block_input = ops.rdna_hc_up_gate_mix_prefill_i8(
                dai,
                wu,
                su,
                xn,
                lora_rank,
                hc_count,
                w_colsum=cu,
                asym=_HC_UP_ASYM and cu is not None,
                shift=calib.shift_for(up_key, wu.device),
                bias=calib.bias_for(up_key, wu, su, None, torch.float32, up_rot),
                rot=up_rot,
                inj_out=inj,
            )
            return out, block_input, inj
        else:
            from vllm.model_executor.layers.rdna_dense_int8 import weight_for_gemm
            from vllm.models.qwen4_exp.amd.ops.hc import hc_gate_mix, hc_silu

            w_up_fp16 = weight_for_gemm(w_up, w_up_i8, s_up)
            lora = hc_silu(dai[:, :lora_rank].contiguous(), hc_count)
            gate = _linear_padded_m(lora, w_up_fp16)
            block_input = hc_gate_mix(xn, gate, hc_count)
            inj = dai[:, lora_rank : lora_rank + inj_cols].contiguous()
            return out, block_input, inj

    from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm

    out, xn = hc_combine_norm(
        residual, prev_block_output, prev_injection, norm_weight, eps, hc_count
    )
    block_input, inj = _rdna_hc_mix(
        xn,
        w_down,
        w_down_i8,
        s_down,
        w_up,
        w_up_i8,
        s_up,
        lora_rank,
        hc_count,
        w_down_colsum,
        w_up_colsum,
        down_key,
        up_key,
    )
    return out, block_input, inj


def _rdna_hc_combine_mix_fake(
    residual,
    prev_block_output,
    prev_injection,
    norm_weight,
    eps,
    w_down,
    w_down_i8,
    s_down,
    w_up,
    w_up_i8,
    s_up,
    lora_rank,
    hc_count,
    w_down_colsum=None,
    w_up_colsum=None,
    down_key="",
    up_key="",
):
    h = residual.shape[-1] // hc_count
    wd = w_down_i8 if w_down_i8 is not None else w_down
    n_inj = _hc_inj_cols(wd, lora_rank, hc_count)
    return (
        residual.new_empty(residual.shape),
        residual.new_empty((*residual.shape[:-1], h)),
        residual.new_empty((*residual.shape[:-1], n_inj)),
    )


direct_register_custom_op(
    op_name="rdna_dense_gemm",
    op_func=_rdna_dense_gemm,
    mutates_args=[],
    fake_impl=_rdna_dense_gemm_fake,
)
direct_register_custom_op(
    op_name="rdna_hc_mix",
    op_func=_rdna_hc_mix,
    mutates_args=[],
    fake_impl=_rdna_hc_mix_fake,
)
direct_register_custom_op(
    op_name="rdna_hc_combine_mix",
    op_func=_rdna_hc_combine_mix,
    mutates_args=[],
    fake_impl=_rdna_hc_combine_mix_fake,
)
direct_register_custom_op(
    op_name="rdna_shared_expert",
    op_func=_rdna_shared_expert,
    mutates_args=[],
    fake_impl=_rdna_shared_expert_fake,
)
direct_register_custom_op(
    op_name="rdna_gdn_norm_out_proj",
    op_func=_rdna_gdn_norm_out_proj,
    mutates_args=[],
    fake_impl=_rdna_gdn_norm_out_proj_fake,
)
direct_register_custom_op(
    op_name="rdna_qsa_gate_o_proj",
    op_func=_rdna_qsa_gate_o_proj,
    mutates_args=[],
    fake_impl=_rdna_qsa_gate_o_proj_fake,
)

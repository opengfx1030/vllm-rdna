# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A16 GPTQ kernel for AMD RDNA2 (gfx1030) — fp16 only.

Drop-in replacement for ExllamaLinearKernel on RDNA2. Two HIP kernels live in
``csrc/rocm/q_gemm_rdna2.cu`` (decode) and
``csrc/rocm/q_gemm_rdna2_prefill.cu`` (multi-config prefill), exposed via
``torch.ops._rocm_C.gptq_gemm_rdna2`` and
``torch.ops._rocm_C.gptq_gemm_rdna2_prefill``. The dispatcher selects
between them (and a fallthrough to upstream ``gptq_gemm`` Exllama) based on
(M, K, N).

gfx1030 has no ``v_dot2_f32_bf16`` (that landed on RDNA3, gfx1100+),
We restrict to fp16 only. bf16-trained checkpoints should be quantized
to fp16. RDNA3 (gfx1100) has a separate kernel that retains the bf16 path
— see ``q_gemm_rdna3.cu`` in the upstream tree.

Registered ahead of Hybrid and TritonW4A16LinearKernel for gfx1030 auto
select. Force Hybrid with ``--linear-backend rdna_hybrid``. Falls through
to Triton on non-RDNA2 ROCm devices (e.g. CDNA/MI300).
"""

import os

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    pack_quantized_values_into_int32,
)
from vllm.model_executor.parameter import BasevLLMParameter, permute_param_layout_
from vllm.platforms import current_platform
from vllm.platforms.rocm import on_gfx10x
from vllm.scalar_type import scalar_types
from vllm.utils.torch_utils import direct_register_custom_op

from .MPLinearKernel import MPLinearKernel, MPLinearLayerConfig

# W4A8 (int4 weights, int8 activations) prefill GEMM gate. Opt-in: the env
# var must be exactly "1" at construction time (read once in
# process_weights_after_loading) for the dispatcher to try the W4A8 path.
# Default is OFF, so unset (or any value other than "1") preserves the
# existing gptq_gemm_rdna2_prefill behaviour byte-for-byte.
W4A8_ENV_VAR = "VLLM_RDNA2_W4A8_SDOT4"
# Opt-in AWQ/GPTQ -> W8A8 (per-channel int8 weight + dynamic per-token int8
# activation) conversion at weight-load time on gfx1030:
#   "0" / unset : off (default)
#   "1" / "only": convert weights to symmetric int8 + release int4 weights,
#                 running gemv_i8_rdna2 (M<=max) and gemm_w8a8_i8_rdna2 (M>max)
#   "prefill"   : keep int4 weights for W4A16 decode and run gemm_w8a8_i8_rdna2
#                 for prefill (M >= VLLM_RDNA_DENSE_W8A8_MIN_ROWS)
AWQ_W8A8_ENV_VAR = "VLLM_RDNA2_AWQ_W8A8"
# W4A8 is prefill-only: decode (M < W4A8_MIN_ROWS) keeps the W4A16 arms. The
# wired config is a8_lds_k32_ag (config_id 8, GROUP 32/64/128, M_TILE 8);
# those details live in the C++ entry, which owns the shape/LDS decisions and
# the internal W4A16 fallback.
W4A8_MIN_ROWS = 33
_W4A8_MIN_ROWS_ENV = int(os.environ.get("VLLM_RDNA2_W4A8_MIN_ROWS", "0") or 0)
_W4A8_SKIP_LONG_K_N = int(os.environ.get("VLLM_RDNA2_W4A8_SKIP_LONG_K_MAX_N", "0") or 0)


def _w4a8_lds_fits(k: int, group_size: int) -> bool:
    """Mirror of pick_split_k: some group-aligned split <= 16 fits M_TILE=8
    rows of K plus the per-(token, group) scales in 64 KiB of LDS.

    Decided from (k, group_size) only: dynamo must not see a data-dependent
    branch on a runtime value in the traced forward.
    """
    groups = k // group_size
    for split in range(16, 0, -1):
        if groups % split:
            continue
        kps = k // split
        # Mirror compute_split_k: the kernel's K_STEP-wide loop never clamps
        # the tail, so a split whose k_per_split is not a multiple of 32 would
        # over-read the split. k % 32 == 0 is part of the gate, so split=1 is
        # always aligned.
        if kps % 32:
            continue
        if 8 * kps + 8 * (kps // group_size) * 8 <= 64 * 1024:
            return True
    return False


def _rdna2_w4a16_select_kernel(
    m: int,
    k: int,
    n: int,
    is_awq: bool = False,
    w4a8: bool = False,
    group_size: int = 64,
) -> str:
    # Opt-in W4A8 (int4 x int8 sdot4) prefill fast path. Prefill-only:
    # decode (M < W4A8_MIN_ROWS) keeps the W4A16 arms. Eligibility is decided
    # from ints only so dynamo keeps the branch out of the traced region; the
    # C++ entry owns the final shape/LDS decision and falls back to
    # gptq_gemm_rdna2_prefill internally.
    min_w4a8_m = (
        _W4A8_MIN_ROWS_ENV if _W4A8_MIN_ROWS_ENV > W4A8_MIN_ROWS else W4A8_MIN_ROWS
    )
    if (
        w4a8
        and m >= min_w4a8_m
        and not (_W4A8_SKIP_LONG_K_N > 0 and k >= 8192 and n <= _W4A8_SKIP_LONG_K_N)
        and k % 32 == 0
        and k % group_size == 0
        and _w4a8_lds_fits(k, group_size)
    ):
        return "w4a8_prefill"
    # M > 256: exllama is the clear winner for compute-bound GEMMs.
    # AWQ models route to GPTQ prefill (ConfigA for M > 256): the separate
    # AWQ prefill kernel has BLOCK_M=16 (fails on non-aligned chunked-prefill
    # shapes) and is 2-6x slower than GPTQ prefill per microbench.
    if m > 256:
        if is_awq:
            return "prefill"
        return "exllama"
    # 32 < M <= 256 (small prefill): N-dominant split.
    # AWQ routes to GPTQ prefill for the same BLOCK_M=16 reason as above.
    # High N (>=3072) is the MLP gate/up projection shape where
    # exllama is faster; otherwise decode wins (attention/down).
    if m > 32:
        if is_awq:
            return "prefill"
        if n >= 3072:
            return "exllama"
        return "rdna2_decode"
    # M <= 32 (decode): K-dominant split.
    # K >= 4096 means V_DOT2 (decode) is the right path; otherwise
    # the tile-based prefill kernel is faster.
    if k >= 4096:
        return "rdna2_decode"
    return "prefill"


# vLLM compile traces apply_weights once and drops Dynamo's guards, so a Python
# branch on x.size(0) there would follow the trace-time M for every batch. The
# custom op makes the choice at run time instead (per call eager, per size
# under graph capture). Opt-in until docs/explore/w4a16-compile-dispatch says.
_DETERMINISTIC_DENSE = (
    os.environ.get("VLLM_RDNA2_W4A16_DETERMINISTIC_DENSE", "0") == "1"
)

_RUNTIME_DISPATCH = os.environ.get("VLLM_RDNA2_W4A16_RUNTIME_DISPATCH", "0") == "1"


def _rdna2_w4a16_gemm(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    w_zp: torch.Tensor,
    w_s: torch.Tensor,
    w_g_idx: torch.Tensor,
    n: int,
    is_awq: bool,
    size_bits: int,
    w4a8: bool = False,
    group_size: int = 64,
) -> torch.Tensor:
    m = x_2d.size(0)
    k = x_2d.size(1)
    kernel_name = _rdna2_w4a16_select_kernel(
        m, k, n, is_awq=is_awq, w4a8=w4a8, group_size=group_size
    )

    if _DETERMINISTIC_DENSE:
        if w4a8:
            raise ValueError("Deterministic RDNA2 dense GEMM requires W4A8 disabled")
        # Symmetric compressed-tensors checkpoints use GPTQ packing and the
        # normal large-M selector chooses exllama's unordered FP16 atomics.
        # Keep every prefill shape on the guarded RDNA2 reduction as well.
        if kernel_name == "exllama":
            kernel_name = "prefill"

    # AWQ stores literal zeros → kernel must NOT add 1 (use_v2_format=True,
    # q_gemm_rdna2.cu:219 picks zero_offset=0). GPTQv1 stores zero-1 →
    # kernel adds 1 to recover the original zero (use_v2_format=False,
    # zero_offset=1). uint4b8 is GPTQv1; uint4 is AWQ.
    use_v2_format = is_awq

    if kernel_name == "w4a8_prefill":
        # Self-contained: C++ allocates the int8 A + scales + sums, fires
        # the W4A8 sdot4 fast path, or falls back internally to
        # gptq_gemm_rdna2_prefill. No post-call test, no env access, no
        # logging in the traced region.
        output = ops.w4a8_gemm_rdna2(x_2d, w_q, w_zp, w_s, w_g_idx, use_v2_format)
    elif kernel_name == "prefill" and hasattr(ops, "gptq_gemm_rdna2_prefill"):
        output = ops.gptq_gemm_rdna2_prefill(
            x_2d,
            w_q,
            w_zp,
            w_s,
            w_g_idx,
            use_v2_format,
            _DETERMINISTIC_DENSE,
        )
    elif kernel_name == "exllama" and hasattr(ops, "gptq_gemm"):
        output = ops.gptq_gemm(x_2d, w_q, w_zp, w_s, True, use_v2_format, size_bits)
    elif kernel_name == "rdna2_decode" and hasattr(ops, "gptq_gemm_rdna2"):
        output = ops.gptq_gemm_rdna2(
            x_2d,
            w_q,
            w_zp,
            w_s,
            w_g_idx,
            use_v2_format,
            _DETERMINISTIC_DENSE,
        )
    else:
        if hasattr(ops, "gptq_gemm_rdna2_prefill"):
            output = ops.gptq_gemm_rdna2_prefill(
                x_2d,
                w_q,
                w_zp,
                w_s,
                w_g_idx,
                use_v2_format,
                _DETERMINISTIC_DENSE,
            )
        elif hasattr(ops, "gptq_gemm"):
            output = ops.gptq_gemm(x_2d, w_q, w_zp, w_s, True, use_v2_format, size_bits)
        elif hasattr(ops, "gptq_gemm_rdna2"):
            output = ops.gptq_gemm_rdna2(
                x_2d,
                w_q,
                w_zp,
                w_s,
                w_g_idx,
                use_v2_format,
                _DETERMINISTIC_DENSE,
            )
        else:
            raise RuntimeError(
                f"RDNA2 W4A16 dispatcher: kernel_name={kernel_name!r} but "
                "neither gptq_gemm nor gptq_gemm_rdna2 ops are "
                "available; rebuild the C++ extension"
            )
    return output


def _rdna2_w4a16_gemm_fake(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    w_zp: torch.Tensor,
    w_s: torch.Tensor,
    w_g_idx: torch.Tensor,
    n: int,
    is_awq: bool,
    size_bits: int,
    w4a8: bool = False,
    group_size: int = 64,
) -> torch.Tensor:
    return x_2d.new_empty((x_2d.size(0), n))


direct_register_custom_op(
    op_name="rdna2_w4a16_gemm",
    op_func=_rdna2_w4a16_gemm,
    fake_impl=_rdna2_w4a16_gemm_fake,
)


def _awq_w8a8_decode_max() -> int:
    return int(os.environ.get("VLLM_RDNA_DECODE_I8_MAX", "32") or 32)


def _awq_w8a8_prefill_min() -> int:
    return int(os.environ.get("VLLM_RDNA_DENSE_W8A8_MIN_ROWS", "33") or 33)


def _awq_w8a8_asym() -> bool:
    return os.environ.get("VLLM_RDNA_W8A8_ASYM", "1") != "0"


def _has_awq_w8a8_ops() -> bool:
    return (
        hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "gemv_i8_rdna2")
        and hasattr(torch.ops._rocm_C, "gemm_w8a8_i8_rdna2")
    )


@torch.no_grad()
def _convert_w4_to_int8(
    w_q_unshuffled: torch.Tensor,
    w_s: torch.Tensor,
    w_zp: torch.Tensor,
    k: int,
    n: int,
    group_size: int,
    zero_offset: int,
    n_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack 4-bit GPTQ/AWQ weights in chunks -> symmetric per-channel int8.

    Inputs:
      w_q_unshuffled: [K // 8, N] int32 (before gptq_shuffle)
      w_s:            [G, N] fp16
      w_zp:           [G, N // 8] int32
    Returns:
      (weight_i8 [N, K] int8, scale_i8 [N] fp16, colsum_i8 [N] int32)
    """
    dev = w_q_unshuffled.device
    groups = k // group_size
    w_i8 = torch.empty((n, k), dtype=torch.int8, device=dev)
    w_i8_scale = torch.empty((n,), dtype=torch.float16, device=dev)
    k_shifts = torch.arange(0, 32, 4, device=dev, dtype=torch.int32).view(1, 8, 1)
    n_shifts = torch.arange(0, 32, 4, device=dev, dtype=torch.int32).view(1, 1, 8)
    for n0 in range(0, n, n_chunk):
        n1 = min(n0 + n_chunk, n)
        nc = n1 - n0
        qw = w_q_unshuffled[:, n0:n1]
        q_kn = ((qw.unsqueeze(1) >> k_shifts) & 0xF).reshape(k, nc)
        zp_packed = w_zp[:, n0 // 8 : n1 // 8]
        z_gn = ((zp_packed.unsqueeze(2) >> n_shifts) & 0xF).reshape(groups, nc)
        if zero_offset:
            z_gn = z_gn + zero_offset
        s_gn = w_s[:, n0:n1].float()
        w_kn = (
            (q_kn.view(groups, group_size, nc).float() - z_gn.unsqueeze(1).float())
            * s_gn.unsqueeze(1)
        ).reshape(k, nc)
        w_nk = w_kn.t()
        sc = w_nk.abs().amax(dim=1).clamp_min(1e-8) / 127.0
        w_i8[n0:n1] = torch.round(w_nk / sc[:, None]).clamp_(-127, 127).to(torch.int8)
        w_i8_scale[n0:n1] = sc.to(torch.float16)
        del qw, q_kn, zp_packed, z_gn, s_gn, w_kn, w_nk, sc
    # Release empty temporary blocks before the next layer allocates w_i8 so
    # large-pool fragmentation does not eat into KV cache profiling headroom.
    if dev.type == "cuda":
        torch.accelerator.empty_cache()
    w_i8_colsum = w_i8.sum(dim=1, dtype=torch.int32).contiguous()
    return w_i8, w_i8_scale.contiguous(), w_i8_colsum


def _rdna2_awq_w8a8_only_gemm(
    x_2d: torch.Tensor,
    w_i8: torch.Tensor,
    w_i8_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    w_i8_colsum: torch.Tensor | None = None,
) -> torch.Tensor:
    m = x_2d.size(0)
    x_c = x_2d.contiguous()
    if 0 < m <= _awq_w8a8_decode_max():
        return ops.gemv_i8_rdna2(x_c, w_i8, w_i8_scale, bias)
    if m >= _awq_w8a8_prefill_min():
        return ops.gemm_w8a8_i8_rdna2(
            x_c,
            w_i8,
            w_i8_scale,
            bias,
            w_colsum=w_i8_colsum,
            asym=_awq_w8a8_asym() and w_i8_colsum is not None,
        )
    # Between decode max and prefill min (if overridden > decode max + 1),
    # fall back cleanly via released-style dequant + linear.
    from vllm.model_executor.layers.rdna_dense_int8 import linear_released

    return linear_released(x_c, w_i8, w_i8_scale, bias)


def _rdna2_awq_w8a8_only_gemm_fake(
    x_2d: torch.Tensor,
    w_i8: torch.Tensor,
    w_i8_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    w_i8_colsum: torch.Tensor | None = None,
) -> torch.Tensor:
    return x_2d.new_empty((x_2d.size(0), w_i8.size(0)))


direct_register_custom_op(
    op_name="rdna2_awq_w8a8_only_gemm",
    op_func=_rdna2_awq_w8a8_only_gemm,
    fake_impl=_rdna2_awq_w8a8_only_gemm_fake,
)


def _rdna2_awq_w8a8_prefill_gemm(
    x_2d: torch.Tensor,
    w_i8: torch.Tensor,
    w_i8_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_zp: torch.Tensor,
    w_s: torch.Tensor,
    w_g_idx: torch.Tensor,
    n: int,
    is_awq: bool,
    size_bits: int,
    group_size: int,
    bias: torch.Tensor | None = None,
    w_i8_colsum: torch.Tensor | None = None,
) -> torch.Tensor:
    if x_2d.size(0) >= _awq_w8a8_prefill_min():
        return ops.gemm_w8a8_i8_rdna2(
            x_2d.contiguous(),
            w_i8,
            w_i8_scale,
            bias,
            w_colsum=w_i8_colsum,
            asym=_awq_w8a8_asym() and w_i8_colsum is not None,
        )
    out = _rdna2_w4a16_gemm(
        x_2d,
        w_q,
        w_zp,
        w_s,
        w_g_idx,
        n,
        is_awq,
        size_bits,
        w4a8=False,
        group_size=group_size,
    )
    if bias is not None:
        out = out + bias
    return out


def _rdna2_awq_w8a8_prefill_gemm_fake(
    x_2d: torch.Tensor,
    w_i8: torch.Tensor,
    w_i8_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_zp: torch.Tensor,
    w_s: torch.Tensor,
    w_g_idx: torch.Tensor,
    n: int,
    is_awq: bool,
    size_bits: int,
    group_size: int,
    bias: torch.Tensor | None = None,
    w_i8_colsum: torch.Tensor | None = None,
) -> torch.Tensor:
    return x_2d.new_empty((x_2d.size(0), n))


direct_register_custom_op(
    op_name="rdna2_awq_w8a8_prefill_gemm",
    op_func=_rdna2_awq_w8a8_prefill_gemm,
    fake_impl=_rdna2_awq_w8a8_prefill_gemm_fake,
)


class RDNA2W4A16LinearKernel(MPLinearKernel):
    # uint4b8 — GPTQv1 (zero-bias: stored as zero-1, kernel applies +1)
    # uint4   — AWQ     (no zero-bias: stored as literal 0, kernel must NOT
    #                   add 1). The kernel selects between the two via
    #                   use_v2_format (= weight_type is uint4) and the
    #                   q_gemm_rdna2.cu:219 ternary.
    SUPPORTED_QUANT_TYPES = [scalar_types.uint4b8, scalar_types.uint4]

    @classmethod
    def get_min_capability(cls) -> int:
        # ROCm gates via on_gfx10x() in can_implement.
        return 60

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "RDNA2 W4A16 kernel is ROCm-only"

        if not on_gfx10x():
            return False, "RDNA2 W4A16 kernel requires gfx1030"

        # The HIP op is registered by the C++ extension; if a user is running
        # against a vLLM build that doesn't include it (e.g. partial rebuild),
        # fall through gracefully to the next kernel in the registry.
        if not (
            hasattr(torch.ops, "_rocm_C")
            and hasattr(torch.ops._rocm_C, "gptq_gemm_rdna2")
        ):
            return (
                False,
                "torch.ops._rocm_C.gptq_gemm_rdna2 missing — rebuild C++ extension",
            )

        if c.act_type != torch.float16:
            return False, "RDNA2 W4A16 kernel only supports fp16 on gfx1030"

        if c.weight_type not in cls.SUPPORTED_QUANT_TYPES:
            return (
                False,
                (
                    f"Quant type ({c.weight_type}) not supported by "
                    f"RDNA2 W4A16 kernel; supported: {cls.SUPPORTED_QUANT_TYPES}"
                ),
            )

        if c.group_size <= 0:
            return (
                False,
                "RDNA2 W4A16 kernel does not support channelwise quantization",
            )

        if c.full_weight_shape[0] % c.group_size != 0:
            return (
                False,
                (
                    f"Group size ({c.group_size}) does not evenly divide K "
                    f"({c.full_weight_shape[0]})"
                ),
            )

        # Output features must be a multiple of the pack factor (8 nibbles per
        # int32) and of 8 so that qzeros (packed 4-bit per col) align cleanly
        # against the BLOCK_KN_SIZE*4 = 512 N-stride and per-thread 4 columns.
        if c.partition_weight_shape[1] % 8 != 0:
            return (
                False,
                (
                    "Output features must be a multiple of 8 for the RDNA2 "
                    "W4A16 kernel (qzeros packing)"
                ),
            )

        return True, None

    # ----- Weight prep (identical layout/shuffle as ExllamaLinearKernel) -----

    def process_weights_after_loading(self, layer: torch.nn.Module):
        c = self.config
        device = getattr(layer, self.w_q_name).device

        # Synthesize zero points if the checkpoint doesn't carry them.
        if not c.zero_points:
            self.w_zp_name = "qzeros"
            groups = c.partition_weight_shape[0] // c.group_size
            out_features = c.partition_weight_shape[1]

            if c.weight_type.has_bias():
                # GPTQv1 quirk: the kernel adds 1 to the stored zero, so we
                # encode (bias - 1) here. See exllama.py for the link to the
                # documentation of this checkpoint-format wart.
                zeros = torch.full(
                    (groups, out_features),
                    c.weight_type.bias - 1,
                    dtype=torch.int32,
                    device=device,
                )
            else:
                raise NotImplementedError(
                    "RDNA2 W4A16 kernel: zero-bias 4-bit quant requires "
                    "explicit zero points (GPTQv1 +1 quirk)."
                )
            zeros = pack_quantized_values_into_int32(zeros, c.weight_type, packed_dim=1)
            setattr(
                layer, self.w_zp_name, torch.nn.Parameter(zeros, requires_grad=False)
            )

        # The RDNA2 HIP ops still take a g_idx tensor; act-order was removed
        # upstream (#54809), so it is always empty (no input reordering).
        layer.rdna2_empty_g_idx = torch.empty((0,), dtype=torch.int, device=device)

        # Resolve opt-in AWQ->W8A8 mode ONCE here.
        awq_w8a8_raw = os.environ.get(AWQ_W8A8_ENV_VAR, "0").strip().lower()
        k_part, n_part = c.partition_weight_shape
        awq_w8a8_mode = "off"
        if (
            awq_w8a8_raw in ("1", "only", "prefill")
            and k_part % 64 == 0
            and _has_awq_w8a8_ops()
        ):
            awq_w8a8_mode = "only" if awq_w8a8_raw in ("1", "only") else "prefill"
        self._awq_w8a8_mode = awq_w8a8_mode

        def transform_w_s(x):
            assert isinstance(x, BasevLLMParameter)
            permute_param_layout_(x, input_dim=0, output_dim=1)
            x.data = x.data.contiguous()
            return x.to(dtype=c.act_type)

        self._transform_param(layer, self.w_s_name, transform_w_s)

        # AWQ (uint4) only: the AWQ repack in
        # ``_convert_awq_to_standard_format`` produces qzeros as ``[N//8, G]``
        # packed along dim 0. The kernel reads
        # ``b_qzeros[g * (size_n/8) + qcol]`` (see q_gemm_rdna2_common.cuh:106),
        # i.e. layout ``[G, N//8]`` packed along dim 1.
        if c.weight_type == scalar_types.uint4:

            def transform_w_zp(x):
                assert isinstance(x, BasevLLMParameter)
                return x.data.T.contiguous()

            self._transform_param(layer, self.w_zp_name, transform_w_zp)

        def transform_w_q_layout(x):
            assert isinstance(x, BasevLLMParameter)
            permute_param_layout_(x, input_dim=0, output_dim=1, packed_dim=0)
            return x.data.contiguous()

        self._transform_param(layer, self.w_q_name, transform_w_q_layout)

        if awq_w8a8_mode != "off":
            assert self.w_zp_name is not None
            w_q_unshuf = getattr(layer, self.w_q_name).data
            w_s_t = getattr(layer, self.w_s_name).data
            w_zp_t = getattr(layer, self.w_zp_name).data
            zero_offset = 0 if c.weight_type == scalar_types.uint4 else 1
            w_i8, s_i8, colsum_i8 = _convert_w4_to_int8(
                w_q_unshuf,
                w_s_t,
                w_zp_t,
                k_part,
                n_part,
                c.group_size,
                zero_offset,
            )
            layer.awq_weight_i8 = w_i8
            layer.awq_weight_i8_scale = s_i8
            layer.awq_weight_i8_colsum = colsum_i8

        if awq_w8a8_mode == "only":
            # INT8 completely replaces the packed INT4 weights/scales/zeros.
            for pname in (self.w_q_name, self.w_s_name, self.w_zp_name):
                if pname is not None:
                    p = getattr(layer, pname)
                    p.data = p.data.new_empty((0,))
            self._w4a8 = False
            return

        # Same 4-bit shuffle as exllama. The RDNA2 kernel reads weights in
        # the same shuffled int32 layout and uses the (qa & 0x000F000F)
        # bit-trick on top.
        ops.gptq_shuffle(getattr(layer, self.w_q_name).data, c.weight_type.size_bits)

        # Resolve the W4A8 opt-in flag ONCE here; never read the env in the
        # forward. The C++ entry owns the shape/LDS eligibility and its own
        # internal fallback, so this flag is a pure opt-in (env + ops built).
        try:
            torch.ops._rocm_C.w4a8_gemm_rdna2  # noqa: B018 - probe op
            w4a8_ops_built = True
        except AttributeError:
            w4a8_ops_built = False
        self._w4a8 = (
            awq_w8a8_mode == "off"
            and os.environ.get(W4A8_ENV_VAR) == "1"
            and w4a8_ops_built
        )

    # ----- Forward --------------------------------------------------------

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.config

        x_2d = x.reshape(-1, x.shape[-1])
        out_shape = x.shape[:-1] + (c.partition_weight_shape[1],)

        awq_w8a8_mode = getattr(self, "_awq_w8a8_mode", "off")
        if awq_w8a8_mode == "only":
            output = torch.ops.vllm.rdna2_awq_w8a8_only_gemm(
                x_2d,
                layer.awq_weight_i8,
                layer.awq_weight_i8_scale,
                bias,
                getattr(layer, "awq_weight_i8_colsum", None),
            )
            return output.reshape(out_shape)

        w_q, w_s, w_zp = self._get_weight_params(layer)
        w_g_idx = layer.rdna2_empty_g_idx

        assert w_zp is not None, "Zero points are required by RDNA2 W4A16"

        n = c.partition_weight_shape[1]
        is_awq = c.weight_type == scalar_types.uint4
        if awq_w8a8_mode == "prefill":
            output = torch.ops.vllm.rdna2_awq_w8a8_prefill_gemm(
                x_2d,
                layer.awq_weight_i8,
                layer.awq_weight_i8_scale,
                w_q,
                w_zp,
                w_s,
                w_g_idx,
                n,
                is_awq,
                c.weight_type.size_bits,
                c.group_size,
                bias,
                getattr(layer, "awq_weight_i8_colsum", None),
            )
            return output.reshape(out_shape)

        gemm = (
            torch.ops.vllm.rdna2_w4a16_gemm if _RUNTIME_DISPATCH else _rdna2_w4a16_gemm
        )
        output = gemm(
            x_2d,
            w_q,
            w_zp,
            w_s,
            w_g_idx,
            n,
            is_awq,
            c.weight_type.size_bits,
            self._w4a8,
            c.group_size,
        )

        if bias is not None:
            output.add_(bias)
        return output.reshape(out_shape)

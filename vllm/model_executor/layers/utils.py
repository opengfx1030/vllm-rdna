# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Utility methods for model layers."""

import functools
import os
from collections.abc import Callable
from dataclasses import dataclass

import torch

from vllm import _cpu_ops as cpu_ops
from vllm import _custom_ops as ops
from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.logger import init_logger
from vllm.platforms import CpuArchEnum, current_platform
from vllm.utils.flashinfer import (
    flashinfer_bf16_mm,
    is_flashinfer_cutedsl_bf16_gemm_supported,
)
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

logger = init_logger(__name__)

# Weight-size ceiling (bytes) of the small-weight decode GEMMs routed to
# rdna_gemm_smallm on gfx10x (9-32 rows); 0 disables. The Flash-Next MTP recipe
# sets it; other recipes keep rocBLAS until each has an end-to-end cell.
_RDNA_SMALLM_MAX_BYTES = int(
    os.environ.get("VLLM_RDNA_SMALLM_GEMM_MAX_BYTES", "0") or 0
)

# Rows up to which the dense gemv_f16_rdna2 kernel (it serves 1..32) takes the LM
# head on gfx10x; every other dense GEMM keeps 8. Above 8 rocBLAS wins on shapes
# with TunableOp rows (Flash-Next at M=16-24), but an LM head without a row (HI2
# 27B at TP=2: 124160 x 5120) runs an untuned rocBLAS kernel, 10.4 ms at 12 rows
# against 2.9 ms for the gemv (MTP=2 verify at c=4; docs/rdna2/
# hi2-27b-tp2-2026-11-14.md). 8 keeps the previous behaviour; the 27b-hi2-tp2
# recipe sets 32.
_RDNA_LM_HEAD_GEMV_MAX_M = min(
    32, max(8, int(os.environ.get("VLLM_RDNA_LM_HEAD_GEMV_MAX_M", "8") or 8))
)

# Opt-in row cap for dense fp16 gemv_f16_rdna2 on gfx10x (default 8 preserves
# existing recipes). Raising it (chunked in 32-row slices above 32) avoids the
# M=8->9 / M=32->33 fp16 accumulation cliff between gemv_f16_rdna2,
# rdna_gemm_smallm, and rocBLAS on batch-sensitive models (e.g. HYV4-Flash).
_RDNA_GEMV_F16_MAX_M = max(8, int(os.environ.get("VLLM_RDNA_GEMV_F16_MAX_M", "8") or 8))

# Opt-in: fp16 GEMMs above the gemv rows run the zero-split-K dense HIP kernel
# (rdna_hint_flex_dense_gemm_rdna2) instead of rocBLAS. Every design sums K in
# the same order, so a token's row does not depend on the batch it was
# prefilled in (rocBLAS changes kernels with M). Same speed as rocBLAS at
# M >= 256, slower on some K = 2048 shapes at M <= 128
# (benchmarks/kernels/benchmark_rdna2_dense_prefill_gemm.py).
_RDNA_HIP_PREFILL_GEMM = os.environ.get("VLLM_RDNA_HIP_PREFILL_GEMM", "0") == "1"
if _RDNA_HIP_PREFILL_GEMM:
    logger.info(
        "VLLM_RDNA_HIP_PREFILL_GEMM=1: fp16 prefill GEMMs on the dense HIP kernel"
    )
# Rows from which the dense HIP kernel takes a GEMM. Decode and MTP verify
# batches (<= 32 rows) stay on gemv / rdna_gemm_smallm / rocBLAS: at 24 rows the
# dense kernel cost MTP=2 c=8 12-15 % ITL on Qwen4-35B-A3B. The LM head is the
# exception (its tile, design 8, beats rocBLAS from 20 rows).
_RDNA_HIP_PREFILL_MIN_ROWS = 32
_RDNA_LM_HEAD_ROWS = 16384


def _rdna_dense_gemm_design(n: int, m: int, k: int) -> int:
    """Design for n rows of an [m, k] weight (K % 64 == 0): the fastest
    measured on a V620 for the Qwen4-35B-A3B TP4 shapes
    (benchmarks/kernels/benchmark_rdna2_dense_prefill_gemm.py). Speed only:
    every design gives the same bits. 2-5: 128-256 row tiles; 6-11: 16x16,
    16x32, 32x32, 32x64, 64x64 and 16x64 tiles that keep 9-512 row batches
    spread over the 72 CUs."""
    if m >= 16384:  # LM head
        return 8 if n <= 32 else 10 if n <= 64 else 2 if n <= 256 else 3
    if m <= 1024:  # QSA projections, router-sized weights, HC down
        if n <= 160:
            return 6
        if n <= 512:
            return 8 if m <= 320 or k >= 4096 else 9
        if n <= 1024:
            return 8 if k >= 4096 else 9 if m <= 320 else 2
        return 2
    if k <= 256:
        if n <= 16:
            return 7
        if n <= 32:
            return 9
        if n <= 64:
            return 10
        if n <= 128:
            return 2
        return 0 if n <= 512 else 1 if n <= 1024 else 3
    if k <= 1024:
        if n <= 16:
            return 6
        if n <= 32:
            return 7
        if n <= 64:
            return 8
        if n <= 160:
            return 9
        return 2 if n <= 512 else 3
    if n <= 16:
        return 6 if m <= 2048 else 7
    if n <= 32:
        return 7 if m <= 2048 else 8
    if n <= 64:
        return 8 if m <= 2048 else 9
    if n <= 160:
        return 9 if m <= 2048 else 2
    return 2


def _rdna_hip_prefill_gemm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor | None:
    n, k = x.numel() // x.size(-1), weight.shape[1]
    m = weight.shape[0]
    if (
        k % 32
        or n * k >= 1 << 30
        or m * k >= 1 << 30
        or not weight.is_contiguous()
        or weight.data_ptr() % 16
        or (bias is not None and bias.dtype != x.dtype)
    ):
        return None
    x2 = x.reshape(-1, k)
    if x2.stride(-1) != 1 or x2.stride(0) % 8 or x2.data_ptr() % 16:
        x2 = x2.contiguous()
    out = torch.empty((n, m), dtype=x.dtype, device=x.device)
    # K % 64 != 0: design 0 (BK = 32), the only one that takes it.
    design = _rdna_dense_gemm_design(n, m, k) if k % 64 == 0 else 0
    ops.rdna_hint_flex_dense_gemm_rdna2(x2, weight, out, design)
    if bias is not None:
        out.add_(bias)
    return out.reshape(*x.shape[:-1], m)


def _gemv_rows_for_layer(layer: torch.nn.Module) -> int:
    """Rows up to which the dense gfx10x GEMV serves this layer's GEMM."""
    if any(cls.__name__ == "ParallelLMHead" for cls in type(layer).__mro__):
        # An explicit LM-head cap also lowers the head below the dense cap.
        if "VLLM_RDNA_LM_HEAD_GEMV_MAX_M" in os.environ:
            return _RDNA_LM_HEAD_GEMV_MAX_M
        return max(_RDNA_LM_HEAD_GEMV_MAX_M, _RDNA_GEMV_F16_MAX_M)
    return _RDNA_GEMV_F16_MAX_M


def get_token_bin_counts_and_mask(
    tokens: torch.Tensor,
    vocab_size: int,
    num_seqs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Compute the bin counts for the tokens.
    # vocab_size + 1 for padding.
    bin_counts = torch.zeros(
        (num_seqs, vocab_size + 1), dtype=torch.long, device=tokens.device
    )
    bin_counts.scatter_add_(1, tokens, torch.ones_like(tokens))
    bin_counts = bin_counts[:, :vocab_size]
    mask = bin_counts > 0

    return bin_counts, mask


def apply_penalties(
    logits: torch.Tensor,
    prompt_tokens_tensor: torch.Tensor,
    output_tokens_tensor: torch.Tensor,
    presence_penalties: torch.Tensor,
    frequency_penalties: torch.Tensor,
    repetition_penalties: torch.Tensor,
) -> torch.Tensor:
    """Applies penalties in place to the logits tensor
    logits : The input logits tensor of shape [num_seqs, vocab_size]
    prompt_tokens_tensor: A tensor containing the prompt tokens. The prompts
        are padded to the maximum prompt length within the batch using
        `vocab_size` as the padding value. The value `vocab_size` is used
        for padding because it does not correspond to any valid token ID
        in the vocabulary.
    output_tokens_tensor: The output tokens tensor.
    presence_penalties: The presence penalties of shape (num_seqs, )
    frequency_penalties: The frequency penalties of shape (num_seqs, )
    repetition_penalties: The repetition penalties of shape (num_seqs, )
    """
    num_seqs, vocab_size = logits.shape
    _, prompt_mask = get_token_bin_counts_and_mask(
        prompt_tokens_tensor, vocab_size, num_seqs
    )
    output_bin_counts, output_mask = get_token_bin_counts_and_mask(
        output_tokens_tensor, vocab_size, num_seqs
    )

    # Apply repetition penalties as a custom op
    from vllm._custom_ops import apply_repetition_penalties

    apply_repetition_penalties(logits, prompt_mask, output_mask, repetition_penalties)

    # We follow the definition in OpenAI API.
    # Refer to https://platform.openai.com/docs/api-reference/parameter-details
    logits -= frequency_penalties.unsqueeze(dim=1) * output_bin_counts
    logits -= presence_penalties.unsqueeze(dim=1) * output_mask
    return logits


def default_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
):
    return torch.nn.functional.linear(x, weight, bias)


_FlashInferBf16RuntimeCheck = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor | None], bool
]


@dataclass(frozen=True)
class _FlashInferBf16Backend:
    flashinfer_backend: str
    is_supported: Callable[[], bool]
    can_implement: _FlashInferBf16RuntimeCheck


def _can_use_flashinfer_cutedsl_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> bool:
    if not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(100)
    ):
        return False
    if x.ndim < 1 or weight.ndim != 2:
        return False
    if (
        not x.is_cuda
        or not weight.is_cuda
        or x.device != weight.device
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not weight.is_contiguous()
    ):
        return False

    k = x.shape[-1]
    n = weight.shape[0]
    if (
        k <= 0
        or n <= 0
        or x.numel() == 0
        or weight.shape[1] != k
        or k % 128 != 0
        or x.data_ptr() % 32 != 0
        or weight.data_ptr() % 32 != 0
    ):
        return False
    return bias is None or (
        bias.is_cuda
        and bias.device == x.device
        and bias.dtype == torch.bfloat16
        and bias.ndim == 1
        and bias.shape[0] == n
        and bias.is_contiguous()
    )


_FLASHINFER_BF16_BACKENDS = {
    "flashinfer_cutedsl": _FlashInferBf16Backend(
        flashinfer_backend="cute-dsl",
        is_supported=is_flashinfer_cutedsl_bf16_gemm_supported,
        can_implement=_can_use_flashinfer_cutedsl_bf16,
    ),
}


def _get_flashinfer_bf16_backend(vllm_backend: str) -> _FlashInferBf16Backend:
    backend_spec = _FLASHINFER_BF16_BACKENDS.get(vllm_backend)
    if backend_spec is None:
        supported = ", ".join(sorted(_FLASHINFER_BF16_BACKENDS))
        raise ValueError(
            f"Unsupported vLLM FlashInfer BF16 backend {vllm_backend!r}; "
            f"supported backends: {supported}"
        )
    return backend_spec


def cuda_flashinfer_bf16_gemm_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    pdl: bool,
    vllm_backend: str,
) -> torch.Tensor:
    backend_spec = _get_flashinfer_bf16_backend(vllm_backend)
    if not backend_spec.can_implement(x, weight, bias):
        return torch.nn.functional.linear(x, weight, bias)

    k = x.shape[-1]
    n = weight.shape[0]
    x_2d = x.view(-1, k)
    out_2d = flashinfer_bf16_mm(
        x_2d,
        weight.t(),
        bias,
        pdl,
        backend_spec.flashinfer_backend,
    )
    return out_2d.view(*x.shape[:-1], n)


def cuda_flashinfer_bf16_gemm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    pdl: bool,
    vllm_backend: str,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def cuda_flashinfer_bf16_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    vllm_backend: str,
    pdl: bool,
) -> torch.Tensor:
    return _cuda_flashinfer_bf16_gemm_op(
        x,
        weight,
        bias,
        pdl,
        vllm_backend,
    )


direct_register_custom_op(
    op_name="cuda_flashinfer_bf16_gemm",
    op_func=cuda_flashinfer_bf16_gemm_impl,
    fake_impl=cuda_flashinfer_bf16_gemm_fake,
)
_cuda_flashinfer_bf16_gemm_op = eager_bypass_custom_op(
    "cuda_flashinfer_bf16_gemm", cuda_flashinfer_bf16_gemm_impl
)


def use_aiter_triton_gemm(n, m, k, dtype):
    from vllm.platforms.rocm import on_gfx1250

    if (
        not rocm_aiter_ops.is_triton_gemm_enabled()
        # MI300's - fp8nuz=True
        or current_platform.is_fp8_fnuz()
        or dtype not in [torch.float16, torch.bfloat16]
    ):
        return False

    if on_gfx1250():
        return True

    # use hipblaslt for the larger GEMMs
    if n > 2048 and m > 512:
        return False
    return (
        (m == 5120 and k == 2880)
        or (m == 2880 and k == 4096)
        or (m == 128 and k == 2880)
        or (m == 640 and k == 2880)
        or (m == 2880 and k == 512)
    )


def wvsplitkrc_dispatch(n: int, k: int, m: int, cu_count: int) -> tuple[int, bool]:
    """Pick the K-shard split for wvSplitKrc and say whether the shape fits.

    Mirrors wvSplitKrc() in csrc/rocm/skinny_gemms_wvsplitkrc.cu, which is also
    where the shard cap is explained. Both must pick the same chunkk or the
    workspace check here bounds the wrong k_rnd.

    Returns:
        The CHUNKK the kernel will dispatch with, and whether the CU budget and
        split-K workspace admit the shape at all.

    """
    # Next ^2 of n
    N_p2 = 1 << (n - 1).bit_length()
    # How many of 4 waves in a group can work on same 16 Ms at same time?
    # This reduces the Ms each group works on, i.e. increasing the CUs needed.
    GrpsShrB = min(N_p2 // 16, 4)
    # With 64 Ms per CU (each of 4 SIMDs working on a 16x16 tile), and each
    # working on a 512-shard of K, how many CUs would we need?
    CuNeeded = ((m + 64 - 1) // 64) * ((k + 512 - 1) // 512) * GrpsShrB

    CHUNKK2_MAX_SHARDS = 11
    shards_chunkk2 = (k + 256 - 1) // 256  # 256-wide shards
    chunkk = (
        2
        if (
            N_p2 != 16
            and CuNeeded * 2 <= cu_count
            and shards_chunkk2 <= CHUNKK2_MAX_SHARDS
        )
        else 1
    )

    # Deterministic reduction stores one fp32 partial per (M, N, k-shard); all
    # of them must fit the split-K workspace.
    k_rnd = (k + 512 // chunkk - 1) // (512 // chunkk)
    fits = N_p2 * m * k_rnd <= 128 * 1024 * 12 and CuNeeded <= cu_count
    return chunkk, fits


# On gfx11 a weight row stride that is a multiple of 2048 B makes the multi-row global
# loads of a GEMM collide on the L2/MALL channel hash. Offsetting the stride by one
# 128 B cache line dodges the collision and keeps each row cache-line aligned.
def cache_aliasing_pad_elems(k: int, element_size: int) -> int:
    """Row-stride pad, in elements, that stops an ``[n, k]`` weight aliasing on gfx11,
    or 0 when the stride does not alias.

    Args:
        k: Number of elements per weight row.
        element_size: Size of one element in bytes.

    Returns:
        The number of elements to add to the row stride.

    """
    if (k * element_size) % 2048 != 0:
        return 0
    return 128 // element_size


def maybe_pad_weight_avoid_cache_aliasing(weight: torch.Tensor) -> torch.Tensor:
    """Offset a dense weight's row stride so it stops aliasing.

    Returns a view with the original shape whose row stride is one cache line
    wider, or ``weight`` unchanged when the pad does not apply.
    """
    from vllm.platforms.rocm import on_gfx11

    if not (current_platform.is_rocm() and on_gfx11()):
        return weight
    if weight.dim() != 2 or not weight.is_contiguous():
        return weight
    pad = cache_aliasing_pad_elems(weight.shape[1], weight.element_size())
    if pad == 0:
        return weight
    return torch.nn.functional.pad(weight, (0, pad))[..., :-pad]


_skinny_guard_warned: set[tuple[tuple[int, ...], int]] = set()

# Cap used when the L3 size cannot be read: the MI355X value, the part
# this guard was measured on (see envs.py for the cap).
_SKINNY_GEMM_FALLBACK_WEIGHT_BYTES = 256 * 1024 * 1024


def _amd_l3_cache_bytes(cache_info: list | None = None) -> int | None:
    """The GPU's L3 (memory-side) cache size in bytes, or None.

    The skinny-GEMM weight cap tracks this cache: past it a weight cannot
    stay resident, and the skinny kernel's cost at n activation rows (~n
    weight passes) pays HBM round trips instead. The device-properties
    API exposes only the far smaller L2 (4 MiB on gfx950), so query the
    L3 through AMD's amdsmi library: 256 MiB on MI355X, 128 MiB on
    MI300X-class parts. `cache_info` (an amdsmi cache list) lets tests
    drive the parse; the default queries the library.
    """
    if cache_info is None:
        try:
            import amdsmi

            amdsmi.amdsmi_init()
            try:
                handles = amdsmi.amdsmi_get_processor_handles()
                cache_info = amdsmi.amdsmi_get_gpu_cache_info(handles[0])["cache"]
            finally:
                amdsmi.amdsmi_shut_down()
        except Exception:  # noqa: BLE001 -- optional lib, any failure -> fallback
            return None
    for cache in cache_info:
        if cache.get("cache_level") == 3 and "DATA_CACHE" in cache.get(
            "cache_properties", []
        ):
            return cache["cache_size"] * 1024  # amdsmi reports KB
    return None


@functools.lru_cache(maxsize=1)
def _skinny_gemm_max_weight_bytes() -> int:
    """Effective skinny-GEMM weight cap in bytes, evaluated once.

    VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES > 0 overrides; 0 (the default)
    derives the cap from the hardware L3 (memory-side) cache size,
    falling back to _SKINNY_GEMM_FALLBACK_WEIGHT_BYTES where that cannot
    be read. lmhead_skinny_guard_permits runs per decode step, so this is
    computed on the first call only (env access in hot paths: #17067).
    Tests that change the env var or mock the hardware read must call
    cache_clear().
    """
    env_bytes = envs.VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES
    if env_bytes > 0:
        return env_bytes
    return _amd_l3_cache_bytes() or _SKINNY_GEMM_FALLBACK_WEIGHT_BYTES


def lmhead_skinny_guard_permits(weight: torch.Tensor, n: int) -> bool:
    """Should this weight still take the wvSplitK skinny path at n?

    wvSplitK_hf_sml's cost at n activation rows scales as ~n passes over
    the weight (MI355X measurements in the PR description), so past the
    last-level (memory-side) cache its effective bandwidth collapses:
    every pass beyond the first is an HBM round trip. Weights above
    VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES (default: the memory-side cache
    size, read from the hardware once at first use, 256 MiB on MI355X;
    see envs.py for what the cap controls and how to tune it) therefore
    skip the skinny path at 1 < n <= 5 and fall through to the generic
    GEMM.

    n == 1 always keeps wvSplitK: the n=1 kernel variant shows no
    pathology on large weights, and its fall-through would be a numerics
    change with no speed win, so single-row calls stay on the stock path.

    Returns True (keep wvSplitK) when n <= 1 or the weight is under the
    cap; otherwise returns False after emitting a census WARNING (once per
    (shape, n) per process) naming the redirected site.
    """
    if n <= 1:
        return True
    max_bytes = _skinny_gemm_max_weight_bytes()
    if weight.nbytes <= max_bytes:
        return True
    key = (tuple(weight.shape), n)
    if key not in _skinny_guard_warned:
        _skinny_guard_warned.add(key)
        logger.warning(
            "lm_head skinny-GEMM guard engaged: weight %s (%d bytes) exceeds "
            "the weight cap %d (VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES, or the "
            "hardware memory-side cache size when unset) at n=%d; skipping "
            "wvSplitK for the generic GEMM fall-through",
            tuple(weight.shape),
            weight.nbytes,
            max_bytes,
            n,
        )
    return False


def rocm_unquantized_gemm_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    max_gemv_rows: int = 8,
) -> torch.Tensor:
    if envs.VLLM_BATCH_INVARIANT:
        from vllm.model_executor.determinism.batch_invariant import (
            linear_batch_invariant,
        )

        return linear_batch_invariant(x, weight, bias)

    from vllm.platforms.rocm import (
        on_gfx1x,
        on_gfx9,
        on_gfx10x,
        on_gfx11,
        on_gfx950,
        on_gfx1030,
    )

    n = x.numel() // x.size(-1)
    m = weight.shape[0]
    k = weight.shape[1]

    # Small-weight decode GEMMs (MoE router, GDN in_proj_ba, QSA projections:
    # <= 4 MiB of weight, 9-32 rows) are latency bound; rocBLAS runs them as a
    # GSU kernel plus a reduction kernel, the ticketed split-K op is one launch
    # (tools/rdna/port_v031/gemv_crossover_bench.py --cold). With
    # VLLM_RDNA_HIP_PREFILL_GEMM it also comes before a raised gemv cap;
    # otherwise the gemv keeps the rows it covers.
    if (
        _RDNA_SMALLM_MAX_BYTES > 0
        and (n > max_gemv_rows or _RDNA_HIP_PREFILL_GEMM)
        and on_gfx10x()
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and 8 < n <= 32
        and bias is None
        and k % 32 == 0
        and m % 4 == 0
        and m <= 6144
        and m * k * 2 <= _RDNA_SMALLM_MAX_BYTES
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
    ):
        x_view = x.reshape(-1, k).contiguous()
        if x_view.data_ptr() % 16 == 0:
            return ops.rdna_gemm_smallm(x_view, weight).reshape(*x.shape[:-1], m)

    # gfx10x decode path: wvSplitK/LLMM1 are gfx9/gfx11+ only and their RDNA
    # build is numerically wrong on gfx1030. Use gemv_f16_rdna2 for M<=8 (the LM
    # head passes max_gemv_rows up to 32, _RDNA_LM_HEAD_GEMV_MAX_M). Above that,
    # rocBLAS with the shipped TunableOp rows wins on the tuned shapes (Flash-Next
    # at M=16-24, tools/rdna/port_v031/gemv_crossover_bench.py).
    if (
        envs.VLLM_ROCM_USE_SKINNY_GEMM
        and on_gfx10x()
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and 0 < n <= max_gemv_rows
        and k % 8 == 0
        and weight.is_contiguous()
        and (bias is None or bias.is_contiguous())
    ):
        x_view = x.reshape(-1, k).contiguous()
        if n <= 32:
            out = ops.gemv_f16_rdna2(x_view, weight, bias)
        else:
            out = torch.empty((n, m), dtype=x_view.dtype, device=x_view.device)
            for s in range(0, n, 32):
                e = min(s + 32, n)
                out[s:e] = ops.gemv_f16_rdna2(x_view[s:e], weight, bias)
        return out.reshape(*x.shape[:-1], m)

    if (
        _RDNA_HIP_PREFILL_GEMM
        and on_gfx1030()
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and n > max_gemv_rows
        and (n > _RDNA_HIP_PREFILL_MIN_ROWS or m >= _RDNA_LM_HEAD_ROWS)
    ):
        out = _rdna_hip_prefill_gemm(x, weight, bias)
        if out is not None:
            return out

    # gfx10x bf16 decode path (opt-in): rocBLAS runs bf16 at M<=8 as Tensile
    # tiles at ~20% of bandwidth (no bf16 dot on gfx1030). gemv_f32acc_rdna2
    # accumulates in fp32 in a fixed order: deterministic and batch invariant,
    # not bit-equal to rocBLAS (docs/rdna2/gemv-f32acc-bf16-router.md).
    if (
        envs.VLLM_RDNA2_GEMV_BF16
        and on_gfx10x()
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and 0 < n <= min(max_gemv_rows, 8)
        and k % 8 == 0
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and (bias is None or (bias.dtype == x.dtype and bias.is_contiguous()))
    ):
        x_view = x.reshape(-1, k).contiguous()
        if x_view.data_ptr() % 16 == 0:
            out = ops.gemv_f32acc_rdna2(x_view, weight, bias, False)
            return out.reshape(*x.shape[:-1], m)

    # Skinny-N prefill FP16 GEMM (1 <= N <= 32, M > 32, K % 64 == 0, e.g. GDN
    # in_proj_ba [2048, 2560] @ [24, 2560]^T): avoids rocBLAS MT128x128 padding.
    if (
        on_gfx10x()
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and n > 32
        and 1 <= m <= 32
        and k % 64 == 0
        and weight.is_contiguous()
        and (bias is None or bias.is_contiguous())
        and hasattr(torch.ops._rocm_C, "gemm_skinny_n_f16_rdna2")
    ):
        x_view = x.reshape(-1, k).contiguous()
        if x_view.data_ptr() % 16 == 0 and weight.data_ptr() % 16 == 0:
            return ops.gemm_skinny_n_f16_rdna2(x_view, weight, bias).reshape(
                *x.shape[:-1], m
            )
    cu_count = num_compute_units()

    _, fits_wvsplitkrc = wvsplitkrc_dispatch(n, k, m, cu_count)

    skinny_operands_compatible = weight.is_contiguous() and (
        bias is None or bias.is_contiguous()
    )

    use_skinny_reduce_counting = (
        envs.VLLM_ROCM_USE_SKINNY_GEMM
        and on_gfx950()
        and x.dtype in [torch.float16, torch.bfloat16]
        and x.dim() == 2
        and (
            10 <= n <= 128
            and k % 8 == 0
            and k > 512
            and m % 16 == 0
            and fits_wvsplitkrc
            and skinny_operands_compatible
        )
    )

    if use_skinny_reduce_counting:
        x_view = x.reshape(-1, x.size(-1)).contiguous()
        return ops.wvSplitKrc(x_view, weight, cu_count, bias)

    if use_aiter_triton_gemm(n, m, k, x.dtype):
        from aiter.ops.triton.gemm_a16w16 import gemm_a16w16

        return gemm_a16w16(x, weight, bias)

    skinny_gemm_enabled = (
        envs.VLLM_ROCM_USE_SKINNY_GEMM
        and (on_gfx9() or on_gfx1x())
        # build (gfx9/gfx11 ISA); fall back to torch GEMM there.
        # TODO GFX1250: Include once skinny GEMM is supported on gfx1250
        and x.dtype in [torch.float16, torch.bfloat16]
        and k % 8 == 0
    )

    # wvSplitK allows row strides. Perf impact is only validated on gfx11.
    weight_ok_for_wvsplitk = weight.is_contiguous() or (
        on_gfx11() and weight.stride(1) == 1
    )

    use_wvsplitk = (
        skinny_gemm_enabled
        and weight_ok_for_wvsplitk
        and (bias is None or bias.is_contiguous())
        and (m == 1 or m > 8)
        and 0 < n <= 5
        and lmhead_skinny_guard_permits(weight, n)
    )

    use_llmm1 = (
        skinny_gemm_enabled
        and weight.is_contiguous()
        and bias is None
        and m % 4 == 0
        and n == 1
        and k <= 8192
    )

    if use_wvsplitk:
        # The skinny kernels assume contiguous K elements. A shape-preserving
        # reshape can retain a transposed activation's non-contiguous strides.
        # Note: Only build that view inside the branches that consume it.
        x_view = x.reshape(-1, x.size(-1)).contiguous()
        out = ops.wvSplitK(weight, x_view, cu_count, bias)
        return out.reshape(*x.shape[:-1], weight.shape[0])

    if use_llmm1:
        x_view = x.reshape(-1, x.size(-1)).contiguous()
        out = ops.LLMM1(weight, x_view, 4)
        return out.reshape(*x.shape[:-1], weight.shape[0])

    # AITER's gfx950 FlyDSL A16W16 kernel addresses C with int32 offsets and
    # reads A/B through 4 GiB buffer descriptors (ROCm/aiter#6853).
    aiter_hgemm_unsafe = n * m >= 1 << 31 or max(n, m) * k * x.element_size() >= 1 << 32
    if rocm_aiter_ops.is_tgemm_enabled() and not aiter_hgemm_unsafe:
        from aiter.tuned_gemm import tgemm

        return tgemm.mm(x, weight, bias)

    return torch.nn.functional.linear(x, weight, bias)


def rocm_unquantized_gemm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    max_gemv_rows: int = 8,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def rocm_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    # dispatch_unquantized_gemm() picks this backend for any ROCm build,
    # regardless of the tensor's actual device; the custom op below is only
    # registered for the CUDA/HIP dispatch key, so route CPU tensors (e.g.
    # from unit tests that build layers without moving them to the GPU)
    # through the device-agnostic fallback instead of hard-crashing.
    if not x.is_cuda:
        return default_unquantized_gemm(layer, x, weight, bias)
    return torch.ops.vllm.rocm_unquantized_gemm(
        x, weight, bias, _gemv_rows_for_layer(layer)
    )


direct_register_custom_op(
    op_name="rocm_unquantized_gemm",
    op_func=rocm_unquantized_gemm_impl,
    fake_impl=rocm_unquantized_gemm_fake,
)


def cuda_skinny_unquantized_gemm_impl(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
        row_stride_ok,
        shape_dynamic_skinny_gemm,
    )
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm_plans import (
        get_skinny_gemm_plan,
    )

    plan = get_skinny_gemm_plan(weight.shape[0], weight.shape[1])
    config = None if plan is None else plan.get(x.shape[0])
    if (
        config is not None
        and x.dtype == torch.bfloat16
        and weight.is_cuda
        and weight.is_contiguous()
        and row_stride_ok(x, config)
    ):
        return shape_dynamic_skinny_gemm(x, weight, config)
    return torch.nn.functional.linear(x, weight)


def cuda_skinny_unquantized_gemm_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="cuda_skinny_unquantized_gemm",
    op_func=cuda_skinny_unquantized_gemm_impl,
    fake_impl=cuda_skinny_unquantized_gemm_fake,
)


def maybe_use_skinny_gemm(layer: torch.nn.Module) -> None:
    """Mark ``layer`` for the skinny GEMM if its weight shape has a plan."""
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm_plans import (
        get_skinny_gemm_plan,
    )

    weight = layer.weight
    if weight.ndim != 2:
        return

    if (
        not envs.VLLM_BATCH_INVARIANT
        and weight.dtype == torch.bfloat16
        and getattr(layer, "bias", None) is None
        and get_skinny_gemm_plan(*weight.shape) is not None
    ):
        layer.use_skinny_gemm = True


def cuda_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    # The op picks the config from the token count at runtime, so the choice
    # stays out of the compiled graph.
    if (
        bias is None
        and getattr(layer, "use_skinny_gemm", False)
        and x.is_cuda
        and x.dim() == 2
    ):
        return torch.ops.vllm.cuda_skinny_unquantized_gemm(x, weight)
    return torch.nn.functional.linear(x, weight, bias)


@functools.cache
def warmup_rocm_skinny_gemm_workspaces(device: torch.device) -> None:
    """Eagerly allocate wvSplitKrc's per-device split-K workspace pool.

    wvSplitKrc partitions one per-device allocation into ``kWvSlots`` slots
    (csrc/rocm/skinny_gemms_wvsplitkrc.cu) and hands each stream one on first
    use, so that two streams never share the split-K partials and counters.

    The pool is otherwise created lazily on the first qualifying GEMM
    (csrc/rocm/skinny_gemms_wvsplitkrc.cu), which can be the first real request — after
    the KV cache backing buffer exists. If it landed in that segment's rounding
    tail, it would pin the entire segment at engine shutdown; it could also land
    inside a cudagraph capture, where it would be taken from the graph's private
    pool and its zero-fill would become a replayed graph node.
    """
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return
    try:
        x = torch.zeros(16, 1024, dtype=torch.bfloat16, device=device)
        weight = torch.zeros(32, 1024, dtype=torch.bfloat16, device=device)
        ops.wvSplitKrc(x, weight, num_compute_units())
    except Exception:
        logger.debug("wvSplitKrc workspace warmup failed", exc_info=True)


# Above this weight size, oneDNN's onednn_mm consistently matches or beats
# the SGL AMX kernel once M grows past decode-sized batches, and is within
# noise of it at decode-sized M -- so larger weights default to oneDNN
# rather than SGL. 1 MiB comfortably covers MoE router/gate weights (e.g.
# (2048, 128) .. (2880, 32) bf16/fp16, 180-720 KiB) while staying well below
# any dense qkv/o_proj/gate_up/down/lm_head projection in practice. This
# threshold is derived from bf16/fp16 unquantized dense-GEMM benchmarks only,
# so it does not apply to the int8 scaled_mm path below.
_CPU_SGL_GEMM_MAX_WEIGHT_BYTES = 1 * 1024 * 1024


def check_cpu_sgl_kernel(n: int, k: int, dtype: torch.dtype) -> bool:
    if not torch.cpu._is_amx_tile_supported() or dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.int8,
    ):
        return False
    if dtype == torch.float16 and not torch.cpu._is_amx_fp16_supported():
        # AMX-BF16/INT8 (amx_tile) and AMX-FP16 are separate CPU ISA
        # extensions -- e.g. Sapphire/Emerald Rapids expose the former but
        # not the latter -- and can_use_brgemm<at::Half> (gemm.h) always
        # attempts brgemm for fp16 regardless of M, so this needs its own
        # capability check rather than piggybacking on amx_tile.
        return False
    if dtype == torch.int8:
        # int8_scaled_mm_with_quant requires the packed weight to stay int8
        # (gemm_int8.cpp); convert_weight_packed's N < TILE_N fallback
        # returns a float32 tensor instead (gemm.cpp), which would trip
        # that check, so N must be a full TILE_N tile here.
        return k % 32 == 0 and n % 16 == 0
    if n * k * dtype.itemsize > _CPU_SGL_GEMM_MAX_WEIGHT_BYTES:
        return False
    if n < 16:
        # convert_weight_packed transposes to fp32 instead of VNNI-packing
        # when N < TILE_N (gemm.cpp), and weight_packed_linear detects that
        # (via the packed weight's dtype) and routes to its fp32/brgemm
        # fallback kernel -- no N/K alignment required in that regime.
        return True
    return k % 32 == 0 and n % 16 == 0


def dispatch_cpu_unquantized_gemm(
    layer: torch.nn.Module,
    remove_weight: bool,
) -> None:
    # skip for missing layers
    if layer.weight.is_meta:
        layer.cpu_linear = torch.nn.functional.linear
        return

    # Skip CPU GEMM dispatch for non-2D weights (e.g. MoE 3D expert weights).
    # These layers are handled by their own specialized methods.
    if layer.weight.ndim != 2:
        # This is not a linear layer.
        # For now it should be a causal_conv1d op or MoE 3D expert weights.
        # Causal-conv weights use [dim, 1, width].
        # The C++ causal_conv1d kernels support aarch64 with bf16 and
        # x86 CPUs that use VDPBF16PS (no AMX tiles). So the
        # weight prepack applies to aarch64 with bf16 and any AVX-512BF16 CPU,
        # not just AMX (e.g. AMD Zen5/Turin).
        is_causal_conv1d_weight = (
            layer.weight.ndim == 3
            and layer.weight.size(1) == 1
            and layer.weight.size(2) == 4
            and layer.weight.dtype == torch.bfloat16
        )
        is_arm_bf16 = (
            current_platform.get_cpu_architecture() == CpuArchEnum.ARM
            and torch.cpu.get_capabilities().get("bf16", False)
        )
        if (
            (is_arm_bf16 or torch.cpu._is_avx512_bf16_supported())
            and is_causal_conv1d_weight
            and hasattr(cpu_ops, "causal_conv1d_weight_pack")
        ):
            # prepack conv weight
            unpacked = (
                layer.weight.view(
                    layer.weight.size(0),
                    layer.weight.size(2),
                )
                .contiguous()
                .clone()
            )
            # Stash the un-packed (dim, width) weight so the speculative-decode
            # and unsupported-layout fallbacks can still use ordinary weights.
            layer._cpu_unpacked_conv_weight = unpacked
            layer.weight.data = cpu_ops.causal_conv1d_weight_pack(unpacked)
        return

    N, K = layer.weight.size()
    dtype = layer.weight.dtype

    # Zen CPU path: zentorch_linear_unary with optional eager weight prepacking.
    if current_platform.is_zen_cpu() and hasattr(
        torch.ops.zentorch, "zentorch_linear_unary"
    ):
        zen_weight = layer.weight.detach()
        is_prepacked = False

        if envs.VLLM_ZENTORCH_WEIGHT_PREPACK and hasattr(
            torch.ops.zentorch, "zentorch_weight_prepack_for_linear"
        ):
            zen_weight = torch.ops.zentorch.zentorch_weight_prepack_for_linear(
                zen_weight
            )
            is_prepacked = True

        layer.cpu_linear = lambda x, weight, bias, _p=is_prepacked: (
            torch.ops.zentorch.zentorch_linear_unary(
                x, zen_weight, bias, is_weight_prepacked=_p
            )
        )
        if remove_weight:
            layer.weight = torch.nn.Parameter(
                torch.empty(0, dtype=dtype, device=layer.weight.device),
                requires_grad=False,
            )
        logger.debug_once(
            "CPU unquantized GEMM dispatch: using zentorch_linear_unary (prepacked=%s)",
            is_prepacked,
        )
        return

    # Small weights (e.g. MoE router/gate projections, where N is the expert
    # count rather than a hidden-size-scaled dimension) never reach oneDNN's
    # compute-bound regime, no matter how large the batch gets: SGL's lower
    # per-call dispatch overhead wins consistently across the full measured
    # M range. Larger dense projections (qkv/o_proj/gate_up/down/lm_head)
    # cross over to favoring oneDNN once batch size grows past decode-sized
    # M, so they keep using oneDNN below.
    if check_cpu_sgl_kernel(N, K, dtype):
        # For small size GEMM, packed_weight might be float32
        packed_weight = torch.ops._C.convert_weight_packed(layer.weight)
        if getattr(layer, "bias", None) is not None:
            layer.bias.data = layer.bias.to(torch.float32)
        layer.cpu_linear = lambda x, weight, bias: cpu_ops.weight_packed_linear_cpu(
            x,
            packed_weight,
            N,
            bias,
        )
        if remove_weight:
            layer.weight = torch.nn.Parameter(
                torch.empty(0, dtype=dtype, device=layer.weight.device),
                requires_grad=False,
            )
        logger.debug_once(
            "CPU unquantized GEMM dispatch: using sgl-kernel weight_packed_linear"
        )
        return

    if (
        cpu_ops._supports_onednn
        and current_platform.get_cpu_architecture() != CpuArchEnum.POWERPC
    ):
        try:
            origin_weight = layer.weight
            handler = cpu_ops.create_onednn_mm(origin_weight.t(), 32)
            layer.cpu_linear = lambda x, weight, bias: cpu_ops.onednn_mm(
                handler, x, bias
            )
            if remove_weight:
                layer.weight = torch.nn.Parameter(
                    torch.empty(0, dtype=dtype, device=layer.weight.device),
                    requires_grad=False,
                )
            logger.debug_once("CPU unquantized GEMM dispatch: using oneDNN onednn_mm")
            return
        except RuntimeError as e:
            logger.warning_once(
                "Failed to create oneDNN linear, fallback to torch linear."
                f" Exception: {e}"
            )

    # fallback case
    layer.cpu_linear = lambda x, weight, bias: torch.nn.functional.linear(
        x, weight, bias
    )
    logger.debug_once(
        "CPU unquantized GEMM dispatch: using torch.nn.functional.linear (fallback)"
    )


def cpu_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
):
    return layer.cpu_linear(x, weight, bias)


def dispatch_unquantized_gemm(
    linear_backend: str = "auto",
) -> Callable[..., torch.Tensor]:
    if current_platform.is_rocm():
        return rocm_unquantized_gemm
    elif current_platform.is_cpu():
        return cpu_unquantized_gemm
    elif not current_platform.is_cuda():
        return default_unquantized_gemm

    backend_spec = _FLASHINFER_BF16_BACKENDS.get(linear_backend)
    if backend_spec is None:
        return cuda_unquantized_gemm

    if not backend_spec.is_supported():
        logger.warning_once(
            "--linear-backend=%s requested FlashInfer mm_bf16 backend %r, "
            "but it is unavailable on the current hardware or environment; "
            "using automatic selection for unquantized linear layers.",
            linear_backend,
            backend_spec.flashinfer_backend,
        )
        return cuda_unquantized_gemm

    logger.info_once(
        "Using FlashInfer %s for eligible unquantized BF16 GEMMs.",
        backend_spec.flashinfer_backend,
    )
    return functools.partial(
        cuda_flashinfer_bf16_gemm,
        vllm_backend=linear_backend,
        pdl=current_platform.is_arch_support_pdl(),
    )

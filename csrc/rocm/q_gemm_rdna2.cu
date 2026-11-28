// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// W4A16 GPTQ kernel for RDNA2 (gfx1030 class), templated on the
// activation dtype (half). Adapted from W4A16 GPTQ kernel
// for RDNA3 (csrc/rocm/q_gemm_rdna3.cu) with the following changes:
//
//   1. Decode only. M_COUNT ∈ {1, 2, 4, 8} covers M ∈ [1, 15] in
//      tiles. Prefill is gptq_gemm_rdna2_prefill. gfx1030 has no WMMA
//      ISA (that landed on RDNA3, gfx1100+).
//
//   2. Direct write to f16 output via packed CAS-loop on a 64-bit
//      word (atomic_add_pk4_f16). gfx1030 has no native
//      v_global_atomic_pk_add_f16, so the kernel emulates one with
//      global_atomic_cmpswap_b64. This avoids the M*N*4-byte FP32 scratch
//      buffer + memset + cast-pass that an fp32-accumulator design would
//      need; the caller passes a zero-initialised f16 output tensor
//      and every block atomically adds its partial sum into it.
//
//   3. Wave32 geometry sized for high CU saturation: THREADS_X=256
//      (8 waves per block) and BLOCK_KN_SIZE=256, with each thread
//      computing 4 N output columns. gridDim.z = K / BLOCK_KN_SIZE
//      splits K and the output is atomically accumulated. fp16 uses
//      v_dot2_f32_f16 (__builtin_amdgcn_fdot2) directly. M_COUNT ∈ {1, 2,
//      4, 8} is selected at launch based on size_m. Prefill is
//      gptq_gemm_rdna2_prefill.

#include <cstdint>
#include <cstdio>

#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "q_gemm_rdna2_common.cuh"
#include "qdq_4_rdna2.cuh"

#if defined(__HIPCC__) && defined(__gfx1030__)
  #define __HIP__RDNA2__
#endif

void moe_fixedpoint_to_half_rdna2(const torch::Tensor&, torch::Tensor&);

namespace vllm {
namespace gptq_rdna2 {

// BLOCK_KN_SIZE = 256 (was 128 in exllama). Each block covers 256 K
// elements and THREADS_X*4 = 1024 N columns. For Qwen-class K=4096 this
// halves gridDim.z (32 → 16) and therefore halves the atomic count per
// output position vs the exllama default. THREADS_X=256 = 8 waves on RDNA2
// wave32; with ~32 wave slots per CU we still fit 4 blocks per CU at peak.
//
// We tried BLOCK_KN_SIZE=512 (microbench on Qwen3.6-27B): bf16 improved
// 5-10% at large M (atomic CAS halved), but fp16 decode regressed up to
// +40% on qkv-square (32 → 45 μs at M=1). Cause: 16 waves/block × 16
// total blocks for [M=1, K=N=4096] only saturates ~8 of the 96 CUs,
// breaking memory-latency hiding for the fp16 path which is already
// memory-bound. Reverted to 256; bf16 keeps most of its gains from the
// fp32 dequant rewrite alone.
#define BLOCK_KN_SIZE 256
#define THREADS_X 256

// Device code below is RDNA2-only; non-RDNA2 device passes fall through to
// the empty __global__ stub at the #else below for symbol parity.
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)

// Shared per-dtype helpers are in q_gemm_rdna2_common.cuh (tzero, dot22_8_f,
// atomic_add_pk4_f16, load4_zeros, load4_scales, refresh_group, epilogue).

// ---------------------------------------------------------------------------
// Main kernel.
// ---------------------------------------------------------------------------

template <typename T, int M_COUNT>
__global__ void gemm_q4_kernel_rdna2(
    const T* __restrict__ a, const uint32_t* __restrict__ b_q_weight,
    const uint32_t* __restrict__ b_qzeros, const T* __restrict__ b_scales,
    T* __restrict__ c, const int size_m, const int size_n, const int size_k,
    const int groups, const int zero_offset, const int* __restrict__ b_q_perm,
    long long* fixed) {
  const int t = threadIdx.x;
  const int offset_n = blockIdx.x * BLOCK_KN_SIZE * 4;
  const int offset_m = blockIdx.y * M_COUNT;
  const int offset_k = blockIdx.z * BLOCK_KN_SIZE;
  const int end_k = min(offset_k + BLOCK_KN_SIZE, size_k);
  const int n = offset_n + t * 4;

  // LDS layout: [M_COUNT][BLOCK_KN_SIZE + LDS_PAD]. The PAD=8 elements per M
  // row break the natural 256-element/512-byte alignment that would otherwise
  // collide on the same LDS bank when a thread reads block_a[0..M_COUNT-1][k]
  // (same k, different m). Row stride becomes 264 elements * 2B = 528B = 132
  // 4-byte banks, so m-stride hits banks (m*132)%32 = (m*4)%32 — distinct for
  // all M_COUNT ≤ 8. Cost: 16B LDS per block, irrelevant.
  constexpr int LDS_PAD = 8;
  __shared__ T block_a[M_COUNT][BLOCK_KN_SIZE + LDS_PAD];

  // Stage A: each thread loads 1 K element per M row into LDS (with optional
  // act-order permutation). THREADS_X == BLOCK_KN_SIZE so this is a 1:1 map.
  // For M_COUNT > 1 with size_m not a multiple of M_COUNT, slots past size_m
  // are zero-padded so the dot product contribution is 0 (we then skip the
  // atomic write for those rows below).
  //
  // M=1 fast path: skip LDS staging + __syncthreads entirely. All 256 threads
  // read the SAME 8-element A window per inner step (a_off is uniform across
  // the block), so the cache-line broadcast through L1 makes global reads as
  // cheap as LDS reads. Measured: ~1% on 4B b=1, ~6% on 27B b=1 in=128.
  static_assert(BLOCK_KN_SIZE == THREADS_X,
                "BLOCK_KN_SIZE must equal THREADS_X (1 K element per thread)");
  // The fp16 inner loop indexes block_a[m][a_off] unconditionally, so we MUST
  // stage A through LDS even at M=1 to avoid reading uninitialized shared
  // memory.
  if (offset_k + t < end_k) {
  #pragma unroll
    for (int m = 0; m < M_COUNT; ++m) {
      T av;
      if (offset_m + m < size_m) {
        const T* a_row = a + (offset_m + m) * size_k;
        if (b_q_perm)
          av = a_row[b_q_perm[offset_k + t]];
        else
          av = a_row[offset_k + t];
      } else {
        av = tzero<T>();  // zero-pad invalid M rows
      }
      block_a[m][t] = av;
    }
  }

  // Threads beyond the right edge of N have nothing to do. Note: we must NOT
  // return before __syncthreads() if any thread in the block participates in
  // the LDS load above — but here all THREADS_X (=256) threads always do,
  // regardless of whether their `n` is in bounds.
  __syncthreads();

  if (n >= size_n) return;

  // Group bookkeeping. We require size_k % groups == 0 (groupsize divides K).
  const int groupsize = size_k / groups;
  int group = offset_k / groupsize;
  int nextgroup = (group + 1) * groupsize;

  // qweight stride: weights are [K/8, N] uint32 with K packed at dim 0.
  int qk = offset_k / 8;
  const uint32_t* b_ptr = b_q_weight + qk * size_n + n;

  // Per-column dequant constants: unscaled zero offsets in fp16 and hoisted
  // group scale in fp32 (drops y1y16_h[4][2] and hoists 64 v_pk_mul_f16 +
  // 16 v_add_f32 per group into 4 v_fma_f32 per 32-element k-step).
  half2 z1z16_h[4][2];
  float group_scales[4];
  refresh_group_unscaled<4>(group, n, b_qzeros, b_scales, size_n, zero_offset,
                            z1z16_h, group_scales);

  float block_c[M_COUNT][4];
  #pragma unroll
  for (int m = 0; m < M_COUNT; ++m) {
  #pragma unroll
    for (int j = 0; j < 4; ++j) block_c[m][j] = 0.0f;
  }

  // Note on group-transition granularity: we check `k == nextgroup` at the
  // start of each outer iteration (which advances K by 32). This is correct
  // when group_size >= 32 and group_size % 32 == 0.
  //
  // Software pipelining: we issue all 4 vectorized weight loads up front
  // before any dequant/FMA depends on them.
  int k = offset_k;
  while (k < end_k) {
    if (k == nextgroup) {
      group++;
      nextgroup += groupsize;
      refresh_group_unscaled<4>(group, n, b_qzeros, b_scales, size_n,
                                zero_offset, z1z16_h, group_scales);
    }

    // Prefetch all four j-iterations' weight words. The compiler emits 4
    // global_load_b128 instructions back-to-back; the dependent dequant +
    // FMA work below hides their latency.
    int4 b_w[4];
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      b_w[j] = *(const int4*)(b_ptr + j * size_n);
    }
    b_ptr += 4 * size_n;

    if constexpr (M_COUNT == 1) {
      // Avoid allocating grp_c[1][4] when M_COUNT == 1 so occupancy stays at
      // full 16 waves/SIMD without serializing a 4-accumulator chain across j.
  #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int a_off = (k - offset_k) + 8 * j;

        half2 dq[4][4];
        dequant_4bit_8_fp16_unscaled((uint32_t)b_w[j].x, dq[0], z1z16_h[0]);
        dequant_4bit_8_fp16_unscaled((uint32_t)b_w[j].y, dq[1], z1z16_h[1]);
        dequant_4bit_8_fp16_unscaled((uint32_t)b_w[j].z, dq[2], z1z16_h[2]);
        dequant_4bit_8_fp16_unscaled((uint32_t)b_w[j].w, dq[3], z1z16_h[3]);

        const half* a_ptr = reinterpret_cast<const half*>(&block_a[0][a_off]);
        block_c[0][0] =
            __fmaf_rn(dot22_8_f(dq[0], a_ptr), group_scales[0], block_c[0][0]);
        block_c[0][1] =
            __fmaf_rn(dot22_8_f(dq[1], a_ptr), group_scales[1], block_c[0][1]);
        block_c[0][2] =
            __fmaf_rn(dot22_8_f(dq[2], a_ptr), group_scales[2], block_c[0][2]);
        block_c[0][3] =
            __fmaf_rn(dot22_8_f(dq[3], a_ptr), group_scales[3], block_c[0][3]);
      }
    } else {
      float grp_c[M_COUNT][4];
  #pragma unroll
      for (int m = 0; m < M_COUNT; ++m) {
  #pragma unroll
        for (int col = 0; col < 4; ++col) grp_c[m][col] = 0.0f;
      }

  #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int a_off = (k - offset_k) + 8 * j;

        half2 dq[4][4];
        dequant_4bit_8_fp16_unscaled((uint32_t)b_w[j].x, dq[0], z1z16_h[0]);
        dequant_4bit_8_fp16_unscaled((uint32_t)b_w[j].y, dq[1], z1z16_h[1]);
        dequant_4bit_8_fp16_unscaled((uint32_t)b_w[j].z, dq[2], z1z16_h[2]);
        dequant_4bit_8_fp16_unscaled((uint32_t)b_w[j].w, dq[3], z1z16_h[3]);

  #pragma unroll
        for (int m = 0; m < M_COUNT; ++m) {
          const half* a_ptr = reinterpret_cast<const half*>(&block_a[m][a_off]);
          grp_c[m][0] = dot22_8_acc(dq[0], a_ptr, grp_c[m][0]);
          grp_c[m][1] = dot22_8_acc(dq[1], a_ptr, grp_c[m][1]);
          grp_c[m][2] = dot22_8_acc(dq[2], a_ptr, grp_c[m][2]);
          grp_c[m][3] = dot22_8_acc(dq[3], a_ptr, grp_c[m][3]);
        }
      }
  #pragma unroll
      for (int m = 0; m < M_COUNT; ++m) {
  #pragma unroll
        for (int col = 0; col < 4; ++col) {
          block_c[m][col] =
              __fmaf_rn(grp_c[m][col], group_scales[col], block_c[m][col]);
        }
      }
    }
    k += 32;  // 4 weight words * 8 nibbles = 32 K elements
  }

  // Pack partial sums into two half2 pairs and atomically add to the
  // zero-initialized fp16 output.
  epilogue<M_COUNT>(block_c, offset_m, size_m, size_n, n, c, fixed);
}

#else  // non-RDNA2 device pass: empty __global__ for symbol parity.

template <typename T, int M_COUNT>
__global__ void gemm_q4_kernel_rdna2(const T*, const uint32_t*, const uint32_t*,
                                     const T*, T*, const int, const int,
                                     const int, const int, const int,
                                     const int*, long long*) {}

#endif  // __HIP__RDNA2__ || !__HIP_DEVICE_COMPILE__

// ---------------------------------------------------------------------------
// Launcher.
// ---------------------------------------------------------------------------

template <typename T, int M_COUNT>
void launch_gemm_q4_for_mcount(const T* a, const uint32_t* b_q_weight,
                               const uint32_t* b_qzeros, const T* b_scales,
                               const int* b_q_perm, T* c, int size_m,
                               int size_n, int size_k, int groups,
                               int zero_offset, cudaStream_t stream,
                               long long* fixed = nullptr) {
  dim3 block(THREADS_X);
  dim3 grid((size_n + BLOCK_KN_SIZE * 4 - 1) / (BLOCK_KN_SIZE * 4),
            (size_m + M_COUNT - 1) / M_COUNT,
            (size_k + BLOCK_KN_SIZE - 1) / BLOCK_KN_SIZE);

  gemm_q4_kernel_rdna2<T, M_COUNT><<<grid, block, 0, stream>>>(
      a, b_q_weight, b_qzeros, b_scales, c, size_m, size_n, size_k, groups,
      zero_offset, b_q_perm, fixed);
}
// Dispatch to the largest M_COUNT template that doesn't waste more than
// half a tile. Caps at 8: above that, larger M_COUNT wastes too many
// thread slots. Prefill is gptq_gemm_rdna2_prefill.
//
// Tile-waste table:
//   M=1   -> M_COUNT=1   (no waste)
//   M=2,3 -> M_COUNT=2   (M=3 wastes 1/2 of last tile)
//   M=4-7 -> M_COUNT=4   (worst case M=5: wastes 3/4 of last tile)
//   M=8-15-> M_COUNT=8   (worst case M=9: wastes 7/8 of last tile)
// "Wasted" rows are zero-padded in LDS and skip the atomic write, so they
// only burn instructions on the last block, never affect correctness.
template <typename T>
void launch_gemm_q4(const T* a, const uint32_t* b_q_weight,
                    const uint32_t* b_qzeros, const T* b_scales,
                    const int* b_q_perm, T* c, int size_m, int size_n,
                    int size_k, int groups, bool use_v2_format,
                    cudaStream_t stream, long long* fixed = nullptr) {
  const int zero_offset = use_v2_format ? 0 : 1;

  if (size_m == 1) {
    launch_gemm_q4_for_mcount<T, 1>(a, b_q_weight, b_qzeros, b_scales, b_q_perm,
                                    c, size_m, size_n, size_k, groups,
                                    zero_offset, stream, fixed);
  } else if (size_m <= 3) {
    launch_gemm_q4_for_mcount<T, 2>(a, b_q_weight, b_qzeros, b_scales, b_q_perm,
                                    c, size_m, size_n, size_k, groups,
                                    zero_offset, stream, fixed);
  } else if (size_m <= 7) {
    launch_gemm_q4_for_mcount<T, 4>(a, b_q_weight, b_qzeros, b_scales, b_q_perm,
                                    c, size_m, size_n, size_k, groups,
                                    zero_offset, stream, fixed);
  } else {
    // M_COUNT=8 covers M in [8, 15]. For M >= 16, the public entry
    // point's caller should dispatch to a separate path; this kernel
    // still produces correct output but the scalar dot-product path
    // is unlikely to be throughput-competitive at large M.
    launch_gemm_q4_for_mcount<T, 8>(a, b_q_weight, b_qzeros, b_scales, b_q_perm,
                                    c, size_m, size_n, size_k, groups,
                                    zero_offset, stream, fixed);
  }
}

}  // namespace gptq_rdna2
}  // namespace vllm

// ---------------------------------------------------------------------------
// Public entry point.
// ---------------------------------------------------------------------------
//
// Inputs:
//   a         [M, K]            half
//   b_q_weight[K/8, N]          uint32 (already shuffled via gptq_shuffle)
//   b_qzeros  [groups, N/8]     uint32 (packed 4-bit zeros)
//   b_scales  [groups, N]       half
//   b_g_idx   [K] or empty      int32 (act-order permutation; empty=identity)
//   use_v2_format                bool   (true = GPTQv2, no +1 zero offset)
//
// Output:
//   c         [M, N]            half

torch::Tensor gptq_gemm_rdna2(torch::Tensor a, torch::Tensor b_q_weight,
                              torch::Tensor b_qzeros, torch::Tensor b_scales,
                              torch::Tensor b_g_idx, bool use_v2_format,
                              bool deterministic) {
  if (deterministic) {
    TORCH_CHECK(
        a.dim() == 2 && a.size(1) > 0 && a.size(1) % 32 == 0,
        "deterministic dense: a must be [M,K], positive K divisible by 32");
    TORCH_CHECK(
        b_q_weight.dim() == 2 && b_qzeros.dim() == 2 && b_scales.dim() == 2,
        "deterministic dense: weights must be matrices");
    TORCH_CHECK(b_q_weight.scalar_type() == torch::kInt32 &&
                    b_qzeros.scalar_type() == torch::kInt32,
                "deterministic dense: packed weights/zeros must be int32");
    TORCH_CHECK(b_q_weight.device() == a.device() &&
                    b_qzeros.device() == a.device() &&
                    b_scales.device() == a.device(),
                "deterministic dense: all inputs must share a device");
    TORCH_CHECK(b_q_weight.is_contiguous() && b_qzeros.is_contiguous() &&
                    b_scales.is_contiguous(),
                "deterministic dense: weights must be contiguous");
    const int64_t k = a.size(1), n = b_q_weight.size(1),
                  groups = b_qzeros.size(0);
    TORCH_CHECK(n > 0 && n % 8 == 0 && b_q_weight.size(0) * 8 == k &&
                    groups > 0 && k % groups == 0 && k / groups >= 32 &&
                    (k / groups) % 32 == 0 && b_qzeros.size(1) * 8 == n &&
                    b_scales.size(0) == groups && b_scales.size(1) == n,
                "deterministic dense: incompatible weight/group shapes");
    TORCH_CHECK(
        b_g_idx.numel() == 0 ||
            (b_g_idx.device() == a.device() &&
             b_g_idx.scalar_type() == torch::kInt32 && b_g_idx.numel() == k &&
             b_g_idx.is_contiguous()),
        "deterministic dense: g_idx must be empty or contiguous int32[K]");
    if (!a.is_contiguous()) a = a.contiguous();
  }
  TORCH_CHECK(a.is_cuda(), "a must be a CUDA/HIP tensor");
  TORCH_CHECK(b_q_weight.is_cuda(), "b_q_weight must be a CUDA/HIP tensor");
  TORCH_CHECK(b_qzeros.is_cuda(), "b_qzeros must be a CUDA/HIP tensor");
  TORCH_CHECK(b_scales.is_cuda(), "b_scales must be a CUDA/HIP tensor");
  TORCH_CHECK(a.dim() == 2, "a must be 2D [M, K]");
  TORCH_CHECK(b_q_weight.dim() == 2, "b_q_weight must be 2D [K/8, N]");
  TORCH_CHECK(a.scalar_type() == torch::kHalf,
              "gptq_gemm_rdna2 only supports fp16");
  TORCH_CHECK(a.scalar_type() == b_scales.scalar_type(),
              "b_scales dtype must match a");
  // The kernel indexes a_row[offset_k + t] with a stride-1 assumption; a
  // non-contiguous activation (strided view at TP>2) reads the wrong data.
  if (!a.is_contiguous()) {
    a = a.contiguous();
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(a));
  auto stream = at::cuda::getCurrentCUDAStream();

  int size_m = (int)a.size(0);
  int size_k = (int)a.size(1);
  int size_n = (int)b_q_weight.size(1);
  int groups = (int)b_qzeros.size(0);

  TORCH_CHECK(b_q_weight.size(0) * 8 == size_k,
              "b_q_weight first dim must be K/8");
  TORCH_CHECK(size_k % 32 == 0, "K must be divisible by 32");
  TORCH_CHECK(groups > 0 && size_k % groups == 0 && (size_k / groups) >= 32 &&
                  (size_k / groups) % 32 == 0,
              "group_size must be a multiple of 32");
  TORCH_CHECK(b_scales.size(0) == groups,
              "b_scales must have same group count as qzeros");
  TORCH_CHECK(b_scales.size(1) == size_n, "b_scales last dim must be N");
  TORCH_CHECK(size_n % 8 == 0, "N must be a multiple of 8 (64-bit atomic CAS)");

  auto opts = torch::TensorOptions().dtype(a.dtype()).device(a.device());
  // Fresh output per call (zeroed: the kernel accumulates with atomics). A
  // shared persistent buffer aliased every W4A16 GEMM output: two projections
  // alive at once, or an output fed back as the next GEMM's input after an
  // in-place norm, were silently clobbered.
  at::Tensor c = deterministic ? torch::empty({size_m, size_n}, opts)
                               : torch::zeros({size_m, size_n}, opts);
  // Per-invocation storage is graph-pool owned during capture, never a
  // process-global alias. Finalization uses Q32 -> FP32 -> FP16 once.
  at::Tensor fixed;
  long long* fixed_ptr = nullptr;
  if (deterministic) {
    fixed = torch::zeros({size_m, (int64_t)size_n + 1},
                         a.options().dtype(torch::kInt64));
    fixed_ptr = reinterpret_cast<long long*>(fixed.data_ptr<int64_t>());
  }

  const int* g_idx_ptr = nullptr;
  if (!b_g_idx.device().is_meta() && b_g_idx.numel() > 0) {
    TORCH_CHECK(b_g_idx.scalar_type() == torch::kInt32,
                "b_g_idx must be int32");
    g_idx_ptr = (const int*)b_g_idx.data_ptr();
  }

  vllm::gptq_rdna2::launch_gemm_q4<half>(
      (const half*)a.data_ptr(), (const uint32_t*)b_q_weight.data_ptr(),
      (const uint32_t*)b_qzeros.data_ptr(), (const half*)b_scales.data_ptr(),
      g_idx_ptr, (half*)c.data_ptr(), size_m, size_n, size_k, groups,
      use_v2_format, stream, fixed_ptr);

  if (deterministic) moe_fixedpoint_to_half_rdna2(fixed, c);
  return c;
}

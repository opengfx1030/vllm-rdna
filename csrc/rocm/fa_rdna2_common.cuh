// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Shared device primitives, tile constants, and combine/validation helpers
// for FA-RDNA2 (gfx1030) attention translation units.

#ifndef _FA_RDNA2_COMMON_CUH
#define _FA_RDNA2_COMMON_CUH

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <torch/all.h>

#include <cstdint>

// ---- Tile constants for gfx1030 -----------------------------------------
// Defined at global scope (not inside namespace vllm::fa_rdna2) because
// __global__ kernel functions in HIP do not reliably resolve namespace-
// scoped constexpr values at template instantiation time.
constexpr int BC = 64;
constexpr int BC_256 = 32;
constexpr int MAX_SPLITS = 16;
constexpr int BR_PREFILL = 16;
constexpr int THREADS_PREFILL = 128;
constexpr int HEAD_DIM_PAGED_128 = 128;

__device__ __forceinline__ float fdot2(half2 q, half2 k, float acc) {
  return __builtin_amdgcn_fdot2(q, k, acc, false);
}

using fa_f16x2 = _Float16 __attribute__((ext_vector_type(2)));

// Value-taken bit_cast avoids clang-23 vector-element lvalue lowering bug.
__device__ __forceinline__ float fa_dot2(uint32_t a, uint32_t b, float acc) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(fa_f16x2, a),
                                __builtin_bit_cast(fa_f16x2, b), acc, false);
}

__device__ __forceinline__ uint32_t fa_pack_h2(float lo, float hi) {
  const uint16_t a = __builtin_bit_cast(uint16_t, (_Float16)lo);
  const uint16_t b = __builtin_bit_cast(uint16_t, (_Float16)hi);
  return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

// 16-lane row-group DPP xor (no ds_bpermute round trip).
template <int M>
__device__ __forceinline__ float fa_row_xor(float v) {
  static_assert(M > 0 && M < 16, "row_xmask stays inside a row of 16 lanes");
  return __int_as_float(__builtin_amdgcn_update_dpp(
      0, __float_as_int(v), 0x160 + M, 0xF, 0xF, false));
}

// Broadcast lane N of a 16-lane row group to all 16 lanes via DPP row_share.
template <int N>
__device__ __forceinline__ uint32_t fa_row_share(uint32_t v) {
  static_assert(N >= 0 && N < 16, "row_share picks a lane of a row of 16");
  return static_cast<uint32_t>(__builtin_amdgcn_update_dpp(
      0, static_cast<int>(v), 0x150 + N, 0xF, 0xF, false));
}

__device__ __forceinline__ void fa_setprio(int p) {
  if (p == 1) {
    __builtin_amdgcn_s_setprio(1);
  } else {
    __builtin_amdgcn_s_setprio(0);
  }
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor(v, offset));
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset);
  }
  return v;
}

// Block reductions across all warps in the CTA (4 warps for 128T, 8 for 256T).
// Caller must size shared as `(THREADS / 32 + 1)` floats; shared[nwarps] is
// the broadcast slot.
__device__ __forceinline__ float block_reduce_max(float v, float* shared) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  v = warp_reduce_max(v);
  if (lane == 0) shared[wid] = v;
  __syncthreads();
  v = (threadIdx.x < static_cast<unsigned>(nwarps)) ? shared[lane] : -INFINITY;
  if (wid == 0) v = warp_reduce_max(v);
  if (wid == 0 && lane == 0) shared[nwarps] = v;
  __syncthreads();
  return shared[nwarps];
}

__device__ __forceinline__ float block_reduce_sum(float v, float* shared) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) shared[wid] = v;
  __syncthreads();
  v = (threadIdx.x < static_cast<unsigned>(nwarps)) ? shared[lane] : 0.0f;
  if (wid == 0) v = warp_reduce_sum(v);
  if (wid == 0 && lane == 0) shared[nwarps] = v;
  __syncthreads();
  return shared[nwarps];
}

// XOR swizzle for sK/sV shared-memory indexing to reduce LDS bank conflicts.
__device__ __forceinline__ int fa_swz_d(int d, int k) {
  return d ^ ((k & 7) << 4);
}

// Causal windows include [q-w+1, q]; non-causal windows include
// [q-w+1, q+w-1], matching Triton's symmetric DFlash mask.
__device__ __forceinline__ bool fa_masked(int q, int k, int causal,
                                          int sliding_window) {
  return (causal && k > q) ||
         (sliding_window > 0 &&
          (q - k >= sliding_window || (!causal && k - q >= sliding_window)));
}

// Clips the K/V tile walk [lo, hi) of a CTA to non-masked tiles.
__device__ __forceinline__ void fa_clip_kv_walk(int& lo, int& hi, int q_first,
                                                int rows, int causal,
                                                int sliding_window, int tile) {
  if (causal) hi = min(hi, q_first + rows);
  if (sliding_window > 0) {
    if (!causal) hi = min(hi, q_first + rows - 1 + sliding_window);
    const int first = q_first - sliding_window + 1;
    if (first > lo) lo += (first - lo) / tile * tile;
  }
}

// Sequence of decode query token `tok` and the number of keys it attends to.
__device__ __forceinline__ int fa_decode_token_seq(const int* cu_query_lens,
                                                   int num_seqs, int tok,
                                                   const int* seq_lens,
                                                   int& kv_len) {
  if (cu_query_lens == nullptr) {
    kv_len = seq_lens[tok];
    return tok;
  }
  int lo = 0, hi = num_seqs;
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (cu_query_lens[mid] <= tok) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const int end = cu_query_lens[lo + 1];
  kv_len = tok < end ? seq_lens[lo] - (end - 1 - tok) : 0;
  return lo;
}

// The entry points write the attention output straight into the caller's
// buffer: no staging tensor and no copy kernel afterwards.
inline void fa_check_io(const torch::Tensor& Q, const torch::Tensor& out) {
  TORCH_CHECK(Q.is_contiguous(), "Q must be contiguous [num_tokens, H_q, D]");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == Q.scalar_type() &&
                  out.is_contiguous() && out.sizes() == Q.sizes(),
              "out must be a contiguous tensor with Q's dtype and shape");
}

// Shared split-K Stage 2 combine launcher (implemented in fa_rdna2_decode.cu).
// Expects base-e log-sum-exp maxima in M_p.
void fa_rdna2_launch_decode_combine(const float* O_p, const float* M_p,
                                    const float* L_p, half* O, int num_tokens,
                                    int H_q, int kv_splits, int D,
                                    hipStream_t stream);

namespace vllm {
namespace int4_kv {
struct Int4KvLayout;
}
}  // namespace vllm

// Generic INT4 misaligned-layout decode fallback (implemented in
// fa_rdna2_decode.cu).
void fa_rdna2_launch_int4_decode_fallback(
    const half* q, const uint8_t* kc, const uint8_t* vc, const int* bt,
    const int* lens, int max_blocks, int block_size, float* op, float* mp,
    float* lp, int nt, int hq, int hk, int splits, int groups, float scale,
    int sliding_window, const int* cu, int ns, int d,
    const vllm::int4_kv::Int4KvLayout& layout, hipStream_t stream);

#endif  // _FA_RDNA2_COMMON_CUH

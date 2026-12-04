// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Flash Attention v2 kernels for RDNA2 (gfx1030)
//
// Two kernels are provided:
//   - Decode: Br=1 per CTA, split-K across multiple CTAs per head.
//   - Prefill: Br=16 per CTA, no split-K (one CTA per (b, h_q, q_block)).
//
// Decode layout: Q[B, H_q, D], K[N, H_kv, D], V[N, H_kv, D], O[B, H_q, D].
// Prefill layout: Q[B, H_q, N_q, D], K[N, H_kv, D], V[N, H_kv, D], O[B, H_q,
// N_q, D].
//
// GQA: H_q may be a multiple of H_kv (kv_group_num = H_q / H_kv).
// Each query head H_q[h] attends to H_kv[h / kv_group_num].
//
// Decode algorithm (FA2 split-K, Br=1):
//   Stage 1 (per CTA, per (batch, head, kv_split)):
//     Initialize m_i = -inf, l_i = 0, O_i = 0
//     For each K/V block in this split:
//       Load K_j[BC][D], V_j[BC][D] into shared memory
//       S[BC] = Q . K_j^T * scale
//       m_new = max(m_i, max(S))
//       P[BC] = exp(S - m_new)   (write to shared memory)
//       l_new = exp(m_i - m_new) * l_i + sum(P)
//       O_i = exp(m_i - m_new) * O_i + P . V_j
//       m_i = m_new, l_i = l_new
//     Write (O_i, m_i, l_i) to global
//
//   Stage 2 (per (batch, head)):
//     Load all splits' (O_k, m_k, l_k)
//     m_global = max(m_k)
//     O_final = sum(exp(m_k - m_global) * O_k) / sum(exp(m_k - m_global) * l_k)
//
// Prefill algorithm (FA2, Br=16, no split-K):
//   Per CTA (per (batch, head, q_block)):
//     Load Q[Br x D] into shared memory
//     Initialize m[Br] = -inf, l[Br] = 0, O[Br x D] = 0
//     For each K/V block:
//       Load K[BC x D], V[BC x D] into shared memory
//       S[Br x BC] = Q . K^T * scale
//       For each row br:
//         m_new[br] = max(m[br], max_k S[br, k])
//         P[br, k] = exp(S[br, k] - m_new[br])
//         l_new[br] = exp(m[br] - m_new[br]) * l[br] + sum_k P[br, k]
//         O[br, :] = exp(m[br] - m_new[br]) * O[br, :] + sum_k P[br, k] * V[k,
//         :] m[br] = m_new[br], l[br] = l_new[br]
//     O[br, :] /= l[br]
//
// Tile sizes for gfx1030 (V620, 72 CUs, 4MB L2):
//   Decode:  Br = 1,  Bc = 64, head_dim = 128, THREADS = 128 (~33 KB smem)
//   Prefill: Br = 16, Bc = 64, head_dim = 128, THREADS = 128 (~48 KB smem)
//
// Each thread owns one O element (D=128, THREADS=128) and one P[k] element
// for the online softmax. P[k] is written to shared memory so all threads
// can use it for the O update (PV dot product).
//
// V_DOT2_F32_F16 intrinsic: 2 fp16 multiply-adds per instruction.
// fp32 accumulators for m, l, o_acc (numerical stability).

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>
#include <type_traits>

#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>

#include "rdna2_scratch.cuh"
// Packed INT4 + FP16 block-scale KV cache layout and its dequant helpers.
// Shared with the QSA decode kernels so the format has one definition.
#include "int4_kv_layout_common.cuh"

using vllm::int4_kv::int4_eight_from_rows;
using vllm::int4_kv::int4_load_half;
using vllm::int4_kv::int4_pair_from_rows;
using vllm::int4_kv::Int4KvArg;
using vllm::int4_kv::Int4KvLayout;

// ---- Tile constants for gfx1030 -----------------------------------------
// Defined at global scope (not inside namespace vllm::fa_rdna2) because
// __global__ kernel functions in HIP do not reliably resolve namespace-
// scoped constexpr values at template instantiation time. Keeping these
// at global scope lets every kernel reference them unqualified.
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

// Block reductions across 4 warps (THREADS=128). shared[4] is scratch.
// Result is broadcast to all threads in the block via shared memory.
// Caller must size shared as 5 floats: shared[0..3] for warp partials,
// shared[4] for the broadcast result. The caller is responsible for
// not clobbering shared[4] between the reduction and the broadcast read.
__device__ __forceinline__ float block_reduce_max(float v, float* shared) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_reduce_max(v);
  if (lane == 0) shared[wid] = v;
  __syncthreads();
  v = (threadIdx.x < 4) ? shared[lane] : -INFINITY;
  if (wid == 0) v = warp_reduce_max(v);
  if (wid == 0 && lane == 0) shared[4] = v;
  __syncthreads();
  return shared[4];
}

__device__ __forceinline__ float block_reduce_sum(float v, float* shared) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) shared[wid] = v;
  __syncthreads();
  v = (threadIdx.x < 4) ? shared[lane] : 0.0f;
  if (wid == 0) v = warp_reduce_sum(v);
  if (wid == 0 && lane == 0) shared[4] = v;
  __syncthreads();
  return shared[4];
}

// XOR swizzle for sK/sV shared-memory indexing to reduce LDS bank conflicts.
// Pattern: d_swizzled = d ^ ((k & 7) << 4). For HEAD_DIM=128 / RDNA2 64-bank
// LDS, this shifts access patterns so 32-thread lanes reading different rows
// (k) but the same column (d) hit distinct banks rather than colliding on one.
// Smem cost: zero (same storage layout, remapped indexing on read & write).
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

// Clips the K/V tile walk [lo, hi) (tiles at lo + i * tile) of a CTA whose
// query rows sit at positions [q_first, q_first + rows) to the tiles that are
// not masked for every row: past the causal diagonal of the last row, or left
// of the sliding window of the first row. Kept tiles keep their boundaries,
// so the result is bit-identical to walking and masking every tile.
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
// Without cu_query_lens every query token is its own sequence. With it, a
// sequence's queries are its last q_len positions (spec-decode verify or a
// short extend), so token i of a q_len-token query sees seq_len - (q_len -
// 1 - i) keys: the causal mask becomes a per-token KV length. Tokens past
// the last query (graph padding) see none.
__device__ __forceinline__ int fa_decode_token_seq(const int* cu_query_lens,
                                                   int num_seqs, int tok,
                                                   const int* seq_lens,
                                                   int& kv_len) {
  if (cu_query_lens == nullptr) {
    kv_len = seq_lens[tok];
    return tok;
  }
  // Last sequence starting at or before tok (zero-length ones are skipped).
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

// fp8 e4m3fn -> fp16 conversion (software, no fp8 hardware needed on gfx1030)
// e4m3: [S(1) | E(4) | M(3)], bias=7
// fp16:  [S(1) | E(5) | M(10)], bias=15
// Normal values: fp16_exp = e4m3_exp + 8, fp16_mant = e4m3_mant << 7
__device__ __forceinline__ half fp8_e4m3_to_half(uint8_t val) {
  uint32_t s = (val >> 7) & 1;
  uint32_t e = (val >> 3) & 0xF;
  uint32_t m = val & 0x7;
  union {
    uint16_t bits;
    half h;
  } u;
  if (e == 0 && m == 0) {
    u.bits = s << 15;  // +/-0
  } else if (e == 0) {
    // Subnormal: 2^(1-7) * m/8 = m * 2^(-9)
    float v = (float)m * 0.001953125f;
    u.h = __float2half_rn(s ? -v : v);
  } else {
    // Normal (exp 1..15, all finite in e4m3fn): direct bit conversion
    u.bits = (uint16_t)((s << 15) | ((e + 8) << 10) | (m << 7));
  }
  return u.h;
}

// Per-element KV load from the paged cache with optional inline fp8 dequant.
// For IS_FP8 the cache element is a raw uint8 e4m3 byte; it is converted to
// an fp16 half and scaled by the per-tensor kv scale inside the kernel --
// the shared-memory tile stays fp16 so the fdot2 (V_DOT2_F32_F16) QK dot
// product and the fp32 PV accumulation are unchanged.
template <typename KV_T, bool IS_FP8>
__device__ __forceinline__ half fa_kv_load(const KV_T* ptr, float scale) {
  if constexpr (IS_FP8) {
    return __hmul(fp8_e4m3_to_half(static_cast<uint8_t>(*ptr)),
                  __float2half(scale));
  } else if constexpr (std::is_same_v<KV_T, __hip_bfloat16>) {
    return __float2half_rn(__bfloat162float(*ptr));
  } else {
    return *ptr;
  }
}

// =====================================================================
// DECODE STAGE 1 (PAGED): per-CTA partials, K/V read from paged blocks
// =====================================================================
//
// Reads K/V from vLLM's paged cache ([num_blocks, H_kv, D/x, block_size, x]).
// Each query token is a separate sequence in the batch with its own
// block_table and seq_len.
//
// Grid: (num_tokens, H_q, kv_splits)
//   blockIdx.x = token_idx (== seq_idx for decode — one query per seq)
//   blockIdx.y = h_q
//   blockIdx.z = split
//
// Strides for the 5D paged cache (element units):
//   stride_kc0/vc0 = one block
//   stride_kc1/vc1 = one head within a block
//   stride_kc2/vc2 = one D/x sub-dim
//   stride_kc3/vc3 = one slot within a block
//   stride_kc4/vc4 = one x-element
// K and V have SEPARATE stride sets because reshape_and_cache writes K
// packed ([.., D/x, bs, x], x-innermost) but V unpacked ([.., D, bs],
// slot-innermost). The Python side re-views V via
// view(nb, h, D/x, x, bs).permute(0, 1, 2, 4, 3) so its strides describe
// the real physical layout (vc3 = 1, vc4 = bs).
//   x_dim = packing factor (typically 8 for fp16)
//
// HEAD_DIM = 128 specialization (the original kernel). A HEAD_DIM = 256
// variant `fa_decode_paged_splitk_kernel_256` follows below for Qwen3.5.

// HEAD_DIM = 128 specialization of the paged decode kernel.
//
// Template parameters:
//   KV_T        : storage dtype (half, uint8_t, int8_t)
//   IS_FP8      : KV_T=uint8_t fp8 (e4m3) — per-tensor scalar scale
//   IS_INT8     : KV_T=int8_t signed int8 — per-(token, head) scale tensor
//
// For IS_INT8 the per-(token, head) scale tensor is `k_scale_per_tok` /
// `v_scale_per_tok` shaped [N_kv_total, H_kv]. We look up the scale inline
// at the KV load point — no smem scale table, no full-seq fp16 workspace.
// The smem tile layout is identical to the FP8 path (per-block tile of
// dequantized fp16 K/V) so the same online-softmax + fdot2 hot loop is
// reused without code duplication. Per the kv-int8.md wiki contract, this
// is the structural fix for OPT-D: replace the scalar-__hmul _pth stub with
// the occupancy-fixed fp16 decode tile shape, fused i8 KV load via fdot2.
template <typename KV_T, bool IS_FP8, bool IS_INT8 = false,
          bool IS_INT4 = false>
__global__ __launch_bounds__(128)
    __attribute__((amdgpu_waves_per_eu(4, 8))) void fa_decode_paged_splitk_kernel(
        const half* __restrict__ Q, const KV_T* __restrict__ key_cache,
        const KV_T* __restrict__ value_cache,
        const int* __restrict__ block_table, const int* __restrict__ seq_lens,
        const int stride_kc0, const int stride_kc1, const int stride_kc2,
        const int stride_kc3, const int stride_kc4, const int stride_vc0,
        const int stride_vc1, const int stride_vc2, const int stride_vc3,
        const int stride_vc4, const int max_blocks, const int block_size,
        const int x_dim, float* __restrict__ O_partial,
        float* __restrict__ M_partial, float* __restrict__ L_partial,
        const int num_tokens, const int H_q, const int H_kv,
        const int kv_splits, const int kv_group_num, const float scale,
        const int sliding_window, const float k_scale, const float v_scale,
        const float* __restrict__ k_scale_per_tok,
        const float* __restrict__ v_scale_per_tok,
        const int* __restrict__ cu_query_lens, const int num_seqs,
        Int4KvArg<IS_INT4> int4 = {}) {
  const int token_idx = blockIdx.x;
  const int h_q = blockIdx.y;
  const int split = blockIdx.z;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (token_idx >= num_tokens || h_q >= H_q || split >= kv_splits) return;

  // Per-query sequence length and block table base.
  int seq_len;
  const int seq = fa_decode_token_seq(cu_query_lens, num_seqs, token_idx,
                                      seq_lens, seq_len);
  const int* my_block_table = block_table + seq * max_blocks;
  if (seq_len <= 0) {
    // Empty sequence: write zeros and skip.
    if (t < HEAD_DIM_PAGED_128) {
      O_partial[((token_idx * H_q + h_q) * kv_splits + split) *
                    HEAD_DIM_PAGED_128 +
                t] = 0.0f;
    }
    if (t == 0) {
      M_partial[(token_idx * H_q + h_q) * kv_splits + split] = -INFINITY;
      L_partial[(token_idx * H_q + h_q) * kv_splits + split] = 0.0f;
    }
    return;
  }

  // sK/sV rows padded so the vectorized K store (one 16B write per lane
  // across consecutive n_local) does not collapse onto one smem bank quad.
  constexpr int DSK = HEAD_DIM_PAGED_128 + 8;
  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sK = sQ + HEAD_DIM_PAGED_128;
  half* sV = sK + BC * DSK;
  float* sP = reinterpret_cast<float*>(sV + BC * DSK);
  float* sRed = sP + BC;
  __shared__ int s_blk[BC];
  __shared__ int s_slot[BC];
  __shared__ uint64_t s_int4_data[2][IS_INT4 ? BC : 1];
  __shared__ uint64_t s_int4_scales[2][IS_INT4 ? BC : 1];

  // Load Q for this query token.
  sQ[t] = Q[(token_idx * H_q + h_q) * HEAD_DIM_PAGED_128 + t];
  __syncthreads();
  if constexpr (IS_INT4) {
    if (int4.use_rht) {
      vllm::int4_kv::rdna2_rht32_shared(sQ, HEAD_DIM_PAGED_128, t, 128);
    }
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float o_acc = 0.0f;

  // Split this sequence's KV range across kv_splits CTAs. Keys left of the
  // sliding window are never visited, and every split is a whole number of
  // tiles so each one (not only split 0) starts 8-slot aligned and takes the
  // vectorized V load.
  const int kv_lo =
      sliding_window > 0 ? max(0, seq_len - sliding_window) / BC * BC : 0;
  const int tokens_per_split =
      ((seq_len - kv_lo + kv_splits - 1) / kv_splits + BC - 1) / BC * BC;
  const int blk_start = kv_lo + split * tokens_per_split;
  const int blk_end = min(blk_start + tokens_per_split, seq_len);

  for (int n = blk_start; n < blk_end; n += BC) {
    const int blk_size = min(BC, blk_end - n);

    // Page mapping once per KV block: kills per-element div/mod and
    // block_table re-reads.
    if (t < BC) {
      const int n_global = n + t;
      const bool ok = (t < blk_size);
      s_blk[t] = ok ? my_block_table[n_global / block_size] : 0;
      s_slot[t] = ok ? (n_global % block_size) : 0;
      if constexpr (IS_INT4) {
        const int64_t physical_block = s_blk[t];
        const int64_t slot = s_slot[t];
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const auto& ds = int4.data_stride[side];
          const auto& ss = int4.scale_stride[side];
          const uint8_t* data =
              side == 0 ? reinterpret_cast<const uint8_t*>(key_cache)
                        : reinterpret_cast<const uint8_t*>(value_cache);
          s_int4_data[side][t] =
              reinterpret_cast<uint64_t>(data + physical_block * ds[0] +
                                         int64_t(h_kv) * ds[1] + slot * ds[2]);
          s_int4_scales[side][t] = reinterpret_cast<uint64_t>(
              int4.scales[side] + physical_block * ss[0] +
              int64_t(h_kv) * ss[1] + slot * ss[2]);
        }
      }
    }
    __syncthreads();

    const bool kv_vec_ok = (sizeof(KV_T) == 2) && (!IS_FP8) && (!IS_INT8) &&
                           (!IS_INT4) && stride_kc4 == 1 && stride_vc3 == 1 &&
                           x_dim == 8 && ((block_size & 7) == 0);
    if constexpr (IS_INT4) {
      if (int4.vector8) {
        for (int i = t; i < BC * (HEAD_DIM_PAGED_128 / 8); i += 128) {
          const int n_local = i / (HEAD_DIM_PAGED_128 / 8);
          const int d = (i % (HEAD_DIM_PAGED_128 / 8)) * 8;
          if (n_local < blk_size) {
            const uint4 k_eight = int4_eight_from_rows(
                reinterpret_cast<const uint8_t*>(s_int4_data[0][n_local]),
                reinterpret_cast<const uint8_t*>(s_int4_scales[0][n_local]),
                int4.scale_stride[0][3], d);
            const uint4 v_eight = int4_eight_from_rows(
                reinterpret_cast<const uint8_t*>(s_int4_data[1][n_local]),
                reinterpret_cast<const uint8_t*>(s_int4_scales[1][n_local]),
                int4.scale_stride[1][3], d);
            *reinterpret_cast<uint4*>(sK + n_local * DSK + d) = k_eight;
            *reinterpret_cast<uint4*>(sV + n_local * DSK + d) = v_eight;
          }
        }
      } else {
        for (int i = t; i < BC * (HEAD_DIM_PAGED_128 / 2); i += 128) {
          const int n_local = i / (HEAD_DIM_PAGED_128 / 2);
          const int d = (i % (HEAD_DIM_PAGED_128 / 2)) * 2;
          if (n_local < blk_size) {
            const half2 k_pair = int4_pair_from_rows(
                reinterpret_cast<const uint8_t*>(s_int4_data[0][n_local]),
                reinterpret_cast<const uint8_t*>(s_int4_scales[0][n_local]),
                int4.data_stride[0][3], int4.scale_stride[0][3], d);
            const half2 v_pair = int4_pair_from_rows(
                reinterpret_cast<const uint8_t*>(s_int4_data[1][n_local]),
                reinterpret_cast<const uint8_t*>(s_int4_scales[1][n_local]),
                int4.data_stride[1][3], int4.scale_stride[1][3], d);
            *reinterpret_cast<half2*>(sK + n_local * DSK + d) = k_pair;
            *reinterpret_cast<half2*>(sV + n_local * DSK + d) = v_pair;
          }
        }
      }
    } else if (kv_vec_ok) {
      // K is x-packed: 8 consecutive d contiguous per (slot, d_sub).
      constexpr int NX = HEAD_DIM_PAGED_128 / 8;
      for (int i = t; i < BC * NX; i += 128) {
        const int n_local = i % BC;
        const int d_sub = i / BC;
        if (n_local < blk_size) {
          const half* kp = reinterpret_cast<const half*>(key_cache) +
                           s_blk[n_local] * stride_kc0 + h_kv * stride_kc1 +
                           d_sub * stride_kc2 + s_slot[n_local] * stride_kc3;
          *reinterpret_cast<uint4*>(&sK[n_local * DSK + d_sub * 8]) =
              *reinterpret_cast<const uint4*>(kp);
        }
      }
      // V is slot-innermost: 8 consecutive slots contiguous per d.
      constexpr int NSG = BC / 8;
      for (int i = t; i < HEAD_DIM_PAGED_128 * NSG; i += 128) {
        const int sg = i % NSG;
        const int d = i / NSG;
        const int n_local = sg * 8;
        if (n_local < blk_size) {
          const half* vp = reinterpret_cast<const half*>(value_cache) +
                           s_blk[n_local] * stride_vc0 + h_kv * stride_vc1 +
                           (d / 8) * stride_vc2 + (d % 8) * stride_vc4 +
                           s_slot[n_local] * stride_vc3;
          if ((s_slot[n_local] & 7) == 0) {
            const uint4 v4 = *reinterpret_cast<const uint4*>(vp);
            const half* vv = reinterpret_cast<const half*>(&v4);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              sV[(n_local + j) * DSK + d] = vv[j];
            }
          } else {
// Misaligned groups can straddle a block boundary.
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int nl = n_local + j;
              if (nl < blk_size) {
                sV[nl * DSK + d] =
                    *(reinterpret_cast<const half*>(value_cache) +
                      s_blk[nl] * stride_vc0 + h_kv * stride_vc1 +
                      (d / 8) * stride_vc2 + (d % 8) * stride_vc4 +
                      s_slot[nl] * stride_vc3);
              }
            }
          }
        }
      }
    } else {
      for (int i = t; i < BC * HEAD_DIM_PAGED_128; i += 128) {
        const int n_local = i / HEAD_DIM_PAGED_128;
        const int d = i % HEAD_DIM_PAGED_128;
        if (n_local < blk_size) {
          const int n_global = n + n_local;
          const int d_sub = d / x_dim;
          const int x_idx = d % x_dim;
          const KV_T* k_ptr = key_cache + s_blk[n_local] * stride_kc0 +
                              h_kv * stride_kc1 + d_sub * stride_kc2 +
                              s_slot[n_local] * stride_kc3 + x_idx * stride_kc4;
          const KV_T* v_ptr = value_cache + s_blk[n_local] * stride_vc0 +
                              h_kv * stride_vc1 + d_sub * stride_vc2 +
                              s_slot[n_local] * stride_vc3 + x_idx * stride_vc4;
          if constexpr (IS_INT4) {
            sK[n_local * DSK + d] = int4_load_half(
                reinterpret_cast<const uint8_t*>(key_cache), int4, 0,
                s_blk[n_local], h_kv, s_slot[n_local], d);
            sV[n_local * DSK + d] = int4_load_half(
                reinterpret_cast<const uint8_t*>(value_cache), int4, 1,
                s_blk[n_local], h_kv, s_slot[n_local], d);
          } else if constexpr (IS_INT8) {
            const float k_s = k_scale_per_tok[n_global * H_kv + h_kv];
            const float v_s = v_scale_per_tok[n_global * H_kv + h_kv];
            const float kf = (float)*k_ptr * k_s;
            const float vf = (float)*v_ptr * v_s;
            sK[n_local * DSK + d] = __float2half_rn(kf);
            sV[n_local * DSK + d] = __float2half_rn(vf);
          } else {
            sK[n_local * DSK + d] = fa_kv_load<KV_T, IS_FP8>(k_ptr, k_scale);
            sV[n_local * DSK + d] = fa_kv_load<KV_T, IS_FP8>(v_ptr, v_scale);
          }
        }
      }
    }
    __syncthreads();

    // Compute S[k] = Q . K[k]^T * scale for k in [0, blk_size).
    // For paged decode, q_idx is always at the END of the sequence (the
    // current token). So sliding_window mask is:
    // if (seq_len - 1 - kv_idx) >= sliding_window: mask. I.e. kv_idx < seq_len
    // - sliding_window.
    float s_k = -INFINITY;
    if (t < blk_size) {
      const int kv_idx = n + t;
      const bool in_window =
          (sliding_window <= 0) || (kv_idx >= seq_len - sliding_window);
      if (in_window) {
        float acc = 0.0f;
        const half* sK_row = sK + t * DSK;
#pragma unroll
        for (int d = 0; d < HEAD_DIM_PAGED_128; d += 2) {
          half2 q2 = *reinterpret_cast<const half2*>(&sQ[d]);
          half2 k2 = *reinterpret_cast<const half2*>(&sK_row[d]);
          acc = fdot2(q2, k2, acc);
        }
        s_k = acc * scale;
      }
    }
    if (t < BC) sP[t] = s_k;
    __syncthreads();

    // Online softmax: block reduce max, then exp + accumulate.
    float s_for_max = (t < BC) ? sP[t] : -INFINITY;
    float m_new = block_reduce_max(s_for_max, sRed);
    m_new = fmaxf(m_i, m_new);  // also fold in previous m_i

    // Skip the online-softmax update when the entire block is masked
    // (causal or sliding window). Without this guard, exp(-INFINITY -
    // (-INFINITY)) = exp(NaN) = NaN corrupts sL and propagates to output.
    // m_new is broadcast across the block so this branch is uniform —
    // one predicated instruction, no extra syncs.
    if (m_new > -INFINITY) {
      // PV dot product: o_acc *= exp(m_i - m_new)
      float alpha = expf(m_i - m_new);
      o_acc *= alpha;

      // l_i update
      float p_k = 0.0f;
      if (t < BC) {
        p_k = (t < blk_size) ? expf(sP[t] - m_new) : 0.0f;
        sP[t] = p_k;
      }
      __syncthreads();
      float l_new = alpha * l_i + block_reduce_sum(p_k, sRed);

      // PV accumulation: o_acc += sum_k sP[k] * sV[k, t]
      // Each thread t owns output dim t.
      float pv = 0.0f;
      if (t < HEAD_DIM_PAGED_128) {
        for (int k = 0; k < blk_size; k++) {
          // sV layout: [blk_size][HEAD_DIM]; thread t accumulates V[k][t].
          pv += sP[k] * __half2float(sV[k * DSK + t]);
        }
      }
      o_acc += pv;

      m_i = m_new;
      l_i = l_new;
    }
    __syncthreads();
  }

  // Write partial outputs.
  if (t < HEAD_DIM_PAGED_128) {
    O_partial[((token_idx * H_q + h_q) * kv_splits + split) *
                  HEAD_DIM_PAGED_128 +
              t] = o_acc;
  }
  if (t == 0) {
    M_partial[(token_idx * H_q + h_q) * kv_splits + split] = m_i;
    L_partial[(token_idx * H_q + h_q) * kv_splits + split] = l_i;
  }
}

// HEAD_DIM = 256 specialization of the paged decode kernel for Qwen3.5 /
// GDN hybrid models. Same algorithm as the 128 variant but with 256-element
// query/key/value vectors and 256 threads per block. The IS_INT8 path
// mirrors the 128 variant — fused i8->fp16 dequant in the load loop, no
// smem scale table.
template <typename KV_T, bool IS_FP8, bool IS_INT8 = false,
          bool IS_INT4 = false>
__global__ __launch_bounds__(256)
    __attribute__((amdgpu_waves_per_eu(4, 8))) void fa_decode_paged_splitk_kernel_256(
        const half* __restrict__ Q, const KV_T* __restrict__ key_cache,
        const KV_T* __restrict__ value_cache,
        const int* __restrict__ block_table, const int* __restrict__ seq_lens,
        const int stride_kc0, const int stride_kc1, const int stride_kc2,
        const int stride_kc3, const int stride_kc4, const int stride_vc0,
        const int stride_vc1, const int stride_vc2, const int stride_vc3,
        const int stride_vc4, const int max_blocks, const int block_size,
        const int x_dim, float* __restrict__ O_partial,
        float* __restrict__ M_partial, float* __restrict__ L_partial,
        const int num_tokens, const int H_q, const int H_kv,
        const int kv_splits, const int kv_group_num, const float scale,
        const int sliding_window, const float k_scale, const float v_scale,
        const float* __restrict__ k_scale_per_tok,
        const float* __restrict__ v_scale_per_tok,
        const int* __restrict__ cu_query_lens, const int num_seqs,
        Int4KvArg<IS_INT4> int4 = {}) {
  const int token_idx = blockIdx.x;
  const int h_q = blockIdx.y;
  const int split = blockIdx.z;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (token_idx >= num_tokens || h_q >= H_q || split >= kv_splits) return;

  int seq_len;
  const int seq = fa_decode_token_seq(cu_query_lens, num_seqs, token_idx,
                                      seq_lens, seq_len);
  const int* my_block_table = block_table + seq * max_blocks;
  if (seq_len <= 0) {
    if (t < 256) {
      O_partial[((token_idx * H_q + h_q) * kv_splits + split) * 256 + t] = 0.0f;
    }
    if (t == 0) {
      M_partial[(token_idx * H_q + h_q) * kv_splits + split] = -INFINITY;
      L_partial[(token_idx * H_q + h_q) * kv_splits + split] = 0.0f;
    }
    return;
  }

  // sK/sV rows padded so the vectorized K store (one 16B write per lane
  // across consecutive n_local) does not collapse onto one smem bank quad.
  constexpr int DSK = 256 + 8;
  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sK = sQ + 256;
  half* sV = sK + BC_256 * DSK;
  float* sP = reinterpret_cast<float*>(sV + BC_256 * DSK);
  float* sRed = sP + BC_256;
  __shared__ int s_blk[BC_256];
  __shared__ int s_slot[BC_256];
  __shared__ uint64_t s_int4_data[2][IS_INT4 ? BC_256 : 1];
  __shared__ uint64_t s_int4_scales[2][IS_INT4 ? BC_256 : 1];

  sQ[t] = Q[(token_idx * H_q + h_q) * 256 + t];
  __syncthreads();
  if constexpr (IS_INT4) {
    if (int4.use_rht) {
      vllm::int4_kv::rdna2_rht32_shared(sQ, 256, t, 256);
    }
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float o_acc = 0.0f;

  // Same split layout as the HEAD_DIM = 128 kernel, in BC_256 tiles.
  const int kv_lo = sliding_window > 0
                        ? max(0, seq_len - sliding_window) / BC_256 * BC_256
                        : 0;
  const int tokens_per_split =
      ((seq_len - kv_lo + kv_splits - 1) / kv_splits + BC_256 - 1) / BC_256 *
      BC_256;
  const int blk_start = kv_lo + split * tokens_per_split;
  const int blk_end = min(blk_start + tokens_per_split, seq_len);

  for (int n = blk_start; n < blk_end; n += BC_256) {
    const int blk_size = min(BC_256, blk_end - n);

    // Page mapping once per KV block: kills per-element div/mod and
    // block_table re-reads.
    if (t < BC_256) {
      const int n_global = n + t;
      const bool ok = (t < blk_size);
      s_blk[t] = ok ? my_block_table[n_global / block_size] : 0;
      s_slot[t] = ok ? (n_global % block_size) : 0;
      if constexpr (IS_INT4) {
        const int64_t physical_block = s_blk[t];
        const int64_t slot = s_slot[t];
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const auto& ds = int4.data_stride[side];
          const auto& ss = int4.scale_stride[side];
          const uint8_t* data =
              side == 0 ? reinterpret_cast<const uint8_t*>(key_cache)
                        : reinterpret_cast<const uint8_t*>(value_cache);
          s_int4_data[side][t] =
              reinterpret_cast<uint64_t>(data + physical_block * ds[0] +
                                         int64_t(h_kv) * ds[1] + slot * ds[2]);
          s_int4_scales[side][t] = reinterpret_cast<uint64_t>(
              int4.scales[side] + physical_block * ss[0] +
              int64_t(h_kv) * ss[1] + slot * ss[2]);
        }
      }
    }
    __syncthreads();

    const bool kv_vec_ok = (sizeof(KV_T) == 2) && (!IS_FP8) && (!IS_INT4) &&
                           (!IS_INT8) && stride_kc4 == 1 && stride_vc3 == 1 &&
                           x_dim == 8 && ((block_size & 7) == 0);
    if constexpr (IS_INT4) {
      if (int4.vector8) {
        for (int i = t; i < BC_256 * (256 / 8); i += 256) {
          const int n_local = i / (256 / 8);
          const int d = (i % (256 / 8)) * 8;
          if (n_local < blk_size) {
            const uint4 k_eight = int4_eight_from_rows(
                reinterpret_cast<const uint8_t*>(s_int4_data[0][n_local]),
                reinterpret_cast<const uint8_t*>(s_int4_scales[0][n_local]),
                int4.scale_stride[0][3], d);
            const uint4 v_eight = int4_eight_from_rows(
                reinterpret_cast<const uint8_t*>(s_int4_data[1][n_local]),
                reinterpret_cast<const uint8_t*>(s_int4_scales[1][n_local]),
                int4.scale_stride[1][3], d);
            *reinterpret_cast<uint4*>(sK + n_local * DSK + d) = k_eight;
            *reinterpret_cast<uint4*>(sV + n_local * DSK + d) = v_eight;
          }
        }
      } else {
        for (int i = t; i < BC_256 * (256 / 2); i += 256) {
          const int n_local = i / (256 / 2);
          const int d = (i % (256 / 2)) * 2;
          if (n_local < blk_size) {
            const half2 k_pair = int4_pair_from_rows(
                reinterpret_cast<const uint8_t*>(s_int4_data[0][n_local]),
                reinterpret_cast<const uint8_t*>(s_int4_scales[0][n_local]),
                int4.data_stride[0][3], int4.scale_stride[0][3], d);
            const half2 v_pair = int4_pair_from_rows(
                reinterpret_cast<const uint8_t*>(s_int4_data[1][n_local]),
                reinterpret_cast<const uint8_t*>(s_int4_scales[1][n_local]),
                int4.data_stride[1][3], int4.scale_stride[1][3], d);
            *reinterpret_cast<half2*>(sK + n_local * DSK + d) = k_pair;
            *reinterpret_cast<half2*>(sV + n_local * DSK + d) = v_pair;
          }
        }
      }
    } else if (kv_vec_ok) {
      // K is x-packed: 8 consecutive d contiguous per (slot, d_sub).
      constexpr int NX = 256 / 8;
      for (int i = t; i < BC_256 * NX; i += 256) {
        const int n_local = i % BC_256;
        const int d_sub = i / BC_256;
        if (n_local < blk_size) {
          const half* kp = reinterpret_cast<const half*>(key_cache) +
                           s_blk[n_local] * stride_kc0 + h_kv * stride_kc1 +
                           d_sub * stride_kc2 + s_slot[n_local] * stride_kc3;
          *reinterpret_cast<uint4*>(&sK[n_local * DSK + d_sub * 8]) =
              *reinterpret_cast<const uint4*>(kp);
        }
      }
      // V is slot-innermost: 8 consecutive slots contiguous per d.
      constexpr int NSG = BC_256 / 8;
      for (int i = t; i < 256 * NSG; i += 256) {
        const int sg = i % NSG;
        const int d = i / NSG;
        const int n_local = sg * 8;
        if (n_local < blk_size) {
          const half* vp = reinterpret_cast<const half*>(value_cache) +
                           s_blk[n_local] * stride_vc0 + h_kv * stride_vc1 +
                           (d / 8) * stride_vc2 + (d % 8) * stride_vc4 +
                           s_slot[n_local] * stride_vc3;
          if ((s_slot[n_local] & 7) == 0) {
            const uint4 v4 = *reinterpret_cast<const uint4*>(vp);
            const half* vv = reinterpret_cast<const half*>(&v4);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              sV[(n_local + j) * DSK + d] = vv[j];
            }
          } else {
// Misaligned groups can straddle a block boundary.
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int nl = n_local + j;
              if (nl < blk_size) {
                sV[nl * DSK + d] =
                    *(reinterpret_cast<const half*>(value_cache) +
                      s_blk[nl] * stride_vc0 + h_kv * stride_vc1 +
                      (d / 8) * stride_vc2 + (d % 8) * stride_vc4 +
                      s_slot[nl] * stride_vc3);
              }
            }
          }
        }
      }
    } else {
      for (int i = t; i < BC_256 * 256; i += 256) {
        const int n_local = i / 256;
        const int d = i % 256;
        if (n_local < blk_size) {
          const int n_global = n + n_local;
          const int d_sub = d / x_dim;
          const int x_idx = d % x_dim;
          const KV_T* k_ptr = key_cache + s_blk[n_local] * stride_kc0 +
                              h_kv * stride_kc1 + d_sub * stride_kc2 +
                              s_slot[n_local] * stride_kc3 + x_idx * stride_kc4;
          const KV_T* v_ptr = value_cache + s_blk[n_local] * stride_vc0 +
                              h_kv * stride_vc1 + d_sub * stride_vc2 +
                              s_slot[n_local] * stride_vc3 + x_idx * stride_vc4;
          if constexpr (IS_INT4) {
            sK[n_local * DSK + d] = int4_load_half(
                reinterpret_cast<const uint8_t*>(key_cache), int4, 0,
                s_blk[n_local], h_kv, s_slot[n_local], d);
            sV[n_local * DSK + d] = int4_load_half(
                reinterpret_cast<const uint8_t*>(value_cache), int4, 1,
                s_blk[n_local], h_kv, s_slot[n_local], d);
          } else if constexpr (IS_INT8) {
            const float k_s = k_scale_per_tok[n_global * H_kv + h_kv];
            const float v_s = v_scale_per_tok[n_global * H_kv + h_kv];
            const float kf = (float)*k_ptr * k_s;
            const float vf = (float)*v_ptr * v_s;
            sK[n_local * DSK + d] = __float2half_rn(kf);
            sV[n_local * DSK + d] = __float2half_rn(vf);
          } else {
            sK[n_local * DSK + d] = fa_kv_load<KV_T, IS_FP8>(k_ptr, k_scale);
            sV[n_local * DSK + d] = fa_kv_load<KV_T, IS_FP8>(v_ptr, v_scale);
          }
        }
      }
    }
    __syncthreads();

    // Compute S[k] = Q . K[k]^T * scale for k in [0, blk_size).
    // For paged decode, q_idx is at the END of the sequence.
    // Sliding window mask: kv_idx >= seq_len - sliding_window.
    float s_k = -INFINITY;
    if (t < blk_size) {
      const int kv_idx = n + t;
      const bool in_window =
          (sliding_window <= 0) || (kv_idx >= seq_len - sliding_window);
      if (in_window) {
        float acc = 0.0f;
        const half* sK_row = sK + t * DSK;
#pragma unroll
        for (int d = 0; d < 256; d += 2) {
          half2 q2 = *reinterpret_cast<const half2*>(&sQ[d]);
          half2 k2 = *reinterpret_cast<const half2*>(&sK_row[d]);
          acc = fdot2(q2, k2, acc);
        }
        s_k = acc * scale;
      }
    }

    float s_for_max = (t < blk_size) ? s_k : -INFINITY;
    float m_new = block_reduce_max(s_for_max, sRed);
    m_new = fmaxf(m_i, m_new);

    // Skip the online-softmax update when the entire block is masked
    // (causal or sliding window). exp(-INFINITY - (-INFINITY)) = exp(NaN)
    // would otherwise corrupt sL and propagate to output. Uniform branch.
    if (m_new > -INFINITY) {
      float exp_diff = expf(m_i - m_new);

      float p_k = (t < blk_size) ? expf(s_k - m_new) : 0.0f;
      if (t < BC_256) sP[t] = p_k;
      __syncthreads();

      float sum_p = block_reduce_sum(p_k, sRed);
      float l_new = exp_diff * l_i + sum_p;

      if (t < 256) {
        float pv = 0.0f;
        for (int k = 0; k < blk_size; k++) {
          pv += sP[k] * __half2float(sV[k * DSK + t]);
        }
        o_acc = exp_diff * o_acc + pv;
      }

      m_i = m_new;
      l_i = l_new;
    }
    __syncthreads();
  }

  if (t < 256) {
    O_partial[((token_idx * H_q + h_q) * kv_splits + split) * 256 + t] = o_acc;
  }
  if (t == 0) {
    M_partial[(token_idx * H_q + h_q) * kv_splits + split] = m_i;
    L_partial[(token_idx * H_q + h_q) * kv_splits + split] = l_i;
  }
}

// =====================================================================
// DECODE STAGE 1b: GQA-aware split-K kernel, head_dim = 256, fp16
// =====================================================================
// One CTA per (token, kv-head, split) handles the whole GQA group
// (G = H_q/H_kv query heads) so each KV tile is loaded once per group
// instead of once per query head: cuts DRAM KV traffic by G when L2
// does not catch the per-head reuse. 256 threads = 8 waves; wave w
// computes the S row for head g=w (32 k-lanes), the PV phase has every
// thread own one output column for all G heads.
//
// Fast-path preconditions (checked host-side; otherwise the per-head
// kernel runs): fp16, x_dim == 8, block_size % 8 == 0, K x-packed
// (stride_kc4 == 1), V slot-innermost (stride_vc3 == 1).
//
#define GQA_MAX_G 8
#define GQA_BC 32
#define GQA_DSK (256 + 8)

__global__ __launch_bounds__(256) void fa_decode_paged_splitk_gqa_kernel_256(
    const half* __restrict__ Q, const half* __restrict__ key_cache,
    const half* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ seq_lens, const int stride_kc0,
    const int stride_kc1, const int stride_kc2, const int stride_kc3,
    const int stride_vc0, const int stride_vc1, const int stride_vc2,
    const int stride_vc3, const int stride_vc4, const int max_blocks,
    const int block_size, float* __restrict__ O_partial,
    float* __restrict__ M_partial, float* __restrict__ L_partial,
    const int num_tokens, const int H_q, const int H_kv, const int kv_splits,
    const float scale, const int sliding_window,
    const int* __restrict__ cu_query_lens, const int num_seqs) {
  const int token_idx = blockIdx.x;
  const int h_kv = blockIdx.y;
  const int split = blockIdx.z;
  const int t = threadIdx.x;
  const int G = H_q / H_kv;
  if (token_idx >= num_tokens || h_kv >= H_kv || split >= kv_splits) return;
  int seq_len;
  const int seq = fa_decode_token_seq(cu_query_lens, num_seqs, token_idx,
                                      seq_lens, seq_len);
  if (seq_len <= 0) {
    if (t < 256) {
      for (int g = 0; g < G; ++g) {
        const int h_q = h_kv * G + g;
        O_partial[(((int64_t)token_idx * H_q + h_q) * kv_splits + split) * 256 +
                  t] = 0.0f;
      }
    }
    if (t == 0) {
      for (int g = 0; g < G; ++g) {
        const int h_q = h_kv * G + g;
        M_partial[(token_idx * H_q + h_q) * kv_splits + split] = -INFINITY;
        L_partial[(token_idx * H_q + h_q) * kv_splits + split] = 0.0f;
      }
    }
    return;
  }

  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);                 // [G][256]
  half* sK = sQ + GQA_MAX_G * 256;                              // [BC][DSK]
  half* sV = sK + GQA_BC * GQA_DSK;                             // [BC][DSK]
  float* sP = reinterpret_cast<float*>(sV + GQA_BC * GQA_DSK);  // [G][BC]
  float* sMnew = sP + GQA_MAX_G * GQA_BC;                       // [G]
  float* sLnew = sMnew + GQA_MAX_G;                             // [G]
  __shared__ int s_blk[GQA_BC];
  __shared__ int s_slot[GQA_BC];

  if (t < 256) {
    for (int g = 0; g < G; ++g) {
      sQ[g * 256 + t] = Q[((int64_t)token_idx * H_q + h_kv * G + g) * 256 + t];
    }
  }
  __syncthreads();

  const int* my_bt = block_table + (int64_t)seq * max_blocks;
  float m_i[GQA_MAX_G], l_i[GQA_MAX_G], o_acc[GQA_MAX_G];
#pragma unroll
  for (int g = 0; g < GQA_MAX_G; ++g) {
    m_i[g] = -INFINITY;
    l_i[g] = 0.0f;
    o_acc[g] = 0.0f;
  }

  // Same split layout as fa_decode_paged_splitk_kernel_256.
  const int kv_lo = sliding_window > 0
                        ? max(0, seq_len - sliding_window) / GQA_BC * GQA_BC
                        : 0;
  const int tokens_per_split =
      ((seq_len - kv_lo + kv_splits - 1) / kv_splits + GQA_BC - 1) / GQA_BC *
      GQA_BC;
  const int tok_start = kv_lo + split * tokens_per_split;
  const int tok_end = min(tok_start + tokens_per_split, seq_len);
  constexpr int NX = 256 / 8;
  constexpr int NSG = GQA_BC / 8;

  for (int n = tok_start; n < tok_end; n += GQA_BC) {
    const int blk_size = min(GQA_BC, tok_end - n);
    if (t < GQA_BC) {
      const int n_global = n + t;
      const bool ok = (t < blk_size);
      s_blk[t] = ok ? my_bt[n_global / block_size] : 0;
      s_slot[t] = ok ? (n_global % block_size) : 0;
    }
    __syncthreads();

    // K: x-packed rows (8 contiguous d per (slot, d_sub)).
    for (int i = t; i < GQA_BC * NX; i += 256) {
      const int n_local = i % GQA_BC;
      const int d_sub = i / GQA_BC;
      if (n_local < blk_size) {
        const half* kp = key_cache + (int64_t)s_blk[n_local] * stride_kc0 +
                         h_kv * stride_kc1 + d_sub * stride_kc2 +
                         s_slot[n_local] * stride_kc3;
        *reinterpret_cast<uint4*>(&sK[n_local * GQA_DSK + d_sub * 8]) =
            *reinterpret_cast<const uint4*>(kp);
      }
    }
    // V: slot-innermost (8 contiguous slots per d).
    for (int i = t; i < 256 * NSG; i += 256) {
      const int sg = i % NSG;
      const int d = i / NSG;
      const int n_local = sg * 8;
      if (n_local < blk_size) {
        const half* vp = value_cache + (int64_t)s_blk[n_local] * stride_vc0 +
                         h_kv * stride_vc1 + (d / 8) * stride_vc2 +
                         (d % 8) * stride_vc4 + s_slot[n_local] * stride_vc3;
        if ((s_slot[n_local] & 7) == 0) {
          const uint4 v4 = *reinterpret_cast<const uint4*>(vp);
          const half* vv = reinterpret_cast<const half*>(&v4);
#pragma unroll
          for (int j = 0; j < 8; ++j) sV[(n_local + j) * GQA_DSK + d] = vv[j];
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int nl = n_local + j;
            if (nl < blk_size) {
              sV[nl * GQA_DSK + d] =
                  *(value_cache + (int64_t)s_blk[nl] * stride_vc0 +
                    h_kv * stride_vc1 + (d / 8) * stride_vc2 +
                    (d % 8) * stride_vc4 + s_slot[nl] * stride_vc3);
            }
          }
        }
      }
    }
    __syncthreads();

    // S phase: wave w computes head g=w for its 32 k-lanes.
    // Idle waves (g >= G) still participate in the warp shuffle so the
    // DPP is well-defined; they do not write sP/sMnew.
    const int wlane = t & 31;
    const int g = t >> 5;
    float s_k = -INFINITY;
    if (g < G && wlane < blk_size) {
      const int kv_idx = n + wlane;
      const bool in_window =
          (sliding_window <= 0) || (kv_idx >= seq_len - sliding_window);
      if (in_window) {
        float acc = 0.0f;
        const half* sK_row = sK + wlane * GQA_DSK;
        const half* sQ_row = sQ + g * 256;
#pragma unroll
        for (int d = 0; d < 256; d += 2) {
          half2 q2 = *reinterpret_cast<const half2*>(&sQ_row[d]);
          half2 k2 = *reinterpret_cast<const half2*>(&sK_row[d]);
          acc = fdot2(q2, k2, acc);
        }
        s_k = acc * scale;
      }
    }
    float mx = s_k;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off));
    const float m_new_g = (g < G) ? fmaxf(m_i[g], mx) : -INFINITY;
    const float p_k = (g < G && wlane < blk_size && s_k > -INFINITY)
                          ? expf(s_k - m_new_g)
                          : 0.0f;
    float sm = p_k;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor(sm, off);
    if (wlane == 0 && g < G) {
      sMnew[g] = m_new_g;
      sLnew[g] = sm;
    }
    if (g < G) sP[g * GQA_BC + wlane] = p_k;
    __syncthreads();

    // PV phase: thread t owns output column t for all G heads.
    // Unroll over GQA_MAX_G so o_acc/m_i/l_i stay in registers (dynamic
    // G as a loop bound spills to scratch on gfx1030 and races sP).
    // Skip the online-softmax update when the tile is all-masked:
    // exp(-inf - -inf) is NaN and poisons L_partial (same guard as the
    // per-head kernel).
    if (t < 256) {
#pragma unroll
      for (int gg = 0; gg < GQA_MAX_G; ++gg) {
        if (gg < G) {
          const float m_new = sMnew[gg];
          if (m_new > -INFINITY) {
            const float en = expf(m_i[gg] - m_new);
            float pv = 0.0f;
            for (int k = 0; k < blk_size; ++k)
              pv += sP[gg * GQA_BC + k] * __half2float(sV[k * GQA_DSK + t]);
            o_acc[gg] = en * o_acc[gg] + pv;
            l_i[gg] = en * l_i[gg] + sLnew[gg];
            m_i[gg] = m_new;
          }
        }
      }
    }
    __syncthreads();
  }

  if (t < 256) {
    for (int g = 0; g < G; ++g) {
      const int h_q = h_kv * G + g;
      O_partial[(((int64_t)token_idx * H_q + h_q) * kv_splits + split) * 256 +
                t] = o_acc[g];
    }
  }
  if (t == 0) {
    for (int g = 0; g < G; ++g) {
      const int h_q = h_kv * G + g;
      M_partial[((int64_t)token_idx * H_q + h_q) * kv_splits + split] = m_i[g];
      L_partial[((int64_t)token_idx * H_q + h_q) * kv_splits + split] = l_i[g];
    }
  }
}

// =====================================================================
// DECODE STAGE 2: combine partials across splits
// =====================================================================

__global__ void fa_decode_combine_kernel(const float* __restrict__ O_partial,
                                         const float* __restrict__ M_partial,
                                         const float* __restrict__ L_partial,
                                         half* __restrict__ O, const int B,
                                         const int H_q, const int kv_splits,
                                         const int D) {
  const int b = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  if (b >= B || h_q >= H_q) return;

  extern __shared__ unsigned char smem_raw[];
  float* sM = reinterpret_cast<float*>(smem_raw);
  float* sL = sM + kv_splits;
  float* sWg = sL + kv_splits;

  if (t < kv_splits) {
    sM[t] = M_partial[(b * H_q + h_q) * kv_splits + t];
    sL[t] = L_partial[(b * H_q + h_q) * kv_splits + t];
  }
  __syncthreads();

  float m_global = -INFINITY;
  if (t == 0) {
    for (int s = 0; s < kv_splits; ++s) {
      m_global = fmaxf(m_global, sM[s]);
    }
    float den = 0.0f;
    for (int s = 0; s < kv_splits; ++s) {
      // Empty splits carry m = -inf. When every split is empty (seq_len 0,
      // e.g. CUDA-graph padding rows) expf(-inf - -inf) would be NaN.
      float w = sM[s] == -INFINITY ? 0.0f : expf(sM[s] - m_global);
      sWg[s] = w;
      den += w * sL[s];
    }
    sWg[kv_splits] = den;
  }
  __syncthreads();

  if (t < D) {
    float num = 0.0f;
    for (int s = 0; s < kv_splits; ++s) {
      num += sWg[s] * O_partial[((b * H_q + h_q) * kv_splits + s) * D + t];
    }
    float den = sWg[kv_splits];
    O[(b * H_q + h_q) * D + t] = __float2half_rn(den > 0.0f ? num / den : 0.0f);
  }
}

// =====================================================================
// PREFILL (PAGED, VARLEN): multiple sequences per launch
// =====================================================================
//
// Grid: (max_q_blocks, H_q, num_seqs). CTA (q_block, h_q, seq) handles
// BR_PREFILL consecutive query rows of one sequence. The queries are the
// last seq_query_len positions of the sequence (chunked prefill / prefix
// cache), so row br sits at position
//   (seq_len - seq_query_len) + q_block * BR_PREFILL + br.
// K/V tiles stream from the paged cache through the sequence's block_table;
// tiles no row of the CTA can see are skipped (fa_clip_kv_walk).
// =====================================================================

template <typename KV_T, bool IS_FP8, bool IS_INT4 = false>
__global__ __launch_bounds__(128, 1) void fa_prefill_paged_varlen_kernel_128(
    const half* __restrict__ Q, const KV_T* __restrict__ key_cache,
    const KV_T* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ cu_query_lens, const int* __restrict__ seq_lens,
    const int stride_kc0, const int stride_kc1, const int stride_kc2,
    const int stride_kc3, const int stride_kc4, const int stride_vc0,
    const int stride_vc1, const int stride_vc2, const int stride_vc3,
    const int stride_vc4, const int max_blocks, const int block_size,
    const int x_dim, const int num_seqs, half* __restrict__ O, const int H_q,
    const int H_kv, const int kv_group_num, const float scale, const int causal,
    const int sliding_window, const float k_scale, const float v_scale,
    Int4KvArg<IS_INT4> int4 = {}) {
  // Grid: (max_q_blocks_per_seq, H_q, num_seqs). Each CTA handles one
  // sequence's query block — blockIdx.z = seq_idx, blockIdx.x = q_block
  // within that sequence. This guarantees every token is covered by
  // exactly one CTA (no boundary gaps when q_block spans two sequences).
  const int seq_idx = blockIdx.z;
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (seq_idx >= num_seqs || h_q >= H_q) return;

  const int q_start_in_seq = q_block * BR_PREFILL;
  const int seq_query_len = cu_query_lens[seq_idx + 1] - cu_query_lens[seq_idx];
  if (q_start_in_seq >= seq_query_len) return;
  const int q_start_global = cu_query_lens[seq_idx] + q_start_in_seq;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR_PREFILL, seq_query_len - q_start_in_seq);

  // block_table is [num_seqs, max_blocks] — slice to this sequence.
  const int* seq_block_table = block_table + seq_idx * max_blocks;

  // O and Q have shape [N_q, H_q, D]. Stride: token dim = H_q*D, head dim = D.
  const int stride_qo_tok = H_q * 128;
  const int stride_qo_h = 128;

  if (seq_len <= 0) {
    for (int idx = t; idx < BR_PREFILL * 128; idx += THREADS_PREFILL) {
      const int br = idx / 128;
      const int d = idx % 128;
      if (br < br_size) {
        O[(q_start_global + br) * stride_qo_tok + h_q * stride_qo_h + d] =
            __float2half(0.0f);
      }
    }
    return;
  }

  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sK = sQ + BR_PREFILL * 128;
  half* sV = sK + BC * 128;
  float* sP = reinterpret_cast<float*>(sV + BC * 128);
  float* sM = sP + BC * BR_PREFILL;
  float* sL = sM + BR_PREFILL;
  float* sO = sL + BR_PREFILL;

  // Load Q[Br x D] into shared memory.
  {
    const half* Q_row =
        Q + (q_start_global * stride_qo_tok + h_q * stride_qo_h);
    for (int i = t; i < BR_PREFILL * 128; i += THREADS_PREFILL) {
      const int br = i / 128;
      const int d = i % 128;
      sQ[i] =
          (br < br_size) ? Q_row[br * stride_qo_tok + d] : __float2half(0.0f);
    }
  }
  __syncthreads();

  if (t < BR_PREFILL) {
    sM[t] = -INFINITY;
    sL[t] = 0.0f;
  }
  for (int i = t; i < BR_PREFILL * 128; i += THREADS_PREFILL) {
    sO[i] = 0.0f;
  }
  __syncthreads();

  // Stream over the KV tiles this q block can see.
  const int q_first = (seq_len - seq_query_len) + q_start_in_seq;
  int kv_lo = 0, kv_hi = seq_len;
  fa_clip_kv_walk(kv_lo, kv_hi, q_first, br_size, causal, sliding_window, BC);
  for (int n = kv_lo; n < kv_hi; n += BC) {
    const int blk_size = min(BC, kv_hi - n);

    // Cooperative load sK[BC][D] and sV[BC][D] from paged cache.
    // STORAGE: write at swizzled offset to match the QK^T / PV reads below.
    for (int i = t; i < BC * 128; i += THREADS_PREFILL) {
      const int n_local = i / 128;
      const int d = i % 128;
      if (n_local < blk_size) {
        const int n_global = n + n_local;
        const int block_idx = seq_block_table[n_global / block_size];
        const int slot = n_global % block_size;
        const int d_sub = d / x_dim;
        const int x_idx = d % x_dim;
        const KV_T* k_ptr = key_cache + block_idx * stride_kc0 +
                            h_kv * stride_kc1 + d_sub * stride_kc2 +
                            slot * stride_kc3 + x_idx * stride_kc4;
        const KV_T* v_ptr = value_cache + block_idx * stride_vc0 +
                            h_kv * stride_vc1 + d_sub * stride_vc2 +
                            slot * stride_vc3 + x_idx * stride_vc4;
        const int d_swz = fa_swz_d(d, n_local);
        if constexpr (IS_INT4) {
          sK[n_local * 128 + d_swz] =
              int4_load_half(reinterpret_cast<const uint8_t*>(key_cache), int4,
                             0, block_idx, h_kv, slot, d);
          sV[n_local * 128 + d_swz] =
              int4_load_half(reinterpret_cast<const uint8_t*>(value_cache),
                             int4, 1, block_idx, h_kv, slot, d);
        } else {
          sK[n_local * 128 + d_swz] = fa_kv_load<KV_T, IS_FP8>(k_ptr, k_scale);
          sV[n_local * 128 + d_swz] = fa_kv_load<KV_T, IS_FP8>(v_ptr, v_scale);
        }
      }
    }
    __syncthreads();

    // Compute sP[br, k] = sum_d sQ[br, d] * sK[k, d] * scale.
    for (int idx = t; idx < BR_PREFILL * BC; idx += THREADS_PREFILL) {
      const int br = idx / BC;
      const int k = idx % BC;
      float acc = 0.0f;
      if (br < br_size && k < blk_size) {
        if (!fa_masked(q_first + br, n + k, causal, sliding_window)) {
          const half* sQ_row = sQ + br * 128;
          const half* sK_row = sK + k * 128;
#pragma unroll
          for (int d = 0; d < 128; d += 2) {
            // Read sK at the SAME swizzled offset it was stored at.
            half2 q2 = *reinterpret_cast<const half2*>(&sQ_row[d]);
            half2 k2 = *reinterpret_cast<const half2*>(&sK_row[fa_swz_d(d, k)]);
            acc = fdot2(q2, k2, acc);
          }
          sP[br * BC + k] = acc * scale;
        } else {
          sP[br * BC + k] = -INFINITY;
        }
      } else {
        sP[br * BC + k] = 0.0f;
      }
    }
    __syncthreads();

    // Online softmax update.
    if (t < BR_PREFILL && t < br_size) {
      float row_max = -INFINITY;
      for (int k = 0; k < blk_size; ++k) {
        row_max = fmaxf(row_max, sP[t * BC + k]);
      }
      // Skip update if all positions in this block are masked (causal or
      // sliding window). Without this guard, exp(-INFINITY - (-INFINITY)) =
      // exp(NaN) = NaN, which corrupts sL and propagates to output.
      if (row_max > -INFINITY) {
        float new_m = fmaxf(sM[t], row_max);
        float exp_diff = expf(sM[t] - new_m);

        float sum_p = 0.0f;
        for (int k = 0; k < blk_size; ++k) {
          sum_p += expf(sP[t * BC + k] - new_m);
        }
        sL[t] = exp_diff * sL[t] + sum_p;

        for (int d = 0; d < 128; ++d) {
          sO[t * 128 + d] *= exp_diff;
        }
        sM[t] = new_m;

        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC + k] = expf(sP[t * BC + k] - new_m);
        }
      } else {
        // All-masked block: zero sP so PV loop contributes nothing.
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC + k] = 0.0f;
        }
      }
    }
    __syncthreads();

    // PV dot product. Scalar half V reads at swizzled offset to match the
    // K/V storage layout and avoid bank conflicts when lanes read different
    // rows (k) at the same column (d).
    for (int idx = t; idx < BR_PREFILL * 128; idx += THREADS_PREFILL) {
      const int br = idx / 128;
      const int d = idx % 128;
      if (br < br_size) {
        float pv = 0.0f;
#pragma unroll
        for (int k = 0; k < BC; ++k) {
          if (k < blk_size) {
            float p_val = sP[br * BC + k];
            float v_val = __half2float(sV[k * 128 + fa_swz_d(d, k)]);
            pv = fmaf(p_val, v_val, pv);
          }
        }
        sO[br * 128 + d] += pv;
      }
    }
    __syncthreads();
  }

  // Write output.
  for (int idx = t; idx < BR_PREFILL * 128; idx += THREADS_PREFILL) {
    const int br = idx / 128;
    const int d = idx % 128;
    if (br < br_size) {
      const float inv_l = 1.0f / sL[br];
      half* O_row =
          O + (q_start_global + br) * stride_qo_tok + h_q * stride_qo_h;
      float final_val = sO[br * 128 + d] * inv_l;
      O_row[d] = __float2half_rn(final_val);
    }
  }
}

// Sub-4096 optimized variant: BR_PREFILL=32, THREADS_PREFILL=256.
// Larger BR (32 vs 16) processes more query tokens per CTA, reducing
// grid overhead. More threads (256 vs 128) improve warp utilization
// for the larger BR. Shared memory usage: ~48 KB (fits 64 KB limit).
// Trade-off: fewer CTAs (1024/32=32 q_blocks for N=1024, so
// 32*H_q=32*16=512 CTAs total for H_q=16). Triton autotunes this
// shape and finds similar configs, so this variant is designed to
// match or beat Triton at N<4096 where the default BR=16 kernel
// underutilizes the 72 CUs of V620.
__global__
__launch_bounds__(256, 1) void fa_prefill_paged_varlen_kernel_128_short(
    const half* __restrict__ Q, const half* __restrict__ key_cache,
    const half* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ cu_query_lens, const int* __restrict__ seq_lens,
    const int stride_kc0, const int stride_kc1, const int stride_kc2,
    const int stride_kc3, const int stride_kc4, const int stride_vc0,
    const int stride_vc1, const int stride_vc2, const int stride_vc3,
    const int stride_vc4, const int max_blocks, const int block_size,
    const int x_dim, const int num_seqs, half* __restrict__ O, const int H_q,
    const int H_kv, const int kv_group_num, const float scale, const int causal,
    const int sliding_window) {
  constexpr int BR_PREFILL = 32;
  constexpr int THREADS_PREFILL = 256;
  constexpr int BC = 32;
  constexpr int HEAD_DIM = 128;

  const int seq_idx = blockIdx.z;
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (seq_idx >= num_seqs || h_q >= H_q) return;

  const int q_start_in_seq = q_block * BR_PREFILL;
  const int seq_query_len = cu_query_lens[seq_idx + 1] - cu_query_lens[seq_idx];
  if (q_start_in_seq >= seq_query_len) return;
  const int q_start_global = cu_query_lens[seq_idx] + q_start_in_seq;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR_PREFILL, seq_query_len - q_start_in_seq);

  const int* seq_block_table = block_table + seq_idx * max_blocks;

  const int stride_qo_tok = H_q * HEAD_DIM;
  const int stride_qo_h = HEAD_DIM;

  if (seq_len <= 0) {
    for (int idx = t; idx < BR_PREFILL * HEAD_DIM; idx += THREADS_PREFILL) {
      const int br = idx / HEAD_DIM;
      const int d = idx % HEAD_DIM;
      if (br < br_size) {
        O[(q_start_global + br) * stride_qo_tok + h_q * stride_qo_h + d] =
            __float2half(0.0f);
      }
    }
    return;
  }

  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sK = sQ + BR_PREFILL * HEAD_DIM;
  half* sV = sK + BC * HEAD_DIM;
  float* sP = reinterpret_cast<float*>(sV + BC * HEAD_DIM);
  float* sM = sP + BC * BR_PREFILL;
  float* sL = sM + BR_PREFILL;
  float* sO = sL + BR_PREFILL;

  // Load Q[Br x D] into shared memory. Vectorized half2 loads.
  {
    const half* Q_row =
        Q + (q_start_global * stride_qo_tok + h_q * stride_qo_h);
    const int N_HALVES = BR_PREFILL * HEAD_DIM;
    for (int i = t; i < N_HALVES / 2; i += THREADS_PREFILL) {
      const int br = (i * 2) / HEAD_DIM;
      const int d = (i * 2) % HEAD_DIM;
      half2 q2;
      if (br < br_size) {
        q2 = *reinterpret_cast<const half2*>(Q_row + br * stride_qo_tok + d);
      } else {
        q2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
      }
      *reinterpret_cast<half2*>(sQ + i * 2) = q2;
    }
  }
  __syncthreads();

  if (t < BR_PREFILL) {
    sM[t] = -INFINITY;
    sL[t] = 0.0f;
  }
  // Initialize sO (vectorized).
  for (int i = t; i < BR_PREFILL * HEAD_DIM / 2; i += THREADS_PREFILL) {
    *reinterpret_cast<float2*>(sO + i * 2) = make_float2(0.0f, 0.0f);
  }
  __syncthreads();

  // Stream over the KV tiles this q block can see.
  const int q_first = (seq_len - seq_query_len) + q_start_in_seq;
  int kv_lo = 0, kv_hi = seq_len;
  fa_clip_kv_walk(kv_lo, kv_hi, q_first, br_size, causal, sliding_window, BC);
  for (int n = kv_lo; n < kv_hi; n += BC) {
    const int blk_size = min(BC, kv_hi - n);

    // Vectorized half2 K/V loads. Two consecutive d values share the same
    // d_sub when x_dim >= 2, so we can load 4 contiguous bytes per thread.
    // x_dim stride_kc4 = 1 (packed), so d and d+1 are adjacent in memory.
    // STORAGE: write to sK[n_local * HEAD_DIM + fa_swz_d(d, n_local)] so the
    // swizzled index puts each thread's half2 on a different bank.
    for (int i = t; i < (BC * HEAD_DIM) / 2; i += THREADS_PREFILL) {
      const int n_local = (i * 2) / HEAD_DIM;
      const int d = (i * 2) % HEAD_DIM;
      if (n_local < blk_size) {
        const int n_global = n + n_local;
        const int block_idx = seq_block_table[n_global / block_size];
        const int slot = n_global % block_size;
        const int d_sub = d / x_dim;
        const int x_idx = d % x_dim;
        const half* k_ptr = key_cache + block_idx * stride_kc0 +
                            h_kv * stride_kc1 + d_sub * stride_kc2 +
                            slot * stride_kc3 + x_idx * stride_kc4;
        const half* v_ptr = value_cache + block_idx * stride_vc0 +
                            h_kv * stride_vc1 + d_sub * stride_vc2 +
                            slot * stride_vc3 + x_idx * stride_vc4;
        const int d_swz = fa_swz_d(d, n_local);
        *reinterpret_cast<half2*>(sK + n_local * HEAD_DIM + d_swz) =
            *reinterpret_cast<const half2*>(k_ptr);
        // V is stored unpacked (slot-innermost), so consecutive d are NOT
        // contiguous (stride_vc4 = block_size). Scalar loads.
        sV[n_local * HEAD_DIM + d_swz] = *v_ptr;
        sV[n_local * HEAD_DIM + d_swz + 1] = *(v_ptr + stride_vc4);
      }
    }
    __syncthreads();

    // Compute sP[br, k] = sum_d sQ[br, d] * sK[k, d] * scale.
    for (int idx = t; idx < BR_PREFILL * BC; idx += THREADS_PREFILL) {
      const int br = idx / BC;
      const int k = idx % BC;
      float acc = 0.0f;
      if (br < br_size && k < blk_size) {
        if (!fa_masked(q_first + br, n + k, causal, sliding_window)) {
          const half* sQ_row = sQ + br * HEAD_DIM;
          const half* sK_row = sK + k * HEAD_DIM;
#pragma unroll
          for (int d = 0; d < HEAD_DIM; d += 2) {
            // Read sK at the SAME swizzled offset it was stored at.
            half2 q2 = *reinterpret_cast<const half2*>(&sQ_row[d]);
            half2 k2 = *reinterpret_cast<const half2*>(&sK_row[fa_swz_d(d, k)]);
            acc = fdot2(q2, k2, acc);
          }
          sP[br * BC + k] = acc * scale;
        } else {
          sP[br * BC + k] = -INFINITY;
        }
      } else {
        sP[br * BC + k] = 0.0f;
      }
    }
    __syncthreads();

    // Online softmax update. FA2-style: process BR_PREFILL rows using
    // one wavefront at a time. Each row is reduced via 32-lane butterfly
    // (__shfl_xor, which compiles to DPP v_mov_b32_dpp on RDNA2).
    // Rows are processed sequentially: each iteration uses one wave to
    // reduce one row. This keeps the butterfly correct (all 32 lanes on
    // the same row) while still using only 5 shfl instructions per reduce.
    for (int br = 0; br < BR_PREFILL; ++br) {
      if (t < 32 && br < br_size) {
        const int lane = t;  // 0..31
        float p_val = (lane < blk_size) ? sP[br * BC + lane] : -INFINITY;

        // 32-lane butterfly max reduction (5 steps, all 32 lanes participate).
        float row_max = p_val;
        row_max = fmaxf(row_max, __shfl_xor(row_max, 1));
        row_max = fmaxf(row_max, __shfl_xor(row_max, 2));
        row_max = fmaxf(row_max, __shfl_xor(row_max, 4));
        row_max = fmaxf(row_max, __shfl_xor(row_max, 8));
        row_max = fmaxf(row_max, __shfl_xor(row_max, 16));
        // All 32 lanes now hold row_max.

        if (row_max > -INFINITY) {
          float old_m = sM[br];
          float new_m = fmaxf(old_m, row_max);
          float exp_diff = expf(old_m - new_m);

          float exp_p = (lane < blk_size) ? expf(p_val - new_m) : 0.0f;

          // 32-lane butterfly sum reduction.
          float sum_p = exp_p;
          sum_p += __shfl_xor(sum_p, 1);
          sum_p += __shfl_xor(sum_p, 2);
          sum_p += __shfl_xor(sum_p, 4);
          sum_p += __shfl_xor(sum_p, 8);
          sum_p += __shfl_xor(sum_p, 16);

          // Lane 0 writes sM/sL.
          if (lane == 0) {
            sL[br] = exp_diff * sL[br] + sum_p;
            sM[br] = new_m;
          }
          // Scale sO by exp_diff. All 32 lanes stride through HEAD_DIM.
          // With HEAD_DIM=128 and 32 lanes, each lane handles 4 d-values.
          for (int d = lane; d < HEAD_DIM; d += 32) {
            sO[br * HEAD_DIM + d] *= exp_diff;
          }
          // Write exp_p back to sP for PV loop.
          if (lane < blk_size) {
            sP[br * BC + lane] = exp_p;
          }
        } else {
          // All-masked block: zero sP so PV loop contributes nothing.
          if (lane < blk_size) {
            sP[br * BC + lane] = 0.0f;
          }
        }
      }
    }
    __syncthreads();

    // PV dot product. Vectorized half2 V reads with XOR swizzle to match
    // the K/V storage layout and eliminate bank conflicts when lanes read
    // different rows (k) at the same column (d).
    for (int idx = t; idx < BR_PREFILL * (HEAD_DIM / 2);
         idx += THREADS_PREFILL) {
      const int br = idx / (HEAD_DIM / 2);
      const int d_pair = idx % (HEAD_DIM / 2);
      const int d = d_pair * 2;
      if (br < br_size) {
        float pv0 = 0.0f;
        float pv1 = 0.0f;
#pragma unroll
        for (int k = 0; k < BC; ++k) {
          if (k < blk_size) {
            float p_val = sP[br * BC + k];
            half2 v2 = *reinterpret_cast<const half2*>(sV + k * HEAD_DIM +
                                                       fa_swz_d(d, k));
            float2 v_f = __half22float2(v2);
            pv0 = fmaf(p_val, v_f.x, pv0);
            pv1 = fmaf(p_val, v_f.y, pv1);
          }
        }
        sO[br * HEAD_DIM + d] += pv0;
        sO[br * HEAD_DIM + d + 1] += pv1;
      }
    }
    __syncthreads();
  }

  // Write output. Vectorized half2 writes.
  for (int idx = t; idx < BR_PREFILL * (HEAD_DIM / 2); idx += THREADS_PREFILL) {
    const int br = idx / (HEAD_DIM / 2);
    const int d_pair = idx % (HEAD_DIM / 2);
    const int d = d_pair * 2;
    if (br < br_size) {
      const float inv_l = 1.0f / sL[br];
      half* O_row =
          O + (q_start_global + br) * stride_qo_tok + h_q * stride_qo_h;
      float final0 = sO[br * HEAD_DIM + d] * inv_l;
      float final1 = sO[br * HEAD_DIM + d + 1] * inv_l;
      *reinterpret_cast<half2*>(O_row + d) = __floats2half2_rn(final0, final1);
    }
  }
}

// HEAD_DIM = 256 varlen variant.
template <typename KV_T, bool IS_FP8, bool IS_INT4 = false>
__global__ __launch_bounds__(256, 1) void fa_prefill_paged_varlen_kernel_256(
    const half* __restrict__ Q, const KV_T* __restrict__ key_cache,
    const KV_T* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ cu_query_lens, const int* __restrict__ seq_lens,
    const int stride_kc0, const int stride_kc1, const int stride_kc2,
    const int stride_kc3, const int stride_kc4, const int stride_vc0,
    const int stride_vc1, const int stride_vc2, const int stride_vc3,
    const int stride_vc4, const int max_blocks, const int block_size,
    const int x_dim, const int num_seqs, half* __restrict__ O, const int H_q,
    const int H_kv, const int kv_group_num, const float scale, const int causal,
    const int sliding_window, const float k_scale, const float v_scale,
    Int4KvArg<IS_INT4> int4 = {}) {
  // Grid: (max_q_blocks_per_seq, H_q, num_seqs). Each CTA handles one
  // sequence's query block — blockIdx.z = seq_idx, blockIdx.x = q_block
  // within that sequence. This guarantees every token is covered by
  // exactly one CTA (no boundary gaps when q_block spans two sequences).
  const int seq_idx = blockIdx.z;
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (seq_idx >= num_seqs || h_q >= H_q) return;

  const int q_start_in_seq = q_block * BR_PREFILL;
  const int seq_query_len = cu_query_lens[seq_idx + 1] - cu_query_lens[seq_idx];
  if (q_start_in_seq >= seq_query_len) return;
  const int q_start_global = cu_query_lens[seq_idx] + q_start_in_seq;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR_PREFILL, seq_query_len - q_start_in_seq);
  const int* seq_block_table = block_table + seq_idx * max_blocks;

  const int stride_qo_tok = H_q * 256;
  const int stride_qo_h = 256;

  if (seq_len <= 0) {
    for (int idx = t; idx < BR_PREFILL * 256; idx += 256) {
      const int br = idx / 256;
      const int d = idx % 256;
      if (br < br_size) {
        O[(q_start_global + br) * stride_qo_tok + h_q * stride_qo_h + d] =
            __float2half(0.0f);
      }
    }
    return;
  }

  // sK/sV rows padded to 264 halves so the vectorized K store (one 16B
  // write per lane across consecutive n_local) does not collapse onto a
  // single smem bank quad.
  constexpr int DSK = 256 + 8;
  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sK = sQ + BR_PREFILL * 256;
  half* sV = sK + BC_256 * DSK;
  float* sP = reinterpret_cast<float*>(sV + BC_256 * DSK);
  float* sM = sP + BC_256 * BR_PREFILL;
  float* sL = sM + BR_PREFILL;
  float* sO = sL + BR_PREFILL;
  __shared__ int s_blk[BC_256];
  __shared__ int s_slot[BC_256];

  {
    const half* Q_row =
        Q + (q_start_global * stride_qo_tok + h_q * stride_qo_h);
    for (int g = t; g < BR_PREFILL * 32; g += 256) {
      const int br = g / 32;
      const int dx = g % 32;
      uint4 q4 = make_uint4(0, 0, 0, 0);
      if (br < br_size) {
        q4 = *reinterpret_cast<const uint4*>(Q_row + br * stride_qo_tok +
                                             dx * 8);
      }
      *reinterpret_cast<uint4*>(&sQ[br * 256 + dx * 8]) = q4;
    }
  }
  __syncthreads();

  if (t < BR_PREFILL) {
    sM[t] = -INFINITY;
    sL[t] = 0.0f;
  }
  for (int i = t; i < BR_PREFILL * 256; i += 256) {
    sO[i] = 0.0f;
  }
  __syncthreads();

  // Stream over the KV tiles this q block can see.
  const int q_first = (seq_len - seq_query_len) + q_start_in_seq;
  int kv_lo = 0, kv_hi = seq_len;
  fa_clip_kv_walk(kv_lo, kv_hi, q_first, br_size, causal, sliding_window,
                  BC_256);
  for (int n = kv_lo; n < kv_hi; n += BC_256) {
    const int blk_size = min(BC_256, kv_hi - n);

    // Page mapping once per KV block: kills the per-element div/mod and
    // block_table re-reads.
    if (t < BC_256) {
      const int n_global = n + t;
      const bool ok = (t < blk_size);
      s_blk[t] = ok ? seq_block_table[n_global / block_size] : 0;
      s_slot[t] = ok ? (n_global % block_size) : 0;
    }
    __syncthreads();

    const bool kv_vec_ok = (sizeof(KV_T) == 2) && (!IS_FP8) && (!IS_INT4) &&
                           stride_kc4 == 1 && stride_vc3 == 1 && x_dim == 8 &&
                           ((block_size & 7) == 0);
    if (kv_vec_ok) {
      // K is x-packed: 8 consecutive d are contiguous per (slot, d_sub).
      // n_local-fastest mapping: each warp covers 32 consecutive slots
      // (512B contiguous global) for one d_sub; padded rows keep the 16B
      // smem stores at <=4-way bank conflicts.
      constexpr int NX = 256 / 8;
      for (int i = t; i < BC_256 * NX; i += 256) {
        const int n_local = i % BC_256;
        const int d_sub = i / BC_256;
        if (n_local < blk_size) {
          const half* kp = reinterpret_cast<const half*>(key_cache) +
                           s_blk[n_local] * stride_kc0 + h_kv * stride_kc1 +
                           d_sub * stride_kc2 + s_slot[n_local] * stride_kc3;
          *reinterpret_cast<uint4*>(&sK[n_local * DSK + d_sub * 8]) =
              *reinterpret_cast<const uint4*>(kp);
        }
      }
      // V is slot-innermost: 8 consecutive slots contiguous per d.
      // Slot-group-fastest mapping: 64B contiguous global runs per warp.
      constexpr int NSG = BC_256 / 8;
      for (int i = t; i < 256 * NSG; i += 256) {
        const int sg = i % NSG;
        const int d = i / NSG;
        const int n_local = sg * 8;
        if (n_local < blk_size) {
          const half* vp = reinterpret_cast<const half*>(value_cache) +
                           s_blk[n_local] * stride_vc0 + h_kv * stride_vc1 +
                           (d / 8) * stride_vc2 + (d % 8) * stride_vc4 +
                           s_slot[n_local] * stride_vc3;
          if ((s_slot[n_local] & 7) == 0) {
            const uint4 v4 = *reinterpret_cast<const uint4*>(vp);
            const half* vv = reinterpret_cast<const half*>(&v4);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              sV[(n_local + j) * DSK + d] = vv[j];
            }
          } else {
// Misaligned groups can straddle a block boundary — per-element
// page lookup (aligned groups never straddle: block_size%8==0).
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int nl = n_local + j;
              if (nl < blk_size) {
                sV[nl * DSK + d] =
                    *(reinterpret_cast<const half*>(value_cache) +
                      s_blk[nl] * stride_vc0 + h_kv * stride_vc1 +
                      (d / 8) * stride_vc2 + (d % 8) * stride_vc4 +
                      s_slot[nl] * stride_vc3);
              }
            }
          }
        }
      }
    } else {
      for (int i = t; i < BC_256 * 256; i += 256) {
        const int n_local = i / 256;
        const int d = i % 256;
        if (n_local < blk_size) {
          const int d_sub = d / x_dim;
          const int x_idx = d % x_dim;
          const KV_T* k_ptr = key_cache + s_blk[n_local] * stride_kc0 +
                              h_kv * stride_kc1 + d_sub * stride_kc2 +
                              s_slot[n_local] * stride_kc3 + x_idx * stride_kc4;
          const KV_T* v_ptr = value_cache + s_blk[n_local] * stride_vc0 +
                              h_kv * stride_vc1 + d_sub * stride_vc2 +
                              s_slot[n_local] * stride_vc3 + x_idx * stride_vc4;
          if constexpr (IS_INT4) {
            sK[n_local * DSK + d] = int4_load_half(
                reinterpret_cast<const uint8_t*>(key_cache), int4, 0,
                s_blk[n_local], h_kv, s_slot[n_local], d);
            sV[n_local * DSK + d] = int4_load_half(
                reinterpret_cast<const uint8_t*>(value_cache), int4, 1,
                s_blk[n_local], h_kv, s_slot[n_local], d);
          } else {
            sK[n_local * DSK + d] = fa_kv_load<KV_T, IS_FP8>(k_ptr, k_scale);
            sV[n_local * DSK + d] = fa_kv_load<KV_T, IS_FP8>(v_ptr, v_scale);
          }
        }
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL * BC_256; idx += 256) {
      const int br = idx / BC_256;
      const int k = idx % BC_256;
      float acc = 0.0f;
      if (br < br_size && k < blk_size) {
        if (!fa_masked(q_first + br, n + k, causal, sliding_window)) {
          const half* sQ_row = sQ + br * 256;
          const half* sK_row = sK + k * DSK;
#pragma unroll
          for (int d = 0; d < 256; d += 2) {
            half2 q2 = *reinterpret_cast<const half2*>(&sQ_row[d]);
            half2 k2 = *reinterpret_cast<const half2*>(&sK_row[d]);
            acc = fdot2(q2, k2, acc);
          }
          sP[br * BC_256 + k] = acc * scale;
        } else {
          sP[br * BC_256 + k] = -INFINITY;
        }
      } else {
        sP[br * BC_256 + k] = 0.0f;
      }
    }
    __syncthreads();

    if (t < BR_PREFILL && t < br_size) {
      float row_max = -INFINITY;
      for (int k = 0; k < blk_size; ++k) {
        row_max = fmaxf(row_max, sP[t * BC_256 + k]);
      }
      // Skip update if all KV positions in this block are masked (causal).
      // Without this guard, exp(-INFINITY - (-INFINITY)) = exp(NaN) = NaN,
      // which corrupts sL and propagates to L_partial -> NaN output.
      if (row_max > -INFINITY) {
        float new_m = fmaxf(sM[t], row_max);
        float exp_diff = expf(sM[t] - new_m);

        float sum_p = 0.0f;
        for (int k = 0; k < blk_size; ++k) {
          sum_p += expf(sP[t * BC_256 + k] - new_m);
        }
        sL[t] = exp_diff * sL[t] + sum_p;

        for (int d = 0; d < 256; ++d) {
          sO[t * 256 + d] *= exp_diff;
        }
        sM[t] = new_m;

        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_256 + k] = expf(sP[t * BC_256 + k] - new_m);
        }
      } else {
        // All-masked block: zero sP so PV loop contributes nothing.
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_256 + k] = 0.0f;
        }
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL * 256; idx += 256) {
      const int br = idx / 256;
      const int d = idx % 256;
      if (br < br_size) {
        float pv = 0.0f;
#pragma unroll
        for (int k = 0; k < BC_256; ++k) {
          if (k < blk_size) {
            float p_val = sP[br * BC_256 + k];
            float v_val = __half2float(sV[k * DSK + d]);
            pv = fmaf(p_val, v_val, pv);
          }
        }
        sO[br * 256 + d] += pv;
      }
    }
    __syncthreads();
  }

  for (int idx = t; idx < BR_PREFILL * 256; idx += 256) {
    const int br = idx / 256;
    const int d = idx % 256;
    if (br < br_size) {
      const float inv_l = 1.0f / sL[br];
      half* O_row =
          O + (q_start_global + br) * stride_qo_tok + h_q * stride_qo_h;
      float final_val = sO[br * 256 + d] * inv_l;
      O_row[d] = __float2half_rn(final_val);
    }
  }
}

// =====================================================================
// SPLIT-K PREFILL (PAGED, VARLEN): Multiple CTAs per (seq, q_block, h_q)
// =====================================================================
//
// Partitions the KV sequence dimension across multiple CTAs when
// seq_len is large. Each split CTA processes a different KV range and
// outputs partial O (unnormalized), M (row max), L (row sum).
// A separate reduction kernel combines the partials using the standard
// online softmax merge formula.
//
// Grid:
//   x: max_q_blocks_per_seq
//   y: H_q
//   z: num_seqs * kv_splits
// where the z dim encodes both seq_idx and split_idx.
//
// This increases grid utilization from H_q to H_q * kv_splits, which is
// important for large seq_len where the non-split kernel only launches
// H_q CTAs per q_block (40 for Qwen3.5, underutilizing 72 CUs).
// =====================================================================

__global__
__launch_bounds__(128, 1) void fa_prefill_paged_varlen_splitk_kernel_128(
    const half* __restrict__ Q, const half* __restrict__ key_cache,
    const half* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ cu_query_lens, const int* __restrict__ seq_lens,
    const int stride_kc0, const int stride_kc1, const int stride_kc2,
    const int stride_kc3, const int stride_kc4, const int stride_vc0,
    const int stride_vc1, const int stride_vc2, const int stride_vc3,
    const int stride_vc4, const int max_blocks, const int block_size,
    const int x_dim, const int num_seqs, const int kv_splits,
    float* __restrict__ O_partial, float* __restrict__ M_partial,
    float* __restrict__ L_partial, const int H_q, const int H_kv,
    const int kv_group_num, const float scale, const int causal,
    const int sliding_window) {
  const int seq_idx = blockIdx.z / kv_splits;
  const int split_idx = blockIdx.z % kv_splits;
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (seq_idx >= num_seqs || h_q >= H_q) return;

  const int q_start_in_seq = q_block * BR_PREFILL;
  const int seq_query_len = cu_query_lens[seq_idx + 1] - cu_query_lens[seq_idx];
  if (q_start_in_seq >= seq_query_len) return;
  const int q_start_global = cu_query_lens[seq_idx] + q_start_in_seq;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR_PREFILL, seq_query_len - q_start_in_seq);
  const int* seq_block_table = block_table + seq_idx * max_blocks;

  // Split the KV range [0, seq_len) into kv_splits chunks, then drop the
  // tiles this q block cannot see.
  const int kv_per_split = (seq_len + kv_splits - 1) / kv_splits;
  const int q_first = (seq_len - seq_query_len) + q_start_in_seq;
  int kv_start = split_idx * kv_per_split;
  int kv_end = min(kv_start + kv_per_split, seq_len);
  fa_clip_kv_walk(kv_start, kv_end, q_first, br_size, causal, sliding_window,
                  BC);
  if (kv_start >= kv_end) {
    // Empty split: write zero partials.
    const int partial_base_empty =
        ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
    for (int br = 0; br < br_size; ++br) {
      M_partial[partial_base_empty + br * (H_q * kv_splits)] = -INFINITY;
      L_partial[partial_base_empty + br * (H_q * kv_splits)] = 0.0f;
      for (int d = t; d < 128; d += 128) {
        O_partial[(partial_base_empty + br * (H_q * kv_splits)) * 128 + d] =
            0.0f;
      }
    }
    return;
  }

  // O and Q have shape [N_q, H_q, D]. Stride: token dim = H_q*D, head dim = D.
  const int stride_qo_tok = H_q * 128;
  const int stride_qo_h = 128;

  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sK = sQ + BR_PREFILL * 128;
  half* sV = sK + BC * 128;
  float* sP = reinterpret_cast<float*>(sV + BC * 128);
  float* sM = sP + BC * BR_PREFILL;
  float* sL = sM + BR_PREFILL;
  float* sO = sL + BR_PREFILL;

  // Load Q[Br x D] into shared memory.
  {
    const half* Q_row =
        Q + (q_start_global * stride_qo_tok + h_q * stride_qo_h);
    for (int i = t; i < BR_PREFILL * 128; i += THREADS_PREFILL) {
      const int br = i / 128;
      const int d = i % 128;
      sQ[i] =
          (br < br_size) ? Q_row[br * stride_qo_tok + d] : __float2half(0.0f);
    }
  }
  __syncthreads();

  if (t < BR_PREFILL) {
    sM[t] = -INFINITY;
    sL[t] = 0.0f;
  }
  for (int i = t; i < BR_PREFILL * 128; i += THREADS_PREFILL) {
    sO[i] = 0.0f;
  }
  __syncthreads();

  // Stream over this split's KV range.
  for (int n = kv_start; n < kv_end; n += BC) {
    const int blk_size = min(BC, kv_end - n);

    for (int i = t; i < BC * 128; i += THREADS_PREFILL) {
      const int n_local = i / 128;
      const int d = i % 128;
      if (n_local < blk_size) {
        const int n_global = n + n_local;
        const int block_idx = seq_block_table[n_global / block_size];
        const int slot = n_global % block_size;
        const int d_sub = d / x_dim;
        const int x_idx = d % x_dim;
        const half* k_ptr = key_cache + block_idx * stride_kc0 +
                            h_kv * stride_kc1 + d_sub * stride_kc2 +
                            slot * stride_kc3 + x_idx * stride_kc4;
        const half* v_ptr = value_cache + block_idx * stride_vc0 +
                            h_kv * stride_vc1 + d_sub * stride_vc2 +
                            slot * stride_vc3 + x_idx * stride_vc4;
        sK[i] = *k_ptr;
        sV[i] = *v_ptr;
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL * BC; idx += THREADS_PREFILL) {
      const int br = idx / BC;
      const int k = idx % BC;
      float acc = 0.0f;
      if (br < br_size && k < blk_size) {
        if (!fa_masked(q_first + br, n + k, causal, sliding_window)) {
          const half* sQ_row = sQ + br * 128;
          const half* sK_row = sK + k * 128;
#pragma unroll
          for (int d = 0; d < 128; d += 2) {
            half2 q2 = *reinterpret_cast<const half2*>(&sQ_row[d]);
            half2 k2 = *reinterpret_cast<const half2*>(&sK_row[d]);
            acc = fdot2(q2, k2, acc);
          }
          sP[br * BC + k] = acc * scale;
        } else {
          sP[br * BC + k] = -INFINITY;
        }
      } else {
        sP[br * BC + k] = 0.0f;
      }
    }
    __syncthreads();

    if (t < BR_PREFILL && t < br_size) {
      float row_max = -INFINITY;
      for (int k = 0; k < blk_size; ++k) {
        row_max = fmaxf(row_max, sP[t * BC + k]);
      }
      // Skip update if all KV positions in this block are masked (causal).
      // Without this guard, exp(-INFINITY - (-INFINITY)) = exp(NaN) = NaN,
      // which corrupts sL and propagates to L_partial -> NaN output.
      if (row_max > -INFINITY) {
        float new_m = fmaxf(sM[t], row_max);
        float exp_diff = expf(sM[t] - new_m);

        float sum_p = 0.0f;
        for (int k = 0; k < blk_size; ++k) {
          sum_p += expf(sP[t * BC + k] - new_m);
        }
        sL[t] = exp_diff * sL[t] + sum_p;

        for (int d = 0; d < 128; ++d) {
          sO[t * 128 + d] *= exp_diff;
        }
        sM[t] = new_m;

        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC + k] = expf(sP[t * BC + k] - new_m);
        }
      } else {
        // All-masked block: zero sP so PV loop contributes nothing.
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC + k] = 0.0f;
        }
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL * 128; idx += THREADS_PREFILL) {
      const int br = idx / 128;
      const int d = idx % 128;
      if (br < br_size) {
        float pv = 0.0f;
#pragma unroll
        for (int k = 0; k < BC; ++k) {
          if (k < blk_size) {
            float p_val = sP[br * BC + k];
            float v_val = __half2float(sV[k * 128 + d]);
            pv = fmaf(p_val, v_val, pv);
          }
        }
        sO[br * 128 + d] += pv;
      }
    }
    __syncthreads();
  }

  // Write partial O (unnormalized), M, L. Layout [N, H_q, kv_splits, D]:
  // row br is token q_start_global + br, at slot
  // (token * H_q + h_q) * kv_splits + split_idx. Thread t < br_size writes
  // row t's M/L; all threads cooperate on each D-dim row (strided loop).
  const int partial_base =
      ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
  // Only real rows (br < br_size) are written: the partial buffers are
  // sized [N, H_q, kv_splits, *], so writing padding rows of the last
  // q_block would index past the allocation when N % BR_PREFILL != 0.
  if (t < br_size) {
    const int br = t;
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    M_partial[slot] = sM[br];
    L_partial[slot] = sL[br];
  }
  for (int br = 0; br < br_size; ++br) {
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    for (int d = t; d < 128; d += THREADS_PREFILL) {
      O_partial[slot * 128 + d] = sO[br * 128 + d];
    }
  }
}

// Reduction kernel: combine the kv_splits partials of each (token, h_q) into
// the final O. Partial layout [N, H_q, kv_splits, D] (M/L without D), slot
// (token * H_q + h_q) * kv_splits + split, as the split-K kernels write it.
// Grid: (max_q_blocks, H_q, 1). One CTA per (q_block, h_q); loops over the
// BR_PREFILL tokens q_block * BR_PREFILL + br of the flat token axis.
__global__ void fa_prefill_paged_varlen_splitk_reduce_kernel_128(
    const float* __restrict__ O_partial, const float* __restrict__ M_partial,
    const float* __restrict__ L_partial, half* __restrict__ O,
    const int max_q_blocks, const int H_q, const int kv_splits,
    const int stride_qo_tok, const int stride_qo_h, const int num_tokens) {
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int d = threadIdx.x;
  if (q_block >= max_q_blocks || h_q >= H_q || d >= 128) return;

  const int q_start_global = q_block * BR_PREFILL;

  for (int br = 0; br < BR_PREFILL; ++br) {
    const int token = q_start_global + br;
    // Padding rows of the last q_block have no partials written for them;
    // skip so we never read/write past the [N, ...] buffers.
    if (token >= num_tokens) break;
    // Partial slot base of this token.
    const int64_t slot_base =
        ((int64_t)((q_start_global + br) * H_q + h_q)) * (int64_t)kv_splits;

    float m_global = -INFINITY;
    for (int s = 0; s < kv_splits; ++s) {
      m_global = fmaxf(m_global, M_partial[slot_base + s]);
    }
    if (m_global == -INFINITY) {
      O[token * stride_qo_tok + h_q * stride_qo_h + d] = __float2half(0.0f);
      continue;
    }
    float l_combined = 0.0f;
    float o_combined = 0.0f;
    for (int s = 0; s < kv_splits; ++s) {
      const float w = expf(M_partial[slot_base + s] - m_global);
      l_combined += w * L_partial[slot_base + s];
      o_combined += w * O_partial[(slot_base + s) * 128 + d];
    }
    O[token * stride_qo_tok + h_q * stride_qo_h + d] =
        __float2half_rn(o_combined / l_combined);
  }
}

// HEAD_DIM = 256 split-K prefill kernel.
__global__
__launch_bounds__(256, 1) void fa_prefill_paged_varlen_splitk_kernel_256(
    const half* __restrict__ Q, const half* __restrict__ key_cache,
    const half* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ cu_query_lens, const int* __restrict__ seq_lens,
    const int stride_kc0, const int stride_kc1, const int stride_kc2,
    const int stride_kc3, const int stride_kc4, const int stride_vc0,
    const int stride_vc1, const int stride_vc2, const int stride_vc3,
    const int stride_vc4, const int max_blocks, const int block_size,
    const int x_dim, const int num_seqs, const int kv_splits,
    float* __restrict__ O_partial, float* __restrict__ M_partial,
    float* __restrict__ L_partial, const int H_q, const int H_kv,
    const int kv_group_num, const float scale, const int causal,
    const int sliding_window) {
  const int seq_idx = blockIdx.z / kv_splits;
  const int split_idx = blockIdx.z % kv_splits;
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (seq_idx >= num_seqs || h_q >= H_q) return;

  const int q_start_in_seq = q_block * BR_PREFILL;
  const int seq_query_len = cu_query_lens[seq_idx + 1] - cu_query_lens[seq_idx];
  if (q_start_in_seq >= seq_query_len) return;
  const int q_start_global = cu_query_lens[seq_idx] + q_start_in_seq;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR_PREFILL, seq_query_len - q_start_in_seq);
  const int* seq_block_table = block_table + seq_idx * max_blocks;

  // Split the KV range [0, seq_len) into kv_splits chunks, then drop the
  // tiles this q block cannot see.
  const int kv_per_split = (seq_len + kv_splits - 1) / kv_splits;
  const int q_first = (seq_len - seq_query_len) + q_start_in_seq;
  int kv_start = split_idx * kv_per_split;
  int kv_end = min(kv_start + kv_per_split, seq_len);
  fa_clip_kv_walk(kv_start, kv_end, q_first, br_size, causal, sliding_window,
                  BC_256);
  if (kv_start >= kv_end) {
    const int partial_base_empty =
        ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
    for (int br = 0; br < br_size; ++br) {
      M_partial[partial_base_empty + br * (H_q * kv_splits)] = -INFINITY;
      L_partial[partial_base_empty + br * (H_q * kv_splits)] = 0.0f;
      for (int d = t; d < 256; d += 256) {
        O_partial[(partial_base_empty + br * (H_q * kv_splits)) * 256 + d] =
            0.0f;
      }
    }
    return;
  }

  const int stride_qo_tok = H_q * 256;
  const int stride_qo_h = 256;

  // sK/sV rows padded to 264 halves so the vectorized K store (one 16B
  // write per lane across consecutive n_local) does not collapse onto a
  // single smem bank quad.
  constexpr int DSK = 256 + 8;
  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sK = sQ + BR_PREFILL * 256;
  half* sV = sK + BC_256 * DSK;
  float* sP = reinterpret_cast<float*>(sV + BC_256 * DSK);
  float* sM = sP + BC_256 * BR_PREFILL;
  float* sL = sM + BR_PREFILL;
  float* sO = sL + BR_PREFILL;
  __shared__ int s_blk[BC_256];
  __shared__ int s_slot[BC_256];

  {
    const half* Q_row =
        Q + (q_start_global * stride_qo_tok + h_q * stride_qo_h);
    for (int g = t; g < BR_PREFILL * 32; g += 256) {
      const int br = g / 32;
      const int dx = g % 32;
      uint4 q4 = make_uint4(0, 0, 0, 0);
      if (br < br_size) {
        q4 = *reinterpret_cast<const uint4*>(Q_row + br * stride_qo_tok +
                                             dx * 8);
      }
      *reinterpret_cast<uint4*>(&sQ[br * 256 + dx * 8]) = q4;
    }
  }
  __syncthreads();

  if (t < BR_PREFILL) {
    sM[t] = -INFINITY;
    sL[t] = 0.0f;
  }
  for (int i = t; i < BR_PREFILL * 256; i += 256) {
    sO[i] = 0.0f;
  }
  __syncthreads();

  for (int n = kv_start; n < kv_end; n += BC_256) {
    const int blk_size = min(BC_256, kv_end - n);

    // Page mapping once per KV block: kills the per-element div/mod and
    // block_table re-reads.
    if (t < BC_256) {
      const int n_global = n + t;
      const bool ok = (t < blk_size);
      s_blk[t] = ok ? seq_block_table[n_global / block_size] : 0;
      s_slot[t] = ok ? (n_global % block_size) : 0;
    }
    __syncthreads();

    const bool kv_vec_ok = (stride_kc4 == 1) && (stride_vc3 == 1) &&
                           x_dim == 8 && ((block_size & 7) == 0);
    if (kv_vec_ok) {
      // K is x-packed: 8 consecutive d are contiguous per (slot, d_sub).
      // n_local-fastest mapping: each warp covers 32 consecutive slots
      // (512B contiguous global) for one d_sub; padded rows keep the 16B
      // smem stores at <=4-way bank conflicts.
      constexpr int NX = 256 / 8;
      for (int i = t; i < BC_256 * NX; i += 256) {
        const int n_local = i % BC_256;
        const int d_sub = i / BC_256;
        if (n_local < blk_size) {
          const half* kp = reinterpret_cast<const half*>(key_cache) +
                           s_blk[n_local] * stride_kc0 + h_kv * stride_kc1 +
                           d_sub * stride_kc2 + s_slot[n_local] * stride_kc3;
          *reinterpret_cast<uint4*>(&sK[n_local * DSK + d_sub * 8]) =
              *reinterpret_cast<const uint4*>(kp);
        }
      }
      // V is slot-innermost: 8 consecutive slots contiguous per d.
      // Slot-group-fastest mapping: 64B contiguous global runs per warp.
      constexpr int NSG = BC_256 / 8;
      for (int i = t; i < 256 * NSG; i += 256) {
        const int sg = i % NSG;
        const int d = i / NSG;
        const int n_local = sg * 8;
        if (n_local < blk_size) {
          const half* vp = reinterpret_cast<const half*>(value_cache) +
                           s_blk[n_local] * stride_vc0 + h_kv * stride_vc1 +
                           (d / 8) * stride_vc2 + (d % 8) * stride_vc4 +
                           s_slot[n_local] * stride_vc3;
          if ((s_slot[n_local] & 7) == 0) {
            const uint4 v4 = *reinterpret_cast<const uint4*>(vp);
            const half* vv = reinterpret_cast<const half*>(&v4);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              sV[(n_local + j) * DSK + d] = vv[j];
            }
          } else {
// Misaligned groups can straddle a block boundary — per-element
// page lookup (aligned groups never straddle: block_size%8==0).
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int nl = n_local + j;
              if (nl < blk_size) {
                sV[nl * DSK + d] =
                    *(reinterpret_cast<const half*>(value_cache) +
                      s_blk[nl] * stride_vc0 + h_kv * stride_vc1 +
                      (d / 8) * stride_vc2 + (d % 8) * stride_vc4 +
                      s_slot[nl] * stride_vc3);
              }
            }
          }
        }
      }
    } else {
      for (int i = t; i < BC_256 * 256; i += 256) {
        const int n_local = i / 256;
        const int d = i % 256;
        if (n_local < blk_size) {
          const int d_sub = d / x_dim;
          const int x_idx = d % x_dim;
          const half* k_ptr = key_cache + s_blk[n_local] * stride_kc0 +
                              h_kv * stride_kc1 + d_sub * stride_kc2 +
                              s_slot[n_local] * stride_kc3 + x_idx * stride_kc4;
          const half* v_ptr = value_cache + s_blk[n_local] * stride_vc0 +
                              h_kv * stride_vc1 + d_sub * stride_vc2 +
                              s_slot[n_local] * stride_vc3 + x_idx * stride_vc4;
          sK[n_local * DSK + d] = *k_ptr;
          sV[n_local * DSK + d] = *v_ptr;
        }
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL * BC_256; idx += 256) {
      const int br = idx / BC_256;
      const int k = idx % BC_256;
      float acc = 0.0f;
      if (br < br_size && k < blk_size) {
        if (!fa_masked(q_first + br, n + k, causal, sliding_window)) {
          const half* sQ_row = sQ + br * 256;
          const half* sK_row = sK + k * DSK;
#pragma unroll
          for (int d = 0; d < 256; d += 2) {
            half2 q2 = *reinterpret_cast<const half2*>(&sQ_row[d]);
            half2 k2 = *reinterpret_cast<const half2*>(&sK_row[d]);
            acc = fdot2(q2, k2, acc);
          }
          sP[br * BC_256 + k] = acc * scale;
        } else {
          sP[br * BC_256 + k] = -INFINITY;
        }
      } else {
        sP[br * BC_256 + k] = 0.0f;
      }
    }
    __syncthreads();

    if (t < BR_PREFILL && t < br_size) {
      float row_max = -INFINITY;
      for (int k = 0; k < blk_size; ++k) {
        row_max = fmaxf(row_max, sP[t * BC_256 + k]);
      }
      // Skip update if all KV positions in this block are masked (causal).
      // Without this guard, exp(-INFINITY - (-INFINITY)) = exp(NaN) = NaN,
      // which corrupts sL and propagates to L_partial -> NaN output.
      if (row_max > -INFINITY) {
        float new_m = fmaxf(sM[t], row_max);
        float exp_diff = expf(sM[t] - new_m);

        float sum_p = 0.0f;
        for (int k = 0; k < blk_size; ++k) {
          sum_p += expf(sP[t * BC_256 + k] - new_m);
        }
        sL[t] = exp_diff * sL[t] + sum_p;

        for (int d = 0; d < 256; ++d) {
          sO[t * 256 + d] *= exp_diff;
        }
        sM[t] = new_m;

        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_256 + k] = expf(sP[t * BC_256 + k] - new_m);
        }
      } else {
        // All-masked block: zero sP so PV loop contributes nothing.
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_256 + k] = 0.0f;
        }
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL * 256; idx += 256) {
      const int br = idx / 256;
      const int d = idx % 256;
      if (br < br_size) {
        float pv = 0.0f;
#pragma unroll
        for (int k = 0; k < BC_256; ++k) {
          if (k < blk_size) {
            float p_val = sP[br * BC_256 + k];
            float v_val = __half2float(sV[k * DSK + d]);
            pv = fmaf(p_val, v_val, pv);
          }
        }
        sO[br * 256 + d] += pv;
      }
    }
    __syncthreads();
  }

  const int partial_base =
      ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
  // Only real rows (br < br_size) are written: the partial buffers are
  // sized [N, H_q, kv_splits, *], so writing padding rows of the last
  // q_block would index past the allocation when N % BR_PREFILL != 0.
  if (t < br_size) {
    const int br = t;
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    M_partial[slot] = sM[br];
    L_partial[slot] = sL[br];
  }
  for (int br = 0; br < br_size; ++br) {
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    for (int d = t; d < 256; d += 256) {
      O_partial[slot * 256 + d] = sO[br * 256 + d];
    }
  }
}

// HEAD_DIM = 256 reduction kernel; same layout and grid as the D=128 one.
__global__ void fa_prefill_paged_varlen_splitk_reduce_kernel_256(
    const float* __restrict__ O_partial, const float* __restrict__ M_partial,
    const float* __restrict__ L_partial, half* __restrict__ O,
    const int max_q_blocks, const int H_q, const int kv_splits,
    const int stride_qo_tok, const int stride_qo_h, const int num_tokens) {
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int d = threadIdx.x;
  if (q_block >= max_q_blocks || h_q >= H_q || d >= 256) return;

  const int q_start_global = q_block * BR_PREFILL;

  for (int br = 0; br < BR_PREFILL; ++br) {
    const int token = q_start_global + br;
    // Padding rows of the last q_block have no partials written for them;
    // skip so we never read/write past the [N, ...] buffers.
    if (token >= num_tokens) break;
    // Partial slot base of this token.
    const int64_t slot_base =
        ((int64_t)((q_start_global + br) * H_q + h_q)) * (int64_t)kv_splits;

    float m_global = -INFINITY;
    for (int s = 0; s < kv_splits; ++s) {
      m_global = fmaxf(m_global, M_partial[slot_base + s]);
    }
    if (m_global == -INFINITY) {
      O[token * stride_qo_tok + h_q * stride_qo_h + d] = __float2half(0.0f);
      continue;
    }
    float l_combined = 0.0f;
    float o_combined = 0.0f;
    for (int s = 0; s < kv_splits; ++s) {
      const float w = expf(M_partial[slot_base + s] - m_global);
      l_combined += w * L_partial[slot_base + s];
      o_combined += w * O_partial[(slot_base + s) * 256 + d];
    }
    O[token * stride_qo_tok + h_q * stride_qo_h + d] =
        __float2half_rn(o_combined / l_combined);
  }
}

// =====================================================================
// SPLIT-K PREFILL (PAGED, VARLEN) — INT8 PER-TOKEN-HEAD
// =====================================================================
//
// Native int8 prefill kernel. Mirrors the fp16 splitk structure but uses
// the v3 wiki "live contract" pattern for the QK dot product (packed
// dword reads from sK, fused i8->fp32->scale->fp16->V_DOT2). The K/V
// cache is int8 with per-(token,head) scales; sK/sV are stored as int8
// in shared memory (½ the smem cost of the fp16 splitk kernel).
//
// Smem layout (D=128, BR=16, BC=64):
//   sQ         [BR][D] fp16    = 16 * 128 * 2  = 4 KB
//   sK, sV     [BC][D] int8    = 64 * 128 * 1  = 8 KB each (vs 16 KB fp16)
//   sP         [BC][BR] fp32   = 64 * 16 * 4   = 4 KB
//   sM, sL     [BR] fp32       = 16 * 4 * 2    = 128 B
//   sO         [BR][D] fp32    = 16 * 128 * 4  = 8 KB
//   sKscales   [BC] fp32       = 64 * 4        = 256 B
//   sVscales   [BC] fp32       = 64 * 4        = 256 B
//   sRed       [5] fp32        = 20 B
//   Total                      ≈ 32.7 KB (vs ~48 KB fp16 splitk)
//
// block_size is the caller's (any value). Partials: [N, H_q, kv_splits, D]
// at slot (token * H_q + h_q) * kv_splits + split, as the fp16 split-K
// kernels write them, so the shared reduce kernels combine them.
//
// Grid: (max_q_blocks_per_seq, H_q, num_seqs * kv_splits). z encodes
// (seq_idx, split_idx) — same convention as the fp16 splitk kernel.
// =====================================================================

__global__
__launch_bounds__(128, 1) void fa_prefill_paged_varlen_splitk_kernel_int8_128(
    const half* __restrict__ Q, const int8_t* __restrict__ key_cache,
    const int8_t* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ cu_query_lens, const int* __restrict__ seq_lens,
    const int stride_kc0, const int stride_kc1, const int stride_kc2,
    const int stride_kc3, const int stride_kc4, const int stride_vc0,
    const int stride_vc1, const int stride_vc2, const int stride_vc3,
    const int stride_vc4, const int max_blocks, const int block_size,
    const int x_dim, const int num_seqs, const int kv_splits,
    float* __restrict__ O_partial, float* __restrict__ M_partial,
    float* __restrict__ L_partial, const int H_q, const int H_kv,
    const int kv_group_num, const float scale, const int causal,
    const int sliding_window, const float* __restrict__ k_scale_ptr,
    const float* __restrict__ v_scale_ptr) {
  constexpr int HEAD_DIM = 128;
  constexpr int THREADS_PREFILL_LOC = 128;
  constexpr int BC_LOC = 64;
  constexpr int BR_PREFILL_LOC = 16;
  constexpr int NDWORDS = HEAD_DIM / 4;

  const int seq_idx = blockIdx.z / kv_splits;
  const int split_idx = blockIdx.z % kv_splits;
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (seq_idx >= num_seqs || h_q >= H_q) return;

  const int q_start_in_seq = q_block * BR_PREFILL_LOC;
  const int seq_query_len = cu_query_lens[seq_idx + 1] - cu_query_lens[seq_idx];
  if (q_start_in_seq >= seq_query_len) return;
  const int q_start_global = cu_query_lens[seq_idx] + q_start_in_seq;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR_PREFILL_LOC, seq_query_len - q_start_in_seq);
  const int* seq_block_table = block_table + seq_idx * max_blocks;

  // Split the KV range [0, seq_len) into kv_splits chunks, then drop the
  // tiles this q block cannot see.
  const int kv_per_split = (seq_len + kv_splits - 1) / kv_splits;
  const int q_first = (seq_len - seq_query_len) + q_start_in_seq;
  int kv_start = split_idx * kv_per_split;
  int kv_end = min(kv_start + kv_per_split, seq_len);
  fa_clip_kv_walk(kv_start, kv_end, q_first, br_size, causal, sliding_window,
                  BC_LOC);
  if (kv_start >= kv_end) {
    // Empty split: write zero partials.
    const int partial_base_empty =
        ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
    for (int br = 0; br < br_size; ++br) {
      M_partial[partial_base_empty + br * (H_q * kv_splits)] = -INFINITY;
      L_partial[partial_base_empty + br * (H_q * kv_splits)] = 0.0f;
      for (int d = t; d < HEAD_DIM; d += THREADS_PREFILL_LOC) {
        O_partial[(partial_base_empty + br * (H_q * kv_splits)) * HEAD_DIM +
                  d] = 0.0f;
      }
    }
    return;
  }

  const int stride_qo_tok = H_q * HEAD_DIM;
  const int stride_qo_h = HEAD_DIM;

  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  int8_t* sK = reinterpret_cast<int8_t*>(sQ + BR_PREFILL_LOC * HEAD_DIM);
  int8_t* sV = sK + BC_LOC * HEAD_DIM;
  float* sP = reinterpret_cast<float*>(sV + BC_LOC * HEAD_DIM);
  float* sM = sP + BC_LOC * BR_PREFILL_LOC;
  float* sL = sM + BR_PREFILL_LOC;
  float* sO = sL + BR_PREFILL_LOC;
  float* sKscales = sO + BR_PREFILL_LOC * HEAD_DIM;
  float* sVscales = sKscales + BC_LOC;

  // Load Q[Br x D] into shared memory (fp16).
  {
    const half* Q_row =
        Q + (q_start_global * stride_qo_tok + h_q * stride_qo_h);
    for (int i = t; i < BR_PREFILL_LOC * HEAD_DIM; i += THREADS_PREFILL_LOC) {
      const int br = i / HEAD_DIM;
      const int d = i % HEAD_DIM;
      sQ[i] =
          (br < br_size) ? Q_row[br * stride_qo_tok + d] : __float2half(0.0f);
    }
  }
  __syncthreads();

  if (t < BR_PREFILL_LOC) {
    sM[t] = -INFINITY;
    sL[t] = 0.0f;
  }
  for (int i = t; i < BR_PREFILL_LOC * HEAD_DIM; i += THREADS_PREFILL_LOC) {
    sO[i] = 0.0f;
  }
  __syncthreads();

  // Stream over this split's KV range.
  for (int n = kv_start; n < kv_end; n += BC_LOC) {
    const int blk_size = min(BC_LOC, kv_end - n);

    // Cooperative load sK[BC][D] and sV[BC][D] from paged int8 cache.
    // Each byte read goes through the paged address translation; the
    // resulting sK/sV are laid out [BC][D] int8 (contiguous in d).
    for (int i = t; i < BC_LOC * HEAD_DIM; i += THREADS_PREFILL_LOC) {
      const int n_local = i / HEAD_DIM;
      const int d = i % HEAD_DIM;
      if (n_local < blk_size) {
        const int n_global = n + n_local;
        const int block_idx = seq_block_table[n_global / block_size];
        const int slot = n_global % block_size;
        const int d_sub = d / x_dim;
        const int x_idx = d % x_dim;
        const int8_t* k_ptr = key_cache + block_idx * stride_kc0 +
                              h_kv * stride_kc1 + d_sub * stride_kc2 +
                              slot * stride_kc3 + x_idx * stride_kc4;
        const int8_t* v_ptr = value_cache + block_idx * stride_vc0 +
                              h_kv * stride_vc1 + d_sub * stride_vc2 +
                              slot * stride_vc3 + x_idx * stride_vc4;
        sK[i] = *k_ptr;
        sV[i] = *v_ptr;
      }
    }
    // Pre-load per-(token,head) K and V scales for this KV block.
    for (int k = t; k < BC_LOC; k += THREADS_PREFILL_LOC) {
      if (k < blk_size) {
        const int n_global = n + k;
        sKscales[k] = k_scale_ptr[n_global * H_kv + h_kv];
        sVscales[k] = v_scale_ptr[n_global * H_kv + h_kv];
      } else {
        sKscales[k] = 1.0f;
        sVscales[k] = 1.0f;
      }
    }
    __syncthreads();

    // ---- QK: v3 wiki pattern — packed int reads from sK, fused
    //      i8->fp32 with per-(token,head) scale, promote to half2 pairs,
    //      V_DOT2_F32_F16 against pre-loaded fp16 Q. ----
    for (int idx = t; idx < BR_PREFILL_LOC * BC_LOC;
         idx += THREADS_PREFILL_LOC) {
      const int br = idx / BC_LOC;
      const int k = idx % BC_LOC;
      float acc = 0.0f;
      if (br < br_size && k < blk_size) {
        if (!fa_masked(q_first + br, n + k, causal, sliding_window)) {
          const float k_s = sKscales[k];
          const half* sQ_row = sQ + br * HEAD_DIM;
          const int8_t* sK_row = sK + k * HEAD_DIM;
#pragma unroll
          for (int w = 0; w < NDWORDS; ++w) {
            // Packed dword read from sK (contiguous within row).
            const int32_t k_packed =
                *reinterpret_cast<const int*>(&sK_row[w * 4]);
            const float kf0 = (float)(int8_t)(k_packed & 0xFF) * k_s;
            const float kf1 = (float)(int8_t)((k_packed >> 8) & 0xFF) * k_s;
            const float kf2 = (float)(int8_t)((k_packed >> 16) & 0xFF) * k_s;
            const float kf3 = (float)(int8_t)((k_packed >> 24) & 0xFF) * k_s;
            const half2 k01 =
                __halves2half2(__float2half_rn(kf0), __float2half_rn(kf1));
            const half2 k23 =
                __halves2half2(__float2half_rn(kf2), __float2half_rn(kf3));
            const half2 q01 =
                *reinterpret_cast<const half2*>(&sQ_row[w * 4 + 0]);
            const half2 q23 =
                *reinterpret_cast<const half2*>(&sQ_row[w * 4 + 2]);
            acc = fdot2(q01, k01, acc);
            acc = fdot2(q23, k23, acc);
          }
          sP[br * BC_LOC + k] = acc * scale;
        } else {
          sP[br * BC_LOC + k] = -INFINITY;
        }
      } else {
        sP[br * BC_LOC + k] = 0.0f;
      }
    }
    __syncthreads();

    // ---- Online softmax update. Same as fp16 splitk. ----
    if (t < BR_PREFILL_LOC && t < br_size) {
      float row_max = -INFINITY;
      for (int k = 0; k < blk_size; ++k) {
        row_max = fmaxf(row_max, sP[t * BC_LOC + k]);
      }
      if (row_max > -INFINITY) {
        float new_m = fmaxf(sM[t], row_max);
        float exp_diff = expf(sM[t] - new_m);
        float sum_p = 0.0f;
        for (int k = 0; k < blk_size; ++k) {
          sum_p += expf(sP[t * BC_LOC + k] - new_m);
        }
        sL[t] = exp_diff * sL[t] + sum_p;
        for (int d = 0; d < HEAD_DIM; ++d) {
          sO[t * HEAD_DIM + d] *= exp_diff;
        }
        sM[t] = new_m;
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_LOC + k] = expf(sP[t * BC_LOC + k] - new_m);
        }
      } else {
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_LOC + k] = 0.0f;
        }
      }
    }
    __syncthreads();

    // ---- PV: scalar int8 reads from sV with per-(token,head) scale. ----
    for (int idx = t; idx < BR_PREFILL_LOC * HEAD_DIM;
         idx += THREADS_PREFILL_LOC) {
      const int br = idx / HEAD_DIM;
      const int d = idx % HEAD_DIM;
      if (br < br_size) {
        float pv = 0.0f;
#pragma unroll
        for (int k = 0; k < BC_LOC; ++k) {
          if (k < blk_size) {
            float p_val = sP[br * BC_LOC + k];
            float v_val = (float)sV[k * HEAD_DIM + d] * sVscales[k];
            pv = fmaf(p_val, v_val, pv);
          }
        }
        sO[br * HEAD_DIM + d] += pv;
      }
    }
    __syncthreads();
  }

  // Write partial O (unnormalized), M, L (same layout as fp16 splitk).
  const int partial_base =
      ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
  // Only real rows (br < br_size) are written (padding rows of the last
  // q_block have no partial-buffer slots allocated for them).
  if (t < br_size) {
    const int br = t;
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    M_partial[slot] = sM[br];
    L_partial[slot] = sL[br];
  }
  for (int br = 0; br < br_size; ++br) {
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    for (int d = t; d < HEAD_DIM; d += THREADS_PREFILL_LOC) {
      O_partial[slot * HEAD_DIM + d] = sO[br * HEAD_DIM + d];
    }
  }
}

// HEAD_DIM = 256 split-K prefill kernel (int8 per-token-head).
__global__
__launch_bounds__(256, 1) void fa_prefill_paged_varlen_splitk_kernel_int8_256(
    const half* __restrict__ Q, const int8_t* __restrict__ key_cache,
    const int8_t* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ cu_query_lens, const int* __restrict__ seq_lens,
    const int stride_kc0, const int stride_kc1, const int stride_kc2,
    const int stride_kc3, const int stride_kc4, const int stride_vc0,
    const int stride_vc1, const int stride_vc2, const int stride_vc3,
    const int stride_vc4, const int max_blocks, const int block_size,
    const int x_dim, const int num_seqs, const int kv_splits,
    float* __restrict__ O_partial, float* __restrict__ M_partial,
    float* __restrict__ L_partial, const int H_q, const int H_kv,
    const int kv_group_num, const float scale, const int causal,
    const int sliding_window, const float* __restrict__ k_scale_ptr,
    const float* __restrict__ v_scale_ptr) {
  constexpr int HEAD_DIM = 256;
  constexpr int THREADS_PREFILL_LOC = 256;
  constexpr int BC_LOC = 32;
  constexpr int BR_PREFILL_LOC = 16;
  constexpr int NDWORDS = HEAD_DIM / 4;

  const int seq_idx = blockIdx.z / kv_splits;
  const int split_idx = blockIdx.z % kv_splits;
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (seq_idx >= num_seqs || h_q >= H_q) return;

  const int q_start_in_seq = q_block * BR_PREFILL_LOC;
  const int seq_query_len = cu_query_lens[seq_idx + 1] - cu_query_lens[seq_idx];
  if (q_start_in_seq >= seq_query_len) return;
  const int q_start_global = cu_query_lens[seq_idx] + q_start_in_seq;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR_PREFILL_LOC, seq_query_len - q_start_in_seq);
  const int* seq_block_table = block_table + seq_idx * max_blocks;

  // Split the KV range [0, seq_len) into kv_splits chunks, then drop the
  // tiles this q block cannot see.
  const int kv_per_split = (seq_len + kv_splits - 1) / kv_splits;
  const int q_first = (seq_len - seq_query_len) + q_start_in_seq;
  int kv_start = split_idx * kv_per_split;
  int kv_end = min(kv_start + kv_per_split, seq_len);
  fa_clip_kv_walk(kv_start, kv_end, q_first, br_size, causal, sliding_window,
                  BC_LOC);
  if (kv_start >= kv_end) {
    const int partial_base_empty =
        ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
    for (int br = 0; br < br_size; ++br) {
      M_partial[partial_base_empty + br * (H_q * kv_splits)] = -INFINITY;
      L_partial[partial_base_empty + br * (H_q * kv_splits)] = 0.0f;
      for (int d = t; d < HEAD_DIM; d += THREADS_PREFILL_LOC) {
        O_partial[(partial_base_empty + br * (H_q * kv_splits)) * HEAD_DIM +
                  d] = 0.0f;
      }
    }
    return;
  }

  const int stride_qo_tok = H_q * HEAD_DIM;
  const int stride_qo_h = HEAD_DIM;

  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  int8_t* sK = reinterpret_cast<int8_t*>(sQ + BR_PREFILL_LOC * HEAD_DIM);
  int8_t* sV = sK + BC_LOC * HEAD_DIM;
  float* sP = reinterpret_cast<float*>(sV + BC_LOC * HEAD_DIM);
  float* sM = sP + BC_LOC * BR_PREFILL_LOC;
  float* sL = sM + BR_PREFILL_LOC;
  float* sO = sL + BR_PREFILL_LOC;
  float* sKscales = sO + BR_PREFILL_LOC * HEAD_DIM;
  float* sVscales = sKscales + BC_LOC;

  {
    const half* Q_row =
        Q + (q_start_global * stride_qo_tok + h_q * stride_qo_h);
    for (int i = t; i < BR_PREFILL_LOC * HEAD_DIM; i += THREADS_PREFILL_LOC) {
      const int br = i / HEAD_DIM;
      const int d = i % HEAD_DIM;
      sQ[i] =
          (br < br_size) ? Q_row[br * stride_qo_tok + d] : __float2half(0.0f);
    }
  }
  __syncthreads();

  if (t < BR_PREFILL_LOC) {
    sM[t] = -INFINITY;
    sL[t] = 0.0f;
  }
  for (int i = t; i < BR_PREFILL_LOC * HEAD_DIM; i += THREADS_PREFILL_LOC) {
    sO[i] = 0.0f;
  }
  __syncthreads();

  for (int n = kv_start; n < kv_end; n += BC_LOC) {
    const int blk_size = min(BC_LOC, kv_end - n);

    for (int i = t; i < BC_LOC * HEAD_DIM; i += THREADS_PREFILL_LOC) {
      const int n_local = i / HEAD_DIM;
      const int d = i % HEAD_DIM;
      if (n_local < blk_size) {
        const int n_global = n + n_local;
        const int block_idx = seq_block_table[n_global / block_size];
        const int slot = n_global % block_size;
        const int d_sub = d / x_dim;
        const int x_idx = d % x_dim;
        const int8_t* k_ptr = key_cache + block_idx * stride_kc0 +
                              h_kv * stride_kc1 + d_sub * stride_kc2 +
                              slot * stride_kc3 + x_idx * stride_kc4;
        const int8_t* v_ptr = value_cache + block_idx * stride_vc0 +
                              h_kv * stride_vc1 + d_sub * stride_vc2 +
                              slot * stride_vc3 + x_idx * stride_vc4;
        sK[i] = *k_ptr;
        sV[i] = *v_ptr;
      }
    }
    for (int k = t; k < BC_LOC; k += THREADS_PREFILL_LOC) {
      if (k < blk_size) {
        const int n_global = n + k;
        sKscales[k] = k_scale_ptr[n_global * H_kv + h_kv];
        sVscales[k] = v_scale_ptr[n_global * H_kv + h_kv];
      } else {
        sKscales[k] = 1.0f;
        sVscales[k] = 1.0f;
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL_LOC * BC_LOC;
         idx += THREADS_PREFILL_LOC) {
      const int br = idx / BC_LOC;
      const int k = idx % BC_LOC;
      float acc = 0.0f;
      if (br < br_size && k < blk_size) {
        if (!fa_masked(q_first + br, n + k, causal, sliding_window)) {
          const float k_s = sKscales[k];
          const half* sQ_row = sQ + br * HEAD_DIM;
          const int8_t* sK_row = sK + k * HEAD_DIM;
#pragma unroll
          for (int w = 0; w < NDWORDS; ++w) {
            const int32_t k_packed =
                *reinterpret_cast<const int*>(&sK_row[w * 4]);
            const float kf0 = (float)(int8_t)(k_packed & 0xFF) * k_s;
            const float kf1 = (float)(int8_t)((k_packed >> 8) & 0xFF) * k_s;
            const float kf2 = (float)(int8_t)((k_packed >> 16) & 0xFF) * k_s;
            const float kf3 = (float)(int8_t)((k_packed >> 24) & 0xFF) * k_s;
            const half2 k01 =
                __halves2half2(__float2half_rn(kf0), __float2half_rn(kf1));
            const half2 k23 =
                __halves2half2(__float2half_rn(kf2), __float2half_rn(kf3));
            const half2 q01 =
                *reinterpret_cast<const half2*>(&sQ_row[w * 4 + 0]);
            const half2 q23 =
                *reinterpret_cast<const half2*>(&sQ_row[w * 4 + 2]);
            acc = fdot2(q01, k01, acc);
            acc = fdot2(q23, k23, acc);
          }
          sP[br * BC_LOC + k] = acc * scale;
        } else {
          sP[br * BC_LOC + k] = -INFINITY;
        }
      } else {
        sP[br * BC_LOC + k] = 0.0f;
      }
    }
    __syncthreads();

    if (t < BR_PREFILL_LOC && t < br_size) {
      float row_max = -INFINITY;
      for (int k = 0; k < blk_size; ++k) {
        row_max = fmaxf(row_max, sP[t * BC_LOC + k]);
      }
      if (row_max > -INFINITY) {
        float new_m = fmaxf(sM[t], row_max);
        float exp_diff = expf(sM[t] - new_m);
        float sum_p = 0.0f;
        for (int k = 0; k < blk_size; ++k) {
          sum_p += expf(sP[t * BC_LOC + k] - new_m);
        }
        sL[t] = exp_diff * sL[t] + sum_p;
        for (int d = 0; d < HEAD_DIM; ++d) {
          sO[t * HEAD_DIM + d] *= exp_diff;
        }
        sM[t] = new_m;
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_LOC + k] = expf(sP[t * BC_LOC + k] - new_m);
        }
      } else {
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_LOC + k] = 0.0f;
        }
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL_LOC * HEAD_DIM;
         idx += THREADS_PREFILL_LOC) {
      const int br = idx / HEAD_DIM;
      const int d = idx % HEAD_DIM;
      if (br < br_size) {
        float pv = 0.0f;
#pragma unroll
        for (int k = 0; k < BC_LOC; ++k) {
          if (k < blk_size) {
            float p_val = sP[br * BC_LOC + k];
            float v_val = (float)sV[k * HEAD_DIM + d] * sVscales[k];
            pv = fmaf(p_val, v_val, pv);
          }
        }
        sO[br * HEAD_DIM + d] += pv;
      }
    }
    __syncthreads();
  }

  const int partial_base =
      ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
  // Only real rows (br < br_size) are written (padding rows of the last
  // q_block have no partial-buffer slots allocated for them).
  if (t < br_size) {
    const int br = t;
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    M_partial[slot] = sM[br];
    L_partial[slot] = sL[br];
  }
  for (int br = 0; br < br_size; ++br) {
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    for (int d = t; d < HEAD_DIM; d += THREADS_PREFILL_LOC) {
      O_partial[slot * HEAD_DIM + d] = sO[br * HEAD_DIM + d];
    }
  }
}

// =====================================================================
// Public entry point
// =====================================================================

// Grow-only split-K workspaces (op-internal, see rdna2_scratch.cuh).
namespace {
Rdna2PersistBuf g_dec_Op, g_dec_Mp, g_dec_Lp;
Rdna2PersistBuf g_pref_Op, g_pref_Mp, g_pref_Lp;
// The int8 split-K prefill's own partials: sharing the fp16 ones made every
// int8 call regrow (retire) and overwrite the fp16 split-K workspaces.
Rdna2PersistBuf g_pref_i8_Op, g_pref_i8_Mp, g_pref_i8_Lp;
}  // namespace

// Test hook: the persistent O, M and L partial buffers (full capacity, 1-D)
// that the fp16 (int8 == false) or the int8 (int8 == true) split-K paged
// prefill allocates from; an unallocated buffer comes back empty.
std::vector<torch::Tensor> fa_rdna2_prefill_splitk_workspaces(bool int8) {
  const Rdna2PersistBuf* slots[3] = {&g_pref_Op, &g_pref_Mp, &g_pref_Lp};
  if (int8) {
    slots[0] = &g_pref_i8_Op;
    slots[1] = &g_pref_i8_Mp;
    slots[2] = &g_pref_i8_Lp;
  }
  std::vector<torch::Tensor> out;
  for (const Rdna2PersistBuf* b : slots) {
    out.push_back(b->buf.defined() ? b->buf : torch::empty({0}));
  }
  return out;
}

// Opt-in switch for fa_decode_paged_splitk_gqa_kernel_256 (read once).
static bool fa_gqa_decode_enabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("VLLM_FA_RDNA2_GQA_DECODE");
    return v != nullptr && v[0] == '1';
  }();
  return enabled;
}

// The entry points write the attention output straight into the caller's
// buffer: no staging tensor and no copy kernel afterwards.
static void fa_check_io(const torch::Tensor& Q, const torch::Tensor& out) {
  TORCH_CHECK(Q.is_contiguous(), "Q must be contiguous [num_tokens, H_q, D]");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == Q.scalar_type() &&
                  out.is_contiguous() && out.sizes() == Q.sizes(),
              "out must be a contiguous tensor with Q's dtype and shape");
}

// =====================================================================
// PAGED DECODE HOST WRAPPER
// =====================================================================
//
// Reads K/V from vLLM's paged KV cache (5D layout):
//   key_cache:   [num_blocks, H_kv, D/x, block_size, x]
//   value_cache: [num_blocks, H_kv, D/x, block_size, x]
//   block_table: [num_tokens, max_blocks] (int32)
//   seq_lens:    [num_tokens] (int32) — KV length per query token
//
// Output: O [num_tokens, H_q, D] fp16
void fa_rdna2_decode_paged(torch::Tensor Q, torch::Tensor key_cache,
                           torch::Tensor value_cache, torch::Tensor block_table,
                           torch::Tensor seq_lens, int64_t block_size,
                           int64_t kv_splits, int64_t sliding_window,
                           double scale, torch::Tensor out,
                           c10::optional<torch::Tensor> cu_query_lens) {
  TORCH_CHECK(Q.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda(),
              "Q/key_cache/value_cache must be on HIP device");
  TORCH_CHECK(block_table.is_cuda() && seq_lens.is_cuda(),
              "block_table and seq_lens must be on HIP device");
  TORCH_CHECK(Q.scalar_type() == torch::kHalf, "Q must be fp16");
  TORCH_CHECK(key_cache.scalar_type() == torch::kHalf,
              "key_cache must be fp16");
  TORCH_CHECK(value_cache.scalar_type() == torch::kHalf,
              "value_cache must be fp16");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32,
              "block_table must be int32");
  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32,
              "seq_lens must be int32");
  TORCH_CHECK(Q.dim() == 3, "Q must be [num_tokens, H_q, D]");
  TORCH_CHECK(key_cache.dim() == 5,
              "key_cache must be 5D [num_blocks, H_kv, D/x, block_size, x]");
  TORCH_CHECK(value_cache.dim() == 5, "value_cache must be 5D");
  TORCH_CHECK(Q.size(2) == 128 || Q.size(2) == 256, "D must be 128 or 256");
  TORCH_CHECK(key_cache.size(4) == value_cache.size(4), "x packing must match");
  TORCH_CHECK(key_cache.size(2) * key_cache.size(4) == (int64_t)Q.size(2),
              "D/x * x must equal D");
  TORCH_CHECK(kv_splits >= 1 && kv_splits <= MAX_SPLITS,
              "kv_splits must be in [1, 16]");
  fa_check_io(Q, out);
  // With cu_query_lens, seq_lens/block_table rows are per sequence and each
  // sequence contributes its last q_len positions as queries.
  const int* cu_ptr = nullptr;
  int num_seqs = 0;
  if (cu_query_lens.has_value() && cu_query_lens->defined()) {
    TORCH_CHECK(cu_query_lens->is_cuda() &&
                    cu_query_lens->scalar_type() == torch::kInt32 &&
                    cu_query_lens->dim() == 1 && cu_query_lens->size(0) >= 2,
                "cu_query_lens must be a [num_seqs + 1] int32 tensor");
    num_seqs = (int)cu_query_lens->size(0) - 1;
    TORCH_CHECK(seq_lens.size(0) >= num_seqs && block_table.size(0) >= num_seqs,
                "seq_lens/block_table need a row per sequence");
    cu_ptr = cu_query_lens->data_ptr<int>();
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int D = (int)Q.size(2);
  const int H_kv = key_cache.size(1);
  const int max_blocks = block_table.size(0) > 1 ? (int)block_table.stride(0)
                                                 : (int)block_table.size(1);
  const int x_dim = key_cache.size(4);
  TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
  const int kv_group_num = H_q / H_kv;

  auto float_opts =
      torch::TensorOptions().dtype(torch::kFloat32).device(Q.device());

  auto O_partial = rdna2_persist_empty(
      g_dec_Op, {num_tokens, H_q, (int)kv_splits, D}, float_opts);
  auto M_partial = rdna2_persist_empty(
      g_dec_Mp, {num_tokens, H_q, (int)kv_splits}, float_opts);
  auto L_partial = rdna2_persist_empty(
      g_dec_Lp, {num_tokens, H_q, (int)kv_splits}, float_opts);

  dim3 grid1(num_tokens, H_q, (int)kv_splits);

  if (D == 128) {
    constexpr int HEAD_DIM = 128;
    constexpr int THREADS = 128;
    dim3 block1(THREADS);
    size_t smem1 = HEAD_DIM * sizeof(half) +
                   BC * (HEAD_DIM + 8) * sizeof(half) * 2 + BC * sizeof(float) +
                   (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(reinterpret_cast<const void*>(
                            fa_decode_paged_splitk_kernel<half, false, false>),
                        hipFuncAttributeMaxDynamicSharedMemorySize, smem1);
    fa_decode_paged_splitk_kernel<half, false, false>
        <<<grid1, block1, smem1, stream.stream()>>>(
            (const half*)Q.data_ptr(), (const half*)key_cache.data_ptr(),
            (const half*)value_cache.data_ptr(),
            (const int*)block_table.data_ptr(), (const int*)seq_lens.data_ptr(),
            (int)key_cache.stride(0), (int)key_cache.stride(1),
            (int)key_cache.stride(2), (int)key_cache.stride(3),
            (int)key_cache.stride(4), (int)value_cache.stride(0),
            (int)value_cache.stride(1), (int)value_cache.stride(2),
            (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
            (int)block_size, x_dim, (float*)O_partial.data_ptr(),
            (float*)M_partial.data_ptr(), (float*)L_partial.data_ptr(),
            num_tokens, H_q, H_kv, (int)kv_splits, kv_group_num, scale,
            (int)sliding_window, 0.0f, 0.0f, nullptr, nullptr, cu_ptr,
            num_seqs);
  } else if (fa_gqa_decode_enabled() && (int64_t)num_tokens * H_kv >= 4 &&
             x_dim == 8 && kv_group_num > 1 && kv_group_num <= GQA_MAX_G &&
             (block_size & 7) == 0 && key_cache.stride(4) == 1 &&
             value_cache.stride(3) == 1) {
    // Opt-in: VLLM_FA_RDNA2_GQA_DECODE=1 (the launcher sets it for
    // ATTN=fa). It was switched off on 2026-09-09 after garbage in mixed
    // batches with n_dec>=2. That report does not reproduce on this
    // kernel: docs/rdna2/fa-gqa-decode-validation-2026-11-11.md.
    // GQA decode: one CTA per (token, kv-head, split) for the whole group.
    // Requires G = H_q/H_kv in (1, GQA_MAX_G]; G==1 is the per-head kernel.
    dim3 grid_gqa(num_tokens, H_kv, (int)kv_splits);
    dim3 block_gqa(256);
    size_t smem_gqa = GQA_MAX_G * 256 * sizeof(half) +
                      2 * (size_t)GQA_BC * GQA_DSK * sizeof(half) +
                      GQA_MAX_G * GQA_BC * sizeof(float) +
                      2 * GQA_MAX_G * sizeof(float);
    hipFuncSetAttribute(
        reinterpret_cast<const void*>(fa_decode_paged_splitk_gqa_kernel_256),
        hipFuncAttributeMaxDynamicSharedMemorySize, smem_gqa);
    fa_decode_paged_splitk_gqa_kernel_256<<<grid_gqa, block_gqa, smem_gqa,
                                            stream.stream()>>>(
        (const half*)Q.data_ptr(), (const half*)key_cache.data_ptr(),
        (const half*)value_cache.data_ptr(), (const int*)block_table.data_ptr(),
        (const int*)seq_lens.data_ptr(), (int)key_cache.stride(0),
        (int)key_cache.stride(1), (int)key_cache.stride(2),
        (int)key_cache.stride(3), (int)value_cache.stride(0),
        (int)value_cache.stride(1), (int)value_cache.stride(2),
        (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
        (int)block_size, (float*)O_partial.data_ptr(),
        (float*)M_partial.data_ptr(), (float*)L_partial.data_ptr(), num_tokens,
        H_q, H_kv, (int)kv_splits, scale, (int)sliding_window, cu_ptr,
        num_seqs);
  } else {
    constexpr int HEAD_DIM = 256;
    constexpr int THREADS = 256;
    constexpr int BC_LOC = BC_256;
    dim3 block1(THREADS);
    size_t smem1 = HEAD_DIM * sizeof(half) +
                   BC_LOC * (HEAD_DIM + 8) * sizeof(half) * 2 +
                   BC_LOC * sizeof(float) + (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(
        reinterpret_cast<const void*>(
            fa_decode_paged_splitk_kernel_256<half, false, false>),
        hipFuncAttributeMaxDynamicSharedMemorySize, smem1);
    fa_decode_paged_splitk_kernel_256<half, false, false>
        <<<grid1, block1, smem1, stream.stream()>>>(
            (const half*)Q.data_ptr(), (const half*)key_cache.data_ptr(),
            (const half*)value_cache.data_ptr(),
            (const int*)block_table.data_ptr(), (const int*)seq_lens.data_ptr(),
            (int)key_cache.stride(0), (int)key_cache.stride(1),
            (int)key_cache.stride(2), (int)key_cache.stride(3),
            (int)key_cache.stride(4), (int)value_cache.stride(0),
            (int)value_cache.stride(1), (int)value_cache.stride(2),
            (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
            (int)block_size, x_dim, (float*)O_partial.data_ptr(),
            (float*)M_partial.data_ptr(), (float*)L_partial.data_ptr(),
            num_tokens, H_q, H_kv, (int)kv_splits, kv_group_num, scale,
            (int)sliding_window, 0.0f, 0.0f, nullptr, nullptr, cu_ptr,
            num_seqs);
  }
  hipError_t err1 = hipGetLastError();
  TORCH_CHECK(err1 == hipSuccess,
              "fa_rdna2 paged splitk launch failed: ", hipGetErrorString(err1),
              " (grid=", grid1.x, ",", grid1.y, ",", grid1.z, ")");

  // Combine kernel — same as contiguous case, just `B` → `num_tokens`.
  dim3 grid2(num_tokens, H_q);
  dim3 block2(D);  // one thread per output dim element
  size_t smem2 = (3 * (int)kv_splits + 1) * sizeof(float);
  fa_decode_combine_kernel<<<grid2, block2, smem2, stream.stream()>>>(
      (const float*)O_partial.data_ptr(), (const float*)M_partial.data_ptr(),
      (const float*)L_partial.data_ptr(), (half*)out.data_ptr(), num_tokens,
      H_q, (int)kv_splits, D);
  hipError_t err2 = hipGetLastError();
  TORCH_CHECK(err2 == hipSuccess, "fa_rdna2 paged combine launch failed: ",
              hipGetErrorString(err2));
}

// =====================================================================
// PAGED DECODE HOST WRAPPER (FP8 KV CACHE)
// =====================================================================
//
// Same decode kernel as fa_rdna2_decode_paged but reads K/V from an
// fp8-e4m3 KV cache (uint8 storage) and dequantizes fp8->fp16 inline at
// the KV load point inside the kernel, applying the per-tensor scales.
// No Python/Triton dequant pass and no memory copy: the fp8 cache is read
// directly and dequantized into the fp16 shared-memory tile.
//
torch::Tensor fa_rdna2_decode_paged_fp8(
    torch::Tensor Q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor block_table, torch::Tensor seq_lens, int64_t block_size,
    int64_t kv_splits, int64_t sliding_window, double k_scale, double v_scale) {
  TORCH_CHECK(Q.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda(),
              "Q/key_cache/value_cache must be on HIP device");
  TORCH_CHECK(block_table.is_cuda() && seq_lens.is_cuda(),
              "block_table and seq_lens must be on HIP device");
  TORCH_CHECK(Q.scalar_type() == torch::kHalf, "Q must be fp16");
  TORCH_CHECK(key_cache.scalar_type() == torch::kUInt8,
              "fp8 key_cache must be uint8");
  TORCH_CHECK(value_cache.scalar_type() == torch::kUInt8,
              "fp8 value_cache must be uint8");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32,
              "block_table must be int32");
  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32,
              "seq_lens must be int32");
  TORCH_CHECK(Q.dim() == 3, "Q must be [num_tokens, H_q, D]");
  TORCH_CHECK(key_cache.dim() == 5,
              "key_cache must be 5D [num_blocks, H_kv, D/x, block_size, x]");
  TORCH_CHECK(value_cache.dim() == 5, "value_cache must be 5D");
  TORCH_CHECK(Q.size(2) == 128 || Q.size(2) == 256, "D must be 128 or 256");
  TORCH_CHECK(key_cache.size(4) == value_cache.size(4), "x packing must match");
  TORCH_CHECK(key_cache.size(2) * key_cache.size(4) == (int64_t)Q.size(2),
              "D/x * x must equal D");
  TORCH_CHECK(kv_splits >= 1 && kv_splits <= MAX_SPLITS,
              "kv_splits must be in [1, 16]");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int D = (int)Q.size(2);
  const int H_kv = key_cache.size(1);
  const int max_blocks = block_table.size(0) > 1 ? (int)block_table.stride(0)
                                                 : (int)block_table.size(1);
  const int x_dim = key_cache.size(4);
  TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
  const int kv_group_num = H_q / H_kv;
  const float scale = 1.0f / sqrtf((float)D);

  auto float_opts =
      torch::TensorOptions().dtype(torch::kFloat32).device(Q.device());
  auto half_opts =
      torch::TensorOptions().dtype(torch::kHalf).device(Q.device());

  auto O_partial = rdna2_persist_zeros(
      g_dec_Op, {num_tokens, H_q, (int)kv_splits, D}, float_opts);
  auto M_partial = rdna2_persist_zeros(
      g_dec_Mp, {num_tokens, H_q, (int)kv_splits}, float_opts);
  auto L_partial = rdna2_persist_zeros(
      g_dec_Lp, {num_tokens, H_q, (int)kv_splits}, float_opts);
  // The returned attention output must be a fresh tensor: callers (and
  // torch.compile, which treats op outputs as new storage) can hold it while
  // the next layer's attention runs.
  auto O = torch::zeros({num_tokens, H_q, D}, half_opts);

  dim3 grid1(num_tokens, H_q, (int)kv_splits);
  const float reduction_bytes =
      (float)((D + D + D) * sizeof(float) + D * sizeof(float) * 2 +
              D * sizeof(float));
  (void)reduction_bytes;

  if (D == 128) {
    constexpr int HEAD_DIM = 128;
    constexpr int THREADS = 128;
    dim3 block1(THREADS);
    size_t smem1 = HEAD_DIM * sizeof(half) +
                   BC * (HEAD_DIM + 8) * sizeof(half) * 2 + BC * sizeof(float) +
                   (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(
        reinterpret_cast<const void*>(
            fa_decode_paged_splitk_kernel<uint8_t, true, false>),
        hipFuncAttributeMaxDynamicSharedMemorySize, smem1);
    fa_decode_paged_splitk_kernel<uint8_t, true, false>
        <<<grid1, block1, smem1, stream.stream()>>>(
            (const half*)Q.data_ptr(), (const uint8_t*)key_cache.data_ptr(),
            (const uint8_t*)value_cache.data_ptr(),
            (const int*)block_table.data_ptr(), (const int*)seq_lens.data_ptr(),
            (int)key_cache.stride(0), (int)key_cache.stride(1),
            (int)key_cache.stride(2), (int)key_cache.stride(3),
            (int)key_cache.stride(4), (int)value_cache.stride(0),
            (int)value_cache.stride(1), (int)value_cache.stride(2),
            (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
            (int)block_size, x_dim, (float*)O_partial.data_ptr(),
            (float*)M_partial.data_ptr(), (float*)L_partial.data_ptr(),
            num_tokens, H_q, H_kv, (int)kv_splits, kv_group_num, scale,
            (int)sliding_window, (float)k_scale, (float)v_scale, nullptr,
            nullptr, nullptr, 0);
  } else {
    constexpr int HEAD_DIM = 256;
    constexpr int THREADS = 256;
    constexpr int BC_LOC = BC_256;
    dim3 block1(THREADS);
    size_t smem1 = HEAD_DIM * sizeof(half) +
                   BC_LOC * (HEAD_DIM + 8) * sizeof(half) * 2 +
                   BC_LOC * sizeof(float) + (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(
        reinterpret_cast<const void*>(
            fa_decode_paged_splitk_kernel_256<uint8_t, true, false>),
        hipFuncAttributeMaxDynamicSharedMemorySize, smem1);
    fa_decode_paged_splitk_kernel_256<uint8_t, true, false>
        <<<grid1, block1, smem1, stream.stream()>>>(
            (const half*)Q.data_ptr(), (const uint8_t*)key_cache.data_ptr(),
            (const uint8_t*)value_cache.data_ptr(),
            (const int*)block_table.data_ptr(), (const int*)seq_lens.data_ptr(),
            (int)key_cache.stride(0), (int)key_cache.stride(1),
            (int)key_cache.stride(2), (int)key_cache.stride(3),
            (int)key_cache.stride(4), (int)value_cache.stride(0),
            (int)value_cache.stride(1), (int)value_cache.stride(2),
            (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
            (int)block_size, x_dim, (float*)O_partial.data_ptr(),
            (float*)M_partial.data_ptr(), (float*)L_partial.data_ptr(),
            num_tokens, H_q, H_kv, (int)kv_splits, kv_group_num, scale,
            (int)sliding_window, (float)k_scale, (float)v_scale, nullptr,
            nullptr, nullptr, 0);
  }
  hipError_t err1 = hipGetLastError();
  TORCH_CHECK(err1 == hipSuccess, "fa_rdna2 paged splitk (fp8) launch failed: ",
              hipGetErrorString(err1), " (grid=", grid1.x, ",", grid1.y, ",",
              grid1.z, ")");

  dim3 grid2(num_tokens, H_q);
  dim3 block2(D);  // one thread per output dim element
  size_t smem2 = (3 * (int)kv_splits + 1) * sizeof(float);
  fa_decode_combine_kernel<<<grid2, block2, smem2, stream.stream()>>>(
      (const float*)O_partial.data_ptr(), (const float*)M_partial.data_ptr(),
      (const float*)L_partial.data_ptr(), (half*)O.data_ptr(), num_tokens, H_q,
      (int)kv_splits, D);
  hipError_t err2 = hipGetLastError();
  TORCH_CHECK(
      err2 == hipSuccess,
      "fa_rdna2 paged combine (fp8) launch failed: ", hipGetErrorString(err2));

  return O;
}

// =====================================================================
// PAGED PREFILL HOST WRAPPER
// =====================================================================
//
// Reads K/V from vLLM's paged KV cache (5D layout):
//   key_cache:   [num_blocks, H_kv, D/x, block_size, x]
//   value_cache: [num_blocks, H_kv, D/x, block_size, x]  (after reinterp)
//   block_table: [num_tokens, max_blocks] (int32) — per-token block indices
//   seq_lens:    [num_tokens] (int32) — KV length per query token
//   Q:           [num_tokens, H_q, D] fp16 query tensor (Br > 1 for prefill)
//
// Output: O [num_tokens, H_q, D] fp16 attention output
//
// Supports HEAD_DIM=128 and HEAD_DIM=256.
//
void fa_rdna2_prefill_paged_varlen(torch::Tensor Q, torch::Tensor key_cache,
                                   torch::Tensor value_cache,
                                   torch::Tensor block_table,
                                   torch::Tensor cu_query_lens,
                                   torch::Tensor seq_lens, int64_t block_size,
                                   int64_t causal, int64_t sliding_window,
                                   double scale, torch::Tensor out) {
  TORCH_CHECK(Q.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda(),
              "Q/key_cache/value_cache must be on HIP device");
  TORCH_CHECK(
      block_table.is_cuda() && cu_query_lens.is_cuda() && seq_lens.is_cuda(),
      "block_table/cu_query_lens/seq_lens must be on HIP device");
  TORCH_CHECK(Q.scalar_type() == torch::kHalf, "Q must be fp16");
  TORCH_CHECK(key_cache.scalar_type() == torch::kHalf,
              "key_cache must be fp16");
  TORCH_CHECK(value_cache.scalar_type() == torch::kHalf,
              "value_cache must be fp16");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32,
              "block_table must be int32");
  TORCH_CHECK(cu_query_lens.scalar_type() == torch::kInt32,
              "cu_query_lens must be int32");
  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32,
              "seq_lens must be int32");
  TORCH_CHECK(Q.dim() == 3, "Q must be [num_tokens, H_q, D]");
  TORCH_CHECK(key_cache.dim() == 5, "key_cache must be 5D");
  TORCH_CHECK(value_cache.dim() == 5, "value_cache must be 5D");
  TORCH_CHECK(Q.size(2) == 128 || Q.size(2) == 256, "D must be 128 or 256");
  TORCH_CHECK(key_cache.size(4) == value_cache.size(4), "x packing must match");
  TORCH_CHECK(key_cache.size(2) * key_cache.size(4) == (int64_t)Q.size(2),
              "D/x * x must equal D");
  TORCH_CHECK(block_table.dim() == 2,
              "block_table must be [num_seqs, max_blocks]");
  fa_check_io(Q, out);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int D = (int)Q.size(2);
  const int H_kv = key_cache.size(1);
  const int max_blocks = block_table.size(0) > 1 ? (int)block_table.stride(0)
                                                 : (int)block_table.size(1);
  const int x_dim = key_cache.size(4);
  const int num_seqs = seq_lens.size(0);
  TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
  const int kv_group_num = H_q / H_kv;
  TORCH_CHECK(num_tokens > 0, "num_tokens must be > 0");
  TORCH_CHECK(num_seqs > 0, "num_seqs must be > 0");
  TORCH_CHECK(cu_query_lens.size(0) >= (int64_t)num_seqs + 1,
              "cu_query_lens must be at least [num_seqs+1]");

  // Grid: (max_q_blocks_per_seq, H_q, num_seqs). max_q_blocks_per_seq must
  // be large enough for the longest sequence's query blocks. We compute it
  // from the maximum per-sequence query length derived from cu_query_lens
  // and seq_lens (the max is stored implicitly in cu_query_lens[num_seqs]).
  // For simplicity we use ceil(num_tokens / BR_PREFILL) which is an upper
  // bound — some CTAs will early-exit when q_block >= seq_query_len.
  const int max_q_blocks = (num_tokens + BR_PREFILL - 1) / BR_PREFILL;

  if (D == 128) {
    constexpr int HEAD_DIM = 128;
    constexpr int THREADS = 128;
    dim3 grid(max_q_blocks, H_q, num_seqs);
    dim3 block(THREADS);
    size_t smem =
        BR_PREFILL * HEAD_DIM * sizeof(half) +
        BC * HEAD_DIM * sizeof(half) * 2 + BC * BR_PREFILL * sizeof(float) +
        BR_PREFILL * sizeof(float) * 3 + BR_PREFILL * HEAD_DIM * sizeof(float) +
        (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(reinterpret_cast<const void*>(
                            fa_prefill_paged_varlen_kernel_128<half, false>),
                        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_prefill_paged_varlen_kernel_128<half, false>
        <<<grid, block, smem, stream.stream()>>>(
            (const half*)Q.data_ptr(), (const half*)key_cache.data_ptr(),
            (const half*)value_cache.data_ptr(),
            (const int*)block_table.data_ptr(),
            (const int*)cu_query_lens.data_ptr(),
            (const int*)seq_lens.data_ptr(), (int)key_cache.stride(0),
            (int)key_cache.stride(1), (int)key_cache.stride(2),
            (int)key_cache.stride(3), (int)key_cache.stride(4),
            (int)value_cache.stride(0), (int)value_cache.stride(1),
            (int)value_cache.stride(2), (int)value_cache.stride(3),
            (int)value_cache.stride(4), max_blocks, (int)block_size, x_dim,
            num_seqs, (half*)out.data_ptr(), H_q, H_kv, kv_group_num, scale,
            (int)causal, (int)sliding_window, 0.0f, 0.0f);
  } else {
    constexpr int HEAD_DIM = 256;
    constexpr int THREADS = 256;
    constexpr int BC_LOC = BC_256;
    dim3 grid(max_q_blocks, H_q, num_seqs);
    dim3 block(THREADS);
    size_t smem = BR_PREFILL * HEAD_DIM * sizeof(half) +
                  BC_LOC * (HEAD_DIM + 8) * sizeof(half) * 2 +
                  BC_LOC * BR_PREFILL * sizeof(float) +
                  BR_PREFILL * sizeof(float) * 3 +
                  BR_PREFILL * HEAD_DIM * sizeof(float) +
                  (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(reinterpret_cast<const void*>(
                            fa_prefill_paged_varlen_kernel_256<half, false>),
                        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_prefill_paged_varlen_kernel_256<half, false>
        <<<grid, block, smem, stream.stream()>>>(
            (const half*)Q.data_ptr(), (const half*)key_cache.data_ptr(),
            (const half*)value_cache.data_ptr(),
            (const int*)block_table.data_ptr(),
            (const int*)cu_query_lens.data_ptr(),
            (const int*)seq_lens.data_ptr(), (int)key_cache.stride(0),
            (int)key_cache.stride(1), (int)key_cache.stride(2),
            (int)key_cache.stride(3), (int)key_cache.stride(4),
            (int)value_cache.stride(0), (int)value_cache.stride(1),
            (int)value_cache.stride(2), (int)value_cache.stride(3),
            (int)value_cache.stride(4), max_blocks, (int)block_size, x_dim,
            num_seqs, (half*)out.data_ptr(), H_q, H_kv, kv_group_num, scale,
            (int)causal, (int)sliding_window, 0.0f, 0.0f);
  }
  hipError_t err = hipGetLastError();
  TORCH_CHECK(
      err == hipSuccess,
      "fa_rdna2 paged prefill varlen launch failed: ", hipGetErrorString(err));
}

// =====================================================================
// PAGED PREFILL HOST WRAPPER (FP8 KV CACHE)
// =====================================================================
//
// Same prefill kernel as fa_rdna2_prefill_paged_varlen but reads K/V from
// an fp8-e4m3 KV cache (uint8 storage) with inline fp8->fp16 dequant at
// the KV load point. Per-tensor k_scale/v_scale applied in-kernel.
// Only HEAD_DIM 128/256 via the primary varlen kernel; the short and
// split-k variants are fp16-only.
//
torch::Tensor fa_rdna2_prefill_paged_varlen_fp8(
    torch::Tensor Q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor block_table, torch::Tensor cu_query_lens,
    torch::Tensor seq_lens, int64_t block_size, int64_t causal,
    int64_t sliding_window, double k_scale, double v_scale) {
  TORCH_CHECK(Q.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda(),
              "Q/key_cache/value_cache must be on HIP device");
  TORCH_CHECK(
      block_table.is_cuda() && cu_query_lens.is_cuda() && seq_lens.is_cuda(),
      "block_table/cu_query_lens/seq_lens must be on HIP device");
  TORCH_CHECK(Q.scalar_type() == torch::kHalf, "Q must be fp16");
  TORCH_CHECK(key_cache.scalar_type() == torch::kUInt8,
              "fp8 key_cache must be uint8");
  TORCH_CHECK(value_cache.scalar_type() == torch::kUInt8,
              "fp8 value_cache must be uint8");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32,
              "block_table must be int32");
  TORCH_CHECK(cu_query_lens.scalar_type() == torch::kInt32,
              "cu_query_lens must be int32");
  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32,
              "seq_lens must be int32");
  TORCH_CHECK(Q.dim() == 3, "Q must be [num_tokens, H_q, D]");
  TORCH_CHECK(key_cache.dim() == 5, "key_cache must be 5D");
  TORCH_CHECK(value_cache.dim() == 5, "value_cache must be 5D");
  TORCH_CHECK(Q.size(2) == 128 || Q.size(2) == 256, "D must be 128 or 256");
  TORCH_CHECK(key_cache.size(4) == value_cache.size(4), "x packing must match");
  TORCH_CHECK(key_cache.size(2) * key_cache.size(4) == (int64_t)Q.size(2),
              "D/x * x must equal D");
  TORCH_CHECK(block_table.dim() == 2,
              "block_table must be [num_seqs, max_blocks]");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int D = (int)Q.size(2);
  const int H_kv = key_cache.size(1);
  const int max_blocks = block_table.size(0) > 1 ? (int)block_table.stride(0)
                                                 : (int)block_table.size(1);
  const int x_dim = key_cache.size(4);
  const int num_seqs = seq_lens.size(0);
  TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
  const int kv_group_num = H_q / H_kv;
  const float scale = 1.0f / sqrtf((float)D);
  TORCH_CHECK(num_tokens > 0, "num_tokens must be > 0");
  TORCH_CHECK(num_seqs > 0, "num_seqs must be > 0");
  TORCH_CHECK(cu_query_lens.size(0) >= (int64_t)num_seqs + 1,
              "cu_query_lens must be at least [num_seqs+1]");

  auto half_opts =
      torch::TensorOptions().dtype(torch::kHalf).device(Q.device());
  // Fresh output; see fa_rdna2_decode_paged_fp8.
  auto O = torch::zeros({num_tokens, H_q, D}, half_opts);

  const int max_q_blocks = (num_tokens + BR_PREFILL - 1) / BR_PREFILL;

  if (D == 128) {
    constexpr int HEAD_DIM = 128;
    constexpr int THREADS = 128;
    dim3 grid(max_q_blocks, H_q, num_seqs);
    dim3 block(THREADS);
    size_t smem =
        BR_PREFILL * HEAD_DIM * sizeof(half) +
        BC * HEAD_DIM * sizeof(half) * 2 + BC * BR_PREFILL * sizeof(float) +
        BR_PREFILL * sizeof(float) * 3 + BR_PREFILL * HEAD_DIM * sizeof(float) +
        (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(reinterpret_cast<const void*>(
                            fa_prefill_paged_varlen_kernel_128<uint8_t, true>),
                        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_prefill_paged_varlen_kernel_128<uint8_t, true>
        <<<grid, block, smem, stream.stream()>>>(
            (const half*)Q.data_ptr(), (const uint8_t*)key_cache.data_ptr(),
            (const uint8_t*)value_cache.data_ptr(),
            (const int*)block_table.data_ptr(),
            (const int*)cu_query_lens.data_ptr(),
            (const int*)seq_lens.data_ptr(), (int)key_cache.stride(0),
            (int)key_cache.stride(1), (int)key_cache.stride(2),
            (int)key_cache.stride(3), (int)key_cache.stride(4),
            (int)value_cache.stride(0), (int)value_cache.stride(1),
            (int)value_cache.stride(2), (int)value_cache.stride(3),
            (int)value_cache.stride(4), max_blocks, (int)block_size, x_dim,
            num_seqs, (half*)O.data_ptr(), H_q, H_kv, kv_group_num, scale,
            (int)causal, (int)sliding_window, (float)k_scale, (float)v_scale);
  } else {
    constexpr int HEAD_DIM = 256;
    constexpr int THREADS = 256;
    constexpr int BC_LOC = BC_256;
    dim3 grid(max_q_blocks, H_q, num_seqs);
    dim3 block(THREADS);
    size_t smem = BR_PREFILL * HEAD_DIM * sizeof(half) +
                  BC_LOC * (HEAD_DIM + 8) * sizeof(half) * 2 +
                  BC_LOC * BR_PREFILL * sizeof(float) +
                  BR_PREFILL * sizeof(float) * 3 +
                  BR_PREFILL * HEAD_DIM * sizeof(float) +
                  (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(reinterpret_cast<const void*>(
                            fa_prefill_paged_varlen_kernel_256<uint8_t, true>),
                        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_prefill_paged_varlen_kernel_256<uint8_t, true>
        <<<grid, block, smem, stream.stream()>>>(
            (const half*)Q.data_ptr(), (const uint8_t*)key_cache.data_ptr(),
            (const uint8_t*)value_cache.data_ptr(),
            (const int*)block_table.data_ptr(),
            (const int*)cu_query_lens.data_ptr(),
            (const int*)seq_lens.data_ptr(), (int)key_cache.stride(0),
            (int)key_cache.stride(1), (int)key_cache.stride(2),
            (int)key_cache.stride(3), (int)key_cache.stride(4),
            (int)value_cache.stride(0), (int)value_cache.stride(1),
            (int)value_cache.stride(2), (int)value_cache.stride(3),
            (int)value_cache.stride(4), max_blocks, (int)block_size, x_dim,
            num_seqs, (half*)O.data_ptr(), H_q, H_kv, kv_group_num, scale,
            (int)causal, (int)sliding_window, (float)k_scale, (float)v_scale);
  }
  hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess,
              "fa_rdna2 paged prefill varlen (fp8) launch failed: ",
              hipGetErrorString(err));
  return O;
}

// Sub-4096 optimized varlen prefill host wrapper (HEAD_DIM=128 only).
// Uses BR_PREFILL=32, THREADS_PREFILL=256 for better grid utilization
// at short sequence lengths. Only valid for D=128; for D=256 the caller
// should use fa_rdna2_prefill_paged_varlen with the >=4096 path.
void fa_rdna2_prefill_paged_varlen_short(
    torch::Tensor Q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor block_table, torch::Tensor cu_query_lens,
    torch::Tensor seq_lens, int64_t block_size, int64_t causal,
    int64_t sliding_window, double scale, torch::Tensor out) {
  TORCH_CHECK(Q.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda(),
              "Q/key_cache/value_cache must be on HIP device");
  TORCH_CHECK(
      block_table.is_cuda() && cu_query_lens.is_cuda() && seq_lens.is_cuda(),
      "block_table/cu_query_lens/seq_lens must be on HIP device");
  TORCH_CHECK(Q.scalar_type() == torch::kHalf, "Q must be fp16");
  TORCH_CHECK(key_cache.scalar_type() == torch::kHalf,
              "key_cache must be fp16");
  TORCH_CHECK(value_cache.scalar_type() == torch::kHalf,
              "value_cache must be fp16");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32,
              "block_table must be int32");
  TORCH_CHECK(cu_query_lens.scalar_type() == torch::kInt32,
              "cu_query_lens must be int32");
  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32,
              "seq_lens must be int32");
  TORCH_CHECK(Q.dim() == 3, "Q must be [num_tokens, H_q, D]");
  TORCH_CHECK(key_cache.dim() == 5, "key_cache must be 5D");
  TORCH_CHECK(value_cache.dim() == 5, "value_cache must be 5D");
  TORCH_CHECK(Q.size(2) == 128, "D must be 128 for short variant");
  fa_check_io(Q, out);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int H_kv = key_cache.size(1);
  const int max_blocks = block_table.size(0) > 1 ? (int)block_table.stride(0)
                                                 : (int)block_table.size(1);
  const int x_dim = key_cache.size(4);
  const int num_seqs = seq_lens.size(0);
  TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
  const int kv_group_num = H_q / H_kv;
  TORCH_CHECK(num_tokens > 0, "num_tokens must be > 0");
  TORCH_CHECK(num_seqs > 0, "num_seqs must be > 0");
  TORCH_CHECK(cu_query_lens.size(0) >= (int64_t)num_seqs + 1,
              "cu_query_lens must be at least [num_seqs+1]");

  constexpr int BR_PREFILL = 32;
  constexpr int HEAD_DIM = 128;
  constexpr int BC = 32;
  constexpr int THREADS = 256;

  const int max_q_blocks = (num_tokens + BR_PREFILL - 1) / BR_PREFILL;
  dim3 grid(max_q_blocks, H_q, num_seqs);
  dim3 block(THREADS);
  size_t smem =
      BR_PREFILL * HEAD_DIM * sizeof(half) + BC * HEAD_DIM * sizeof(half) * 2 +
      BC * BR_PREFILL * sizeof(float) + BR_PREFILL * sizeof(float) * 3 +
      BR_PREFILL * HEAD_DIM * sizeof(float) +
      (THREADS / 32 + 1) * sizeof(float);
  hipFuncSetAttribute(
      reinterpret_cast<const void*>(fa_prefill_paged_varlen_kernel_128_short),
      hipFuncAttributeMaxDynamicSharedMemorySize, smem);
  fa_prefill_paged_varlen_kernel_128_short<<<grid, block, smem,
                                             stream.stream()>>>(
      (const half*)Q.data_ptr(), (const half*)key_cache.data_ptr(),
      (const half*)value_cache.data_ptr(), (const int*)block_table.data_ptr(),
      (const int*)cu_query_lens.data_ptr(), (const int*)seq_lens.data_ptr(),
      (int)key_cache.stride(0), (int)key_cache.stride(1),
      (int)key_cache.stride(2), (int)key_cache.stride(3),
      (int)key_cache.stride(4), (int)value_cache.stride(0),
      (int)value_cache.stride(1), (int)value_cache.stride(2),
      (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
      (int)block_size, x_dim, num_seqs, (half*)out.data_ptr(), H_q, H_kv,
      kv_group_num, scale, (int)causal, (int)sliding_window);

  hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess,
              "fa_rdna2 paged prefill varlen short launch failed: ",
              hipGetErrorString(err));
}

// Split-K paged prefill varlen host wrapper.
// Partitions the KV sequence across kv_splits CTAs, each producing
// partial O/M/L. A reduction kernel combines them into the final O.
void fa_rdna2_prefill_paged_varlen_splitk(
    torch::Tensor Q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor block_table, torch::Tensor cu_query_lens,
    torch::Tensor seq_lens, int64_t block_size, int64_t causal,
    int64_t kv_splits, int64_t sliding_window, double scale,
    torch::Tensor out) {
  TORCH_CHECK(Q.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda(),
              "Q/key_cache/value_cache must be on HIP device");
  TORCH_CHECK(
      block_table.is_cuda() && cu_query_lens.is_cuda() && seq_lens.is_cuda(),
      "block_table/cu_query_lens/seq_lens must be on HIP device");
  TORCH_CHECK(Q.scalar_type() == torch::kHalf, "Q must be fp16");
  TORCH_CHECK(key_cache.scalar_type() == torch::kHalf,
              "key_cache must be fp16");
  TORCH_CHECK(value_cache.scalar_type() == torch::kHalf,
              "value_cache must be fp16");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32,
              "block_table must be int32");
  TORCH_CHECK(cu_query_lens.scalar_type() == torch::kInt32,
              "cu_query_lens must be int32");
  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32,
              "seq_lens must be int32");
  TORCH_CHECK(Q.dim() == 3, "Q must be [num_tokens, H_q, D]");
  TORCH_CHECK(key_cache.dim() == 5, "key_cache must be 5D");
  TORCH_CHECK(value_cache.dim() == 5, "value_cache must be 5D");
  TORCH_CHECK(Q.size(2) == 128 || Q.size(2) == 256, "D must be 128 or 256");
  TORCH_CHECK(key_cache.size(4) == value_cache.size(4), "x packing must match");
  TORCH_CHECK(key_cache.size(2) * key_cache.size(4) == (int64_t)Q.size(2),
              "D/x * x must equal D");
  TORCH_CHECK(block_table.dim() == 2,
              "block_table must be [num_seqs, max_blocks]");
  TORCH_CHECK(kv_splits >= 1 && kv_splits <= MAX_SPLITS,
              "kv_splits must be in [1, 16]");
  fa_check_io(Q, out);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int D = (int)Q.size(2);
  const int H_kv = key_cache.size(1);
  const int max_blocks = block_table.size(0) > 1 ? (int)block_table.stride(0)
                                                 : (int)block_table.size(1);
  const int x_dim = key_cache.size(4);
  const int num_seqs = seq_lens.size(0);
  TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
  const int kv_group_num = H_q / H_kv;
  TORCH_CHECK(num_tokens > 0, "num_tokens must be > 0");
  TORCH_CHECK(num_seqs > 0, "num_seqs must be > 0");
  TORCH_CHECK(cu_query_lens.size(0) >= (int64_t)num_seqs + 1,
              "cu_query_lens must be at least [num_seqs+1]");

  auto float_opts =
      torch::TensorOptions().dtype(torch::kFloat32).device(Q.device());
  // Partial layout: [N, H_q, kv_splits, D] — each query token owns one
  // slot per (head, kv_split). The splitk kernel indexes
  //   ((token_idx * H_q + h_q) * kv_splits + split) * D + t
  // which matches this layout. (The earlier [N, H_q, BR_PREFILL, kv_splits,
  // D] shape allocated BR_PREFILL extra rows per token, wasting
  // BR_PREFILL x memory and OOM-ing at 16k prefill with cudagraphs.)
  auto O_partial = rdna2_persist_empty(
      g_pref_Op, {num_tokens, H_q, (int)kv_splits, D}, float_opts);
  auto M_partial = rdna2_persist_empty(
      g_pref_Mp, {num_tokens, H_q, (int)kv_splits}, float_opts);
  auto L_partial = rdna2_persist_empty(
      g_pref_Lp, {num_tokens, H_q, (int)kv_splits}, float_opts);

  const int max_q_blocks = (num_tokens + BR_PREFILL - 1) / BR_PREFILL;

  if (D == 128) {
    constexpr int HEAD_DIM = 128;
    constexpr int THREADS = 128;
    dim3 grid(max_q_blocks, H_q, num_seqs * (int)kv_splits);
    dim3 block(THREADS);
    size_t smem =
        BR_PREFILL * HEAD_DIM * sizeof(half) +
        BC * HEAD_DIM * sizeof(half) * 2 + BC * BR_PREFILL * sizeof(float) +
        BR_PREFILL * sizeof(float) * 3 + BR_PREFILL * HEAD_DIM * sizeof(float) +
        (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(reinterpret_cast<const void*>(
                            fa_prefill_paged_varlen_splitk_kernel_128),
                        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_prefill_paged_varlen_splitk_kernel_128<<<grid, block, smem,
                                                stream.stream()>>>(
        (const half*)Q.data_ptr(), (const half*)key_cache.data_ptr(),
        (const half*)value_cache.data_ptr(), (const int*)block_table.data_ptr(),
        (const int*)cu_query_lens.data_ptr(), (const int*)seq_lens.data_ptr(),
        (int)key_cache.stride(0), (int)key_cache.stride(1),
        (int)key_cache.stride(2), (int)key_cache.stride(3),
        (int)key_cache.stride(4), (int)value_cache.stride(0),
        (int)value_cache.stride(1), (int)value_cache.stride(2),
        (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
        (int)block_size, x_dim, num_seqs, (int)kv_splits,
        (float*)O_partial.data_ptr(), (float*)M_partial.data_ptr(),
        (float*)L_partial.data_ptr(), H_q, H_kv, kv_group_num, scale,
        (int)causal, (int)sliding_window);
    // Reduction: one CTA per (q_block, h_q), 128 threads; loops over BR_PREFILL
    // rows.
    dim3 reduce_grid(max_q_blocks, H_q, 1);
    dim3 reduce_block(HEAD_DIM);
    fa_prefill_paged_varlen_splitk_reduce_kernel_128<<<
        reduce_grid, reduce_block, 0, stream.stream()>>>(
        (const float*)O_partial.data_ptr(), (const float*)M_partial.data_ptr(),
        (const float*)L_partial.data_ptr(), (half*)out.data_ptr(), max_q_blocks,
        H_q, (int)kv_splits, H_q * HEAD_DIM, HEAD_DIM, num_tokens);
  } else {
    constexpr int HEAD_DIM = 256;
    constexpr int THREADS = 256;
    constexpr int BC_LOC = BC_256;
    dim3 grid(max_q_blocks, H_q, num_seqs * (int)kv_splits);
    dim3 block(THREADS);
    size_t smem = BR_PREFILL * HEAD_DIM * sizeof(half) +
                  BC_LOC * (HEAD_DIM + 8) * sizeof(half) * 2 +
                  BC_LOC * BR_PREFILL * sizeof(float) +
                  BR_PREFILL * sizeof(float) * 3 +
                  BR_PREFILL * HEAD_DIM * sizeof(float) +
                  (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(reinterpret_cast<const void*>(
                            fa_prefill_paged_varlen_splitk_kernel_256),
                        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_prefill_paged_varlen_splitk_kernel_256<<<grid, block, smem,
                                                stream.stream()>>>(
        (const half*)Q.data_ptr(), (const half*)key_cache.data_ptr(),
        (const half*)value_cache.data_ptr(), (const int*)block_table.data_ptr(),
        (const int*)cu_query_lens.data_ptr(), (const int*)seq_lens.data_ptr(),
        (int)key_cache.stride(0), (int)key_cache.stride(1),
        (int)key_cache.stride(2), (int)key_cache.stride(3),
        (int)key_cache.stride(4), (int)value_cache.stride(0),
        (int)value_cache.stride(1), (int)value_cache.stride(2),
        (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
        (int)block_size, x_dim, num_seqs, (int)kv_splits,
        (float*)O_partial.data_ptr(), (float*)M_partial.data_ptr(),
        (float*)L_partial.data_ptr(), H_q, H_kv, kv_group_num, scale,
        (int)causal, (int)sliding_window);
    dim3 reduce_grid(max_q_blocks, H_q, 1);
    dim3 reduce_block(HEAD_DIM);
    fa_prefill_paged_varlen_splitk_reduce_kernel_256<<<
        reduce_grid, reduce_block, 0, stream.stream()>>>(
        (const float*)O_partial.data_ptr(), (const float*)M_partial.data_ptr(),
        (const float*)L_partial.data_ptr(), (half*)out.data_ptr(), max_q_blocks,
        H_q, (int)kv_splits, H_q * HEAD_DIM, HEAD_DIM, num_tokens);
  }
  hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess,
              "fa_rdna2 paged prefill varlen splitk launch failed: ",
              hipGetErrorString(err));
}

// =====================================================================
// PAGED PREFILL KERNEL — GQA MULTI-HEAD-PER-CTA (D=128/256)
// =====================================================================
//
// 2D register-tiled Wave32 FlashAttention-2 with:
//   - fdot2 (v_dot2_f32_f16) on BOTH QK and pair-interleaved PV (zero sP LDS)
//   - 16-lane row-group DPP reductions (row_xmask + row_share)
//   - Pre-scaled log2(e) exp2f + deferred epilogue l_run reduction
//   - 2-stage LDS double buffering + intra-CTA Wave32 ping-pong (D=128, BC=32)
//     or register-pipelined 2-stage prefetch (D=256, BC=32, 33.8 KB -> 2
//     CTAs/CU)
//   - Reverse-causal q_block order + KV-head-clustered L3/Infinity-Cache
//   swizzle
//
// Geometries:
//   * D=128: THREADS=256 (8 waves, 16 row groups), RPT=4, ROWS=64, BC=32
//            sQ[64][136] + sK[2][32][136] + sV[2][16][128] u32 = 51.2 KB
//            Each thread owns RPT=4 rows x 8 output dims (RDS=8) and 2
//            keys/row.
//   * D=256: THREADS=128 (4 waves, 8 row groups), RPT=4, ROWS=32, BC=32
//            sQ[32][264] + sKV[32][264] = 33.8 KB (2 CTAs/CU = 8 waves/CU)
//            Each thread owns RPT=4 rows x 16 output dims (RDS=16) and 2
//            keys/row. K/V of tile t+1 prefetch into registers during PV(t).

template <int HEAD_DIM, int HEADS_PER_CTA, int BR_STEP, typename KV_T,
          bool IS_FP8, bool IS_INT8 = false, typename IO_T = half,
          bool IS_INT4 = false>
__global__ __launch_bounds__(256, 1) void fa_prefill_paged_varlen_gqa_kernel(
    const IO_T* __restrict__ Q, const KV_T* __restrict__ key_cache,
    const KV_T* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ cu_query_lens, const int* __restrict__ seq_lens,
    const int stride_kc0, const int stride_kc1, const int stride_kc2,
    const int stride_kc3, const int stride_kc4, const int stride_vc0,
    const int stride_vc1, const int stride_vc2, const int stride_vc3,
    const int stride_vc4, const int max_blocks, const int block_size,
    const int x_dim, const int num_seqs, IO_T* __restrict__ O, const int H_q,
    const int H_kv, const int kv_group_num, const float scale, const int causal,
    const int sliding_window, const float k_scale, const float v_scale,
    const float* __restrict__ k_scale_per_tok,
    const float* __restrict__ v_scale_per_tok, Int4KvArg<IS_INT4> int4 = {}) {
  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256,
                "fa_prefill_paged_varlen_gqa_kernel requires D=128 or D=256");
  constexpr int BR = BR_STEP;
  constexpr int BC = 32;
  constexpr int HEADS = HEADS_PER_CTA;
  constexpr int ROWS = HEADS * BR;
  constexpr int THREADS = 256;
  constexpr int RGS = THREADS / 16;    // 16 row-groups (both D=128 and D=256)
  constexpr int RPT = ROWS / RGS;      // 4 (D=128) or 2 (D=256)
  constexpr int RDS = HEAD_DIM / 16;   // 8 (D=128) or 16 (D=256)
  constexpr int DSK = HEAD_DIM + 8;    // 136 or 264 (bank-conflict-free LDS)
  constexpr int NQ8 = HEAD_DIM / 8;    // 16 or 32
  constexpr int NKR = BC / RGS;        // 2
  constexpr int NVR = (BC / 2) / RGS;  // 1
  static_assert(
      ROWS * 16 == THREADS * RPT && (RPT == 2 || RPT == 4),
      "2D register tile expects RPT=2 or 4 rows per 16-lane row-group");
  static_assert(BC == 32 && (BC % RGS == 0) && ((BC / 2) % RGS == 0),
                "BC=32 must divide cleanly across row groups");

  const int NUM_GROUPS = kv_group_num / HEADS;
  const int raw_xy = blockIdx.x;
  const int h_kv = blockIdx.y;
  const int seq_idx = blockIdx.z;
  const int t = threadIdx.x;

  if (h_kv >= H_kv || seq_idx >= num_seqs) return;

  const int seq_query_start = cu_query_lens[seq_idx];
  const int seq_query_len = cu_query_lens[seq_idx + 1] - seq_query_start;
  const int seq_q_blocks = (seq_query_len + BR - 1) / BR;
  if (seq_q_blocks <= 0) return;

  // L3/Infinity-Cache swizzle: cluster groups of RAST_Q=4 q_blocks across all
  // NUM_GROUPS heads of the same h_kv so resident CTAs share KV pages in L3.
  constexpr int RAST_Q = 4;
  int q_block_raw;
  int group_idx;
  if (NUM_GROUPS > 1) {
    const int tile_span = RAST_Q * NUM_GROUPS;
    const int chunk = raw_xy / tile_span;
    const int rem = raw_xy % tile_span;
    const int q_base_c = chunk * RAST_Q;
    const int q_rem = min(RAST_Q, max(0, seq_q_blocks - q_base_c));
    if (q_rem <= 0) return;
    group_idx = rem / q_rem;
    q_block_raw = q_base_c + (rem % q_rem);
    if (group_idx >= NUM_GROUPS) return;
  } else {
    group_idx = 0;
    q_block_raw = raw_xy;
    if (q_block_raw >= seq_q_blocks) return;
  }

  // Reverse-causal scheduling: launch longest causal rows first to eliminate
  // wave-tail stragglers at the end of a sequence.
  const int q_block = causal ? (seq_q_blocks - 1 - q_block_raw) : q_block_raw;
  const int q_head_start = h_kv * kv_group_num + group_idx * HEADS;
  const int q_start_in_seq = q_block * BR;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR, seq_query_len - q_start_in_seq);

  if (seq_len <= 0) {
    for (int i = t; i < HEADS * br_size * HEAD_DIM; i += THREADS) {
      const int qh_i = i / (br_size * HEAD_DIM);
      const int qr = (i / HEAD_DIM) % br_size;
      const int gt = seq_query_start + q_start_in_seq + qr;
      if constexpr (std::is_same_v<IO_T, __hip_bfloat16>) {
        O[(static_cast<int64_t>(gt) * H_q + q_head_start + qh_i) * HEAD_DIM +
          i % HEAD_DIM] = __float2bfloat16(0.0f);
      } else {
        O[(static_cast<int64_t>(gt) * H_q + q_head_start + qh_i) * HEAD_DIM +
          i % HEAD_DIM] = __float2half(0.0f);
      }
    }
    return;
  }

  const int q_base_local = (seq_len - seq_query_len) + q_start_in_seq;
  const int* seq_block_table =
      block_table + static_cast<int64_t>(seq_idx) * max_blocks;

  // Dynamic shared memory layout:
  //   D=128: sQ[ROWS*DSK] + sK[2*BC*DSK] + sV_pair[2*(BC/2)*HEAD_DIM] (uint32)
  //   D=256: sQ[ROWS*DSK] + sKV[BC*DSK] (holds K during QK, pair-V during PV)
  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sKV_base = sQ + ROWS * DSK;

  // Load Q[HEADS, BR, HEAD_DIM] -> sQ[ROWS][DSK] using 16B loads.
  for (int i = t; i < HEADS * BR * NQ8; i += THREADS) {
    const int qh_i = i / (BR * NQ8);
    const int rem = i % (BR * NQ8);
    const int qr = rem / NQ8;
    const int d8 = rem % NQ8;
    half* dst = &sQ[(qh_i * BR + qr) * DSK + d8 * 8];
    if (qr < br_size) {
      const int gt = seq_query_start + q_start_in_seq + qr;
      const IO_T* src =
          Q +
          (static_cast<int64_t>(gt) * H_q + q_head_start + qh_i) * HEAD_DIM +
          d8 * 8;
      if constexpr (std::is_same_v<IO_T, __hip_bfloat16>) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          dst[j] = __float2half_rn(__bfloat162float(src[j]));
        }
      } else {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
      }
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  if constexpr (IS_INT4) {
    if (int4.use_rht) {
      constexpr int GROUPS = HEAD_DIM / 32;
      const int wid = t >> 5;
      const int lane = t & 31;
      for (int item = wid; item < ROWS * GROUPS; item += THREADS / 32) {
        const int row = item / GROUPS;
        const int g = item % GROUPS;
        half* q_ptr = sQ + row * DSK + g * 32 + lane;
        *q_ptr = __float2half_rn(
            vllm::int4_kv::rdna2_rht32_lane(__half2float(*q_ptr), lane, g));
      }
      __syncthreads();
    }
  }

  // Row-group / lane mapping:
  //   rg = t >> 4 (0..RGS-1), kg = t & 15 (0..15)
  //   Row group rg owns RPT=4 consecutive rows starting at row0 = rg * RPT.
  //   Lane kg scores keys kg and kg + 16, and accumulates O dims [kg*RDS ..
  //   +8/16].
  const int rg = t >> 4;
  const int kg = t & 15;
  const int row0 = rg * RPT;
  const int o_d0 = kg * RDS;

  // Global-load coordinates (16-lane row-load groups):
  //   l_row = t >> 4 (0..RGS-1), l_d8 = t & 15 (for D=128, 16x8 = 128 halves)
  //   For D=256, each lane loads 2 x 16B chunks (cc = l_d8 and l_d8 + 16).
  const int l_row = t >> 4;
  const int l_d8 = t & 15;
  constexpr int D_CHUNKS_PER_LANE = HEAD_DIM / 128;  // 1 for D=128, 2 for D=256

  float m_run[RPT];
  float l_run[RPT];
  float o_acc[RPT][RDS];
#pragma unroll
  for (int ri = 0; ri < RPT; ++ri) {
    m_run[ri] = -INFINITY;
    l_run[ri] = 0.0f;
#pragma unroll
    for (int d = 0; d < RDS; ++d) {
      o_acc[ri][d] = 0.0f;
    }
  }

  const float scale_log2 = scale * 1.4426950408889634f;
  const bool kv_vec_fp16_ok = std::is_same_v<KV_T, half> && (!IS_FP8) &&
                              (!IS_INT8) && (!IS_INT4) && stride_kc4 == 1 &&
                              stride_vc3 == 1 && x_dim == 8 &&
                              ((block_size & 7) == 0);
  const bool kv_vec_bf16_ok = std::is_same_v<KV_T, __hip_bfloat16> &&
                              (!IS_FP8) && (!IS_INT8) && (!IS_INT4) &&
                              stride_kc4 == 1 && stride_vc3 == 1 &&
                              x_dim == 8 && ((block_size & 7) == 0);
  const bool kv_vec_ok = kv_vec_fp16_ok || kv_vec_bf16_ok;
  const bool bs_pow2 = (block_size & (block_size - 1)) == 0;
  const int bs_shift = bs_pow2 ? __builtin_ctz(block_size) : 0;
  const int bs_mask = block_size - 1;

  // Clip KV walk to tiles visible to at least one row of this CTA.
  int kv_lo = 0, kv_hi = seq_len;
  fa_clip_kv_walk(kv_lo, kv_hi, q_base_local, br_size, causal, sliding_window,
                  BC);
  const int num_tiles = (kv_hi > kv_lo) ? ((kv_hi - kv_lo + BC - 1) / BC) : 0;

  if (num_tiles == 0) {
#pragma unroll
    for (int ri = 0; ri < RPT; ++ri) {
      const int row = row0 + ri;
      const int o_qh = row / BR;
      const int o_qr = row % BR;
      if (o_qr < br_size) {
        const int gt = seq_query_start + q_start_in_seq + o_qr;
        IO_T* o_dst =
            O +
            (static_cast<int64_t>(gt) * H_q + q_head_start + o_qh) * HEAD_DIM +
            o_d0;
#pragma unroll
        for (int j = 0; j < RDS; j += 2) {
          if constexpr (std::is_same_v<IO_T, __hip_bfloat16>) {
            o_dst[j] = __float2bfloat16(0.0f);
            o_dst[j + 1] = __float2bfloat16(0.0f);
          } else {
            *reinterpret_cast<half2*>(o_dst + j) =
                __floats2half2_rn(0.0f, 0.0f);
          }
        }
      }
    }
    return;
  }

  // Helper: fetch 8 halves at (n_global, d8_idx * 8) from K or V cache.
  auto fetch_k8 = [&](int blk, int slot, int d8_idx) -> uint4 {
    if constexpr (IS_INT4) {
      const uint8_t* data_row =
          reinterpret_cast<const uint8_t*>(key_cache) +
          static_cast<int64_t>(blk) * int4.data_stride[0][0] +
          static_cast<int64_t>(h_kv) * int4.data_stride[0][1] +
          static_cast<int64_t>(slot) * int4.data_stride[0][2];
      const uint8_t* scale_row =
          int4.scales[0] + static_cast<int64_t>(blk) * int4.scale_stride[0][0] +
          static_cast<int64_t>(h_kv) * int4.scale_stride[0][1] +
          static_cast<int64_t>(slot) * int4.scale_stride[0][2];
      if (int4.vector8) {
        return int4_eight_from_rows(data_row, scale_row,
                                    int4.scale_stride[0][3], d8_idx * 8);
      }
      uint32_t ps[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const half2 h =
            int4_pair_from_rows(data_row, scale_row, int4.data_stride[0][3],
                                int4.scale_stride[0][3], d8_idx * 8 + p * 2);
        __builtin_memcpy(&ps[p], &h, 4);
      }
      return make_uint4(ps[0], ps[1], ps[2], ps[3]);
    } else if (kv_vec_ok) {
      const KV_T* kp = key_cache + static_cast<int64_t>(blk) * stride_kc0 +
                       static_cast<int64_t>(h_kv) * stride_kc1 +
                       static_cast<int64_t>(d8_idx) * stride_kc2 +
                       static_cast<int64_t>(slot) * stride_kc3;
      const uint4 raw = *reinterpret_cast<const uint4*>(kp);
      if constexpr (std::is_same_v<KV_T, __hip_bfloat16>) {
        const __hip_bfloat16* bf =
            reinterpret_cast<const __hip_bfloat16*>(&raw);
        uint32_t out_w[4];
        half* hp = reinterpret_cast<half*>(out_w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          hp[j] = __float2half_rn(__bfloat162float(bf[j]));
        }
        return make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
      } else {
        return raw;
      }
    } else {
      uint32_t out_w[4];
      half* hp = reinterpret_cast<half*>(out_w);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int d = d8_idx * 8 + j;
        const int d_sub = d / x_dim;
        const int x_idx = d % x_dim;
        const KV_T* kp = key_cache + static_cast<int64_t>(blk) * stride_kc0 +
                         static_cast<int64_t>(h_kv) * stride_kc1 +
                         static_cast<int64_t>(d_sub) * stride_kc2 +
                         static_cast<int64_t>(slot) * stride_kc3 +
                         static_cast<int64_t>(x_idx) * stride_kc4;
        hp[j] = fa_kv_load<KV_T, IS_FP8>(kp, k_scale);
      }
      return make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
  };

  auto fetch_v8 = [&](int blk, int slot, int d8_idx) -> uint4 {
    if constexpr (IS_INT4) {
      const uint8_t* data_row =
          reinterpret_cast<const uint8_t*>(value_cache) +
          static_cast<int64_t>(blk) * int4.data_stride[1][0] +
          static_cast<int64_t>(h_kv) * int4.data_stride[1][1] +
          static_cast<int64_t>(slot) * int4.data_stride[1][2];
      const uint8_t* scale_row =
          int4.scales[1] + static_cast<int64_t>(blk) * int4.scale_stride[1][0] +
          static_cast<int64_t>(h_kv) * int4.scale_stride[1][1] +
          static_cast<int64_t>(slot) * int4.scale_stride[1][2];
      if (int4.vector8) {
        return int4_eight_from_rows(data_row, scale_row,
                                    int4.scale_stride[1][3], d8_idx * 8);
      }
      uint32_t ps[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const half2 h =
            int4_pair_from_rows(data_row, scale_row, int4.data_stride[1][3],
                                int4.scale_stride[1][3], d8_idx * 8 + p * 2);
        __builtin_memcpy(&ps[p], &h, 4);
      }
      return make_uint4(ps[0], ps[1], ps[2], ps[3]);
    } else {
      uint32_t out_w[4];
      half* hp = reinterpret_cast<half*>(out_w);
      const KV_T* vp_base = value_cache +
                            static_cast<int64_t>(blk) * stride_vc0 +
                            static_cast<int64_t>(h_kv) * stride_vc1 +
                            static_cast<int64_t>(slot) * stride_vc3;
      if (kv_vec_ok) {
        const KV_T* vp = vp_base + static_cast<int64_t>(d8_idx) * stride_vc2;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const KV_T vval = vp[static_cast<int64_t>(j) * stride_vc4];
          if constexpr (std::is_same_v<KV_T, __hip_bfloat16>) {
            hp[j] = __float2half_rn(__bfloat162float(vval));
          } else {
            hp[j] = vval;
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int d = d8_idx * 8 + j;
          const int d_sub = d / x_dim;
          const int x_idx = d % x_dim;
          const KV_T* vp = vp_base + static_cast<int64_t>(d_sub) * stride_vc2 +
                           static_cast<int64_t>(x_idx) * stride_vc4;
          hp[j] = fa_kv_load<KV_T, IS_FP8>(vp, v_scale);
        }
      }
      return make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
  };

  auto resolve_blk_slot = [&](int n_global, int& blk, int& slot) {
    if (bs_pow2) {
      blk = seq_block_table[n_global >> bs_shift];
      slot = n_global & bs_mask;
    } else {
      blk = seq_block_table[n_global / block_size];
      slot = n_global % block_size;
    }
  };

  // Helper: interleave two 8-half vectors (row m and row m+16) into two
  // contiguous 128-bit pair words for bank-conflict-free LDS ds_read_b128.
  auto pack_v_pair = [&](const uint4& va, const uint4& vb, uint4& lo4,
                         uint4& hi4) {
    lo4.x = (va.x & 0xFFFFu) | (vb.x << 16);
    lo4.y = (va.x >> 16) | (vb.x & 0xFFFF0000u);
    lo4.z = (va.y & 0xFFFFu) | (vb.y << 16);
    lo4.w = (va.y >> 16) | (vb.y & 0xFFFF0000u);
    hi4.x = (va.z & 0xFFFFu) | (vb.z << 16);
    hi4.y = (va.z >> 16) | (vb.z & 0xFFFF0000u);
    hi4.z = (va.w & 0xFFFFu) | (vb.w << 16);
    hi4.w = (va.w >> 16) | (vb.w & 0xFFFF0000u);
  };

  // Precompute QK dot + softmax + PV accumulator for one tile given sK / sV.
  auto run_qk_and_softmax = [&](const half* sK_buf, int n, int blk_size,
                                uint32_t pk_out[RPT]) {
    float sacc[RPT][2];
#pragma unroll
    for (int ri = 0; ri < RPT; ++ri) {
      sacc[ri][0] = 0.0f;
      sacc[ri][1] = 0.0f;
    }
    const half* sK_row0 = sK_buf + kg * DSK;
    const half* sK_row1 = sK_buf + (kg + 16) * DSK;
#pragma unroll 2
    for (int d8 = 0; d8 < NQ8; ++d8) {
      const uint4 k0 = *reinterpret_cast<const uint4*>(sK_row0 + d8 * 8);
      const uint4 k1 = *reinterpret_cast<const uint4*>(sK_row1 + d8 * 8);
#pragma unroll
      for (int ri = 0; ri < RPT; ++ri) {
        const uint4 qv =
            *reinterpret_cast<const uint4*>(sQ + (row0 + ri) * DSK + d8 * 8);
        float s0 = sacc[ri][0];
        s0 = fa_dot2(qv.x, k0.x, s0);
        s0 = fa_dot2(qv.y, k0.y, s0);
        s0 = fa_dot2(qv.z, k0.z, s0);
        s0 = fa_dot2(qv.w, k0.w, s0);
        sacc[ri][0] = s0;

        float s1 = sacc[ri][1];
        s1 = fa_dot2(qv.x, k1.x, s1);
        s1 = fa_dot2(qv.y, k1.y, s1);
        s1 = fa_dot2(qv.z, k1.z, s1);
        s1 = fa_dot2(qv.w, k1.w, s1);
        sacc[ri][1] = s1;
      }
    }

    const int k_idx0 = n + kg;
    const int k_idx1 = n + kg + 16;
    const bool interior =
        (blk_size == BC) && (!causal || (n + BC - 1 <= q_base_local)) &&
        (sliding_window <= 0 ||
         ((n >= q_base_local + BR - 1 - sliding_window + 1) &&
          (causal || n + BC - 1 < q_base_local + sliding_window)));

    if (interior) {
#pragma unroll
      for (int ri = 0; ri < RPT; ++ri) {
        const float s0 = sacc[ri][0] * scale_log2;
        const float s1 = sacc[ri][1] * scale_log2;
        float tmax = fmaxf(s0, s1);
        tmax = fmaxf(tmax, fa_row_xor<1>(tmax));
        tmax = fmaxf(tmax, fa_row_xor<2>(tmax));
        tmax = fmaxf(tmax, fa_row_xor<4>(tmax));
        tmax = fmaxf(tmax, fa_row_xor<8>(tmax));
        const float m_new = fmaxf(m_run[ri], tmax);
        const float o_scale =
            (m_run[ri] == -INFINITY) ? 0.0f : exp2f(m_run[ri] - m_new);
        m_run[ri] = m_new;
        const float p0 = exp2f(s0 - m_new);
        const float p1 = exp2f(s1 - m_new);
        l_run[ri] = fmaf(l_run[ri], o_scale, p0 + p1);
#pragma unroll
        for (int d = 0; d < RDS; ++d) {
          o_acc[ri][d] *= o_scale;
        }
        pk_out[ri] = fa_pack_h2(p0, p1);
      }
    } else {
#pragma unroll
      for (int ri = 0; ri < RPT; ++ri) {
        const int row = row0 + ri;
        const int qr = row % BR;
        const bool rv = (qr < br_size);
        const int q_pos = q_base_local + qr;
        const bool vis0 = rv && (kg < blk_size) &&
                          !fa_masked(q_pos, k_idx0, causal, sliding_window);
        const bool vis1 = rv && (kg + 16 < blk_size) &&
                          !fa_masked(q_pos, k_idx1, causal, sliding_window);
        const float s0 = vis0 ? (sacc[ri][0] * scale_log2) : -INFINITY;
        const float s1 = vis1 ? (sacc[ri][1] * scale_log2) : -INFINITY;
        float tmax = fmaxf(s0, s1);
        tmax = fmaxf(tmax, fa_row_xor<1>(tmax));
        tmax = fmaxf(tmax, fa_row_xor<2>(tmax));
        tmax = fmaxf(tmax, fa_row_xor<4>(tmax));
        tmax = fmaxf(tmax, fa_row_xor<8>(tmax));
        float o_scale = 1.0f;
        float p0 = 0.0f;
        float p1 = 0.0f;
        if (tmax > -INFINITY) {
          const float m_new = fmaxf(m_run[ri], tmax);
          o_scale = (m_run[ri] == -INFINITY) ? 0.0f : exp2f(m_run[ri] - m_new);
          m_run[ri] = m_new;
          p0 = (s0 == -INFINITY) ? 0.0f : exp2f(s0 - m_new);
          p1 = (s1 == -INFINITY) ? 0.0f : exp2f(s1 - m_new);
        }
        l_run[ri] = fmaf(l_run[ri], o_scale, p0 + p1);
#pragma unroll
        for (int d = 0; d < RDS; ++d) {
          o_acc[ri][d] *= o_scale;
        }
        pk_out[ri] = fa_pack_h2(p0, p1);
      }
    }
  };

  auto run_pv = [&](const uint32_t* sV_pair, const uint32_t pk[RPT]) {
    auto pv_step = [&](auto mc) {
      constexpr int m = decltype(mc)::value;
      if constexpr (RDS == 8) {
        const uint4 va =
            *reinterpret_cast<const uint4*>(sV_pair + m * HEAD_DIM + kg * 4);
        const uint4 vb = *reinterpret_cast<const uint4*>(
            sV_pair + m * HEAD_DIM + HEAD_DIM / 2 + kg * 4);
#pragma unroll
        for (int ri = 0; ri < RPT; ++ri) {
          const uint32_t pwd = fa_row_share<m>(pk[ri]);
          o_acc[ri][0] = fa_dot2(pwd, va.x, o_acc[ri][0]);
          o_acc[ri][1] = fa_dot2(pwd, va.y, o_acc[ri][1]);
          o_acc[ri][2] = fa_dot2(pwd, va.z, o_acc[ri][2]);
          o_acc[ri][3] = fa_dot2(pwd, va.w, o_acc[ri][3]);
          o_acc[ri][4] = fa_dot2(pwd, vb.x, o_acc[ri][4]);
          o_acc[ri][5] = fa_dot2(pwd, vb.y, o_acc[ri][5]);
          o_acc[ri][6] = fa_dot2(pwd, vb.z, o_acc[ri][6]);
          o_acc[ri][7] = fa_dot2(pwd, vb.w, o_acc[ri][7]);
        }
      } else {
        // D=256: split [0..127] (va/vb) and [128..255] (vc/vd) with a
        // sched_barrier so LLVM executes step m's v_dot2 before hoisting step
        // m+1's ds_read_b128s.
        uint32_t pwd[RPT];
#pragma unroll
        for (int ri = 0; ri < RPT; ++ri) {
          pwd[ri] = fa_row_share<m>(pk[ri]);
        }
        const uint4 va =
            *reinterpret_cast<const uint4*>(sV_pair + m * HEAD_DIM + kg * 4);
        const uint4 vb = *reinterpret_cast<const uint4*>(
            sV_pair + m * HEAD_DIM + 128 + kg * 4);
#pragma unroll
        for (int ri = 0; ri < RPT; ++ri) {
          o_acc[ri][0] = fa_dot2(pwd[ri], va.x, o_acc[ri][0]);
          o_acc[ri][1] = fa_dot2(pwd[ri], va.y, o_acc[ri][1]);
          o_acc[ri][2] = fa_dot2(pwd[ri], va.z, o_acc[ri][2]);
          o_acc[ri][3] = fa_dot2(pwd[ri], va.w, o_acc[ri][3]);
          o_acc[ri][4] = fa_dot2(pwd[ri], vb.x, o_acc[ri][4]);
          o_acc[ri][5] = fa_dot2(pwd[ri], vb.y, o_acc[ri][5]);
          o_acc[ri][6] = fa_dot2(pwd[ri], vb.z, o_acc[ri][6]);
          o_acc[ri][7] = fa_dot2(pwd[ri], vb.w, o_acc[ri][7]);
        }
        const uint4 vc = *reinterpret_cast<const uint4*>(
            sV_pair + m * HEAD_DIM + 64 + kg * 4);
        const uint4 vd = *reinterpret_cast<const uint4*>(
            sV_pair + m * HEAD_DIM + 192 + kg * 4);
#pragma unroll
        for (int ri = 0; ri < RPT; ++ri) {
          o_acc[ri][8] = fa_dot2(pwd[ri], vc.x, o_acc[ri][8]);
          o_acc[ri][9] = fa_dot2(pwd[ri], vc.y, o_acc[ri][9]);
          o_acc[ri][10] = fa_dot2(pwd[ri], vc.z, o_acc[ri][10]);
          o_acc[ri][11] = fa_dot2(pwd[ri], vc.w, o_acc[ri][11]);
          o_acc[ri][12] = fa_dot2(pwd[ri], vd.x, o_acc[ri][12]);
          o_acc[ri][13] = fa_dot2(pwd[ri], vd.y, o_acc[ri][13]);
          o_acc[ri][14] = fa_dot2(pwd[ri], vd.z, o_acc[ri][14]);
          o_acc[ri][15] = fa_dot2(pwd[ri], vd.w, o_acc[ri][15]);
        }
#if defined(__HIPCC__)
        __builtin_amdgcn_sched_barrier(0);
#endif
      }
    };
    [&]<int... M>(std::integer_sequence<int, M...>) {
      (pv_step(std::integral_constant<int, M>{}), ...);
    }(std::make_integer_sequence<int, BC / 2>{});
  };

  if constexpr (HEAD_DIM == 128) {
    // 2-stage LDS double buffering + intra-CTA Wave32 Ping-Pong (8 waves:
    // WG0 = waves 0..3, WG1 = waves 4..7).
    half* sK_buf[2] = {sKV_base, sKV_base + BC * DSK};
    uint32_t* sV_buf[2] = {reinterpret_cast<uint32_t*>(sK_buf[1] + BC * DSK),
                           reinterpret_cast<uint32_t*>(sK_buf[1] + BC * DSK) +
                               (BC / 2) * HEAD_DIM};

    uint4 k_stg[NKR];
    uint4 v_stg_a[NVR], v_stg_b[NVR];

    const int vd = t & 127;
    const int vhp = t >> 7;  // 0: keys {0..7, 16..23}, 1: {8..15, 24..31}
    const int vcol = ((vd & 7) < 4) ? ((vd >> 3) * 4 + (vd & 3))
                                    : (64 + (vd >> 3) * 4 + ((vd & 7) - 4));
    const int64_t v_chan_off = static_cast<int64_t>(h_kv) * stride_vc1 +
                               static_cast<int64_t>(vd / 8) * stride_vc2 +
                               static_cast<int64_t>(vd % 8) * stride_vc4;

    auto prefetch_k = [&](int tile_idx) {
      const int n = kv_lo + tile_idx * BC;
      const int blk_size = min(BC, kv_hi - n);
#pragma unroll
      for (int u = 0; u < NKR; ++u) {
        const int key = l_row + RGS * u;
        if (key < blk_size) {
          int blk, slot;
          resolve_blk_slot(n + key, blk, slot);
          k_stg[u] = fetch_k8(blk, slot, l_d8);
        } else {
          k_stg[u] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    };

    auto load_v8_along_slot = [&](int n_global_start, int n_end,
                                  uint4& out_u4) {
      if (n_global_start >= n_end) {
        out_u4 = make_uint4(0u, 0u, 0u, 0u);
        return;
      }
      int blk, slot;
      resolve_blk_slot(n_global_start, blk, slot);
      if ((slot & 7) == 0 && n_global_start + 8 <= n_end) {
        const half* vp = reinterpret_cast<const half*>(value_cache) +
                         static_cast<int64_t>(blk) * stride_vc0 + v_chan_off +
                         static_cast<int64_t>(slot) * stride_vc3;
        out_u4 = *reinterpret_cast<const uint4*>(vp);
      } else {
        uint16_t hs[8];
#pragma nounroll
        for (int j = 0; j < 8; ++j) {
          if (n_global_start + j < n_end) {
            int bj, sj;
            resolve_blk_slot(n_global_start + j, bj, sj);
            const half* vp = reinterpret_cast<const half*>(value_cache) +
                             static_cast<int64_t>(bj) * stride_vc0 +
                             v_chan_off + static_cast<int64_t>(sj) * stride_vc3;
            hs[j] = __builtin_bit_cast(uint16_t, *vp);
          } else {
            hs[j] = 0u;
          }
        }
        out_u4 = make_uint4(
            static_cast<uint32_t>(hs[0]) | (static_cast<uint32_t>(hs[1]) << 16),
            static_cast<uint32_t>(hs[2]) | (static_cast<uint32_t>(hs[3]) << 16),
            static_cast<uint32_t>(hs[4]) | (static_cast<uint32_t>(hs[5]) << 16),
            static_cast<uint32_t>(hs[6]) |
                (static_cast<uint32_t>(hs[7]) << 16));
      }
    };

    auto prefetch_v = [&](int tile_idx) {
      const int n = kv_lo + tile_idx * BC;
      const int blk_size = min(BC, kv_hi - n);
      const int n_end = n + blk_size;
      if (kv_vec_fp16_ok) {
        load_v8_along_slot(n + vhp * 8, n_end, v_stg_a[0]);
        load_v8_along_slot(n + 16 + vhp * 8, n_end, v_stg_b[0]);
      } else {
#pragma unroll
        for (int u = 0; u < NVR; ++u) {
          const int mp = l_row + RGS * u;
          if (mp < blk_size) {
            int blk, slot;
            resolve_blk_slot(n + mp, blk, slot);
            v_stg_a[u] = fetch_v8(blk, slot, l_d8);
          } else {
            v_stg_a[u] = make_uint4(0u, 0u, 0u, 0u);
          }
          if (mp + 16 < blk_size) {
            int blk, slot;
            resolve_blk_slot(n + mp + 16, blk, slot);
            v_stg_b[u] = fetch_v8(blk, slot, l_d8);
          } else {
            v_stg_b[u] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    };

    auto store_k_lds = [&](int stage) {
      half* sK_dst = sK_buf[stage];
#pragma unroll
      for (int u = 0; u < NKR; ++u) {
        *reinterpret_cast<uint4*>(sK_dst + (l_row + RGS * u) * DSK + l_d8 * 8) =
            k_stg[u];
      }
    };

    auto store_v_lds = [&](int stage) {
      uint32_t* sV_dst = sV_buf[stage];
      if (kv_vec_fp16_ok) {
        const uint32_t* wa = reinterpret_cast<const uint32_t*>(&v_stg_a[0]);
        const uint32_t* wb = reinterpret_cast<const uint32_t*>(&v_stg_b[0]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t p0 = (wa[j] & 0xFFFFu) | ((wb[j] & 0xFFFFu) << 16);
          const uint32_t p1 = (wa[j] >> 16) | (wb[j] & 0xFFFF0000u);
          sV_dst[(vhp * 8 + 2 * j) * HEAD_DIM + vcol] = p0;
          sV_dst[(vhp * 8 + 2 * j + 1) * HEAD_DIM + vcol] = p1;
        }
      } else {
#pragma unroll
        for (int u = 0; u < NVR; ++u) {
          const int mp = l_row + RGS * u;
          uint4 lo4, hi4;
          pack_v_pair(v_stg_a[u], v_stg_b[u], lo4, hi4);
          *reinterpret_cast<uint4*>(sV_dst + mp * HEAD_DIM + l_d8 * 4) = lo4;
          *reinterpret_cast<uint4*>(sV_dst + mp * HEAD_DIM + HEAD_DIM / 2 +
                                    l_d8 * 4) = hi4;
        }
      }
    };

    // Prologue: load tile 0 K & V into stage 0.
    prefetch_k(0);
    prefetch_v(0);
    store_k_lds(0);
    store_v_lds(0);
    __syncthreads();

    const bool is_wg0 = (t < (THREADS / 2));
    uint32_t pk[RPT];
#pragma unroll
    for (int ri = 0; ri < RPT; ++ri) {
      pk[ri] = 0u;
    }

    for (int tile = 0; tile < num_tiles; ++tile) {
      const int cur = tile & 1;
      const int next = cur ^ 1;
      const int n_cur = kv_lo + tile * BC;
      const int bs_cur = min(BC, kv_hi - n_cur);

      // Phase A: global prefetch K(tile+1); WG0 runs QK(tile)+softmax,
      // WG1 finishes PV(tile-1) from sV[next], then write K(tile+1) ->
      // sK[next].
      if (tile + 1 < num_tiles) {
        prefetch_k(tile + 1);
      }
      if (is_wg0) {
        fa_setprio(1);
        run_qk_and_softmax(sK_buf[cur], n_cur, bs_cur, pk);
        fa_setprio(0);
      } else if (tile > 0) {
        fa_setprio(1);
        run_pv(sV_buf[next], pk);
        fa_setprio(0);
      }
      if (tile + 1 < num_tiles) {
        store_k_lds(next);
      }
      __syncthreads();

      // Phase B: global prefetch V(tile+1); WG0 runs PV(tile) from sV[cur],
      // WG1 runs QK(tile)+softmax from sK[cur], then write V(tile+1) ->
      // sV[next].
      if (tile + 1 < num_tiles) {
        prefetch_v(tile + 1);
      }
      if (is_wg0) {
        fa_setprio(1);
        run_pv(sV_buf[cur], pk);
        fa_setprio(0);
      } else {
        fa_setprio(1);
        run_qk_and_softmax(sK_buf[cur], n_cur, bs_cur, pk);
        fa_setprio(0);
      }
      if (tile + 1 < num_tiles) {
        store_v_lds(next);
      }
      __syncthreads();
    }

    // Epilogue: WG1 completes PV for the last tile.
    if (!is_wg0) {
      run_pv(sV_buf[(num_tiles - 1) & 1], pk);
    }
  } else {
    // HEAD_DIM == 256: THREADS=256, RGS=16, RPT=2 (32 rows), shared sKV
    // (33.8 KB total LDS). A single kv_stg[4] (16 VGPRs) keeps K and V
    // staging lifetimes disjoint so VGPR pressure stays spill-free.
    half* sK = sKV_base;
    uint32_t* sV_pair = reinterpret_cast<uint32_t*>(sKV_base);

    uint4 kv_stg[4];  // 16 VGPRs total (shared between disjoint K and V loads)

    const int vd = t;  // 0..255
    const int vc_hi = vd >> 7;
    const int vd_lo = vd & 127;
    const int vcol =
        vc_hi * 64 + (((vd_lo & 7) < 4)
                          ? ((vd_lo >> 3) * 4 + (vd_lo & 3))
                          : (128 + (vd_lo >> 3) * 4 + ((vd_lo & 7) - 4)));

    auto prefetch_k = [&](int tile_idx) {
      const int n = kv_lo + tile_idx * BC;
      const int blk_size = min(BC, kv_hi - n);
#pragma unroll
      for (int u = 0; u < NKR; ++u) {
        const int key = l_row + RGS * u;
        if (key < blk_size) {
          int blk, slot;
          resolve_blk_slot(n + key, blk, slot);
#pragma unroll
          for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
            kv_stg[u * 2 + c] = fetch_k8(blk, slot, l_d8 + c * 16);
          }
        } else {
#pragma unroll
          for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
            kv_stg[u * 2 + c] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    };

    auto store_k_lds = [&]() {
#pragma unroll
      for (int u = 0; u < NKR; ++u) {
        const int key = l_row + RGS * u;
#pragma unroll
        for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
          *reinterpret_cast<uint4*>(sK + key * DSK + (l_d8 + c * 16) * 8) =
              kv_stg[u * 2 + c];
        }
      }
    };

    auto load_v8_along_slot_d = [&](int n_global_start, int n_end, int vd_ch,
                                    uint4& out_u4) {
      if (n_global_start >= n_end) {
        out_u4 = make_uint4(0u, 0u, 0u, 0u);
        return;
      }
      const int64_t chan_off = static_cast<int64_t>(h_kv) * stride_vc1 +
                               static_cast<int64_t>(vd_ch / 8) * stride_vc2 +
                               static_cast<int64_t>(vd_ch % 8) * stride_vc4;
      int blk, slot;
      resolve_blk_slot(n_global_start, blk, slot);
      if ((slot & 7) == 0 && n_global_start + 8 <= n_end) {
        const half* vp = reinterpret_cast<const half*>(value_cache) +
                         static_cast<int64_t>(blk) * stride_vc0 + chan_off +
                         static_cast<int64_t>(slot) * stride_vc3;
        out_u4 = *reinterpret_cast<const uint4*>(vp);
      } else {
        uint16_t hs[8];
#pragma nounroll
        for (int j = 0; j < 8; ++j) {
          if (n_global_start + j < n_end) {
            int bj, sj;
            resolve_blk_slot(n_global_start + j, bj, sj);
            const half* vp = reinterpret_cast<const half*>(value_cache) +
                             static_cast<int64_t>(bj) * stride_vc0 + chan_off +
                             static_cast<int64_t>(sj) * stride_vc3;
            hs[j] = __builtin_bit_cast(uint16_t, *vp);
          } else {
            hs[j] = 0u;
          }
        }
        out_u4 = make_uint4(
            static_cast<uint32_t>(hs[0]) | (static_cast<uint32_t>(hs[1]) << 16),
            static_cast<uint32_t>(hs[2]) | (static_cast<uint32_t>(hs[3]) << 16),
            static_cast<uint32_t>(hs[4]) | (static_cast<uint32_t>(hs[5]) << 16),
            static_cast<uint32_t>(hs[6]) |
                (static_cast<uint32_t>(hs[7]) << 16));
      }
    };

    auto prefetch_v = [&](int tile_idx) {
      const int n = kv_lo + tile_idx * BC;
      const int blk_size = min(BC, kv_hi - n);
      const int n_end = n + blk_size;
      if (kv_vec_fp16_ok) {
#pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
          load_v8_along_slot_d(n + hp * 8, n_end, vd, kv_stg[hp]);
          load_v8_along_slot_d(n + 16 + hp * 8, n_end, vd, kv_stg[2 + hp]);
        }
      } else {
        const int mp = l_row;
        if (mp < blk_size) {
          int blk, slot;
          resolve_blk_slot(n + mp, blk, slot);
#pragma unroll
          for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
            kv_stg[c] = fetch_v8(blk, slot, l_d8 + c * 16);
          }
        } else {
#pragma unroll
          for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
            kv_stg[c] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        if (mp + 16 < blk_size) {
          int blk, slot;
          resolve_blk_slot(n + mp + 16, blk, slot);
#pragma unroll
          for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
            kv_stg[2 + c] = fetch_v8(blk, slot, l_d8 + c * 16);
          }
        } else {
#pragma unroll
          for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
            kv_stg[2 + c] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    };

    auto store_v_lds = [&]() {
      if (kv_vec_fp16_ok) {
#pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
          const uint32_t* wa = reinterpret_cast<const uint32_t*>(&kv_stg[hp]);
          const uint32_t* wb =
              reinterpret_cast<const uint32_t*>(&kv_stg[2 + hp]);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t p0 = (wa[j] & 0xFFFFu) | ((wb[j] & 0xFFFFu) << 16);
            const uint32_t p1 = (wa[j] >> 16) | (wb[j] & 0xFFFF0000u);
            sV_pair[(hp * 8 + 2 * j) * HEAD_DIM + vcol] = p0;
            sV_pair[(hp * 8 + 2 * j + 1) * HEAD_DIM + vcol] = p1;
          }
        }
      } else {
        const int mp = l_row;
#pragma unroll
        for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
          uint4 lo4, hi4;
          pack_v_pair(kv_stg[c], kv_stg[2 + c], lo4, hi4);
          // 128-dword (256-half) halves split so kg*4 stays conflict-free:
          // slot 0 -> [0..63] dwords, slot 1 -> [128..191] dwords, etc.
          const int col0 = c * 64 + l_d8 * 4;
          *reinterpret_cast<uint4*>(sV_pair + mp * HEAD_DIM + col0) = lo4;
          *reinterpret_cast<uint4*>(sV_pair + mp * HEAD_DIM + 128 + col0) = hi4;
        }
      }
    };

    // Prologue: prefetch K(0) -> kv_stg[0..3]
    prefetch_k(0);

    for (int tile = 0; tile < num_tiles; ++tile) {
      const int n_cur = kv_lo + tile * BC;
      const int bs_cur = min(BC, kv_hi - n_cur);

      if (tile > 0) {
        __syncthreads();  // all threads finished reading previous sV_pair
      }
      store_k_lds();
      __syncthreads();  // sK ready

      // Overlap VMEM prefetch of V(tile) into kv_stg[0..3] with QK(tile) +
      // softmax.
      prefetch_v(tile);
      uint32_t pk[RPT];
      fa_setprio(1);
      run_qk_and_softmax(sK, n_cur, bs_cur, pk);
      fa_setprio(0);
      __syncthreads();  // all threads finished reading sK

      // Write V(tile) into sV_pair (reusing sKV_base), then overlap
      // VMEM prefetch of K(tile+1) into kv_stg[0..3] with PV(tile).
      store_v_lds();
      if (tile + 1 < num_tiles) {
        prefetch_k(tile + 1);
      }
      __syncthreads();  // sV_pair ready

      fa_setprio(1);
      run_pv(sV_pair, pk);
      fa_setprio(0);
    }
  }

  // Epilogue: deferred l_run reduction once across the 16 row lanes, then write
  // O.
#pragma unroll
  for (int ri = 0; ri < RPT; ++ri) {
    float l = l_run[ri];
    l += fa_row_xor<1>(l);
    l += fa_row_xor<2>(l);
    l += fa_row_xor<4>(l);
    l += fa_row_xor<8>(l);
    const int row = row0 + ri;
    const int o_qh = row / BR;
    const int o_qr = row % BR;
    if (o_qr < br_size) {
      const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
      const int gt = seq_query_start + q_start_in_seq + o_qr;
      IO_T* o_base =
          O + (static_cast<int64_t>(gt) * H_q + q_head_start + o_qh) * HEAD_DIM;
      if constexpr (HEAD_DIM == 128) {
        IO_T* o_dst = o_base + kg * 8;
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
          if constexpr (std::is_same_v<IO_T, __hip_bfloat16>) {
            o_dst[j] = __float2bfloat16(o_acc[ri][j] * inv_l);
            o_dst[j + 1] = __float2bfloat16(o_acc[ri][j + 1] * inv_l);
          } else {
            *reinterpret_cast<half2*>(o_dst + j) = __floats2half2_rn(
                o_acc[ri][j] * inv_l, o_acc[ri][j + 1] * inv_l);
          }
        }
      } else {
        IO_T* o_dst0 = o_base + kg * 8;
        IO_T* o_dst1 = o_base + 128 + kg * 8;
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
          if constexpr (std::is_same_v<IO_T, __hip_bfloat16>) {
            o_dst0[j] = __float2bfloat16(o_acc[ri][j] * inv_l);
            o_dst0[j + 1] = __float2bfloat16(o_acc[ri][j + 1] * inv_l);
            o_dst1[j] = __float2bfloat16(o_acc[ri][8 + j] * inv_l);
            o_dst1[j + 1] = __float2bfloat16(o_acc[ri][8 + j + 1] * inv_l);
          } else {
            *reinterpret_cast<half2*>(o_dst0 + j) = __floats2half2_rn(
                o_acc[ri][j] * inv_l, o_acc[ri][j + 1] * inv_l);
            *reinterpret_cast<half2*>(o_dst1 + j) = __floats2half2_rn(
                o_acc[ri][8 + j] * inv_l, o_acc[ri][8 + j + 1] * inv_l);
          }
        }
      }
    }
  }
}

template <int HEAD_DIM, int HEADS_PER_CTA, int BR_STEP, typename IO_T = half>
void fa_rdna2_prefill_paged_varlen_gqa_impl(
    torch::Tensor Q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor block_table, torch::Tensor cu_query_lens,
    torch::Tensor seq_lens, int64_t block_size, int64_t causal,
    int64_t sliding_window, double scale, torch::Tensor out) {
  TORCH_CHECK(Q.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda(),
              "Q/key_cache/value_cache must be on HIP device");
  TORCH_CHECK(
      block_table.is_cuda() && cu_query_lens.is_cuda() && seq_lens.is_cuda(),
      "block_table/cu_query_lens/seq_lens must be on HIP device");
  constexpr auto dtype =
      std::is_same_v<IO_T, half> ? torch::kHalf : torch::kBFloat16;
  TORCH_CHECK(Q.scalar_type() == dtype, "Q has wrong dtype for GQA prefill");
  TORCH_CHECK(key_cache.scalar_type() == dtype, "key_cache must match Q dtype");
  TORCH_CHECK(value_cache.scalar_type() == dtype,
              "value_cache must match Q dtype");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32,
              "block_table must be int32");
  TORCH_CHECK(cu_query_lens.scalar_type() == torch::kInt32,
              "cu_query_lens must be int32");
  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32,
              "seq_lens must be int32");
  TORCH_CHECK(Q.dim() == 3, "Q must be [num_tokens, H_q, D]");
  TORCH_CHECK(key_cache.dim() == 5, "key_cache must be 5D");
  TORCH_CHECK(value_cache.dim() == 5, "value_cache must be 5D");
  TORCH_CHECK(Q.size(2) == HEAD_DIM, "GQA prefill: head size mismatch");
  TORCH_CHECK(block_table.dim() == 2,
              "block_table must be [num_seqs, max_blocks]");
  fa_check_io(Q, out);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int H_kv = key_cache.size(1);
  const int max_blocks = block_table.size(0) > 1 ? (int)block_table.stride(0)
                                                 : (int)block_table.size(1);
  const int x_dim = key_cache.size(4);
  const int num_seqs = seq_lens.size(0);
  TORCH_CHECK(num_tokens > 0 && num_seqs > 0,
              "num_tokens/num_seqs must be > 0");
  TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
  const int kv_group_num = H_q / H_kv;
  TORCH_CHECK(kv_group_num % HEADS_PER_CTA == 0,
              "kv_group_num must be divisible by HEADS_PER_CTA");
  TORCH_CHECK(cu_query_lens.size(0) >= (int64_t)num_seqs + 1,
              "cu_query_lens must be at least [num_seqs+1]");

  constexpr int BC = 32;
  constexpr int THREADS = 256;
  constexpr int DSK = HEAD_DIM + 8;
  const int num_groups = kv_group_num / HEADS_PER_CTA;
  const int max_q_blocks = (num_tokens + BR_STEP - 1) / BR_STEP;
  dim3 grid(max_q_blocks * num_groups, H_kv, num_seqs);
  dim3 block(THREADS);
  size_t smem;
  if constexpr (HEAD_DIM == 128) {
    // sQ + 2 * sK + 2 * sV_pair
    smem = HEADS_PER_CTA * BR_STEP * DSK * sizeof(half) +
           2 * BC * DSK * sizeof(half) +
           2 * (BC / 2) * HEAD_DIM * sizeof(uint32_t);
  } else {
    // sQ + shared sKV
    smem =
        HEADS_PER_CTA * BR_STEP * DSK * sizeof(half) + BC * DSK * sizeof(half);
  }
  hipFuncSetAttribute(
      reinterpret_cast<const void*>(
          fa_prefill_paged_varlen_gqa_kernel<HEAD_DIM, HEADS_PER_CTA, BR_STEP,
                                             IO_T, false, false, IO_T>),
      hipFuncAttributeMaxDynamicSharedMemorySize, smem);
  fa_prefill_paged_varlen_gqa_kernel<HEAD_DIM, HEADS_PER_CTA, BR_STEP, IO_T,
                                     false, false, IO_T>
      <<<grid, block, smem, stream.stream()>>>(
          (const IO_T*)Q.data_ptr(), (const IO_T*)key_cache.data_ptr(),
          (const IO_T*)value_cache.data_ptr(),
          (const int*)block_table.data_ptr(),
          (const int*)cu_query_lens.data_ptr(), (const int*)seq_lens.data_ptr(),
          (int)key_cache.stride(0), (int)key_cache.stride(1),
          (int)key_cache.stride(2), (int)key_cache.stride(3),
          (int)key_cache.stride(4), (int)value_cache.stride(0),
          (int)value_cache.stride(1), (int)value_cache.stride(2),
          (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
          (int)block_size, x_dim, num_seqs, (IO_T*)out.data_ptr(), H_q, H_kv,
          kv_group_num, scale, (int)causal, (int)sliding_window, 0.0f, 0.0f,
          nullptr, nullptr);
  hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess,
              "fa_rdna2 GQA prefill launch failed: ", hipGetErrorString(err));
}

void fa_rdna2_prefill_paged_varlen_gqa(
    torch::Tensor Q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor block_table, torch::Tensor cu_query_lens,
    torch::Tensor seq_lens, int64_t block_size, int64_t causal,
    int64_t sliding_window, double scale, torch::Tensor out) {
  TORCH_CHECK(Q.dim() == 3 && key_cache.dim() == 5 && key_cache.size(1) > 0,
              "Q must be [num_tokens, H_q, D] and key_cache 5D");
  TORCH_CHECK(Q.size(2) == 128 || Q.size(2) == 256,
              "GQA prefill supports D=128 and D=256");
  TORCH_CHECK(
      Q.scalar_type() == torch::kHalf || Q.scalar_type() == torch::kBFloat16,
      "GQA prefill supports fp16 and bf16");
  const int kv_group_num = Q.size(1) / key_cache.size(1);
  const bool group_of_four = kv_group_num % 4 == 0;
  const bool even_group = kv_group_num % 2 == 0;
  auto run = [&](auto kernel_impl) {
    kernel_impl(Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
                block_size, causal, sliding_window, scale, out);
  };
  const bool bf16 = Q.scalar_type() == torch::kBFloat16;
  if (Q.size(2) == 128) {
    // D=128: ROWS = HEADS * BR = 64
    if (bf16) {
      if (group_of_four) {
        run(fa_rdna2_prefill_paged_varlen_gqa_impl<128, 4, 16, __hip_bfloat16>);
      } else if (even_group) {
        run(fa_rdna2_prefill_paged_varlen_gqa_impl<128, 2, 32, __hip_bfloat16>);
      } else {
        run(fa_rdna2_prefill_paged_varlen_gqa_impl<128, 1, 64, __hip_bfloat16>);
      }
    } else {
      if (group_of_four) {
        run(fa_rdna2_prefill_paged_varlen_gqa_impl<128, 4, 16>);
      } else if (even_group) {
        run(fa_rdna2_prefill_paged_varlen_gqa_impl<128, 2, 32>);
      } else {
        run(fa_rdna2_prefill_paged_varlen_gqa_impl<128, 1, 64>);
      }
    }
  } else {
    // D=256: ROWS = HEADS * BR = 32
    if (bf16) {
      if (group_of_four) {
        run(fa_rdna2_prefill_paged_varlen_gqa_impl<256, 4, 8, __hip_bfloat16>);
      } else if (even_group) {
        run(fa_rdna2_prefill_paged_varlen_gqa_impl<256, 2, 16, __hip_bfloat16>);
      } else {
        run(fa_rdna2_prefill_paged_varlen_gqa_impl<256, 1, 32, __hip_bfloat16>);
      }
    } else {
      if (group_of_four) {
        run(fa_rdna2_prefill_paged_varlen_gqa_impl<256, 4, 8>);
      } else if (even_group) {
        run(fa_rdna2_prefill_paged_varlen_gqa_impl<256, 2, 16>);
      } else {
        run(fa_rdna2_prefill_paged_varlen_gqa_impl<256, 1, 32>);
      }
    }
  }
}

// =====================================================================
// PAGED PREFILL HOST WRAPPER (INT8 PER-TOKEN-HEAD KV CACHE)
// =====================================================================
//
// Reads K/V from an int8 KV cache (K and V both [num_blocks, H_kv, D/x,
// block_size, x]), dequantizes inline using fp32 per-(position, head)
// scales, and runs the v3 wiki "live contract" pattern in the inner QK loop.
// k_scale/v_scale are [max_seq_len, H_kv] fp32: the kernels read KV position
// p of every sequence at row p. Q.K^T is scaled by 1/sqrt(D). Only tests call
// it: RDNA_ATTN rejects quantized KV caches (_can_run_fa_rdna2).
//
torch::Tensor fa_rdna2_prefill_paged_varlen_int8(
    torch::Tensor Q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor block_table, torch::Tensor cu_query_lens,
    torch::Tensor seq_lens, int64_t block_size, int64_t causal,
    int64_t sliding_window, int64_t kv_splits, torch::Tensor k_scale,
    torch::Tensor v_scale) {
  TORCH_CHECK(Q.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda(),
              "Q/key_cache/value_cache must be on HIP device");
  TORCH_CHECK(
      block_table.is_cuda() && cu_query_lens.is_cuda() && seq_lens.is_cuda(),
      "block_table/cu_query_lens/seq_lens must be on HIP device");
  TORCH_CHECK(k_scale.is_cuda() && v_scale.is_cuda(),
              "k_scale/v_scale must be on HIP device");
  TORCH_CHECK(Q.scalar_type() == torch::kHalf, "Q must be fp16");
  TORCH_CHECK(key_cache.scalar_type() == torch::kInt8,
              "int8 key_cache must be int8");
  TORCH_CHECK(value_cache.scalar_type() == torch::kInt8,
              "int8 value_cache must be int8");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32,
              "block_table must be int32");
  TORCH_CHECK(cu_query_lens.scalar_type() == torch::kInt32,
              "cu_query_lens must be int32");
  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32,
              "seq_lens must be int32");
  TORCH_CHECK(k_scale.scalar_type() == torch::kFloat32 &&
                  v_scale.scalar_type() == torch::kFloat32,
              "k_scale/v_scale must be float32");
  TORCH_CHECK(Q.dim() == 3, "Q must be [num_tokens, H_q, D]");
  TORCH_CHECK(key_cache.dim() == 5, "key_cache must be 5D");
  TORCH_CHECK(value_cache.dim() == 5, "value_cache must be 5D");
  TORCH_CHECK(Q.size(2) == 128 || Q.size(2) == 256, "D must be 128 or 256");
  TORCH_CHECK(key_cache.size(4) == value_cache.size(4), "x packing must match");
  TORCH_CHECK(key_cache.size(2) * key_cache.size(4) == (int64_t)Q.size(2),
              "D/x * x must equal D");
  TORCH_CHECK(block_table.dim() == 2,
              "block_table must be [num_seqs, max_blocks]");
  TORCH_CHECK(kv_splits >= 1 && kv_splits <= MAX_SPLITS,
              "kv_splits must be in [1, 16]");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int D = (int)Q.size(2);
  const int H_kv = key_cache.size(1);
  const int max_blocks = block_table.size(0) > 1 ? (int)block_table.stride(0)
                                                 : (int)block_table.size(1);
  const int x_dim = key_cache.size(4);
  const int num_seqs = seq_lens.size(0);
  TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
  const int kv_group_num = H_q / H_kv;
  const float scale = 1.0f / sqrtf((float)D);
  TORCH_CHECK(num_tokens > 0, "num_tokens must be > 0");
  TORCH_CHECK(num_seqs > 0, "num_seqs must be > 0");
  TORCH_CHECK(cu_query_lens.size(0) >= (int64_t)num_seqs + 1,
              "cu_query_lens must be at least [num_seqs+1]");

  auto half_opts =
      torch::TensorOptions().dtype(torch::kHalf).device(Q.device());
  auto float_opts =
      torch::TensorOptions().dtype(torch::kFloat32).device(Q.device());
  // Fresh output; see fa_rdna2_decode_paged_fp8.
  auto O = torch::zeros({num_tokens, H_q, D}, half_opts);
  // Partial layout [N, H_q, kv_splits, D] (M/L without D), as for the fp16
  // split-K wrapper: the int8 split-K kernels and the shared reduce kernels
  // index slot (token * H_q + h_q) * kv_splits + split. Own persist slots,
  // so an int8 call never regrows or overwrites the fp16 split-K partials.
  auto O_partial = rdna2_persist_zeros(
      g_pref_i8_Op, {num_tokens, H_q, (int)kv_splits, D}, float_opts);
  auto M_partial = rdna2_persist_zeros(
      g_pref_i8_Mp, {num_tokens, H_q, (int)kv_splits}, float_opts);
  auto L_partial = rdna2_persist_zeros(
      g_pref_i8_Lp, {num_tokens, H_q, (int)kv_splits}, float_opts);

  const int max_q_blocks = (num_tokens + BR_PREFILL - 1) / BR_PREFILL;

  if (D == 128) {
    constexpr int HEAD_DIM = 128;
    constexpr int THREADS = 128;
    constexpr int BC_LOC = 64;
    constexpr int BR_PREFILL_LOC = BR_PREFILL;
    dim3 grid(max_q_blocks, H_q, num_seqs * (int)kv_splits);
    dim3 block(THREADS);
    size_t smem = BR_PREFILL_LOC * HEAD_DIM * sizeof(half) +
                  BC_LOC * HEAD_DIM * sizeof(int8_t) * 2 +
                  BC_LOC * BR_PREFILL_LOC * sizeof(float) +
                  BR_PREFILL_LOC * sizeof(float) * 3 +
                  BR_PREFILL_LOC * HEAD_DIM * sizeof(float) +
                  BC_LOC * sizeof(float) * 2 +
                  (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(reinterpret_cast<const void*>(
                            fa_prefill_paged_varlen_splitk_kernel_int8_128),
                        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_prefill_paged_varlen_splitk_kernel_int8_128<<<grid, block, smem,
                                                     stream.stream()>>>(
        (const half*)Q.data_ptr(), (const int8_t*)key_cache.data_ptr(),
        (const int8_t*)value_cache.data_ptr(),
        (const int*)block_table.data_ptr(),
        (const int*)cu_query_lens.data_ptr(), (const int*)seq_lens.data_ptr(),
        (int)key_cache.stride(0), (int)key_cache.stride(1),
        (int)key_cache.stride(2), (int)key_cache.stride(3),
        (int)key_cache.stride(4), (int)value_cache.stride(0),
        (int)value_cache.stride(1), (int)value_cache.stride(2),
        (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
        (int)block_size, x_dim, num_seqs, (int)kv_splits,
        (float*)O_partial.data_ptr(), (float*)M_partial.data_ptr(),
        (float*)L_partial.data_ptr(), H_q, H_kv, kv_group_num, scale,
        (int)causal, (int)sliding_window, (const float*)k_scale.data_ptr(),
        (const float*)v_scale.data_ptr());
    dim3 reduce_grid(max_q_blocks, H_q, 1);
    dim3 reduce_block(HEAD_DIM);
    fa_prefill_paged_varlen_splitk_reduce_kernel_128<<<
        reduce_grid, reduce_block, 0, stream.stream()>>>(
        (const float*)O_partial.data_ptr(), (const float*)M_partial.data_ptr(),
        (const float*)L_partial.data_ptr(), (half*)O.data_ptr(), max_q_blocks,
        H_q, (int)kv_splits, H_q * HEAD_DIM, HEAD_DIM, num_tokens);
  } else {
    constexpr int HEAD_DIM = 256;
    constexpr int THREADS = 256;
    constexpr int BC_LOC = 32;
    constexpr int BR_PREFILL_LOC = BR_PREFILL;
    dim3 grid(max_q_blocks, H_q, num_seqs * (int)kv_splits);
    dim3 block(THREADS);
    size_t smem = BR_PREFILL_LOC * HEAD_DIM * sizeof(half) +
                  BC_LOC * HEAD_DIM * sizeof(int8_t) * 2 +
                  BC_LOC * BR_PREFILL_LOC * sizeof(float) +
                  BR_PREFILL_LOC * sizeof(float) * 3 +
                  BR_PREFILL_LOC * HEAD_DIM * sizeof(float) +
                  BC_LOC * sizeof(float) * 2 +
                  (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(reinterpret_cast<const void*>(
                            fa_prefill_paged_varlen_splitk_kernel_int8_256),
                        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_prefill_paged_varlen_splitk_kernel_int8_256<<<grid, block, smem,
                                                     stream.stream()>>>(
        (const half*)Q.data_ptr(), (const int8_t*)key_cache.data_ptr(),
        (const int8_t*)value_cache.data_ptr(),
        (const int*)block_table.data_ptr(),
        (const int*)cu_query_lens.data_ptr(), (const int*)seq_lens.data_ptr(),
        (int)key_cache.stride(0), (int)key_cache.stride(1),
        (int)key_cache.stride(2), (int)key_cache.stride(3),
        (int)key_cache.stride(4), (int)value_cache.stride(0),
        (int)value_cache.stride(1), (int)value_cache.stride(2),
        (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
        (int)block_size, x_dim, num_seqs, (int)kv_splits,
        (float*)O_partial.data_ptr(), (float*)M_partial.data_ptr(),
        (float*)L_partial.data_ptr(), H_q, H_kv, kv_group_num, scale,
        (int)causal, (int)sliding_window, (const float*)k_scale.data_ptr(),
        (const float*)v_scale.data_ptr());
    dim3 reduce_grid(max_q_blocks, H_q, 1);
    dim3 reduce_block(HEAD_DIM);
    fa_prefill_paged_varlen_splitk_reduce_kernel_256<<<
        reduce_grid, reduce_block, 0, stream.stream()>>>(
        (const float*)O_partial.data_ptr(), (const float*)M_partial.data_ptr(),
        (const float*)L_partial.data_ptr(), (half*)O.data_ptr(), max_q_blocks,
        H_q, (int)kv_splits, H_q * HEAD_DIM, HEAD_DIM, num_tokens);
  }
  hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess,
              "fa_rdna2 paged prefill varlen int8 launch failed: ",
              hipGetErrorString(err));
  return O;
}

// =====================================================================
// INT8 PER-TOKEN-HEAD DECODE HOST WRAPPER
// =====================================================================
//
// Same shape as fa_rdna2_decode_paged_fp8 but reads int8 K/V cache and
// dequantizes inline using per-(token, head) fp32 scales. Dispatches the
// new templated `fa_decode_paged_splitk_kernel<int8_t, false, true>` (D=128)
// and `fa_decode_paged_splitk_kernel_256<int8_t, false, true>` (D=256) —
// same shape as the FP8 template (`__launch_bounds__(128/256, 1)`, BC=64/32
// smem tiles of dequantized fp16 K/V), so the FP8 occupancy-fixed kernel
// is reused as-is for int8 KV.
//
// Layout expected (matches
// triton_reshape_and_cache_flash_per_token_head_quant):
//   key_cache   : [num_blocks, H_kv, D, block_size, 1] int8 (x_dim=1)
//   value_cache : [num_blocks, H_kv, D, block_size, 1] int8
//   k_scale     : [num_tokens, H_kv] fp32 — per-(token, head) K scale
//   v_scale     : [num_tokens, H_kv] fp32 — per-(token, head) V scale
//
torch::Tensor fa_rdna2_decode_paged_int8(
    torch::Tensor Q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor block_table, torch::Tensor seq_lens, int64_t block_size,
    int64_t kv_splits, int64_t sliding_window, torch::Tensor k_scale,
    torch::Tensor v_scale) {
  TORCH_CHECK(Q.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda(),
              "Q/key_cache/value_cache must be on HIP device");
  TORCH_CHECK(Q.scalar_type() == torch::kHalf, "Q must be fp16");
  TORCH_CHECK(key_cache.scalar_type() == torch::kInt8,
              "int8 key_cache must be int8");
  TORCH_CHECK(value_cache.scalar_type() == torch::kInt8,
              "int8 value_cache must be int8");
  TORCH_CHECK(k_scale.scalar_type() == torch::kFloat32 &&
                  v_scale.scalar_type() == torch::kFloat32,
              "k_scale/v_scale must be float32");
  TORCH_CHECK(k_scale.dim() == 2 && v_scale.dim() == 2,
              "k_scale/v_scale must be 2D [num_tokens, H_kv]");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int D = (int)Q.size(2);
  const int H_kv = key_cache.size(1);
  const int max_blocks = block_table.size(0) > 1 ? (int)block_table.stride(0)
                                                 : (int)block_table.size(1);
  const int x_dim = key_cache.size(4);
  TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
  const int kv_group_num = H_q / H_kv;
  const float scale = 1.0f / sqrtf((float)D);

  auto float_opts =
      torch::TensorOptions().dtype(torch::kFloat32).device(Q.device());
  auto half_opts =
      torch::TensorOptions().dtype(torch::kHalf).device(Q.device());

  auto O_partial = rdna2_persist_zeros(
      g_dec_Op, {num_tokens, H_q, (int)kv_splits, D}, float_opts);
  auto M_partial = rdna2_persist_zeros(
      g_dec_Mp, {num_tokens, H_q, (int)kv_splits}, float_opts);
  auto L_partial = rdna2_persist_zeros(
      g_dec_Lp, {num_tokens, H_q, (int)kv_splits}, float_opts);
  // The returned attention output must be a fresh tensor: callers (and
  // torch.compile, which treats op outputs as new storage) can hold it while
  // the next layer's attention runs.
  auto O = torch::zeros({num_tokens, H_q, D}, half_opts);

  dim3 grid1(num_tokens, H_q, (int)kv_splits);

  if (D == 128) {
    constexpr int HEAD_DIM = 128;
    constexpr int THREADS = 128;
    dim3 block1(THREADS);
    size_t smem1 = HEAD_DIM * sizeof(half) +
                   BC * (HEAD_DIM + 8) * sizeof(half) * 2 + BC * sizeof(float) +
                   (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(reinterpret_cast<const void*>(
                            fa_decode_paged_splitk_kernel<int8_t, false, true>),
                        hipFuncAttributeMaxDynamicSharedMemorySize, smem1);
    fa_decode_paged_splitk_kernel<int8_t, false, true>
        <<<grid1, block1, smem1, stream.stream()>>>(
            (const half*)Q.data_ptr(), (const int8_t*)key_cache.data_ptr(),
            (const int8_t*)value_cache.data_ptr(),
            (const int*)block_table.data_ptr(), (const int*)seq_lens.data_ptr(),
            (int)key_cache.stride(0), (int)key_cache.stride(1),
            (int)key_cache.stride(2), (int)key_cache.stride(3),
            (int)key_cache.stride(4), (int)value_cache.stride(0),
            (int)value_cache.stride(1), (int)value_cache.stride(2),
            (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
            (int)block_size, x_dim, (float*)O_partial.data_ptr(),
            (float*)M_partial.data_ptr(), (float*)L_partial.data_ptr(),
            num_tokens, H_q, H_kv, (int)kv_splits, kv_group_num, scale,
            (int)sliding_window, 0.0f,
            0.0f,  // scalar scales unused; IS_INT8 path uses per-tok ptrs
            (const float*)k_scale.data_ptr(), (const float*)v_scale.data_ptr(),
            nullptr, 0);
  } else if (D == 256) {
    constexpr int HEAD_DIM = 256;
    constexpr int THREADS = 256;
    constexpr int BC_LOC = BC_256;
    dim3 block1(THREADS);
    size_t smem1 = HEAD_DIM * sizeof(half) +
                   BC_LOC * (HEAD_DIM + 8) * sizeof(half) * 2 +
                   BC_LOC * sizeof(float) + (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(
        reinterpret_cast<const void*>(
            fa_decode_paged_splitk_kernel_256<int8_t, false, true>),
        hipFuncAttributeMaxDynamicSharedMemorySize, smem1);
    fa_decode_paged_splitk_kernel_256<int8_t, false, true>
        <<<grid1, block1, smem1, stream.stream()>>>(
            (const half*)Q.data_ptr(), (const int8_t*)key_cache.data_ptr(),
            (const int8_t*)value_cache.data_ptr(),
            (const int*)block_table.data_ptr(), (const int*)seq_lens.data_ptr(),
            (int)key_cache.stride(0), (int)key_cache.stride(1),
            (int)key_cache.stride(2), (int)key_cache.stride(3),
            (int)key_cache.stride(4), (int)value_cache.stride(0),
            (int)value_cache.stride(1), (int)value_cache.stride(2),
            (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
            (int)block_size, x_dim, (float*)O_partial.data_ptr(),
            (float*)M_partial.data_ptr(), (float*)L_partial.data_ptr(),
            num_tokens, H_q, H_kv, (int)kv_splits, kv_group_num, scale,
            (int)sliding_window, 0.0f, 0.0f, (const float*)k_scale.data_ptr(),
            (const float*)v_scale.data_ptr(), nullptr, 0);
  } else {
    TORCH_CHECK(false, "int8 decode: only HEAD_DIM=128 or 256 supported");
  }

  // Stage 2: combine partials across splits (kernel writes raw o_acc +
  // m_i + l_i, this kernel does the per-split online-softmax rescale and
  // divides by l_total). Must run even for kv_splits=1 because the
  // decode kernel writes unnormalized o_acc. Mirrors the FP8/fp16 path.
  dim3 grid2(num_tokens, H_q);
  dim3 block2(D);
  size_t smem2 = (3 * (int)kv_splits + 1) * sizeof(float);
  fa_decode_combine_kernel<<<grid2, block2, smem2, stream.stream()>>>(
      (const float*)O_partial.data_ptr(), (const float*)M_partial.data_ptr(),
      (const float*)L_partial.data_ptr(), (half*)O.data_ptr(), num_tokens, H_q,
      (int)kv_splits, D);
  hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess, "fa_rdna2 int8 decode combine launch failed: ",
              hipGetErrorString(err));
  return O;
}

// =====================================================================
// INT8 PER-(TOKEN, HEAD) KV-CACHE WRITER (reshape_and_cache_int8_rdna2)
// =====================================================================
//
// Symmetric signed int8 quantize + write. Layout (matches RDNA_ATTN
// `get_kv_cache_shape` for cache_dtype_str == "int8_per_token_head"):
//   kv_cache: [2, num_blocks, H_kv, D + 4, block_size] int8
//     - kv_cache[0, b, h, 0..D, s]      : K int8 bytes (packed)
//     - kv_cache[0, b, h, D..D + 4, s]  : K fp32 scale bytes (raw LE)
//     - kv_cache[1, ...]                : V same
//
// One CTA per (token, head). Block size = HEAD_DIM threads (matches the
// decode kernel's warp32 layout). Per-(token, head) absmax reduction via
// warp_reduce_max + block_reduce_max (same helpers as the decode kernel).
//
// Scale = max(absmax / 127, 1e-6) per the kv-int8.md wiki contract.
// Quantize: q[d] = round(K[d] / scale), clamp [-127, 127].
// Store one int8 per D-element per slot. Scale stored as 4 LE bytes
// (raw fp32 bits) at position D per slot.
//
// No atomic add needed — each (token, head) pair is written by exactly
// one CTA so writes are race-free.
//
template <int HEAD_DIM>
__global__
__launch_bounds__(HEAD_DIM, 4) void reshape_and_cache_int8_rdna2_kernel(
    const half* __restrict__ key,    // [num_tokens, H_kv, D]
    const half* __restrict__ value,  // [num_tokens, H_kv, D]
    int8_t* __restrict__ key_cache,  // base of K cache [num_blocks, H_kv, D+4,
                                     // block_size]
    int8_t* __restrict__ value_cache,      // base of V cache [num_blocks, H_kv,
                                           // D+4, block_size]
    const int* __restrict__ slot_mapping,  // [num_tokens]
    const int num_tokens, const int H_kv, const int block_size) {
  const int token_idx = blockIdx.x;
  const int h_kv = blockIdx.y;
  const int d = threadIdx.x;

  // Slot for this token (-1 sentinel = skip).
  const int slot = slot_mapping[token_idx];
  if (slot < 0) return;
  if (token_idx >= num_tokens || h_kv >= H_kv) return;

  const int block_idx = slot / block_size;
  const int slot_in_block = slot % block_size;

  // Per-(token, head) absmax via warp+block reduce.
  __shared__ float shared[10];
  __shared__ float s_k_scale_sh;
  __shared__ float s_v_scale_sh;

  const half* k_row = key + (token_idx * H_kv + h_kv) * HEAD_DIM;
  const half* v_row = value + (token_idx * H_kv + h_kv) * HEAD_DIM;

  float k_x = (d < HEAD_DIM) ? __half2float(k_row[d]) : 0.0f;
  float v_x = (d < HEAD_DIM) ? __half2float(v_row[d]) : 0.0f;
  float k_amax_t = fabsf(k_x);
  float v_amax_t = fabsf(v_x);

  k_amax_t = warp_reduce_max(k_amax_t);
  v_amax_t = warp_reduce_max(v_amax_t);
  k_amax_t = block_reduce_max(k_amax_t, shared);
  v_amax_t = block_reduce_max(v_amax_t, shared);

  if (d == 0) {
    s_k_scale_sh = fmaxf(k_amax_t / 127.0f, 1e-6f);
    s_v_scale_sh = fmaxf(v_amax_t / 127.0f, 1e-6f);
  }
  __syncthreads();

  const float k_inv = 1.0f / s_k_scale_sh;
  const float v_inv = 1.0f / s_v_scale_sh;

  // Contiguous-layout strides for [num_blocks, H_kv, D+4, block_size] int8.
  //   stride_block = H_kv * (D+4) * block_size
  //   stride_h     = (D+4) * block_size
  //   stride_d     = block_size  (one slot at a time)
  //   stride_s     = 1           (innermost)
  const int row_bytes = (HEAD_DIM + 4) * block_size;
  int8_t* k_dst = key_cache + block_idx * (H_kv * row_bytes) + h_kv * row_bytes;
  int8_t* v_dst =
      value_cache + block_idx * (H_kv * row_bytes) + h_kv * row_bytes;

  // Quantize + write one int8 per thread (D bytes per slot).
  if (d < HEAD_DIM) {
    const float kq = roundf(k_x * k_inv);
    const float vq = roundf(v_x * v_inv);
    const int8_t kb = (int8_t)max(-127, min(127, (int)kq));
    const int8_t vb = (int8_t)max(-127, min(127, (int)vq));
    k_dst[d * block_size + slot_in_block] = kb;
    v_dst[d * block_size + slot_in_block] = vb;
  }

  // Scale bytes (raw fp32 LE) — 4 threads (d=0..3) each write 1 byte.
  // Per the wiki, "Pack store as int (4×i8)" — equivalent to storing the
  // 4 raw fp32 bytes at consecutive int8 positions.
  if (d < 4) {
    const int32_t k_bits = __float_as_int(s_k_scale_sh);
    const int32_t v_bits = __float_as_int(s_v_scale_sh);
    k_dst[(HEAD_DIM + d) * block_size + slot_in_block] =
        (int8_t)((k_bits >> (d * 8)) & 0xFF);
    v_dst[(HEAD_DIM + d) * block_size + slot_in_block] =
        (int8_t)((v_bits >> (d * 8)) & 0xFF);
  }
}

// Host wrapper: quantizes fp16 K/V to int8 with per-(token, head) scales
// and writes them into the interleaved kv_cache (D bytes data + 4 bytes
// scale per slot, per the kv-int8.md wiki contract).
//
// Inputs:
//   key            : [num_tokens, H_kv, D] fp16
//   value          : [num_tokens, H_kv, D] fp16
//   kv_cache       : [2, num_blocks, H_kv, D + 4, block_size] int8
//                    (in-place write — K cache at slice 0, V at slice 1)
//   slot_mapping   : [num_tokens] int32 — global slot per token (-1 = skip)
//
void reshape_and_cache_int8_rdna2(torch::Tensor key, torch::Tensor value,
                                  torch::Tensor kv_cache,
                                  torch::Tensor slot_mapping) {
  TORCH_CHECK(key.is_cuda() && value.is_cuda() && kv_cache.is_cuda() &&
                  slot_mapping.is_cuda(),
              "key/value/kv_cache/slot_mapping must be on HIP device");
  TORCH_CHECK(
      key.scalar_type() == torch::kHalf && value.scalar_type() == torch::kHalf,
      "key/value must be fp16");
  TORCH_CHECK(kv_cache.scalar_type() == torch::kInt8, "kv_cache must be int8");
  TORCH_CHECK(slot_mapping.scalar_type() == torch::kInt32,
              "slot_mapping must be int32");
  TORCH_CHECK(key.dim() == 3 && value.dim() == 3,
              "key/value must be [num_tokens, H_kv, D]");
  TORCH_CHECK(kv_cache.dim() == 5 && kv_cache.size(0) == 2,
              "kv_cache must be [2, num_blocks, H_kv, D + 4, block_size]");
  TORCH_CHECK(slot_mapping.dim() == 1, "slot_mapping must be [num_tokens]");

  const int num_tokens = (int)key.size(0);
  const int H_kv = (int)key.size(1);
  const int D = (int)key.size(2);
  TORCH_CHECK(value.size(0) == num_tokens && value.size(1) == H_kv &&
                  value.size(2) == D,
              "key/value shape mismatch");
  TORCH_CHECK(kv_cache.size(2) == H_kv, "H_kv mismatch");
  TORCH_CHECK(kv_cache.size(3) == D + 4,
              "kv_cache D dim must be D + 4 (interleaved scale bytes)");
  TORCH_CHECK(kv_cache.size(1) > 0, "num_blocks must be > 0");
  TORCH_CHECK(
      D == 128 || D == 256,
      "reshape_and_cache_int8_rdna2: only HEAD_DIM=128 or 256 supported");

  const int block_size = (int)kv_cache.size(4);
  TORCH_CHECK(block_size % 4 == 0,
              "block_size must be a multiple of 4 (4-byte scale alignment)");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(key));
  auto stream = at::cuda::getCurrentCUDAStream();

  int8_t* k_cache_ptr = (int8_t*)kv_cache.data_ptr();  // slice 0 base
  // Slice 1 base = base + 1 * stride(0). The slice 0/1 separation is the
  // outermost kv dim; stride(0) is num_blocks * H_kv * (D+4) * block_size.
  int8_t* v_cache_ptr = k_cache_ptr + kv_cache.stride(0);

  dim3 grid(num_tokens, H_kv);
  if (D == 128) {
    reshape_and_cache_int8_rdna2_kernel<128><<<grid, 128, 0, stream.stream()>>>(
        (const half*)key.data_ptr(), (const half*)value.data_ptr(), k_cache_ptr,
        v_cache_ptr, (const int*)slot_mapping.data_ptr(), num_tokens, H_kv,
        block_size);
  } else {
    reshape_and_cache_int8_rdna2_kernel<256><<<grid, 256, 0, stream.stream()>>>(
        (const half*)key.data_ptr(), (const half*)value.data_ptr(), k_cache_ptr,
        v_cache_ptr, (const int*)slot_mapping.data_ptr(), num_tokens, H_kv,
        block_size);
  }
  hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess, "reshape_and_cache_int8_rdna2 launch failed: ",
              hipGetErrorString(err));
}

// =====================================================================
// FP16 FLASH KV-CACHE WRITER (reshape_and_cache_flash_rdna2)
// =====================================================================
//
// Stride-aware port of triton_reshape_and_cache_flash for FA-RDNA2:
//   K 5D: [num_blocks, H_kv, D/x, block_size, x]  (x-innermost packed)
//   V 4D: [num_blocks, H_kv, D, block_size]       (slot-innermost)
// Hybrid GDN pages pad stride(0) past packed numel; using the tensor's
// real strides (not packed H*D*bs) is what keeps writes in-page.
//
// One CTA per token, 128 threads walk H*D. slot_mapping[t] < 0 = skip.

template <typename SlotT>
__global__ __launch_bounds__(128, 4) void reshape_and_cache_flash_rdna2_kernel(
    const half* __restrict__ key, const half* __restrict__ value,
    half* __restrict__ key_cache, half* __restrict__ value_cache,
    const SlotT* __restrict__ slot_mapping, int num_tokens, int H, int D,
    int block_size, int x, int64_t key_stride, int64_t value_stride,
    int64_t k_s0, int64_t k_s1, int64_t k_s2, int64_t k_s3, int64_t k_s4,
    int64_t v_s0, int64_t v_s1, int64_t v_s2, int64_t v_s3,
    int64_t num_blocks) {
  const int token = blockIdx.x;
  if (token >= num_tokens) {
    return;
  }
  const int64_t slot = static_cast<int64_t>(slot_mapping[token]);
  if (slot < 0) {
    return;
  }
  const int64_t block_idx = slot / block_size;
  const int64_t block_off = slot % block_size;
  if (block_idx < 0 || block_idx >= num_blocks) {
    return;
  }
  const int n = H * D;
  const half* ksrc = key + static_cast<int64_t>(token) * key_stride;
  const half* vsrc = value + static_cast<int64_t>(token) * value_stride;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int h = i / D;
    const int d = i % D;
    const int64_t k_idx = block_idx * k_s0 + static_cast<int64_t>(h) * k_s1 +
                          static_cast<int64_t>(d / x) * k_s2 +
                          block_off * k_s3 + static_cast<int64_t>(d % x) * k_s4;
    const int64_t v_idx = block_idx * v_s0 + static_cast<int64_t>(h) * v_s1 +
                          static_cast<int64_t>(d) * v_s2 + block_off * v_s3;
    key_cache[k_idx] = ksrc[i];
    value_cache[v_idx] = vsrc[i];
  }
}

void reshape_and_cache_flash_rdna2(torch::Tensor key, torch::Tensor value,
                                   torch::Tensor key_cache,
                                   torch::Tensor value_cache,
                                   torch::Tensor slot_mapping) {
  TORCH_CHECK(key.is_cuda() && value.is_cuda() && key_cache.is_cuda() &&
                  value_cache.is_cuda() && slot_mapping.is_cuda(),
              "reshape_and_cache_flash_rdna2: all tensors must be on HIP");
  TORCH_CHECK(key.scalar_type() == torch::kHalf &&
                  value.scalar_type() == torch::kHalf &&
                  key_cache.scalar_type() == torch::kHalf &&
                  value_cache.scalar_type() == torch::kHalf,
              "reshape_and_cache_flash_rdna2: fp16 only");
  TORCH_CHECK(key.dim() == 3 && value.dim() == 3,
              "key/value must be [num_tokens, H_kv, D]");
  TORCH_CHECK(key_cache.dim() == 5, "key_cache must be 5D [nb, H, D/x, bs, x]");
  TORCH_CHECK(value_cache.dim() == 4, "value_cache must be 4D [nb, H, D, bs]");
  TORCH_CHECK(slot_mapping.dim() == 1, "slot_mapping must be 1D");
  TORCH_CHECK(slot_mapping.scalar_type() == torch::kInt ||
                  slot_mapping.scalar_type() == torch::kLong,
              "slot_mapping must be int32 or int64");

  const int num_tokens =
      static_cast<int>(std::min(slot_mapping.size(0), key.size(0)));
  const int H = static_cast<int>(key.size(1));
  const int D = static_cast<int>(key.size(2));
  const int x = static_cast<int>(key_cache.size(4));
  const int block_size = static_cast<int>(key_cache.size(3));
  TORCH_CHECK(x > 0 && D % x == 0, "head_size must be divisible by x");
  TORCH_CHECK(key_cache.size(1) == H && key_cache.size(2) == D / x,
              "key_cache H/D mismatch");
  TORCH_CHECK(value_cache.size(1) == H && value_cache.size(2) == D &&
                  value_cache.size(3) == block_size,
              "value_cache shape mismatch");
  if (num_tokens == 0) {
    return;
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(key));
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(num_tokens);
  dim3 block(128);
  const half* k_ptr = reinterpret_cast<const half*>(key.data_ptr());
  const half* v_ptr = reinterpret_cast<const half*>(value.data_ptr());
  half* kc_ptr = reinterpret_cast<half*>(key_cache.data_ptr());
  half* vc_ptr = reinterpret_cast<half*>(value_cache.data_ptr());
  const int64_t ks0 = key.stride(0);
  const int64_t vs0 = value.stride(0);
  const int64_t k0 = key_cache.stride(0);
  const int64_t k1 = key_cache.stride(1);
  const int64_t k2 = key_cache.stride(2);
  const int64_t k3 = key_cache.stride(3);
  const int64_t k4 = key_cache.stride(4);
  const int64_t v0 = value_cache.stride(0);
  const int64_t v1 = value_cache.stride(1);
  const int64_t v2 = value_cache.stride(2);
  const int64_t v3 = value_cache.stride(3);
  if (slot_mapping.scalar_type() == torch::kInt) {
    reshape_and_cache_flash_rdna2_kernel<int32_t>
        <<<grid, block, 0, stream.stream()>>>(
            k_ptr, v_ptr, kc_ptr, vc_ptr, slot_mapping.data_ptr<int32_t>(),
            num_tokens, H, D, block_size, x, ks0, vs0, k0, k1, k2, k3, k4, v0,
            v1, v2, v3, key_cache.size(0));
  } else {
    reshape_and_cache_flash_rdna2_kernel<int64_t>
        <<<grid, block, 0, stream.stream()>>>(
            k_ptr, v_ptr, kc_ptr, vc_ptr, slot_mapping.data_ptr<int64_t>(),
            num_tokens, H, D, block_size, x, ks0, vs0, k0, k1, k2, k3, k4, v0,
            v1, v2, v3, key_cache.size(0));
  }
  hipError_t err = hipGetLastError();
  TORCH_CHECK(
      err == hipSuccess,
      "reshape_and_cache_flash_rdna2 launch failed: ", hipGetErrorString(err));
}

// Register-streaming INT4 split-K decode kernel (D=128 | D=256).
// Always runs 128 threads (4 Wave32s) for higher Wave32 CU occupancy, uses
// pipelined QK loads + coalesced 4-token pipelined V loads (uint32 = 8 nibbles
// per lane), and defers reduction to a single epilogue pass via ~4 KB LDS.
template <int HEAD_DIM>
__global__ __launch_bounds__(128)
    __attribute__((amdgpu_waves_per_eu(4, 8))) void fa_decode_paged_splitk_int4_reg_kernel(
        const half* __restrict__ Q, const uint8_t* __restrict__ key_cache,
        const uint8_t* __restrict__ value_cache,
        const int* __restrict__ block_table, const int* __restrict__ seq_lens,
        const int max_blocks, const int block_size,
        float* __restrict__ O_partial, float* __restrict__ M_partial,
        float* __restrict__ L_partial, const int num_tokens, const int H_q,
        const int H_kv, const int kv_splits, const int kv_group_num,
        const float scale, const int sliding_window,
        const int* __restrict__ cu_query_lens, const int num_seqs,
        const Int4KvLayout int4) {
  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256,
                "fa_decode_paged_splitk_int4_reg_kernel requires D=128 or 256");
  constexpr int THREADS = 128;
  constexpr int BC = 32;
  constexpr int QK_LANES = HEAD_DIM / 16;               // 8 or 16
  constexpr int QK_TOKS_PER_STEP = THREADS / QK_LANES;  // 16 or 8
  constexpr int QK_STEPS = BC / QK_TOKS_PER_STEP;       // 2 or 4
  constexpr int PV_LANES = HEAD_DIM / 8;                // 16 or 32
  constexpr int PV_GROUPS = THREADS / PV_LANES;         // 8 or 4
  constexpr int PV_STEPS = BC / PV_GROUPS;              // 4 or 8
  constexpr int PV_BATCH = 4;

  const int token_idx = blockIdx.x;
  const int h_q = blockIdx.y;
  const int split = blockIdx.z;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (token_idx >= num_tokens || h_q >= H_q || split >= kv_splits) return;

  int seq_len;
  const int seq = fa_decode_token_seq(cu_query_lens, num_seqs, token_idx,
                                      seq_lens, seq_len);
  const int64_t partial_base =
      (static_cast<int64_t>(token_idx) * H_q + h_q) * kv_splits + split;
  if (seq_len <= 0) {
    for (int d = t; d < HEAD_DIM; d += THREADS) {
      O_partial[partial_base * HEAD_DIM + d] = 0.0f;
    }
    if (t == 0) {
      M_partial[partial_base] = -INFINITY;
      L_partial[partial_base] = 0.0f;
    }
    return;
  }

  __shared__ alignas(16) half sQ[HEAD_DIM];
  __shared__ float sScore[BC];
  __shared__ float sP[BC];
  __shared__ uint64_t s_int4_data[2][BC];
  __shared__ uint64_t s_int4_scales[2][BC];
  __shared__ float sReduce[PV_GROUPS * HEAD_DIM];
  __shared__ float sM_new;
  __shared__ float sL_inc;

  for (int d = t; d < HEAD_DIM; d += THREADS) {
    sQ[d] = Q[(static_cast<int64_t>(token_idx) * H_q + h_q) * HEAD_DIM + d];
  }
  __syncthreads();
  if (int4.use_rht) {
    vllm::int4_kv::rdna2_rht32_shared(sQ, HEAD_DIM, t, THREADS);
  }

  const int sub = t & (QK_LANES - 1);
  const int tok_in_step = t / QK_LANES;
  const int q_grp = sub >> 1;
  const uint4 q_u4_0 = *reinterpret_cast<const uint4*>(&sQ[sub * 16]);
  const uint4 q_u4_1 = *reinterpret_cast<const uint4*>(&sQ[sub * 16 + 8]);
  const half2* q_h2_0 = reinterpret_cast<const half2*>(&q_u4_0);
  const half2* q_h2_1 = reinterpret_cast<const half2*>(&q_u4_1);

  const int pv_lane = t & (PV_LANES - 1);
  const int pv_grp = t / PV_LANES;
  const int pv_meta_grp = pv_lane >> 2;
  const int64_t k_ss3 = int4.scale_stride[0][3];
  const int64_t v_meta_off =
      static_cast<int64_t>(pv_meta_grp) * int4.scale_stride[1][3];

  const float scale_log2 = scale * 1.4426950408889634f;
  float m_i = -INFINITY;
  float l_i = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float acc_bias = 0.0f;

  const int* my_block_table =
      block_table + static_cast<int64_t>(seq) * max_blocks;
  const int kv_lo =
      sliding_window > 0 ? max(0, seq_len - sliding_window) / BC * BC : 0;
  const int tokens_per_split =
      ((seq_len - kv_lo + kv_splits - 1) / kv_splits + BC - 1) / BC * BC;
  const int blk_start = kv_lo + split * tokens_per_split;
  const int blk_end = min(blk_start + tokens_per_split, seq_len);

  for (int n = blk_start; n < blk_end; n += BC) {
    const int blk_size = min(BC, blk_end - n);
    if (t < BC) {
      const int n_global = n + t;
      const bool ok = (t < blk_size);
      const int64_t physical_block =
          ok ? my_block_table[n_global / block_size] : 0;
      const int64_t slot = ok ? (n_global % block_size) : 0;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const auto& ds = int4.data_stride[side];
        const auto& ss = int4.scale_stride[side];
        const uint8_t* data = (side == 0) ? key_cache : value_cache;
        s_int4_data[side][t] = reinterpret_cast<uint64_t>(
            data + physical_block * ds[0] + static_cast<int64_t>(h_kv) * ds[1] +
            slot * ds[2]);
        s_int4_scales[side][t] = reinterpret_cast<uint64_t>(
            int4.scales[side] + physical_block * ss[0] +
            static_cast<int64_t>(h_kv) * ss[1] + slot * ss[2]);
      }
    }
    __syncthreads();

    uint32_t k_w0[QK_STEPS];
    uint32_t k_w1[QK_STEPS];
    uint32_t k_m[QK_STEPS];
    bool k_act[QK_STEPS];
#pragma unroll
    for (int step = 0; step < QK_STEPS; ++step) {
      const int n_local = step * QK_TOKS_PER_STEP + tok_in_step;
      const int kv_idx = n + n_local;
      const bool active =
          (n_local < blk_size) &&
          ((sliding_window <= 0) || (kv_idx >= seq_len - sliding_window));
      k_act[step] = active;
      if (active) {
        using GlobalDword = const uint32_t __attribute__((address_space(1)));
        const auto* k_ptr = reinterpret_cast<GlobalDword*>(
            s_int4_data[0][n_local] + static_cast<uint64_t>(sub * 8));
        k_w0[step] = k_ptr[0];
        k_w1[step] = k_ptr[1];
        const auto* k_meta_ptr = reinterpret_cast<GlobalDword*>(
            s_int4_scales[0][n_local] +
            static_cast<uint64_t>(static_cast<int64_t>(q_grp) * k_ss3));
        k_m[step] = *k_meta_ptr;
      } else {
        k_w0[step] = 0u;
        k_w1[step] = 0u;
        k_m[step] = 0u;
      }
    }

#pragma unroll
    for (int step = 0; step < QK_STEPS; ++step) {
      const int n_local = step * QK_TOKS_PER_STEP + tok_in_step;
      float partial = 0.0f;
      if (k_act[step]) {
        half2 scale_h2, min_h2;
        vllm::int4_kv::unpack_meta_word(k_m[step], scale_h2, min_h2);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const half2 k_h2 = vllm::int4_kv::int4_pair_from_meta(
              static_cast<uint8_t>((k_w0[step] >> (b * 8)) & 0xffu), scale_h2,
              min_h2);
          acc0 = fdot2(q_h2_0[b], k_h2, acc0);
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const half2 k_h2 = vllm::int4_kv::int4_pair_from_meta(
              static_cast<uint8_t>((k_w1[step] >> (b * 8)) & 0xffu), scale_h2,
              min_h2);
          acc1 = fdot2(q_h2_1[b], k_h2, acc1);
        }
        partial = acc0 + acc1;
      }
#pragma unroll
      for (int off = QK_LANES / 2; off > 0; off >>= 1) {
        partial += __shfl_xor(partial, off, QK_LANES);
      }
      if (sub == 0) {
        sScore[n_local] = k_act[step] ? (partial * scale_log2) : -INFINITY;
      }
    }
    __syncthreads();

    if (t < 32) {
      const float s_k = (t < blk_size) ? sScore[t] : -INFINITY;
      float mx = s_k;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, off, 32));
      }
      const float m_new = fmaxf(m_i, mx);
      const float p_k = (m_new > -INFINITY && t < blk_size && s_k > -INFINITY)
                            ? exp2f(s_k - m_new)
                            : 0.0f;
      float sm = p_k;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sm += __shfl_xor(sm, off, 32);
      }
      sP[t] = p_k;
      if (t == 0) {
        sM_new = m_new;
        sL_inc = sm;
      }
    }
    __syncthreads();

    const float m_new = sM_new;
    if (m_new > -INFINITY) {
      const float alpha = exp2f(m_i - m_new);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[j] *= alpha;
      }
      acc_bias *= alpha;

#pragma unroll
      for (int sb = 0; sb < PV_STEPS; sb += PV_BATCH) {
        uint32_t v_w[PV_BATCH];
        uint32_t v_m[PV_BATCH];
        float v_p[PV_BATCH];
#pragma unroll
        for (int b = 0; b < PV_BATCH; ++b) {
          const int k = (sb + b) * PV_GROUPS + pv_grp;
          const bool ok =
              (k < blk_size) &&
              ((sliding_window <= 0) || (n + k >= seq_len - sliding_window));
          v_p[b] = ok ? sP[k] : 0.0f;
          if (ok) {
            using GlobalDword =
                const uint32_t __attribute__((address_space(1)));
            v_w[b] = *reinterpret_cast<GlobalDword*>(
                s_int4_data[1][k] + static_cast<uint64_t>(pv_lane * 4));
            v_m[b] = *reinterpret_cast<GlobalDword*>(
                s_int4_scales[1][k] + static_cast<uint64_t>(v_meta_off));
          } else {
            v_w[b] = 0u;
            v_m[b] = 0u;
          }
        }
#pragma unroll
        for (int b = 0; b < PV_BATCH; ++b) {
          half2 sm;
          __builtin_memcpy(&sm, &v_m[b], sizeof(half2));
          const float v_sc = __half2float(__low2half(sm));
          const float v_mn = __half2float(__high2half(sm));
          const float ps = v_p[b] * v_sc;
          acc_bias = fmaf(v_p[b], v_mn, acc_bias);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            acc[j] =
                fmaf(ps, static_cast<float>((v_w[b] >> (j * 4)) & 15u), acc[j]);
          }
        }
      }
      m_i = m_new;
      l_i = alpha * l_i + sL_inc;
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < 8; ++j) {
    sReduce[pv_grp * HEAD_DIM + pv_lane * 8 + j] = acc[j] + acc_bias;
  }
  __syncthreads();

  for (int d = t; d < HEAD_DIM; d += THREADS) {
    float sum = 0.0f;
#pragma unroll
    for (int g = 0; g < PV_GROUPS; ++g) {
      sum += sReduce[g * HEAD_DIM + d];
    }
    O_partial[partial_base * HEAD_DIM + d] = sum;
  }
  if (t == 0) {
    M_partial[partial_base] =
        (m_i == -INFINITY) ? -INFINITY : (m_i * 0.6931471805599453f);
    L_partial[partial_base] = l_i;
  }
}

template <int D, int HEADS, int BR>
static void fa_int4_prefill_launch(const half* q, const uint8_t* kc,
                                   const uint8_t* vc, const int* bt,
                                   const int* cu, const int* lens, half* o,
                                   int nt, int hq, int hk, int ns,
                                   int table_stride, int block_size, int window,
                                   float scale, Int4KvLayout layout,
                                   hipStream_t stream) {
  constexpr int TILE_N = 32;
  constexpr int DSK = D + 8;
  constexpr int THREADS = 256;
  const int groups = hq / hk;
  const int num_groups = groups / HEADS;
  const dim3 grid(((nt + BR - 1) / BR) * num_groups, hk, ns);
  size_t smem;
  if constexpr (D == 128) {
    smem = HEADS * BR * DSK * sizeof(half) + 2 * TILE_N * DSK * sizeof(half) +
           2 * (TILE_N / 2) * D * sizeof(uint32_t);
  } else {
    smem = HEADS * BR * DSK * sizeof(half) + TILE_N * DSK * sizeof(half);
  }
  hipFuncSetAttribute(
      reinterpret_cast<const void*>(
          fa_prefill_paged_varlen_gqa_kernel<D, HEADS, BR, uint8_t, false,
                                             false, half, true>),
      hipFuncAttributeMaxDynamicSharedMemorySize, smem);
  fa_prefill_paged_varlen_gqa_kernel<D, HEADS, BR, uint8_t, false, false, half,
                                     true><<<grid, THREADS, smem, stream>>>(
      q, kc, vc, bt, cu, lens, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, table_stride,
      block_size, 1, ns, o, hq, hk, groups, scale, 1, window, 0, 0, nullptr,
      nullptr, layout);
}

// Packed INT4 data and half2(scale, min) words are views into the same
// physical pages. Strides are in bytes and deliberately independent of the
// legacy FP16 layout.
void fa_rdna2_paged_int4_fp16_block(
    torch::Tensor Q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor block_table,
    torch::Tensor cu_query_lens, torch::Tensor seq_lens, int64_t block_size,
    int64_t kv_splits, int64_t sliding_window, double scale, bool decode,
    torch::Tensor out, bool use_rht) {
  TORCH_CHECK(Q.is_cuda() && Q.dim() == 3 && Q.scalar_type() == torch::kHalf,
              "Q must be HIP fp16 [tokens, H_q, D]");
  fa_check_io(Q, out);
  TORCH_CHECK(out.device() == Q.device(), "out must be on Q's device");
  const int64_t D64 = Q.size(2);
  TORCH_CHECK(D64 == 128 || D64 == 256, "INT4 FA requires D=128 or 256");
  TORCH_CHECK(block_size > 0 && block_size <= INT32_MAX,
              "block_size must fit positive int32");
  TORCH_CHECK(kv_splits >= 1 && kv_splits <= MAX_SPLITS,
              "kv_splits must be in [1,16]");
  TORCH_CHECK(sliding_window >= 0 && sliding_window <= INT32_MAX,
              "sliding_window must fit nonnegative int32");
  TORCH_CHECK(std::isfinite(scale) && scale > 0,
              "scale must be finite positive");
  TORCH_CHECK(key_cache.dim() == 4 && value_cache.dim() == 4,
              "packed caches must be [blocks,H_kv,block_size,D/2]");
  TORCH_CHECK(key_cache.sizes() == value_cache.sizes() &&
                  key_cache.size(0) > 0 && key_cache.size(1) > 0 &&
                  key_cache.size(2) == block_size &&
                  key_cache.size(3) == D64 / 2,
              "invalid packed cache geometry");
  Int4KvLayout layout{};
  layout.vector8 = true;
  layout.use_rht = use_rht;
  const torch::Tensor caches[2] = {key_cache, value_cache};
  const torch::Tensor scales[2] = {k_scale, v_scale};
  for (int side = 0; side < 2; ++side) {
    const auto& data = caches[side];
    const auto& meta = scales[side];
    TORCH_CHECK(
        data.device() == Q.device() && data.scalar_type() == torch::kUInt8,
        "packed cache must be uint8 on Q's device");
    TORCH_CHECK(meta.device() == Q.device() && meta.dim() == 4 &&
                    meta.scalar_type() == torch::kInt32,
                "metadata words must be HIP int32 half2(scale, min) values");
    TORCH_CHECK(meta.size(0) == data.size(0) && meta.size(1) == data.size(1) &&
                    meta.size(2) == block_size && meta.size(3) == D64 / 32,
                "scales must be [blocks,H_kv,block_size,D/32]");
    layout.vector8 = layout.vector8 && data.stride(3) == 1 &&
                     (reinterpret_cast<uint64_t>(data.data_ptr()) & 3) == 0;
    for (int dim = 0; dim < 3; ++dim) {
      layout.vector8 = layout.vector8 && data.stride(dim) % 4 == 0;
    }
    layout.scales[side] = reinterpret_cast<const uint8_t*>(meta.data_ptr());
    for (int dim = 0; dim < 4; ++dim) {
      TORCH_CHECK(data.stride(dim) > 0 && meta.stride(dim) > 0,
                  "cache/scale strides must be positive");
      layout.data_stride[side][dim] = data.stride(dim);
      layout.scale_stride[side][dim] = meta.stride(dim) * 4;
    }
  }
  for (const auto& tensor : {block_table, cu_query_lens, seq_lens}) {
    TORCH_CHECK(
        tensor.device() == Q.device() && tensor.scalar_type() == torch::kInt32,
        "attention metadata must be int32 on Q's device");
  }
  TORCH_CHECK(block_table.dim() == 2 && block_table.stride(1) == 1 &&
                  cu_query_lens.dim() == 1 && cu_query_lens.is_contiguous() &&
                  seq_lens.dim() == 1 && seq_lens.is_contiguous(),
              "invalid attention metadata layout");
  const int64_t nseq64 = seq_lens.size(0);
  TORCH_CHECK(
      nseq64 > 0 && nseq64 <= INT32_MAX &&
          cu_query_lens.size(0) == nseq64 + 1 &&
          block_table.size(0) == nseq64 && block_table.size(1) > 0 &&
          block_table.stride(0) <= INT32_MAX,
      "metadata requires one block-table row and query range per sequence");
  TORCH_CHECK(Q.size(0) <= INT32_MAX && Q.size(1) > 0 &&
                  key_cache.size(1) <= INT32_MAX &&
                  Q.size(1) % key_cache.size(1) == 0 && Q.numel() <= INT32_MAX,
              "invalid/oversized query geometry");
  if (Q.size(0) == 0) return;
  const at::cuda::OptionalCUDAGuard guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int nt = Q.size(0), hq = Q.size(1), d = D64;
  const int hk = key_cache.size(1), ns = nseq64;
  const int groups = hq / hk, splits = kv_splits;
  const int table_stride = block_table.stride(0);
  const half* q = reinterpret_cast<const half*>(Q.data_ptr());
  const uint8_t* kc = key_cache.data_ptr<uint8_t>();
  const uint8_t* vc = value_cache.data_ptr<uint8_t>();
  const int* bt = block_table.data_ptr<int>();
  const int* cu = cu_query_lens.data_ptr<int>();
  const int* lens = seq_lens.data_ptr<int>();
  half* o = reinterpret_cast<half*>(out.data_ptr());
  if (decode) {
    static Rdna2PersistBuf int4_Op, int4_Mp, int4_Lp;
    const auto opts = Q.options().dtype(torch::kFloat32);
    auto op = rdna2_persist_empty(int4_Op, {nt, hq, splits, d}, opts);
    auto mp = rdna2_persist_empty(int4_Mp, {nt, hq, splits}, opts);
    auto lp = rdna2_persist_empty(int4_Lp, {nt, hq, splits}, opts);
    const dim3 grid(nt, hq, splits);
    if (layout.vector8) {
      if (d == 128) {
        fa_decode_paged_splitk_int4_reg_kernel<128>
            <<<grid, 128, 0, stream.stream()>>>(
                q, kc, vc, bt, lens, table_stride, block_size,
                op.data_ptr<float>(), mp.data_ptr<float>(),
                lp.data_ptr<float>(), nt, hq, hk, splits, groups, scale,
                sliding_window, cu, ns, layout);
      } else {
        fa_decode_paged_splitk_int4_reg_kernel<256>
            <<<grid, 128, 0, stream.stream()>>>(
                q, kc, vc, bt, lens, table_stride, block_size,
                op.data_ptr<float>(), mp.data_ptr<float>(),
                lp.data_ptr<float>(), nt, hq, hk, splits, groups, scale,
                sliding_window, cu, ns, layout);
      }
    } else {
      const int bc = d == 128 ? BC : BC_256;
      const size_t smem = d * sizeof(half) + bc * (d + 8) * sizeof(half) * 2 +
                          bc * sizeof(float) + (d / 32 + 1) * sizeof(float);
      if (d == 128) {
        fa_decode_paged_splitk_kernel<uint8_t, false, false, true>
            <<<grid, 128, smem, stream.stream()>>>(
                q, kc, vc, bt, lens, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, table_stride,
                block_size, 1, op.data_ptr<float>(), mp.data_ptr<float>(),
                lp.data_ptr<float>(), nt, hq, hk, splits, groups, scale,
                sliding_window, 0, 0, nullptr, nullptr, cu, ns, layout);
      } else {
        fa_decode_paged_splitk_kernel_256<uint8_t, false, false, true>
            <<<grid, 256, smem, stream.stream()>>>(
                q, kc, vc, bt, lens, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, table_stride,
                block_size, 1, op.data_ptr<float>(), mp.data_ptr<float>(),
                lp.data_ptr<float>(), nt, hq, hk, splits, groups, scale,
                sliding_window, 0, 0, nullptr, nullptr, cu, ns, layout);
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const size_t combine_smem = (3 * splits + 1) * sizeof(float);
    fa_decode_combine_kernel<<<dim3(nt, hq), d, combine_smem,
                               stream.stream()>>>(
        op.data_ptr<float>(), mp.data_ptr<float>(), lp.data_ptr<float>(), o, nt,
        hq, splits, d);
  } else {
    const bool group_of_four = groups % 4 == 0;
    const bool even_group = groups % 2 == 0;
    if (d == 128) {
      if (group_of_four) {
        fa_int4_prefill_launch<128, 4, 16>(
            q, kc, vc, bt, cu, lens, o, nt, hq, hk, ns, table_stride,
            block_size, sliding_window, scale, layout, stream.stream());
      } else if (even_group) {
        fa_int4_prefill_launch<128, 2, 32>(
            q, kc, vc, bt, cu, lens, o, nt, hq, hk, ns, table_stride,
            block_size, sliding_window, scale, layout, stream.stream());
      } else {
        fa_int4_prefill_launch<128, 1, 64>(
            q, kc, vc, bt, cu, lens, o, nt, hq, hk, ns, table_stride,
            block_size, sliding_window, scale, layout, stream.stream());
      }
    } else if (group_of_four) {
      fa_int4_prefill_launch<256, 4, 8>(
          q, kc, vc, bt, cu, lens, o, nt, hq, hk, ns, table_stride, block_size,
          sliding_window, scale, layout, stream.stream());
    } else if (even_group) {
      fa_int4_prefill_launch<256, 2, 16>(
          q, kc, vc, bt, cu, lens, o, nt, hq, hk, ns, table_stride, block_size,
          sliding_window, scale, layout, stream.stream());
    } else {
      fa_int4_prefill_launch<256, 1, 32>(
          q, kc, vc, bt, cu, lens, o, nt, hq, hk, ns, table_stride, block_size,
          sliding_window, scale, layout, stream.stream());
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

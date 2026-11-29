// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Hardware-aware gfx1030 Wave32 W8A8 sdot4 INT8 KV cache writer and paged
// attention kernels (int8_fp16_block).
//
// Record layout (16-byte aligned for D=128/256):
//   [ D signed int8_t payload bytes , D/32 uint32_t half2(scale, zero) words ]
//   * asymmetric per-32-channel quantization:
//       zero  = 0.5f * (min(x) + max(x))
//       scale = fmaxf((max(x) - min(x)) * (1.0f / 254.0f), 1.0e-6f)
//       q     = clamp(rintf((x - z) / s), -127, 127)
//   * Q.K inner product per 32-channel group g via hardware v_dot4_i32_i8:
//       Q_g . K_g = (q_scale_g * k_scale_g) * sdot4(q_i8_g, k_i8_g)
//                   + k_zero_g * sum(Q_g)

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>

#include "int8_kv_layout_common.cuh"

namespace {

using vllm::int8_kv::Int8KvLayout;
using vllm::int8_kv::make_layout;
using vllm::int8_kv::pack_scale_zero;
using vllm::int8_kv::sdot4;
using vllm::int8_kv::unpack_scale_zero;

constexpr int kMaxSplits = 16;
constexpr int kWritePrefillThreads = 128;

// ---------------------------------------------------------------------------
// Quantization & attention masking helpers
// ---------------------------------------------------------------------------

// Wave32 asymmetric per-32-channel INT8 quantization (matching PR #230).
__device__ __forceinline__ int quantize_int8_group(float x,
                                                   uint32_t& meta_word) {
  float lo = x;
  float hi = x;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lo = fminf(lo, __shfl_xor(lo, off, 32));
    hi = fmaxf(hi, __shfl_xor(hi, off, 32));
  }
  const float zero = 0.5f * (lo + hi);
  const float scale = fmaxf((hi - lo) * (1.0f / 254.0f), 1.0e-6f);
  const half h_scale = __float2half_rn(scale);
  const half h_zero = __float2half_rn(zero);
  meta_word = pack_scale_zero(h_scale, h_zero);
  const float s = __half2float(h_scale);
  const float z = __half2float(h_zero);
  return min(127, max(-127, static_cast<int>(rintf((x - z) / s))));
}

// Coalesced Wave32 store for one 32-channel INT8 group + 4-byte metadata tail.
__device__ __forceinline__ void store_int8_group_record(uint8_t* row,
                                                        int64_t dim,
                                                        int64_t group, int lane,
                                                        int q,
                                                        uint32_t meta_word) {
  const uint32_t q_byte =
      static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
  const int base_lane = (lane & 7) * 4;
  const uint32_t b0 = __shfl(q_byte, base_lane, 32);
  const uint32_t b1 = __shfl(q_byte, base_lane + 1, 32);
  const uint32_t b2 = __shfl(q_byte, base_lane + 2, 32);
  const uint32_t b3 = __shfl(q_byte, base_lane + 3, 32);
  const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  if ((reinterpret_cast<uintptr_t>(row) & 3) == 0) {
    if (lane < 8) {
      reinterpret_cast<uint32_t*>(row + group * 32)[lane] = packed;
    }
    if (lane == 0) {
      *reinterpret_cast<uint32_t*>(row + dim + group * 4) = meta_word;
    }
  } else {
    row[group * 32 + lane] = static_cast<uint8_t>(q_byte);
    if (lane == 0) {
      row[dim + group * 4 + 0] = static_cast<uint8_t>(meta_word & 0xffu);
      row[dim + group * 4 + 1] = static_cast<uint8_t>((meta_word >> 8) & 0xffu);
      row[dim + group * 4 + 2] =
          static_cast<uint8_t>((meta_word >> 16) & 0xffu);
      row[dim + group * 4 + 3] =
          static_cast<uint8_t>((meta_word >> 24) & 0xffu);
    }
  }
}

// Wave32 symmetric per-32-channel INT8 quantization of Q plus FP32 group sum.
__device__ __forceinline__ void quantize_q_group(float qf, int& q_i,
                                                 float& q_scale,
                                                 float& q_fsum) {
  float absmax = fabsf(qf);
  float fsum = qf;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    absmax = fmaxf(absmax, __shfl_xor(absmax, off, 32));
    fsum += __shfl_xor(fsum, off, 32);
  }
  q_scale = absmax * (1.0f / 127.0f);
  const float inv_scale = (absmax > 0.0f) ? (127.0f / absmax) : 0.0f;
  q_i = min(127, max(-127, static_cast<int>(rintf(qf * inv_scale))));
  q_fsum = fsum;
}

__device__ __forceinline__ bool int8_fa_masked(int q, int k, int causal,
                                               int sliding_window) {
  return (causal && k > q) ||
         (sliding_window > 0 &&
          (q - k >= sliding_window || (!causal && k - q >= sliding_window)));
}

__device__ __forceinline__ void int8_fa_clip_kv_walk(int& lo, int& hi,
                                                     int q_first, int rows,
                                                     int causal,
                                                     int sliding_window,
                                                     int tile) {
  if (causal) hi = min(hi, q_first + rows);
  if (sliding_window > 0) {
    if (!causal) hi = min(hi, q_first + rows - 1 + sliding_window);
    const int first = q_first - sliding_window + 1;
    if (first > lo) lo += (first - lo) / tile * tile;
  }
}

__device__ __forceinline__ int int8_fa_decode_token_seq(
    const int* cu_query_lens, int num_seqs, int tok, const int* seq_lens,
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

// ---------------------------------------------------------------------------
// Writer kernels: reshape_and_cache_int8_fp16_rdna2
// ---------------------------------------------------------------------------

// Four independent Wave32 groups per CTA; handles decode / arbitrary dim%32.
template <typename SlotT>
__global__ __launch_bounds__(128) void write_int8_fp16_block_kernel(
    const half* __restrict__ key, const half* __restrict__ value,
    uint8_t* __restrict__ cache, const SlotT* __restrict__ slots,
    int64_t tokens, int64_t heads, int64_t dim, int64_t num_blocks,
    int64_t block_size, int64_t key_s0, int64_t key_s1, int64_t key_s2,
    int64_t value_s0, int64_t value_s1, int64_t value_s2, int64_t cache_s0,
    int64_t cache_s1, int64_t cache_s2, int64_t cache_s3) {
  const int lane = threadIdx.x & 31;
  const int64_t wave =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int64_t groups = dim / 32;
  const int64_t groups_per_kind = tokens * heads * groups;
  if (wave >= 2 * groups_per_kind) return;
  const int64_t kind = wave / groups_per_kind;
  const int64_t local = wave % groups_per_kind;
  const int64_t group = local % groups;
  const int64_t head = (local / groups) % heads;
  const int64_t token = local / (groups * heads);
  const int64_t slot = static_cast<int64_t>(slots[token]);
  if (slot < 0 || slot / block_size >= num_blocks) return;

  const half* source = (kind == 0) ? key : value;
  const int64_t s0 = (kind == 0) ? key_s0 : value_s0;
  const int64_t s1 = (kind == 0) ? key_s1 : value_s1;
  const int64_t s2 = (kind == 0) ? key_s2 : value_s2;
  const float x =
      __half2float(source[token * s0 + head * s1 + (group * 32 + lane) * s2]);
  uint32_t meta_word;
  const int q = quantize_int8_group(x, meta_word);
  uint8_t* row = cache + kind * cache_s0 + (slot / block_size) * cache_s1 +
                 (slot % block_size) * cache_s2 + head * cache_s3;
  store_int8_group_record(row, dim, group, lane, q, meta_word);
}

// Prefill writer: one CTA per token, four Wave32s walk heads * (Dim / 32).
template <int Dim, int Threads, typename SlotT>
__global__ __launch_bounds__(Threads) void write_int8_fp16_prefill_kernel(
    const half* __restrict__ key, const half* __restrict__ value,
    uint8_t* __restrict__ cache, const SlotT* __restrict__ slots, int64_t heads,
    int64_t num_blocks, int64_t block_size, int block_shift, int64_t key_s0,
    int64_t key_s1, int64_t key_s2, int64_t value_s0, int64_t value_s1,
    int64_t value_s2, int64_t cache_s0, int64_t cache_s1, int64_t cache_s2,
    int64_t cache_s3) {
  const int64_t token = blockIdx.x;
  const int64_t slot = static_cast<int64_t>(slots[token]);
  if (slot < 0) return;
  const int64_t page =
      block_shift >= 0 ? slot >> block_shift : slot / block_size;
  const int64_t page_slot =
      block_shift >= 0 ? slot & (block_size - 1) : slot % block_size;
  if (page >= num_blocks) return;

  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  constexpr int groups = Dim / 32;
  for (int kind = 0; kind < 2; ++kind) {
    const half* source = (kind == 0) ? key : value;
    const int64_t s0 = (kind == 0) ? key_s0 : value_s0;
    const int64_t s1 = (kind == 0) ? key_s1 : value_s1;
    const int64_t s2 = (kind == 0) ? key_s2 : value_s2;
    uint8_t* token_cache =
        cache + kind * cache_s0 + page * cache_s1 + page_slot * cache_s2;
    for (int64_t item = wave; item < heads * groups; item += Threads / 32) {
      const int64_t head = item / groups;
      const int group = static_cast<int>(item % groups);
      const float x = __half2float(
          source[token * s0 + head * s1 + (group * 32 + lane) * s2]);
      uint32_t meta_word;
      const int q = quantize_int8_group(x, meta_word);
      uint8_t* row = token_cache + head * cache_s3;
      store_int8_group_record(row, Dim, group, lane, q, meta_word);
    }
  }
}

// ---------------------------------------------------------------------------
// Decode Stage 1: 128-thread pipelined register-streaming sdot4 kernel
// ---------------------------------------------------------------------------
// Always runs 128 threads (4 Wave32s) for higher Wave32 CU occupancy, quantizes
// Q once per CTA into sQ_i8 (~128-256 B), pipelines QK loads + sdot4 across
// QK_STEPS, runs online softmax inside Wave 0, and pipelines coalesced
// 4-token V loads (uint2 = 8 bytes per lane) with a single epilogue reduction.

template <int HEAD_DIM>
__global__ __launch_bounds__(128)
#if defined(__HIPCC__)
    __attribute__((amdgpu_waves_per_eu(4, 8)))
#endif
    void int8_decode_paged_splitk_kernel(
        const half* __restrict__ Q, const uint8_t* __restrict__ key_cache,
        const uint8_t* __restrict__ value_cache,
        const int* __restrict__ block_table, const int* __restrict__ seq_lens,
        const int max_blocks, const int block_size,
        float* __restrict__ O_partial, float* __restrict__ M_partial,
        float* __restrict__ L_partial, const int num_tokens, const int H_q,
        const int H_kv, const int kv_splits, const int kv_group_num,
        const float scale, const int sliding_window,
        const int* __restrict__ cu_query_lens, const int num_seqs,
        const Int8KvLayout layout) {
  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256,
                "int8_decode_paged_splitk_kernel requires D=128 or D=256");
  constexpr int THREADS = 128;
  constexpr int BC = 32;
  constexpr int GROUPS = HEAD_DIM / 32;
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
  const int seq = int8_fa_decode_token_seq(cu_query_lens, num_seqs, token_idx,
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

  __shared__ alignas(16) int8_t sQ_i8[HEAD_DIM];
  __shared__ float sQ_scale[GROUPS];
  __shared__ float sQ_fsum[GROUPS];
  __shared__ float sScore[BC];
  __shared__ float sP[BC];
  __shared__ uint64_t s_data[2][BC];
  __shared__ uint64_t s_scales[2][BC];
  __shared__ float sReduce[PV_GROUPS * HEAD_DIM];
  __shared__ float sM_new;
  __shared__ float sL_inc;

  const int wid = t >> 5;
  const int lane = t & 31;

  // Quantize Q row once per CTA (four Wave32s iterate over 32-ch groups).
  for (int g = wid; g < GROUPS; g += 4) {
    const int d = g * 32 + lane;
    const float qf = __half2float(
        Q[(static_cast<int64_t>(token_idx) * H_q + h_q) * HEAD_DIM + d]);
    int q_i;
    float q_sc, q_fs;
    quantize_q_group(qf, q_i, q_sc, q_fs);
    sQ_i8[d] = static_cast<int8_t>(q_i);
    if (lane == 0) {
      sQ_scale[g] = q_sc;
      sQ_fsum[g] = q_fs;
    }
  }
  __syncthreads();

  // Hoist this thread's 16-byte Q fragment for Q.K into registers.
  const int sub = t & (QK_LANES - 1);
  const int tok_in_step = t / QK_LANES;
  const int q_grp = sub >> 1;
  const uint4 q_u4 = *reinterpret_cast<const uint4*>(&sQ_i8[sub * 16]);
  const float q_grp_scale = sQ_scale[q_grp];
  const float q_grp_fsum_even = ((sub & 1) == 0) ? sQ_fsum[q_grp] : 0.0f;

  const int pv_lane = t & (PV_LANES - 1);
  const int pv_grp = t / PV_LANES;
  const int pv_meta_grp = pv_lane >> 2;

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

  const int64_t k_ds3 = layout.data_stride[0][3];
  const int64_t k_ss3 = layout.scale_stride[0][3];
  const int64_t v_ds3 = layout.data_stride[1][3];
  const int64_t v_meta_off =
      static_cast<int64_t>(pv_meta_grp) * layout.scale_stride[1][3];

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
        const auto& ds = layout.data_stride[side];
        const auto& ss = layout.scale_stride[side];
        const uint8_t* data = (side == 0) ? key_cache : value_cache;
        s_data[side][t] = reinterpret_cast<uint64_t>(
            data + physical_block * ds[0] + static_cast<int64_t>(h_kv) * ds[1] +
            slot * ds[2]);
        s_scales[side][t] = reinterpret_cast<uint64_t>(
            layout.scales[side] + physical_block * ss[0] +
            static_cast<int64_t>(h_kv) * ss[1] + slot * ss[2]);
      }
    }
    __syncthreads();

    // Pipelined Q.K phase: issue all QK_STEPS loads first, then sdot4.
    uint4 k_u4[QK_STEPS];
    uint32_t k_meta_w[QK_STEPS];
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
        const uint8_t* k_data =
            reinterpret_cast<const uint8_t*>(s_data[0][n_local]);
        const uint8_t* k_meta_base =
            reinterpret_cast<const uint8_t*>(s_scales[0][n_local]);
        if (layout.vector16) {
          k_u4[step] = *reinterpret_cast<const uint4*>(k_data + sub * 16);
        } else {
          uint32_t kw[4];
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            uint32_t word = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              word |= static_cast<uint32_t>(
                          k_data[static_cast<int64_t>(sub * 16 + w * 4 + b) *
                                 k_ds3])
                      << (b * 8);
            }
            kw[w] = word;
          }
          k_u4[step] = make_uint4(kw[0], kw[1], kw[2], kw[3]);
        }
        k_meta_w[step] = *reinterpret_cast<const uint32_t*>(
            k_meta_base + static_cast<int64_t>(q_grp) * k_ss3);
      } else {
        k_u4[step] = make_uint4(0u, 0u, 0u, 0u);
        k_meta_w[step] = 0u;
      }
    }

#pragma unroll
    for (int step = 0; step < QK_STEPS; ++step) {
      const int n_local = step * QK_TOKS_PER_STEP + tok_in_step;
      float partial = 0.0f;
      if (k_act[step]) {
        float k_sc, k_zp;
        unpack_scale_zero(k_meta_w[step], k_sc, k_zp);
        int idot = 0;
        idot = sdot4(static_cast<int>(q_u4.x), static_cast<int>(k_u4[step].x),
                     idot);
        idot = sdot4(static_cast<int>(q_u4.y), static_cast<int>(k_u4[step].y),
                     idot);
        idot = sdot4(static_cast<int>(q_u4.z), static_cast<int>(k_u4[step].z),
                     idot);
        idot = sdot4(static_cast<int>(q_u4.w), static_cast<int>(k_u4[step].w),
                     idot);
        partial = (q_grp_scale * k_sc) * static_cast<float>(idot) +
                  k_zp * q_grp_fsum_even;
      }
#pragma unroll
      for (int off = QK_LANES / 2; off > 0; off >>= 1) {
        partial += __shfl_xor(partial, off, QK_LANES);
      }
      if (sub == 0) {
        sScore[n_local] = k_act[step] ? (partial * scale) : -INFINITY;
      }
    }
    __syncthreads();

    // Online softmax across BC=32 keys inside Wave 0 alone.
    if (t < 32) {
      const float s_k = (t < blk_size) ? sScore[t] : -INFINITY;
      float mx = s_k;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, off, 32));
      }
      const float m_new = fmaxf(m_i, mx);
      const float p_k = (m_new > -INFINITY && t < blk_size && s_k > -INFINITY)
                            ? expf(s_k - m_new)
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

    // Coalesced 4-token pipelined P.V phase: 8 contiguous INT8 values per lane.
    const float m_new = sM_new;
    if (m_new > -INFINITY) {
      const float alpha = expf(m_i - m_new);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[j] *= alpha;
      }
      acc_bias *= alpha;

#pragma unroll
      for (int sb = 0; sb < PV_STEPS; sb += PV_BATCH) {
        uint2 v_u2[PV_BATCH];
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
            const uint8_t* v_data =
                reinterpret_cast<const uint8_t*>(s_data[1][k]);
            const uint8_t* v_meta_base =
                reinterpret_cast<const uint8_t*>(s_scales[1][k]);
            if (layout.vector16) {
              v_u2[b] = *reinterpret_cast<const uint2*>(v_data + pv_lane * 8);
            } else {
              uint32_t vw0 = 0u;
              uint32_t vw1 = 0u;
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                vw0 |=
                    static_cast<uint32_t>(
                        v_data[static_cast<int64_t>(pv_lane * 8 + j) * v_ds3])
                    << (j * 8);
                vw1 |= static_cast<uint32_t>(
                           v_data[static_cast<int64_t>(pv_lane * 8 + 4 + j) *
                                  v_ds3])
                       << (j * 8);
              }
              v_u2[b] = make_uint2(vw0, vw1);
            }
            v_m[b] =
                *reinterpret_cast<const uint32_t*>(v_meta_base + v_meta_off);
          } else {
            v_u2[b] = make_uint2(0u, 0u);
            v_m[b] = 0u;
          }
        }
#pragma unroll
        for (int b = 0; b < PV_BATCH; ++b) {
          float v_sc, v_zp;
          unpack_scale_zero(v_m[b], v_sc, v_zp);
          const float ps = v_p[b] * v_sc;
          acc_bias = fmaf(v_p[b], v_zp, acc_bias);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int8_t vq0 =
                static_cast<int8_t>((v_u2[b].x >> (j * 8)) & 0xffu);
            const int8_t vq1 =
                static_cast<int8_t>((v_u2[b].y >> (j * 8)) & 0xffu);
            acc[j] = fmaf(ps, static_cast<float>(vq0), acc[j]);
            acc[j + 4] = fmaf(ps, static_cast<float>(vq1), acc[j + 4]);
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
    M_partial[partial_base] = m_i;
    L_partial[partial_base] = l_i;
  }
}

// ---------------------------------------------------------------------------
// Decode Stage 2: combine split-K partials
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256) void int8_decode_combine_kernel(
    const float* __restrict__ O_partial, const float* __restrict__ M_partial,
    const float* __restrict__ L_partial, half* __restrict__ O, const int B,
    const int H_q, const int kv_splits, const int D) {
  const int b = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  if (b >= B || h_q >= H_q) return;

  __shared__ float sM[kMaxSplits];
  __shared__ float sL[kMaxSplits];
  __shared__ float sWg[kMaxSplits + 1];

  const int64_t head_base = (static_cast<int64_t>(b) * H_q + h_q) * kv_splits;
  if (t < kv_splits) {
    sM[t] = M_partial[head_base + t];
    sL[t] = L_partial[head_base + t];
  }
  __syncthreads();

  if (t == 0) {
    float m_global = -INFINITY;
    for (int s = 0; s < kv_splits; ++s) {
      m_global = fmaxf(m_global, sM[s]);
    }
    float den = 0.0f;
    for (int s = 0; s < kv_splits; ++s) {
      const float w = (sM[s] == -INFINITY) ? 0.0f : expf(sM[s] - m_global);
      sWg[s] = w;
      den += w * sL[s];
    }
    sWg[kv_splits] = den;
  }
  __syncthreads();

  if (t < D) {
    float num = 0.0f;
    for (int s = 0; s < kv_splits; ++s) {
      num += sWg[s] * O_partial[(head_base + s) * D + t];
    }
    const float den = sWg[kv_splits];
    O[(static_cast<int64_t>(b) * H_q + h_q) * D + t] =
        __float2half_rn(den > 0.0f ? num / den : 0.0f);
  }
}

// ---------------------------------------------------------------------------
// Prefill (paged, varlen, GQA): sdot4 INT8 KV attention (D=128 | D=256)
// ---------------------------------------------------------------------------

template <int HEAD_DIM, int HEADS_PER_CTA, int BR_STEP>
__global__ __launch_bounds__(256, 1) void int8_prefill_paged_varlen_gqa_kernel(
    const half* __restrict__ Q, const uint8_t* __restrict__ key_cache,
    const uint8_t* __restrict__ value_cache,
    const int* __restrict__ block_table, const int* __restrict__ cu_query_lens,
    const int* __restrict__ seq_lens, const int max_blocks,
    const int block_size, const int num_seqs, half* __restrict__ O,
    const int H_q, const int H_kv, const int kv_group_num, const float scale,
    const int causal, const int sliding_window, const Int8KvLayout layout) {
  constexpr int BR = BR_STEP;
  constexpr int BC = 16;
  constexpr int HEADS = HEADS_PER_CTA;
  constexpr int THREADS = 256;
  constexpr int ROWS = HEADS * BR;
  constexpr int GROUPS = HEAD_DIM / 32;
  constexpr int RP = THREADS / ROWS;
  constexpr int RDS = HEAD_DIM / RP;
  constexpr int DSK_I8 = HEAD_DIM + 16;
  constexpr int DSV_I8 = HEAD_DIM + 16;
  static_assert(ROWS * BC == THREADS && RP == BC && (BC & (BC - 1)) == 0,
                "softmax mapping requires 16 rows x 16 keys = 256 threads");
  static_assert(RDS == 8 || RDS == 16,
                "P.V register strip must stay within one 32-channel group");

  const int q_block = blockIdx.x;
  const int head_group = blockIdx.y;
  const int seq_idx = blockIdx.z;
  const int t = threadIdx.x;

  const int num_groups = kv_group_num / HEADS;
  const int h_kv = head_group / num_groups;
  const int group_idx = head_group % num_groups;
  const int q_head_start = h_kv * kv_group_num + group_idx * HEADS;

  const int seq_query_start = cu_query_lens[seq_idx];
  const int seq_query_len = cu_query_lens[seq_idx + 1] - seq_query_start;
  const int q_start_in_seq = q_block * BR;
  const int seq_len = seq_lens[seq_idx];
  if (q_start_in_seq >= seq_query_len) return;

  const int br_size = min(BR, seq_query_len - q_start_in_seq);
  if (seq_len <= 0) {
    for (int i = t; i < HEADS * br_size * HEAD_DIM; i += THREADS) {
      const int qh_i = i / (br_size * HEAD_DIM);
      const int qr = (i / HEAD_DIM) % br_size;
      const int gt = seq_query_start + q_start_in_seq + qr;
      O[(static_cast<int64_t>(gt) * H_q + q_head_start + qh_i) * HEAD_DIM +
        i % HEAD_DIM] = __float2half(0.0f);
    }
    return;
  }

  __shared__ alignas(16) int8_t sQ_i8[ROWS * HEAD_DIM];
  __shared__ float sQ_scale[ROWS * GROUPS];
  __shared__ float sQ_fsum[ROWS * GROUPS];
  __shared__ alignas(16) int8_t sK_i8[BC * DSK_I8];
  __shared__ alignas(16) int8_t sV_i8[BC * DSV_I8];
  __shared__ float sK_scale[BC * GROUPS];
  __shared__ float sK_zero[BC * GROUPS];
  __shared__ float sV_scale[BC * GROUPS];
  __shared__ float sV_zero[BC * GROUPS];
  __shared__ float sP[ROWS * BC];
  __shared__ uint64_t s_data[2][BC];
  __shared__ uint64_t s_scales[2][BC];

  const int wid = t >> 5;
  const int lane = t & 31;

  // Quantize all ROWS query vectors per 32-channel group into LDS.
  for (int item = wid; item < ROWS * GROUPS; item += THREADS / 32) {
    const int row = item / GROUPS;
    const int g = item % GROUPS;
    const int qh_i = row / BR;
    const int qr = row % BR;
    if (qr < br_size) {
      const int gt = seq_query_start + q_start_in_seq + qr;
      const float qf = __half2float(
          Q[(static_cast<int64_t>(gt) * H_q + q_head_start + qh_i) * HEAD_DIM +
            g * 32 + lane]);
      int q_i;
      float q_sc, q_fs;
      quantize_q_group(qf, q_i, q_sc, q_fs);
      sQ_i8[row * HEAD_DIM + g * 32 + lane] = static_cast<int8_t>(q_i);
      if (lane == 0) {
        sQ_scale[row * GROUPS + g] = q_sc;
        sQ_fsum[row * GROUPS + g] = q_fs;
      }
    } else {
      sQ_i8[row * HEAD_DIM + g * 32 + lane] = 0;
      if (lane == 0) {
        sQ_scale[row * GROUPS + g] = 0.0f;
        sQ_fsum[row * GROUPS + g] = 0.0f;
      }
    }
  }
  __syncthreads();

  const int o_row = t / RP;
  const int o_d0 = (t % RP) * RDS;
  const int s_k = t % BC;
  const int s_qr = o_row % BR;
  const int v_g = o_d0 >> 5;

  float m_run = -INFINITY;
  float l_run = 0.0f;
  float o_acc[RDS];
#pragma unroll
  for (int j = 0; j < RDS; ++j) {
    o_acc[j] = 0.0f;
  }

  const int q_base_local = (seq_len - seq_query_len) + q_start_in_seq;
  const int* seq_block_table =
      block_table + static_cast<int64_t>(seq_idx) * max_blocks;
  int kv_lo = 0, kv_hi = seq_len;
  int8_fa_clip_kv_walk(kv_lo, kv_hi, q_base_local, br_size, causal,
                       sliding_window, BC);

  for (int n = kv_lo; n < kv_hi; n += BC) {
    const int blk_size = min(BC, kv_hi - n);

    if (t < BC) {
      const int n_global = n + t;
      const bool ok = (t < blk_size);
      const int64_t physical_block =
          ok ? seq_block_table[n_global / block_size] : 0;
      const int64_t slot = ok ? (n_global % block_size) : 0;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const auto& ds = layout.data_stride[side];
        const auto& ss = layout.scale_stride[side];
        const uint8_t* data = (side == 0) ? key_cache : value_cache;
        s_data[side][t] = reinterpret_cast<uint64_t>(
            data + physical_block * ds[0] + static_cast<int64_t>(h_kv) * ds[1] +
            slot * ds[2]);
        s_scales[side][t] = reinterpret_cast<uint64_t>(
            layout.scales[side] + physical_block * ss[0] +
            static_cast<int64_t>(h_kv) * ss[1] + slot * ss[2]);
      }
    }
    __syncthreads();

    // Load K and V INT8 payloads into LDS (100% coalesced uint4 when aligned).
    if (layout.vector16) {
      constexpr int chunks = HEAD_DIM / 16;
      for (int i = t; i < BC * chunks; i += THREADS) {
        const int n_local = i / chunks;
        const int d16 = (i % chunks) * 16;
        if (n_local < blk_size) {
          const uint8_t* kp =
              reinterpret_cast<const uint8_t*>(s_data[0][n_local]);
          const uint8_t* vp =
              reinterpret_cast<const uint8_t*>(s_data[1][n_local]);
          *reinterpret_cast<uint4*>(&sK_i8[n_local * DSK_I8 + d16]) =
              *reinterpret_cast<const uint4*>(kp + d16);
          *reinterpret_cast<uint4*>(&sV_i8[n_local * DSV_I8 + d16]) =
              *reinterpret_cast<const uint4*>(vp + d16);
        }
      }
    } else {
      const int64_t k_ds3 = layout.data_stride[0][3];
      const int64_t v_ds3 = layout.data_stride[1][3];
      for (int i = t; i < BC * HEAD_DIM; i += THREADS) {
        const int n_local = i / HEAD_DIM;
        const int d = i % HEAD_DIM;
        if (n_local < blk_size) {
          const uint8_t* kp =
              reinterpret_cast<const uint8_t*>(s_data[0][n_local]);
          const uint8_t* vp =
              reinterpret_cast<const uint8_t*>(s_data[1][n_local]);
          sK_i8[n_local * DSK_I8 + d] =
              static_cast<int8_t>(kp[static_cast<int64_t>(d) * k_ds3]);
          sV_i8[n_local * DSV_I8 + d] =
              static_cast<int8_t>(vp[static_cast<int64_t>(d) * v_ds3]);
        }
      }
    }

    // Load and unpack K/V (scale, zero) metadata words once per tile.
    for (int i = t; i < BC * GROUPS; i += THREADS) {
      const int n_local = i / GROUPS;
      const int g = i % GROUPS;
      if (n_local < blk_size) {
        const uint8_t* km =
            reinterpret_cast<const uint8_t*>(s_scales[0][n_local]);
        const uint8_t* vm =
            reinterpret_cast<const uint8_t*>(s_scales[1][n_local]);
        const uint32_t k_word = *reinterpret_cast<const uint32_t*>(
            km + static_cast<int64_t>(g) * layout.scale_stride[0][3]);
        const uint32_t v_word = *reinterpret_cast<const uint32_t*>(
            vm + static_cast<int64_t>(g) * layout.scale_stride[1][3]);
        unpack_scale_zero(k_word, sK_scale[i], sK_zero[i]);
        unpack_scale_zero(v_word, sV_scale[i], sV_zero[i]);
      }
    }
    __syncthreads();

    // Q.K scoring using hardware sdot4 + asymmetric zero correction.
    float score = -INFINITY;
    if (s_qr < br_size && s_k < blk_size &&
        !int8_fa_masked(q_base_local + s_qr, n + s_k, causal, sliding_window)) {
      const int8_t* q_row = sQ_i8 + o_row * HEAD_DIM;
      const int8_t* k_row = sK_i8 + s_k * DSK_I8;
      float acc = 0.0f;
#pragma unroll
      for (int g = 0; g < GROUPS; ++g) {
        const uint4 q0 = *reinterpret_cast<const uint4*>(q_row + g * 32);
        const uint4 q1 = *reinterpret_cast<const uint4*>(q_row + g * 32 + 16);
        const uint4 k0 = *reinterpret_cast<const uint4*>(k_row + g * 32);
        const uint4 k1 = *reinterpret_cast<const uint4*>(k_row + g * 32 + 16);
        int idot = 0;
        idot = sdot4(static_cast<int>(q0.x), static_cast<int>(k0.x), idot);
        idot = sdot4(static_cast<int>(q0.y), static_cast<int>(k0.y), idot);
        idot = sdot4(static_cast<int>(q0.z), static_cast<int>(k0.z), idot);
        idot = sdot4(static_cast<int>(q0.w), static_cast<int>(k0.w), idot);
        idot = sdot4(static_cast<int>(q1.x), static_cast<int>(k1.x), idot);
        idot = sdot4(static_cast<int>(q1.y), static_cast<int>(k1.y), idot);
        idot = sdot4(static_cast<int>(q1.z), static_cast<int>(k1.z), idot);
        idot = sdot4(static_cast<int>(q1.w), static_cast<int>(k1.w), idot);
        const float q_sc = sQ_scale[o_row * GROUPS + g];
        const float q_fs = sQ_fsum[o_row * GROUPS + g];
        const float k_sc = sK_scale[s_k * GROUPS + g];
        const float k_zp = sK_zero[s_k * GROUPS + g];
        acc =
            fmaf(q_sc * k_sc, static_cast<float>(idot), fmaf(k_zp, q_fs, acc));
      }
      score = acc * scale;
    }

    float tile_max = score;
#pragma unroll
    for (int off = BC / 2; off > 0; off >>= 1) {
      tile_max = fmaxf(tile_max, __shfl_xor(tile_max, off, BC));
    }
    float p = 0.0f;
    float o_scale = 1.0f;
    if (tile_max > -INFINITY) {
      const float m_new = fmaxf(m_run, tile_max);
      o_scale = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
      p = __expf(score - m_new);
      m_run = m_new;
    }
    float p_sum = p;
#pragma unroll
    for (int off = BC / 2; off > 0; off >>= 1) {
      p_sum += __shfl_xor(p_sum, off, BC);
    }
    l_run = o_scale * l_run + p_sum;
    sP[o_row * BC + s_k] = p;
#pragma unroll
    for (int j = 0; j < RDS; ++j) {
      o_acc[j] *= o_scale;
    }
    __syncthreads();

    // P.V accumulation: all RDS channels of thread t share group v_g.
    if (o_row % BR < br_size) {
#pragma unroll
      for (int k = 0; k < BC; ++k) {
        if (k < blk_size) {
          const float pk = sP[o_row * BC + k];
          const float pv_sc = pk * sV_scale[k * GROUPS + v_g];
          const float pv_zp = pk * sV_zero[k * GROUPS + v_g];
          if constexpr (RDS == 8) {
            const uint2 v_u2 =
                *reinterpret_cast<const uint2*>(&sV_i8[k * DSV_I8 + o_d0]);
            const uint32_t words[2] = {v_u2.x, v_u2.y};
#pragma unroll
            for (int w = 0; w < 2; ++w) {
#pragma unroll
              for (int b = 0; b < 4; ++b) {
                const int8_t vq =
                    static_cast<int8_t>((words[w] >> (b * 8)) & 0xffu);
                const int j = w * 4 + b;
                o_acc[j] =
                    fmaf(pv_sc, static_cast<float>(vq), o_acc[j] + pv_zp);
              }
            }
          } else {
            const uint4 v_u4 =
                *reinterpret_cast<const uint4*>(&sV_i8[k * DSV_I8 + o_d0]);
            const uint32_t words[4] = {v_u4.x, v_u4.y, v_u4.z, v_u4.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
              for (int b = 0; b < 4; ++b) {
                const int8_t vq =
                    static_cast<int8_t>((words[w] >> (b * 8)) & 0xffu);
                const int j = w * 4 + b;
                o_acc[j] =
                    fmaf(pv_sc, static_cast<float>(vq), o_acc[j] + pv_zp);
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }

  if (o_row % BR < br_size) {
    const int o_qh = o_row / BR;
    const int o_qr = o_row % BR;
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    const int gt = seq_query_start + q_start_in_seq + o_qr;
    half* o_dst =
        O + (static_cast<int64_t>(gt) * H_q + q_head_start + o_qh) * HEAD_DIM +
        o_d0;
#pragma unroll
    for (int j = 0; j < RDS; j += 2) {
      *reinterpret_cast<half2*>(o_dst + j) =
          __floats2half2_rn(o_acc[j] * inv_l, o_acc[j + 1] * inv_l);
    }
  }
}

template <int D, int HEADS, int BR>
void int8_prefill_launch(const half* q, const uint8_t* kc, const uint8_t* vc,
                         const int* bt, const int* cu, const int* lens, half* o,
                         int nt, int hq, int hk, int ns, int table_stride,
                         int block_size, int window, float scale,
                         const Int8KvLayout& layout, hipStream_t stream) {
  const int groups = hq / hk;
  const dim3 grid((nt + BR - 1) / BR, hk * (groups / HEADS), ns);
  int8_prefill_paged_varlen_gqa_kernel<D, HEADS, BR><<<grid, 256, 0, stream>>>(
      q, kc, vc, bt, cu, lens, table_stride, block_size, ns, o, hq, hk, groups,
      scale, 1, window, layout);
}

}  // namespace

// ---------------------------------------------------------------------------
// Public host entry points
// ---------------------------------------------------------------------------

void reshape_and_cache_int8_fp16_rdna2(torch::Tensor key, torch::Tensor value,
                                       torch::Tensor cache,
                                       torch::Tensor slot_mapping) {
  TORCH_CHECK(key.is_cuda() && value.is_cuda() && cache.is_cuda() &&
                  slot_mapping.is_cuda(),
              "INT8 FP16 KV writer requires HIP tensors");
  TORCH_CHECK(key.device() == value.device() &&
                  key.device() == cache.device() &&
                  key.device() == slot_mapping.device(),
              "KV tensors must share a device");
  TORCH_CHECK(key.scalar_type() == torch::kHalf &&
                  value.scalar_type() == torch::kHalf &&
                  (cache.scalar_type() == torch::kUInt8 ||
                   cache.scalar_type() == torch::kInt8) &&
                  (slot_mapping.scalar_type() == torch::kLong ||
                   slot_mapping.scalar_type() == torch::kInt32),
              "invalid INT8 FP16 KV dtypes");
  TORCH_CHECK(key.dim() == 3 && value.sizes() == key.sizes(),
              "key/value must have equal [tokens, heads, dim] shapes");
  const int64_t tokens = key.size(0), heads = key.size(1), dim = key.size(2);
  TORCH_CHECK(heads > 0 && dim > 0 && dim % 32 == 0,
              "head dimension must be a positive multiple of 32");
  const int64_t record_bytes = dim + 4 * (dim / 32);
  TORCH_CHECK(cache.dim() == 5 && cache.size(0) == 2 && cache.size(2) > 0 &&
                  cache.size(3) == heads && cache.size(4) == record_bytes,
              "cache must be [2, pages, block_size, heads, record_bytes]");
  TORCH_CHECK(slot_mapping.dim() == 1 && slot_mapping.numel() == tokens &&
                  slot_mapping.is_contiguous(),
              "slots must be contiguous int64/int32[tokens]");
  const int64_t page_span = cache.size(2) * cache.stride(2);
  const bool side_outer = cache.stride(1) >= page_span &&
                          cache.stride(0) >= cache.size(1) * cache.stride(1);
  const bool page_outer =
      cache.stride(0) >= page_span && cache.stride(1) >= 2 * cache.stride(0);
  const bool slot_outer = cache.stride(0) >= heads * cache.stride(3) &&
                          cache.stride(2) >= 2 * cache.stride(0) &&
                          cache.stride(1) >= page_span;
  TORCH_CHECK(cache.stride(4) == 1 && cache.stride(3) >= record_bytes &&
                  cache.stride(2) >= heads * cache.stride(3) &&
                  (side_outer || page_outer || slot_outer),
              "cache records must not overlap");

  const at::cuda::OptionalCUDAGuard guard(device_of(key));
  const auto* props = at::cuda::getDeviceProperties(key.get_device());
  TORCH_CHECK(props->warpSize == 32, "INT8 FP16 KV writer requires Wave32");
  if (tokens == 0) return;

  const auto stream = at::cuda::getCurrentCUDAStream();
  const half* k_ptr = reinterpret_cast<const half*>(key.data_ptr());
  const half* v_ptr = reinterpret_cast<const half*>(value.data_ptr());
  uint8_t* cache_ptr = reinterpret_cast<uint8_t*>(cache.data_ptr());

  if (tokens >= 32 && (dim == 128 || dim == 256)) {
    TORCH_CHECK(tokens <= std::numeric_limits<int>::max(),
                "KV writer grid is too large");
    const int64_t page_size = cache.size(2);
    const int block_shift =
        (page_size & (page_size - 1)) == 0
            ? __builtin_ctzll(static_cast<unsigned long long>(page_size))
            : -1;
#define LAUNCH_INT8_PREFILL(Dim, SlotT)                                       \
  write_int8_fp16_prefill_kernel<Dim, kWritePrefillThreads, SlotT>            \
      <<<static_cast<unsigned>(tokens), kWritePrefillThreads, 0,              \
         stream.stream()>>>(                                                  \
          k_ptr, v_ptr, cache_ptr, slot_mapping.data_ptr<SlotT>(), heads,     \
          cache.size(1), cache.size(2), block_shift, key.stride(0),           \
          key.stride(1), key.stride(2), value.stride(0), value.stride(1),     \
          value.stride(2), cache.stride(0), cache.stride(1), cache.stride(2), \
          cache.stride(3))
    if (slot_mapping.scalar_type() == torch::kLong) {
      if (dim == 128) {
        LAUNCH_INT8_PREFILL(128, int64_t);
      } else {
        LAUNCH_INT8_PREFILL(256, int64_t);
      }
    } else {
      if (dim == 128) {
        LAUNCH_INT8_PREFILL(128, int32_t);
      } else {
        LAUNCH_INT8_PREFILL(256, int32_t);
      }
    }
#undef LAUNCH_INT8_PREFILL
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  const int64_t waves = 2 * tokens * heads * (dim / 32);
  const int64_t blocks = (waves + 3) / 4;
  TORCH_CHECK(blocks <= std::numeric_limits<int>::max(),
              "KV writer grid is too large");
  if (slot_mapping.scalar_type() == torch::kLong) {
    write_int8_fp16_block_kernel<int64_t>
        <<<static_cast<unsigned>(blocks), 128, 0, stream.stream()>>>(
            k_ptr, v_ptr, cache_ptr, slot_mapping.data_ptr<int64_t>(), tokens,
            heads, dim, cache.size(1), cache.size(2), key.stride(0),
            key.stride(1), key.stride(2), value.stride(0), value.stride(1),
            value.stride(2), cache.stride(0), cache.stride(1), cache.stride(2),
            cache.stride(3));
  } else {
    write_int8_fp16_block_kernel<int32_t>
        <<<static_cast<unsigned>(blocks), 128, 0, stream.stream()>>>(
            k_ptr, v_ptr, cache_ptr, slot_mapping.data_ptr<int32_t>(), tokens,
            heads, dim, cache.size(1), cache.size(2), key.stride(0),
            key.stride(1), key.stride(2), value.stride(0), value.stride(1),
            value.stride(2), cache.stride(0), cache.stride(1), cache.stride(2),
            cache.stride(3));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fa_rdna2_paged_int8_fp16_block(
    torch::Tensor Q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor block_table,
    torch::Tensor cu_query_lens, torch::Tensor seq_lens, int64_t block_size,
    int64_t kv_splits, int64_t sliding_window, double scale, bool decode,
    torch::Tensor out) {
  TORCH_CHECK(Q.is_cuda() && Q.dim() == 3 && Q.scalar_type() == torch::kHalf &&
                  Q.is_contiguous(),
              "Q must be contiguous HIP fp16 [tokens, H_q, D]");
  TORCH_CHECK(
      out.is_cuda() && out.device() == Q.device() &&
          out.scalar_type() == Q.scalar_type() && out.is_contiguous() &&
          out.sizes() == Q.sizes(),
      "out must be a contiguous tensor with Q's device, dtype, and shape");
  const int64_t D64 = Q.size(2);
  TORCH_CHECK(D64 == 128 || D64 == 256, "INT8 FA requires D=128 or 256");
  TORCH_CHECK(block_size > 0 && block_size <= INT32_MAX,
              "block_size must fit positive int32");
  TORCH_CHECK(kv_splits >= 1 && kv_splits <= kMaxSplits,
              "kv_splits must be in [1, 16]");
  TORCH_CHECK(sliding_window >= 0 && sliding_window <= INT32_MAX,
              "sliding_window must fit nonnegative int32");
  TORCH_CHECK(std::isfinite(scale) && scale > 0,
              "scale must be finite positive");
  TORCH_CHECK(key_cache.dim() == 4 && value_cache.dim() == 4,
              "INT8 caches must be [blocks, H_kv, block_size, D]");
  TORCH_CHECK(key_cache.sizes() == value_cache.sizes() &&
                  key_cache.size(0) > 0 && key_cache.size(1) > 0 &&
                  key_cache.size(2) == block_size && key_cache.size(3) == D64,
              "invalid INT8 cache geometry");

  const torch::Tensor caches[2] = {key_cache, value_cache};
  const torch::Tensor scales[2] = {k_scale, v_scale};
  for (int side = 0; side < 2; ++side) {
    const auto& data = caches[side];
    const auto& meta = scales[side];
    TORCH_CHECK(
        data.device() == Q.device() && (data.scalar_type() == torch::kInt8 ||
                                        data.scalar_type() == torch::kUInt8),
        "INT8 cache must be int8/uint8 on Q's device");
    TORCH_CHECK(meta.device() == Q.device() && meta.dim() == 4 &&
                    meta.scalar_type() == torch::kInt32,
                "scale metadata must be int32 on Q's device");
    TORCH_CHECK(meta.size(0) == data.size(0) && meta.size(1) == data.size(1) &&
                    meta.size(2) == block_size && meta.size(3) == D64 / 32,
                "scales must be [blocks, H_kv, block_size, D/32]");
    for (int dim = 0; dim < 4; ++dim) {
      TORCH_CHECK(data.stride(dim) > 0 && meta.stride(dim) > 0,
                  "cache/scale strides must be positive");
    }
  }
  const Int8KvLayout layout =
      make_layout(key_cache, value_cache, k_scale, v_scale);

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
  const auto* props = at::cuda::getDeviceProperties(Q.get_device());
  TORCH_CHECK(props->warpSize == 32, "INT8 FP16 attention requires Wave32");
  const auto stream = at::cuda::getCurrentCUDAStream();

  const int nt = static_cast<int>(Q.size(0));
  const int hq = static_cast<int>(Q.size(1));
  const int d = static_cast<int>(D64);
  const int hk = static_cast<int>(key_cache.size(1));
  const int ns = static_cast<int>(nseq64);
  const int groups = hq / hk;
  const int splits = static_cast<int>(kv_splits);
  const int table_stride = static_cast<int>(block_table.stride(0));
  const int bs = static_cast<int>(block_size);
  const int win = static_cast<int>(sliding_window);
  const float fscale = static_cast<float>(scale);

  const half* q = reinterpret_cast<const half*>(Q.data_ptr());
  const uint8_t* kc = reinterpret_cast<const uint8_t*>(key_cache.data_ptr());
  const uint8_t* vc = reinterpret_cast<const uint8_t*>(value_cache.data_ptr());
  const int* bt = block_table.data_ptr<int>();
  const int* cu = cu_query_lens.data_ptr<int>();
  const int* lens = seq_lens.data_ptr<int>();
  half* o = reinterpret_cast<half*>(out.data_ptr());

  if (decode) {
    const auto opts = Q.options().dtype(torch::kFloat32);
    auto op = torch::empty({nt, hq, splits, d}, opts);
    auto mp = torch::empty({nt, hq, splits}, opts);
    auto lp = torch::empty({nt, hq, splits}, opts);
    const dim3 grid(nt, hq, splits);
    if (d == 128) {
      int8_decode_paged_splitk_kernel<128><<<grid, 128, 0, stream.stream()>>>(
          q, kc, vc, bt, lens, table_stride, bs, op.data_ptr<float>(),
          mp.data_ptr<float>(), lp.data_ptr<float>(), nt, hq, hk, splits,
          groups, fscale, win, cu, ns, layout);
    } else {
      int8_decode_paged_splitk_kernel<256><<<grid, 128, 0, stream.stream()>>>(
          q, kc, vc, bt, lens, table_stride, bs, op.data_ptr<float>(),
          mp.data_ptr<float>(), lp.data_ptr<float>(), nt, hq, hk, splits,
          groups, fscale, win, cu, ns, layout);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    int8_decode_combine_kernel<<<dim3(nt, hq), d, 0, stream.stream()>>>(
        op.data_ptr<float>(), mp.data_ptr<float>(), lp.data_ptr<float>(), o, nt,
        hq, splits, d);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  const bool even_group = (groups % 2 == 0);
  if (d == 128) {
    if (even_group) {
      int8_prefill_launch<128, 2, 8>(q, kc, vc, bt, cu, lens, o, nt, hq, hk, ns,
                                     table_stride, bs, win, fscale, layout,
                                     stream.stream());
    } else {
      int8_prefill_launch<128, 1, 16>(q, kc, vc, bt, cu, lens, o, nt, hq, hk,
                                      ns, table_stride, bs, win, fscale, layout,
                                      stream.stream());
    }
  } else if (even_group) {
    int8_prefill_launch<256, 2, 8>(q, kc, vc, bt, cu, lens, o, nt, hq, hk, ns,
                                   table_stride, bs, win, fscale, layout,
                                   stream.stream());
  } else {
    int8_prefill_launch<256, 1, 16>(q, kc, vc, bt, cu, lens, o, nt, hq, hk, ns,
                                    table_stride, bs, win, fscale, layout,
                                    stream.stream());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

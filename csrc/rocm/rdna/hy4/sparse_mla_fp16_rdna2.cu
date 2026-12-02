// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Sparse & Sliding-Window FP16/BF16 MLA attention kernel for HYV4-Flash on
// RDNA2 (gfx1030) — zero Triton on the hot path:
//   - Mode A (sliding_window <= 0): top-k sparse token indices [T, K] with
//     inline logical->physical page lookup via block_table[req, tok / bs].
//   - Mode B (sliding_window > 0): inline causal sliding window
//     [max(0, pos - sliding_window + 1), pos] without external index buffers.
//
// Architecture:
//   - Wave32 (32 threads) per CTA holding Q (576 dims -> 16 NoPE + 2 RoPE/lane)
//     and FP32 accumulator (16 NoPE dims/lane -> zero LDS reduction for V).
//   - Double-buffered 2 * 576 * 2B = 2304 B LDS for coalesced uint4 KV loads.
//   - Split-KV flash-decoding when num_actual_tokens <= 32, using persistent
//     per-device workspace tensors (no per-step cudaMalloc / fragmentation).
//   - Exact learnable per-head attention sink folded cleanly into online
//   softmax.

#include <torch/all.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <cmath>
#include <type_traits>
#include <unordered_map>

#include "../common/convert.cuh"

#if defined(__HIPCC__) && defined(__gfx1030__)
  #define __HIP__RDNA2__
#endif

namespace vllm {
namespace rdna {
namespace hy4 {

#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)

typedef _Float16 mla_f16x2 __attribute__((ext_vector_type(2)));

constexpr int kNopeDim = 512;
constexpr int kRopeDim = 64;
constexpr int kCombDim = kNopeDim + kRopeDim;  // 576
constexpr int kCombVec4 = kCombDim / 8;        // 72 uint4 vectors
constexpr int kNopePerLane = kNopeDim / 32;    // 16
constexpr int kNopePairs = kNopePerLane / 2;   // 8 f16x2 pairs
constexpr int kRopePerLane = kRopeDim / 32;    // 2
constexpr int kRopePairs = kRopePerLane / 2;   // 1 f16x2 pair
constexpr int kHeadsPerCta = 2;  // 2 heads/CTA -> 56 VGPRs, high occupancy
constexpr int kMaxDecodeSplits = 32;
constexpr int kSplitKvChunk = 128;
constexpr int kBlockKV = 2;
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ int locate_req_binsearch(
    const int32_t* __restrict__ query_start_loc, int t, int num_reqs) {
  int lo_r = 0;
  int hi_r = num_reqs;
  while (lo_r < hi_r) {
    const int mid = (lo_r + hi_r) >> 1;
    if (t >= query_start_loc[mid + 1]) {
      lo_r = mid + 1;
    } else {
      hi_r = mid;
    }
  }
  return min(lo_r, num_reqs - 1);
}

struct SparseMLAWorkspace {
  torch::Tensor partial_ml;   // [max_q * max_h * max_splits, 2] float32 (m, l)
  torch::Tensor partial_acc;  // [max_q * max_h * max_splits, 512] float32

  void ensure(int64_t total_slots, const at::Device& dev) {
    if (!partial_ml.defined() || partial_ml.device() != dev ||
        partial_ml.size(0) < total_slots) {
      const auto opts = torch::TensorOptions().dtype(torch::kFloat).device(dev);
      partial_ml = torch::empty({total_slots, 2}, opts);
      partial_acc = torch::empty({total_slots, kNopeDim}, opts);
    }
  }
};

static SparseMLAWorkspace& get_sparse_mla_workspace() {
  static SparseMLAWorkspace ws;
  return ws;
}

template <bool FAST_EXP2>
__device__ __forceinline__ float mla_expf(float x) {
  if constexpr (FAST_EXP2) {
    return exp2f(x * kLog2E);
  } else {
    return expf(x);
  }
}

__device__ __forceinline__ void mla_fdot2_single_f16(
    const uint32_t* __restrict__ smem_u32,
    const mla_f16x2 (&qn_v2)[kHeadsPerCta][kNopePairs],
    const mla_f16x2 (&qr_v2)[kHeadsPerCta][kRopePairs], int num_heads,
    int h_base, int lane, float sm_scale, float (&m_i)[kHeadsPerCta],
    float (&l_i)[kHeadsPerCta], float (&acc)[kHeadsPerCta][kNopePerLane]) {
  mla_f16x2 kn_v2[kNopePairs];
  mla_f16x2 kr_v2[kRopePairs];
  #pragma unroll
  for (int j = 0; j < kNopePairs; ++j) {
    kn_v2[j] = __builtin_bit_cast(mla_f16x2, smem_u32[lane * kNopePairs + j]);
  }
  #pragma unroll
  for (int j = 0; j < kRopePairs; ++j) {
    kr_v2[j] = __builtin_bit_cast(
        mla_f16x2, smem_u32[(kNopeDim / 2) + lane * kRopePairs + j]);
  }
  #pragma unroll
  for (int hh = 0; hh < kHeadsPerCta; ++hh) {
    if (h_base + hh >= num_heads) continue;
    float partial = 0.0f;
  #pragma unroll
    for (int j = 0; j < kNopePairs; ++j) {
      partial = __builtin_amdgcn_fdot2(qn_v2[hh][j], kn_v2[j], partial, false);
    }
  #pragma unroll
    for (int j = 0; j < kRopePairs; ++j) {
      partial = __builtin_amdgcn_fdot2(qr_v2[hh][j], kr_v2[j], partial, false);
    }
  #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      partial += __shfl_xor(partial, off);
    }
    const float score = partial * sm_scale;
    const float m_new = fmaxf(m_i[hh], score);
    const float alpha =
        (m_i[hh] == -INFINITY) ? 0.0f : exp2f((m_i[hh] - m_new) * kLog2E);
    const float p = exp2f((score - m_new) * kLog2E);
    l_i[hh] = l_i[hh] * alpha + p;
    const float ph = static_cast<float>(static_cast<_Float16>(p));
  #pragma unroll
    for (int j = 0; j < kNopePairs; ++j) {
      const float k0 = static_cast<float>(kn_v2[j][0]);
      const float k1 = static_cast<float>(kn_v2[j][1]);
      acc[hh][2 * j + 0] = acc[hh][2 * j + 0] * alpha + ph * k0;
      acc[hh][2 * j + 1] = acc[hh][2 * j + 1] * alpha + ph * k1;
    }
    m_i[hh] = m_new;
  }
}

__device__ __forceinline__ void mla_fdot2_pair_f16(
    const uint32_t* __restrict__ smem_u32_0, bool valid0,
    const uint32_t* __restrict__ smem_u32_1, bool valid1,
    const mla_f16x2 (&qn_v2)[kHeadsPerCta][kNopePairs],
    const mla_f16x2 (&qr_v2)[kHeadsPerCta][kRopePairs], int num_heads,
    int h_base, int lane, float sm_scale, float (&m_i)[kHeadsPerCta],
    float (&l_i)[kHeadsPerCta], float (&acc)[kHeadsPerCta][kNopePerLane]) {
  if (!valid0 && !valid1) return;
  if (!valid1) {
    mla_fdot2_single_f16(smem_u32_0, qn_v2, qr_v2, num_heads, h_base, lane,
                         sm_scale, m_i, l_i, acc);
    return;
  }
  if (!valid0) {
    mla_fdot2_single_f16(smem_u32_1, qn_v2, qr_v2, num_heads, h_base, lane,
                         sm_scale, m_i, l_i, acc);
    return;
  }

  mla_f16x2 kn0_v2[kNopePairs], kn1_v2[kNopePairs];
  mla_f16x2 kr0_v2[kRopePairs], kr1_v2[kRopePairs];
  #pragma unroll
  for (int j = 0; j < kNopePairs; ++j) {
    kn0_v2[j] =
        __builtin_bit_cast(mla_f16x2, smem_u32_0[lane * kNopePairs + j]);
    kn1_v2[j] =
        __builtin_bit_cast(mla_f16x2, smem_u32_1[lane * kNopePairs + j]);
  }
  #pragma unroll
  for (int j = 0; j < kRopePairs; ++j) {
    kr0_v2[j] = __builtin_bit_cast(
        mla_f16x2, smem_u32_0[(kNopeDim / 2) + lane * kRopePairs + j]);
    kr1_v2[j] = __builtin_bit_cast(
        mla_f16x2, smem_u32_1[(kNopeDim / 2) + lane * kRopePairs + j]);
  }

  float s0[kHeadsPerCta], s1[kHeadsPerCta];
  #pragma unroll
  for (int hh = 0; hh < kHeadsPerCta; ++hh) {
    if (h_base + hh >= num_heads) {
      s0[hh] = -INFINITY;
      s1[hh] = -INFINITY;
      continue;
    }
    float p0 = 0.0f, p1 = 0.0f;
  #pragma unroll
    for (int j = 0; j < kNopePairs; ++j) {
      p0 = __builtin_amdgcn_fdot2(qn_v2[hh][j], kn0_v2[j], p0, false);
      p1 = __builtin_amdgcn_fdot2(qn_v2[hh][j], kn1_v2[j], p1, false);
    }
  #pragma unroll
    for (int j = 0; j < kRopePairs; ++j) {
      p0 = __builtin_amdgcn_fdot2(qr_v2[hh][j], kr0_v2[j], p0, false);
      p1 = __builtin_amdgcn_fdot2(qr_v2[hh][j], kr1_v2[j], p1, false);
    }
  #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      p0 += __shfl_xor(p0, off);
      p1 += __shfl_xor(p1, off);
    }
    s0[hh] = p0 * sm_scale;
    s1[hh] = p1 * sm_scale;
  }

  // Transpose (kn0_v2[j], kn1_v2[j]) -> (k_even, k_odd) in-place across 2 KVs
  // once so both heads accumulate PV via packed v_dot2_f32_f16.
  #pragma unroll
  for (int j = 0; j < kNopePairs; ++j) {
    const uint32_t u0 = __builtin_bit_cast(uint32_t, kn0_v2[j]);
    const uint32_t u1 = __builtin_bit_cast(uint32_t, kn1_v2[j]);
    kn0_v2[j] =
        __builtin_bit_cast(mla_f16x2, (u0 & 0xFFFFu) | ((u1 & 0xFFFFu) << 16));
    kn1_v2[j] = __builtin_bit_cast(mla_f16x2, (u0 >> 16) | (u1 & 0xFFFF0000u));
  }

  #pragma unroll
  for (int hh = 0; hh < kHeadsPerCta; ++hh) {
    if (h_base + hh >= num_heads) continue;
    const float m_new = fmaxf(m_i[hh], fmaxf(s0[hh], s1[hh]));
    const float alpha =
        (m_i[hh] == -INFINITY) ? 0.0f : exp2f((m_i[hh] - m_new) * kLog2E);
    const float p0 = exp2f((s0[hh] - m_new) * kLog2E);
    const float p1 = exp2f((s1[hh] - m_new) * kLog2E);
    l_i[hh] = l_i[hh] * alpha + (p0 + p1);
    const mla_f16x2 pv = {static_cast<_Float16>(p0), static_cast<_Float16>(p1)};
  #pragma unroll
    for (int j = 0; j < kNopePairs; ++j) {
      acc[hh][2 * j + 0] = __builtin_amdgcn_fdot2(
          pv, kn0_v2[j], acc[hh][2 * j + 0] * alpha, false);
      acc[hh][2 * j + 1] = __builtin_amdgcn_fdot2(
          pv, kn1_v2[j], acc[hh][2 * j + 1] * alpha, false);
    }
    m_i[hh] = m_new;
  }
}

template <typename ScalarT, bool IS_SWA, bool SPLIT>
__global__ __launch_bounds__(32) void sparse_mla_fp16_kernel(
    const uint16_t* __restrict__ q_nope,  // [T, H, 512]
    const uint16_t* __restrict__ q_pe,    // [T, H, 64]
    int q_nope_s0, int q_nope_s1, int q_pe_s0, int q_pe_s1,
    const uint16_t* __restrict__ kv_cache,  // [num_blocks, block_size, 576]
    int64_t kv_s0, int64_t kv_s1, int block_size,
    const int32_t* __restrict__ block_table,  // [num_reqs, max_blocks]
    int block_table_s0, int max_blocks,
    const int32_t* __restrict__ query_start_loc,  // [num_reqs + 1]
    const int32_t* __restrict__ seq_lens,         // [num_reqs]
    const int32_t* __restrict__ topk_indices,     // [T, K] or nullptr
    int topk_s0, int topk_k,
    const float* __restrict__ attn_sink,  // [H] or nullptr
    uint16_t* __restrict__ out,           // [T, H, 512]
    int out_s0, int out_s1,
    float* __restrict__ partial_ml,   // [T, H, S, 2]
    float* __restrict__ partial_acc,  // [T, H, S, 512]
    float sm_scale, int sliding_window, int num_actual_tokens, int num_reqs,
    int num_heads, int num_splits, int split_kv_chunk) {
  const int t = blockIdx.x;
  const int h_base = blockIdx.y * kHeadsPerCta;
  const int split = SPLIT ? blockIdx.z : 0;
  const int lane = threadIdx.x;

  if (t >= num_actual_tokens) {
    if (!SPLIT && split == 0 && t < num_actual_tokens) return;
    if (!SPLIT && t >= num_actual_tokens) {
  #pragma unroll
      for (int hh = 0; hh < kHeadsPerCta; ++hh) {
        const int h = h_base + hh;
        if (h < num_heads) {
          uint16_t* dst = out + static_cast<int64_t>(t) * out_s0 +
                          static_cast<int64_t>(h) * out_s1;
          for (int d = 0; d < kNopePerLane; ++d) {
            dst[lane * kNopePerLane + d] = 0;
          }
        }
      }
    }
    return;
  }

  // Locate request id from query_start_loc[1..num_reqs].
  int lo_r = 0;
  int hi_r = num_reqs;
  while (lo_r < hi_r) {
    const int mid = (lo_r + hi_r) >> 1;
    if (t >= query_start_loc[mid + 1]) {
      lo_r = mid + 1;
    } else {
      hi_r = mid;
    }
  }
  const int req = min(lo_r, num_reqs - 1);
  const int start = query_start_loc[req];
  const int end = query_start_loc[req + 1];
  const int seq_len = seq_lens[req];

  int total_kv = 0;
  int win_start = 0;
  if constexpr (IS_SWA) {
    const int pos = seq_len - (end - start) + (t - start);
    if (pos >= 0 && t < query_start_loc[num_reqs]) {
      win_start = max(0, pos - sliding_window + 1);
      total_kv = pos - win_start + 1;
    }
  } else {
    if (t < query_start_loc[num_reqs]) {
      total_kv = topk_k;
    }
  }

  const int base_win = (IS_SWA && std::is_same_v<ScalarT, vllm::rdna::Fp16>)
                           ? (win_start & ~(kBlockKV - 1))
                           : win_start;
  const int span_hi =
      (IS_SWA && std::is_same_v<ScalarT, vllm::rdna::Fp16>)
          ? ((total_kv > 0) ? (total_kv + (win_start & (kBlockKV - 1))) : 0)
          : total_kv;
  const int kv_lo = SPLIT ? (split * split_kv_chunk) : 0;
  const int kv_hi = SPLIT ? min(span_hi, kv_lo + split_kv_chunk) : span_hi;

  // Load query vectors for this CTA's head slice into registers.
  constexpr bool kUseFdot2 = std::is_same_v<ScalarT, vllm::rdna::Fp16>;
  float qn[kHeadsPerCta][kNopePerLane];
  float qr[kHeadsPerCta][kRopePerLane];
  mla_f16x2 qn_v2[kHeadsPerCta][kNopePairs];
  mla_f16x2 qr_v2[kHeadsPerCta][kRopePairs];
  float acc[kHeadsPerCta][kNopePerLane];
  float m_i[kHeadsPerCta];
  float l_i[kHeadsPerCta];

  #pragma unroll
  for (int hh = 0; hh < kHeadsPerCta; ++hh) {
    const int h = h_base + hh;
    m_i[hh] = -INFINITY;
    l_i[hh] = 0.0f;
  #pragma unroll
    for (int j = 0; j < kNopePerLane; ++j) acc[hh][j] = 0.0f;
    if (h < num_heads) {
      const uint16_t* qn_p = q_nope + static_cast<int64_t>(t) * q_nope_s0 +
                             static_cast<int64_t>(h) * q_nope_s1;
      const uint16_t* qr_p = q_pe + static_cast<int64_t>(t) * q_pe_s0 +
                             static_cast<int64_t>(h) * q_pe_s1;
      if constexpr (kUseFdot2) {
  #pragma unroll
        for (int j = 0; j < kNopePairs; ++j) {
          uint32_t tmp;
          __builtin_memcpy(&tmp, qn_p + lane * kNopePerLane + 2 * j, 4);
          qn_v2[hh][j] = __builtin_bit_cast(mla_f16x2, tmp);
        }
  #pragma unroll
        for (int j = 0; j < kRopePairs; ++j) {
          uint32_t tmp;
          __builtin_memcpy(&tmp, qr_p + lane * kRopePerLane + 2 * j, 4);
          qr_v2[hh][j] = __builtin_bit_cast(mla_f16x2, tmp);
        }
      } else {
  #pragma unroll
        for (int j = 0; j < kNopePerLane; ++j) {
          qn[hh][j] = ScalarT::to_float(qn_p[lane * kNopePerLane + j]);
        }
  #pragma unroll
        for (int j = 0; j < kRopePerLane; ++j) {
          qr[hh][j] = ScalarT::to_float(qr_p[lane * kRopePerLane + j]);
        }
      }
    }
  }

  if (kv_hi > kv_lo) {
    const int32_t* bt_row =
        block_table + static_cast<int64_t>(req) * block_table_s0;
    const int32_t* tk_row =
        IS_SWA ? nullptr : (topk_indices + static_cast<int64_t>(t) * topk_s0);

    auto resolve_tok = [&](int k_idx) -> int {
      if constexpr (IS_SWA) {
        return base_win + k_idx;
      } else {
        return tk_row[k_idx];
      }
    };

    if constexpr (kUseFdot2) {
      __shared__ uint4 s_kv_blk[kBlockKV][kCombVec4];
      auto load_kv_slot = [&](int tok_pos, int slot) -> bool {
        if (tok_pos < 0 || tok_pos >= seq_len) return false;
        if constexpr (IS_SWA) {
          if (tok_pos < win_start) return false;
        }
        const int blk_idx = tok_pos / block_size;
        if (blk_idx >= max_blocks) return false;
        const int phys_blk = bt_row[blk_idx];
        if (phys_blk < 0) return false;
        const int blk_off = tok_pos % block_size;
        const uint4* src = reinterpret_cast<const uint4*>(
            kv_cache + static_cast<int64_t>(phys_blk) * kv_s0 +
            static_cast<int64_t>(blk_off) * kv_s1);
  #pragma unroll
        for (int i = lane; i < kCombVec4; i += 32) {
          s_kv_blk[slot][i] = src[i];
        }
        return true;
      };

      for (int k_base = kv_lo; k_base < kv_hi; k_base += kBlockKV) {
        const bool ok0 = load_kv_slot(resolve_tok(k_base), 0);
        const bool ok1 = (k_base + 1 < kv_hi)
                             ? load_kv_slot(resolve_tok(k_base + 1), 1)
                             : false;
        __syncthreads();
        mla_fdot2_pair_f16(reinterpret_cast<const uint32_t*>(s_kv_blk[0]), ok0,
                           reinterpret_cast<const uint32_t*>(s_kv_blk[1]), ok1,
                           qn_v2, qr_v2, num_heads, h_base, lane, sm_scale, m_i,
                           l_i, acc);
        __syncthreads();
      }
    } else {
      // Double-buffered 576-half LDS = 2 * 576 * 2 = 2304 bytes.
      __shared__ uint4 s_kv[2][kCombVec4];
      auto load_kv_buf = [&](int tok_pos, int buf) {
        if (tok_pos < 0 || tok_pos >= seq_len) return;
        const int blk_idx = tok_pos / block_size;
        if (blk_idx >= max_blocks) return;
        const int phys_blk = bt_row[blk_idx];
        if (phys_blk < 0) return;
        const int blk_off = tok_pos % block_size;
        const uint16_t* src_u16 = kv_cache +
                                  static_cast<int64_t>(phys_blk) * kv_s0 +
                                  static_cast<int64_t>(blk_off) * kv_s1;
        const uint4* src = reinterpret_cast<const uint4*>(src_u16);
  #pragma unroll
        for (int i = lane; i < kCombVec4; i += 32) {
          s_kv[buf][i] = src[i];
        }
      };

      int cur_tok = resolve_tok(kv_lo);
      load_kv_buf(cur_tok, 0);
      __syncthreads();

      for (int k = kv_lo; k < kv_hi; ++k) {
        const int buf = (k - kv_lo) & 1;
        const int next_tok = (k + 1 < kv_hi) ? resolve_tok(k + 1) : -1;
        if (k + 1 < kv_hi) {
          load_kv_buf(next_tok, buf ^ 1);
        }

        if (cur_tok >= 0 && cur_tok < seq_len) {
          const uint16_t* smem_h = reinterpret_cast<const uint16_t*>(s_kv[buf]);
          float kn[kNopePerLane];
          float kr[kRopePerLane];
  #pragma unroll
          for (int j = 0; j < kNopePerLane; ++j) {
            kn[j] = ScalarT::to_float(smem_h[lane * kNopePerLane + j]);
          }
  #pragma unroll
          for (int j = 0; j < kRopePerLane; ++j) {
            kr[j] =
                ScalarT::to_float(smem_h[kNopeDim + lane * kRopePerLane + j]);
          }

  #pragma unroll
          for (int hh = 0; hh < kHeadsPerCta; ++hh) {
            if (h_base + hh >= num_heads) continue;
            float partial = 0.0f;
  #pragma unroll
            for (int j = 0; j < kNopePerLane; ++j) {
              partial += qn[hh][j] * kn[j];
            }
  #pragma unroll
            for (int j = 0; j < kRopePerLane; ++j) {
              partial += qr[hh][j] * kr[j];
            }
  #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
              partial += __shfl_xor(partial, off);
            }
            const float score = partial * sm_scale;
            const float m_new = fmaxf(m_i[hh], score);
            const float alpha =
                (m_i[hh] == -INFINITY) ? 0.0f : expf(m_i[hh] - m_new);
            const float p = expf(score - m_new);
            l_i[hh] = l_i[hh] * alpha + p;
  #pragma unroll
            for (int j = 0; j < kNopePerLane; ++j) {
              acc[hh][j] = acc[hh][j] * alpha + p * kn[j];
            }
            m_i[hh] = m_new;
          }
        }
        cur_tok = next_tok;
        __syncthreads();
      }
    }
  }

  if constexpr (SPLIT) {
  #pragma unroll
    for (int hh = 0; hh < kHeadsPerCta; ++hh) {
      const int h = h_base + hh;
      if (h >= num_heads) continue;
      const int64_t slot =
          (static_cast<int64_t>(t) * num_heads + h) * num_splits + split;
      if (lane == 0) {
        partial_ml[slot * 2 + 0] = m_i[hh];
        partial_ml[slot * 2 + 1] = l_i[hh];
      }
      float* pacc = partial_acc + slot * kNopeDim;
  #pragma unroll
      for (int j = 0; j < kNopePerLane; ++j) {
        pacc[lane * kNopePerLane + j] = acc[hh][j];
      }
    }
  } else {
  #pragma unroll
    for (int hh = 0; hh < kHeadsPerCta; ++hh) {
      const int h = h_base + hh;
      if (h >= num_heads) continue;
      uint16_t* dst = out + static_cast<int64_t>(t) * out_s0 +
                      static_cast<int64_t>(h) * out_s1;
      if (l_i[hh] <= 0.0f) {
  #pragma unroll
        for (int j = 0; j < kNopePerLane; ++j) dst[lane * kNopePerLane + j] = 0;
        continue;
      }
      const float sink = attn_sink ? attn_sink[h] : -INFINITY;
      float m_fin = m_i[hh];
      if (sink > -1e30f) m_fin = fmaxf(m_fin, sink);
      const float alpha = mla_expf<kUseFdot2>(m_i[hh] - m_fin);
      const float l_fin =
          ((sink > -1e30f) ? mla_expf<kUseFdot2>(sink - m_fin) : 0.0f) +
          l_i[hh] * alpha;
      const float inv_l = (l_fin > 0.0f) ? (1.0f / l_fin) : 0.0f;
  #pragma unroll
      for (int j = 0; j < kNopePerLane; ++j) {
        dst[lane * kNopePerLane + j] =
            ScalarT::from_float((alpha * acc[hh][j]) * inv_l);
      }
    }
  }
}

template <typename ScalarT>
__global__ __launch_bounds__(32) void sparse_mla_combine_kernel(
    const float* __restrict__ partial_ml,   // [T, H, S, 2]
    const float* __restrict__ partial_acc,  // [T, H, S, 512]
    const float* __restrict__ attn_sink,    // [H] or nullptr
    uint16_t* __restrict__ out,             // [T, H, 512]
    int out_s0, int out_s1, int num_actual_tokens, int num_heads,
    int num_splits) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int lane = threadIdx.x;
  if (h >= num_heads) return;

  uint16_t* dst =
      out + static_cast<int64_t>(t) * out_s0 + static_cast<int64_t>(h) * out_s1;
  if (t >= num_actual_tokens) {
  #pragma unroll
    for (int j = 0; j < kNopePerLane; ++j) dst[lane * kNopePerLane + j] = 0;
    return;
  }

  const int64_t base_slot =
      (static_cast<int64_t>(t) * num_heads + h) * num_splits;
  float m_max = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    if (partial_ml[(base_slot + s) * 2 + 1] > 0.0f) {
      m_max = fmaxf(m_max, partial_ml[(base_slot + s) * 2 + 0]);
    }
  }
  if (m_max == -INFINITY) {
  #pragma unroll
    for (int j = 0; j < kNopePerLane; ++j) dst[lane * kNopePerLane + j] = 0;
    return;
  }

  const float sink = attn_sink ? attn_sink[h] : -INFINITY;
  if (sink > -1e30f) m_max = fmaxf(m_max, sink);

  constexpr bool kFastExp2 = std::is_same_v<ScalarT, vllm::rdna::Fp16>;
  float l_tot = (sink > -1e30f) ? mla_expf<kFastExp2>(sink - m_max) : 0.0f;
  float acc[kNopePerLane];
  #pragma unroll
  for (int j = 0; j < kNopePerLane; ++j) acc[j] = 0.0f;

  for (int s = 0; s < num_splits; ++s) {
    const float ls = partial_ml[(base_slot + s) * 2 + 1];
    if (ls <= 0.0f) continue;
    const float ms = partial_ml[(base_slot + s) * 2 + 0];
    const float alpha = mla_expf<kFastExp2>(ms - m_max);
    l_tot += ls * alpha;
    const float* pacc = partial_acc + (base_slot + s) * kNopeDim;
  #pragma unroll
    for (int j = 0; j < kNopePerLane; ++j) {
      acc[j] += alpha * pacc[lane * kNopePerLane + j];
    }
  }
  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  #pragma unroll
  for (int j = 0; j < kNopePerLane; ++j) {
    dst[lane * kNopePerLane + j] = ScalarT::from_float(acc[j] * inv_l);
  }
}

__device__ __forceinline__ void mla_finalize_f16(
    uint16_t* __restrict__ out, int out_s0, int out_s1, int t, int h_base,
    int num_heads, int lane, const float* __restrict__ attn_sink,
    const float (&m_i)[kHeadsPerCta], const float (&l_i)[kHeadsPerCta],
    const float (&acc)[kHeadsPerCta][kNopePerLane]) {
  #pragma unroll
  for (int hh = 0; hh < kHeadsPerCta; ++hh) {
    const int h = h_base + hh;
    if (h >= num_heads) continue;
    uint16_t* dst = out + static_cast<int64_t>(t) * out_s0 +
                    static_cast<int64_t>(h) * out_s1;
    if (l_i[hh] <= 0.0f) {
  #pragma unroll
      for (int j = 0; j < kNopePerLane; ++j) dst[lane * kNopePerLane + j] = 0;
      continue;
    }
    const float sink = attn_sink ? attn_sink[h] : -INFINITY;
    float m_fin = m_i[hh];
    if (sink > -1e30f) m_fin = fmaxf(m_fin, sink);
    const float alpha = mla_expf<true>(m_i[hh] - m_fin);
    const float l_fin =
        ((sink > -1e30f) ? mla_expf<true>(sink - m_fin) : 0.0f) +
        l_i[hh] * alpha;
    const float inv_l = (l_fin > 0.0f) ? (1.0f / l_fin) : 0.0f;
  #pragma unroll
    for (int j = 0; j < kNopePerLane; ++j) {
      dst[lane * kNopePerLane + j] =
          vllm::rdna::Fp16::from_float((alpha * acc[hh][j]) * inv_l);
    }
  }
}

// DSA prefill kernel: kWaves Wave32 waves process (kWaves * 2) heads of 1
// query token per CTA, loading BKV=8 sparse KV vectors cooperatively per step.
template <int kWaves>
__global__
__launch_bounds__(kWaves * 32) void sparse_mla_fp16_dsa_prefill_kernel(
    const uint16_t* __restrict__ q_nope,  // [T, H, 512]
    const uint16_t* __restrict__ q_pe,    // [T, H, 64]
    int q_nope_s0, int q_nope_s1, int q_pe_s0, int q_pe_s1,
    const uint16_t* __restrict__ kv_cache,  // [num_blocks, block_size, 576]
    int64_t kv_s0, int64_t kv_s1, int block_size,
    const int32_t* __restrict__ block_table,  // [num_reqs, max_blocks]
    int block_table_s0, int max_blocks,
    const int32_t* __restrict__ query_start_loc,  // [num_reqs + 1]
    const int32_t* __restrict__ seq_lens,         // [num_reqs]
    const int32_t* __restrict__ topk_indices,     // [T, K]
    int topk_s0, int topk_k,
    const float* __restrict__ attn_sink,  // [H] or nullptr
    uint16_t* __restrict__ out,           // [T, H, 512]
    int out_s0, int out_s1, float sm_scale, int num_actual_tokens, int num_reqs,
    int num_heads) {
  constexpr int kBKV = kWaves;
  const int t = blockIdx.x;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h_base = blockIdx.y * (kWaves * kHeadsPerCta) + wave * kHeadsPerCta;

  if (t >= num_actual_tokens) {
  #pragma unroll
    for (int hh = 0; hh < kHeadsPerCta; ++hh) {
      const int h = h_base + hh;
      if (h < num_heads) {
        uint16_t* dst = out + static_cast<int64_t>(t) * out_s0 +
                        static_cast<int64_t>(h) * out_s1;
  #pragma unroll
        for (int d = 0; d < kNopePerLane; ++d) dst[lane * kNopePerLane + d] = 0;
      }
    }
    return;
  }

  const int req = locate_req_binsearch(query_start_loc, t, num_reqs);
  const int seq_len = seq_lens[req];
  const int total_kv = (t < query_start_loc[num_reqs]) ? topk_k : 0;

  mla_f16x2 qn_v2[kHeadsPerCta][kNopePairs];
  mla_f16x2 qr_v2[kHeadsPerCta][kRopePairs];
  float acc[kHeadsPerCta][kNopePerLane];
  float m_i[kHeadsPerCta];
  float l_i[kHeadsPerCta];

  #pragma unroll
  for (int hh = 0; hh < kHeadsPerCta; ++hh) {
    const int h = h_base + hh;
    m_i[hh] = -INFINITY;
    l_i[hh] = 0.0f;
  #pragma unroll
    for (int j = 0; j < kNopePerLane; ++j) acc[hh][j] = 0.0f;
    if (h < num_heads) {
      const uint16_t* qn_p = q_nope + static_cast<int64_t>(t) * q_nope_s0 +
                             static_cast<int64_t>(h) * q_nope_s1;
      const uint16_t* qr_p = q_pe + static_cast<int64_t>(t) * q_pe_s0 +
                             static_cast<int64_t>(h) * q_pe_s1;
  #pragma unroll
      for (int j = 0; j < kNopePairs; ++j) {
        uint32_t tmp;
        __builtin_memcpy(&tmp, qn_p + lane * kNopePerLane + 2 * j, 4);
        qn_v2[hh][j] = __builtin_bit_cast(mla_f16x2, tmp);
      }
  #pragma unroll
      for (int j = 0; j < kRopePairs; ++j) {
        uint32_t tmp;
        __builtin_memcpy(&tmp, qr_p + lane * kRopePerLane + 2 * j, 4);
        qr_v2[hh][j] = __builtin_bit_cast(mla_f16x2, tmp);
      }
    }
  }

  if (total_kv > 0) {
    __shared__ uint4 s_kv[2][kBKV][kCombVec4];
    __shared__ uint8_t s_valid[2][kBKV];
    const int32_t* bt_row =
        block_table + static_cast<int64_t>(req) * block_table_s0;
    const int32_t* tk_row = topk_indices + static_cast<int64_t>(t) * topk_s0;

    auto load_tile = [&](int k_base, int buf) {
  #pragma unroll
      for (int b = wave; b < kBKV; b += kWaves) {
        const int tk_idx = k_base + b;
        int phys_blk = -1;
        int blk_off = 0;
        if (tk_idx < total_kv) {
          const int tok_pos = tk_row[tk_idx];
          if (tok_pos >= 0 && tok_pos < seq_len) {
            const int blk_idx = tok_pos / block_size;
            if (blk_idx < max_blocks) {
              phys_blk = bt_row[blk_idx];
              blk_off = tok_pos % block_size;
            }
          }
        }
        if (lane == 0) s_valid[buf][b] = (phys_blk >= 0) ? 1 : 0;
        if (phys_blk >= 0) {
          const uint4* src = reinterpret_cast<const uint4*>(
              kv_cache + static_cast<int64_t>(phys_blk) * kv_s0 +
              static_cast<int64_t>(blk_off) * kv_s1);
  #pragma unroll
          for (int i = lane; i < kCombVec4; i += 32) {
            s_kv[buf][b][i] = src[i];
          }
        }
      }
    };

    load_tile(0, 0);
    __syncthreads();

    for (int k_base = 0, step = 0; k_base < total_kv; k_base += kBKV, ++step) {
      const int buf = step & 1;
      if (k_base + kBKV < total_kv) {
        load_tile(k_base + kBKV, buf ^ 1);
      }
  #pragma unroll
      for (int b = 0; b < kBKV; b += 2) {
        mla_fdot2_pair_f16(reinterpret_cast<const uint32_t*>(s_kv[buf][b]),
                           s_valid[buf][b] != 0,
                           reinterpret_cast<const uint32_t*>(s_kv[buf][b + 1]),
                           s_valid[buf][b + 1] != 0, qn_v2, qr_v2, num_heads,
                           h_base, lane, sm_scale, m_i, l_i, acc);
      }
      __syncthreads();
    }
  }

  mla_finalize_f16(out, out_s0, out_s1, t, h_base, num_heads, lane, attn_sink,
                   m_i, l_i, acc);
}

// SWA prefill kernel: BQ=4 query tokens x 4 heads per CTA (256 threads = 8
// Wave32 waves, 2 heads/wave), sharing BKV=8 double-buffered LDS KV loads.
__global__ __launch_bounds__(256) void sparse_mla_fp16_swa_prefill_kernel(
    const uint16_t* __restrict__ q_nope,  // [T, H, 512]
    const uint16_t* __restrict__ q_pe,    // [T, H, 64]
    int q_nope_s0, int q_nope_s1, int q_pe_s0, int q_pe_s1,
    const uint16_t* __restrict__ kv_cache,  // [num_blocks, block_size, 576]
    int64_t kv_s0, int64_t kv_s1, int block_size,
    const int32_t* __restrict__ block_table,  // [num_reqs, max_blocks]
    int block_table_s0, int max_blocks,
    const int32_t* __restrict__ query_start_loc,  // [num_reqs + 1]
    const int32_t* __restrict__ seq_lens,         // [num_reqs]
    const float* __restrict__ attn_sink,          // [H] or nullptr
    uint16_t* __restrict__ out,                   // [T, H, 512]
    int out_s0, int out_s1, float sm_scale, int sliding_window,
    int num_actual_tokens, int num_reqs, int num_heads, int total_tokens) {
  constexpr int kBQ = 4;
  constexpr int kBKV = 8;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;  // 0..7
  const int lane = tid & 31;
  const int w_q = wave >> 1;  // 0..3
  const int w_h = wave & 1;   // 0..1
  const int t0 = blockIdx.x * kBQ;
  const int h_base = blockIdx.y * 4 + w_h * kHeadsPerCta;
  const int my_t = t0 + w_q;

  __shared__ int sh_req[kBQ];
  __shared__ int sh_win_start[kBQ];
  __shared__ int sh_pos[kBQ];
  __shared__ int sh_seq_len[kBQ];
  __shared__ uint8_t sh_valid[kBQ];

  if (tid < kBQ) {
    const int tq = t0 + tid;
    if (tq < num_actual_tokens && tq < query_start_loc[num_reqs]) {
      const int r = locate_req_binsearch(query_start_loc, tq, num_reqs);
      const int start = query_start_loc[r];
      const int end = query_start_loc[r + 1];
      const int sl = seq_lens[r];
      const int pos = sl - (end - start) + (tq - start);
      const int ws = max(0, pos - sliding_window + 1);
      sh_req[tid] = r;
      sh_seq_len[tid] = sl;
      sh_pos[tid] = pos;
      sh_win_start[tid] = ws;
      sh_valid[tid] = (pos >= 0) ? 1 : 0;
    } else {
      sh_req[tid] = -1;
      sh_seq_len[tid] = 0;
      sh_pos[tid] = -1;
      sh_win_start[tid] = 0;
      sh_valid[tid] = 0;
    }
  }
  __syncthreads();

  const int my_pos = sh_pos[w_q];
  const int my_win_start = sh_win_start[w_q];

  mla_f16x2 qn_v2[kHeadsPerCta][kNopePairs];
  mla_f16x2 qr_v2[kHeadsPerCta][kRopePairs];
  float acc[kHeadsPerCta][kNopePerLane];
  float m_i[kHeadsPerCta];
  float l_i[kHeadsPerCta];

  #pragma unroll
  for (int hh = 0; hh < kHeadsPerCta; ++hh) {
    const int h = h_base + hh;
    m_i[hh] = -INFINITY;
    l_i[hh] = 0.0f;
  #pragma unroll
    for (int j = 0; j < kNopePerLane; ++j) acc[hh][j] = 0.0f;
    if (my_t < num_actual_tokens && h < num_heads) {
      const uint16_t* qn_p = q_nope + static_cast<int64_t>(my_t) * q_nope_s0 +
                             static_cast<int64_t>(h) * q_nope_s1;
      const uint16_t* qr_p = q_pe + static_cast<int64_t>(my_t) * q_pe_s0 +
                             static_cast<int64_t>(h) * q_pe_s1;
  #pragma unroll
      for (int j = 0; j < kNopePairs; ++j) {
        uint32_t tmp;
        __builtin_memcpy(&tmp, qn_p + lane * kNopePerLane + 2 * j, 4);
        qn_v2[hh][j] = __builtin_bit_cast(mla_f16x2, tmp);
      }
  #pragma unroll
      for (int j = 0; j < kRopePairs; ++j) {
        uint32_t tmp;
        __builtin_memcpy(&tmp, qr_p + lane * kRopePerLane + 2 * j, 4);
        qr_v2[hh][j] = __builtin_bit_cast(mla_f16x2, tmp);
      }
    }
  }

  __shared__ uint4 s_kv[2][kBKV][kCombVec4];
  __shared__ uint8_t s_valid[2][kBKV];
  const bool fast_same_req =
      sh_valid[0] && sh_valid[1] && sh_valid[2] && sh_valid[3] &&
      sh_req[1] == sh_req[0] && sh_req[2] == sh_req[0] &&
      sh_req[3] == sh_req[0] && sh_pos[1] == sh_pos[0] + 1 &&
      sh_pos[2] == sh_pos[0] + 2 && sh_pos[3] == sh_pos[0] + 3;

  if (fast_same_req) {
    const int32_t* bt_row =
        block_table + static_cast<int64_t>(sh_req[0]) * block_table_s0;
    const int sl = sh_seq_len[0];
    const int union_lo = sh_win_start[0];
    const int union_hi = min(sl - 1, sh_pos[3]);

    if (union_hi >= union_lo) {
      const int aligned_lo = union_lo & ~(kBlockKV - 1);
      auto load_kv_wave = [&](int tok_pos, int buf, int slot) {
        int phys_blk = -1;
        int blk_off = 0;
        if (tok_pos >= 0 && tok_pos <= union_hi) {
          const int blk_idx = tok_pos / block_size;
          if (blk_idx < max_blocks) {
            phys_blk = bt_row[blk_idx];
            blk_off = tok_pos % block_size;
          }
        }
        if (lane == 0) s_valid[buf][slot] = (phys_blk >= 0) ? 1 : 0;
        if (phys_blk >= 0) {
          const uint4* src = reinterpret_cast<const uint4*>(
              kv_cache + static_cast<int64_t>(phys_blk) * kv_s0 +
              static_cast<int64_t>(blk_off) * kv_s1);
  #pragma unroll
          for (int i = lane; i < kCombVec4; i += 32) {
            s_kv[buf][slot][i] = src[i];
          }
        }
      };

      load_kv_wave(aligned_lo + wave, 0, wave);
      __syncthreads();

      for (int k_base = aligned_lo, step = 0; k_base <= union_hi;
           k_base += kBKV, ++step) {
        const int buf = step & 1;
        if (k_base + kBKV <= union_hi) {
          load_kv_wave(k_base + kBKV + wave, buf ^ 1, wave);
        }
  #pragma unroll
        for (int b = 0; b < kBKV; b += 2) {
          const int kv0 = k_base + b;
          const int kv1 = kv0 + 1;
          const bool v0 = s_valid[buf][b] && kv0 >= my_win_start &&
                          kv0 <= my_pos && kv0 < sl;
          const bool v1 = s_valid[buf][b + 1] && kv1 >= my_win_start &&
                          kv1 <= my_pos && kv1 < sl;
          mla_fdot2_pair_f16(
              reinterpret_cast<const uint32_t*>(s_kv[buf][b]), v0,
              reinterpret_cast<const uint32_t*>(s_kv[buf][b + 1]), v1, qn_v2,
              qr_v2, num_heads, h_base, lane, sm_scale, m_i, l_i, acc);
        }
        __syncthreads();
      }
    }
  } else {
    // Fallback for CTA straddling request boundaries or tail (< 4 tokens):
    // iterate per-query cooperatively across all 8 waves so 2-aligned pair
    // softmax remains 0-ULP bit-identical to the fast path.
    for (int wq = 0; wq < kBQ; ++wq) {
      if (!sh_valid[wq]) continue;
      const int r_req = sh_req[wq];
      const int r_sl = sh_seq_len[wq];
      const int r_ws = sh_win_start[wq];
      const int r_hi = min(r_sl - 1, sh_pos[wq]);
      if (r_hi < r_ws) continue;
      const int32_t* bt_row =
          block_table + static_cast<int64_t>(r_req) * block_table_s0;
      const int aligned_lo = r_ws & ~(kBlockKV - 1);
      auto load_wq_wave = [&](int tok_pos, int buf, int slot) {
        int phys_blk = -1;
        int blk_off = 0;
        if (tok_pos >= 0 && tok_pos <= r_hi) {
          const int blk_idx = tok_pos / block_size;
          if (blk_idx < max_blocks) {
            phys_blk = bt_row[blk_idx];
            blk_off = tok_pos % block_size;
          }
        }
        if (lane == 0) s_valid[buf][slot] = (phys_blk >= 0) ? 1 : 0;
        if (phys_blk >= 0) {
          const uint4* src = reinterpret_cast<const uint4*>(
              kv_cache + static_cast<int64_t>(phys_blk) * kv_s0 +
              static_cast<int64_t>(blk_off) * kv_s1);
  #pragma unroll
          for (int i = lane; i < kCombVec4; i += 32) {
            s_kv[buf][slot][i] = src[i];
          }
        }
      };

      load_wq_wave(aligned_lo + wave, 0, wave);
      __syncthreads();

      for (int k_base = aligned_lo, step = 0; k_base <= r_hi;
           k_base += kBKV, ++step) {
        const int buf = step & 1;
        if (k_base + kBKV <= r_hi) {
          load_wq_wave(k_base + kBKV + wave, buf ^ 1, wave);
        }
        if (w_q == wq && my_t < num_actual_tokens) {
  #pragma unroll
          for (int b = 0; b < kBKV; b += 2) {
            const int kv0 = k_base + b;
            const int kv1 = kv0 + 1;
            const bool v0 = s_valid[buf][b] && kv0 >= r_ws && kv0 <= r_hi;
            const bool v1 = s_valid[buf][b + 1] && kv1 >= r_ws && kv1 <= r_hi;
            mla_fdot2_pair_f16(
                reinterpret_cast<const uint32_t*>(s_kv[buf][b]), v0,
                reinterpret_cast<const uint32_t*>(s_kv[buf][b + 1]), v1, qn_v2,
                qr_v2, num_heads, h_base, lane, sm_scale, m_i, l_i, acc);
          }
        }
        __syncthreads();
      }
    }
  }

  if (my_t < total_tokens) {
    mla_finalize_f16(out, out_s0, out_s1, my_t, h_base, num_heads, lane,
                     attn_sink, m_i, l_i, acc);
  }
}

#endif  // __HIP__RDNA2__ || !__HIP_DEVICE_COMPILE__

}  // namespace hy4
}  // namespace rdna
}  // namespace vllm

torch::Tensor sparse_mla_fp16_rdna2(
    torch::Tensor q_nope, torch::Tensor q_pe, torch::Tensor kv_cache,
    torch::Tensor block_table, torch::Tensor query_start_loc,
    torch::Tensor seq_lens, c10::optional<torch::Tensor> topk_indices,
    torch::Tensor attn_sink, double sm_scale, int64_t sliding_window,
    int64_t num_actual_tokens) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  TORCH_CHECK(q_nope.dim() == 3 && q_nope.size(2) == 512);
  TORCH_CHECK(q_pe.dim() == 3 && q_pe.size(2) == 64);
  TORCH_CHECK(q_nope.size(0) == q_pe.size(0) && q_nope.size(1) == q_pe.size(1));
  TORCH_CHECK(kv_cache.dim() == 3 && kv_cache.size(2) == 576);
  TORCH_CHECK(q_nope.stride(2) == 1 && q_pe.stride(2) == 1 &&
              kv_cache.stride(2) == 1);
  TORCH_CHECK(block_table.scalar_type() == at::kInt &&
              query_start_loc.scalar_type() == at::kInt &&
              seq_lens.scalar_type() == at::kInt);

  const at::cuda::CUDAGuard device_guard(q_nope.device());
  const int total_tokens = static_cast<int>(q_nope.size(0));
  const int num_heads = static_cast<int>(q_nope.size(1));
  const int num_reqs = static_cast<int>(seq_lens.numel());
  const int block_size = static_cast<int>(kv_cache.size(1));
  const int max_blocks = static_cast<int>(block_table.size(1));

  auto out = torch::empty({total_tokens, num_heads, 512}, q_nope.options());
  if (total_tokens == 0) return out;
  if (num_actual_tokens == 0 || num_reqs == 0) {
    out.zero_();
    return out;
  }

  const bool is_swa = (sliding_window > 0);
  int topk_k = 0;
  int topk_s0 = 0;
  const int32_t* topk_ptr = nullptr;
  if (!is_swa) {
    TORCH_CHECK(topk_indices.has_value() && topk_indices->defined());
    TORCH_CHECK(topk_indices->scalar_type() == at::kInt &&
                topk_indices->dim() == 2 && topk_indices->stride(1) == 1);
    topk_ptr = topk_indices->data_ptr<int32_t>();
    topk_k = static_cast<int>(topk_indices->size(1));
    topk_s0 = static_cast<int>(topk_indices->stride(0));
  }

  auto sink_c = attn_sink.defined() && attn_sink.numel() > 0
                    ? attn_sink.to(torch::kFloat).contiguous()
                    : torch::Tensor();
  const float* sink_ptr = sink_c.defined() ? sink_c.data_ptr<float>() : nullptr;

  const int head_blocks = (num_heads + vllm::rdna::hy4::kHeadsPerCta - 1) /
                          vllm::rdna::hy4::kHeadsPerCta;
  const int n_tok = static_cast<int>(num_actual_tokens);

  int num_splits = 1;
  int split_kv_chunk = vllm::rdna::hy4::kSplitKvChunk;
  if (n_tok <= 64) {
    const int max_kv =
        is_swa
            ? (static_cast<int>(sliding_window) + vllm::rdna::hy4::kBlockKV - 1)
            : topk_k;
    const int max_cover =
        vllm::rdna::hy4::kMaxDecodeSplits * vllm::rdna::hy4::kSplitKvChunk;
    if (max_kv > max_cover) {
      split_kv_chunk = (max_kv + vllm::rdna::hy4::kMaxDecodeSplits - 1) /
                       vllm::rdna::hy4::kMaxDecodeSplits;
      split_kv_chunk = (split_kv_chunk + vllm::rdna::hy4::kBlockKV - 1) &
                       ~(vllm::rdna::hy4::kBlockKV - 1);
    }
    num_splits =
        std::min(vllm::rdna::hy4::kMaxDecodeSplits,
                 std::max(1, (max_kv + split_kv_chunk - 1) / split_kv_chunk));
  }

  auto stream = at::cuda::getCurrentCUDAStream();
  auto bt = block_table.contiguous();
  auto qsl = query_start_loc.contiguous();
  auto sl = seq_lens.contiguous();

  if (q_nope.scalar_type() == at::kHalf && num_splits == 1) {
    using vllm::rdna::hy4::sparse_mla_fp16_dsa_prefill_kernel;
    using vllm::rdna::hy4::sparse_mla_fp16_swa_prefill_kernel;
    if (is_swa && (num_heads % 4 == 0) && total_tokens >= 32) {
      dim3 sgrid((total_tokens + 3) / 4, num_heads / 4, 1);
      sparse_mla_fp16_swa_prefill_kernel<<<sgrid, 256, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(q_nope.data_ptr()),
          reinterpret_cast<const uint16_t*>(q_pe.data_ptr()),
          static_cast<int>(q_nope.stride(0)),
          static_cast<int>(q_nope.stride(1)), static_cast<int>(q_pe.stride(0)),
          static_cast<int>(q_pe.stride(1)),
          reinterpret_cast<const uint16_t*>(kv_cache.data_ptr()),
          kv_cache.stride(0), kv_cache.stride(1), block_size,
          bt.data_ptr<int32_t>(), static_cast<int>(bt.stride(0)), max_blocks,
          qsl.data_ptr<int32_t>(), sl.data_ptr<int32_t>(), sink_ptr,
          reinterpret_cast<uint16_t*>(out.data_ptr()),
          static_cast<int>(out.stride(0)), static_cast<int>(out.stride(1)),
          static_cast<float>(sm_scale), static_cast<int>(sliding_window), n_tok,
          num_reqs, num_heads, total_tokens);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return out;
    }
    if (!is_swa && (num_heads % 16 == 0)) {
      dim3 dgrid(total_tokens, num_heads / 16, 1);
      vllm::rdna::hy4::sparse_mla_fp16_dsa_prefill_kernel<8>
          <<<dgrid, 256, 0, stream>>>(
              reinterpret_cast<const uint16_t*>(q_nope.data_ptr()),
              reinterpret_cast<const uint16_t*>(q_pe.data_ptr()),
              static_cast<int>(q_nope.stride(0)),
              static_cast<int>(q_nope.stride(1)),
              static_cast<int>(q_pe.stride(0)),
              static_cast<int>(q_pe.stride(1)),
              reinterpret_cast<const uint16_t*>(kv_cache.data_ptr()),
              kv_cache.stride(0), kv_cache.stride(1), block_size,
              bt.data_ptr<int32_t>(), static_cast<int>(bt.stride(0)),
              max_blocks, qsl.data_ptr<int32_t>(), sl.data_ptr<int32_t>(),
              topk_ptr, topk_s0, topk_k, sink_ptr,
              reinterpret_cast<uint16_t*>(out.data_ptr()),
              static_cast<int>(out.stride(0)), static_cast<int>(out.stride(1)),
              static_cast<float>(sm_scale), n_tok, num_reqs, num_heads);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return out;
    }
    if (!is_swa && (num_heads % 8 == 0)) {
      dim3 dgrid(total_tokens, num_heads / 8, 1);
      vllm::rdna::hy4::sparse_mla_fp16_dsa_prefill_kernel<4>
          <<<dgrid, 128, 0, stream>>>(
              reinterpret_cast<const uint16_t*>(q_nope.data_ptr()),
              reinterpret_cast<const uint16_t*>(q_pe.data_ptr()),
              static_cast<int>(q_nope.stride(0)),
              static_cast<int>(q_nope.stride(1)),
              static_cast<int>(q_pe.stride(0)),
              static_cast<int>(q_pe.stride(1)),
              reinterpret_cast<const uint16_t*>(kv_cache.data_ptr()),
              kv_cache.stride(0), kv_cache.stride(1), block_size,
              bt.data_ptr<int32_t>(), static_cast<int>(bt.stride(0)),
              max_blocks, qsl.data_ptr<int32_t>(), sl.data_ptr<int32_t>(),
              topk_ptr, topk_s0, topk_k, sink_ptr,
              reinterpret_cast<uint16_t*>(out.data_ptr()),
              static_cast<int>(out.stride(0)), static_cast<int>(out.stride(1)),
              static_cast<float>(sm_scale), n_tok, num_reqs, num_heads);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return out;
    }
  }

  float* pml = nullptr;
  float* pacc = nullptr;
  if (num_splits > 1) {
    auto& ws = vllm::rdna::hy4::get_sparse_mla_workspace();
    const int64_t needed_slots = std::max<int64_t>(
        static_cast<int64_t>(total_tokens) * num_heads * num_splits,
        64LL * 16 * 16);
    ws.ensure(needed_slots, q_nope.device());
    pml = ws.partial_ml.data_ptr<float>();
    pacc = ws.partial_acc.data_ptr<float>();
  }

  dim3 grid(total_tokens, head_blocks, num_splits);

  auto launch = [&](auto scalar_tag, auto swa_tag, auto split_tag) {
    using ScalarT = decltype(scalar_tag);
    constexpr bool SWA = decltype(swa_tag)::value;
    constexpr bool SPL = decltype(split_tag)::value;
    vllm::rdna::hy4::sparse_mla_fp16_kernel<ScalarT, SWA, SPL>
        <<<grid, 32, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(q_nope.data_ptr()),
            reinterpret_cast<const uint16_t*>(q_pe.data_ptr()),
            static_cast<int>(q_nope.stride(0)),
            static_cast<int>(q_nope.stride(1)),
            static_cast<int>(q_pe.stride(0)), static_cast<int>(q_pe.stride(1)),
            reinterpret_cast<const uint16_t*>(kv_cache.data_ptr()),
            kv_cache.stride(0), kv_cache.stride(1), block_size,
            bt.data_ptr<int32_t>(), static_cast<int>(bt.stride(0)), max_blocks,
            qsl.data_ptr<int32_t>(), sl.data_ptr<int32_t>(), topk_ptr, topk_s0,
            topk_k, sink_ptr, reinterpret_cast<uint16_t*>(out.data_ptr()),
            static_cast<int>(out.stride(0)), static_cast<int>(out.stride(1)),
            pml, pacc, static_cast<float>(sm_scale),
            static_cast<int>(sliding_window), n_tok, num_reqs, num_heads,
            num_splits, split_kv_chunk);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if constexpr (SPL) {
      dim3 cgrid(total_tokens, num_heads);
      vllm::rdna::hy4::sparse_mla_combine_kernel<ScalarT>
          <<<cgrid, 32, 0, stream>>>(
              pml, pacc, sink_ptr, reinterpret_cast<uint16_t*>(out.data_ptr()),
              static_cast<int>(out.stride(0)), static_cast<int>(out.stride(1)),
              n_tok, num_heads, num_splits);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };

  auto dispatch_mode = [&](auto scalar_tag) {
    if (is_swa && num_splits > 1)
      launch(scalar_tag, std::true_type{}, std::true_type{});
    else if (is_swa && num_splits == 1)
      launch(scalar_tag, std::true_type{}, std::false_type{});
    else if (!is_swa && num_splits > 1)
      launch(scalar_tag, std::false_type{}, std::true_type{});
    else
      launch(scalar_tag, std::false_type{}, std::false_type{});
  };

  if (q_nope.scalar_type() == at::kHalf) {
    dispatch_mode(vllm::rdna::Fp16{});
  } else if (q_nope.scalar_type() == at::kBFloat16) {
    dispatch_mode(vllm::rdna::Bf16{});
  } else {
    TORCH_CHECK(false, "sparse_mla_fp16_rdna2: q_nope must be fp16/bf16");
  }
  return out;
#else
  TORCH_CHECK(false, "sparse_mla_fp16_rdna2 requires gfx1030");
#endif
}

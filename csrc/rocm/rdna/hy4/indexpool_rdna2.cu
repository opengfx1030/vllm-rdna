// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// HYV4-Flash IndexPool HIP kernels for RDNA2 (gfx1030) — zero Triton on hot
// path:
//   - indexpool_prepare_groups_rdna2:      committed carry + group gathering +
//   query metadata
//   - indexpool_write_tails_rdna2:         update tail ring buffers with
//   uncompressed trailing keys
//   - indexpool_quantize_query_rdna2:      RoPE + 128-pt in-register FWHT + FP8
//   query quant
//   - indexpool_pool_quantize_write_rdna2: gated pool softmax + RMSNorm + RoPE
//   + FWHT + FP8 cache write
//   - indexpool_expand_groups_rdna2:       column mask + topk + LDS bitonic
//   sort + group/tail expand
//
// Matches `vllm/models/hy_v4_flash/nvidia/indexpool_{ops,prepare}.py`.

#include <torch/all.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <climits>
#include <cmath>
#include <tuple>

#include "../common/convert.cuh"

#if defined(__HIPCC__) && defined(__gfx1030__)
  #define __HIP__RDNA2__
#endif

namespace vllm {
namespace rdna {
namespace hy4 {

#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)

constexpr int kIndexDim = 128;

// ── Shared Wave32 helpers: RoPE, 128-pt FWHT, FP8 power-of-two quant ───────

__device__ __forceinline__ float fwht32_warp(float v, int lane) {
  // Strides 1, 2, 4, 8, 16 within 32 lanes.
  #pragma unroll
  for (int s = 1; s < 32; s <<= 1) {
    const float partner = __shfl_xor(v, s);
    const bool is_right = (lane & s) != 0;
    v = is_right ? (partner - v) : (v + partner);
  }
  return v;
}

__device__ __forceinline__ float warp_max_abs(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor(v, off));
  }
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
  return v;
}

template <typename PosT>
__device__ __forceinline__ float compute_rope_freq(
    const PosT* __restrict__ pos, const float* __restrict__ inv_freq,
    int64_t idx, bool live, int lane, int64_t pos_plane, int64_t pos_stride,
    bool three, bool interleaved, int s0, int s1, int s2) {
  const float inv = inv_freq[lane];
  const float t = live ? static_cast<float>(pos[idx * pos_stride]) : 0.0f;
  float freq = t * inv;
  if (three) {
    const float h =
        live ? static_cast<float>(pos[pos_plane + idx * pos_stride]) : 0.0f;
    const float w =
        live ? static_cast<float>(pos[2 * pos_plane + idx * pos_stride]) : 0.0f;
    bool is_h = false;
    bool is_w = false;
    if (interleaved) {
      is_h = (lane % 3 == 1) && (lane < s1 * 3);
      is_w = (lane % 3 == 2) && (lane < s2 * 3);
    } else {
      is_h = (lane >= s0) && (lane < s0 + s1);
      is_w = (lane >= s0 + s1);
    }
    if (is_h) freq = h * inv;
    if (is_w) freq = w * inv;
  }
  return freq;
}

// Each of the 32 lanes holds 4 floats: a0 (0..31), a1 (32..63), even (64+2*j),
// odd (65+2*j). Applies RoPE to (even, odd), rounds to fp16/bf16 boundary,
// runs 128-pt FWHT across the wave, computes exact power-of-2 FP8 scale, and
// outputs 4 uint8 FP8 codes + scale.
template <typename RotT>
__device__ __forceinline__ void rotate_fwht_quantize_lane(
    float a0, float a1, float even, float odd, float freq, int lane,
    uint8_t& q0, uint8_t& q1, uint8_t& q2, uint8_t& q3, float& out_scale) {
  float s, c;
  __sincosf(freq, &s, &c);
  float r0 = RotT::round(even * c - odd * s);
  float r1 = RotT::round(odd * c + even * s);

  a0 = fwht32_warp(a0, lane);
  a1 = fwht32_warp(a1, lane);
  r0 = fwht32_warp(r0, lane);
  r1 = fwht32_warp(r1, lane);

  const float c0 = a0 + a1;
  const float c1 = a0 - a1;
  const float d0 = r0 + r1;
  const float d1 = r0 - r1;

  constexpr float kNorm = 0.08838834764831845f;  // 1 / sqrt(128)
  const float y0 = (c0 + d0) * kNorm;
  const float y1 = (c1 + d1) * kNorm;
  const float y2 = (c0 - d0) * kNorm;
  const float y3 = (c1 - d1) * kNorm;

  const float lane_max =
      fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
  const float amax = warp_max_abs(lane_max);
  const float ratio = fmaxf(amax, 1e-4f) / kFp8E4m3Max;
  const int exp2_scale = ceil_log2_exact(ratio);
  const float scale =
      u32_as_float(static_cast<uint32_t>(e8m0_from_exponent(exp2_scale)) << 23);
  const float inv_scale = 1.0f / scale;

  q0 = float_to_fp8_e4m3fn(
      fminf(fmaxf(y0 * inv_scale, -kFp8E4m3Max), kFp8E4m3Max));
  q1 = float_to_fp8_e4m3fn(
      fminf(fmaxf(y1 * inv_scale, -kFp8E4m3Max), kFp8E4m3Max));
  q2 = float_to_fp8_e4m3fn(
      fminf(fmaxf(y2 * inv_scale, -kFp8E4m3Max), kFp8E4m3Max));
  q3 = float_to_fp8_e4m3fn(
      fminf(fmaxf(y3 * inv_scale, -kFp8E4m3Max), kFp8E4m3Max));
  out_scale = scale;
}

// ── 1. prepare_groups & query_metadata & write_tails ─────────────────────────

__global__ void group_prefix_kernel(const int32_t* __restrict__ starts,
                                    const int32_t* __restrict__ lengths,
                                    int32_t* __restrict__ ends, int batch,
                                    int ratio) {
  int32_t running = 0;
  for (int r = 0; r < batch; ++r) {
    const int32_t s = starts[r];
    const int32_t e = starts[r + 1];
    const int32_t len = lengths[r];
    const int32_t ctx = len - (e - s);
    int32_t cnt = 0;
    if (e > s && ctx >= 0) {
      cnt = (len / ratio) - (max(ctx, 0) / ratio);
    }
    running += cnt;
    ends[r] = running;
  }
}

template <typename KeyT, typename PosT>
__global__ __launch_bounds__(128) void gather_groups_kernel(
    const uint16_t* __restrict__ keys,    // [tokens, 128]
    const PosT* __restrict__ positions,   // [tokens] or [3, tokens]
    const float* __restrict__ tail,       // [num_blocks, ring, 131]
    const int32_t* __restrict__ table,    // [batch, table_cols]
    const int32_t* __restrict__ starts,   // [batch + 1]
    const int32_t* __restrict__ lengths,  // [batch]
    const int32_t* __restrict__ ends,     // [batch]
    uint16_t* __restrict__ raw,           // [slots, R, 128]
    int64_t* __restrict__ xyz,            // [3, slots]
    int32_t* __restrict__ requests,       // [slots]
    int64_t* __restrict__ groups,         // [slots]
    uint8_t* __restrict__ group_live,     // [slots]
    int batch, int tokens, int slots, int ratio, int ring, int64_t key_s0,
    int64_t key_s1, int64_t pos_plane, int64_t pos_stride, bool three,
    int64_t tail_s0, int64_t tail_s1, int64_t table_s0) {
  const int slot = blockIdx.x;
  const int ch = threadIdx.x;  // 0..127
  if (slot >= slots || ch >= kIndexDim) return;

  int lo = 0;
  int hi = batch;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (slot < ends[mid]) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  const bool live = (lo < batch);
  const int req = min(lo, batch - 1);
  const int32_t start = starts[req];
  const int32_t end = starts[req + 1];
  const int32_t length = lengths[req];
  const int32_t context = max(length - (end - start), 0);
  const int32_t previous = (req > 0) ? ends[req - 1] : 0;
  const int64_t group = static_cast<int64_t>(context / ratio) + slot - previous;
  const int64_t first = group * ratio;
  const int64_t block =
      live ? static_cast<int64_t>(table[static_cast<int64_t>(req) * table_s0])
           : 0;

  for (int m = 0; m < ratio; ++m) {
    const int64_t member = first + m;
    const bool is_old = member < context;
    const int64_t source = static_cast<int64_t>(start) + member - context;
    uint16_t val_bits = 0;
    if (live) {
      if (is_old) {
        const float fval =
            tail[block * tail_s0 + (member % ring) * tail_s1 + ch];
        val_bits = KeyT::from_float(fval);
      } else if (source >= 0 && source < tokens) {
        val_bits = keys[source * key_s0 + ch * key_s1];
      }
    }
    raw[(static_cast<int64_t>(slot) * ratio + m) * kIndexDim + ch] = val_bits;
  }

  if (ch < 3) {
    int64_t coord = 0;
    if (live) {
      if (first < context) {
        coord = static_cast<int64_t>(
            tail[block * tail_s0 + (first % ring) * tail_s1 + kIndexDim + ch]);
      } else {
        const int64_t source_first =
            static_cast<int64_t>(start) + first - context;
        if (source_first >= 0 && source_first < tokens) {
          if (three) {
            coord = static_cast<int64_t>(
                positions[static_cast<int64_t>(ch) * pos_plane +
                          source_first * pos_stride]);
          } else {
            coord = static_cast<int64_t>(positions[source_first * pos_stride]);
          }
        }
      }
    }
    xyz[static_cast<int64_t>(ch) * slots + slot] = coord;
  }
  if (ch == 0) {
    requests[slot] = req;
    groups[slot] = group;
    group_live[slot] = live ? 1 : 0;
  }
}

__global__ void query_metadata_kernel(const int32_t* __restrict__ starts,
                                      const int32_t* __restrict__ lengths,
                                      int64_t* __restrict__ owner,
                                      int64_t* __restrict__ logical,
                                      int32_t* __restrict__ upper,
                                      uint8_t* __restrict__ live_out, int batch,
                                      int tokens, int ratio) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= tokens) return;

  int lo = 0;
  int hi = batch;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (t < starts[mid + 1]) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  const int req = min(lo, batch - 1);
  const int32_t start = starts[req];
  const int32_t end = starts[req + 1];
  const int32_t length = lengths[req];
  const int32_t context = length - (end - start);
  const bool live = (lo < batch) && (end > start) && (context >= 0);
  const int64_t log_pos =
      static_cast<int64_t>(max(context, 0)) + static_cast<int64_t>(t - start);

  owner[t] = req;
  logical[t] = log_pos;
  upper[t] = live ? static_cast<int32_t>(log_pos / ratio) : 0;
  live_out[t] = live ? 1 : 0;
}

template <typename KeyT, typename PosT>
__global__ __launch_bounds__(256) void write_tails_kernel(
    const uint16_t* __restrict__ keys, const PosT* __restrict__ positions,
    float* __restrict__ tail, const int32_t* __restrict__ table,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ lengths,
    int ring, int64_t key_s0, int64_t key_s1, int64_t pos_plane,
    int64_t pos_stride, bool three, int64_t tail_s0, int64_t tail_s1,
    int64_t table_s0) {
  const int req = blockIdx.x;
  const int offset = blockIdx.y;
  const int ch = threadIdx.x;  // 0..130 live
  if (ch >= 131) return;

  const int32_t start = starts[req];
  const int32_t end = starts[req + 1];
  const int32_t length = lengths[req];
  const int32_t context = length - (end - start);
  const int32_t token = length - ring + offset;
  if (end <= start || context < 0 || token < context) return;

  const int64_t source = static_cast<int64_t>(start) + token - context;
  const int64_t block =
      static_cast<int64_t>(table[static_cast<int64_t>(req) * table_s0]);
  float out_val = 0.0f;
  if (ch < kIndexDim) {
    out_val = KeyT::to_float(keys[source * key_s0 + ch * key_s1]);
  } else {
    const int axis = ch - kIndexDim;
    if (three) {
      out_val =
          static_cast<float>(positions[static_cast<int64_t>(axis) * pos_plane +
                                       source * pos_stride]);
    } else {
      out_val = static_cast<float>(positions[source * pos_stride]);
    }
  }
  tail[block * tail_s0 + (token % ring) * tail_s1 + ch] = out_val;
}

// ── 2. quantize_query (1 Wave32 per (token, head)) ───────────────────────────

template <typename T>
__device__ __forceinline__ float read_scalar(const void* ptr, int64_t idx) {
  if constexpr (std::is_same_v<T, float>) {
    return static_cast<const float*>(ptr)[idx];
  } else {
    return T::to_float(static_cast<const uint16_t*>(ptr)[idx]);
  }
}

template <typename QActT, typename HWT, typename PosT>
__global__ __launch_bounds__(32) void quantize_query_kernel(
    const uint16_t* __restrict__ query,  // [tokens, heads, 128]
    const void* __restrict__ head_weights, const PosT* __restrict__ positions,
    const float* __restrict__ inv_freq,  // [32]
    uint8_t* __restrict__ quant_out,     // [tokens, padded_heads, 128]
    float* __restrict__ weights_out,     // [tokens, padded_heads]
    int tokens, int64_t q_stride0, int64_t hw_stride0, int64_t pos_plane,
    int64_t pos_stride, int heads, int padded_heads, float weight_scale,
    bool three, bool interleaved, int s0, int s1, int s2) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x;
  if (t >= tokens || h >= padded_heads) return;

  const bool live = (h < heads);
  float a0 = 0.0f, a1 = 0.0f, even = 0.0f, odd = 0.0f;
  if (live) {
    const uint16_t* src =
        query + static_cast<int64_t>(t) * q_stride0 + h * kIndexDim;
    a0 = QActT::to_float(src[lane]);
    a1 = QActT::to_float(src[32 + lane]);
    even = QActT::to_float(src[64 + 2 * lane]);
    odd = QActT::to_float(src[65 + 2 * lane]);
  }
  const float freq =
      compute_rope_freq(positions, inv_freq, t, live, lane, pos_plane,
                        pos_stride, three, interleaved, s0, s1, s2);
  uint8_t q0, q1, q2, q3;
  float scale;
  rotate_fwht_quantize_lane<QActT>(a0, a1, even, odd, freq, lane, q0, q1, q2,
                                   q3, scale);

  const int64_t row = static_cast<int64_t>(t) * padded_heads + h;
  uint8_t* dst = quant_out + row * kIndexDim;
  dst[lane] = q0;
  dst[32 + lane] = q1;
  dst[64 + lane] = q2;
  dst[96 + lane] = q3;

  if (lane == 0) {
    float w = 0.0f;
    if (live) {
      w = read_scalar<HWT>(head_weights,
                           static_cast<int64_t>(t) * hw_stride0 + h) *
          weight_scale * scale;
    }
    weights_out[row] = w;
  }
}

// ── 3. pool_quantize_write (1 Wave32 per slot) ───────────────────────────────

template <typename NormT, typename PosT, int RATIO>
__global__ __launch_bounds__(32) void pool_quantize_write_kernel(
    const float* __restrict__ values,    // [slots, RATIO, 128]
    const float* __restrict__ gates,     // [slots, RATIO, 128]
    const float* __restrict__ ape,       // [RATIO, 128]
    const void* __restrict__ norm_w,     // [128]
    const PosT* __restrict__ positions,  // [slots] or [3, slots]
    const float* __restrict__ inv_freq,  // [32]
    uint8_t* __restrict__ cache,         // [blocks, PAGE, 132]
    int32_t* __restrict__ cache_words,
    const int32_t* __restrict__ table,   // [reqs, table_cols]
    const int32_t* __restrict__ owners,  // [slots]
    const int64_t* __restrict__ groups,  // [slots]
    const uint8_t* __restrict__ active,  // [slots]
    int slots, int64_t pos_plane, int64_t pos_stride, int64_t cache_block,
    int64_t table_s0, int table_cols, int page, float eps, bool mx_scales,
    bool three, bool interleaved, int s0, int s1, int s2) {
  const int slot = blockIdx.x;
  const int lane = threadIdx.x;
  if (slot >= slots) return;
  if (active[slot] == 0) return;

  const float* val_row =
      values + static_cast<int64_t>(slot) * RATIO * kIndexDim;
  const float* gate_row =
      gates + static_cast<int64_t>(slot) * RATIO * kIndexDim;

  auto pool_col = [&](int col) -> float {
    float peak = -INFINITY;
    float scores[RATIO];
  #pragma unroll
    for (int r = 0; r < RATIO; ++r) {
      const float s = gate_row[r * kIndexDim + col] + ape[r * kIndexDim + col];
      scores[r] = s;
      peak = fmaxf(peak, s);
    }
    float total = 0.0f;
    float exps[RATIO];
  #pragma unroll
    for (int r = 0; r < RATIO; ++r) {
      const float e = expf(scores[r] - peak);
      exps[r] = e;
      total += e;
    }
    float acc = 0.0f;
  #pragma unroll
    for (int r = 0; r < RATIO; ++r) {
      acc += val_row[r * kIndexDim + col] * (exps[r] / total);
    }
    return acc;
  };

  const int c0 = lane;
  const int c1 = 32 + lane;
  const int c2 = 64 + 2 * lane;
  const int c3 = 65 + 2 * lane;

  const float p0 = pool_col(c0);
  const float p1 = pool_col(c1);
  const float p2 = pool_col(c2);
  const float p3 = pool_col(c3);

  const float sq = warp_sum(p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3);
  const float rstd = rsqrtf(sq / 128.0f + eps);

  // Round to bf16 before FWHT matching _pool_quantize_write_kernel.
  const float a0 = Bf16::round(p0 * rstd * read_scalar<NormT>(norm_w, c0));
  const float a1 = Bf16::round(p1 * rstd * read_scalar<NormT>(norm_w, c1));
  const float even = Bf16::round(p2 * rstd * read_scalar<NormT>(norm_w, c2));
  const float odd = Bf16::round(p3 * rstd * read_scalar<NormT>(norm_w, c3));

  const float freq =
      compute_rope_freq(positions, inv_freq, slot, true, lane, pos_plane,
                        pos_stride, three, interleaved, s0, s1, s2);
  uint8_t q0, q1, q2, q3;
  float scale;
  rotate_fwht_quantize_lane<Bf16>(a0, a1, even, odd, freq, lane, q0, q1, q2, q3,
                                  scale);

  const int64_t group = groups[slot];
  const int64_t owner = static_cast<int64_t>(owners[slot]);
  const int64_t column =
      min(max(group / page, int64_t{0}), static_cast<int64_t>(table_cols - 1));
  const int64_t block = static_cast<int64_t>(table[owner * table_s0 + column]);
  const int64_t base = block * cache_block;
  const int64_t page_row = group % page;

  uint8_t* dst = cache + base + page_row * kIndexDim;
  dst[lane] = q0;
  dst[32 + lane] = q1;
  dst[64 + lane] = q2;
  dst[96 + lane] = q3;

  if (lane == 0) {
    uint32_t bits = float_as_u32(scale);
    if (mx_scales) {
      bits = (bits >> 23) * 0x01010101u;
    }
    cache_words[(base + static_cast<int64_t>(page) * kIndexDim) / 4 +
                page_row] = static_cast<int32_t>(bits);
  }
}

// ── 4. expand_groups: mask columns + LDS bitonic sort + expand & pad -1 ──────

__device__ __forceinline__ int64_t pack_logit_key(float v, int col) {
  uint32_t bits = float_as_u32(v);
  const uint32_t abs_bits = bits & 0x7FFFFFFFu;
  if (abs_bits > 0x7F800000u || bits == 0xFF800000u) {
    return LLONG_MIN;
  }
  if (abs_bits == 0u) {
    bits = 0u;  // canonicalize -0.0f to +0.0f
  }
  const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
  const int64_t hi =
      static_cast<int64_t>(static_cast<int32_t>(ordered ^ 0x80000000u));
  const uint64_t lo = static_cast<uint64_t>(0x7FFFFFFF - col);
  return static_cast<int64_t>((static_cast<uint64_t>(hi) << 31) | lo);
}

__global__ void mask_and_pack_keys_kernel(const float* __restrict__ logits,
                                          const int32_t* __restrict__ upper,
                                          int64_t* __restrict__ keys,
                                          int64_t stride0, int width) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  int64_t key = LLONG_MIN;
  if (col < upper[row]) {
    key =
        pack_logit_key(logits[static_cast<int64_t>(row) * stride0 + col], col);
  }
  keys[static_cast<int64_t>(row) * width + col] = key;
}

template <int COUNT_P2>
__global__ __launch_bounds__(COUNT_P2) void expand_groups_kernel(
    const int64_t* __restrict__ values,   // [rows, count]
    const int64_t* __restrict__ indices,  // [rows, count]
    const int64_t* __restrict__ logical,  // [rows]
    const uint8_t* __restrict__ active,   // [rows]
    int32_t* __restrict__ out,            // [rows, out_width]
    int count, int ratio, int out_width, int64_t out_s0) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ int s_idx[COUNT_P2];

  if (tid < count) {
    const int64_t v = values[static_cast<int64_t>(row) * count + tid];
    const int64_t idx = indices[static_cast<int64_t>(row) * count + tid];
    s_idx[tid] = (v != LLONG_MIN) ? static_cast<int>(idx) : INT_MAX;
  } else {
    s_idx[tid] = INT_MAX;
  }
  __syncthreads();

  // In-LDS bitonic sort ascending of candidate group indices.
  for (int k = 2; k <= COUNT_P2; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int ixj = tid ^ j;
      if (ixj > tid) {
        const int a = s_idx[tid];
        const int b = s_idx[ixj];
        const bool asc = ((tid & k) == 0);
        if ((asc && a > b) || (!asc && a < b)) {
          s_idx[tid] = b;
          s_idx[ixj] = a;
        }
      }
      __syncthreads();
    }
  }

  const int64_t pos = logical[row];
  const bool live = (pos >= 0) && (active[row] != 0);
  const int upper = live ? static_cast<int>(pos / ratio) : 0;
  const int g = s_idx[tid];
  const bool valid = live && (g != INT_MAX) && (g >= 0) && (g < upper);

  // Inclusive prefix sum over valid flags using shared tree.
  __shared__ int s_scan[COUNT_P2];
  s_scan[tid] = valid ? 1 : 0;
  __syncthreads();
  for (int off = 1; off < COUNT_P2; off <<= 1) {
    int add = (tid >= off) ? s_scan[tid - off] : 0;
    __syncthreads();
    s_scan[tid] += add;
    __syncthreads();
  }

  const int total_groups = s_scan[COUNT_P2 - 1];
  const int history = total_groups * ratio;
  int32_t* dst = out + static_cast<int64_t>(row) * out_s0;

  if (valid) {
    const int slot_pos = (s_scan[tid] - 1) * ratio;
    for (int m = 0; m < ratio; ++m) {
      if (slot_pos + m < out_width) {
        dst[slot_pos + m] = g * ratio + m;
      }
    }
  }

  // Uncommitted tail [upper * ratio, min((upper + 1) * ratio - 1, pos)].
  int tail_cnt = 0;
  if (live) {
    for (int m = 0; m < ratio; ++m) {
      const int64_t tok = static_cast<int64_t>(upper) * ratio + m;
      if (tok <= pos) {
        if (tid == 0 && history + tail_cnt < out_width) {
          dst[history + tail_cnt] = static_cast<int32_t>(tok);
        }
        ++tail_cnt;
      }
    }
  }

  const int filled = history + tail_cnt;
  for (int col = filled + tid; col < out_width; col += COUNT_P2) {
    dst[col] = -1;
  }
}

#endif  // __HIP__RDNA2__ || !__HIP_DEVICE_COMPILE__

}  // namespace hy4
}  // namespace rdna
}  // namespace vllm

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor>
indexpool_prepare_groups_rdna2(torch::Tensor keys, torch::Tensor positions,
                               torch::Tensor tail, torch::Tensor tail_table,
                               torch::Tensor query_start_loc,
                               torch::Tensor seq_lens,
                               int64_t num_actual_tokens, int64_t ratio) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  TORCH_CHECK(keys.dim() == 2 && keys.size(1) == 128);
  TORCH_CHECK(tail.dim() == 3 && tail.size(2) == 131);
  TORCH_CHECK(query_start_loc.scalar_type() == at::kInt);
  TORCH_CHECK(seq_lens.scalar_type() == at::kInt);
  TORCH_CHECK(tail_table.scalar_type() == at::kInt);

  const at::cuda::CUDAGuard device_guard(keys.device());
  const int batch = static_cast<int>(seq_lens.numel());
  const int tokens = static_cast<int>(num_actual_tokens);
  const int slots =
      (tokens + batch * static_cast<int>(ratio - 1)) / static_cast<int>(ratio);
  const auto opts = keys.options();

  auto prefix = torch::empty({batch}, opts.dtype(torch::kInt32));
  auto raw = torch::empty({slots, ratio, 128}, opts);
  auto coordinates = torch::empty({3, slots}, opts.dtype(torch::kInt64));
  auto requests = torch::empty({slots}, opts.dtype(torch::kInt32));
  auto groups = torch::empty({slots}, opts.dtype(torch::kInt64));
  auto group_live = torch::empty({slots}, opts.dtype(torch::kBool));
  auto owner = torch::empty({tokens}, opts.dtype(torch::kInt64));
  auto logical = torch::empty({tokens}, opts.dtype(torch::kInt64));
  auto upper = torch::empty({tokens}, opts.dtype(torch::kInt32));
  auto token_live = torch::empty({tokens}, opts.dtype(torch::kBool));

  auto stream = at::cuda::getCurrentCUDAStream();
  auto qsl = query_start_loc.contiguous();
  auto sl = seq_lens.contiguous();
  if (batch > 0) {
    vllm::rdna::hy4::group_prefix_kernel<<<1, 1, 0, stream>>>(
        qsl.data_ptr<int32_t>(), sl.data_ptr<int32_t>(),
        prefix.data_ptr<int32_t>(), batch, static_cast<int>(ratio));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  const bool three = (positions.dim() == 2);
  const int64_t pos_plane = three ? positions.stride(0) : 0;
  const int64_t pos_stride = positions.stride(-1);

  auto dispatch_gather_and_meta = [&](auto key_tag, auto pos_tag) {
    using KeyT = decltype(key_tag);
    using PosT = decltype(pos_tag);
    if (slots > 0) {
      vllm::rdna::hy4::gather_groups_kernel<KeyT, PosT>
          <<<slots, 128, 0, stream>>>(
              reinterpret_cast<const uint16_t*>(keys.data_ptr()),
              positions.data_ptr<PosT>(), tail.data_ptr<float>(),
              tail_table.data_ptr<int32_t>(), qsl.data_ptr<int32_t>(),
              sl.data_ptr<int32_t>(), prefix.data_ptr<int32_t>(),
              reinterpret_cast<uint16_t*>(raw.data_ptr()),
              coordinates.data_ptr<int64_t>(), requests.data_ptr<int32_t>(),
              groups.data_ptr<int64_t>(),
              reinterpret_cast<uint8_t*>(group_live.data_ptr<bool>()), batch,
              tokens, slots, static_cast<int>(ratio),
              static_cast<int>(tail.size(1)), keys.stride(0), keys.stride(1),
              pos_plane, pos_stride, three, tail.stride(0), tail.stride(1),
              tail_table.stride(0));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };

  if (keys.scalar_type() == at::kHalf && positions.scalar_type() == at::kLong) {
    dispatch_gather_and_meta(vllm::rdna::Fp16{}, int64_t{});
  } else if (keys.scalar_type() == at::kHalf &&
             positions.scalar_type() == at::kInt) {
    dispatch_gather_and_meta(vllm::rdna::Fp16{}, int32_t{});
  } else if (keys.scalar_type() == at::kBFloat16 &&
             positions.scalar_type() == at::kLong) {
    dispatch_gather_and_meta(vllm::rdna::Bf16{}, int64_t{});
  } else if (keys.scalar_type() == at::kBFloat16 &&
             positions.scalar_type() == at::kInt) {
    dispatch_gather_and_meta(vllm::rdna::Bf16{}, int32_t{});
  } else {
    TORCH_CHECK(false,
                "indexpool_prepare_groups_rdna2: unsupported key/pos dtypes");
  }

  if (tokens > 0) {
    const int blocks = (tokens + 255) / 256;
    vllm::rdna::hy4::query_metadata_kernel<<<blocks, 256, 0, stream>>>(
        qsl.data_ptr<int32_t>(), sl.data_ptr<int32_t>(),
        owner.data_ptr<int64_t>(), logical.data_ptr<int64_t>(),
        upper.data_ptr<int32_t>(),
        reinterpret_cast<uint8_t*>(token_live.data_ptr<bool>()), batch, tokens,
        static_cast<int>(ratio));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  torch::Tensor group_positions = three ? coordinates : coordinates[0];
  return std::make_tuple(raw, group_positions, requests, groups, group_live,
                         owner, logical, upper, token_live);
#else
  TORCH_CHECK(false, "indexpool_prepare_groups_rdna2 requires gfx1030");
#endif
}

void indexpool_write_tails_rdna2(torch::Tensor keys, torch::Tensor positions,
                                 torch::Tensor tail, torch::Tensor tail_table,
                                 torch::Tensor query_start_loc,
                                 torch::Tensor seq_lens) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const int batch = static_cast<int>(seq_lens.numel());
  if (batch == 0) return;
  const int ring = static_cast<int>(tail.size(1));
  const at::cuda::CUDAGuard device_guard(keys.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto qsl = query_start_loc.contiguous();
  auto sl = seq_lens.contiguous();
  const bool three = (positions.dim() == 2);
  const int64_t pos_plane = three ? positions.stride(0) : 0;
  const int64_t pos_stride = positions.stride(-1);
  dim3 grid(batch, ring);

  auto launch = [&](auto key_tag, auto pos_tag) {
    using KeyT = decltype(key_tag);
    using PosT = decltype(pos_tag);
    vllm::rdna::hy4::write_tails_kernel<KeyT, PosT><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(keys.data_ptr()),
        positions.data_ptr<PosT>(), tail.data_ptr<float>(),
        tail_table.data_ptr<int32_t>(), qsl.data_ptr<int32_t>(),
        sl.data_ptr<int32_t>(), ring, keys.stride(0), keys.stride(1), pos_plane,
        pos_stride, three, tail.stride(0), tail.stride(1),
        tail_table.stride(0));
  };

  if (keys.scalar_type() == at::kHalf && positions.scalar_type() == at::kLong) {
    launch(vllm::rdna::Fp16{}, int64_t{});
  } else if (keys.scalar_type() == at::kHalf &&
             positions.scalar_type() == at::kInt) {
    launch(vllm::rdna::Fp16{}, int32_t{});
  } else if (keys.scalar_type() == at::kBFloat16 &&
             positions.scalar_type() == at::kLong) {
    launch(vllm::rdna::Bf16{}, int64_t{});
  } else if (keys.scalar_type() == at::kBFloat16 &&
             positions.scalar_type() == at::kInt) {
    launch(vllm::rdna::Bf16{}, int32_t{});
  } else {
    TORCH_CHECK(false, "indexpool_write_tails_rdna2: unsupported dtypes");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  TORCH_CHECK(false, "indexpool_write_tails_rdna2 requires gfx1030");
#endif
}

std::tuple<torch::Tensor, torch::Tensor> indexpool_quantize_query_rdna2(
    torch::Tensor query, torch::Tensor head_weights, torch::Tensor positions,
    torch::Tensor inv_freq, int64_t padded_heads, bool three, bool interleaved,
    int64_t s0, int64_t s1, int64_t s2) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  TORCH_CHECK(query.dim() == 3 && query.size(2) == 128 &&
              query.stride(2) == 1 && query.stride(1) == 128);
  TORCH_CHECK(head_weights.dim() == 2 && head_weights.stride(1) == 1);
  TORCH_CHECK(inv_freq.scalar_type() == at::kFloat && inv_freq.numel() == 32);

  const at::cuda::CUDAGuard device_guard(query.device());
  const int tokens = static_cast<int>(query.size(0));
  const int heads = static_cast<int>(query.size(1));
  auto quant = torch::empty({tokens, padded_heads, 128},
                            query.options().dtype(torch::kUInt8));
  auto weights = torch::empty({tokens, padded_heads},
                              query.options().dtype(torch::kFloat));
  if (tokens == 0 || padded_heads == 0) return std::make_tuple(quant, weights);

  const float weight_scale =
      1.0f / std::sqrt(static_cast<float>(heads) * 128.0f);
  const int64_t pos_plane = three ? positions.stride(0) : 0;
  const int64_t pos_stride = positions.stride(-1);
  dim3 grid(static_cast<unsigned>(padded_heads), static_cast<unsigned>(tokens));
  auto stream = at::cuda::getCurrentCUDAStream();

  auto launch = [&](auto q_tag, auto hw_tag, auto pos_tag) {
    using QActT = decltype(q_tag);
    using HWT = decltype(hw_tag);
    using PosT = decltype(pos_tag);
    vllm::rdna::hy4::quantize_query_kernel<QActT, HWT, PosT>
        <<<grid, 32, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(query.data_ptr()),
            head_weights.data_ptr(), positions.data_ptr<PosT>(),
            inv_freq.data_ptr<float>(), quant.data_ptr<uint8_t>(),
            weights.data_ptr<float>(), tokens, query.stride(0),
            head_weights.stride(0), pos_plane, pos_stride, heads,
            static_cast<int>(padded_heads), weight_scale, three, interleaved,
            static_cast<int>(s0), static_cast<int>(s1), static_cast<int>(s2));
  };

  const bool q_fp16 = query.scalar_type() == at::kHalf;
  const bool q_bf16 = query.scalar_type() == at::kBFloat16;
  const bool p_i64 = positions.scalar_type() == at::kLong;
  const bool p_i32 = positions.scalar_type() == at::kInt;
  TORCH_CHECK(q_fp16 || q_bf16, "query must be fp16 or bf16");
  TORCH_CHECK(p_i64 || p_i32, "positions must be int64 or int32");

  auto dispatch_hw = [&](auto q_tag, auto p_tag) {
    if (head_weights.scalar_type() == at::kFloat) {
      launch(q_tag, float{}, p_tag);
    } else if (head_weights.scalar_type() == at::kHalf) {
      launch(q_tag, vllm::rdna::Fp16{}, p_tag);
    } else if (head_weights.scalar_type() == at::kBFloat16) {
      launch(q_tag, vllm::rdna::Bf16{}, p_tag);
    } else {
      TORCH_CHECK(false, "head_weights must be fp32/fp16/bf16");
    }
  };
  if (q_fp16 && p_i64)
    dispatch_hw(vllm::rdna::Fp16{}, int64_t{});
  else if (q_fp16 && p_i32)
    dispatch_hw(vllm::rdna::Fp16{}, int32_t{});
  else if (q_bf16 && p_i64)
    dispatch_hw(vllm::rdna::Bf16{}, int64_t{});
  else
    dispatch_hw(vllm::rdna::Bf16{}, int32_t{});

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(quant, weights);
#else
  TORCH_CHECK(false, "indexpool_quantize_query_rdna2 requires gfx1030");
#endif
}

void indexpool_pool_quantize_write_rdna2(
    torch::Tensor values, torch::Tensor gates, torch::Tensor ape,
    torch::Tensor norm_w, double eps, torch::Tensor group_positions,
    torch::Tensor inv_freq, torch::Tensor cache, torch::Tensor table,
    torch::Tensor owners, torch::Tensor groups, torch::Tensor active,
    bool mx_scales, bool three, bool interleaved, int64_t s0, int64_t s1,
    int64_t s2) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const int slots = static_cast<int>(values.size(0));
  if (slots == 0) return;
  const int ratio = static_cast<int>(values.size(1));
  TORCH_CHECK(values.size(2) == 128 && values.is_contiguous() &&
              gates.is_contiguous() && values.scalar_type() == at::kFloat &&
              gates.scalar_type() == at::kFloat);
  TORCH_CHECK(cache.scalar_type() == at::kByte && cache.stride(0) % 4 == 0);
  TORCH_CHECK(ratio == 2 || ratio == 4 || ratio == 8 || ratio == 16);

  const at::cuda::CUDAGuard device_guard(values.device());
  auto ape_c = ape.contiguous();
  auto nw_c = norm_w.contiguous();
  const int page = static_cast<int>(cache.size(1));
  const int64_t pos_plane = three ? group_positions.stride(0) : 0;
  const int64_t pos_stride = group_positions.stride(-1);
  auto stream = at::cuda::getCurrentCUDAStream();

  auto launch = [&](auto nw_tag, auto pos_tag, auto ratio_tag) {
    using NormT = decltype(nw_tag);
    using PosT = decltype(pos_tag);
    constexpr int R = decltype(ratio_tag)::value;
    vllm::rdna::hy4::pool_quantize_write_kernel<NormT, PosT, R>
        <<<slots, 32, 0, stream>>>(
            values.data_ptr<float>(), gates.data_ptr<float>(),
            ape_c.data_ptr<float>(), nw_c.data_ptr(),
            group_positions.data_ptr<PosT>(), inv_freq.data_ptr<float>(),
            cache.data_ptr<uint8_t>(),
            reinterpret_cast<int32_t*>(cache.data_ptr<uint8_t>()),
            table.data_ptr<int32_t>(), owners.data_ptr<int32_t>(),
            groups.data_ptr<int64_t>(),
            reinterpret_cast<const uint8_t*>(active.data_ptr<bool>()), slots,
            pos_plane, pos_stride, cache.stride(0), table.stride(0),
            static_cast<int>(table.size(1)), page, static_cast<float>(eps),
            mx_scales, three, interleaved, static_cast<int>(s0),
            static_cast<int>(s1), static_cast<int>(s2));
  };

  auto dispatch_ratio = [&](auto nw_tag, auto pos_tag) {
    switch (ratio) {
      case 2:
        launch(nw_tag, pos_tag, std::integral_constant<int, 2>{});
        break;
      case 4:
        launch(nw_tag, pos_tag, std::integral_constant<int, 4>{});
        break;
      case 8:
        launch(nw_tag, pos_tag, std::integral_constant<int, 8>{});
        break;
      case 16:
        launch(nw_tag, pos_tag, std::integral_constant<int, 16>{});
        break;
    }
  };
  auto dispatch_pos = [&](auto nw_tag) {
    if (group_positions.scalar_type() == at::kLong) {
      dispatch_ratio(nw_tag, int64_t{});
    } else if (group_positions.scalar_type() == at::kInt) {
      dispatch_ratio(nw_tag, int32_t{});
    } else {
      TORCH_CHECK(false, "group_positions must be int64/int32");
    }
  };
  if (nw_c.scalar_type() == at::kFloat) {
    dispatch_pos(float{});
  } else if (nw_c.scalar_type() == at::kHalf) {
    dispatch_pos(vllm::rdna::Fp16{});
  } else if (nw_c.scalar_type() == at::kBFloat16) {
    dispatch_pos(vllm::rdna::Bf16{});
  } else {
    TORCH_CHECK(false, "norm_w must be fp32/fp16/bf16");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  TORCH_CHECK(false, "indexpool_pool_quantize_write_rdna2 requires gfx1030");
#endif
}

void indexpool_expand_groups_rdna2(torch::Tensor logits, torch::Tensor upper,
                                   int64_t budget, torch::Tensor logical,
                                   torch::Tensor active, int64_t ratio,
                                   torch::Tensor out) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const int rows = static_cast<int>(logits.size(0));
  const int width = static_cast<int>(logits.size(1));
  const int out_width = static_cast<int>(out.size(1));
  if (rows == 0) return;

  const at::cuda::CUDAGuard device_guard(logits.device());
  auto stream = at::cuda::getCurrentCUDAStream();

  auto keys = torch::empty({rows, width}, logits.options().dtype(torch::kLong));
  dim3 mask_grid((width + 255) / 256, rows);
  vllm::rdna::hy4::mask_and_pack_keys_kernel<<<mask_grid, 256, 0, stream>>>(
      logits.data_ptr<float>(), upper.data_ptr<int32_t>(),
      keys.data_ptr<int64_t>(), logits.stride(0), width);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  const int count = std::min<int>(static_cast<int>(budget), width);
  TORCH_CHECK(count <= 1024, "indexpool_expand_groups_rdna2: count <= 1024");
  auto topk_res = keys.topk(count, -1, /*largest=*/true, /*sorted=*/false);
  torch::Tensor values = std::get<0>(topk_res).contiguous();
  torch::Tensor indices = std::get<1>(topk_res).contiguous();

  auto exp_launch = [&](auto p2_tag) {
    constexpr int P2 = decltype(p2_tag)::value;
    vllm::rdna::hy4::expand_groups_kernel<P2><<<rows, P2, 0, stream>>>(
        values.data_ptr<int64_t>(), indices.data_ptr<int64_t>(),
        logical.data_ptr<int64_t>(),
        reinterpret_cast<const uint8_t*>(active.data_ptr<bool>()),
        out.data_ptr<int32_t>(), count, static_cast<int>(ratio), out_width,
        out.stride(0));
  };

  if (count <= 32)
    exp_launch(std::integral_constant<int, 32>{});
  else if (count <= 64)
    exp_launch(std::integral_constant<int, 64>{});
  else if (count <= 128)
    exp_launch(std::integral_constant<int, 128>{});
  else if (count <= 256)
    exp_launch(std::integral_constant<int, 256>{});
  else if (count <= 512)
    exp_launch(std::integral_constant<int, 512>{});
  else
    exp_launch(std::integral_constant<int, 1024>{});

  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  TORCH_CHECK(false, "indexpool_expand_groups_rdna2 requires gfx1030");
#endif
}

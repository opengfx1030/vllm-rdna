// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// FITQ (Fewest-Instruction Trellis Quantization) RDNA2 (gfx1030) kernels.
// Normative specification & constants: Morrowmake FITQ v1
// (github.com/Morrowmake/fitq).
//
// Design:
//   * Zero-LDS coalesced 16-lane cooperative 16x16 tile decoder for all seven
//     FITQ codes (t2, t2p5, t3, t3p5, t4, t5, t6). Every stream word is loaded
//     once and shared across the half-wave via Wave32 __shfl.
//   * Direct native RDNA2 v_dot4_i32_i8 (sdot4) inner loop: t3p5/t4 map
//   natively
//     to [0..57] int8; t2/t2p5/t3/t5/t6 XOR 0x80808080u to signed int8
//     [-128..127], with exact centre shift kShiftC * sum_k(x_i8) folded into
//     the epilogue.
//   * 5-stage EP-aware MoE pipeline reusing HI2 cta_info / moe_align_block_size
//     conventions: transform_i8 -> gemm/prefill_a8 (w13) -> swiglu_transform_i8
//     -> gemm/prefill_a8 (w2) -> unrot_reduce, plus load-time plain8
//     unrotation.
//
// Device code is active when compiling for gfx1030 (__HIP__RDNA2__); empty
// stubs with identical signatures keep other ROCm arch passes buildable.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#if defined(__HIPCC__) && defined(__gfx1030__)
  #define __HIP__RDNA2__
#endif

namespace vllm {
namespace fitq {

enum FitqCodeId {
  kCodeT2 = 0,
  kCodeT2P5 = 1,
  kCodeT3 = 2,
  kCodeT3P5 = 3,
  kCodeT4 = 4,
  kCodeT5 = 5,
  kCodeT6 = 6,
};

#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)

constexpr int kWave = 32;
constexpr int kDecodeThreads = 64;  // 2 Wave32 = 4 row-tiles = 64 rows/CTA
constexpr int kDecodeSplitK = 4;    // 4 half-waves across K per 16-row N-tile
constexpr int kPrefillBM = 32;
constexpr int kPrefillBN = 128;       // 8 row-tiles of 16 (4 Wave32s)
constexpr int kPrefillBK = 128;       // 8 K-tiles of 16
constexpr int kPrefillThreads = 128;  // 4 Wave32
constexpr int kXformThreads = 256;
constexpr int kXformWaves = kXformThreads / kWave;
constexpr int kMaxBlockF = 4096;

  #define FITQ_LAUNCH(...)             \
    do {                               \
      hipLaunchKernelGGL(__VA_ARGS__); \
      C10_CUDA_KERNEL_LAUNCH_CHECK();  \
    } while (0)

typedef _Float16 v2h __attribute__((ext_vector_type(2)));

__device__ __forceinline__ v2h as_v2h(uint32_t u) {
  union {
    uint32_t u;
    v2h h;
  } cvt;
  cvt.u = u;
  return cvt.h;
}

__device__ __forceinline__ int32_t sdot4_acc(uint32_t a, uint32_t b,
                                             int32_t c) {
  return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), c,
                                false);
}

__device__ __forceinline__ uint32_t pack_i8x4_from_f(float r0, float r1,
                                                     float r2, float r3,
                                                     float inv,
                                                     int32_t& sum_acc) {
  const int32_t q0 = max(-127, min(127, __float2int_rn(r0 * inv)));
  const int32_t q1 = max(-127, min(127, __float2int_rn(r1 * inv)));
  const int32_t q2 = max(-127, min(127, __float2int_rn(r2 * inv)));
  const int32_t q3 = max(-127, min(127, __float2int_rn(r3 * inv)));
  sum_acc += q0 + q1 + q2 + q3;
  return (static_cast<uint32_t>(q0 & 0xFF)) |
         (static_cast<uint32_t>(q1 & 0xFF) << 8) |
         (static_cast<uint32_t>(q2 & 0xFF) << 16) |
         (static_cast<uint32_t>(q3 & 0xFF) << 24);
}

__device__ __forceinline__ void store_h4(float a0, float a1, float a2, float a3,
                                         __half* dst) {
  uint2 packed;
  packed.x = __builtin_bit_cast(
      uint32_t, __halves2half2(__float2half_rn(a0), __float2half_rn(a1)));
  packed.y = __builtin_bit_cast(
      uint32_t, __halves2half2(__float2half_rn(a2), __float2half_rn(a3)));
  *reinterpret_cast<uint2*>(dst) = packed;
}

__device__ __forceinline__ float apply_sign_bit(float v, uint32_t sbit) {
  return __uint_as_float(__float_as_uint(v) ^ (sbit << 31));
}

__device__ __forceinline__ uint32_t get_sign_bit(const uint32_t* words,
                                                 int idx) {
  return (words[idx >> 5] >> (idx & 31)) & 1u;
}

// Wave32 zero-LDS 1D Sylvester FWHT-128 (4 consecutive elements per lane).
__device__ __forceinline__ void fwht128_wave32_regs(float v0, float v1,
                                                    float v2, float v3,
                                                    const int lane, float& r0,
                                                    float& r1, float& r2,
                                                    float& r3) {
  const float a0 = v0 + v1, a1 = v0 - v1;
  const float a2 = v2 + v3, a3 = v2 - v3;
  float b0 = a0 + a2, b1 = a1 + a3;
  float b2 = a0 - a2, b3 = a1 - a3;

  #pragma unroll
  for (int bit = 1; bit < kWave; bit <<= 1) {
    const float sgn = (lane & bit) ? -1.0f : 1.0f;
    b0 = sgn * b0 + __shfl_xor(b0, bit, kWave);
    b1 = sgn * b1 + __shfl_xor(b1, bit, kWave);
    b2 = sgn * b2 + __shfl_xor(b2, bit, kWave);
    b3 = sgn * b3 + __shfl_xor(b3, bit, kWave);
  }

  constexpr float inv_sqrt128 = 0.08838834764831844f;
  r0 = b0 * inv_sqrt128;
  r1 = b1 * inv_sqrt128;
  r2 = b2 * inv_sqrt128;
  r3 = b3 * inv_sqrt128;
}

// General unscaled Sylvester butterfly in LDS for any power-of-2 b <= 4096.
__device__ __forceinline__ void block_fwht_lds(float* s_buf, int b, int tid,
                                               int nthreads) {
  __syncthreads();
  for (int h = 1; h < b; h <<= 1) {
    const int mask = h - 1;
    for (int idx = tid; idx < (b >> 1); idx += nthreads) {
      const int p = ((idx & ~mask) << 1) | (idx & mask);
      const float a = s_buf[p];
      const float c = s_buf[p + h];
      s_buf[p] = a + c;
      s_buf[p + h] = a - c;
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 1. FITQ Normative Code Metadata & Zero-LDS 16x16 Tile Decoder
// ---------------------------------------------------------------------------
template <int CODE_ID>
struct FitqCodeMeta;

template <>
struct FitqCodeMeta<kCodeT2> {
  static constexpr int W = 16, Wc = 16, Wf = 0, kSc = 8, L = 32, fBits = 0;
  static constexpr bool isSplit = false, isQ2 = false, xor80 = true;
  static constexpr uint32_t sc = 0u, delta = 0u;
  static constexpr float shiftC = (32768.0f - 32347.0f) / 256.0f;
};
template <>
struct FitqCodeMeta<kCodeT2P5> {
  static constexpr int W = 20, Wc = 20, Wf = 0, kSc = 10, L = 32, fBits = 0;
  static constexpr bool isSplit = false, isQ2 = false, xor80 = true;
  static constexpr uint32_t sc = 0u, delta = 0u;
  static constexpr float shiftC = (32768.0f - 32347.0f) / 256.0f;
};
template <>
struct FitqCodeMeta<kCodeT3> {
  static constexpr int W = 24, Wc = 24, Wf = 0, kSc = 12, L = 32, fBits = 0;
  static constexpr bool isSplit = false, isQ2 = false, xor80 = true;
  static constexpr uint32_t sc = 0u, delta = 0u;
  static constexpr float shiftC = (32768.0f - 32347.0f) / 256.0f;
};
template <>
struct FitqCodeMeta<kCodeT3P5> {
  static constexpr int W = 28, Wc = 12, Wf = 16, kSc = 6, L = 24, fBits = 2;
  static constexpr bool isSplit = true, isQ2 = true, xor80 = false;
  static constexpr uint32_t sc = 1u, delta = 4u;
  static constexpr float shiftC = -5376.0f / 256.0f;
};
template <>
struct FitqCodeMeta<kCodeT4> {
  static constexpr int W = 32, Wc = 16, Wf = 16, kSc = 8, L = 32, fBits = 2;
  static constexpr bool isSplit = true, isQ2 = false, xor80 = false;
  static constexpr uint32_t sc = 1u, delta = 4u;
  static constexpr float shiftC = -7296.0f / 256.0f;
};
template <>
struct FitqCodeMeta<kCodeT5> {
  static constexpr int W = 40, Wc = 16, Wf = 24, kSc = 8, L = 32, fBits = 3;
  static constexpr bool isSplit = true, isQ2 = false, xor80 = true;
  static constexpr uint32_t sc = 4u, delta = 7u;
  static constexpr float shiftC = (32768.0f - 29312.0f) / 256.0f;
};
template <>
struct FitqCodeMeta<kCodeT6> {
  static constexpr int W = 48, Wc = 16, Wf = 32, kSc = 8, L = 32, fBits = 4;
  static constexpr bool isSplit = true, isQ2 = false, xor80 = true;
  static constexpr uint32_t sc = 4u, delta = 3u;
  static constexpr float shiftC = (32768.0f - 28800.0f) / 256.0f;
};

__device__ __forceinline__ uint32_t word_syav_phase(uint32_t x, int phase) {
  static constexpr uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u,
                                    0xEF93FDEDu};
  const uint32_t r1 = x * K[phase & 3];
  return (r1 & 0x87878787u) * 0x11u + r1;
}

template <bool IS_Q2>
__device__ __forceinline__ uint32_t fitq_coarse_phase(uint32_t x, int phase) {
  static constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du,
                                     0xED744423u};
  static constexpr uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u,
                                     0x6764AA37u};
  const uint32_t A = x * K0[phase & 3];
  uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
  if constexpr (!IS_Q2) {
    const uint32_t B = x * K1[phase & 3];
    c += (B & 0x0F0F0F0Fu);
  }
  return c;
}

// Precomputed per-lane decode plan (loop-invariant in r and half_base):
//   * Fast 1-shfl path (t2, t4, t5, t6: Wc=16, kSc=8, L=32): only wc[prev]
//     needs __shfl; p=0..2 extract via v_alignbit_b32 and p=3 uses wc0.
//   * General path (t2p5, t3, t3p5): 3 consecutive words j0..j0+2 fetched once
//     and selected with v_alignbit_b32 with zero % Bc inside the K-loop.
struct FitqLanePlan {
  int prev_lane;
  int j_idx[3];
  int lane_idx[3];
  uint8_t hi_sel[4];
  uint8_t lo_sel[4];
  uint8_t rshift[4];
};

template <int CODE_ID>
__device__ __forceinline__ FitqLanePlan make_lane_plan(int r, int half_base) {
  using M = FitqCodeMeta<CODE_ID>;
  FitqLanePlan plan{};
  if constexpr (M::Wc == 16 && M::kSc == 8 && M::L == 32) {
    plan.prev_lane = half_base | ((r + 15) & 15);
  } else {
    constexpr int Bc = 32 * M::Wc;
    const int j0 = (((4 * r + 1) * M::kSc + Bc - M::L) % Bc) >> 5;
  #pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int jk = (j0 + k >= M::Wc) ? (j0 + k - M::Wc) : (j0 + k);
      plan.j_idx[k] = jk;
      plan.lane_idx[k] = half_base | (jk & 15);
    }
  #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int t = 4 * r + p;
      const int s0 = ((t + 1) * M::kSc + Bc - M::L) % Bc;
      const int jp = s0 >> 5;
      const int off = s0 & 31;
      const int diff = (jp >= j0) ? (jp - j0) : (jp + M::Wc - j0);
      plan.hi_sel[p] = static_cast<uint8_t>(diff);
      plan.lo_sel[p] = static_cast<uint8_t>((off == 0) ? diff : (diff + 1));
      plan.rshift[p] = static_cast<uint8_t>((off == 0) ? 0 : (32 - off));
    }
  }
  return plan;
}

__device__ __forceinline__ uint32_t shfl_wf5(uint32_t wf0, uint32_t wf1,
                                             int half_base, int idx) {
  const uint32_t a = __shfl(wf0, half_base | (idx & 15), kWave);
  const uint32_t b = __shfl(wf1, half_base | (idx & 15), kWave);
  return (idx < 16) ? a : b;
}

// Cooperative 16-lane decode of one 16x16 FITQ tile using a precomputed plan.
// r = lane & 15 selects row r of the 16x16 tile; half_base = lane & 16.
// Outputs q[0..3] = 16 bytes (uint8 if RAW_U8=true, else sdot4-ready int8).
template <int CODE_ID, bool RAW_U8>
__device__ __forceinline__ void decode_fitq_tile_row_planned(
    const uint32_t* __restrict__ tile_ptr, int r, int half_base,
    const FitqLanePlan& plan, uint32_t& q0, uint32_t& q1, uint32_t& q2,
    uint32_t& q3) {
  using M = FitqCodeMeta<CODE_ID>;
  const uint32_t wc0 = (r < M::Wc) ? tile_ptr[r] : 0u;
  uint32_t wc1 = 0u;
  if constexpr (M::Wc > 16) {
    if (r < (M::Wc - 16)) wc1 = tile_ptr[16 + r];
  }

  uint32_t wf_r = 0u, wf_a = 0u, wf_b = 0u, wf_c = 0u;
  if constexpr (M::fBits == 2) {
    wf_r = tile_ptr[M::Wc + r];
  } else if constexpr (M::fBits == 3) {
    const uint32_t wf0 = tile_ptr[16 + r];
    const uint32_t wf1 = (r < 8) ? tile_ptr[32 + r] : 0u;
    const int g3 = 3 * (r >> 1);
    wf_a = shfl_wf5(wf0, wf1, half_base, g3 + 0);
    wf_b = shfl_wf5(wf0, wf1, half_base, g3 + 1);
    wf_c = shfl_wf5(wf0, wf1, half_base, g3 + 2);
  } else if constexpr (M::fBits == 4) {
    const uint2 u = *reinterpret_cast<const uint2*>(tile_ptr + M::Wc + 2 * r);
    wf_a = u.x;
    wf_b = u.y;
  }

  uint32_t raw_arr[4];
  if constexpr (M::Wc == 16 && M::kSc == 8 && M::L == 32) {
    const uint32_t wc_prev = __shfl(wc0, plan.prev_lane, kWave);
    raw_arr[0] = __builtin_amdgcn_alignbit(wc_prev, wc0, 24);
    raw_arr[1] = __builtin_amdgcn_alignbit(wc_prev, wc0, 16);
    raw_arr[2] = __builtin_amdgcn_alignbit(wc_prev, wc0, 8);
    raw_arr[3] = wc0;
  } else {
    uint32_t w0, w1, w2;
    if constexpr (M::Wc <= 16) {
      w0 = __shfl(wc0, plan.lane_idx[0], kWave);
      w1 = __shfl(wc0, plan.lane_idx[1], kWave);
      w2 = __shfl(wc0, plan.lane_idx[2], kWave);
    } else {
      const uint32_t a0 = __shfl(wc0, plan.lane_idx[0], kWave);
      const uint32_t b0 = __shfl(wc1, plan.lane_idx[0], kWave);
      w0 = (plan.j_idx[0] < 16) ? a0 : b0;
      const uint32_t a1 = __shfl(wc0, plan.lane_idx[1], kWave);
      const uint32_t b1 = __shfl(wc1, plan.lane_idx[1], kWave);
      w1 = (plan.j_idx[1] < 16) ? a1 : b1;
      const uint32_t a2 = __shfl(wc0, plan.lane_idx[2], kWave);
      const uint32_t b2 = __shfl(wc1, plan.lane_idx[2], kWave);
      w2 = (plan.j_idx[2] < 16) ? a2 : b2;
    }
  #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint8_t hs = plan.hi_sel[p];
      const uint8_t ls = plan.lo_sel[p];
      const uint32_t wh = (hs == 0) ? w0 : ((hs == 1) ? w1 : w2);
      const uint32_t wl = (ls == 0) ? w0 : ((ls == 1) ? w1 : w2);
      raw_arr[p] = __builtin_amdgcn_alignbit(wh, wl, plan.rshift[p]);
    }
  }

  uint32_t out[4];
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t raw32 = raw_arr[p];
    const uint32_t state = (M::L == 24) ? (raw32 >> 8) : raw32;

    uint32_t res;
    if constexpr (!M::isSplit) {
      res = word_syav_phase(state, p);
    } else {
      const uint32_t c = fitq_coarse_phase<M::isQ2>(state, p);
      uint32_t f = 0u;
      if constexpr (M::fBits == 2) {
        f = (wf_r >> (2 * p)) & 0x03030303u;
      } else if constexpr (M::fBits == 3) {
        const int s = ((r & 1) << 2) | p;
        switch (s) {
          case 0:
            f = wf_a & 0x07070707u;
            break;
          case 1:
            f = (wf_a >> 3) & 0x07070707u;
            break;
          case 2:
            f = wf_b & 0x07070707u;
            break;
          case 3:
            f = (wf_b >> 3) & 0x07070707u;
            break;
          case 4:
            f = wf_c & 0x07070707u;
            break;
          case 5:
            f = (wf_c >> 3) & 0x07070707u;
            break;
          case 6:
            f = ((wf_a >> 6) & 0x03030303u) | ((wf_b >> 4) & 0x04040404u);
            break;
          default:
            f = ((wf_b >> 7) & 0x01010101u) | ((wf_c >> 5) & 0x06060606u);
            break;
        }
      } else if constexpr (M::fBits == 4) {
        const uint32_t wsrc = (p < 2) ? wf_a : wf_b;
        f = (p & 1) ? ((wsrc >> 4) & 0x0F0F0F0Fu) : (wsrc & 0x0F0F0F0Fu);
      }
      res = M::sc * c + M::delta * f;
    }

    if constexpr (!RAW_U8 && M::xor80) {
      res ^= 0x80808080u;
    }
    out[p] = res;
  }
  q0 = out[0];
  q1 = out[1];
  q2 = out[2];
  q3 = out[3];
}

template <int CODE_ID>
__global__ void __launch_bounds__(64)
    fitq_decode_tiles_kernel(const uint32_t* __restrict__ streams,
                             uint8_t* __restrict__ out_u8,
                             const int64_t num_tiles) {
  const int half_id = threadIdx.x >> 4;
  const int r = threadIdx.x & 15;
  const int half_base = threadIdx.x & 16;
  const int64_t tile = static_cast<int64_t>(blockIdx.x) * 4 + half_id;
  if (tile >= num_tiles) return;

  constexpr int W = FitqCodeMeta<CODE_ID>::W;
  const FitqLanePlan plan = make_lane_plan<CODE_ID>(r, half_base);
  uint32_t q0, q1, q2, q3;
  decode_fitq_tile_row_planned<CODE_ID, true>(streams + tile * W, r, half_base,
                                              plan, q0, q1, q2, q3);
  uint4 packed = make_uint4(q0, q1, q2, q3);
  *reinterpret_cast<uint4*>(out_u8 + (tile * 16 + r) * 16) = packed;
}

// ---------------------------------------------------------------------------
// 2. Load-time plain8 Unrotation: W = diag(s_out) had_out W~ had_in diag(s_in)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kXformThreads)
    fitq_unrotate_plain8_pass1_kernel(
        const uint8_t* __restrict__ u8, const __half* __restrict__ s_row,
        const uint32_t* __restrict__ sign_in, float* __restrict__ out_f32,
        __half* __restrict__ out_f16, const int64_t R, const int64_t K,
        const int rot_in, const float inv_sqrt_in, const bool write_f16) {
  __shared__ float s_buf[kMaxBlockF];
  const int64_t row = blockIdx.x;
  if (row >= R) return;
  const int tid = threadIdx.x;
  const float scale = __half2float(s_row[row]);
  const uint8_t* src = u8 + row * K;

  if (rot_in <= 1) {
    for (int64_t c = tid; c < K; c += kXformThreads) {
      const float val = (static_cast<float>(src[c]) - 128.0f) * scale;
      if (write_f16) {
        out_f16[row * K + c] = __float2half_rn(val);
      } else {
        out_f32[row * K + c] = val;
      }
    }
    return;
  }

  const int nblocks = static_cast<int>(K / rot_in);
  for (int blk = 0; blk < nblocks; ++blk) {
    const int64_t c0 = static_cast<int64_t>(blk) * rot_in;
    for (int i = tid; i < rot_in; i += kXformThreads) {
      s_buf[i] = (static_cast<float>(src[c0 + i]) - 128.0f) * scale;
    }
    block_fwht_lds(s_buf, rot_in, tid, kXformThreads);
    for (int i = tid; i < rot_in; i += kXformThreads) {
      float v = s_buf[i] * inv_sqrt_in;
      v = apply_sign_bit(v, get_sign_bit(sign_in, static_cast<int>(c0 + i)));
      if (write_f16) {
        out_f16[row * K + c0 + i] = __float2half_rn(v);
      } else {
        out_f32[row * K + c0 + i] = v;
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(kXformThreads)
    fitq_unrotate_plain8_pass2_kernel(const float* __restrict__ in_f32,
                                      const uint32_t* __restrict__ out_signs,
                                      __half* __restrict__ out_f16,
                                      const int64_t R, const int64_t K,
                                      const int rot_out,
                                      const float inv_sqrt_out) {
  // BlockIdx.x selects column c in [0..K), blockIdx.y selects row-block rb.
  const int64_t col = blockIdx.x;
  const int64_t r0 = static_cast<int64_t>(blockIdx.y) * rot_out;
  if (col >= K || r0 >= R) return;
  const int tid = threadIdx.x;

  if (rot_out == 128) {
    // 1 Wave32 (threads 0..31) in registers; blockDim.x == 32 for rot_out==128.
    const int lane = tid & 31;
    const int64_t rr = r0 + 4 * lane;
    const float r0v = in_f32[(rr + 0) * K + col];
    const float r1v = in_f32[(rr + 1) * K + col];
    const float r2v = in_f32[(rr + 2) * K + col];
    const float r3v = in_f32[(rr + 3) * K + col];
    float o0, o1, o2, o3;
    fwht128_wave32_regs(r0v, r1v, r2v, r3v, lane, o0, o1, o2, o3);
    o0 = apply_sign_bit(o0, get_sign_bit(out_signs, static_cast<int>(rr + 0)));
    o1 = apply_sign_bit(o1, get_sign_bit(out_signs, static_cast<int>(rr + 1)));
    o2 = apply_sign_bit(o2, get_sign_bit(out_signs, static_cast<int>(rr + 2)));
    o3 = apply_sign_bit(o3, get_sign_bit(out_signs, static_cast<int>(rr + 3)));
    out_f16[(rr + 0) * K + col] = __float2half_rn(o0);
    out_f16[(rr + 1) * K + col] = __float2half_rn(o1);
    out_f16[(rr + 2) * K + col] = __float2half_rn(o2);
    out_f16[(rr + 3) * K + col] = __float2half_rn(o3);
    return;
  }

  __shared__ float s_buf[256];  // spec rot_out <= 128
  for (int i = tid; i < rot_out; i += blockDim.x) {
    s_buf[i] = in_f32[(r0 + i) * K + col];
  }
  block_fwht_lds(s_buf, rot_out, tid, blockDim.x);
  for (int i = tid; i < rot_out; i += blockDim.x) {
    const float v =
        apply_sign_bit(s_buf[i] * inv_sqrt_out,
                       get_sign_bit(out_signs, static_cast<int>(r0 + i)));
    out_f16[(r0 + i) * K + col] = __float2half_rn(v);
  }
}

// ---------------------------------------------------------------------------
// 3. Stage 1: Activation Input Transform (R_in -> INT8 + sc + sum_a)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kXformThreads) fitq_moe_transform_i8_kernel(
    const __half* __restrict__ x, const uint32_t* __restrict__ sign_in,
    int8_t* __restrict__ out_i8, float* __restrict__ out_sc,
    int32_t* __restrict__ out_sum, const int64_t T, const int64_t K,
    const int rot_in, const float inv_sqrt_in) {
  const int64_t row = blockIdx.x;
  if (row >= T) return;
  const int tid = threadIdx.x;
  const int w = tid / kWave;
  const int lane = tid & 31;

  const __half* xp = x + row * K;
  int8_t* row_out = out_i8 + row * K;

  __shared__ float s_full[kMaxBlockF];
  __shared__ float s_am[kXformWaves];
  __shared__ int32_t s_sum[kXformWaves];

  float am = 0.0f;

  if (rot_in <= 1) {
    if (K <= kMaxBlockF) {
      for (int64_t c = tid; c < K; c += kXformThreads) {
        const float v = __half2float(xp[c]);
        s_full[c] = v;
        am = fmaxf(am, fabsf(v));
      }
    } else {
      for (int64_t c = tid; c < K; c += kXformThreads) {
        am = fmaxf(am, fabsf(__half2float(xp[c])));
      }
    }
  } else if (rot_in == 128 && K <= kMaxBlockF) {
    const int ntiles = static_cast<int>(K / 128);
    for (int tile = w; tile < ntiles; tile += kXformWaves) {
      const int c0 = tile * 128 + lane * 4;
      const uint2 xv = *reinterpret_cast<const uint2*>(xp + c0);
      const v2h h01 = as_v2h(xv.x), h23 = as_v2h(xv.y);
      const float v0 = apply_sign_bit(static_cast<float>(h01[0]),
                                      get_sign_bit(sign_in, c0 + 0));
      const float v1 = apply_sign_bit(static_cast<float>(h01[1]),
                                      get_sign_bit(sign_in, c0 + 1));
      const float v2 = apply_sign_bit(static_cast<float>(h23[0]),
                                      get_sign_bit(sign_in, c0 + 2));
      const float v3 = apply_sign_bit(static_cast<float>(h23[1]),
                                      get_sign_bit(sign_in, c0 + 3));
      float r0, r1, r2, r3;
      fwht128_wave32_regs(v0, v1, v2, v3, lane, r0, r1, r2, r3);
      s_full[c0 + 0] = r0;
      s_full[c0 + 1] = r1;
      s_full[c0 + 2] = r2;
      s_full[c0 + 3] = r3;
      am = fmaxf(
          am, fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
    }
  } else {
    const int nblocks = static_cast<int>(K / rot_in);
    for (int blk = 0; blk < nblocks; ++blk) {
      const int c0 = blk * rot_in;
      float* dst_blk = (K <= kMaxBlockF) ? (s_full + c0) : s_full;
      for (int i = tid; i < rot_in; i += kXformThreads) {
        dst_blk[i] = apply_sign_bit(__half2float(xp[c0 + i]),
                                    get_sign_bit(sign_in, c0 + i));
      }
      block_fwht_lds(dst_blk, rot_in, tid, kXformThreads);
      for (int i = tid; i < rot_in; i += kXformThreads) {
        const float v = dst_blk[i] * inv_sqrt_in;
        dst_blk[i] = v;
        am = fmaxf(am, fabsf(v));
      }
      __syncthreads();
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    am = fmaxf(am, __shfl_xor(am, off, kWave));
  }
  if (lane == 0) s_am[w] = am;
  __syncthreads();
  float tok_am = s_am[0];
  #pragma unroll
  for (int i = 1; i < kXformWaves; ++i) tok_am = fmaxf(tok_am, s_am[i]);
  tok_am = fmaxf(tok_am, 1.0e-8f);
  const float inv = 127.0f / tok_am;

  int32_t local_sum = 0;
  if (K <= kMaxBlockF && rot_in != 1) {
    for (int c4 = tid * 4; c4 < K; c4 += kXformThreads * 4) {
      *reinterpret_cast<uint32_t*>(row_out + c4) =
          pack_i8x4_from_f(s_full[c4 + 0], s_full[c4 + 1], s_full[c4 + 2],
                           s_full[c4 + 3], inv, local_sum);
    }
  } else if (K <= kMaxBlockF && rot_in <= 1) {
    for (int c4 = tid * 4; c4 < K; c4 += kXformThreads * 4) {
      *reinterpret_cast<uint32_t*>(row_out + c4) =
          pack_i8x4_from_f(s_full[c4 + 0], s_full[c4 + 1], s_full[c4 + 2],
                           s_full[c4 + 3], inv, local_sum);
    }
  } else if (rot_in <= 1) {
    for (int c4 = tid * 4; c4 < K; c4 += kXformThreads * 4) {
      const uint2 xv = *reinterpret_cast<const uint2*>(xp + c4);
      const v2h h01 = as_v2h(xv.x), h23 = as_v2h(xv.y);
      *reinterpret_cast<uint32_t*>(row_out + c4) = pack_i8x4_from_f(
          static_cast<float>(h01[0]), static_cast<float>(h01[1]),
          static_cast<float>(h23[0]), static_cast<float>(h23[1]), inv,
          local_sum);
    }
  } else {
    const int nblocks = static_cast<int>(K / rot_in);
    for (int blk = 0; blk < nblocks; ++blk) {
      const int c0 = blk * rot_in;
      for (int i = tid; i < rot_in; i += kXformThreads) {
        s_full[i] = apply_sign_bit(__half2float(xp[c0 + i]),
                                   get_sign_bit(sign_in, c0 + i));
      }
      block_fwht_lds(s_full, rot_in, tid, kXformThreads);
      for (int i4 = tid * 4; i4 < rot_in; i4 += kXformThreads * 4) {
        *reinterpret_cast<uint32_t*>(row_out + c0 + i4) = pack_i8x4_from_f(
            s_full[i4 + 0] * inv_sqrt_in, s_full[i4 + 1] * inv_sqrt_in,
            s_full[i4 + 2] * inv_sqrt_in, s_full[i4 + 3] * inv_sqrt_in, inv,
            local_sum);
      }
      __syncthreads();
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_xor(local_sum, off, kWave);
  }
  if (lane == 0) s_sum[w] = local_sum;
  __syncthreads();
  if (tid == 0) {
    int32_t tot = 0;
  #pragma unroll
    for (int i = 0; i < kXformWaves; ++i) tot += s_sum[i];
    out_sc[row] = tok_am * (1.0f / 127.0f);
    out_sum[row] = tot;
  }
}

// ---------------------------------------------------------------------------
// 4. Stage 3: Fused unrot(w13) + SwiGLU + rot(w2) -> INT8 + sc + sum_a
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kXformThreads)
    fitq_moe_swiglu_transform_i8_kernel(
        const __half* __restrict__ gu_f16,
        const int32_t* __restrict__ local_eids,
        const uint32_t* __restrict__ w13_out_signs,
        const uint32_t* __restrict__ w2_sign_in, int8_t* __restrict__ out_i8,
        float* __restrict__ out_sc, int32_t* __restrict__ out_sum,
        const int64_t P, const int64_t I, const int w13_rot_out,
        const int w2_rot_in, const int w13_sign_words, const int w2_sign_words,
        const float inv_sqrt_13_out, const float inv_sqrt_2_in) {
  const int64_t p = blockIdx.x;
  if (p >= P) return;
  const int tid = threadIdx.x;
  const int w = tid / kWave;
  const int lane = tid & 31;

  const int32_t e = local_eids[p];
  if (e < 0) {
    if (tid == 0) {
      out_sc[p] = 0.0f;
      out_sum[p] = 0;
    }
    return;
  }

  // Gate rows [0..I-1] and Up rows [I..2I-1] unrotate independently since
  // rot_out <= 128 divides I (or if rot_out == 1 no unrotation needed).
  // Use LDS s_gu[4096] for 2*I <= 4096 (typical I <= 2048); fallback per block.
  __shared__ float s_full[kMaxBlockF];
  __shared__ float s_am[kXformWaves];
  __shared__ int32_t s_sum[kXformWaves];

  const __half* gp = gu_f16 + p * (2 * I);
  const __half* up = gp + I;
  const uint32_t* osig =
      w13_out_signs + static_cast<int64_t>(e) * w13_sign_words;
  const uint32_t* isig = w2_sign_in + static_cast<int64_t>(e) * w2_sign_words;
  int8_t* row_out = out_i8 + p * I;

  // Step 1: Unrotate gate_up -> SwiGLU into s_full[0..I-1] (or direct chunks).
  // Fast path: 2*I <= kMaxBlockF (e.g. I=640 -> 2*I=1280) and w13_rot_out==128
  // and w2_rot_in==128.
  float am = 0.0f;
  if (w13_rot_out == 128 && w2_rot_in == 128 && I <= kMaxBlockF) {
    const int ntiles = static_cast<int>(I / 128);
    for (int tile = w; tile < ntiles; tile += kXformWaves) {
      const int c0 = tile * 128 + lane * 4;
      const uint2 gv = *reinterpret_cast<const uint2*>(gp + c0);
      const v2h gh01 = as_v2h(gv.x), gh23 = as_v2h(gv.y);
      float g0, g1, g2, g3;
      fwht128_wave32_regs(static_cast<float>(gh01[0]),
                          static_cast<float>(gh01[1]),
                          static_cast<float>(gh23[0]),
                          static_cast<float>(gh23[1]), lane, g0, g1, g2, g3);
      g0 = apply_sign_bit(g0, get_sign_bit(osig, c0 + 0));
      g1 = apply_sign_bit(g1, get_sign_bit(osig, c0 + 1));
      g2 = apply_sign_bit(g2, get_sign_bit(osig, c0 + 2));
      g3 = apply_sign_bit(g3, get_sign_bit(osig, c0 + 3));

      const int uo = static_cast<int>(I) + c0;
      const uint2 uv = *reinterpret_cast<const uint2*>(up + c0);
      const v2h uh01 = as_v2h(uv.x), uh23 = as_v2h(uv.y);
      float u0, u1, u2, u3;
      fwht128_wave32_regs(static_cast<float>(uh01[0]),
                          static_cast<float>(uh01[1]),
                          static_cast<float>(uh23[0]),
                          static_cast<float>(uh23[1]), lane, u0, u1, u2, u3);
      u0 = apply_sign_bit(u0, get_sign_bit(osig, uo + 0));
      u1 = apply_sign_bit(u1, get_sign_bit(osig, uo + 1));
      u2 = apply_sign_bit(u2, get_sign_bit(osig, uo + 2));
      u3 = apply_sign_bit(u3, get_sign_bit(osig, uo + 3));

      auto sw = [](float g, float u) -> float {
        return (g / (1.0f + __expf(-g))) * u;
      };
      const float h0 = apply_sign_bit(sw(g0, u0), get_sign_bit(isig, c0 + 0));
      const float h1 = apply_sign_bit(sw(g1, u1), get_sign_bit(isig, c0 + 1));
      const float h2 = apply_sign_bit(sw(g2, u2), get_sign_bit(isig, c0 + 2));
      const float h3 = apply_sign_bit(sw(g3, u3), get_sign_bit(isig, c0 + 3));

      float r0, r1, r2, r3;
      fwht128_wave32_regs(h0, h1, h2, h3, lane, r0, r1, r2, r3);
      s_full[c0 + 0] = r0;
      s_full[c0 + 1] = r1;
      s_full[c0 + 2] = r2;
      s_full[c0 + 3] = r3;
      am = fmaxf(
          am, fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
    }
  } else {
    // General path supporting arbitrary power-of-2 w13_rot_out & w2_rot_in <=
    // 4096. Note I <= kMaxBlockF (4096): store gate in s_full[0..I), up
    // unrotated per block into a tiny scratch, compute SwiGLU in s_full, then
    // rot_in.
    __shared__ float s_gblk[256];
    __shared__ float s_ublk[256];
    const int nblks13 =
        (w13_rot_out > 1) ? static_cast<int>(I / w13_rot_out) : 1;
    const int bsz13 = (w13_rot_out > 1) ? w13_rot_out : static_cast<int>(I);
    if (w13_rot_out > 1) {
      for (int blk = 0; blk < nblks13; ++blk) {
        const int c0 = blk * bsz13;
        for (int i = tid; i < bsz13; i += kXformThreads) {
          s_gblk[i] = __half2float(gp[c0 + i]);
          s_ublk[i] = __half2float(up[c0 + i]);
        }
        block_fwht_lds(s_gblk, bsz13, tid, kXformThreads);
        block_fwht_lds(s_ublk, bsz13, tid, kXformThreads);
        for (int i = tid; i < bsz13; i += kXformThreads) {
          const float g = apply_sign_bit(s_gblk[i] * inv_sqrt_13_out,
                                         get_sign_bit(osig, c0 + i));
          const float u =
              apply_sign_bit(s_ublk[i] * inv_sqrt_13_out,
                             get_sign_bit(osig, static_cast<int>(I) + c0 + i));
          s_full[c0 + i] = (g / (1.0f + __expf(-g))) * u;
        }
        __syncthreads();
      }
    } else {
      for (int i = tid; i < I; i += kXformThreads) {
        const float g = __half2float(gp[i]);
        const float u = __half2float(up[i]);
        s_full[i] = (g / (1.0f + __expf(-g))) * u;
      }
      __syncthreads();
    }

    if (w2_rot_in > 1) {
      const int nblks2 = static_cast<int>(I / w2_rot_in);
      for (int blk = 0; blk < nblks2; ++blk) {
        const int c0 = blk * w2_rot_in;
        for (int i = tid; i < w2_rot_in; i += kXformThreads) {
          s_full[c0 + i] =
              apply_sign_bit(s_full[c0 + i], get_sign_bit(isig, c0 + i));
        }
        block_fwht_lds(s_full + c0, w2_rot_in, tid, kXformThreads);
        for (int i = tid; i < w2_rot_in; i += kXformThreads) {
          const float v = s_full[c0 + i] * inv_sqrt_2_in;
          s_full[c0 + i] = v;
          am = fmaxf(am, fabsf(v));
        }
        __syncthreads();
      }
    } else {
      for (int i = tid; i < I; i += kXformThreads) {
        am = fmaxf(am, fabsf(s_full[i]));
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    am = fmaxf(am, __shfl_xor(am, off, kWave));
  }
  if (lane == 0) s_am[w] = am;
  __syncthreads();
  float tok_am = s_am[0];
  #pragma unroll
  for (int i = 1; i < kXformWaves; ++i) tok_am = fmaxf(tok_am, s_am[i]);
  tok_am = fmaxf(tok_am, 1.0e-8f);
  const float inv = 127.0f / tok_am;

  int32_t local_sum = 0;
  for (int c4 = tid * 4; c4 < I; c4 += kXformThreads * 4) {
    *reinterpret_cast<uint32_t*>(row_out + c4) =
        pack_i8x4_from_f(s_full[c4 + 0], s_full[c4 + 1], s_full[c4 + 2],
                         s_full[c4 + 3], inv, local_sum);
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_xor(local_sum, off, kWave);
  }
  if (lane == 0) s_sum[w] = local_sum;
  __syncthreads();
  if (tid == 0) {
    int32_t tot = 0;
  #pragma unroll
    for (int i = 0; i < kXformWaves; ++i) tot += s_sum[i];
    out_sc[p] = tok_am * (1.0f / 127.0f);
    out_sum[p] = tot;
  }
}

// ---------------------------------------------------------------------------
// 5. Stage 2 & 4 Decode GEMM (sdot4, zero-LDS, BM in {1,2,4,8}, BN=64)
// ---------------------------------------------------------------------------
template <int BM, int CODE_ID>
__device__ __forceinline__ void fitq_gemm_a8_loop(
    const uint32_t* __restrict__ tile_base, const int nt_n, const int nt_k,
    const int rt, const int r, const int half_base,
    const int8_t* __restrict__ const xap[BM], int32_t acc[BM]) {
  using M = FitqCodeMeta<CODE_ID>;
  const FitqLanePlan plan = make_lane_plan<CODE_ID>(r, half_base);
  const uint32_t* __restrict__ row_tiles =
      tile_base + (static_cast<int64_t>(rt) * nt_k) * M::W;

  for (int kt = 0; kt < nt_k; ++kt) {
    uint32_t q0, q1, q2, q3;
    decode_fitq_tile_row_planned<CODE_ID, false>(
        row_tiles + kt * M::W, r, half_base, plan, q0, q1, q2, q3);
  #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (xap[m] != nullptr) {
        const uint4 a = reinterpret_cast<const uint4*>(xap[m])[kt];
        int32_t c = acc[m];
        c = sdot4_acc(q0, a.x, c);
        c = sdot4_acc(q1, a.y, c);
        c = sdot4_acc(q2, a.z, c);
        c = sdot4_acc(q3, a.w, c);
        acc[m] = c;
      }
    }
  }
}

template <int BM>
__global__ void __launch_bounds__(kDecodeThreads) fitq_moe_gemm_a8_kernel(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum, const int x_src_div,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ ntpp,
    const uint32_t* __restrict__ streams,
    const int64_t* __restrict__ expert_off,
    const int32_t* __restrict__ expert_code,
    const float* __restrict__ eff_scale, __half* __restrict__ out,
    const int pairs, const int local_num_experts, const int N, const int K) {
  const int bid = blockIdx.x;
  if (bid * BM >= ntpp[0]) return;
  const int e = expert_ids[bid];
  const int tid = threadIdx.x;
  const int half_id = tid >> 4;
  const int r = tid & 15;
  const int half_base = tid & 16;

  int32_t pids[BM];
  int32_t xids[BM];
  const int8_t* xap[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const int pid = sorted_ids[bid * BM + m];
    pids[m] = pid;
    const bool ok = (pid >= 0 && pid < pairs);
    const int xid = ok ? (pid / x_src_div) : -1;
    xids[m] = xid;
    xap[m] = ok ? (x_i8 + static_cast<int64_t>(xid) * K) : nullptr;
  }

  const int row = blockIdx.y * 64 + tid;
  if (e < 0 || e >= local_num_experts) {
    if (row < N) {
  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (xap[m] != nullptr) {
          out[static_cast<int64_t>(pids[m]) * N + row] = __float2half(0.0f);
        }
      }
    }
    return;
  }

  const int nt_n = N >> 4;
  const int nt_k = K >> 4;
  const int rt = (blockIdx.y * 4) + half_id;
  if (rt >= nt_n) return;

  const uint32_t* tile_base = streams + expert_off[e];
  const int code = expert_code[e];

  int32_t acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0;

  float shift_c = 0.0f;
  switch (code) {
    case kCodeT2:
      fitq_gemm_a8_loop<BM, kCodeT2>(tile_base, nt_n, nt_k, rt, r, half_base,
                                     xap, acc);
      shift_c = FitqCodeMeta<kCodeT2>::shiftC;
      break;
    case kCodeT2P5:
      fitq_gemm_a8_loop<BM, kCodeT2P5>(tile_base, nt_n, nt_k, rt, r, half_base,
                                       xap, acc);
      shift_c = FitqCodeMeta<kCodeT2P5>::shiftC;
      break;
    case kCodeT3:
      fitq_gemm_a8_loop<BM, kCodeT3>(tile_base, nt_n, nt_k, rt, r, half_base,
                                     xap, acc);
      shift_c = FitqCodeMeta<kCodeT3>::shiftC;
      break;
    case kCodeT3P5:
      fitq_gemm_a8_loop<BM, kCodeT3P5>(tile_base, nt_n, nt_k, rt, r, half_base,
                                       xap, acc);
      shift_c = FitqCodeMeta<kCodeT3P5>::shiftC;
      break;
    case kCodeT4:
      fitq_gemm_a8_loop<BM, kCodeT4>(tile_base, nt_n, nt_k, rt, r, half_base,
                                     xap, acc);
      shift_c = FitqCodeMeta<kCodeT4>::shiftC;
      break;
    case kCodeT5:
      fitq_gemm_a8_loop<BM, kCodeT5>(tile_base, nt_n, nt_k, rt, r, half_base,
                                     xap, acc);
      shift_c = FitqCodeMeta<kCodeT5>::shiftC;
      break;
    case kCodeT6:
      fitq_gemm_a8_loop<BM, kCodeT6>(tile_base, nt_n, nt_k, rt, r, half_base,
                                     xap, acc);
      shift_c = FitqCodeMeta<kCodeT6>::shiftC;
      break;
    default:
      break;
  }

  const float es = eff_scale[static_cast<int64_t>(e) * N + row];
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (xap[m] != nullptr) {
      const int xid = xids[m];
      const float val = (static_cast<float>(acc[m]) +
                         shift_c * static_cast<float>(x_sum[xid])) *
                        (x_sc[xid] * es);
      out[static_cast<int64_t>(pids[m]) * N + row] = __float2half_rn(val);
    }
  }
}

// ---------------------------------------------------------------------------
// 5b. Direct-Pair Split-K Decode & Fast local_eids Map (bypasses moe_align)
// ---------------------------------------------------------------------------
template <typename IdT>
__global__ void __launch_bounds__(256)
    fitq_map_eids_kernel(const IdT* __restrict__ topk_ids,
                         const int32_t* __restrict__ expert_map,
                         int32_t* __restrict__ out_local_eids, const int pairs,
                         const int global_num_experts) {
  const int p =
      static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (p >= pairs) return;
  const int64_t g = static_cast<int64_t>(topk_ids[p]);
  int32_t le = -1;
  if (g >= 0 && g < global_num_experts) {
    le = (expert_map != nullptr) ? expert_map[g] : static_cast<int32_t>(g);
  }
  out_local_eids[p] = le;
}

template <int SPLIT_K, int CODE_ID>
__device__ __forceinline__ void fitq_gemm_splitk_loop(
    const uint32_t* __restrict__ tile_base, const int nt_k, const int rt,
    const int ks, const int r, const int half_base,
    const int8_t* __restrict__ xap, int32_t& acc) {
  using M = FitqCodeMeta<CODE_ID>;
  const FitqLanePlan plan = make_lane_plan<CODE_ID>(r, half_base);
  const uint32_t* __restrict__ row_tiles =
      tile_base + (static_cast<int64_t>(rt) * nt_k) * M::W;

  for (int kt = ks; kt < nt_k; kt += SPLIT_K) {
    uint32_t q0, q1, q2, q3;
    decode_fitq_tile_row_planned<CODE_ID, false>(
        row_tiles + kt * M::W, r, half_base, plan, q0, q1, q2, q3);
    const uint4 a = reinterpret_cast<const uint4*>(xap)[kt];
    acc = sdot4_acc(q0, a.x, acc);
    acc = sdot4_acc(q1, a.y, acc);
    acc = sdot4_acc(q2, a.z, acc);
    acc = sdot4_acc(q3, a.w, acc);
  }
}

template <int SPLIT_K>
__global__ void __launch_bounds__(64) fitq_moe_decode_splitk_a8_kernel(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum, const int x_src_div,
    const int32_t* __restrict__ local_eids,
    const uint32_t* __restrict__ streams,
    const int64_t* __restrict__ expert_off,
    const int32_t* __restrict__ expert_code,
    const float* __restrict__ eff_scale, __half* __restrict__ out,
    const int pairs, const int local_num_experts, const int N, const int K) {
  const int p = blockIdx.x;
  const int rt = blockIdx.y;
  if (p >= pairs || rt >= (N >> 4)) return;

  const int tid = threadIdx.x;
  const int ks = tid >> 4;
  const int r = tid & 15;
  const int half_base = tid & 16;
  const int row = rt * 16 + r;

  const int e = local_eids[p];
  if (e < 0 || e >= local_num_experts) {
    if (ks == 0 && row < N) {
      out[static_cast<int64_t>(p) * N + row] = __float2half(0.0f);
    }
    return;
  }

  const int xid = p / x_src_div;
  const int8_t* __restrict__ xap = x_i8 + static_cast<int64_t>(xid) * K;
  const int nt_k = K >> 4;
  const uint32_t* __restrict__ tile_base = streams + expert_off[e];
  const int code = expert_code[e];

  int32_t acc = 0;
  float shift_c = 0.0f;
  switch (code) {
    case kCodeT2:
      fitq_gemm_splitk_loop<SPLIT_K, kCodeT2>(tile_base, nt_k, rt, ks, r,
                                              half_base, xap, acc);
      shift_c = FitqCodeMeta<kCodeT2>::shiftC;
      break;
    case kCodeT2P5:
      fitq_gemm_splitk_loop<SPLIT_K, kCodeT2P5>(tile_base, nt_k, rt, ks, r,
                                                half_base, xap, acc);
      shift_c = FitqCodeMeta<kCodeT2P5>::shiftC;
      break;
    case kCodeT3:
      fitq_gemm_splitk_loop<SPLIT_K, kCodeT3>(tile_base, nt_k, rt, ks, r,
                                              half_base, xap, acc);
      shift_c = FitqCodeMeta<kCodeT3>::shiftC;
      break;
    case kCodeT3P5:
      fitq_gemm_splitk_loop<SPLIT_K, kCodeT3P5>(tile_base, nt_k, rt, ks, r,
                                                half_base, xap, acc);
      shift_c = FitqCodeMeta<kCodeT3P5>::shiftC;
      break;
    case kCodeT4:
      fitq_gemm_splitk_loop<SPLIT_K, kCodeT4>(tile_base, nt_k, rt, ks, r,
                                              half_base, xap, acc);
      shift_c = FitqCodeMeta<kCodeT4>::shiftC;
      break;
    case kCodeT5:
      fitq_gemm_splitk_loop<SPLIT_K, kCodeT5>(tile_base, nt_k, rt, ks, r,
                                              half_base, xap, acc);
      shift_c = FitqCodeMeta<kCodeT5>::shiftC;
      break;
    case kCodeT6:
      fitq_gemm_splitk_loop<SPLIT_K, kCodeT6>(tile_base, nt_k, rt, ks, r,
                                              half_base, xap, acc);
      shift_c = FitqCodeMeta<kCodeT6>::shiftC;
      break;
    default:
      break;
  }

  __shared__ int32_t sh_red[SPLIT_K][16];
  sh_red[ks][r] = acc;
  __syncthreads();

  if (ks == 0 && row < N) {
    int32_t total = sh_red[0][r];
  #pragma unroll
    for (int s = 1; s < SPLIT_K; ++s) {
      total += sh_red[s][r];
    }
    const float es = eff_scale[static_cast<int64_t>(e) * N + row];
    const float val =
        (static_cast<float>(total) + shift_c * static_cast<float>(x_sum[xid])) *
        (x_sc[xid] * es);
    out[static_cast<int64_t>(p) * N + row] = __float2half_rn(val);
  }
}

// ---------------------------------------------------------------------------
// 6. Stage 2 & 4 Prefill GEMM (tiled LDS A [32][128], BN=128, BK=128, 4 waves)
// ---------------------------------------------------------------------------
template <int CODE_ID>
__device__ __forceinline__ void fitq_prefill_run_code(
    const int8_t* __restrict__ x_i8, const int32_t* __restrict__ sh_xrow,
    int8_t (*lds_a)[kPrefillBK], const uint32_t* __restrict__ tile_base,
    const int tid, const int r, const int half_base, const int rt,
    const int nrows, const int nrg, const bool active, const int K,
    const int nt_k, int32_t acc[kPrefillBM]) {
  using M = FitqCodeMeta<CODE_ID>;
  const FitqLanePlan plan = make_lane_plan<CODE_ID>(r, half_base);
  constexpr int kCPR = kPrefillBK / 16;                       // 8 uint4s/row
  constexpr int kNS = (kPrefillBM * kCPR) / kPrefillThreads;  // 2 per thread
  const int nchunks = (K + kPrefillBK - 1) / kPrefillBK;
  const uint32_t* __restrict__ row_tiles =
      tile_base + static_cast<int64_t>(rt) * nt_k * M::W;

  for (int ck = 0; ck < nchunks; ++ck) {
    const int64_t k0 = static_cast<int64_t>(ck) * kPrefillBK;
  #pragma unroll
    for (int i = 0; i < kNS; ++i) {
      const int idx = tid + i * kPrefillThreads;
      const int rr = idx / kCPR;
      const int ch = idx - rr * kCPR;
      const int xrow = sh_xrow[rr];
      const int64_t kcol = k0 + ch * 16;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (xrow >= 0 && rr < nrows && kcol < K) {
        v = *reinterpret_cast<const uint4*>(
            x_i8 + static_cast<int64_t>(xrow) * K + kcol);
      }
      *reinterpret_cast<uint4*>(&lds_a[rr][ch * 16]) = v;
    }
    __syncthreads();

    if (active) {
      const int ktile0 = ck * 8;
      const int k_tiles = min(8, nt_k - ktile0);
      const uint32_t* __restrict__ rt_ptr = row_tiles + ktile0 * M::W;
  #pragma unroll 1
      for (int ksub = 0; ksub < k_tiles; ++ksub) {
        uint32_t q0, q1, q2, q3;
        decode_fitq_tile_row_planned<CODE_ID, false>(
            rt_ptr + ksub * M::W, r, half_base, plan, q0, q1, q2, q3);
        const int a_off = ksub * 16;
        for (int rg = 0; rg < nrg; ++rg) {
          const int m0 = rg * 8;
  #pragma unroll
          for (int mm = 0; mm < 8; ++mm) {
            const int m = m0 + mm;
            if (m < nrows) {
              const uint4 a = *reinterpret_cast<const uint4*>(&lds_a[m][a_off]);
              int32_t c = acc[m];
              c = sdot4_acc(q0, a.x, c);
              c = sdot4_acc(q1, a.y, c);
              c = sdot4_acc(q2, a.z, c);
              c = sdot4_acc(q3, a.w, c);
              acc[m] = c;
            }
          }
        }
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(kPrefillThreads) fitq_prefill_a8_kernel(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum, const int x_src_div,
    const int32_t* __restrict__ sorted_ids, const int4* __restrict__ cta_info,
    const uint32_t* __restrict__ streams,
    const int64_t* __restrict__ expert_off,
    const int32_t* __restrict__ expert_code,
    const float* __restrict__ eff_scale, __half* __restrict__ out,
    const int pairs, const int local_num_experts, const int N, const int K) {
  __shared__ __attribute__((aligned(16))) int8_t lds_a[kPrefillBM][kPrefillBK];
  __shared__ int sh_id[kPrefillBM];
  __shared__ int sh_xrow[kPrefillBM];
  __shared__ float sh_xsc[kPrefillBM];
  __shared__ int32_t sh_xsum[kPrefillBM];

  const int4 ci = cta_info[blockIdx.x];
  if (ci.z <= 0 || ci.x < 0 || ci.x >= local_num_experts) return;
  const int e = ci.x;

  const int tid = threadIdx.x;
  if (tid < kPrefillBM) {
    const int pid = (tid < ci.z) ? sorted_ids[ci.y + tid] : -1;
    const bool ok = (pid >= 0 && pid < pairs);
    const int xrow = ok ? (pid / x_src_div) : -1;
    sh_id[tid] = ok ? pid : -1;
    sh_xrow[tid] = xrow;
    sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
    sh_xsum[tid] = ok ? x_sum[xrow] : 0;
  }
  __syncthreads();

  const int nrows = min(kPrefillBM, ci.z);
  const int nrg = __builtin_amdgcn_readfirstlane((nrows + 7) >> 3);
  const int nt_n = N >> 4;
  const int nt_k = K >> 4;
  const int half_id = tid >> 4;
  const int r = tid & 15;
  const int half_base = tid & 16;
  const int rt = static_cast<int>(blockIdx.y) * 8 + half_id;
  const int row = static_cast<int>(blockIdx.y) * kPrefillBN + tid;
  const bool active = (rt < nt_n && row < N);

  const uint32_t* tile_base = streams + expert_off[e];
  const int code = expert_code[e];

  int32_t acc[kPrefillBM];
  #pragma unroll
  for (int m = 0; m < kPrefillBM; ++m) acc[m] = 0;

  float shift_c = 0.0f;
  switch (code) {
    case kCodeT2:
      fitq_prefill_run_code<kCodeT2>(x_i8, sh_xrow, lds_a, tile_base, tid, r,
                                     half_base, rt, nrows, nrg, active, K, nt_k,
                                     acc);
      shift_c = FitqCodeMeta<kCodeT2>::shiftC;
      break;
    case kCodeT2P5:
      fitq_prefill_run_code<kCodeT2P5>(x_i8, sh_xrow, lds_a, tile_base, tid, r,
                                       half_base, rt, nrows, nrg, active, K,
                                       nt_k, acc);
      shift_c = FitqCodeMeta<kCodeT2P5>::shiftC;
      break;
    case kCodeT3:
      fitq_prefill_run_code<kCodeT3>(x_i8, sh_xrow, lds_a, tile_base, tid, r,
                                     half_base, rt, nrows, nrg, active, K, nt_k,
                                     acc);
      shift_c = FitqCodeMeta<kCodeT3>::shiftC;
      break;
    case kCodeT3P5:
      fitq_prefill_run_code<kCodeT3P5>(x_i8, sh_xrow, lds_a, tile_base, tid, r,
                                       half_base, rt, nrows, nrg, active, K,
                                       nt_k, acc);
      shift_c = FitqCodeMeta<kCodeT3P5>::shiftC;
      break;
    case kCodeT4:
      fitq_prefill_run_code<kCodeT4>(x_i8, sh_xrow, lds_a, tile_base, tid, r,
                                     half_base, rt, nrows, nrg, active, K, nt_k,
                                     acc);
      shift_c = FitqCodeMeta<kCodeT4>::shiftC;
      break;
    case kCodeT5:
      fitq_prefill_run_code<kCodeT5>(x_i8, sh_xrow, lds_a, tile_base, tid, r,
                                     half_base, rt, nrows, nrg, active, K, nt_k,
                                     acc);
      shift_c = FitqCodeMeta<kCodeT5>::shiftC;
      break;
    case kCodeT6:
      fitq_prefill_run_code<kCodeT6>(x_i8, sh_xrow, lds_a, tile_base, tid, r,
                                     half_base, rt, nrows, nrg, active, K, nt_k,
                                     acc);
      shift_c = FitqCodeMeta<kCodeT6>::shiftC;
      break;
    default:
      break;
  }

  if (!active) return;

  const float es = eff_scale[static_cast<int64_t>(e) * N + row];
  for (int rg = 0; rg < nrg; ++rg) {
    const int m0 = rg * 8;
  #pragma unroll
    for (int mm = 0; mm < 8; ++mm) {
      const int m = m0 + mm;
      if (m < nrows) {
        const int pid = sh_id[m];
        if (pid >= 0) {
          const float val = (static_cast<float>(acc[m]) +
                             shift_c * static_cast<float>(sh_xsum[m])) *
                            (sh_xsc[m] * es);
          out[static_cast<int64_t>(pid) * N + row] = __float2half_rn(val);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 7. Stage 5: Fused Unrotate(w2_out) + Top-K Weighted Reduce
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) fitq_moe_unrot_reduce_128_kernel(
    const __half* __restrict__ rows, const int32_t* __restrict__ local_eids,
    const float* __restrict__ topk_w, const uint32_t* __restrict__ w2_out_signs,
    __half* __restrict__ out, const int T, const int top_k, const int H,
    const int w2_sign_words) {
  // 4 Wave32s per CTA -> 4 blocks of 128 elements = 512 elements/CTA.
  const int t = blockIdx.y;
  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk128 = blockIdx.x * 4 + w;
  const int h0 = blk128 * 128 + lane * 4;
  if (t >= T || h0 >= H) return;

  const __half* base_rows = rows + static_cast<int64_t>(t) * top_k * H + h0;
  const int32_t* eids = local_eids + static_cast<int64_t>(t) * top_k;
  const float* tw = topk_w + static_cast<int64_t>(t) * top_k;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int j = 0; j < top_k; ++j) {
    const int32_t e = eids[j];
    if (e < 0) continue;
    const uint2 rv = *reinterpret_cast<const uint2*>(
        base_rows + static_cast<int64_t>(j) * H);
    const v2h h01 = as_v2h(rv.x), h23 = as_v2h(rv.y);
    float r0, r1, r2, r3;
    fwht128_wave32_regs(static_cast<float>(h01[0]), static_cast<float>(h01[1]),
                        static_cast<float>(h23[0]), static_cast<float>(h23[1]),
                        lane, r0, r1, r2, r3);
    const uint32_t* osig =
        w2_out_signs + static_cast<int64_t>(e) * w2_sign_words;
    r0 = apply_sign_bit(r0, get_sign_bit(osig, h0 + 0));
    r1 = apply_sign_bit(r1, get_sign_bit(osig, h0 + 1));
    r2 = apply_sign_bit(r2, get_sign_bit(osig, h0 + 2));
    r3 = apply_sign_bit(r3, get_sign_bit(osig, h0 + 3));
    const float wt = tw[j];
    a0 += r0 * wt;
    a1 += r1 * wt;
    a2 += r2 * wt;
    a3 += r3 * wt;
  }
  store_h4(a0, a1, a2, a3, out + static_cast<int64_t>(t) * H + h0);
}

__global__ void __launch_bounds__(128) fitq_moe_unrot_reduce_generic_kernel(
    const __half* __restrict__ rows, const int32_t* __restrict__ local_eids,
    const float* __restrict__ topk_w, const uint32_t* __restrict__ w2_out_signs,
    __half* __restrict__ out, const int T, const int top_k, const int H,
    const int w2_rot_out, const int w2_sign_words, const float inv_sqrt_out) {
  __shared__ float s_acc[256];
  __shared__ float s_tmp[256];
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  if (t >= T) return;

  const int bsz = (w2_rot_out > 1) ? w2_rot_out : 128;
  const int h0 = blockIdx.x * bsz;
  if (h0 >= H) return;
  const int elems = min(bsz, H - h0);

  for (int i = tid; i < elems; i += blockDim.x) s_acc[i] = 0.0f;
  __syncthreads();

  const __half* base_rows = rows + static_cast<int64_t>(t) * top_k * H + h0;
  const int32_t* eids = local_eids + static_cast<int64_t>(t) * top_k;
  const float* tw = topk_w + static_cast<int64_t>(t) * top_k;

  for (int j = 0; j < top_k; ++j) {
    const int32_t e = eids[j];
    if (e < 0) continue;
    const float wt = tw[j];
    const __half* rj = base_rows + static_cast<int64_t>(j) * H;
    if (w2_rot_out <= 1) {
      for (int i = tid; i < elems; i += blockDim.x) {
        s_acc[i] += __half2float(rj[i]) * wt;
      }
      __syncthreads();
    } else {
      for (int i = tid; i < elems; i += blockDim.x) {
        s_tmp[i] = __half2float(rj[i]);
      }
      block_fwht_lds(s_tmp, w2_rot_out, tid, blockDim.x);
      const uint32_t* osig =
          w2_out_signs + static_cast<int64_t>(e) * w2_sign_words;
      for (int i = tid; i < elems; i += blockDim.x) {
        const float v =
            apply_sign_bit(s_tmp[i] * inv_sqrt_out, get_sign_bit(osig, h0 + i));
        s_acc[i] += v * wt;
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < elems; i += blockDim.x) {
    out[static_cast<int64_t>(t) * H + h0 + i] = __float2half_rn(s_acc[i]);
  }
}

#endif  // __HIP__RDNA2__ || !__HIP_DEVICE_COMPILE__

// ---------------------------------------------------------------------------
// Host Dispatch Wrappers (compiled on every host arch; RDNA2 guarded)
// ---------------------------------------------------------------------------
void fitq_decode_tiles_rdna2(torch::Tensor streams, int64_t code_id,
                             torch::Tensor out_u8) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  TORCH_CHECK(streams.is_cuda(), "fitq_decode_tiles_rdna2: streams on GPU");
  const c10::cuda::CUDAGuard guard(streams.device());
  const hipStream_t stream = at::cuda::getCurrentHIPStream().stream();
  const int64_t num_tiles = out_u8.size(0);
  if (num_tiles == 0) return;
  const dim3 grid((num_tiles + 3) / 4);
  const dim3 block(64);
  const auto* sp = reinterpret_cast<const uint32_t*>(streams.data_ptr());
  auto* op = out_u8.data_ptr<uint8_t>();
  switch (code_id) {
    case kCodeT2:
      FITQ_LAUNCH((fitq_decode_tiles_kernel<kCodeT2>), grid, block, 0, stream,
                  sp, op, num_tiles);
      break;
    case kCodeT2P5:
      FITQ_LAUNCH((fitq_decode_tiles_kernel<kCodeT2P5>), grid, block, 0, stream,
                  sp, op, num_tiles);
      break;
    case kCodeT3:
      FITQ_LAUNCH((fitq_decode_tiles_kernel<kCodeT3>), grid, block, 0, stream,
                  sp, op, num_tiles);
      break;
    case kCodeT3P5:
      FITQ_LAUNCH((fitq_decode_tiles_kernel<kCodeT3P5>), grid, block, 0, stream,
                  sp, op, num_tiles);
      break;
    case kCodeT4:
      FITQ_LAUNCH((fitq_decode_tiles_kernel<kCodeT4>), grid, block, 0, stream,
                  sp, op, num_tiles);
      break;
    case kCodeT5:
      FITQ_LAUNCH((fitq_decode_tiles_kernel<kCodeT5>), grid, block, 0, stream,
                  sp, op, num_tiles);
      break;
    case kCodeT6:
      FITQ_LAUNCH((fitq_decode_tiles_kernel<kCodeT6>), grid, block, 0, stream,
                  sp, op, num_tiles);
      break;
    default:
      TORCH_CHECK(false, "fitq_decode_tiles_rdna2: unknown code_id=", code_id);
  }
#else
  TORCH_CHECK(false, "fitq_decode_tiles_rdna2 requires gfx1030");
#endif
}

void fitq_unrotate_plain8_rdna2(torch::Tensor u8, torch::Tensor s_row,
                                torch::Tensor sign_in, int64_t rot_in,
                                torch::Tensor out_signs, int64_t rot_out,
                                torch::Tensor out_f16) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  TORCH_CHECK(u8.is_cuda(), "fitq_unrotate_plain8_rdna2: u8 on GPU");
  const c10::cuda::CUDAGuard guard(u8.device());
  const hipStream_t stream = at::cuda::getCurrentHIPStream().stream();
  const int64_t R = u8.size(0);
  const int64_t K = u8.size(1);
  if (R == 0 || K == 0) return;

  TORCH_CHECK(rot_in >= 1 && (rot_in & (rot_in - 1)) == 0 && rot_in <= 4096,
              "rot_in must be power of 2 <= 4096, got ", rot_in);
  TORCH_CHECK(rot_out >= 1 && (rot_out & (rot_out - 1)) == 0 && rot_out <= 128,
              "rot_out must be power of 2 <= 128, got ", rot_out);
  TORCH_CHECK(K % rot_in == 0 && R % rot_out == 0,
              "shape must align to rot_in / rot_out");

  const bool need_p2 = (rot_out > 1);
  torch::Tensor tmp_f32;
  float* tmp_ptr = nullptr;
  if (need_p2) {
    tmp_f32 = torch::empty({R, K}, u8.options().dtype(torch::kFloat32));
    tmp_ptr = tmp_f32.data_ptr<float>();
  }

  const float inv_in = 1.0f / std::sqrt(static_cast<float>(rot_in));
  const auto* u8p = u8.data_ptr<uint8_t>();
  const auto* srp = reinterpret_cast<const __half*>(s_row.data_ptr<at::Half>());
  const auto* sinp = (rot_in > 1)
                         ? reinterpret_cast<const uint32_t*>(sign_in.data_ptr())
                         : nullptr;
  auto* f16p = reinterpret_cast<__half*>(out_f16.data_ptr<at::Half>());

  hipLaunchKernelGGL(fitq_unrotate_plain8_pass1_kernel, dim3(R),
                     dim3(kXformThreads), 0, stream, u8p, srp, sinp, tmp_ptr,
                     f16p, R, K, static_cast<int>(rot_in), inv_in, !need_p2);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if (need_p2) {
    const float inv_out = 1.0f / std::sqrt(static_cast<float>(rot_out));
    const auto* osigp = reinterpret_cast<const uint32_t*>(out_signs.data_ptr());
    const int nrb = static_cast<int>(R / rot_out);
    const int bthreads = (rot_out == 128) ? 32 : 128;
    hipLaunchKernelGGL(fitq_unrotate_plain8_pass2_kernel, dim3(K, nrb),
                       dim3(bthreads), 0, stream, tmp_ptr, osigp, f16p, R, K,
                       static_cast<int>(rot_out), inv_out);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
#else
  TORCH_CHECK(false, "fitq_unrotate_plain8_rdna2 requires gfx1030");
#endif
}

void fitq_moe_transform_i8_rdna2(torch::Tensor x, torch::Tensor sign_in,
                                 int64_t rot_in, torch::Tensor out_i8,
                                 torch::Tensor out_sc, torch::Tensor out_sum) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const c10::cuda::CUDAGuard guard(x.device());
  const hipStream_t stream = at::cuda::getCurrentHIPStream().stream();
  const int64_t T = x.size(0);
  const int64_t K = x.size(1);
  if (T == 0) return;
  TORCH_CHECK(rot_in >= 1 && (rot_in & (rot_in - 1)) == 0 && rot_in <= 4096,
              "rot_in must be power of 2 <= 4096");
  const float inv_in = 1.0f / std::sqrt(static_cast<float>(rot_in));
  hipLaunchKernelGGL(
      fitq_moe_transform_i8_kernel, dim3(T), dim3(kXformThreads), 0, stream,
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      (rot_in > 1) ? reinterpret_cast<const uint32_t*>(sign_in.data_ptr())
                   : nullptr,
      out_i8.data_ptr<int8_t>(), out_sc.data_ptr<float>(),
      out_sum.data_ptr<int32_t>(), T, K, static_cast<int>(rot_in), inv_in);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  TORCH_CHECK(false, "fitq_moe_transform_i8_rdna2 requires gfx1030");
#endif
}

void fitq_moe_swiglu_transform_i8_rdna2(
    torch::Tensor gu_f16, torch::Tensor local_eids, torch::Tensor w13_out_signs,
    int64_t w13_rot_out, torch::Tensor w2_sign_in, int64_t w2_rot_in,
    torch::Tensor out_i8, torch::Tensor out_sc, torch::Tensor out_sum) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const c10::cuda::CUDAGuard guard(gu_f16.device());
  const hipStream_t stream = at::cuda::getCurrentHIPStream().stream();
  const int64_t P = gu_f16.size(0);
  const int64_t I = gu_f16.size(1) / 2;
  if (P == 0) return;
  TORCH_CHECK(w13_rot_out >= 1 && (w13_rot_out & (w13_rot_out - 1)) == 0 &&
                  w13_rot_out <= 128,
              "w13_rot_out must be power of 2 <= 128");
  TORCH_CHECK(
      w2_rot_in >= 1 && (w2_rot_in & (w2_rot_in - 1)) == 0 && w2_rot_in <= 4096,
      "w2_rot_in must be power of 2 <= 4096");
  TORCH_CHECK(I <= kMaxBlockF, "fitq_moe_swiglu_transform_i8_rdna2: I <= 4096");
  const int w13_sw =
      w13_out_signs.numel() ? static_cast<int>(w13_out_signs.size(1)) : 0;
  const int w2_sw =
      w2_sign_in.numel() ? static_cast<int>(w2_sign_in.size(1)) : 0;
  const float inv13 =
      1.0f / std::sqrt(static_cast<float>(std::max<int64_t>(1, w13_rot_out)));
  const float inv2 =
      1.0f / std::sqrt(static_cast<float>(std::max<int64_t>(1, w2_rot_in)));
  hipLaunchKernelGGL(
      fitq_moe_swiglu_transform_i8_kernel, dim3(P), dim3(kXformThreads), 0,
      stream, reinterpret_cast<const __half*>(gu_f16.data_ptr<at::Half>()),
      local_eids.data_ptr<int32_t>(),
      w13_out_signs.numel()
          ? reinterpret_cast<const uint32_t*>(w13_out_signs.data_ptr())
          : nullptr,
      w2_sign_in.numel()
          ? reinterpret_cast<const uint32_t*>(w2_sign_in.data_ptr())
          : nullptr,
      out_i8.data_ptr<int8_t>(), out_sc.data_ptr<float>(),
      out_sum.data_ptr<int32_t>(), P, I, static_cast<int>(w13_rot_out),
      static_cast<int>(w2_rot_in), w13_sw, w2_sw, inv13, inv2);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  TORCH_CHECK(false, "fitq_moe_swiglu_transform_i8_rdna2 requires gfx1030");
#endif
}

void fitq_moe_gemm_a8_rdna2(torch::Tensor x_i8, torch::Tensor x_sc,
                            torch::Tensor x_sum, int64_t x_src_div,
                            torch::Tensor sorted_ids, torch::Tensor expert_ids,
                            torch::Tensor ntpp, torch::Tensor streams,
                            torch::Tensor expert_off, torch::Tensor expert_code,
                            torch::Tensor eff_scale, torch::Tensor out,
                            int64_t block_size_m, int64_t n, int64_t k) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const c10::cuda::CUDAGuard guard(x_i8.device());
  const hipStream_t stream = at::cuda::getCurrentHIPStream().stream();
  const int pairs = static_cast<int>(out.size(0));
  if (pairs == 0) return;
  const int local_num_experts = static_cast<int>(expert_code.size(0));
  const int bm = static_cast<int>(block_size_m);
  const int max_blocks = static_cast<int>(sorted_ids.size(0)) / bm;
  const int ny = static_cast<int>((n + 63) / 64);
  if (max_blocks == 0 || ny == 0) return;

  const dim3 grid(max_blocks, ny);
  const dim3 block(kDecodeThreads);

  const auto* xi8 = x_i8.data_ptr<int8_t>();
  const auto* xscp = x_sc.data_ptr<float>();
  const auto* xsump = x_sum.data_ptr<int32_t>();
  const auto* sids = sorted_ids.data_ptr<int32_t>();
  const auto* eids = expert_ids.data_ptr<int32_t>();
  const auto* ntppp = ntpp.data_ptr<int32_t>();
  const auto* strm = reinterpret_cast<const uint32_t*>(streams.data_ptr());
  const auto* eoff = expert_off.data_ptr<int64_t>();
  const auto* ecod = expert_code.data_ptr<int32_t>();
  const auto* escp = eff_scale.data_ptr<float>();
  auto* outp = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  switch (bm) {
    case 1:
      FITQ_LAUNCH((fitq_moe_gemm_a8_kernel<1>), grid, block, 0, stream, xi8,
                  xscp, xsump, static_cast<int>(x_src_div), sids, eids, ntppp,
                  strm, eoff, ecod, escp, outp, pairs, local_num_experts,
                  static_cast<int>(n), static_cast<int>(k));
      break;
    case 2:
      FITQ_LAUNCH((fitq_moe_gemm_a8_kernel<2>), grid, block, 0, stream, xi8,
                  xscp, xsump, static_cast<int>(x_src_div), sids, eids, ntppp,
                  strm, eoff, ecod, escp, outp, pairs, local_num_experts,
                  static_cast<int>(n), static_cast<int>(k));
      break;
    case 4:
      FITQ_LAUNCH((fitq_moe_gemm_a8_kernel<4>), grid, block, 0, stream, xi8,
                  xscp, xsump, static_cast<int>(x_src_div), sids, eids, ntppp,
                  strm, eoff, ecod, escp, outp, pairs, local_num_experts,
                  static_cast<int>(n), static_cast<int>(k));
      break;
    case 8:
      FITQ_LAUNCH((fitq_moe_gemm_a8_kernel<8>), grid, block, 0, stream, xi8,
                  xscp, xsump, static_cast<int>(x_src_div), sids, eids, ntppp,
                  strm, eoff, ecod, escp, outp, pairs, local_num_experts,
                  static_cast<int>(n), static_cast<int>(k));
      break;
    default:
      TORCH_CHECK(false,
                  "fitq_moe_gemm_a8_rdna2: unsupported block_size_m=", bm);
  }
#else
  TORCH_CHECK(false, "fitq_moe_gemm_a8_rdna2 requires gfx1030");
#endif
}

void fitq_map_eids_rdna2(torch::Tensor topk_ids, torch::Tensor expert_map,
                         torch::Tensor out_local_eids) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const c10::cuda::CUDAGuard guard(topk_ids.device());
  const hipStream_t stream = at::cuda::getCurrentHIPStream().stream();
  const int pairs = static_cast<int>(topk_ids.numel());
  if (pairs == 0) return;
  TORCH_CHECK(topk_ids.is_contiguous(), "fitq_map_eids_rdna2: contiguous ids");
  TORCH_CHECK(out_local_eids.scalar_type() == torch::kInt32 &&
                  out_local_eids.numel() >= pairs,
              "fitq_map_eids_rdna2: out_local_eids int32");
  const int32_t* emap_ptr = nullptr;
  int global_e = INT32_MAX;
  if (expert_map.numel() > 0) {
    TORCH_CHECK(
        expert_map.scalar_type() == torch::kInt32 && expert_map.is_contiguous(),
        "fitq_map_eids_rdna2: expert_map int32 contiguous");
    emap_ptr = expert_map.data_ptr<int32_t>();
    global_e = static_cast<int>(expert_map.numel());
  }
  const int nblk = (pairs + 255) / 256;
  if (topk_ids.scalar_type() == torch::kInt32) {
    FITQ_LAUNCH((fitq_map_eids_kernel<int32_t>), dim3(nblk), dim3(256), 0,
                stream, topk_ids.data_ptr<int32_t>(), emap_ptr,
                out_local_eids.data_ptr<int32_t>(), pairs, global_e);
  } else if (topk_ids.scalar_type() == torch::kInt64) {
    FITQ_LAUNCH((fitq_map_eids_kernel<int64_t>), dim3(nblk), dim3(256), 0,
                stream, topk_ids.data_ptr<int64_t>(), emap_ptr,
                out_local_eids.data_ptr<int32_t>(), pairs, global_e);
  } else {
    TORCH_CHECK(false, "fitq_map_eids_rdna2: topk_ids must be int32 or int64");
  }
#else
  TORCH_CHECK(false, "fitq_map_eids_rdna2 requires gfx1030");
#endif
}

void fitq_moe_decode_splitk_a8_rdna2(
    torch::Tensor x_i8, torch::Tensor x_sc, torch::Tensor x_sum,
    int64_t x_src_div, torch::Tensor local_eids, torch::Tensor streams,
    torch::Tensor expert_off, torch::Tensor expert_code,
    torch::Tensor eff_scale, torch::Tensor out, int64_t n, int64_t k) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const c10::cuda::CUDAGuard guard(x_i8.device());
  const hipStream_t stream = at::cuda::getCurrentHIPStream().stream();
  const int pairs = static_cast<int>(out.size(0));
  const int ny = static_cast<int>((n + 15) / 16);
  if (pairs == 0 || ny == 0) return;
  const int local_num_experts = static_cast<int>(expert_code.size(0));
  FITQ_LAUNCH((fitq_moe_decode_splitk_a8_kernel<kDecodeSplitK>),
              dim3(pairs, ny), dim3(kDecodeThreads), 0, stream,
              x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
              x_sum.data_ptr<int32_t>(), static_cast<int>(x_src_div),
              local_eids.data_ptr<int32_t>(),
              reinterpret_cast<const uint32_t*>(streams.data_ptr()),
              expert_off.data_ptr<int64_t>(), expert_code.data_ptr<int32_t>(),
              eff_scale.data_ptr<float>(),
              reinterpret_cast<__half*>(out.data_ptr<at::Half>()), pairs,
              local_num_experts, static_cast<int>(n), static_cast<int>(k));
#else
  TORCH_CHECK(false, "fitq_moe_decode_splitk_a8_rdna2 requires gfx1030");
#endif
}

void fitq_moe_prefill_a8_rdna2(torch::Tensor x_i8, torch::Tensor x_sc,
                               torch::Tensor x_sum, int64_t x_src_div,
                               torch::Tensor sorted_ids, torch::Tensor cta_info,
                               torch::Tensor streams, torch::Tensor expert_off,
                               torch::Tensor expert_code,
                               torch::Tensor eff_scale, torch::Tensor out,
                               int64_t n, int64_t k) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const c10::cuda::CUDAGuard guard(x_i8.device());
  const hipStream_t stream = at::cuda::getCurrentHIPStream().stream();
  const int pairs = static_cast<int>(out.size(0));
  const int num_ctas = static_cast<int>(cta_info.size(0));
  if (pairs == 0 || num_ctas == 0) return;
  const int local_num_experts = static_cast<int>(expert_code.size(0));
  const int ny = static_cast<int>((n + kPrefillBN - 1) / kPrefillBN);
  hipLaunchKernelGGL(
      fitq_prefill_a8_kernel, dim3(num_ctas, ny), dim3(kPrefillThreads), 0,
      stream, x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(),
      x_sum.data_ptr<int32_t>(), static_cast<int>(x_src_div),
      sorted_ids.data_ptr<int32_t>(),
      reinterpret_cast<const int4*>(cta_info.data_ptr()),
      reinterpret_cast<const uint32_t*>(streams.data_ptr()),
      expert_off.data_ptr<int64_t>(), expert_code.data_ptr<int32_t>(),
      eff_scale.data_ptr<float>(),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()), pairs,
      local_num_experts, static_cast<int>(n), static_cast<int>(k));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  TORCH_CHECK(false, "fitq_moe_prefill_a8_rdna2 requires gfx1030");
#endif
}

void fitq_moe_unrot_reduce_rdna2(torch::Tensor rows, torch::Tensor local_eids,
                                 torch::Tensor topk_w,
                                 torch::Tensor w2_out_signs, int64_t w2_rot_out,
                                 torch::Tensor out) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const c10::cuda::CUDAGuard guard(rows.device());
  const hipStream_t stream = at::cuda::getCurrentHIPStream().stream();
  const int T = static_cast<int>(out.size(0));
  const int H = static_cast<int>(out.size(1));
  const int top_k = static_cast<int>(topk_w.size(1));
  if (T == 0 || H == 0) return;
  TORCH_CHECK(w2_rot_out >= 1 && (w2_rot_out & (w2_rot_out - 1)) == 0 &&
                  w2_rot_out <= 128,
              "w2_rot_out must be power of 2 <= 128");
  const int w2_sw =
      w2_out_signs.numel() ? static_cast<int>(w2_out_signs.size(1)) : 0;

  if (w2_rot_out == 128 && (H % 128 == 0)) {
    const int nblk512 = (H + 511) / 512;
    FITQ_LAUNCH(fitq_moe_unrot_reduce_128_kernel, dim3(nblk512, T), dim3(128),
                0, stream,
                reinterpret_cast<const __half*>(rows.data_ptr<at::Half>()),
                local_eids.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
                reinterpret_cast<const uint32_t*>(w2_out_signs.data_ptr()),
                reinterpret_cast<__half*>(out.data_ptr<at::Half>()), T, top_k,
                H, w2_sw);
  } else {
    const int bsz = (w2_rot_out > 1) ? static_cast<int>(w2_rot_out) : 128;
    const int nblk = (H + bsz - 1) / bsz;
    const float inv_out =
        1.0f / std::sqrt(static_cast<float>(std::max<int64_t>(1, w2_rot_out)));
    FITQ_LAUNCH(fitq_moe_unrot_reduce_generic_kernel, dim3(nblk, T), dim3(128),
                0, stream,
                reinterpret_cast<const __half*>(rows.data_ptr<at::Half>()),
                local_eids.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
                w2_out_signs.numel()
                    ? reinterpret_cast<const uint32_t*>(w2_out_signs.data_ptr())
                    : nullptr,
                reinterpret_cast<__half*>(out.data_ptr<at::Half>()), T, top_k,
                H, static_cast<int>(w2_rot_out), w2_sw, inv_out);
  }
#else
  TORCH_CHECK(false, "fitq_moe_unrot_reduce_rdna2 requires gfx1030");
#endif
}

}  // namespace fitq
}  // namespace vllm

void fitq_decode_tiles_rdna2(torch::Tensor streams, int64_t code_id,
                             torch::Tensor out_u8) {
  vllm::fitq::fitq_decode_tiles_rdna2(streams, code_id, out_u8);
}

void fitq_unrotate_plain8_rdna2(torch::Tensor u8, torch::Tensor s_row,
                                torch::Tensor sign_in, int64_t rot_in,
                                torch::Tensor out_signs, int64_t rot_out,
                                torch::Tensor out_f16) {
  vllm::fitq::fitq_unrotate_plain8_rdna2(u8, s_row, sign_in, rot_in, out_signs,
                                         rot_out, out_f16);
}

void fitq_moe_transform_i8_rdna2(torch::Tensor x, torch::Tensor sign_in,
                                 int64_t rot_in, torch::Tensor out_i8,
                                 torch::Tensor out_sc, torch::Tensor out_sum) {
  vllm::fitq::fitq_moe_transform_i8_rdna2(x, sign_in, rot_in, out_i8, out_sc,
                                          out_sum);
}

void fitq_moe_swiglu_transform_i8_rdna2(
    torch::Tensor gu_f16, torch::Tensor local_eids, torch::Tensor w13_out_signs,
    int64_t w13_rot_out, torch::Tensor w2_sign_in, int64_t w2_rot_in,
    torch::Tensor out_i8, torch::Tensor out_sc, torch::Tensor out_sum) {
  vllm::fitq::fitq_moe_swiglu_transform_i8_rdna2(
      gu_f16, local_eids, w13_out_signs, w13_rot_out, w2_sign_in, w2_rot_in,
      out_i8, out_sc, out_sum);
}

void fitq_moe_gemm_a8_rdna2(torch::Tensor x_i8, torch::Tensor x_sc,
                            torch::Tensor x_sum, int64_t x_src_div,
                            torch::Tensor sorted_ids, torch::Tensor expert_ids,
                            torch::Tensor ntpp, torch::Tensor streams,
                            torch::Tensor expert_off, torch::Tensor expert_code,
                            torch::Tensor eff_scale, torch::Tensor out,
                            int64_t block_size_m, int64_t n, int64_t k) {
  vllm::fitq::fitq_moe_gemm_a8_rdna2(
      x_i8, x_sc, x_sum, x_src_div, sorted_ids, expert_ids, ntpp, streams,
      expert_off, expert_code, eff_scale, out, block_size_m, n, k);
}

void fitq_moe_prefill_a8_rdna2(torch::Tensor x_i8, torch::Tensor x_sc,
                               torch::Tensor x_sum, int64_t x_src_div,
                               torch::Tensor sorted_ids, torch::Tensor cta_info,
                               torch::Tensor streams, torch::Tensor expert_off,
                               torch::Tensor expert_code,
                               torch::Tensor eff_scale, torch::Tensor out,
                               int64_t n, int64_t k) {
  vllm::fitq::fitq_moe_prefill_a8_rdna2(
      x_i8, x_sc, x_sum, x_src_div, sorted_ids, cta_info, streams, expert_off,
      expert_code, eff_scale, out, n, k);
}

void fitq_moe_unrot_reduce_rdna2(torch::Tensor rows, torch::Tensor local_eids,
                                 torch::Tensor topk_w,
                                 torch::Tensor w2_out_signs, int64_t w2_rot_out,
                                 torch::Tensor out) {
  vllm::fitq::fitq_moe_unrot_reduce_rdna2(rows, local_eids, topk_w,
                                          w2_out_signs, w2_rot_out, out);
}

void fitq_map_eids_rdna2(torch::Tensor topk_ids, torch::Tensor expert_map,
                         torch::Tensor out_local_eids) {
  vllm::fitq::fitq_map_eids_rdna2(topk_ids, expert_map, out_local_eids);
}

void fitq_moe_decode_splitk_a8_rdna2(
    torch::Tensor x_i8, torch::Tensor x_sc, torch::Tensor x_sum,
    int64_t x_src_div, torch::Tensor local_eids, torch::Tensor streams,
    torch::Tensor expert_off, torch::Tensor expert_code,
    torch::Tensor eff_scale, torch::Tensor out, int64_t n, int64_t k) {
  vllm::fitq::fitq_moe_decode_splitk_a8_rdna2(
      x_i8, x_sc, x_sum, x_src_div, local_eids, streams, expert_off,
      expert_code, eff_scale, out, n, k);
}

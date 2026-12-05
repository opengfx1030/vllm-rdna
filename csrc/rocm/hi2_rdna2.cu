// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// hi2 (HadamardINT2-FP16 spec v4.0/v4.1) RDNA2 (gfx1030) kernels.
//
// Optimizations (zero checkpoint format change; all weight layout transforms
// happen once at load time in vllm/models/inkling2_loop/amd/hi2.py):
//   * Glue (64-thread transform/swiglu_transform, 32-thread reduce): vectorized
//     uint2 half4 memory transactions, pre-inverted inv_col_scale multiply,
//     branchless Knuth Rademacher sign XOR, full CU saturation at T=1..8.
//   * Homogeneous width-bucketed decode & prefill dispatch via per-slice
//     width_off ([0, c3, c3+c4, rows_per_part]) and uint16 row_id scatter:
//     every CTA executes 100% pure INT3, INT4, or INT2 work with zero
//     mixed-width fallback.
//   * INT3: zero-LDS v_perm_b32 decode from per-slice cb3_pack[4] SGPRs
//     (exact for arbitrary asymmetric QAD-trained cb3, zero __syncthreads()).
//   * INT4 / INT2: single-barrier minimal LDS LUT (cb4/cb2 read directly by
//     threads into lds_lut[256], eliminating s_cb* and the first barrier).
//   * Decode GEMM (BM=1,2,4,8): warps=4, software weight prefetch (prefetch=2),
//     __builtin_nontemporal_load weight streaming, 2 rows/wave at BM=1..4.
//   * Tiled double-buffered prefill GEMM (hi2_moe_prefill_rdna2): BM=32, BN=64,
//     BK=32, TM=2, TN=8, kTX=8, kTY=16 (128 threads), XOR-swizzled 12 KiB LDS
//     A+B tiles, zero atomics, VGPR <= 70, scratch=0B, 10w/simd occupancy.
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
namespace hi2 {

constexpr int kWave = 32;
constexpr int kTile = 128;
constexpr int kDecodeThreads = 64;  // 2 waves/CTA, BN=64 (BM=8)
constexpr int kPrefillNT = 64;      // 2 waves/CTA, BN=256 (4 cols/thread)
constexpr int kPrefillA8NT = 128;   // 4 waves/CTA, BN=512 (4 cols/thread)
constexpr int kXformThreads = 64;   // 2 waves/CTA for T=1 CU fill
constexpr int kXformWaves = kXformThreads / kWave;
constexpr int kXformI8Waves = 8;
constexpr int kXformI8Threads = kXformI8Waves * kWave;
constexpr int kReduceThreads = 32;  // 1 wave/CTA for deterministic reduce

#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)

constexpr int kPrefillBN = kPrefillNT * 4;
constexpr int kPrefillBM = 32;
constexpr int kPrefillKC = 64;
constexpr int kPrefillA8BN = kPrefillA8NT * 4;
constexpr int kPrefillA8BM = 32;
constexpr int kPrefillA8KC = 128;
constexpr uint32_t kSeedCol = 0x12345678u;
constexpr uint32_t kHashMul = 2654435761u;

typedef _Float16 v2h __attribute__((ext_vector_type(2)));
using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ v2h as_v2h(uint32_t u) {
  union {
    uint32_t u;
    v2h h;
  } cvt;
  cvt.u = u;
  return cvt.h;
}

__device__ __forceinline__ v2h zero_v2h() { return as_v2h(0u); }

__device__ __forceinline__ uint32_t pw_sbit(uint32_t seed, int64_t idx) {
  return ((seed ^ static_cast<uint32_t>(idx)) * kHashMul) & 0x80000000u;
}

__device__ __forceinline__ float xor_sign(float v, uint32_t sbit) {
  return __uint_as_float(__float_as_uint(v) ^ sbit);
}

__device__ __forceinline__ float wave_reduce_sum(float val) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_xor(val, off, kWave);
  }
  return val;
}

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

__device__ __forceinline__ void fwht128_wave32_store(float v0, float v1,
                                                     float v2, float v3,
                                                     const int lane,
                                                     __half* __restrict__ yp) {
  float r0, r1, r2, r3;
  fwht128_wave32_regs(v0, v1, v2, v3, lane, r0, r1, r2, r3);
  const __half2 h01 = __halves2half2(__float2half_rn(r0), __float2half_rn(r1));
  const __half2 h23 = __halves2half2(__float2half_rn(r2), __float2half_rn(r3));
  uint2 packed;
  packed.x = __builtin_bit_cast(uint32_t, h01);
  packed.y = __builtin_bit_cast(uint32_t, h23);
  *reinterpret_cast<uint2*>(yp) = packed;
}

__device__ __forceinline__ int32_t sdot4_acc(uint32_t a, uint32_t b,
                                             int32_t c) {
  return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), c,
                                false);
}

__device__ __forceinline__ uint32_t pack_i8x4_from_f(float r0, float r1,
                                                     float r2, float r3,
                                                     float inv) {
  const int32_t q0 = max(-127, min(127, __float2int_rn(r0 * inv)));
  const int32_t q1 = max(-127, min(127, __float2int_rn(r1 * inv)));
  const int32_t q2 = max(-127, min(127, __float2int_rn(r2 * inv)));
  const int32_t q3 = max(-127, min(127, __float2int_rn(r3 * inv)));
  return (static_cast<uint32_t>(q0 & 0xFF)) |
         (static_cast<uint32_t>(q1 & 0xFF) << 8) |
         (static_cast<uint32_t>(q2 & 0xFF) << 16) |
         (static_cast<uint32_t>(q3 & 0xFF) << 24);
}

// ---------------------------------------------------------------------------
// 1. Wave32 zero-LDS MoE 1D FWHT-128 activation transform (64t CTAs + uint2)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kXformThreads)
    moe_transform_v4_kernel(const __half* __restrict__ x, const int64_t src_div,
                            const int32_t* __restrict__ expert_ids_flat,
                            const __half* __restrict__ inv_col_scale,
                            const int64_t col_off, const int64_t act_offset,
                            __half* __restrict__ out, const int64_t P,
                            const int64_t act_len, const int64_t k_pad,
                            const bool has_inv_cs) {
  const int64_t wave_idx =
      static_cast<int64_t>(blockIdx.x) * kXformWaves + (threadIdx.x / kWave);
  const int64_t tiles_per_row = k_pad / kTile;
  const int64_t p = wave_idx / tiles_per_row;
  if (p >= P) return;
  const int64_t t = wave_idx % tiles_per_row;
  const int lane = threadIdx.x & (kWave - 1);
  const int64_t base_col = t * kTile + lane * 4;
  __half* yp = out + p * k_pad + base_col;

  const int32_t e = expert_ids_flat[p];
  if (e < 0) {
    *reinterpret_cast<uint2*>(yp) = make_uint2(0u, 0u);
    return;
  }

  const __half* xp = x + (p / src_div) * act_len;
  const __half* sp =
      has_inv_cs ? (inv_col_scale + static_cast<int64_t>(e) * k_pad + base_col)
                 : nullptr;

  float v0, v1, v2, v3;
  if (act_offset == 0 && base_col + 3 < act_len) {
    const uint2 xv = *reinterpret_cast<const uint2*>(xp + base_col);
    const v2h x01 = as_v2h(xv.x);
    const v2h x23 = as_v2h(xv.y);
    v0 = static_cast<float>(x01[0]);
    v1 = static_cast<float>(x01[1]);
    v2 = static_cast<float>(x23[0]);
    v3 = static_cast<float>(x23[1]);
    if (sp != nullptr) {
      const uint2 iv = *reinterpret_cast<const uint2*>(sp);
      const v2h s01 = as_v2h(iv.x);
      const v2h s23 = as_v2h(iv.y);
      v0 *= static_cast<float>(s01[0]);
      v1 *= static_cast<float>(s01[1]);
      v2 *= static_cast<float>(s23[0]);
      v3 *= static_cast<float>(s23[1]);
    }
    const int64_t gcol = col_off + base_col;
    v0 = xor_sign(v0, pw_sbit(kSeedCol, gcol + 0));
    v1 = xor_sign(v1, pw_sbit(kSeedCol, gcol + 1));
    v2 = xor_sign(v2, pw_sbit(kSeedCol, gcol + 2));
    v3 = xor_sign(v3, pw_sbit(kSeedCol, gcol + 3));
  } else {
    float arr[4];
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int64_t local_c = base_col + j;
      const int64_t src_c = local_c - act_offset;
      float val = 0.0f;
      if (src_c >= 0 && src_c < act_len) {
        val = __half2float(xp[src_c]);
        if (sp != nullptr) val *= __half2float(sp[j]);
        val = xor_sign(val, pw_sbit(kSeedCol, col_off + local_c));
      }
      arr[j] = val;
    }
    v0 = arr[0];
    v1 = arr[1];
    v2 = arr[2];
    v3 = arr[3];
  }
  fwht128_wave32_store(v0, v1, v2, v3, lane, yp);
}

// ---------------------------------------------------------------------------
// 2. Fused Softcapped SwiGLU + Wave32 zero-LDS 1D FWHT-128 (64t CTAs + uint2)
// ---------------------------------------------------------------------------
template <int kActMode>
__global__ void __launch_bounds__(kXformThreads) moe_swiglu_transform_v4_kernel(
    const __half* __restrict__ gate_up,
    const int32_t* __restrict__ expert_ids_flat,
    const __half* __restrict__ inv_col_scale, const int64_t col_off,
    const int64_t act_offset, const float gate_softcap, const float up_softcap,
    __half* __restrict__ out, const int64_t P, const int64_t act_len,
    const int64_t k_pad, const bool has_inv_cs) {
  const int64_t wave_idx =
      static_cast<int64_t>(blockIdx.x) * kXformWaves + (threadIdx.x / kWave);
  const int64_t tiles_per_row = k_pad / kTile;
  const int64_t p = wave_idx / tiles_per_row;
  if (p >= P) return;
  const int64_t t = wave_idx % tiles_per_row;
  const int lane = threadIdx.x & (kWave - 1);
  const int64_t base_col = t * kTile + lane * 4;
  __half* yp = out + p * k_pad + base_col;

  const int32_t e = expert_ids_flat[p];
  if (e < 0) {
    *reinterpret_cast<uint2*>(yp) = make_uint2(0u, 0u);
    return;
  }

  const __half* gate_p = gate_up + p * (2 * act_len);
  const __half* up_p = gate_p + act_len;
  const __half* sp =
      has_inv_cs ? (inv_col_scale + static_cast<int64_t>(e) * k_pad + base_col)
                 : nullptr;
  const float inv_gcap = (kActMode == 0) ? (1.0f / gate_softcap) : 0.0f;
  const float inv_ucap = (kActMode == 0) ? (1.0f / up_softcap) : 0.0f;

  auto swiglu_elem = [&](float g, float u) -> float {
    if constexpr (kActMode == 0) {
      const float g_sc = tanhf(g * inv_gcap) * gate_softcap;
      const float sig = 1.0f / (1.0f + __expf(-g));
      const float u_sc = tanhf(u * inv_ucap) * up_softcap;
      return __half2float(__float2half_rn(g_sc * sig * u_sc));
    } else if constexpr (kActMode == 1) {
      const float sig = 1.0f / (1.0f + __expf(-g));
      return __half2float(__float2half_rn(g * sig * u));
    } else {
      const float g_c = fminf(g, gate_softcap);
      const float sig = 1.0f / (1.0f + __expf(-g_c));
      const float u_c = fminf(fmaxf(u, -up_softcap), up_softcap);
      return __half2float(__float2half_rn(g_c * sig * u_c));
    }
  };

  float v0, v1, v2, v3;
  if (act_offset == 0 && base_col + 3 < act_len) {
    const uint2 gv = *reinterpret_cast<const uint2*>(gate_p + base_col);
    const uint2 uv = *reinterpret_cast<const uint2*>(up_p + base_col);
    const v2h g01 = as_v2h(gv.x), g23 = as_v2h(gv.y);
    const v2h u01 = as_v2h(uv.x), u23 = as_v2h(uv.y);
    v0 = swiglu_elem(static_cast<float>(g01[0]), static_cast<float>(u01[0]));
    v1 = swiglu_elem(static_cast<float>(g01[1]), static_cast<float>(u01[1]));
    v2 = swiglu_elem(static_cast<float>(g23[0]), static_cast<float>(u23[0]));
    v3 = swiglu_elem(static_cast<float>(g23[1]), static_cast<float>(u23[1]));
    if (sp != nullptr) {
      const uint2 iv = *reinterpret_cast<const uint2*>(sp);
      const v2h s01 = as_v2h(iv.x), s23 = as_v2h(iv.y);
      v0 *= static_cast<float>(s01[0]);
      v1 *= static_cast<float>(s01[1]);
      v2 *= static_cast<float>(s23[0]);
      v3 *= static_cast<float>(s23[1]);
    }
    const int64_t gcol = col_off + base_col;
    v0 = xor_sign(v0, pw_sbit(kSeedCol, gcol + 0));
    v1 = xor_sign(v1, pw_sbit(kSeedCol, gcol + 1));
    v2 = xor_sign(v2, pw_sbit(kSeedCol, gcol + 2));
    v3 = xor_sign(v3, pw_sbit(kSeedCol, gcol + 3));
  } else {
    float arr[4];
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int64_t local_c = base_col + j;
      const int64_t src_c = local_c - act_offset;
      float val = 0.0f;
      if (src_c >= 0 && src_c < act_len) {
        val =
            swiglu_elem(__half2float(gate_p[src_c]), __half2float(up_p[src_c]));
        if (sp != nullptr) val *= __half2float(sp[j]);
        val = xor_sign(val, pw_sbit(kSeedCol, col_off + local_c));
      }
      arr[j] = val;
    }
    v0 = arr[0];
    v1 = arr[1];
    v2 = arr[2];
    v3 = arr[3];
  }
  fwht128_wave32_store(v0, v1, v2, v3, lane, yp);
}

// ---------------------------------------------------------------------------
// 3. Codebook helpers (zero-LDS INT3 v_perm_b32 + 1-barrier INT4/INT2 LDS)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t decode_i3_pair(
    const uint32_t m2, const uint32_t s2, const uint32_t pos_lo,
    const uint32_t pos_hi, const uint32_t neg_lo, const uint32_t neg_hi) {
  const uint32_t m0 = m2 & 3u;
  const uint32_t m1 = (m2 >> 2) & 3u;
  const uint32_t m_sel = m0 | ((m0 + 4u) << 8) | (m1 << 16) | ((m1 + 4u) << 24);
  const uint32_t p = __builtin_amdgcn_perm(pos_hi, pos_lo, m_sel);
  const uint32_t n = __builtin_amdgcn_perm(neg_hi, neg_lo, m_sel);
  const uint32_t s_sel = 0x03020100u | ((s2 & 1u) * 0x0404u) |
                         ((s2 & 2u) << 17) | ((s2 & 2u) << 25);
  return __builtin_amdgcn_perm(n, p, s_sel);
}

__device__ __forceinline__ float dot8_i3_perm(
    const uint32_t w, const uint32_t s16, const uint4 xa, const uint4 xb,
    const uint32_t pos_lo, const uint32_t pos_hi, const uint32_t neg_lo,
    const uint32_t neg_hi, float acc) {
  acc = __builtin_amdgcn_fdot2(
      as_v2h(decode_i3_pair(w, s16, pos_lo, pos_hi, neg_lo, neg_hi)),
      as_v2h(xa.x), acc, false);
  acc = __builtin_amdgcn_fdot2(
      as_v2h(decode_i3_pair(w >> 4, s16 >> 2, pos_lo, pos_hi, neg_lo, neg_hi)),
      as_v2h(xa.y), acc, false);
  acc = __builtin_amdgcn_fdot2(
      as_v2h(decode_i3_pair(w >> 8, s16 >> 4, pos_lo, pos_hi, neg_lo, neg_hi)),
      as_v2h(xa.z), acc, false);
  acc = __builtin_amdgcn_fdot2(
      as_v2h(decode_i3_pair(w >> 12, s16 >> 6, pos_lo, pos_hi, neg_lo, neg_hi)),
      as_v2h(xa.w), acc, false);
  acc = __builtin_amdgcn_fdot2(
      as_v2h(decode_i3_pair(w >> 16, s16 >> 8, pos_lo, pos_hi, neg_lo, neg_hi)),
      as_v2h(xb.x), acc, false);
  acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair(w >> 20, s16 >> 10, pos_lo,
                                                     pos_hi, neg_lo, neg_hi)),
                               as_v2h(xb.y), acc, false);
  acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair(w >> 24, s16 >> 12, pos_lo,
                                                     pos_hi, neg_lo, neg_hi)),
                               as_v2h(xb.z), acc, false);
  acc = __builtin_amdgcn_fdot2(as_v2h(decode_i3_pair(w >> 28, s16 >> 14, pos_lo,
                                                     pos_hi, neg_lo, neg_hi)),
                               as_v2h(xb.w), acc, false);
  return acc;
}

template <int NT>
__device__ __forceinline__ void init_lds_i4_1barrier(
    const int cb_idx, const uint16_t* __restrict__ cb4, const bool has_cb4,
    uint32_t* __restrict__ lds_i4) {
  static constexpr uint16_t kGauss4[16] = {
      0xc177u, 0xc023u, 0xbe78u, 0xbd06u, 0xbb89u, 0xb940u, 0xb635u, 0xb01bu,
      0x301bu, 0x3635u, 0x3940u, 0x3b89u, 0x3d06u, 0x3e78u, 0x4023u, 0x4177u};
  const int64_t base = static_cast<int64_t>(cb_idx) * 16;
  #pragma unroll
  for (uint32_t t = threadIdx.x; t < 256u; t += NT) {
    const uint32_t i0 = t & 0xFu;
    const uint32_t i1 = t >> 4;
    const uint16_t c0 = has_cb4 ? cb4[base + i0] : kGauss4[i0];
    const uint16_t c1 = has_cb4 ? cb4[base + i1] : kGauss4[i1];
    lds_i4[t] = static_cast<uint32_t>(c0) | (static_cast<uint32_t>(c1) << 16);
  }
  __syncthreads();
}

template <int NT>
__device__ __forceinline__ void init_lds_i2_1barrier(
    const int cb_idx, const uint16_t* __restrict__ cb2, const bool has_cb2,
    uint2* __restrict__ lds_i2) {
  static constexpr uint16_t kGauss2[4] = {0xbe0bu, 0xb73fu, 0x373fu, 0x3e0bu};
  const int64_t base = static_cast<int64_t>(cb_idx) * 4;
  #pragma unroll
  for (uint32_t t = threadIdx.x; t < 256u; t += NT) {
    const uint32_t c0 = has_cb2 ? cb2[base + (t & 3u)] : kGauss2[t & 3u];
    const uint32_t c1 =
        has_cb2 ? cb2[base + ((t >> 2) & 3u)] : kGauss2[(t >> 2) & 3u];
    const uint32_t c2 =
        has_cb2 ? cb2[base + ((t >> 4) & 3u)] : kGauss2[(t >> 4) & 3u];
    const uint32_t c3 =
        has_cb2 ? cb2[base + ((t >> 6) & 3u)] : kGauss2[(t >> 6) & 3u];
    lds_i2[t] = make_uint2(c0 | (c1 << 16), c2 | (c3 << 16));
  }
  __syncthreads();
}

__device__ __forceinline__ void decode_i3_4pairs(
    const uint32_t w16, const uint32_t s8, const uint32_t pos_lo,
    const uint32_t pos_hi, const uint32_t neg_lo, const uint32_t neg_hi,
    v2h& d0, v2h& d1, v2h& d2, v2h& d3) {
  d0 = as_v2h(decode_i3_pair(w16, s8, pos_lo, pos_hi, neg_lo, neg_hi));
  d1 =
      as_v2h(decode_i3_pair(w16 >> 4, s8 >> 2, pos_lo, pos_hi, neg_lo, neg_hi));
  d2 =
      as_v2h(decode_i3_pair(w16 >> 8, s8 >> 4, pos_lo, pos_hi, neg_lo, neg_hi));
  d3 = as_v2h(
      decode_i3_pair(w16 >> 12, s8 >> 6, pos_lo, pos_hi, neg_lo, neg_hi));
}

__device__ __forceinline__ void decode_i3_4pairs_lds(
    const uint32_t w16, const uint32_t s8, const uint32_t* __restrict__ lds_i3,
    v2h& d0, v2h& d1, v2h& d2, v2h& d3) {
  d0 = as_v2h(lds_i3[(w16 & 0xFu) | ((s8 & 3u) << 4)]);
  d1 = as_v2h(lds_i3[((w16 >> 4) & 0xFu) | (((s8 >> 2) & 3u) << 4)]);
  d2 = as_v2h(lds_i3[((w16 >> 8) & 0xFu) | (((s8 >> 4) & 3u) << 4)]);
  d3 = as_v2h(lds_i3[((w16 >> 12) & 0xFu) | (((s8 >> 6) & 3u) << 4)]);
}

// ---------------------------------------------------------------------------
// 4 & 5. Single-launch K-first coalesced Decode GEMM BM in {1, 2, 4, 8}:
//    64 threads (2 waves), 1 column/thread -> BN=64, ZERO wave-reduce,
//    ZERO atomics, ZERO-LDS INT3, 1-barrier INT4/INT2, SGPR broadcast A.
// ---------------------------------------------------------------------------
template <int BM>
__global__ void __launch_bounds__(kDecodeThreads) moe_gemm_v6_kernel(
    const __half* __restrict__ x_rot, const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ ntpp,
    const uint32_t* __restrict__ kcodes, const int32_t* __restrict__ bucket_off,
    const __half* __restrict__ row_scale, const int32_t* __restrict__ part_off,
    const uint16_t* __restrict__ row_id, const int32_t* __restrict__ width_off,
    const uint16_t* __restrict__ cb2, const int32_t* __restrict__ cb3_pack,
    const uint16_t* __restrict__ cb4, __half* __restrict__ out, const int pairs,
    const int num_experts, const int num_parts, const int rows_per_part,
    const int k, const bool has_cb2, const bool has_cb4) {
  __shared__ uint2 lds_lut[256];

  const int bid = blockIdx.x;
  if (bid * BM >= ntpp[0]) return;
  const int e = expert_ids[bid];
  const int tid = threadIdx.x;
  const int part = blockIdx.z;
  const int by = blockIdx.y;

  int32_t pids[BM];
  const uint4* xv4[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const int pid = sorted_ids[bid * BM + m];
    pids[m] = pid;
    xv4[m] = (pid >= 0 && pid < pairs)
                 ? reinterpret_cast<const uint4*>(x_rot +
                                                  static_cast<int64_t>(pid) * k)
                 : nullptr;
  }

  const int64_t out_stride = static_cast<int64_t>(num_parts) * rows_per_part;
  const int64_t out_part_off = static_cast<int64_t>(part) * rows_per_part;
  if (e < 0 || e >= num_experts) {
    if (by == 0) {
  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (xv4[m] != nullptr) {
          __half* dst =
              out + static_cast<int64_t>(pids[m]) * out_stride + out_part_off;
          for (int r = tid; r < rows_per_part; r += kDecodeThreads) {
            dst[r] = __float2half(0.0f);
          }
        }
      }
    }
    return;
  }

  const int cb_idx = e * num_parts + part;
  const int4 wo = reinterpret_cast<const int4*>(width_off)[cb_idx];
  const int4 bo = reinterpret_cast<const int4*>(bucket_off)[cb_idx];
  const int c3 = wo.y;
  const int c4 = wo.z - wo.y;
  const int c2 = wo.w - wo.z;
  const int t3 = (c3 + 63) >> 6;
  const int t4 = (c4 + 63) >> 6;
  const int t2 = (c2 + 63) >> 6;
  const int base_row = part_off[cb_idx];

  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  int grow = -1;
  if (by < t3) {
    const int n = by * 64 + tid;
    if (n >= c3) return;
    grow = base_row + n;
    const int c3_p = (c3 + 3) & ~3;
    const int ng = k / 32;
    const uint32_t* bp = kcodes + bo.x + n;
    const uint4 cbp = reinterpret_cast<const uint4*>(cb3_pack)[cb_idx];
    const uint32_t pos_lo = cbp.x, pos_hi = cbp.y, neg_lo = cbp.z,
                   neg_hi = cbp.w;
    auto acc_sub = [&](const uint32_t w16, const uint32_t s8, const int g4) {
      v2h d0, d1, d2, d3;
      decode_i3_4pairs(w16, s8, pos_lo, pos_hi, neg_lo, neg_hi, d0, d1, d2, d3);
  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (xv4[m] != nullptr) {
          const uint4 x4 = xv4[m][g4];
          float c = acc[m];
          c = __builtin_amdgcn_fdot2(d0, as_v2h(x4.x), c, false);
          c = __builtin_amdgcn_fdot2(d1, as_v2h(x4.y), c, false);
          c = __builtin_amdgcn_fdot2(d2, as_v2h(x4.z), c, false);
          c = __builtin_amdgcn_fdot2(d3, as_v2h(x4.w), c, false);
          acc[m] = c;
        }
      }
    };
    for (int g = 0; g < ng; ++g) {
      const uint32_t w0 = bp[0];
      const uint32_t w1 = bp[c3_p];
      const uint32_t s = bp[2 * c3_p];
      bp += 3 * c3_p;
      acc_sub(w0, s, g * 4 + 0);
      acc_sub(w0 >> 16, s >> 8, g * 4 + 1);
      acc_sub(w1, s >> 16, g * 4 + 2);
      acc_sub(w1 >> 16, s >> 24, g * 4 + 3);
    }
  } else if (by < t3 + t4) {
    uint32_t* lds_i4 = reinterpret_cast<uint32_t*>(lds_lut);
    init_lds_i4_1barrier<kDecodeThreads>(cb_idx, cb4, has_cb4, lds_i4);
    const int n = (by - t3) * 64 + tid;
    if (n >= c4) return;
    grow = base_row + wo.y + n;
    const int c4_p = (c4 + 3) & ~3;
    const int nw = k / 8;
    const uint32_t* bp = kcodes + bo.y + n;
    for (int wi = 0; wi < nw; ++wi) {
      const uint32_t w = *bp;
      bp += c4_p;
      const v2h d0 = as_v2h(lds_i4[w & 0xFFu]);
      const v2h d1 = as_v2h(lds_i4[(w >> 8) & 0xFFu]);
      const v2h d2 = as_v2h(lds_i4[(w >> 16) & 0xFFu]);
      const v2h d3 = as_v2h(lds_i4[(w >> 24) & 0xFFu]);
  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (xv4[m] != nullptr) {
          const uint4 x4 = xv4[m][wi];
          float c = acc[m];
          c = __builtin_amdgcn_fdot2(d0, as_v2h(x4.x), c, false);
          c = __builtin_amdgcn_fdot2(d1, as_v2h(x4.y), c, false);
          c = __builtin_amdgcn_fdot2(d2, as_v2h(x4.z), c, false);
          c = __builtin_amdgcn_fdot2(d3, as_v2h(x4.w), c, false);
          acc[m] = c;
        }
      }
    }
  } else if (by < t3 + t4 + t2) {
    init_lds_i2_1barrier<kDecodeThreads>(cb_idx, cb2, has_cb2, lds_lut);
    const int n = (by - t3 - t4) * 64 + tid;
    if (n >= c2) return;
    grow = base_row + wo.z + n;
    const int c2_p = (c2 + 3) & ~3;
    const int nw = k / 16;
    const uint32_t* bp = kcodes + bo.z + n;
    for (int wi = 0; wi < nw; ++wi) {
      const uint32_t w = *bp;
      bp += c2_p;
      const uint2 a0 = lds_lut[w & 0xFFu];
      const uint2 a1 = lds_lut[(w >> 8) & 0xFFu];
      const uint2 a2 = lds_lut[(w >> 16) & 0xFFu];
      const uint2 a3 = lds_lut[(w >> 24) & 0xFFu];
  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (xv4[m] != nullptr) {
          const uint4 x0 = xv4[m][wi * 2 + 0];
          const uint4 x1 = xv4[m][wi * 2 + 1];
          float c = acc[m];
          c = __builtin_amdgcn_fdot2(as_v2h(a0.x), as_v2h(x0.x), c, false);
          c = __builtin_amdgcn_fdot2(as_v2h(a0.y), as_v2h(x0.y), c, false);
          c = __builtin_amdgcn_fdot2(as_v2h(a1.x), as_v2h(x0.z), c, false);
          c = __builtin_amdgcn_fdot2(as_v2h(a1.y), as_v2h(x0.w), c, false);
          c = __builtin_amdgcn_fdot2(as_v2h(a2.x), as_v2h(x1.x), c, false);
          c = __builtin_amdgcn_fdot2(as_v2h(a2.y), as_v2h(x1.y), c, false);
          c = __builtin_amdgcn_fdot2(as_v2h(a3.x), as_v2h(x1.z), c, false);
          c = __builtin_amdgcn_fdot2(as_v2h(a3.y), as_v2h(x1.w), c, false);
          acc[m] = c;
        }
      }
    }
  } else {
    return;
  }

  const float sc = __half2float(row_scale[grow]);
  const int64_t dst_col = out_part_off + row_id[grow];
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (xv4[m] != nullptr) {
      out[static_cast<int64_t>(pids[m]) * out_stride + dst_col] =
          __float2half_rn(acc[m] * sc);
    }
  }
}

// ---------------------------------------------------------------------------
// 5b. Intra-CTA Split-K vectorized K-first Decode GEMM for BM in {1, 2, 4}:
//     NT = SPLIT_K * 32, BN = 128 (4 N-cols/lane, uint4 weight loads),
//     zero-LDS NB=3, zero global atomics, sh_kred[SPLIT_K][BM][4][32],
//     uint2 coalesced epilogue fast-path.
// ---------------------------------------------------------------------------
template <int BM, int SPLIT_K>
__global__ void __launch_bounds__(SPLIT_K * 32) moe_gemm_v8_splitk_kernel(
    const __half* __restrict__ x_rot, const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ ntpp,
    const uint32_t* __restrict__ kcodes, const int32_t* __restrict__ bucket_off,
    const __half* __restrict__ row_scale, const int32_t* __restrict__ part_off,
    const uint16_t* __restrict__ row_id, const int32_t* __restrict__ width_off,
    const uint16_t* __restrict__ cb2, const int32_t* __restrict__ cb3_pack,
    const uint16_t* __restrict__ cb4, __half* __restrict__ out, const int pairs,
    const int num_experts, const int num_parts, const int rows_per_part,
    const int k, const bool has_cb2, const bool has_cb4) {
  constexpr int NT = SPLIT_K * 32;
  __shared__ uint2 lds_lut[256];
  __shared__ float sh_kred[SPLIT_K][BM][4][32];

  const int bid = blockIdx.x;
  if (bid * BM >= ntpp[0]) return;
  const int e = expert_ids[bid];
  const int tid = threadIdx.x;
  const int ks = tid >> 5;
  const int col = tid & 31;
  const int part = blockIdx.z;
  const int by = blockIdx.y;

  int32_t pids[BM];
  const uint4* xv4[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const int pid = sorted_ids[bid * BM + m];
    pids[m] = pid;
    xv4[m] = (pid >= 0 && pid < pairs)
                 ? reinterpret_cast<const uint4*>(x_rot +
                                                  static_cast<int64_t>(pid) * k)
                 : nullptr;
  }

  const int64_t out_stride = static_cast<int64_t>(num_parts) * rows_per_part;
  const int64_t out_part_off = static_cast<int64_t>(part) * rows_per_part;
  if (e < 0 || e >= num_experts) {
    if (by == 0) {
  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (xv4[m] != nullptr) {
          __half* dst =
              out + static_cast<int64_t>(pids[m]) * out_stride + out_part_off;
          for (int r = tid; r < rows_per_part; r += NT) {
            dst[r] = __float2half(0.0f);
          }
        }
      }
    }
    return;
  }

  const int cb_idx = e * num_parts + part;
  const int4 wo = reinterpret_cast<const int4*>(width_off)[cb_idx];
  const int4 bo = reinterpret_cast<const int4*>(bucket_off)[cb_idx];
  const int c3 = wo.y;
  const int c4 = wo.z - wo.y;
  const int c2 = wo.w - wo.z;
  const int t3 = (c3 + 127) >> 7;
  const int t4 = (c4 + 127) >> 7;
  const int t2 = (c2 + 127) >> 7;
  if (by >= t3 + t4 + t2) return;
  const int base_row = part_off[cb_idx];

  float acc[BM][4];
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
  #pragma unroll
    for (int j = 0; j < 4; ++j) acc[m][j] = 0.0f;
  }

  int b_start = 0, b_count = 0, n = 0;
  bool valid = false;
  if (by < t3) {
    b_start = 0;
    b_count = c3;
    n = by * 128 + col * 4;
    valid = n < c3;
    if (valid) {
      const int c3_p = (c3 + 3) & ~3;
      const int ng = k / 32;
      const int g0 = (ng * ks) / SPLIT_K;
      const int g1 = (ng * (ks + 1)) / SPLIT_K;
      const uint32_t* bp =
          kcodes + bo.x + n + static_cast<int64_t>(g0) * 3 * c3_p;
      const uint4 cbp = reinterpret_cast<const uint4*>(cb3_pack)[cb_idx];
      const uint32_t pos_lo = cbp.x, pos_hi = cbp.y, neg_lo = cbp.z,
                     neg_hi = cbp.w;
      for (int g = g0; g < g1; ++g) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(bp);
        const uint4 w1 = *reinterpret_cast<const uint4*>(bp + c3_p);
        const uint4 ws = *reinterpret_cast<const uint4*>(bp + 2 * c3_p);
        bp += 3 * c3_p;
        const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
        const uint32_t w1a[4] = {w1.x, w1.y, w1.z, w1.w};
        const uint32_t wsa[4] = {ws.x, ws.y, ws.z, ws.w};
  #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          v2h dq[4][4];
          const int sh_w = (sub & 1) * 16;
          const int sh_s = sub * 8;
  #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t ww = (sub < 2) ? w0a[j] : w1a[j];
            decode_i3_4pairs(ww >> sh_w, wsa[j] >> sh_s, pos_lo, pos_hi, neg_lo,
                             neg_hi, dq[j][0], dq[j][1], dq[j][2], dq[j][3]);
          }
          const int g4 = g * 4 + sub;
  #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (xv4[m] != nullptr) {
              const uint4 x4 = xv4[m][g4];
  #pragma unroll
              for (int j = 0; j < 4; ++j) {
                float c = acc[m][j];
                c = __builtin_amdgcn_fdot2(dq[j][0], as_v2h(x4.x), c, false);
                c = __builtin_amdgcn_fdot2(dq[j][1], as_v2h(x4.y), c, false);
                c = __builtin_amdgcn_fdot2(dq[j][2], as_v2h(x4.z), c, false);
                c = __builtin_amdgcn_fdot2(dq[j][3], as_v2h(x4.w), c, false);
                acc[m][j] = c;
              }
            }
          }
        }
      }
    }
  } else if (by < t3 + t4) {
    uint32_t* lds_i4 = reinterpret_cast<uint32_t*>(lds_lut);
    init_lds_i4_1barrier<NT>(cb_idx, cb4, has_cb4, lds_i4);
    b_start = wo.y;
    b_count = c4;
    n = (by - t3) * 128 + col * 4;
    valid = n < c4;
    if (valid) {
      const int c4_p = (c4 + 3) & ~3;
      const int nw = k / 8;
      const int w0 = (nw * ks) / SPLIT_K;
      const int w1 = (nw * (ks + 1)) / SPLIT_K;
      const uint32_t* bp = kcodes + bo.y + n + static_cast<int64_t>(w0) * c4_p;
      for (int wi = w0; wi < w1; ++wi) {
        const uint4 w = *reinterpret_cast<const uint4*>(bp);
        bp += c4_p;
        const uint32_t wa[4] = {w.x, w.y, w.z, w.w};
        v2h dq[4][4];
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t wv = wa[j];
          dq[j][0] = as_v2h(lds_i4[wv & 0xFFu]);
          dq[j][1] = as_v2h(lds_i4[(wv >> 8) & 0xFFu]);
          dq[j][2] = as_v2h(lds_i4[(wv >> 16) & 0xFFu]);
          dq[j][3] = as_v2h(lds_i4[(wv >> 24) & 0xFFu]);
        }
  #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (xv4[m] != nullptr) {
            const uint4 x4 = xv4[m][wi];
  #pragma unroll
            for (int j = 0; j < 4; ++j) {
              float c = acc[m][j];
              c = __builtin_amdgcn_fdot2(dq[j][0], as_v2h(x4.x), c, false);
              c = __builtin_amdgcn_fdot2(dq[j][1], as_v2h(x4.y), c, false);
              c = __builtin_amdgcn_fdot2(dq[j][2], as_v2h(x4.z), c, false);
              c = __builtin_amdgcn_fdot2(dq[j][3], as_v2h(x4.w), c, false);
              acc[m][j] = c;
            }
          }
        }
      }
    }
  } else {
    init_lds_i2_1barrier<NT>(cb_idx, cb2, has_cb2, lds_lut);
    b_start = wo.z;
    b_count = c2;
    n = (by - t3 - t4) * 128 + col * 4;
    valid = n < c2;
    if (valid) {
      const int c2_p = (c2 + 3) & ~3;
      const int nw = k / 16;
      const int w0 = (nw * ks) / SPLIT_K;
      const int w1 = (nw * (ks + 1)) / SPLIT_K;
      const uint32_t* bp = kcodes + bo.z + n + static_cast<int64_t>(w0) * c2_p;
      for (int wi = w0; wi < w1; ++wi) {
        const uint4 w = *reinterpret_cast<const uint4*>(bp);
        bp += c2_p;
        const uint32_t wa[4] = {w.x, w.y, w.z, w.w};
  #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          v2h dq[4][4];
          const int sh_w = sub * 16;
  #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t w16 = wa[j] >> sh_w;
            const uint2 p0 = lds_lut[w16 & 0xFFu];
            const uint2 p1 = lds_lut[(w16 >> 8) & 0xFFu];
            dq[j][0] = as_v2h(p0.x);
            dq[j][1] = as_v2h(p0.y);
            dq[j][2] = as_v2h(p1.x);
            dq[j][3] = as_v2h(p1.y);
          }
          const int xi = wi * 2 + sub;
  #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (xv4[m] != nullptr) {
              const uint4 x4 = xv4[m][xi];
  #pragma unroll
              for (int j = 0; j < 4; ++j) {
                float c = acc[m][j];
                c = __builtin_amdgcn_fdot2(dq[j][0], as_v2h(x4.x), c, false);
                c = __builtin_amdgcn_fdot2(dq[j][1], as_v2h(x4.y), c, false);
                c = __builtin_amdgcn_fdot2(dq[j][2], as_v2h(x4.z), c, false);
                c = __builtin_amdgcn_fdot2(dq[j][3], as_v2h(x4.w), c, false);
                acc[m][j] = c;
              }
            }
          }
        }
      }
    }
  }

  #pragma unroll
  for (int m = 0; m < BM; ++m) {
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      sh_kred[ks][m][j][col] = acc[m][j];
    }
  }
  __syncthreads();
  if (ks != 0 || !valid) return;

  float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int64_t dst_col[4] = {0, 0, 0, 0};
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (n + j < b_count) {
      const int grow = base_row + b_start + n + j;
      sc[j] = __half2float(row_scale[grow]);
      dst_col[j] = out_part_off + row_id[grow];
    }
  }
  const bool contig4 =
      (n + 3 < b_count) && ((out_stride & 3) == 0) && ((dst_col[0] & 3) == 0) &&
      (dst_col[1] == dst_col[0] + 1) && (dst_col[2] == dst_col[0] + 2) &&
      (dst_col[3] == dst_col[0] + 3);
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (xv4[m] != nullptr) {
      float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  #pragma unroll
      for (int s = 0; s < SPLIT_K; ++s) {
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          sum[j] += sh_kred[s][m][j][col];
        }
      }
      const int64_t row_off = static_cast<int64_t>(pids[m]) * out_stride;
      if (contig4) {
        const __half2 h01 = __halves2half2(__float2half_rn(sum[0] * sc[0]),
                                           __float2half_rn(sum[1] * sc[1]));
        const __half2 h23 = __halves2half2(__float2half_rn(sum[2] * sc[2]),
                                           __float2half_rn(sum[3] * sc[3]));
        uint2 u;
        u.x = __builtin_bit_cast(uint32_t, h01);
        u.y = __builtin_bit_cast(uint32_t, h23);
        *reinterpret_cast<uint2*>(out + row_off + dst_col[0]) = u;
      } else {
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (n + j < b_count) {
            out[row_off + dst_col[j]] = __float2half_rn(sum[j] * sc[j]);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 6. Single-launch K-first coalesced A-in-LDS prefill MoE GEMM with weight
//    prefetch & lds_i3[64]: BM=32, NT=64 -> BN=256 (4 N-cols/thread), KC=64
//    double-buffered LDS A (10368 B total -> 6 CTAs/CU = 12 waves/CU).
// ---------------------------------------------------------------------------
template <int NB>
__device__ __forceinline__ void prefill_v9_loop(
    const __half* __restrict__ x_rot,
    __half (&lds_a)[2][kPrefillBM * kPrefillKC],
    const uint32_t* __restrict__ bp, const int b_pad, const int k,
    const int nchunks, const int nrg, const bool active, const int* soff,
    const int* loff, const bool* sval, const uint32_t* __restrict__ lds_i4,
    const uint2* __restrict__ lds_i2, uint4 pw0, uint4 pw1, uint4 pws,
    float (&acc)[kPrefillBM][4]) {
  constexpr int kCPR = kPrefillKC / 8;                   // 8 uint4s/row
  constexpr int kNS = (kPrefillBM * kCPR) / kPrefillNT;  // 4 uint4s/thread
  const int total_groups =
      (NB == 3) ? (k / 32) : ((NB == 4) ? (k / 8) : (k / 16));

  auto fma_group = [&](v2h(&dq)[4][4], const __half* cur, int k_off) {
  #pragma unroll
    for (int rg = 0; rg < 4; ++rg) {
      if (rg < nrg) {
  #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
          const int m = rg * 8 + mi;
          const uint4 av =
              *reinterpret_cast<const uint4*>(cur + m * kPrefillKC + k_off);
          const v2h a0 = as_v2h(av.x), a1 = as_v2h(av.y), a2 = as_v2h(av.z),
                    a3 = as_v2h(av.w);
  #pragma unroll
          for (int j = 0; j < 4; ++j) {
            float c = acc[m][j];
            c = __builtin_amdgcn_fdot2(dq[j][0], a0, c, false);
            c = __builtin_amdgcn_fdot2(dq[j][1], a1, c, false);
            c = __builtin_amdgcn_fdot2(dq[j][2], a2, c, false);
            c = __builtin_amdgcn_fdot2(dq[j][3], a3, c, false);
            acc[m][j] = c;
          }
        }
      }
    }
  };

  uint4 sreg[kNS];
  for (int ck = 0; ck < nchunks; ++ck) {
    if (ck + 1 < nchunks) {
      const int kn = (ck + 1) * kPrefillKC;
  #pragma unroll
      for (int i = 0; i < kNS; ++i) {
        sreg[i] = sval[i]
                      ? *reinterpret_cast<const uint4*>(x_rot + soff[i] + kn)
                      : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    const __half* cur = &lds_a[ck & 1][0];
    if (active) {
      if constexpr (NB == 3) {
  #pragma unroll 1
        for (int g = 0; g < 2; ++g) {
          const uint4 w0 = pw0, w1 = pw1, ws = pws;
          const int gn = ck * 2 + g + 1;
          if (gn < total_groups) {
            const uint32_t* bp_n = bp + static_cast<int64_t>(gn) * (3 * b_pad);
            pw0 = *reinterpret_cast<const uint4*>(bp_n);
            pw1 = *reinterpret_cast<const uint4*>(bp_n + b_pad);
            pws = *reinterpret_cast<const uint4*>(bp_n + 2 * b_pad);
          }
          const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
          const uint32_t w1a[4] = {w1.x, w1.y, w1.z, w1.w};
          const uint32_t wsa[4] = {ws.x, ws.y, ws.z, ws.w};
  #pragma unroll 1
          for (int sub = 0; sub < 4; ++sub) {
            v2h dq[4][4];
            const int sh_w = (sub & 1) * 16;
            const int sh_s = sub * 8;
  #pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint32_t ww = (sub < 2) ? w0a[j] : w1a[j];
              decode_i3_4pairs_lds(ww >> sh_w, wsa[j] >> sh_s, lds_i4, dq[j][0],
                                   dq[j][1], dq[j][2], dq[j][3]);
            }
            fma_group(dq, cur, g * 32 + sub * 8);
          }
        }
      } else if constexpr (NB == 4) {
  #pragma unroll 1
        for (int wi = 0; wi < 8; ++wi) {
          const uint4 w = pw0;
          const int wn = ck * 8 + wi + 1;
          if (wn < total_groups) {
            pw0 = *reinterpret_cast<const uint4*>(
                bp + static_cast<int64_t>(wn) * b_pad);
          }
          const uint32_t wa[4] = {w.x, w.y, w.z, w.w};
          v2h dq[4][4];
  #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t wv = wa[j];
            dq[j][0] = as_v2h(lds_i4[wv & 0xFFu]);
            dq[j][1] = as_v2h(lds_i4[(wv >> 8) & 0xFFu]);
            dq[j][2] = as_v2h(lds_i4[(wv >> 16) & 0xFFu]);
            dq[j][3] = as_v2h(lds_i4[(wv >> 24) & 0xFFu]);
          }
          fma_group(dq, cur, wi * 8);
        }
      } else {
  #pragma unroll 1
        for (int wi = 0; wi < 4; ++wi) {
          const uint4 w = pw0;
          const int wn = ck * 4 + wi + 1;
          if (wn < total_groups) {
            pw0 = *reinterpret_cast<const uint4*>(
                bp + static_cast<int64_t>(wn) * b_pad);
          }
          const uint32_t wa[4] = {w.x, w.y, w.z, w.w};
  #pragma unroll 1
          for (int sub = 0; sub < 2; ++sub) {
            v2h dq[4][4];
            const int sh_w = sub * 16;
  #pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint32_t w16 = wa[j] >> sh_w;
              const uint2 p0 = lds_i2[w16 & 0xFFu];
              const uint2 p1 = lds_i2[(w16 >> 8) & 0xFFu];
              dq[j][0] = as_v2h(p0.x);
              dq[j][1] = as_v2h(p0.y);
              dq[j][2] = as_v2h(p1.x);
              dq[j][3] = as_v2h(p1.y);
            }
            fma_group(dq, cur, wi * 16 + sub * 8);
          }
        }
      }
    }
    if (ck + 1 < nchunks) {
      __half* nxt = &lds_a[(ck + 1) & 1][0];
  #pragma unroll
      for (int i = 0; i < kNS; ++i) {
        *reinterpret_cast<uint4*>(nxt + loff[i]) = sreg[i];
      }
      __syncthreads();
    }
  }
}

__global__ void __launch_bounds__(kPrefillNT) moe_prefill_v9_kernel(
    const __half* __restrict__ x_rot, const int32_t* __restrict__ sorted_ids,
    const int4* __restrict__ cta_info, const uint32_t* __restrict__ kcodes,
    const int32_t* __restrict__ bucket_off,
    const __half* __restrict__ row_scale, const int32_t* __restrict__ part_off,
    const uint16_t* __restrict__ row_id, const int32_t* __restrict__ width_off,
    const uint16_t* __restrict__ cb2, const int32_t* __restrict__ cb3_pack,
    const uint16_t* __restrict__ cb4, __half* __restrict__ out, const int pairs,
    const int num_experts, const int num_parts, const int rows_per_part,
    const int k, const bool has_cb2, const bool has_cb4) {
  constexpr int kCPR = kPrefillKC / 8;                   // 8 uint4s/row
  constexpr int kNS = (kPrefillBM * kCPR) / kPrefillNT;  // 4 uint4s/thread
  __shared__
      __attribute__((aligned(16))) __half lds_a[2][kPrefillBM * kPrefillKC];
  __shared__ int sh_id[kPrefillBM];
  __shared__ uint2 lds_lut[256];

  const int4 ci = cta_info[blockIdx.x];
  if (ci.z <= 0 || ci.x < 0 || ci.x >= num_experts) return;
  const int e = ci.x;
  const int part = blockIdx.z;
  const int cb_idx = e * num_parts + part;
  const int4 wo = reinterpret_cast<const int4*>(width_off)[cb_idx];
  const int4 bo = reinterpret_cast<const int4*>(bucket_off)[cb_idx];
  const int c3 = wo.y;
  const int c4 = wo.z - wo.y;
  const int c2 = wo.w - wo.z;
  const int t3 = (c3 + 255) >> 8;
  const int t4 = (c4 + 255) >> 8;
  const int t2 = (c2 + 255) >> 8;
  const int by = static_cast<int>(blockIdx.y);
  if (by >= t3 + t4 + t2) return;

  int mode, local_tile, b_start, b_count, kbase_off;
  if (by < t3) {
    mode = 0;
    local_tile = by;
    b_start = 0;
    b_count = c3;
    kbase_off = bo.x;
  } else if (by < t3 + t4) {
    mode = 1;
    local_tile = by - t3;
    b_start = wo.y;
    b_count = c4;
    kbase_off = bo.y;
  } else {
    mode = 2;
    local_tile = by - t3 - t4;
    b_start = wo.z;
    b_count = c2;
    kbase_off = bo.z;
  }

  const int tid = threadIdx.x;
  if (tid < kPrefillBM) {
    const int pid = (tid < ci.z) ? sorted_ids[ci.y + tid] : -1;
    sh_id[tid] = (pid >= 0 && pid < pairs) ? pid : -1;
  }
  uint32_t* lds_i4 = reinterpret_cast<uint32_t*>(lds_lut);
  if (mode == 1) {
    init_lds_i4_1barrier<kPrefillNT>(cb_idx, cb4, has_cb4, lds_i4);
  } else if (mode == 2) {
    init_lds_i2_1barrier<kPrefillNT>(cb_idx, cb2, has_cb2, lds_lut);
  } else {
    const uint4 cbp = reinterpret_cast<const uint4*>(cb3_pack)[cb_idx];
    lds_i4[tid] =
        decode_i3_pair(tid & 0xFu, tid >> 4, cbp.x, cbp.y, cbp.z, cbp.w);
    __syncthreads();
  }

  const int nrg = __builtin_amdgcn_readfirstlane((ci.z + 7) >> 3);
  const int nrows = min(kPrefillBM, nrg * 8);

  int soff[kNS], loff[kNS];
  bool sval[kNS];
  #pragma unroll
  for (int i = 0; i < kNS; ++i) {
    const int q = tid + i * kPrefillNT;
    const int r = q / kCPR;
    const int ch = q - r * kCPR;
    const int pid = sh_id[r];
    sval[i] = (pid >= 0) && (r < nrows);
    soff[i] = sval[i] ? (pid * k + ch * 8) : 0;
    loff[i] = r * kPrefillKC + ch * 8;
  }

  uint4 sreg0[kNS];
  #pragma unroll
  for (int i = 0; i < kNS; ++i) {
    sreg0[i] = sval[i] ? *reinterpret_cast<const uint4*>(x_rot + soff[i])
                       : make_uint4(0u, 0u, 0u, 0u);
  }
  #pragma unroll
  for (int i = 0; i < kNS; ++i) {
    *reinterpret_cast<uint4*>(&lds_a[0][0] + loff[i]) = sreg0[i];
  }

  const int n = local_tile * kPrefillBN + tid * 4;
  const bool active = n < b_count;
  const int b_pad = (b_count + 3) & ~3;
  const int nchunks = k / kPrefillKC;
  const uint32_t* bp = kcodes + kbase_off + n;

  uint4 pw0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pw1 = pw0, pws = pw0;
  if (active) {
    pw0 = *reinterpret_cast<const uint4*>(bp);
    if (mode == 0) {
      pw1 = *reinterpret_cast<const uint4*>(bp + b_pad);
      pws = *reinterpret_cast<const uint4*>(bp + 2 * b_pad);
    }
  }
  __syncthreads();

  float acc[kPrefillBM][4];
  #pragma unroll
  for (int m = 0; m < kPrefillBM; ++m) {
  #pragma unroll
    for (int j = 0; j < 4; ++j) acc[m][j] = 0.0f;
  }

  if (mode == 0) {
    prefill_v9_loop<3>(x_rot, lds_a, bp, b_pad, k, nchunks, nrg, active, soff,
                       loff, sval, lds_i4, lds_lut, pw0, pw1, pws, acc);
  } else if (mode == 1) {
    prefill_v9_loop<4>(x_rot, lds_a, bp, b_pad, k, nchunks, nrg, active, soff,
                       loff, sval, lds_i4, lds_lut, pw0, pw1, pws, acc);
  } else {
    prefill_v9_loop<2>(x_rot, lds_a, bp, b_pad, k, nchunks, nrg, active, soff,
                       loff, sval, lds_i4, lds_lut, pw0, pw1, pws, acc);
  }

  if (!active) return;
  const int base_row = part_off[cb_idx];
  const int64_t out_stride = static_cast<int64_t>(num_parts) * rows_per_part;
  const int64_t out_part_off = static_cast<int64_t>(part) * rows_per_part;
  float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int64_t dst_col[4] = {0, 0, 0, 0};
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (n + j < b_count) {
      const int grow = base_row + b_start + n + j;
      sc[j] = __half2float(row_scale[grow]);
      dst_col[j] = out_part_off + row_id[grow];
    }
  }
  const bool contig4 =
      (n + 3 < b_count) && ((out_stride & 3) == 0) && ((dst_col[0] & 3) == 0) &&
      (dst_col[1] == dst_col[0] + 1) && (dst_col[2] == dst_col[0] + 2) &&
      (dst_col[3] == dst_col[0] + 3);
  #pragma unroll
  for (int rg = 0; rg < 4; ++rg) {
    if (rg < nrg) {
  #pragma unroll
      for (int mi = 0; mi < 8; ++mi) {
        const int m = rg * 8 + mi;
        const int pid = sh_id[m];
        if (pid >= 0) {
          const int64_t row_off = static_cast<int64_t>(pid) * out_stride;
          if (contig4) {
            const __half2 h01 =
                __halves2half2(__float2half_rn(acc[m][0] * sc[0]),
                               __float2half_rn(acc[m][1] * sc[1]));
            const __half2 h23 =
                __halves2half2(__float2half_rn(acc[m][2] * sc[2]),
                               __float2half_rn(acc[m][3] * sc[3]));
            uint2 u;
            u.x = __builtin_bit_cast(uint32_t, h01);
            u.y = __builtin_bit_cast(uint32_t, h23);
            *reinterpret_cast<uint2*>(out + row_off + dst_col[0]) = u;
          } else {
  #pragma unroll
            for (int j = 0; j < 4; ++j) {
              if (n + j < b_count) {
                out[row_off + dst_col[j]] = __float2half_rn(acc[m][j] * sc[j]);
              }
            }
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 7. Deterministic ascending-k fp32 top-k weighted sum -> fp16 output (32t/CTA)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kReduceThreads)
    moe_reduce_v4_kernel(const __half* __restrict__ rows,
                         const float* __restrict__ topk_w,
                         const int32_t* __restrict__ expert_ids_flat,
                         __half* __restrict__ out, const int T, const int top_k,
                         const int H) {
  const int tid = blockIdx.x * kReduceThreads + threadIdx.x;
  const int h4 = tid * 4;
  const int t = blockIdx.y;
  if (t >= T || h4 >= H) return;

  const __half* base_rows = rows + static_cast<int64_t>(t) * top_k * H + h4;
  const float* tw = topk_w + static_cast<int64_t>(t) * top_k;
  const int32_t* eid_t =
      (expert_ids_flat != nullptr)
          ? (expert_ids_flat + static_cast<int64_t>(t) * top_k)
          : nullptr;

  if (h4 + 3 < H) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int j = 0; j < top_k; ++j) {
      if (eid_t != nullptr && eid_t[j] < 0) continue;
      const float w = tw[j];
      const uint2 rv = *reinterpret_cast<const uint2*>(
          base_rows + static_cast<int64_t>(j) * H);
      const v2h h01 = as_v2h(rv.x);
      const v2h h23 = as_v2h(rv.y);
      a0 += static_cast<float>(h01[0]) * w;
      a1 += static_cast<float>(h01[1]) * w;
      a2 += static_cast<float>(h23[0]) * w;
      a3 += static_cast<float>(h23[1]) * w;
    }
    const __half2 o01 =
        __halves2half2(__float2half_rn(a0), __float2half_rn(a1));
    const __half2 o23 =
        __halves2half2(__float2half_rn(a2), __float2half_rn(a3));
    uint2 packed;
    packed.x = __builtin_bit_cast(uint32_t, o01);
    packed.y = __builtin_bit_cast(uint32_t, o23);
    *reinterpret_cast<uint2*>(out + static_cast<int64_t>(t) * H + h4) = packed;
  } else {
    for (int c = 0; c < H - h4; ++c) {
      float acc = 0.0f;
      for (int j = 0; j < top_k; ++j) {
        if (eid_t != nullptr && eid_t[j] < 0) continue;
        acc += __half2float(base_rows[static_cast<int64_t>(j) * H + c]) * tw[j];
      }
      out[static_cast<int64_t>(t) * H + h4 + c] = __float2half_rn(acc);
    }
  }
}

__global__ void __launch_bounds__(kReduceThreads)
    moe_reduce_v4_vec8_kernel(const __half* __restrict__ rows,
                              const float* __restrict__ topk_w,
                              const int32_t* __restrict__ expert_ids_flat,
                              __half* __restrict__ out, const int T,
                              const int top_k, const int H) {
  const int tid = blockIdx.x * kReduceThreads + threadIdx.x;
  const int h8 = tid * 8;
  const int t = blockIdx.y;
  if (t >= T || h8 >= H) return;

  const __half* base_rows = rows + static_cast<int64_t>(t) * top_k * H + h8;
  const float* tw = topk_w + static_cast<int64_t>(t) * top_k;
  const int32_t* eid_t =
      (expert_ids_flat != nullptr)
          ? (expert_ids_flat + static_cast<int64_t>(t) * top_k)
          : nullptr;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (int j = 0; j < top_k; ++j) {
    if (eid_t != nullptr && eid_t[j] < 0) continue;
    const float w = tw[j];
    const uint4 rv = *reinterpret_cast<const uint4*>(
        base_rows + static_cast<int64_t>(j) * H);
    const v2h h01 = as_v2h(rv.x);
    const v2h h23 = as_v2h(rv.y);
    const v2h h45 = as_v2h(rv.z);
    const v2h h67 = as_v2h(rv.w);
    a0 += static_cast<float>(h01[0]) * w;
    a1 += static_cast<float>(h01[1]) * w;
    a2 += static_cast<float>(h23[0]) * w;
    a3 += static_cast<float>(h23[1]) * w;
    a4 += static_cast<float>(h45[0]) * w;
    a5 += static_cast<float>(h45[1]) * w;
    a6 += static_cast<float>(h67[0]) * w;
    a7 += static_cast<float>(h67[1]) * w;
  }
  uint4 packed;
  packed.x = __builtin_bit_cast(
      uint32_t, __halves2half2(__float2half_rn(a0), __float2half_rn(a1)));
  packed.y = __builtin_bit_cast(
      uint32_t, __halves2half2(__float2half_rn(a2), __float2half_rn(a3)));
  packed.z = __builtin_bit_cast(
      uint32_t, __halves2half2(__float2half_rn(a4), __float2half_rn(a5)));
  packed.w = __builtin_bit_cast(
      uint32_t, __halves2half2(__float2half_rn(a6), __float2half_rn(a7)));
  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(t) * H + h8) = packed;
}

// ---------------------------------------------------------------------------
// 8. A8 sdot4 Kernels (per-token symmetric int8 FWHT-128 + byte-lane unpack)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void unpack_i3_blane_lo(const uint32_t w0,
                                                   const uint32_t w1,
                                                   const uint32_t cb3_lo,
                                                   const uint32_t cb3_hi,
                                                   uint32_t& q0, uint32_t& q1,
                                                   uint32_t& q2, uint32_t& q3) {
  q0 = __builtin_amdgcn_perm(cb3_hi, cb3_lo, w0 & 0x07070707u);
  q1 = __builtin_amdgcn_perm(cb3_hi, cb3_lo, (w0 >> 3) & 0x07070707u);
  q2 = __builtin_amdgcn_perm(
      cb3_hi, cb3_lo, ((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u));
  q3 = __builtin_amdgcn_perm(cb3_hi, cb3_lo, (w1 >> 1) & 0x07070707u);
}

__device__ __forceinline__ void unpack_i3_blane_hi(const uint32_t w1,
                                                   const uint32_t w2,
                                                   const uint32_t cb3_lo,
                                                   const uint32_t cb3_hi,
                                                   uint32_t& q4, uint32_t& q5,
                                                   uint32_t& q6, uint32_t& q7) {
  q4 = __builtin_amdgcn_perm(cb3_hi, cb3_lo, (w1 >> 4) & 0x07070707u);
  q5 = __builtin_amdgcn_perm(
      cb3_hi, cb3_lo, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u));
  q6 = __builtin_amdgcn_perm(cb3_hi, cb3_lo, (w2 >> 2) & 0x07070707u);
  q7 = __builtin_amdgcn_perm(cb3_hi, cb3_lo, (w2 >> 5) & 0x07070707u);
}

template <int SH>
__device__ __forceinline__ uint32_t unpack_i4_blane(const uint32_t w,
                                                    const uint32_t cb0,
                                                    const uint32_t cb1,
                                                    const uint32_t cb2,
                                                    const uint32_t cb3) {
  const uint32_t z = w >> SH;
  const uint32_t idx = z & 0x07070707u;
  const uint32_t lo = __builtin_amdgcn_perm(cb1, cb0, idx);
  const uint32_t hi = __builtin_amdgcn_perm(cb3, cb2, idx);
  const uint32_t sel = ((z >> 1) & 0x04040404u) | 0x03020100u;
  return __builtin_amdgcn_perm(hi, lo, sel);
}

template <int SH>
__device__ __forceinline__ uint32_t unpack_i2_blane(const uint32_t w,
                                                    const uint32_t cb2) {
  return __builtin_amdgcn_perm(cb2, cb2, (w >> SH) & 0x03030303u);
}

__global__ void __launch_bounds__(kXformI8Threads)
    moe_transform_i8_kernel(const __half* __restrict__ x, const int64_t src_div,
                            const int32_t* __restrict__ expert_ids_flat,
                            const __half* __restrict__ inv_col_scale,
                            const int64_t col_off, const int64_t act_offset,
                            int8_t* __restrict__ out_i8,
                            float* __restrict__ out_sc, const int64_t R_out,
                            const int64_t act_len, const int64_t k_pad,
                            const bool has_eids, const bool has_inv_cs) {
  const int64_t row = blockIdx.x;
  if (row >= R_out) return;
  const int w = threadIdx.x / kWave;
  const int lane = threadIdx.x & (kWave - 1);
  const int tiles = static_cast<int>(k_pad / kTile);
  int8_t* row_out = out_i8 + row * k_pad;

  int32_t e = 0;
  if (has_eids) {
    e = expert_ids_flat[row];
    if (e < 0) {
      for (int t = w; t < tiles; t += kXformI8Waves) {
        *reinterpret_cast<uint32_t*>(row_out + t * kTile + lane * 4) = 0u;
      }
      if (threadIdx.x == 0) out_sc[row] = 0.0f;
      return;
    }
  }

  const __half* xp = x + (row / src_div) * act_len;
  const __half* sp_base =
      has_inv_cs ? (inv_col_scale + static_cast<int64_t>(e) * k_pad) : nullptr;

  auto load_tile = [&](int t, float& r0, float& r1, float& r2, float& r3) {
    const int64_t base_col = static_cast<int64_t>(t) * kTile + lane * 4;
    const __half* sp = (sp_base != nullptr) ? (sp_base + base_col) : nullptr;
    float v0, v1, v2, v3;
    if (act_offset == 0 && base_col + 3 < act_len) {
      const uint2 xv = *reinterpret_cast<const uint2*>(xp + base_col);
      const v2h x01 = as_v2h(xv.x);
      const v2h x23 = as_v2h(xv.y);
      v0 = static_cast<float>(x01[0]);
      v1 = static_cast<float>(x01[1]);
      v2 = static_cast<float>(x23[0]);
      v3 = static_cast<float>(x23[1]);
      if (sp != nullptr) {
        const uint2 iv = *reinterpret_cast<const uint2*>(sp);
        const v2h s01 = as_v2h(iv.x);
        const v2h s23 = as_v2h(iv.y);
        v0 *= static_cast<float>(s01[0]);
        v1 *= static_cast<float>(s01[1]);
        v2 *= static_cast<float>(s23[0]);
        v3 *= static_cast<float>(s23[1]);
      }
      const int64_t gcol = col_off + base_col;
      v0 = xor_sign(v0, pw_sbit(kSeedCol, gcol + 0));
      v1 = xor_sign(v1, pw_sbit(kSeedCol, gcol + 1));
      v2 = xor_sign(v2, pw_sbit(kSeedCol, gcol + 2));
      v3 = xor_sign(v3, pw_sbit(kSeedCol, gcol + 3));
    } else {
      float arr[4];
  #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int64_t local_c = base_col + j;
        const int64_t src_c = local_c - act_offset;
        float val = 0.0f;
        if (src_c >= 0 && src_c < act_len) {
          val = __half2float(xp[src_c]);
          if (sp != nullptr) val *= __half2float(sp[j]);
          val = xor_sign(val, pw_sbit(kSeedCol, col_off + local_c));
        }
        arr[j] = val;
      }
      v0 = arr[0];
      v1 = arr[1];
      v2 = arr[2];
      v3 = arr[3];
    }
    fwht128_wave32_regs(v0, v1, v2, v3, lane, r0, r1, r2, r3);
  };

  __shared__ float s_am[kXformI8Waves];
  float am = 0.0f;

  if (tiles <= 32) {
    float r[4][4];
    int n_owned = 0;
    for (int t = w; t < tiles; t += kXformI8Waves) {
      load_tile(t, r[n_owned][0], r[n_owned][1], r[n_owned][2], r[n_owned][3]);
      am = fmaxf(am, fmaxf(fmaxf(fabsf(r[n_owned][0]), fabsf(r[n_owned][1])),
                           fmaxf(fabsf(r[n_owned][2]), fabsf(r[n_owned][3]))));
      ++n_owned;
    }
  #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      am = fmaxf(am, __shfl_xor(am, off, kWave));
    }
    if (lane == 0) s_am[w] = am;
    __syncthreads();
    float tok_am = s_am[0];
  #pragma unroll
    for (int i = 1; i < kXformI8Waves; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    int idx = 0;
    for (int t = w; t < tiles; t += kXformI8Waves) {
      const int64_t base_col = static_cast<int64_t>(t) * kTile + lane * 4;
      *reinterpret_cast<uint32_t*>(row_out + base_col) =
          pack_i8x4_from_f(r[idx][0], r[idx][1], r[idx][2], r[idx][3], inv);
      ++idx;
    }
    if (threadIdx.x == 0) out_sc[row] = tok_am * (1.0f / 127.0f);
  } else {
    for (int t = w; t < tiles; t += kXformI8Waves) {
      float r0, r1, r2, r3;
      load_tile(t, r0, r1, r2, r3);
      am = fmaxf(
          am, fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
    }
  #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      am = fmaxf(am, __shfl_xor(am, off, kWave));
    }
    if (lane == 0) s_am[w] = am;
    __syncthreads();
    float tok_am = s_am[0];
  #pragma unroll
    for (int i = 1; i < kXformI8Waves; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    for (int t = w; t < tiles; t += kXformI8Waves) {
      float r0, r1, r2, r3;
      load_tile(t, r0, r1, r2, r3);
      const int64_t base_col = static_cast<int64_t>(t) * kTile + lane * 4;
      *reinterpret_cast<uint32_t*>(row_out + base_col) =
          pack_i8x4_from_f(r0, r1, r2, r3, inv);
    }
    if (threadIdx.x == 0) out_sc[row] = tok_am * (1.0f / 127.0f);
  }
}

template <int kActMode>
__global__ void __launch_bounds__(kXformI8Threads)
    moe_swiglu_transform_i8_kernel(
        const __half* __restrict__ gate_up,
        const int32_t* __restrict__ expert_ids_flat,
        const __half* __restrict__ inv_col_scale, const int64_t col_off,
        const int64_t act_offset, const float gate_softcap,
        const float up_softcap, int8_t* __restrict__ out_i8,
        float* __restrict__ out_sc, const int64_t P, const int64_t act_len,
        const int64_t k_pad, const bool has_inv_cs) {
  const int64_t p = blockIdx.x;
  if (p >= P) return;
  const int w = threadIdx.x / kWave;
  const int lane = threadIdx.x & (kWave - 1);
  const int tiles = static_cast<int>(k_pad / kTile);
  int8_t* row_out = out_i8 + p * k_pad;

  const int32_t e = expert_ids_flat[p];
  if (e < 0) {
    for (int t = w; t < tiles; t += kXformI8Waves) {
      *reinterpret_cast<uint32_t*>(row_out + t * kTile + lane * 4) = 0u;
    }
    if (threadIdx.x == 0) out_sc[p] = 0.0f;
    return;
  }

  const __half* gate_p = gate_up + p * (2 * act_len);
  const __half* up_p = gate_p + act_len;
  const __half* sp_base =
      has_inv_cs ? (inv_col_scale + static_cast<int64_t>(e) * k_pad) : nullptr;
  const float inv_gcap = (kActMode == 0) ? (1.0f / gate_softcap) : 0.0f;
  const float inv_ucap = (kActMode == 0) ? (1.0f / up_softcap) : 0.0f;

  auto swiglu_elem = [&](float g, float u) -> float {
    if constexpr (kActMode == 0) {
      const float g_sc = tanhf(g * inv_gcap) * gate_softcap;
      const float sig = 1.0f / (1.0f + __expf(-g));
      const float u_sc = tanhf(u * inv_ucap) * up_softcap;
      return __half2float(__float2half_rn(g_sc * sig * u_sc));
    } else if constexpr (kActMode == 1) {
      const float sig = 1.0f / (1.0f + __expf(-g));
      return __half2float(__float2half_rn(g * sig * u));
    } else {
      const float g_c = fminf(g, gate_softcap);
      const float sig = 1.0f / (1.0f + __expf(-g_c));
      const float u_c = fminf(fmaxf(u, -up_softcap), up_softcap);
      return __half2float(__float2half_rn(g_c * sig * u_c));
    }
  };

  auto load_tile = [&](int t, float& r0, float& r1, float& r2, float& r3) {
    const int64_t base_col = static_cast<int64_t>(t) * kTile + lane * 4;
    const __half* sp = (sp_base != nullptr) ? (sp_base + base_col) : nullptr;
    float v0, v1, v2, v3;
    if (act_offset == 0 && base_col + 3 < act_len) {
      const uint2 gv = *reinterpret_cast<const uint2*>(gate_p + base_col);
      const uint2 uv = *reinterpret_cast<const uint2*>(up_p + base_col);
      const v2h g01 = as_v2h(gv.x), g23 = as_v2h(gv.y);
      const v2h u01 = as_v2h(uv.x), u23 = as_v2h(uv.y);
      v0 = swiglu_elem(static_cast<float>(g01[0]), static_cast<float>(u01[0]));
      v1 = swiglu_elem(static_cast<float>(g01[1]), static_cast<float>(u01[1]));
      v2 = swiglu_elem(static_cast<float>(g23[0]), static_cast<float>(u23[0]));
      v3 = swiglu_elem(static_cast<float>(g23[1]), static_cast<float>(u23[1]));
      if (sp != nullptr) {
        const uint2 iv = *reinterpret_cast<const uint2*>(sp);
        const v2h s01 = as_v2h(iv.x), s23 = as_v2h(iv.y);
        v0 *= static_cast<float>(s01[0]);
        v1 *= static_cast<float>(s01[1]);
        v2 *= static_cast<float>(s23[0]);
        v3 *= static_cast<float>(s23[1]);
      }
      const int64_t gcol = col_off + base_col;
      v0 = xor_sign(v0, pw_sbit(kSeedCol, gcol + 0));
      v1 = xor_sign(v1, pw_sbit(kSeedCol, gcol + 1));
      v2 = xor_sign(v2, pw_sbit(kSeedCol, gcol + 2));
      v3 = xor_sign(v3, pw_sbit(kSeedCol, gcol + 3));
    } else {
      float arr[4];
  #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int64_t local_c = base_col + j;
        const int64_t src_c = local_c - act_offset;
        float val = 0.0f;
        if (src_c >= 0 && src_c < act_len) {
          val = swiglu_elem(__half2float(gate_p[src_c]),
                            __half2float(up_p[src_c]));
          if (sp != nullptr) val *= __half2float(sp[j]);
          val = xor_sign(val, pw_sbit(kSeedCol, col_off + local_c));
        }
        arr[j] = val;
      }
      v0 = arr[0];
      v1 = arr[1];
      v2 = arr[2];
      v3 = arr[3];
    }
    fwht128_wave32_regs(v0, v1, v2, v3, lane, r0, r1, r2, r3);
  };

  __shared__ float s_am[kXformI8Waves];
  float am = 0.0f;

  if (tiles <= 32) {
    float r[4][4];
    int n_owned = 0;
    for (int t = w; t < tiles; t += kXformI8Waves) {
      load_tile(t, r[n_owned][0], r[n_owned][1], r[n_owned][2], r[n_owned][3]);
      am = fmaxf(am, fmaxf(fmaxf(fabsf(r[n_owned][0]), fabsf(r[n_owned][1])),
                           fmaxf(fabsf(r[n_owned][2]), fabsf(r[n_owned][3]))));
      ++n_owned;
    }
  #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      am = fmaxf(am, __shfl_xor(am, off, kWave));
    }
    if (lane == 0) s_am[w] = am;
    __syncthreads();
    float tok_am = s_am[0];
  #pragma unroll
    for (int i = 1; i < kXformI8Waves; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    int idx = 0;
    for (int t = w; t < tiles; t += kXformI8Waves) {
      const int64_t base_col = static_cast<int64_t>(t) * kTile + lane * 4;
      *reinterpret_cast<uint32_t*>(row_out + base_col) =
          pack_i8x4_from_f(r[idx][0], r[idx][1], r[idx][2], r[idx][3], inv);
      ++idx;
    }
    if (threadIdx.x == 0) out_sc[p] = tok_am * (1.0f / 127.0f);
  } else {
    for (int t = w; t < tiles; t += kXformI8Waves) {
      float r0, r1, r2, r3;
      load_tile(t, r0, r1, r2, r3);
      am = fmaxf(
          am, fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
    }
  #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      am = fmaxf(am, __shfl_xor(am, off, kWave));
    }
    if (lane == 0) s_am[w] = am;
    __syncthreads();
    float tok_am = s_am[0];
  #pragma unroll
    for (int i = 1; i < kXformI8Waves; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    for (int t = w; t < tiles; t += kXformI8Waves) {
      float r0, r1, r2, r3;
      load_tile(t, r0, r1, r2, r3);
      const int64_t base_col = static_cast<int64_t>(t) * kTile + lane * 4;
      *reinterpret_cast<uint32_t*>(row_out + base_col) =
          pack_i8x4_from_f(r0, r1, r2, r3, inv);
    }
    if (threadIdx.x == 0) out_sc[p] = tok_am * (1.0f / 127.0f);
  }
}

template <int BM>
__global__ void __launch_bounds__(kDecodeThreads) moe_gemm_a8_v6_kernel(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const int x_src_div, const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ ntpp,
    const uint32_t* __restrict__ kcodes_i8,
    const int32_t* __restrict__ bucket_off,
    const float* __restrict__ row_scale_i8,
    const int32_t* __restrict__ part_off, const uint16_t* __restrict__ row_id,
    const int32_t* __restrict__ width_off, const int32_t* __restrict__ cb2_i8,
    const int32_t* __restrict__ cb3_i8, const int32_t* __restrict__ cb4_i8,
    __half* __restrict__ out, const int pairs, const int num_experts,
    const int num_parts, const int rows_per_part, const int k) {
  const int bid = blockIdx.x;
  if (bid * BM >= ntpp[0]) return;
  const int e = expert_ids[bid];
  const int tid = threadIdx.x;
  const int part = blockIdx.z;
  const int by = blockIdx.y;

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
    xap[m] = ok ? (x_i8 + static_cast<int64_t>(xid) * k) : nullptr;
  }

  const int64_t out_stride = static_cast<int64_t>(num_parts) * rows_per_part;
  const int64_t out_part_off = static_cast<int64_t>(part) * rows_per_part;
  if (e < 0 || e >= num_experts) {
    if (by == 0) {
  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (xap[m] != nullptr) {
          __half* dst =
              out + static_cast<int64_t>(pids[m]) * out_stride + out_part_off;
          for (int r = tid; r < rows_per_part; r += kDecodeThreads) {
            dst[r] = __float2half(0.0f);
          }
        }
      }
    }
    return;
  }

  const int cb_idx = e * num_parts + part;
  const int4 wo = reinterpret_cast<const int4*>(width_off)[cb_idx];
  const int4 bo = reinterpret_cast<const int4*>(bucket_off)[cb_idx];
  const int c3 = wo.y;
  const int c4 = wo.z - wo.y;
  const int c2 = wo.w - wo.z;
  const int t3 = (c3 + 63) >> 6;
  const int t4 = (c4 + 63) >> 6;
  const int t2 = (c2 + 63) >> 6;
  const int base_row = part_off[cb_idx];

  int32_t acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0;

  int grow = -1;
  if (by < t3) {
    const int n = by * 64 + tid;
    if (n >= c3) return;
    grow = base_row + n;
    const int c3_p = (c3 + 3) & ~3;
    const int ng = k / 32;
    const uint32_t* bp = kcodes_i8 + bo.x + n;
    const uint2 cbp = reinterpret_cast<const uint2*>(cb3_i8)[cb_idx];
    const uint32_t cb3_lo = cbp.x, cb3_hi = cbp.y;
    for (int g = 0; g < ng; ++g) {
      const uint32_t w0 = bp[0];
      const uint32_t w1 = bp[c3_p];
      const uint32_t w2 = bp[2 * c3_p];
      bp += 3 * c3_p;
      uint32_t q0, q1, q2, q3, q4, q5, q6, q7;
      unpack_i3_blane_lo(w0, w1, cb3_lo, cb3_hi, q0, q1, q2, q3);
      unpack_i3_blane_hi(w1, w2, cb3_lo, cb3_hi, q4, q5, q6, q7);
  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (xap[m] != nullptr) {
          const uint4* av = reinterpret_cast<const uint4*>(xap[m]);
          const uint4 a0 = av[g * 2 + 0];
          const uint4 a1 = av[g * 2 + 1];
          int32_t c = acc[m];
          c = sdot4_acc(q0, a0.x, c);
          c = sdot4_acc(q1, a0.y, c);
          c = sdot4_acc(q2, a0.z, c);
          c = sdot4_acc(q3, a0.w, c);
          c = sdot4_acc(q4, a1.x, c);
          c = sdot4_acc(q5, a1.y, c);
          c = sdot4_acc(q6, a1.z, c);
          c = sdot4_acc(q7, a1.w, c);
          acc[m] = c;
        }
      }
    }
  } else if (by < t3 + t4) {
    const int n = (by - t3) * 64 + tid;
    if (n >= c4) return;
    grow = base_row + wo.y + n;
    const int c4_p = (c4 + 3) & ~3;
    const int nw = k / 8;
    const uint32_t* bp = kcodes_i8 + bo.y + n;
    const uint4 cbp = reinterpret_cast<const uint4*>(cb4_i8)[cb_idx];
    for (int wi = 0; wi < nw; ++wi) {
      const uint32_t w = *bp;
      bp += c4_p;
      const uint32_t q0 = unpack_i4_blane<0>(w, cbp.x, cbp.y, cbp.z, cbp.w);
      const uint32_t q1 = unpack_i4_blane<4>(w, cbp.x, cbp.y, cbp.z, cbp.w);
  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (xap[m] != nullptr) {
          const uint2 a = reinterpret_cast<const uint2*>(xap[m])[wi];
          int32_t c = acc[m];
          c = sdot4_acc(q0, a.x, c);
          c = sdot4_acc(q1, a.y, c);
          acc[m] = c;
        }
      }
    }
  } else if (by < t3 + t4 + t2) {
    const int n = (by - t3 - t4) * 64 + tid;
    if (n >= c2) return;
    grow = base_row + wo.z + n;
    const int c2_p = (c2 + 3) & ~3;
    const int nw = k / 16;
    const uint32_t* bp = kcodes_i8 + bo.z + n;
    const uint32_t cb2 = static_cast<uint32_t>(cb2_i8[cb_idx]);
    for (int wi = 0; wi < nw; ++wi) {
      const uint32_t w = *bp;
      bp += c2_p;
      const uint32_t q0 = unpack_i2_blane<0>(w, cb2);
      const uint32_t q1 = unpack_i2_blane<2>(w, cb2);
      const uint32_t q2 = unpack_i2_blane<4>(w, cb2);
      const uint32_t q3 = unpack_i2_blane<6>(w, cb2);
  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (xap[m] != nullptr) {
          const uint4 a = reinterpret_cast<const uint4*>(xap[m])[wi];
          int32_t c = acc[m];
          c = sdot4_acc(q0, a.x, c);
          c = sdot4_acc(q1, a.y, c);
          c = sdot4_acc(q2, a.z, c);
          c = sdot4_acc(q3, a.w, c);
          acc[m] = c;
        }
      }
    }
  } else {
    return;
  }

  const float sc = row_scale_i8[grow];
  const int64_t dst_col = out_part_off + row_id[grow];
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (xap[m] != nullptr) {
      out[static_cast<int64_t>(pids[m]) * out_stride + dst_col] =
          __float2half_rn(static_cast<float>(acc[m]) * (sc * x_sc[xids[m]]));
    }
  }
}

template <int BM, int SPLIT_K>
__global__ void __launch_bounds__(SPLIT_K * 32) moe_gemm_a8_v8_splitk_kernel(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const int x_src_div, const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ ntpp,
    const uint32_t* __restrict__ kcodes_i8,
    const int32_t* __restrict__ bucket_off,
    const float* __restrict__ row_scale_i8,
    const int32_t* __restrict__ part_off, const uint16_t* __restrict__ row_id,
    const int32_t* __restrict__ width_off, const int32_t* __restrict__ cb2_i8,
    const int32_t* __restrict__ cb3_i8, const int32_t* __restrict__ cb4_i8,
    __half* __restrict__ out, const int pairs, const int num_experts,
    const int num_parts, const int rows_per_part, const int k) {
  constexpr int NT = SPLIT_K * 32;
  __shared__ int32_t sh_kred[SPLIT_K][BM][4][32];

  const int bid = blockIdx.x;
  if (bid * BM >= ntpp[0]) return;
  const int e = expert_ids[bid];
  const int tid = threadIdx.x;
  const int ks = tid >> 5;
  const int col = tid & 31;
  const int part = blockIdx.z;
  const int by = blockIdx.y;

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
    xap[m] = ok ? (x_i8 + static_cast<int64_t>(xid) * k) : nullptr;
  }

  const int64_t out_stride = static_cast<int64_t>(num_parts) * rows_per_part;
  const int64_t out_part_off = static_cast<int64_t>(part) * rows_per_part;
  if (e < 0 || e >= num_experts) {
    if (by == 0) {
  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (xap[m] != nullptr) {
          __half* dst =
              out + static_cast<int64_t>(pids[m]) * out_stride + out_part_off;
          for (int r = tid; r < rows_per_part; r += NT) {
            dst[r] = __float2half(0.0f);
          }
        }
      }
    }
    return;
  }

  const int cb_idx = e * num_parts + part;
  const int4 wo = reinterpret_cast<const int4*>(width_off)[cb_idx];
  const int4 bo = reinterpret_cast<const int4*>(bucket_off)[cb_idx];
  const int c3 = wo.y;
  const int c4 = wo.z - wo.y;
  const int c2 = wo.w - wo.z;
  const int t3 = (c3 + 127) >> 7;
  const int t4 = (c4 + 127) >> 7;
  const int t2 = (c2 + 127) >> 7;
  if (by >= t3 + t4 + t2) return;
  const int base_row = part_off[cb_idx];

  int32_t acc[BM][4];
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
  #pragma unroll
    for (int j = 0; j < 4; ++j) acc[m][j] = 0;
  }

  int b_start = 0, b_count = 0, n = 0;
  bool valid = false;
  if (by < t3) {
    b_start = 0;
    b_count = c3;
    n = by * 128 + col * 4;
    valid = n < c3;
    if (valid) {
      const int c3_p = (c3 + 3) & ~3;
      const int ng = k / 32;
      const int g0 = (ng * ks) / SPLIT_K;
      const int g1 = (ng * (ks + 1)) / SPLIT_K;
      const uint32_t* bp =
          kcodes_i8 + bo.x + n + static_cast<int64_t>(g0) * 3 * c3_p;
      const uint2 cbp = reinterpret_cast<const uint2*>(cb3_i8)[cb_idx];
      const uint32_t cb3_lo = cbp.x, cb3_hi = cbp.y;
      for (int g = g0; g < g1; ++g) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(bp);
        const uint4 w1 = *reinterpret_cast<const uint4*>(bp + c3_p);
        const uint4 w2 = *reinterpret_cast<const uint4*>(bp + 2 * c3_p);
        bp += 3 * c3_p;
        const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
        const uint32_t w1a[4] = {w1.x, w1.y, w1.z, w1.w};
        const uint32_t w2a[4] = {w2.x, w2.y, w2.z, w2.w};
        uint32_t q[4][4];
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          unpack_i3_blane_lo(w0a[j], w1a[j], cb3_lo, cb3_hi, q[j][0], q[j][1],
                             q[j][2], q[j][3]);
        }
  #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (xap[m] != nullptr) {
            const uint4 a0 = reinterpret_cast<const uint4*>(xap[m])[g * 2 + 0];
  #pragma unroll
            for (int j = 0; j < 4; ++j) {
              int32_t c = acc[m][j];
              c = sdot4_acc(q[j][0], a0.x, c);
              c = sdot4_acc(q[j][1], a0.y, c);
              c = sdot4_acc(q[j][2], a0.z, c);
              c = sdot4_acc(q[j][3], a0.w, c);
              acc[m][j] = c;
            }
          }
        }
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          unpack_i3_blane_hi(w1a[j], w2a[j], cb3_lo, cb3_hi, q[j][0], q[j][1],
                             q[j][2], q[j][3]);
        }
  #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (xap[m] != nullptr) {
            const uint4 a1 = reinterpret_cast<const uint4*>(xap[m])[g * 2 + 1];
  #pragma unroll
            for (int j = 0; j < 4; ++j) {
              int32_t c = acc[m][j];
              c = sdot4_acc(q[j][0], a1.x, c);
              c = sdot4_acc(q[j][1], a1.y, c);
              c = sdot4_acc(q[j][2], a1.z, c);
              c = sdot4_acc(q[j][3], a1.w, c);
              acc[m][j] = c;
            }
          }
        }
      }
    }
  } else if (by < t3 + t4) {
    b_start = wo.y;
    b_count = c4;
    n = (by - t3) * 128 + col * 4;
    valid = n < c4;
    if (valid) {
      const int c4_p = (c4 + 3) & ~3;
      const int nw = k / 8;
      const int w0 = (nw * ks) / SPLIT_K;
      const int w1 = (nw * (ks + 1)) / SPLIT_K;
      const uint32_t* bp =
          kcodes_i8 + bo.y + n + static_cast<int64_t>(w0) * c4_p;
      const uint4 cbp = reinterpret_cast<const uint4*>(cb4_i8)[cb_idx];
      for (int wi = w0; wi < w1; ++wi) {
        const uint4 w = *reinterpret_cast<const uint4*>(bp);
        bp += c4_p;
        const uint32_t wa[4] = {w.x, w.y, w.z, w.w};
        uint32_t q[4][2];
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          q[j][0] = unpack_i4_blane<0>(wa[j], cbp.x, cbp.y, cbp.z, cbp.w);
          q[j][1] = unpack_i4_blane<4>(wa[j], cbp.x, cbp.y, cbp.z, cbp.w);
        }
  #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (xap[m] != nullptr) {
            const uint2 a = reinterpret_cast<const uint2*>(xap[m])[wi];
  #pragma unroll
            for (int j = 0; j < 4; ++j) {
              int32_t c = acc[m][j];
              c = sdot4_acc(q[j][0], a.x, c);
              c = sdot4_acc(q[j][1], a.y, c);
              acc[m][j] = c;
            }
          }
        }
      }
    }
  } else {
    b_start = wo.z;
    b_count = c2;
    n = (by - t3 - t4) * 128 + col * 4;
    valid = n < c2;
    if (valid) {
      const int c2_p = (c2 + 3) & ~3;
      const int nw = k / 16;
      const int w0 = (nw * ks) / SPLIT_K;
      const int w1 = (nw * (ks + 1)) / SPLIT_K;
      const uint32_t* bp =
          kcodes_i8 + bo.z + n + static_cast<int64_t>(w0) * c2_p;
      const uint32_t cb2 = static_cast<uint32_t>(cb2_i8[cb_idx]);
      for (int wi = w0; wi < w1; ++wi) {
        const uint4 w = *reinterpret_cast<const uint4*>(bp);
        bp += c2_p;
        const uint32_t wa[4] = {w.x, w.y, w.z, w.w};
        uint32_t q[4][4];
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          q[j][0] = unpack_i2_blane<0>(wa[j], cb2);
          q[j][1] = unpack_i2_blane<2>(wa[j], cb2);
          q[j][2] = unpack_i2_blane<4>(wa[j], cb2);
          q[j][3] = unpack_i2_blane<6>(wa[j], cb2);
        }
  #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (xap[m] != nullptr) {
            const uint4 a = reinterpret_cast<const uint4*>(xap[m])[wi];
  #pragma unroll
            for (int j = 0; j < 4; ++j) {
              int32_t c = acc[m][j];
              c = sdot4_acc(q[j][0], a.x, c);
              c = sdot4_acc(q[j][1], a.y, c);
              c = sdot4_acc(q[j][2], a.z, c);
              c = sdot4_acc(q[j][3], a.w, c);
              acc[m][j] = c;
            }
          }
        }
      }
    }
  }

  #pragma unroll
  for (int m = 0; m < BM; ++m) {
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      sh_kred[ks][m][j][col] = acc[m][j];
    }
  }
  __syncthreads();
  if (ks != 0 || !valid) return;

  float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int64_t dst_col[4] = {0, 0, 0, 0};
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (n + j < b_count) {
      const int grow = base_row + b_start + n + j;
      sc[j] = row_scale_i8[grow];
      dst_col[j] = out_part_off + row_id[grow];
    }
  }
  const bool contig4 =
      (n + 3 < b_count) && ((out_stride & 3) == 0) && ((dst_col[0] & 3) == 0) &&
      (dst_col[1] == dst_col[0] + 1) && (dst_col[2] == dst_col[0] + 2) &&
      (dst_col[3] == dst_col[0] + 3);
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (xap[m] != nullptr) {
      int32_t sum[4] = {0, 0, 0, 0};
  #pragma unroll
      for (int s = 0; s < SPLIT_K; ++s) {
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          sum[j] += sh_kred[s][m][j][col];
        }
      }
      const float xm = x_sc[xids[m]];
      const int64_t row_off = static_cast<int64_t>(pids[m]) * out_stride;
      if (contig4) {
        const __half2 h01 = __halves2half2(
            __float2half_rn(static_cast<float>(sum[0]) * (sc[0] * xm)),
            __float2half_rn(static_cast<float>(sum[1]) * (sc[1] * xm)));
        const __half2 h23 = __halves2half2(
            __float2half_rn(static_cast<float>(sum[2]) * (sc[2] * xm)),
            __float2half_rn(static_cast<float>(sum[3]) * (sc[3] * xm)));
        uint2 u;
        u.x = __builtin_bit_cast(uint32_t, h01);
        u.y = __builtin_bit_cast(uint32_t, h23);
        *reinterpret_cast<uint2*>(out + row_off + dst_col[0]) = u;
      } else {
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (n + j < b_count) {
            out[row_off + dst_col[j]] =
                __float2half_rn(static_cast<float>(sum[j]) * (sc[j] * xm));
          }
        }
      }
    }
  }
}

template <int SPLIT_K>
__global__ void __launch_bounds__(SPLIT_K * 32)
    moe_gemm_a8_direct_splitk_kernel(
        const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
        const int x_src_div, const int32_t* __restrict__ eids_flat,
        const uint32_t* __restrict__ kcodes_i8,
        const int32_t* __restrict__ bucket_off,
        const float* __restrict__ row_scale_i8,
        const int32_t* __restrict__ part_off,
        const uint16_t* __restrict__ row_id,
        const int32_t* __restrict__ width_off,
        const int32_t* __restrict__ cb2_i8, const int32_t* __restrict__ cb3_i8,
        const int32_t* __restrict__ cb4_i8, __half* __restrict__ out,
        const int pairs, const int num_experts, const int num_parts,
        const int rows_per_part, const int k) {
  constexpr int NT = SPLIT_K * 32;
  __shared__ int32_t sh_kred[SPLIT_K][4][32];

  const int p = blockIdx.x;
  if (p >= pairs) return;
  const int e = eids_flat[p];
  if (e < 0) return;

  const int tid = threadIdx.x;
  const int ks = tid >> 5;
  const int col = tid & 31;
  const int part = blockIdx.z;
  const int by = blockIdx.y;

  const int64_t out_stride = static_cast<int64_t>(num_parts) * rows_per_part;
  const int64_t out_part_off = static_cast<int64_t>(part) * rows_per_part;
  if (e >= num_experts) {
    if (by == 0) {
      __half* dst = out + static_cast<int64_t>(p) * out_stride + out_part_off;
      for (int r = tid; r < rows_per_part; r += NT) {
        dst[r] = __float2half(0.0f);
      }
    }
    return;
  }

  const int xid = p / x_src_div;
  const int8_t* xap = x_i8 + static_cast<int64_t>(xid) * k;

  const int cb_idx = e * num_parts + part;
  const int4 wo = reinterpret_cast<const int4*>(width_off)[cb_idx];
  const int4 bo = reinterpret_cast<const int4*>(bucket_off)[cb_idx];
  const int c3 = wo.y;
  const int c4 = wo.z - wo.y;
  const int c2 = wo.w - wo.z;
  const int t3 = (c3 + 127) >> 7;
  const int t4 = (c4 + 127) >> 7;
  const int t2 = (c2 + 127) >> 7;
  if (by >= t3 + t4 + t2) return;
  const int base_row = part_off[cb_idx];

  int32_t acc[4] = {0, 0, 0, 0};
  int b_start = 0, b_count = 0, n = 0;
  bool valid = false;
  if (by < t3) {
    b_start = 0;
    b_count = c3;
    n = by * 128 + col * 4;
    valid = n < c3;
    if (valid) {
      const int c3_p = (c3 + 3) & ~3;
      const int ng = k / 32;
      const int g0 = (ng * ks) / SPLIT_K;
      const int g1 = (ng * (ks + 1)) / SPLIT_K;
      const uint32_t* bp =
          kcodes_i8 + bo.x + n + static_cast<int64_t>(g0) * 3 * c3_p;
      const uint2 cbp = reinterpret_cast<const uint2*>(cb3_i8)[cb_idx];
      const uint32_t cb3_lo = cbp.x, cb3_hi = cbp.y;
      for (int g = g0; g < g1; ++g) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(bp);
        const uint4 w1 = *reinterpret_cast<const uint4*>(bp + c3_p);
        const uint4 w2 = *reinterpret_cast<const uint4*>(bp + 2 * c3_p);
        bp += 3 * c3_p;
        const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
        const uint32_t w1a[4] = {w1.x, w1.y, w1.z, w1.w};
        const uint32_t w2a[4] = {w2.x, w2.y, w2.z, w2.w};
        uint32_t q[4][4];
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          unpack_i3_blane_lo(w0a[j], w1a[j], cb3_lo, cb3_hi, q[j][0], q[j][1],
                             q[j][2], q[j][3]);
        }
        const uint4 a0 = reinterpret_cast<const uint4*>(xap)[g * 2 + 0];
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          int32_t c = acc[j];
          c = sdot4_acc(q[j][0], a0.x, c);
          c = sdot4_acc(q[j][1], a0.y, c);
          c = sdot4_acc(q[j][2], a0.z, c);
          c = sdot4_acc(q[j][3], a0.w, c);
          acc[j] = c;
        }
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          unpack_i3_blane_hi(w1a[j], w2a[j], cb3_lo, cb3_hi, q[j][0], q[j][1],
                             q[j][2], q[j][3]);
        }
        const uint4 a1 = reinterpret_cast<const uint4*>(xap)[g * 2 + 1];
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          int32_t c = acc[j];
          c = sdot4_acc(q[j][0], a1.x, c);
          c = sdot4_acc(q[j][1], a1.y, c);
          c = sdot4_acc(q[j][2], a1.z, c);
          c = sdot4_acc(q[j][3], a1.w, c);
          acc[j] = c;
        }
      }
    }
  } else if (by < t3 + t4) {
    b_start = wo.y;
    b_count = c4;
    n = (by - t3) * 128 + col * 4;
    valid = n < c4;
    if (valid) {
      const int c4_p = (c4 + 3) & ~3;
      const int nw = k / 8;
      const int w0 = (nw * ks) / SPLIT_K;
      const int w1 = (nw * (ks + 1)) / SPLIT_K;
      const uint32_t* bp =
          kcodes_i8 + bo.y + n + static_cast<int64_t>(w0) * c4_p;
      const uint4 cbp = reinterpret_cast<const uint4*>(cb4_i8)[cb_idx];
      for (int wi = w0; wi < w1; ++wi) {
        const uint4 w = *reinterpret_cast<const uint4*>(bp);
        bp += c4_p;
        const uint32_t wa[4] = {w.x, w.y, w.z, w.w};
        uint32_t q[4][2];
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          q[j][0] = unpack_i4_blane<0>(wa[j], cbp.x, cbp.y, cbp.z, cbp.w);
          q[j][1] = unpack_i4_blane<4>(wa[j], cbp.x, cbp.y, cbp.z, cbp.w);
        }
        const uint2 a = reinterpret_cast<const uint2*>(xap)[wi];
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          int32_t c = acc[j];
          c = sdot4_acc(q[j][0], a.x, c);
          c = sdot4_acc(q[j][1], a.y, c);
          acc[j] = c;
        }
      }
    }
  } else {
    b_start = wo.z;
    b_count = c2;
    n = (by - t3 - t4) * 128 + col * 4;
    valid = n < c2;
    if (valid) {
      const int c2_p = (c2 + 3) & ~3;
      const int nw = k / 16;
      const int w0 = (nw * ks) / SPLIT_K;
      const int w1 = (nw * (ks + 1)) / SPLIT_K;
      const uint32_t* bp =
          kcodes_i8 + bo.z + n + static_cast<int64_t>(w0) * c2_p;
      const uint32_t cb2 = static_cast<uint32_t>(cb2_i8[cb_idx]);
      for (int wi = w0; wi < w1; ++wi) {
        const uint4 w = *reinterpret_cast<const uint4*>(bp);
        bp += c2_p;
        const uint32_t wa[4] = {w.x, w.y, w.z, w.w};
        uint32_t q[4][4];
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          q[j][0] = unpack_i2_blane<0>(wa[j], cb2);
          q[j][1] = unpack_i2_blane<2>(wa[j], cb2);
          q[j][2] = unpack_i2_blane<4>(wa[j], cb2);
          q[j][3] = unpack_i2_blane<6>(wa[j], cb2);
        }
        const uint4 a = reinterpret_cast<const uint4*>(xap)[wi];
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          int32_t c = acc[j];
          c = sdot4_acc(q[j][0], a.x, c);
          c = sdot4_acc(q[j][1], a.y, c);
          c = sdot4_acc(q[j][2], a.z, c);
          c = sdot4_acc(q[j][3], a.w, c);
          acc[j] = c;
        }
      }
    }
  }

  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    sh_kred[ks][j][col] = acc[j];
  }
  __syncthreads();
  if (ks != 0 || !valid) return;

  float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int64_t dst_col[4] = {0, 0, 0, 0};
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (n + j < b_count) {
      const int grow = base_row + b_start + n + j;
      sc[j] = row_scale_i8[grow];
      dst_col[j] = out_part_off + row_id[grow];
    }
  }
  int32_t sum[4] = {0, 0, 0, 0};
  #pragma unroll
  for (int s = 0; s < SPLIT_K; ++s) {
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      sum[j] += sh_kred[s][j][col];
    }
  }
  const float xm = x_sc[xid];
  const int64_t row_off = static_cast<int64_t>(p) * out_stride;
  const bool contig4 =
      (n + 3 < b_count) && ((out_stride & 3) == 0) && ((dst_col[0] & 3) == 0) &&
      (dst_col[1] == dst_col[0] + 1) && (dst_col[2] == dst_col[0] + 2) &&
      (dst_col[3] == dst_col[0] + 3);
  if (contig4) {
    const __half2 h01 = __halves2half2(
        __float2half_rn(static_cast<float>(sum[0]) * (sc[0] * xm)),
        __float2half_rn(static_cast<float>(sum[1]) * (sc[1] * xm)));
    const __half2 h23 = __halves2half2(
        __float2half_rn(static_cast<float>(sum[2]) * (sc[2] * xm)),
        __float2half_rn(static_cast<float>(sum[3]) * (sc[3] * xm)));
    uint2 u;
    u.x = __builtin_bit_cast(uint32_t, h01);
    u.y = __builtin_bit_cast(uint32_t, h23);
    *reinterpret_cast<uint2*>(out + row_off + dst_col[0]) = u;
  } else {
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (n + j < b_count) {
        out[row_off + dst_col[j]] =
            __float2half_rn(static_cast<float>(sum[j]) * (sc[j] * xm));
      }
    }
  }
}

__global__ void __launch_bounds__(kPrefillA8NT) moe_prefill_a8_v8_kernel(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const int x_src_div, const int32_t* __restrict__ sorted_ids,
    const int4* __restrict__ cta_info, const uint32_t* __restrict__ kcodes_i8,
    const int32_t* __restrict__ bucket_off,
    const float* __restrict__ row_scale_i8,
    const int32_t* __restrict__ part_off, const uint16_t* __restrict__ row_id,
    const int32_t* __restrict__ width_off, const int32_t* __restrict__ cb2_i8,
    const int32_t* __restrict__ cb3_i8, const int32_t* __restrict__ cb4_i8,
    __half* __restrict__ out, const int pairs, const int num_experts,
    const int num_parts, const int rows_per_part, const int k) {
  constexpr int kCPR_i8 = kPrefillA8KC / 16;  // 8 uint4s/row
  constexpr int kNS_i8 = (kPrefillA8BM * kCPR_i8) / kPrefillA8NT;  // 2/thread
  __shared__
      __attribute__((aligned(16))) int8_t lds_a[kPrefillA8BM * kPrefillA8KC];
  __shared__ int sh_id[kPrefillA8BM];
  __shared__ int sh_xrow[kPrefillA8BM];
  __shared__ float sh_xsc[kPrefillA8BM];

  const int4 ci = cta_info[blockIdx.x];
  if (ci.z <= 0 || ci.x < 0 || ci.x >= num_experts) return;
  const int e = ci.x;
  const int part = blockIdx.z;
  const int cb_idx = e * num_parts + part;
  const int4 wo = reinterpret_cast<const int4*>(width_off)[cb_idx];
  const int4 bo = reinterpret_cast<const int4*>(bucket_off)[cb_idx];
  const int c3 = wo.y;
  const int c4 = wo.z - wo.y;
  const int c2 = wo.w - wo.z;
  const int t3 = (c3 + 511) >> 9;
  const int t4 = (c4 + 511) >> 9;
  const int t2 = (c2 + 511) >> 9;
  const int by = static_cast<int>(blockIdx.y);
  if (by >= t3 + t4 + t2) return;

  int mode, local_tile, b_start, b_count, kbase_off;
  if (by < t3) {
    mode = 0;
    local_tile = by;
    b_start = 0;
    b_count = c3;
    kbase_off = bo.x;
  } else if (by < t3 + t4) {
    mode = 1;
    local_tile = by - t3;
    b_start = wo.y;
    b_count = c4;
    kbase_off = bo.y;
  } else {
    mode = 2;
    local_tile = by - t3 - t4;
    b_start = wo.z;
    b_count = c2;
    kbase_off = bo.z;
  }

  const int tid = threadIdx.x;
  if (tid < kPrefillA8BM) {
    const int pid = (tid < ci.z) ? sorted_ids[ci.y + tid] : -1;
    const bool ok = (pid >= 0 && pid < pairs);
    const int xrow = ok ? (pid / x_src_div) : -1;
    sh_id[tid] = ok ? pid : -1;
    sh_xrow[tid] = xrow;
    sh_xsc[tid] = ok ? x_sc[xrow] : 0.0f;
  }
  __syncthreads();

  const int nrg = __builtin_amdgcn_readfirstlane((ci.z + 7) >> 3);
  const int nrows = min(kPrefillA8BM, nrg * 8);
  const int n = local_tile * kPrefillA8BN + tid * 4;
  const bool active = n < b_count;
  const int b_pad = (b_count + 3) & ~3;
  const int nchunks = k / kPrefillA8KC;
  const uint32_t* bp = kcodes_i8 + kbase_off + n;

  uint32_t cb0 = 0u, cb1 = 0u, cb2 = 0u, cb3 = 0u;
  if (mode == 0) {
    const uint2 cbp = reinterpret_cast<const uint2*>(cb3_i8)[cb_idx];
    cb0 = cbp.x;
    cb1 = cbp.y;
  } else if (mode == 1) {
    const uint4 cbp = reinterpret_cast<const uint4*>(cb4_i8)[cb_idx];
    cb0 = cbp.x;
    cb1 = cbp.y;
    cb2 = cbp.z;
    cb3 = cbp.w;
  } else {
    cb0 = static_cast<uint32_t>(cb2_i8[cb_idx]);
  }

  int32_t acc[kPrefillA8BM][4];
  #pragma unroll
  for (int m = 0; m < kPrefillA8BM; ++m) {
  #pragma unroll
    for (int j = 0; j < 4; ++j) acc[m][j] = 0;
  }

  for (int ck = 0; ck < nchunks; ++ck) {
    const int64_t k0 = static_cast<int64_t>(ck) * kPrefillA8KC;
  #pragma unroll
    for (int i = 0; i < kNS_i8; ++i) {
      const int idx = tid + i * kPrefillA8NT;
      const int r = idx / kCPR_i8;
      const int ch = idx - r * kCPR_i8;
      const int xrow = sh_xrow[r];
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (xrow >= 0 && r < nrows) {
        v = *reinterpret_cast<const uint4*>(
            x_i8 + static_cast<int64_t>(xrow) * k + k0 + ch * 16);
      }
      *reinterpret_cast<uint4*>(lds_a + r * kPrefillA8KC + ch * 16) = v;
    }
    __syncthreads();

    if (active) {
      uint4 w1_save = make_uint4(0u, 0u, 0u, 0u);
      uint4 w2_save = make_uint4(0u, 0u, 0u, 0u);
  #pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        uint32_t q[4][4];
        if (mode == 0) {
          if ((step & 1) == 0) {
            const uint4 w0 = *reinterpret_cast<const uint4*>(bp);
            w1_save = *reinterpret_cast<const uint4*>(bp + b_pad);
            w2_save = *reinterpret_cast<const uint4*>(bp + 2 * b_pad);
            bp += 3 * b_pad;
            const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
            const uint32_t w1a[4] = {w1_save.x, w1_save.y, w1_save.z,
                                     w1_save.w};
  #pragma unroll
            for (int j = 0; j < 4; ++j) {
              unpack_i3_blane_lo(w0a[j], w1a[j], cb0, cb1, q[j][0], q[j][1],
                                 q[j][2], q[j][3]);
            }
          } else {
            const uint32_t w1a[4] = {w1_save.x, w1_save.y, w1_save.z,
                                     w1_save.w};
            const uint32_t w2a[4] = {w2_save.x, w2_save.y, w2_save.z,
                                     w2_save.w};
  #pragma unroll
            for (int j = 0; j < 4; ++j) {
              unpack_i3_blane_hi(w1a[j], w2a[j], cb0, cb1, q[j][0], q[j][1],
                                 q[j][2], q[j][3]);
            }
          }
        } else if (mode == 1) {
          const uint4 w0 = *reinterpret_cast<const uint4*>(bp);
          const uint4 w1 = *reinterpret_cast<const uint4*>(bp + b_pad);
          bp += 2 * b_pad;
          const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
          const uint32_t w1a[4] = {w1.x, w1.y, w1.z, w1.w};
  #pragma unroll
          for (int j = 0; j < 4; ++j) {
            q[j][0] = unpack_i4_blane<0>(w0a[j], cb0, cb1, cb2, cb3);
            q[j][1] = unpack_i4_blane<4>(w0a[j], cb0, cb1, cb2, cb3);
            q[j][2] = unpack_i4_blane<0>(w1a[j], cb0, cb1, cb2, cb3);
            q[j][3] = unpack_i4_blane<4>(w1a[j], cb0, cb1, cb2, cb3);
          }
        } else {
          const uint4 w0 = *reinterpret_cast<const uint4*>(bp);
          bp += b_pad;
          const uint32_t wa[4] = {w0.x, w0.y, w0.z, w0.w};
  #pragma unroll
          for (int j = 0; j < 4; ++j) {
            q[j][0] = unpack_i2_blane<0>(wa[j], cb0);
            q[j][1] = unpack_i2_blane<2>(wa[j], cb0);
            q[j][2] = unpack_i2_blane<4>(wa[j], cb0);
            q[j][3] = unpack_i2_blane<6>(wa[j], cb0);
          }
        }

        const int8_t* a_step = lds_a + step * 16;
  #pragma unroll
        for (int rg = 0; rg < 4; ++rg) {
          if (rg < nrg) {
  #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
              const int m = rg * 8 + mi;
              const uint4 av =
                  *reinterpret_cast<const uint4*>(a_step + m * kPrefillA8KC);
  #pragma unroll
              for (int j = 0; j < 4; ++j) {
                int32_t c = acc[m][j];
                c = sdot4_acc(q[j][0], av.x, c);
                c = sdot4_acc(q[j][1], av.y, c);
                c = sdot4_acc(q[j][2], av.z, c);
                c = sdot4_acc(q[j][3], av.w, c);
                acc[m][j] = c;
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }

  if (!active) return;
  const int base_row = part_off[cb_idx];
  const int64_t out_stride = static_cast<int64_t>(num_parts) * rows_per_part;
  const int64_t out_part_off = static_cast<int64_t>(part) * rows_per_part;
  float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int64_t dst_col[4] = {0, 0, 0, 0};
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (n + j < b_count) {
      const int grow = base_row + b_start + n + j;
      sc[j] = row_scale_i8[grow];
      dst_col[j] = out_part_off + row_id[grow];
    }
  }
  const bool contig4 =
      (n + 3 < b_count) && ((out_stride & 3) == 0) && ((dst_col[0] & 3) == 0) &&
      (dst_col[1] == dst_col[0] + 1) && (dst_col[2] == dst_col[0] + 2) &&
      (dst_col[3] == dst_col[0] + 3);
  #pragma unroll
  for (int rg = 0; rg < 4; ++rg) {
    if (rg < nrg) {
  #pragma unroll
      for (int mi = 0; mi < 8; ++mi) {
        const int m = rg * 8 + mi;
        const int pid = sh_id[m];
        if (pid >= 0) {
          const float xm = sh_xsc[m];
          const int64_t row_off = static_cast<int64_t>(pid) * out_stride;
          if (contig4) {
            const __half2 h01 = __halves2half2(
                __float2half_rn(static_cast<float>(acc[m][0]) * (sc[0] * xm)),
                __float2half_rn(static_cast<float>(acc[m][1]) * (sc[1] * xm)));
            const __half2 h23 = __halves2half2(
                __float2half_rn(static_cast<float>(acc[m][2]) * (sc[2] * xm)),
                __float2half_rn(static_cast<float>(acc[m][3]) * (sc[3] * xm)));
            uint2 u;
            u.x = __builtin_bit_cast(uint32_t, h01);
            u.y = __builtin_bit_cast(uint32_t, h23);
            *reinterpret_cast<uint2*>(out + row_off + dst_col[0]) = u;
          } else {
  #pragma unroll
            for (int j = 0; j < 4; ++j) {
              if (n + j < b_count) {
                out[row_off + dst_col[j]] = __float2half_rn(
                    static_cast<float>(acc[m][j]) * (sc[j] * xm));
              }
            }
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 9. HI2 v5.0 Dense A8 (plain8 + 2/3/4b byte-lane + FWHT-{128,256,512})
// ---------------------------------------------------------------------------
template <int P>
__device__ __forceinline__ void fwht_wave32_local(float (&vals)[P],
                                                  const int lane,
                                                  const float inv_sqrt_tile) {
  #pragma unroll
  for (int s = 1; s < P; s <<= 1) {
  #pragma unroll
    for (int i = 0; i < P; i += 2 * s) {
  #pragma unroll
      for (int j = 0; j < s; ++j) {
        const float u = vals[i + j];
        const float v = vals[i + j + s];
        vals[i + j] = u + v;
        vals[i + j + s] = u - v;
      }
    }
  }
  #pragma unroll
  for (int bit = 1; bit < kWave; bit <<= 1) {
    const float sgn = (lane & bit) ? -1.0f : 1.0f;
  #pragma unroll
    for (int j = 0; j < P; ++j) {
      vals[j] = sgn * vals[j] + __shfl_xor(vals[j], bit, kWave);
    }
  }
  #pragma unroll
  for (int j = 0; j < P; ++j) {
    vals[j] *= inv_sqrt_tile;
  }
}

template <int TILE, bool BATCHED = false>
__global__ void __launch_bounds__(kXformI8Threads)
    hi2v5_transform_i8_kernel(const __half* __restrict__ x,
                              const __half* __restrict__ inv_col_scale,
                              const uint32_t col_seed, const int64_t col_off,
                              int8_t* __restrict__ out_i8,
                              float* __restrict__ out_sc, const int64_t M,
                              const int64_t K, const bool has_inv_cs) {
  static_assert(TILE == 128 || TILE == 256 || TILE == 512,
                "hi2v5 rot_in must be 128, 256 or 512");
  constexpr int P = TILE / kWave;
  constexpr float kInvSqrt =
      (TILE == 128) ? 0.08838834764831844f
                    : ((TILE == 256) ? 0.0625f : 0.04419417382415922f);

  const int64_t row = blockIdx.x;
  if (row >= M) return;
  const int64_t seg = BATCHED ? static_cast<int64_t>(blockIdx.y) : 0;
  const int w = threadIdx.x / kWave;
  const int lane = threadIdx.x & (kWave - 1);
  const int tiles = static_cast<int>(K / TILE);

  const __half* xp = x + row * K;
  const __half* sp = inv_col_scale + seg * K;
  int8_t* row_out = out_i8 + (seg * M + row) * K;

  auto load_tile = [&](int t, float (&vals)[P]) {
    const int64_t base_col = static_cast<int64_t>(t) * TILE + lane * P;
  #pragma unroll
    for (int q = 0; q < P / 4; ++q) {
      const int off = q * 4;
      const uint2 xv = *reinterpret_cast<const uint2*>(xp + base_col + off);
      const v2h x01 = as_v2h(xv.x);
      const v2h x23 = as_v2h(xv.y);
      float v0 = static_cast<float>(x01[0]);
      float v1 = static_cast<float>(x01[1]);
      float v2 = static_cast<float>(x23[0]);
      float v3 = static_cast<float>(x23[1]);
      if (has_inv_cs) {
        const uint2 iv = *reinterpret_cast<const uint2*>(sp + base_col + off);
        const v2h s01 = as_v2h(iv.x);
        const v2h s23 = as_v2h(iv.y);
        v0 *= static_cast<float>(s01[0]);
        v1 *= static_cast<float>(s01[1]);
        v2 *= static_cast<float>(s23[0]);
        v3 *= static_cast<float>(s23[1]);
      }
      const int64_t gcol = col_off + base_col + off;
      vals[off + 0] = xor_sign(v0, pw_sbit(col_seed, gcol + 0));
      vals[off + 1] = xor_sign(v1, pw_sbit(col_seed, gcol + 1));
      vals[off + 2] = xor_sign(v2, pw_sbit(col_seed, gcol + 2));
      vals[off + 3] = xor_sign(v3, pw_sbit(col_seed, gcol + 3));
    }
    fwht_wave32_local<P>(vals, lane, kInvSqrt);
  };

  __shared__ float s_am[kXformI8Waves];
  float am = 0.0f;
  // Cache in registers when each wave owns <= 32 floats (e.g., K <= 4096 at
  // TILE=128/512).
  if (((tiles + kXformI8Waves - 1) / kXformI8Waves) * P <= 32) {
    constexpr int kMaxWaveElems = 32;
    float r_cache[kMaxWaveElems];
    int owned = 0;
    for (int t = w; t < tiles; t += kXformI8Waves) {
      float vals[P];
      load_tile(t, vals);
  #pragma unroll
      for (int j = 0; j < P; ++j) {
        r_cache[owned * P + j] = vals[j];
        am = fmaxf(am, fabsf(vals[j]));
      }
      ++owned;
    }
  #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      am = fmaxf(am, __shfl_xor(am, off, kWave));
    }
    if (lane == 0) s_am[w] = am;
    __syncthreads();
    float tok_am = s_am[0];
  #pragma unroll
    for (int i = 1; i < kXformI8Waves; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    int idx = 0;
    for (int t = w; t < tiles; t += kXformI8Waves) {
      const int64_t base_col = static_cast<int64_t>(t) * TILE + lane * P;
  #pragma unroll
      for (int q = 0; q < P / 4; ++q) {
        const int o = idx * P + q * 4;
        *reinterpret_cast<uint32_t*>(row_out + base_col + q * 4) =
            pack_i8x4_from_f(r_cache[o], r_cache[o + 1], r_cache[o + 2],
                             r_cache[o + 3], inv);
      }
      ++idx;
    }
    if (threadIdx.x == 0) out_sc[seg * M + row] = tok_am * (1.0f / 127.0f);
  } else {
    for (int t = w; t < tiles; t += kXformI8Waves) {
      float vals[P];
      load_tile(t, vals);
  #pragma unroll
      for (int j = 0; j < P; ++j) am = fmaxf(am, fabsf(vals[j]));
    }
  #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      am = fmaxf(am, __shfl_xor(am, off, kWave));
    }
    if (lane == 0) s_am[w] = am;
    __syncthreads();
    float tok_am = s_am[0];
  #pragma unroll
    for (int i = 1; i < kXformI8Waves; ++i) tok_am = fmaxf(tok_am, s_am[i]);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    for (int t = w; t < tiles; t += kXformI8Waves) {
      float vals[P];
      load_tile(t, vals);
      const int64_t base_col = static_cast<int64_t>(t) * TILE + lane * P;
  #pragma unroll
      for (int q = 0; q < P / 4; ++q) {
        const int o = q * 4;
        *reinterpret_cast<uint32_t*>(row_out + base_col + q * 4) =
            pack_i8x4_from_f(vals[o], vals[o + 1], vals[o + 2], vals[o + 3],
                             inv);
      }
    }
    if (threadIdx.x == 0) out_sc[seg * M + row] = tok_am * (1.0f / 127.0f);
  }
}

template <int BM>
__global__ void __launch_bounds__(128) hi2v5_dense_gemm_a8_decode_kernel(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const uint32_t* __restrict__ codes, const int32_t* __restrict__ block_off,
    const uint8_t* __restrict__ block_nbits,
    const float* __restrict__ row_scale, const int32_t* __restrict__ cb2_i8,
    const int32_t* __restrict__ cb3_i8, const int32_t* __restrict__ cb4_i8,
    __half* __restrict__ out, const int M, const int R, const int K,
    const int out_stride, const int out_col_off) {
  const int w = threadIdx.x / kWave;
  const int lane = threadIdx.x & (kWave - 1);
  const int r = static_cast<int>(blockIdx.x) * 4 + w;
  if (r >= R) return;

  const int g = r >> 6;
  const int local_r = r & 63;
  const int nb = static_cast<int>(block_nbits[g]);
  const int wr = (K * nb) >> 5;
  const uint32_t* row_ptr =
      codes + block_off[g] + static_cast<int64_t>(local_r) * wr;

  int32_t acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0;

  if (nb == 8) {
    const int n4 = wr >> 2;
    if ((n4 & 31) == 0) {
      const uint4* w4 = reinterpret_cast<const uint4*>(row_ptr);
      for (int wi4 = lane; wi4 < n4; wi4 += kWave) {
        const uint4 wv = w4[wi4];
  #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < M) {
            const uint4 av = reinterpret_cast<const uint4*>(
                x_i8 + static_cast<int64_t>(m) * K)[wi4];
            int32_t c = acc[m];
            c = sdot4_acc(wv.x, av.x, c);
            c = sdot4_acc(wv.y, av.y, c);
            c = sdot4_acc(wv.z, av.z, c);
            c = sdot4_acc(wv.w, av.w, c);
            acc[m] = c;
          }
        }
      }
    } else {
      for (int wi = lane; wi < wr; wi += kWave) {
        const uint32_t wv = row_ptr[wi];
  #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < M) {
            const uint32_t av = reinterpret_cast<const uint32_t*>(
                x_i8 + static_cast<int64_t>(m) * K)[wi];
            acc[m] = sdot4_acc(wv, av, acc[m]);
          }
        }
      }
    }
  } else if (nb == 4) {
    const uint4 cb4 = *reinterpret_cast<const uint4*>(cb4_i8);
    for (int wi = lane; wi < wr; wi += kWave) {
      const uint32_t wv = row_ptr[wi];
      const uint32_t q0 = unpack_i4_blane<0>(wv, cb4.x, cb4.y, cb4.z, cb4.w);
      const uint32_t q1 = unpack_i4_blane<4>(wv, cb4.x, cb4.y, cb4.z, cb4.w);
  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const uint2 av = reinterpret_cast<const uint2*>(
              x_i8 + static_cast<int64_t>(m) * K)[wi];
          int32_t c = acc[m];
          c = sdot4_acc(q0, av.x, c);
          c = sdot4_acc(q1, av.y, c);
          acc[m] = c;
        }
      }
    }
  } else if (nb == 3) {
    const uint2 cb3 = *reinterpret_cast<const uint2*>(cb3_i8);
    const int ng = K >> 5;
    for (int gi = lane; gi < ng; gi += kWave) {
      const uint32_t w0 = row_ptr[3 * gi];
      const uint32_t w1 = row_ptr[3 * gi + 1];
      const uint32_t w2 = row_ptr[3 * gi + 2];
      uint32_t q0, q1, q2, q3, q4, q5, q6, q7;
      unpack_i3_blane_lo(w0, w1, cb3.x, cb3.y, q0, q1, q2, q3);
      unpack_i3_blane_hi(w1, w2, cb3.x, cb3.y, q4, q5, q6, q7);
  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const uint4* av = reinterpret_cast<const uint4*>(
              x_i8 + static_cast<int64_t>(m) * K);
          const uint4 a0 = av[2 * gi + 0];
          const uint4 a1 = av[2 * gi + 1];
          int32_t c = acc[m];
          c = sdot4_acc(q0, a0.x, c);
          c = sdot4_acc(q1, a0.y, c);
          c = sdot4_acc(q2, a0.z, c);
          c = sdot4_acc(q3, a0.w, c);
          c = sdot4_acc(q4, a1.x, c);
          c = sdot4_acc(q5, a1.y, c);
          c = sdot4_acc(q6, a1.z, c);
          c = sdot4_acc(q7, a1.w, c);
          acc[m] = c;
        }
      }
    }
  } else {
    const uint32_t cb2 = static_cast<uint32_t>(cb2_i8[0]);
    for (int wi = lane; wi < wr; wi += kWave) {
      const uint32_t wv = row_ptr[wi];
      const uint32_t q0 = unpack_i2_blane<0>(wv, cb2);
      const uint32_t q1 = unpack_i2_blane<2>(wv, cb2);
      const uint32_t q2 = unpack_i2_blane<4>(wv, cb2);
      const uint32_t q3 = unpack_i2_blane<6>(wv, cb2);
  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const uint4 av = reinterpret_cast<const uint4*>(
              x_i8 + static_cast<int64_t>(m) * K)[wi];
          int32_t c = acc[m];
          c = sdot4_acc(q0, av.x, c);
          c = sdot4_acc(q1, av.y, c);
          c = sdot4_acc(q2, av.z, c);
          c = sdot4_acc(q3, av.w, c);
          acc[m] = c;
        }
      }
    }
  }

  float sc_r = (lane == 0) ? row_scale[r] : 0.0f;
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (m < M) {
      int32_t s = acc[m];
  #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor(s, off, kWave);
      }
      if (lane == 0) {
        out[static_cast<int64_t>(m) * out_stride + out_col_off + r] =
            __float2half_rn(static_cast<float>(s) * (sc_r * x_sc[m]));
      }
    }
  }
}

__global__ void __launch_bounds__(64) hi2v5_dense_gemm_a8_prefill_kernel(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const uint32_t* __restrict__ codes, const int32_t* __restrict__ block_off,
    const uint8_t* __restrict__ block_nbits,
    const float* __restrict__ row_scale, const int32_t* __restrict__ cb2_i8,
    const int32_t* __restrict__ cb3_i8, const int32_t* __restrict__ cb4_i8,
    __half* __restrict__ out, const int M, const int R, const int K,
    const int out_stride, const int out_col_off) {
  constexpr int BM = 32;
  constexpr int BK = 128;
  constexpr int kCPR = BK / 16;          // 8 uint4s/row
  constexpr int kNS = (BM * kCPR) / 64;  // 4 loads/thread

  __shared__ __attribute__((aligned(16))) int8_t lds_a[BM * BK];
  __shared__ float sh_xsc[BM];

  const int g = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int tid = threadIdx.x;
  const int m_valid = min(BM, M - m0);
  if (m_valid <= 0) return;

  if (tid < BM) {
    sh_xsc[tid] = (tid < m_valid) ? x_sc[m0 + tid] : 0.0f;
  }
  __syncthreads();

  const int r = (g << 6) + tid;
  const bool active = r < R;
  const int nb = static_cast<int>(block_nbits[g]);
  const int wr = (K * nb) >> 5;
  const uint32_t* row_ptr =
      active ? (codes + block_off[g] + static_cast<int64_t>(tid) * wr)
             : nullptr;

  uint32_t cb0 = 0u, cb1 = 0u, cb2 = 0u, cb3 = 0u;
  if (nb == 2) {
    cb0 = static_cast<uint32_t>(cb2_i8[0]);
  } else if (nb == 3) {
    const uint2 p3 = *reinterpret_cast<const uint2*>(cb3_i8);
    cb0 = p3.x;
    cb1 = p3.y;
  } else if (nb == 4) {
    const uint4 p4 = *reinterpret_cast<const uint4*>(cb4_i8);
    cb0 = p4.x;
    cb1 = p4.y;
    cb2 = p4.z;
    cb3 = p4.w;
  }

  int32_t acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0;

  const int nchunks = K / BK;
  for (int ck = 0; ck < nchunks; ++ck) {
    const int64_t k0 = static_cast<int64_t>(ck) * BK;
  #pragma unroll
    for (int i = 0; i < kNS; ++i) {
      const int idx = tid + i * 64;
      const int mr = idx / kCPR;
      const int ch = idx - mr * kCPR;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (mr < m_valid) {
        v = *reinterpret_cast<const uint4*>(
            x_i8 + static_cast<int64_t>(m0 + mr) * K + k0 + ch * 16);
      }
      *reinterpret_cast<uint4*>(lds_a + mr * BK + ch * 16) = v;
    }
    __syncthreads();

    if (active) {
      if (nb == 8) {
        const uint4* w4p = reinterpret_cast<const uint4*>(row_ptr + ck * 32);
  #pragma unroll 1
        for (int step = 0; step < 8; ++step) {
          const uint4 wv = w4p[step];
          const int8_t* ap = lds_a + step * 16;
          for (int m = 0; m < m_valid; ++m) {
            const uint4 av = *reinterpret_cast<const uint4*>(ap + m * BK);
            int32_t c = acc[m];
            c = sdot4_acc(wv.x, av.x, c);
            c = sdot4_acc(wv.y, av.y, c);
            c = sdot4_acc(wv.z, av.z, c);
            c = sdot4_acc(wv.w, av.w, c);
            acc[m] = c;
          }
        }
      } else if (nb == 4) {
        const uint4* w4p = reinterpret_cast<const uint4*>(row_ptr + ck * 16);
  #pragma unroll 1
        for (int step = 0; step < 4; ++step) {
          const uint4 wv = w4p[step];
          const uint32_t q0 = unpack_i4_blane<0>(wv.x, cb0, cb1, cb2, cb3);
          const uint32_t q1 = unpack_i4_blane<4>(wv.x, cb0, cb1, cb2, cb3);
          const uint32_t q2 = unpack_i4_blane<0>(wv.y, cb0, cb1, cb2, cb3);
          const uint32_t q3 = unpack_i4_blane<4>(wv.y, cb0, cb1, cb2, cb3);
          const uint32_t q4 = unpack_i4_blane<0>(wv.z, cb0, cb1, cb2, cb3);
          const uint32_t q5 = unpack_i4_blane<4>(wv.z, cb0, cb1, cb2, cb3);
          const uint32_t q6 = unpack_i4_blane<0>(wv.w, cb0, cb1, cb2, cb3);
          const uint32_t q7 = unpack_i4_blane<4>(wv.w, cb0, cb1, cb2, cb3);
          const int8_t* ap = lds_a + step * 32;
          for (int m = 0; m < m_valid; ++m) {
            const uint4* av = reinterpret_cast<const uint4*>(ap + m * BK);
            const uint4 a0 = av[0], a1 = av[1];
            int32_t c = acc[m];
            c = sdot4_acc(q0, a0.x, c);
            c = sdot4_acc(q1, a0.y, c);
            c = sdot4_acc(q2, a0.z, c);
            c = sdot4_acc(q3, a0.w, c);
            c = sdot4_acc(q4, a1.x, c);
            c = sdot4_acc(q5, a1.y, c);
            c = sdot4_acc(q6, a1.z, c);
            c = sdot4_acc(q7, a1.w, c);
            acc[m] = c;
          }
        }
      } else if (nb == 3) {
        const uint32_t* w3p = row_ptr + ck * 12;
  #pragma unroll 1
        for (int gi = 0; gi < 4; ++gi) {
          const uint32_t w0 = w3p[3 * gi];
          const uint32_t w1 = w3p[3 * gi + 1];
          const uint32_t w2 = w3p[3 * gi + 2];
          uint32_t q0, q1, q2, q3, q4, q5, q6, q7;
          unpack_i3_blane_lo(w0, w1, cb0, cb1, q0, q1, q2, q3);
          unpack_i3_blane_hi(w1, w2, cb0, cb1, q4, q5, q6, q7);
          const int8_t* ap = lds_a + gi * 32;
          for (int m = 0; m < m_valid; ++m) {
            const uint4* av = reinterpret_cast<const uint4*>(ap + m * BK);
            const uint4 a0 = av[0], a1 = av[1];
            int32_t c = acc[m];
            c = sdot4_acc(q0, a0.x, c);
            c = sdot4_acc(q1, a0.y, c);
            c = sdot4_acc(q2, a0.z, c);
            c = sdot4_acc(q3, a0.w, c);
            c = sdot4_acc(q4, a1.x, c);
            c = sdot4_acc(q5, a1.y, c);
            c = sdot4_acc(q6, a1.z, c);
            c = sdot4_acc(q7, a1.w, c);
            acc[m] = c;
          }
        }
      } else {
        const uint4* w2p = reinterpret_cast<const uint4*>(row_ptr + ck * 8);
  #pragma unroll 1
        for (int step = 0; step < 2; ++step) {
          const uint4 wv = w2p[step];
          const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
          const int8_t* ap = lds_a + step * 64;
          for (int m = 0; m < m_valid; ++m) {
            const uint4* av = reinterpret_cast<const uint4*>(ap + m * BK);
            int32_t c = acc[m];
  #pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint4 a = av[j];
              c = sdot4_acc(unpack_i2_blane<0>(words[j], cb0), a.x, c);
              c = sdot4_acc(unpack_i2_blane<2>(words[j], cb0), a.y, c);
              c = sdot4_acc(unpack_i2_blane<4>(words[j], cb0), a.z, c);
              c = sdot4_acc(unpack_i2_blane<6>(words[j], cb0), a.w, c);
            }
            acc[m] = c;
          }
        }
      }
    }
    __syncthreads();
  }

  if (!active) return;
  const float sc = row_scale[r];
  for (int m = 0; m < m_valid; ++m) {
    out[static_cast<int64_t>(m0 + m) * out_stride + out_col_off + r] =
        __float2half_rn(static_cast<float>(acc[m]) * (sc * sh_xsc[m]));
  }
}

template <typename IdT>
__global__ void __launch_bounds__(64)
    hi2v5_int8row_lookup_kernel(const int8_t* __restrict__ weight_i8,
                                const __half* __restrict__ scale_f16,
                                const IdT* __restrict__ ids,
                                __half* __restrict__ out, const int64_t N,
                                const int64_t H, const int64_t V_local,
                                const int64_t start, const int64_t end) {
  const int64_t n = blockIdx.x;
  if (n >= N) return;
  const int tid = threadIdx.x;
  const int64_t tok = static_cast<int64_t>(ids[n]);
  const int64_t local_id = tok - start;
  const bool valid =
      (tok >= start) && (end < 0 || tok < end) && (local_id < V_local);
  __half* dst = out + n * H;

  if (!valid) {
    if ((H & 7) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
      const int64_t h8 = H >> 3;
      const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
      uint4* dst4 = reinterpret_cast<uint4*>(dst);
      for (int64_t i = tid; i < h8; i += 64) {
        dst4[i] = zero4;
      }
    } else {
      for (int64_t c = tid; c < H; c += 64) {
        dst[c] = __float2half(0.0f);
      }
    }
    return;
  }

  const float sc = __half2float(scale_f16[local_id]);
  const int8_t* src = weight_i8 + local_id * H;
  if ((H & 15) == 0 && (reinterpret_cast<uintptr_t>(src) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
    const int64_t h16 = H >> 4;
    const uint4* src16 = reinterpret_cast<const uint4*>(src);
    uint4* dst8 = reinterpret_cast<uint4*>(dst);
    auto pack4 = [sc](uint32_t w, uint32_t& lo2, uint32_t& hi2) {
      const float f0 =
          static_cast<float>(static_cast<int32_t>(w << 24) >> 24) * sc;
      const float f1 =
          static_cast<float>(static_cast<int32_t>(w << 16) >> 24) * sc;
      const float f2 =
          static_cast<float>(static_cast<int32_t>(w << 8) >> 24) * sc;
      const float f3 = static_cast<float>(static_cast<int32_t>(w) >> 24) * sc;
      lo2 = __builtin_bit_cast(
          uint32_t, __halves2half2(__float2half_rn(f0), __float2half_rn(f1)));
      hi2 = __builtin_bit_cast(
          uint32_t, __halves2half2(__float2half_rn(f2), __float2half_rn(f3)));
    };
    for (int64_t i = tid; i < h16; i += 64) {
      const uint4 v = src16[i];
      uint4 o0, o1;
      pack4(v.x, o0.x, o0.y);
      pack4(v.y, o0.z, o0.w);
      pack4(v.z, o1.x, o1.y);
      pack4(v.w, o1.z, o1.w);
      dst8[i * 2 + 0] = o0;
      dst8[i * 2 + 1] = o1;
    }
  } else {
    for (int64_t c = tid; c < H; c += 64) {
      dst[c] = __float2half_rn(static_cast<float>(src[c]) * sc);
    }
  }
}

__global__ void __launch_bounds__(64)
    hi2v5_gate_sigmoid_mul_kernel(const __half* __restrict__ x,
                                  const __half* __restrict__ gate_w,
                                  __half* __restrict__ out, const int64_t M,
                                  const int64_t H) {
  const int64_t m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int w = tid >> 5;
  const int lane = tid & 31;
  const __half* xp = x + m * H;
  __half* op = out + m * H;

  float dot = 0.0f;
  if ((H & 7) == 0 && (reinterpret_cast<uintptr_t>(xp) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(gate_w) & 15u) == 0u) {
    const int64_t h8 = H >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(xp);
    const uint4* w4 = reinterpret_cast<const uint4*>(gate_w);
    for (int64_t i = tid; i < h8; i += 64) {
      const uint4 xv = x4[i];
      const uint4 wv = w4[i];
      dot = __builtin_amdgcn_fdot2(as_v2h(xv.x), as_v2h(wv.x), dot, false);
      dot = __builtin_amdgcn_fdot2(as_v2h(xv.y), as_v2h(wv.y), dot, false);
      dot = __builtin_amdgcn_fdot2(as_v2h(xv.z), as_v2h(wv.z), dot, false);
      dot = __builtin_amdgcn_fdot2(as_v2h(xv.w), as_v2h(wv.w), dot, false);
    }
  } else {
    for (int64_t c = tid; c < H; c += 64) {
      dot += __half2float(xp[c]) * __half2float(gate_w[c]);
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    dot += __shfl_xor(dot, off, kWave);
  }
  __shared__ float s_sum[2];
  __shared__ float s_gate;
  if (lane == 0) s_sum[w] = dot;
  __syncthreads();
  if (tid == 0) {
    const float tot = s_sum[0] + s_sum[1];
    s_gate = 1.0f / (1.0f + __expf(-tot));
  }
  __syncthreads();
  const float g = s_gate;

  auto scale_pair = [g](uint32_t u) -> uint32_t {
    const v2h h = as_v2h(u);
    const __half2 res =
        __halves2half2(__float2half_rn(static_cast<float>(h[0]) * g),
                       __float2half_rn(static_cast<float>(h[1]) * g));
    return __builtin_bit_cast(uint32_t, res);
  };

  if ((H & 7) == 0 && (reinterpret_cast<uintptr_t>(op) & 15u) == 0u) {
    const int64_t h8 = H >> 3;
    uint4* o4 = reinterpret_cast<uint4*>(op);
    for (int64_t i = tid; i < h8; i += 64) {
      uint4 ov = o4[i];
      ov.x = scale_pair(ov.x);
      ov.y = scale_pair(ov.y);
      ov.z = scale_pair(ov.z);
      ov.w = scale_pair(ov.w);
      o4[i] = ov;
    }
  } else {
    for (int64_t c = tid; c < H; c += 64) {
      op[c] = __float2half_rn(__half2float(op[c]) * g);
    }
  }
}

#else

__global__ void moe_transform_v4_kernel(const __half*, const int64_t,
                                        const int32_t*, const __half*,
                                        const int64_t, const int64_t, __half*,
                                        const int64_t, const int64_t,
                                        const int64_t, const bool) {}

template <int kActMode>
__global__ void moe_swiglu_transform_v4_kernel(const __half*, const int32_t*,
                                               const __half*, const int64_t,
                                               const int64_t, const float,
                                               const float, __half*,
                                               const int64_t, const int64_t,
                                               const int64_t, const bool) {}

template <int BM>
__global__ void moe_gemm_v6_kernel(
    const __half*, const int32_t*, const int32_t*, const int32_t*,
    const uint32_t*, const int32_t*, const __half*, const int32_t*,
    const uint16_t*, const int32_t*, const uint16_t*, const int32_t*,
    const uint16_t*, __half*, const int, const int, const int, const int,
    const int, const bool, const bool) {}

template <int BM, int SPLIT_K>
__global__ void moe_gemm_v8_splitk_kernel(
    const __half*, const int32_t*, const int32_t*, const int32_t*,
    const uint32_t*, const int32_t*, const __half*, const int32_t*,
    const uint16_t*, const int32_t*, const uint16_t*, const int32_t*,
    const uint16_t*, __half*, const int, const int, const int, const int,
    const int, const bool, const bool) {}

__global__ void moe_prefill_v9_kernel(
    const __half*, const int32_t*, const int4*, const uint32_t*, const int32_t*,
    const __half*, const int32_t*, const uint16_t*, const int32_t*,
    const uint16_t*, const int32_t*, const uint16_t*, __half*, const int,
    const int, const int, const int, const int, const bool, const bool) {}

__global__ void moe_reduce_v4_kernel(const __half*, const float*,
                                     const int32_t*, __half*, const int,
                                     const int, const int) {}

__global__ void moe_reduce_v4_vec8_kernel(const __half*, const float*,
                                          const int32_t*, __half*, const int,
                                          const int, const int) {}

__global__ void moe_transform_i8_kernel(const __half*, const int64_t,
                                        const int32_t*, const __half*,
                                        const int64_t, const int64_t, int8_t*,
                                        float*, const int64_t, const int64_t,
                                        const int64_t, const bool, const bool) {
}

template <int kActMode>
__global__ void moe_swiglu_transform_i8_kernel(const __half*, const int32_t*,
                                               const __half*, const int64_t,
                                               const int64_t, const float,
                                               const float, int8_t*, float*,
                                               const int64_t, const int64_t,
                                               const int64_t, const bool) {}

template <int BM>
__global__ void moe_gemm_a8_v6_kernel(
    const int8_t*, const float*, const int, const int32_t*, const int32_t*,
    const int32_t*, const uint32_t*, const int32_t*, const float*,
    const int32_t*, const uint16_t*, const int32_t*, const int32_t*,
    const int32_t*, const int32_t*, __half*, const int, const int, const int,
    const int, const int) {}

template <int BM, int SPLIT_K>
__global__ void moe_gemm_a8_v8_splitk_kernel(
    const int8_t*, const float*, const int, const int32_t*, const int32_t*,
    const int32_t*, const uint32_t*, const int32_t*, const float*,
    const int32_t*, const uint16_t*, const int32_t*, const int32_t*,
    const int32_t*, const int32_t*, __half*, const int, const int, const int,
    const int, const int) {}

template <int SPLIT_K>
__global__ void moe_gemm_a8_direct_splitk_kernel(
    const int8_t*, const float*, const int, const int32_t*, const uint32_t*,
    const int32_t*, const float*, const int32_t*, const uint16_t*,
    const int32_t*, const int32_t*, const int32_t*, const int32_t*, __half*,
    const int, const int, const int, const int, const int) {}

__global__ void moe_prefill_a8_v8_kernel(
    const int8_t*, const float*, const int, const int32_t*, const int4*,
    const uint32_t*, const int32_t*, const float*, const int32_t*,
    const uint16_t*, const int32_t*, const int32_t*, const int32_t*,
    const int32_t*, __half*, const int, const int, const int, const int,
    const int) {}

template <int TILE, bool BATCHED = false>
__global__ void hi2v5_transform_i8_kernel(const __half*, const __half*,
                                          const uint32_t, const int64_t,
                                          int8_t*, float*, const int64_t,
                                          const int64_t, const bool) {}

template <int BM>
__global__ void hi2v5_dense_gemm_a8_decode_kernel(
    const int8_t*, const float*, const uint32_t*, const int32_t*,
    const uint8_t*, const float*, const int32_t*, const int32_t*,
    const int32_t*, __half*, const int, const int, const int, const int,
    const int) {}

__global__ void hi2v5_dense_gemm_a8_prefill_kernel(
    const int8_t*, const float*, const uint32_t*, const int32_t*,
    const uint8_t*, const float*, const int32_t*, const int32_t*,
    const int32_t*, __half*, const int, const int, const int, const int,
    const int) {}

template <typename IdT>
__global__ void hi2v5_int8row_lookup_kernel(const int8_t*, const __half*,
                                            const IdT*, __half*, const int64_t,
                                            const int64_t, const int64_t,
                                            const int64_t, const int64_t) {}

__global__ void hi2v5_gate_sigmoid_mul_kernel(const __half*, const __half*,
                                              __half*, const int64_t,
                                              const int64_t) {}

#endif  // __HIP__RDNA2__ || !__HIP_DEVICE_COMPILE__

}  // namespace hi2
}  // namespace vllm

void hi2_moe_transform_rdna2(torch::Tensor x, int64_t src_div,
                             torch::Tensor expert_ids_flat,
                             torch::Tensor inv_col_scale, int64_t col_off,
                             int64_t act_offset, torch::Tensor out) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
                  x.scalar_type() == torch::kFloat16,
              "hi2_moe_transform: x must be contiguous [M, act_len] fp16");
  TORCH_CHECK(src_div > 0, "hi2_moe_transform: src_div must be positive");
  TORCH_CHECK(expert_ids_flat.is_cuda() && expert_ids_flat.is_contiguous() &&
                  expert_ids_flat.dim() == 1 &&
                  expert_ids_flat.scalar_type() == torch::kInt32,
              "hi2_moe_transform: expert_ids_flat must be [P] int32");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16,
              "hi2_moe_transform: out must be contiguous [P, K_pad] fp16");
  const int64_t P = expert_ids_flat.size(0);
  const int64_t act_len = x.size(1);
  const int64_t k_pad = out.size(1);
  TORCH_CHECK(out.size(0) == P && x.size(0) * src_div == P,
              "hi2_moe_transform: shape mismatch");
  TORCH_CHECK(k_pad > 0 && k_pad % hv4::kTile == 0,
              "hi2_moe_transform: K_pad must be a multiple of 128");
  TORCH_CHECK(act_offset >= 0 && act_offset + act_len <= k_pad,
              "hi2_moe_transform: act_offset/act_len outside K_pad");

  const bool has_cs = inv_col_scale.numel() > 0;
  if (has_cs) {
    TORCH_CHECK(inv_col_scale.is_cuda() && inv_col_scale.is_contiguous() &&
                    inv_col_scale.dim() == 2 &&
                    inv_col_scale.size(1) == k_pad &&
                    inv_col_scale.scalar_type() == torch::kFloat16,
                "hi2_moe_transform: inv_col_scale must be [E, K_pad] fp16");
  }
  if (P == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t waves = P * (k_pad / hv4::kTile);
  const unsigned grid =
      static_cast<unsigned>((waves + hv4::kXformWaves - 1) / hv4::kXformWaves);
  hv4::moe_transform_v4_kernel<<<dim3(grid), dim3(hv4::kXformThreads), 0,
                                 stream>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()), src_div,
      expert_ids_flat.data_ptr<int32_t>(),
      has_cs
          ? reinterpret_cast<const __half*>(inv_col_scale.data_ptr<at::Half>())
          : nullptr,
      col_off, act_offset, reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      P, act_len, k_pad, has_cs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2_moe_swiglu_transform_rdna2(torch::Tensor gate_up,
                                    torch::Tensor expert_ids_flat,
                                    torch::Tensor inv_col_scale,
                                    int64_t col_off, int64_t act_offset,
                                    double gate_softcap, double up_softcap,
                                    torch::Tensor out, int64_t act_mode) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(act_mode >= 0 && act_mode <= 2,
              "hi2_moe_swiglu_transform: act_mode must be 0 (softcap), 1 "
              "(unclamped), or 2 (clamped)");
  TORCH_CHECK(
      gate_up.is_cuda() && gate_up.is_contiguous() && gate_up.dim() == 2 &&
          gate_up.scalar_type() == torch::kFloat16 && gate_up.size(1) % 2 == 0,
      "hi2_moe_swiglu_transform: gate_up must be [P, 2*inter] fp16");
  TORCH_CHECK(expert_ids_flat.is_cuda() && expert_ids_flat.is_contiguous() &&
                  expert_ids_flat.dim() == 1 &&
                  expert_ids_flat.scalar_type() == torch::kInt32,
              "hi2_moe_swiglu_transform: expert_ids_flat must be [P] int32");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16,
              "hi2_moe_swiglu_transform: out must be [P, K_pad] fp16");
  const int64_t P = gate_up.size(0);
  const int64_t act_len = gate_up.size(1) / 2;
  const int64_t k_pad = out.size(1);
  TORCH_CHECK(expert_ids_flat.size(0) == P && out.size(0) == P,
              "hi2_moe_swiglu_transform: P mismatch");
  TORCH_CHECK(k_pad > 0 && k_pad % hv4::kTile == 0,
              "hi2_moe_swiglu_transform: K_pad must be a multiple of 128");
  TORCH_CHECK(act_offset >= 0 && act_offset + act_len <= k_pad,
              "hi2_moe_swiglu_transform: act_offset/act_len outside K_pad");

  const bool has_cs = inv_col_scale.numel() > 0;
  if (has_cs) {
    TORCH_CHECK(
        inv_col_scale.is_cuda() && inv_col_scale.is_contiguous() &&
            inv_col_scale.dim() == 2 && inv_col_scale.size(1) == k_pad &&
            inv_col_scale.scalar_type() == torch::kFloat16,
        "hi2_moe_swiglu_transform: inv_col_scale must be [E, K_pad] fp16");
  }
  if (P == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(gate_up));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t waves = P * (k_pad / hv4::kTile);
  const unsigned grid =
      static_cast<unsigned>((waves + hv4::kXformWaves - 1) / hv4::kXformWaves);
  auto launch = [&](auto mode_tag) {
    constexpr int kMode = decltype(mode_tag)::value;
    hv4::moe_swiglu_transform_v4_kernel<kMode>
        <<<dim3(grid), dim3(hv4::kXformThreads), 0, stream>>>(
            reinterpret_cast<const __half*>(gate_up.data_ptr<at::Half>()),
            expert_ids_flat.data_ptr<int32_t>(),
            has_cs ? reinterpret_cast<const __half*>(
                         inv_col_scale.data_ptr<at::Half>())
                   : nullptr,
            col_off, act_offset, static_cast<float>(gate_softcap),
            static_cast<float>(up_softcap),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()), P, act_len,
            k_pad, has_cs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  switch (act_mode) {
    case 0:
      launch(std::integral_constant<int, 0>{});
      break;
    case 1:
      launch(std::integral_constant<int, 1>{});
      break;
    case 2:
      launch(std::integral_constant<int, 2>{});
      break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2_moe_gemm_rdna2(torch::Tensor x_rot, torch::Tensor sorted_ids,
                        torch::Tensor expert_ids, torch::Tensor ntpp,
                        torch::Tensor kcodes, torch::Tensor bucket_off,
                        torch::Tensor row_scale, torch::Tensor part_off,
                        torch::Tensor row_id, torch::Tensor width_off,
                        torch::Tensor cb2, torch::Tensor cb3_pack,
                        torch::Tensor cb4, int64_t max_tiles128,
                        int64_t max_tiles64, int64_t block_size_m,
                        int64_t num_parts, int64_t rows_per_part, int64_t k,
                        torch::Tensor out) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(x_rot.is_cuda() && x_rot.is_contiguous() && x_rot.dim() == 2 &&
                  x_rot.scalar_type() == torch::kFloat16,
              "hi2_moe_gemm: x_rot must be [pairs, K] fp16");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x_rot.data_ptr()) & 15u) == 0u,
              "hi2_moe_gemm: x_rot must be 16-byte aligned");
  TORCH_CHECK(
      k > 0 && k % hv4::kTile == 0 && x_rot.size(1) == k,
      "hi2_moe_gemm: K must be a positive multiple of 128 matching x_rot");
  TORCH_CHECK(block_size_m == 1 || block_size_m == 2 || block_size_m == 4 ||
                  block_size_m == 8,
              "hi2_moe_gemm: block_size_m must be 1, 2, 4 or 8");
  TORCH_CHECK(num_parts >= 1 && rows_per_part > 0,
              "hi2_moe_gemm: invalid num_parts/rows_per_part");
  TORCH_CHECK(sorted_ids.is_cuda() && sorted_ids.is_contiguous() &&
                  sorted_ids.scalar_type() == torch::kInt32 &&
                  expert_ids.is_cuda() && expert_ids.is_contiguous() &&
                  expert_ids.scalar_type() == torch::kInt32 && ntpp.is_cuda() &&
                  ntpp.numel() >= 1 && ntpp.scalar_type() == torch::kInt32,
              "hi2_moe_gemm: invalid routing tensors");
  TORCH_CHECK(
      kcodes.is_cuda() && kcodes.is_contiguous() &&
          kcodes.scalar_type() == torch::kInt32 && bucket_off.is_cuda() &&
          bucket_off.is_contiguous() &&
          bucket_off.scalar_type() == torch::kInt32 && row_scale.is_cuda() &&
          row_scale.is_contiguous() &&
          row_scale.scalar_type() == torch::kFloat16 && part_off.is_cuda() &&
          part_off.is_contiguous() && part_off.scalar_type() == torch::kInt32 &&
          row_id.is_cuda() && row_id.is_contiguous() &&
          row_id.scalar_type() == torch::kUInt16 && width_off.is_cuda() &&
          width_off.is_contiguous() &&
          width_off.scalar_type() == torch::kInt32 && cb3_pack.is_cuda() &&
          cb3_pack.is_contiguous() && cb3_pack.scalar_type() == torch::kInt32,
      "hi2_moe_gemm: invalid weight metadata tensors");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16 &&
                  out.size(0) == x_rot.size(0) &&
                  out.size(1) == num_parts * rows_per_part,
              "hi2_moe_gemm: out shape/dtype mismatch");

  const int64_t total_slices = part_off.size(0) - 1;
  TORCH_CHECK(total_slices > 0 && total_slices % num_parts == 0,
              "hi2_moe_gemm: invalid part_off length");
  TORCH_CHECK(width_off.dim() == 2 && width_off.size(0) == total_slices &&
                  width_off.size(1) == 4 && bucket_off.dim() == 2 &&
                  bucket_off.size(0) == total_slices &&
                  bucket_off.size(1) == 4 && cb3_pack.dim() == 2 &&
                  cb3_pack.size(0) == total_slices && cb3_pack.size(1) == 4,
              "hi2_moe_gemm: metadata shape mismatch");
  const int64_t num_experts = total_slices / num_parts;
  const int64_t n_blocks = expert_ids.numel();
  const int64_t pairs = x_rot.size(0);
  const int64_t grid_y = (block_size_m < 8) ? max_tiles128 : max_tiles64;
  if (pairs == 0 || n_blocks == 0 || grid_y <= 0) return;
  TORCH_CHECK(sorted_ids.numel() >= n_blocks * block_size_m,
              "hi2_moe_gemm: sorted_ids smaller than expert_ids * BM");

  const bool has_cb2 = cb2.numel() > 0;
  const bool has_cb4 = cb4.numel() > 0;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x_rot));
  auto stream = at::cuda::getCurrentCUDAStream();

  const auto* x_p = reinterpret_cast<const __half*>(x_rot.data_ptr<at::Half>());
  const auto* s_p = sorted_ids.data_ptr<int32_t>();
  const auto* e_p = expert_ids.data_ptr<int32_t>();
  const auto* nt_p = ntpp.data_ptr<int32_t>();
  const auto* kc_p =
      reinterpret_cast<const uint32_t*>(kcodes.data_ptr<int32_t>());
  const auto* bo_p = bucket_off.data_ptr<int32_t>();
  const auto* rs_p =
      reinterpret_cast<const __half*>(row_scale.data_ptr<at::Half>());
  const auto* po_p = part_off.data_ptr<int32_t>();
  const auto* rid_p = reinterpret_cast<const uint16_t*>(row_id.data_ptr());
  const auto* wo_p = width_off.data_ptr<int32_t>();
  const uint16_t* cb2_p =
      has_cb2 ? reinterpret_cast<const uint16_t*>(cb2.data_ptr<at::Half>())
              : nullptr;
  const auto* cb3_p = cb3_pack.data_ptr<int32_t>();
  const uint16_t* cb4_p =
      has_cb4 ? reinterpret_cast<const uint16_t*>(cb4.data_ptr<at::Half>())
              : nullptr;
  auto* o_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  const dim3 grid(static_cast<unsigned>(n_blocks),
                  static_cast<unsigned>(grid_y),
                  static_cast<unsigned>(num_parts));
  auto launch_splitk = [&]<int BM, int SPLIT_K>() {
    hv4::moe_gemm_v8_splitk_kernel<BM, SPLIT_K>
        <<<grid, dim3(SPLIT_K * 32), 0, stream>>>(
            x_p, s_p, e_p, nt_p, kc_p, bo_p, rs_p, po_p, rid_p, wo_p, cb2_p,
            cb3_p, cb4_p, o_p, static_cast<int>(pairs),
            static_cast<int>(num_experts), static_cast<int>(num_parts),
            static_cast<int>(rows_per_part), static_cast<int>(k), has_cb2,
            has_cb4);
  };
  if (block_size_m == 1) {
    launch_splitk.template operator()<1, 8>();
  } else if (block_size_m == 2) {
    launch_splitk.template operator()<2, 4>();
  } else if (block_size_m == 4) {
    launch_splitk.template operator()<4, 2>();
  } else {
    hv4::moe_gemm_v6_kernel<8><<<grid, dim3(hv4::kDecodeThreads), 0, stream>>>(
        x_p, s_p, e_p, nt_p, kc_p, bo_p, rs_p, po_p, rid_p, wo_p, cb2_p, cb3_p,
        cb4_p, o_p, static_cast<int>(pairs), static_cast<int>(num_experts),
        static_cast<int>(num_parts), static_cast<int>(rows_per_part),
        static_cast<int>(k), has_cb2, has_cb4);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2_moe_prefill_rdna2(torch::Tensor x_rot, torch::Tensor sorted_ids,
                           torch::Tensor cta_info, torch::Tensor kcodes,
                           torch::Tensor bucket_off, torch::Tensor row_scale,
                           torch::Tensor part_off, torch::Tensor row_id,
                           torch::Tensor width_off, torch::Tensor cb2,
                           torch::Tensor cb3_pack, torch::Tensor cb4,
                           int64_t max_tiles256, int64_t num_parts,
                           int64_t rows_per_part, int64_t k,
                           torch::Tensor out) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(x_rot.is_cuda() && x_rot.is_contiguous() && x_rot.dim() == 2 &&
                  x_rot.scalar_type() == torch::kFloat16,
              "hi2_moe_prefill: x_rot must be [pairs, K] fp16");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x_rot.data_ptr()) & 15u) == 0u,
              "hi2_moe_prefill: x_rot must be 16-byte aligned");
  TORCH_CHECK(k > 0 && k % hv4::kTile == 0 && x_rot.size(1) == k,
              "hi2_moe_prefill: K must be a multiple of 128 matching x_rot");
  TORCH_CHECK(sorted_ids.is_cuda() && sorted_ids.is_contiguous() &&
                  sorted_ids.scalar_type() == torch::kInt32 &&
                  cta_info.is_cuda() && cta_info.is_contiguous() &&
                  cta_info.dim() == 2 && cta_info.size(1) == 4 &&
                  cta_info.scalar_type() == torch::kInt32,
              "hi2_moe_prefill: invalid cta_info / sorted_ids");
  TORCH_CHECK(
      kcodes.is_cuda() && kcodes.is_contiguous() &&
          kcodes.scalar_type() == torch::kInt32 && bucket_off.is_cuda() &&
          bucket_off.is_contiguous() &&
          bucket_off.scalar_type() == torch::kInt32 && row_scale.is_cuda() &&
          row_scale.is_contiguous() &&
          row_scale.scalar_type() == torch::kFloat16 && part_off.is_cuda() &&
          part_off.is_contiguous() && part_off.scalar_type() == torch::kInt32 &&
          row_id.is_cuda() && row_id.is_contiguous() &&
          row_id.scalar_type() == torch::kUInt16 && width_off.is_cuda() &&
          width_off.is_contiguous() &&
          width_off.scalar_type() == torch::kInt32 && cb3_pack.is_cuda() &&
          cb3_pack.is_contiguous() && cb3_pack.scalar_type() == torch::kInt32,
      "hi2_moe_prefill: invalid weight metadata tensors");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16 &&
                  out.size(0) == x_rot.size(0) &&
                  out.size(1) == num_parts * rows_per_part,
              "hi2_moe_prefill: out shape/dtype mismatch");

  const int64_t total_slices = part_off.size(0) - 1;
  TORCH_CHECK(total_slices > 0 && total_slices % num_parts == 0,
              "hi2_moe_prefill: invalid part_off");
  const int64_t num_experts = total_slices / num_parts;
  const int64_t n_ctas = cta_info.size(0);
  const int64_t pairs = x_rot.size(0);
  if (pairs == 0 || n_ctas == 0 || max_tiles256 <= 0) return;

  const bool has_cb2 = cb2.numel() > 0;
  const bool has_cb4 = cb4.numel() > 0;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x_rot));
  auto stream = at::cuda::getCurrentCUDAStream();

  const auto* x_p = reinterpret_cast<const __half*>(x_rot.data_ptr<at::Half>());
  const auto* s_p = sorted_ids.data_ptr<int32_t>();
  const auto* ci_p =
      reinterpret_cast<const int4*>(cta_info.data_ptr<int32_t>());
  const auto* kc_p =
      reinterpret_cast<const uint32_t*>(kcodes.data_ptr<int32_t>());
  const auto* bo_p = bucket_off.data_ptr<int32_t>();
  const auto* rs_p =
      reinterpret_cast<const __half*>(row_scale.data_ptr<at::Half>());
  const auto* po_p = part_off.data_ptr<int32_t>();
  const auto* rid_p = reinterpret_cast<const uint16_t*>(row_id.data_ptr());
  const auto* wo_p = width_off.data_ptr<int32_t>();
  const uint16_t* cb2_p =
      has_cb2 ? reinterpret_cast<const uint16_t*>(cb2.data_ptr<at::Half>())
              : nullptr;
  const auto* cb3_p = cb3_pack.data_ptr<int32_t>();
  const uint16_t* cb4_p =
      has_cb4 ? reinterpret_cast<const uint16_t*>(cb4.data_ptr<at::Half>())
              : nullptr;
  auto* o_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  const dim3 grid(static_cast<unsigned>(n_ctas),
                  static_cast<unsigned>(max_tiles256),
                  static_cast<unsigned>(num_parts));
  hv4::moe_prefill_v9_kernel<<<grid, dim3(hv4::kPrefillNT), 0, stream>>>(
      x_p, s_p, ci_p, kc_p, bo_p, rs_p, po_p, rid_p, wo_p, cb2_p, cb3_p, cb4_p,
      o_p, static_cast<int>(pairs), static_cast<int>(num_experts),
      static_cast<int>(num_parts), static_cast<int>(rows_per_part),
      static_cast<int>(k), has_cb2, has_cb4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_reduce_v4(const __half* rows, const float* tw,
                      const int32_t* expert_ids_flat, __half* out, int64_t T,
                      int64_t top_k, int64_t H, hipStream_t stream) {
  namespace hv4 = vllm::hi2;
  const bool vec8_ok = ((H & 7) == 0) &&
                       ((reinterpret_cast<uintptr_t>(rows) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
  if (vec8_ok) {
    const int64_t vec8_cols = H / 8;
    const dim3 grid(
        static_cast<unsigned>((vec8_cols + hv4::kReduceThreads - 1) /
                              hv4::kReduceThreads),
        static_cast<unsigned>(T));
    hv4::moe_reduce_v4_vec8_kernel<<<grid, dim3(hv4::kReduceThreads), 0,
                                     stream>>>(
        rows, tw, expert_ids_flat, out, static_cast<int>(T),
        static_cast<int>(top_k), static_cast<int>(H));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    const int64_t vec_cols = (H + 3) / 4;
    const dim3 grid(static_cast<unsigned>((vec_cols + hv4::kReduceThreads - 1) /
                                          hv4::kReduceThreads),
                    static_cast<unsigned>(T));
    hv4::moe_reduce_v4_kernel<<<grid, dim3(hv4::kReduceThreads), 0, stream>>>(
        rows, tw, expert_ids_flat, out, static_cast<int>(T),
        static_cast<int>(top_k), static_cast<int>(H));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

void hi2_moe_reduce_rdna2(torch::Tensor rows, torch::Tensor topk_w,
                          torch::Tensor out) {
  TORCH_CHECK(rows.is_cuda() && rows.is_contiguous() && rows.dim() == 2 &&
                  rows.scalar_type() == torch::kFloat16,
              "hi2_moe_reduce: rows must be [T*K, H] fp16");
  TORCH_CHECK(topk_w.is_cuda() && topk_w.is_contiguous() && topk_w.dim() == 2 &&
                  topk_w.scalar_type() == torch::kFloat32,
              "hi2_moe_reduce: topk_w must be [T, K] fp32");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16,
              "hi2_moe_reduce: out must be [T, H] fp16");
  const int64_t T = topk_w.size(0);
  const int64_t top_k = topk_w.size(1);
  const int64_t H = out.size(1);
  TORCH_CHECK(
      out.size(0) == T && rows.size(0) == T * top_k && rows.size(1) == H,
      "hi2_moe_reduce: shape mismatch");
  if (T == 0 || H == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(rows));
  auto stream = at::cuda::getCurrentCUDAStream();
  launch_reduce_v4(reinterpret_cast<const __half*>(rows.data_ptr<at::Half>()),
                   topk_w.data_ptr<float>(), nullptr,
                   reinterpret_cast<__half*>(out.data_ptr<at::Half>()), T,
                   top_k, H, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2_moe_transform_i8_rdna2(torch::Tensor x, int64_t src_div,
                                torch::Tensor expert_ids_flat,
                                torch::Tensor inv_col_scale, int64_t col_off,
                                int64_t act_offset, torch::Tensor out_i8,
                                torch::Tensor out_sc) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
                  x.scalar_type() == torch::kFloat16,
              "hi2_moe_transform_i8: x must be contiguous [M, act_len] fp16");
  TORCH_CHECK(src_div > 0, "hi2_moe_transform_i8: src_div must be positive");
  TORCH_CHECK(out_i8.is_cuda() && out_i8.is_contiguous() && out_i8.dim() == 2 &&
                  out_i8.scalar_type() == torch::kChar,
              "hi2_moe_transform_i8: out_i8 must be [R_out, K_pad] int8");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(out_i8.data_ptr()) & 15u) == 0u,
              "hi2_moe_transform_i8: out_i8 must be 16-byte aligned");
  TORCH_CHECK(out_sc.is_cuda() && out_sc.is_contiguous() && out_sc.dim() == 1 &&
                  out_sc.scalar_type() == torch::kFloat32,
              "hi2_moe_transform_i8: out_sc must be [R_out] float32");
  const int64_t R_out = out_i8.size(0);
  const int64_t act_len = x.size(1);
  const int64_t k_pad = out_i8.size(1);
  TORCH_CHECK(out_sc.size(0) == R_out && x.size(0) * src_div == R_out,
              "hi2_moe_transform_i8: shape mismatch");
  TORCH_CHECK(k_pad > 0 && k_pad % hv4::kTile == 0,
              "hi2_moe_transform_i8: K_pad must be a multiple of 128");
  TORCH_CHECK(act_offset >= 0 && act_offset + act_len <= k_pad,
              "hi2_moe_transform_i8: act_offset/act_len outside K_pad");

  const bool has_cs = inv_col_scale.numel() > 0;
  const bool has_eids = expert_ids_flat.numel() > 0;
  if (has_eids) {
    TORCH_CHECK(expert_ids_flat.is_cuda() && expert_ids_flat.is_contiguous() &&
                    expert_ids_flat.dim() == 1 &&
                    expert_ids_flat.scalar_type() == torch::kInt32 &&
                    expert_ids_flat.size(0) == R_out,
                "hi2_moe_transform_i8: expert_ids_flat must be [R_out] int32");
  }
  if (has_cs) {
    TORCH_CHECK(
        has_eids,
        "hi2_moe_transform_i8: expert_ids_flat required with inv_col_scale");
    TORCH_CHECK(inv_col_scale.is_cuda() && inv_col_scale.is_contiguous() &&
                    inv_col_scale.dim() == 2 &&
                    inv_col_scale.size(1) == k_pad &&
                    inv_col_scale.scalar_type() == torch::kFloat16,
                "hi2_moe_transform_i8: inv_col_scale must be [E, K_pad] fp16");
  }
  if (R_out == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream();
  hv4::moe_transform_i8_kernel<<<dim3(static_cast<unsigned>(R_out)),
                                 dim3(hv4::kXformI8Threads), 0, stream>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()), src_div,
      has_eids ? expert_ids_flat.data_ptr<int32_t>() : nullptr,
      has_cs
          ? reinterpret_cast<const __half*>(inv_col_scale.data_ptr<at::Half>())
          : nullptr,
      col_off, act_offset, out_i8.data_ptr<int8_t>(), out_sc.data_ptr<float>(),
      R_out, act_len, k_pad, has_eids, has_cs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2_moe_swiglu_transform_i8_rdna2(torch::Tensor gate_up,
                                       torch::Tensor expert_ids_flat,
                                       torch::Tensor inv_col_scale,
                                       int64_t col_off, int64_t act_offset,
                                       double gate_softcap, double up_softcap,
                                       torch::Tensor out_i8,
                                       torch::Tensor out_sc, int64_t act_mode) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(act_mode >= 0 && act_mode <= 2,
              "hi2_moe_swiglu_transform_i8: act_mode must be 0 (softcap), 1 "
              "(unclamped), or 2 (clamped)");
  TORCH_CHECK(
      gate_up.is_cuda() && gate_up.is_contiguous() && gate_up.dim() == 2 &&
          gate_up.scalar_type() == torch::kFloat16 && gate_up.size(1) % 2 == 0,
      "hi2_moe_swiglu_transform_i8: gate_up must be [P, 2*inter] fp16");
  TORCH_CHECK(expert_ids_flat.is_cuda() && expert_ids_flat.is_contiguous() &&
                  expert_ids_flat.dim() == 1 &&
                  expert_ids_flat.scalar_type() == torch::kInt32,
              "hi2_moe_swiglu_transform_i8: expert_ids_flat must be [P] int32");
  TORCH_CHECK(out_i8.is_cuda() && out_i8.is_contiguous() && out_i8.dim() == 2 &&
                  out_i8.scalar_type() == torch::kChar,
              "hi2_moe_swiglu_transform_i8: out_i8 must be [P, K_pad] int8");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(out_i8.data_ptr()) & 15u) == 0u,
              "hi2_moe_swiglu_transform_i8: out_i8 must be 16-byte aligned");
  TORCH_CHECK(out_sc.is_cuda() && out_sc.is_contiguous() && out_sc.dim() == 1 &&
                  out_sc.scalar_type() == torch::kFloat32,
              "hi2_moe_swiglu_transform_i8: out_sc must be [P] float32");
  const int64_t P = gate_up.size(0);
  const int64_t act_len = gate_up.size(1) / 2;
  const int64_t k_pad = out_i8.size(1);
  TORCH_CHECK(expert_ids_flat.size(0) == P && out_i8.size(0) == P &&
                  out_sc.size(0) == P,
              "hi2_moe_swiglu_transform_i8: P mismatch");
  TORCH_CHECK(k_pad > 0 && k_pad % hv4::kTile == 0,
              "hi2_moe_swiglu_transform_i8: K_pad must be a multiple of 128");
  TORCH_CHECK(act_offset >= 0 && act_offset + act_len <= k_pad,
              "hi2_moe_swiglu_transform_i8: act_offset/act_len outside K_pad");

  const bool has_cs = inv_col_scale.numel() > 0;
  if (has_cs) {
    TORCH_CHECK(
        inv_col_scale.is_cuda() && inv_col_scale.is_contiguous() &&
            inv_col_scale.dim() == 2 && inv_col_scale.size(1) == k_pad &&
            inv_col_scale.scalar_type() == torch::kFloat16,
        "hi2_moe_swiglu_transform_i8: inv_col_scale must be [E, K_pad] fp16");
  }
  if (P == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(gate_up));
  auto stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto mode_tag) {
    constexpr int kMode = decltype(mode_tag)::value;
    hv4::moe_swiglu_transform_i8_kernel<kMode>
        <<<dim3(static_cast<unsigned>(P)), dim3(hv4::kXformI8Threads), 0,
           stream>>>(
            reinterpret_cast<const __half*>(gate_up.data_ptr<at::Half>()),
            expert_ids_flat.data_ptr<int32_t>(),
            has_cs ? reinterpret_cast<const __half*>(
                         inv_col_scale.data_ptr<at::Half>())
                   : nullptr,
            col_off, act_offset, static_cast<float>(gate_softcap),
            static_cast<float>(up_softcap), out_i8.data_ptr<int8_t>(),
            out_sc.data_ptr<float>(), P, act_len, k_pad, has_cs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  switch (act_mode) {
    case 0:
      launch(std::integral_constant<int, 0>{});
      break;
    case 1:
      launch(std::integral_constant<int, 1>{});
      break;
    case 2:
      launch(std::integral_constant<int, 2>{});
      break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2_moe_gemm_a8_rdna2(torch::Tensor x_i8, torch::Tensor x_sc,
                           int64_t x_src_div, torch::Tensor sorted_ids,
                           torch::Tensor expert_ids, torch::Tensor ntpp,
                           torch::Tensor kcodes_i8, torch::Tensor bucket_off,
                           torch::Tensor row_scale_i8, torch::Tensor part_off,
                           torch::Tensor row_id, torch::Tensor width_off,
                           torch::Tensor cb2_i8, torch::Tensor cb3_i8,
                           torch::Tensor cb4_i8, int64_t max_tiles128,
                           int64_t max_tiles64, int64_t block_size_m,
                           int64_t num_parts, int64_t rows_per_part, int64_t k,
                           torch::Tensor out) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(x_i8.is_cuda() && x_i8.is_contiguous() && x_i8.dim() == 2 &&
                  x_i8.scalar_type() == torch::kChar,
              "hi2_moe_gemm_a8: x_i8 must be [R_x, K] int8");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x_i8.data_ptr()) & 15u) == 0u,
              "hi2_moe_gemm_a8: x_i8 must be 16-byte aligned");
  TORCH_CHECK(x_sc.is_cuda() && x_sc.is_contiguous() && x_sc.dim() == 1 &&
                  x_sc.scalar_type() == torch::kFloat32 &&
                  x_sc.size(0) == x_i8.size(0),
              "hi2_moe_gemm_a8: x_sc must be [R_x] float32");
  TORCH_CHECK(x_src_div > 0, "hi2_moe_gemm_a8: x_src_div must be positive");
  TORCH_CHECK(
      k > 0 && k % hv4::kTile == 0 && x_i8.size(1) == k,
      "hi2_moe_gemm_a8: K must be a positive multiple of 128 matching x_i8");
  TORCH_CHECK(block_size_m == 1 || block_size_m == 2 || block_size_m == 4 ||
                  block_size_m == 8,
              "hi2_moe_gemm_a8: block_size_m must be 1, 2, 4 or 8");
  TORCH_CHECK(num_parts >= 1 && rows_per_part > 0,
              "hi2_moe_gemm_a8: invalid num_parts/rows_per_part");
  TORCH_CHECK(sorted_ids.is_cuda() && sorted_ids.is_contiguous() &&
                  sorted_ids.scalar_type() == torch::kInt32 &&
                  expert_ids.is_cuda() && expert_ids.is_contiguous() &&
                  expert_ids.scalar_type() == torch::kInt32 && ntpp.is_cuda() &&
                  ntpp.numel() >= 1 && ntpp.scalar_type() == torch::kInt32,
              "hi2_moe_gemm_a8: invalid routing tensors");
  TORCH_CHECK(
      kcodes_i8.is_cuda() && kcodes_i8.is_contiguous() &&
          kcodes_i8.scalar_type() == torch::kInt32 && bucket_off.is_cuda() &&
          bucket_off.is_contiguous() &&
          bucket_off.scalar_type() == torch::kInt32 && row_scale_i8.is_cuda() &&
          row_scale_i8.is_contiguous() &&
          row_scale_i8.scalar_type() == torch::kFloat32 && part_off.is_cuda() &&
          part_off.is_contiguous() && part_off.scalar_type() == torch::kInt32 &&
          row_id.is_cuda() && row_id.is_contiguous() &&
          row_id.scalar_type() == torch::kUInt16 && width_off.is_cuda() &&
          width_off.is_contiguous() &&
          width_off.scalar_type() == torch::kInt32 && cb2_i8.is_cuda() &&
          cb2_i8.is_contiguous() && cb2_i8.scalar_type() == torch::kInt32 &&
          cb3_i8.is_cuda() && cb3_i8.is_contiguous() &&
          cb3_i8.scalar_type() == torch::kInt32 && cb4_i8.is_cuda() &&
          cb4_i8.is_contiguous() && cb4_i8.scalar_type() == torch::kInt32,
      "hi2_moe_gemm_a8: invalid weight metadata tensors");
  const int64_t pairs = out.size(0);
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16 &&
                  pairs == x_i8.size(0) * x_src_div &&
                  out.size(1) == num_parts * rows_per_part,
              "hi2_moe_gemm_a8: out shape/dtype mismatch");

  const int64_t total_slices = part_off.size(0) - 1;
  TORCH_CHECK(total_slices > 0 && total_slices % num_parts == 0,
              "hi2_moe_gemm_a8: invalid part_off length");
  TORCH_CHECK(width_off.dim() == 2 && width_off.size(0) == total_slices &&
                  width_off.size(1) == 4 && bucket_off.dim() == 2 &&
                  bucket_off.size(0) == total_slices &&
                  bucket_off.size(1) == 4 && cb2_i8.numel() == total_slices &&
                  cb3_i8.dim() == 2 && cb3_i8.size(0) == total_slices &&
                  cb3_i8.size(1) == 2 && cb4_i8.dim() == 2 &&
                  cb4_i8.size(0) == total_slices && cb4_i8.size(1) == 4,
              "hi2_moe_gemm_a8: metadata shape mismatch");
  const int64_t num_experts = total_slices / num_parts;
  const int64_t n_blocks = expert_ids.numel();
  const int64_t grid_y = (block_size_m < 8) ? max_tiles128 : max_tiles64;
  if (pairs == 0 || n_blocks == 0 || grid_y <= 0) return;
  TORCH_CHECK(sorted_ids.numel() >= n_blocks * block_size_m,
              "hi2_moe_gemm_a8: sorted_ids smaller than expert_ids * BM");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x_i8));
  auto stream = at::cuda::getCurrentCUDAStream();

  const auto* x_p = x_i8.data_ptr<int8_t>();
  const auto* xsc_p = x_sc.data_ptr<float>();
  const auto* s_p = sorted_ids.data_ptr<int32_t>();
  const auto* e_p = expert_ids.data_ptr<int32_t>();
  const auto* nt_p = ntpp.data_ptr<int32_t>();
  const auto* kc_p =
      reinterpret_cast<const uint32_t*>(kcodes_i8.data_ptr<int32_t>());
  const auto* bo_p = bucket_off.data_ptr<int32_t>();
  const auto* rs_p = row_scale_i8.data_ptr<float>();
  const auto* po_p = part_off.data_ptr<int32_t>();
  const auto* rid_p = reinterpret_cast<const uint16_t*>(row_id.data_ptr());
  const auto* wo_p = width_off.data_ptr<int32_t>();
  const auto* cb2_p = cb2_i8.data_ptr<int32_t>();
  const auto* cb3_p = cb3_i8.data_ptr<int32_t>();
  const auto* cb4_p = cb4_i8.data_ptr<int32_t>();
  auto* o_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  const dim3 grid(static_cast<unsigned>(n_blocks),
                  static_cast<unsigned>(grid_y),
                  static_cast<unsigned>(num_parts));
  auto launch_splitk = [&]<int BM, int SPLIT_K>() {
    hv4::moe_gemm_a8_v8_splitk_kernel<BM, SPLIT_K>
        <<<grid, dim3(SPLIT_K * 32), 0, stream>>>(
            x_p, xsc_p, static_cast<int>(x_src_div), s_p, e_p, nt_p, kc_p, bo_p,
            rs_p, po_p, rid_p, wo_p, cb2_p, cb3_p, cb4_p, o_p,
            static_cast<int>(pairs), static_cast<int>(num_experts),
            static_cast<int>(num_parts), static_cast<int>(rows_per_part),
            static_cast<int>(k));
  };
  if (block_size_m == 1) {
    launch_splitk.template operator()<1, 8>();
  } else if (block_size_m == 2) {
    launch_splitk.template operator()<2, 4>();
  } else if (block_size_m == 4) {
    launch_splitk.template operator()<4, 2>();
  } else {
    hv4::moe_gemm_a8_v6_kernel<8>
        <<<grid, dim3(hv4::kDecodeThreads), 0, stream>>>(
            x_p, xsc_p, static_cast<int>(x_src_div), s_p, e_p, nt_p, kc_p, bo_p,
            rs_p, po_p, rid_p, wo_p, cb2_p, cb3_p, cb4_p, o_p,
            static_cast<int>(pairs), static_cast<int>(num_experts),
            static_cast<int>(num_parts), static_cast<int>(rows_per_part),
            static_cast<int>(k));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2_moe_prefill_a8_rdna2(
    torch::Tensor x_i8, torch::Tensor x_sc, int64_t x_src_div,
    torch::Tensor sorted_ids, torch::Tensor cta_info, torch::Tensor kcodes_i8,
    torch::Tensor bucket_off, torch::Tensor row_scale_i8,
    torch::Tensor part_off, torch::Tensor row_id, torch::Tensor width_off,
    torch::Tensor cb2_i8, torch::Tensor cb3_i8, torch::Tensor cb4_i8,
    int64_t max_tiles512, int64_t num_parts, int64_t rows_per_part, int64_t k,
    torch::Tensor out) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(x_i8.is_cuda() && x_i8.is_contiguous() && x_i8.dim() == 2 &&
                  x_i8.scalar_type() == torch::kChar,
              "hi2_moe_prefill_a8: x_i8 must be [R_x, K] int8");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x_i8.data_ptr()) & 15u) == 0u,
              "hi2_moe_prefill_a8: x_i8 must be 16-byte aligned");
  TORCH_CHECK(x_sc.is_cuda() && x_sc.is_contiguous() && x_sc.dim() == 1 &&
                  x_sc.scalar_type() == torch::kFloat32 &&
                  x_sc.size(0) == x_i8.size(0),
              "hi2_moe_prefill_a8: x_sc must be [R_x] float32");
  TORCH_CHECK(x_src_div > 0, "hi2_moe_prefill_a8: x_src_div must be positive");
  TORCH_CHECK(k > 0 && k % hv4::kTile == 0 && x_i8.size(1) == k,
              "hi2_moe_prefill_a8: K must be a multiple of 128 matching x_i8");
  TORCH_CHECK(sorted_ids.is_cuda() && sorted_ids.is_contiguous() &&
                  sorted_ids.scalar_type() == torch::kInt32 &&
                  cta_info.is_cuda() && cta_info.is_contiguous() &&
                  cta_info.dim() == 2 && cta_info.size(1) == 4 &&
                  cta_info.scalar_type() == torch::kInt32,
              "hi2_moe_prefill_a8: invalid cta_info / sorted_ids");
  TORCH_CHECK(
      kcodes_i8.is_cuda() && kcodes_i8.is_contiguous() &&
          kcodes_i8.scalar_type() == torch::kInt32 && bucket_off.is_cuda() &&
          bucket_off.is_contiguous() &&
          bucket_off.scalar_type() == torch::kInt32 && row_scale_i8.is_cuda() &&
          row_scale_i8.is_contiguous() &&
          row_scale_i8.scalar_type() == torch::kFloat32 && part_off.is_cuda() &&
          part_off.is_contiguous() && part_off.scalar_type() == torch::kInt32 &&
          row_id.is_cuda() && row_id.is_contiguous() &&
          row_id.scalar_type() == torch::kUInt16 && width_off.is_cuda() &&
          width_off.is_contiguous() &&
          width_off.scalar_type() == torch::kInt32 && cb2_i8.is_cuda() &&
          cb2_i8.is_contiguous() && cb2_i8.scalar_type() == torch::kInt32 &&
          cb3_i8.is_cuda() && cb3_i8.is_contiguous() &&
          cb3_i8.scalar_type() == torch::kInt32 && cb4_i8.is_cuda() &&
          cb4_i8.is_contiguous() && cb4_i8.scalar_type() == torch::kInt32,
      "hi2_moe_prefill_a8: invalid weight metadata tensors");
  const int64_t pairs = out.size(0);
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16 &&
                  pairs == x_i8.size(0) * x_src_div &&
                  out.size(1) == num_parts * rows_per_part,
              "hi2_moe_prefill_a8: out shape/dtype mismatch");

  const int64_t total_slices = part_off.size(0) - 1;
  TORCH_CHECK(total_slices > 0 && total_slices % num_parts == 0,
              "hi2_moe_prefill_a8: invalid part_off");
  const int64_t num_experts = total_slices / num_parts;
  const int64_t n_ctas = cta_info.size(0);
  if (pairs == 0 || n_ctas == 0 || max_tiles512 <= 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x_i8));
  auto stream = at::cuda::getCurrentCUDAStream();

  const auto* x_p = x_i8.data_ptr<int8_t>();
  const auto* xsc_p = x_sc.data_ptr<float>();
  const auto* s_p = sorted_ids.data_ptr<int32_t>();
  const auto* ci_p =
      reinterpret_cast<const int4*>(cta_info.data_ptr<int32_t>());
  const auto* kc_p =
      reinterpret_cast<const uint32_t*>(kcodes_i8.data_ptr<int32_t>());
  const auto* bo_p = bucket_off.data_ptr<int32_t>();
  const auto* rs_p = row_scale_i8.data_ptr<float>();
  const auto* po_p = part_off.data_ptr<int32_t>();
  const auto* rid_p = reinterpret_cast<const uint16_t*>(row_id.data_ptr());
  const auto* wo_p = width_off.data_ptr<int32_t>();
  const auto* cb2_p = cb2_i8.data_ptr<int32_t>();
  const auto* cb3_p = cb3_i8.data_ptr<int32_t>();
  const auto* cb4_p = cb4_i8.data_ptr<int32_t>();
  auto* o_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  const dim3 grid(static_cast<unsigned>(n_ctas),
                  static_cast<unsigned>(max_tiles512),
                  static_cast<unsigned>(num_parts));
  hv4::moe_prefill_a8_v8_kernel<<<grid, dim3(hv4::kPrefillA8NT), 0, stream>>>(
      x_p, xsc_p, static_cast<int>(x_src_div), s_p, ci_p, kc_p, bo_p, rs_p,
      po_p, rid_p, wo_p, cb2_p, cb3_p, cb4_p, o_p, static_cast<int>(pairs),
      static_cast<int>(num_experts), static_cast<int>(num_parts),
      static_cast<int>(rows_per_part), static_cast<int>(k));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {

int64_t validate_a8_stack_meta(
    const char* op_name, const torch::Tensor& kcodes_i8,
    const torch::Tensor& bucket_off, const torch::Tensor& row_scale_i8,
    const torch::Tensor& part_off, const torch::Tensor& row_id,
    const torch::Tensor& width_off, const torch::Tensor& cb2_i8,
    const torch::Tensor& cb3_i8, const torch::Tensor& cb4_i8, int64_t num_parts,
    int64_t rows_per_part) {
  TORCH_CHECK(num_parts >= 1 && rows_per_part > 0, op_name,
              ": invalid num_parts/rows_per_part");
  TORCH_CHECK(
      kcodes_i8.is_cuda() && kcodes_i8.is_contiguous() &&
          kcodes_i8.scalar_type() == torch::kInt32 && bucket_off.is_cuda() &&
          bucket_off.is_contiguous() &&
          bucket_off.scalar_type() == torch::kInt32 && row_scale_i8.is_cuda() &&
          row_scale_i8.is_contiguous() &&
          row_scale_i8.scalar_type() == torch::kFloat32 && part_off.is_cuda() &&
          part_off.is_contiguous() && part_off.scalar_type() == torch::kInt32 &&
          row_id.is_cuda() && row_id.is_contiguous() &&
          row_id.scalar_type() == torch::kUInt16 && width_off.is_cuda() &&
          width_off.is_contiguous() &&
          width_off.scalar_type() == torch::kInt32 && cb2_i8.is_cuda() &&
          cb2_i8.is_contiguous() && cb2_i8.scalar_type() == torch::kInt32 &&
          cb3_i8.is_cuda() && cb3_i8.is_contiguous() &&
          cb3_i8.scalar_type() == torch::kInt32 && cb4_i8.is_cuda() &&
          cb4_i8.is_contiguous() && cb4_i8.scalar_type() == torch::kInt32,
      op_name, ": invalid weight metadata tensors");
  const int64_t total_slices = part_off.size(0) - 1;
  TORCH_CHECK(total_slices > 0 && total_slices % num_parts == 0, op_name,
              ": invalid part_off length");
  TORCH_CHECK(width_off.dim() == 2 && width_off.size(0) == total_slices &&
                  width_off.size(1) == 4 && bucket_off.dim() == 2 &&
                  bucket_off.size(0) == total_slices &&
                  bucket_off.size(1) == 4 && cb2_i8.numel() == total_slices &&
                  cb3_i8.dim() == 2 && cb3_i8.size(0) == total_slices &&
                  cb3_i8.size(1) == 2 && cb4_i8.dim() == 2 &&
                  cb4_i8.size(0) == total_slices && cb4_i8.size(1) == 4,
              op_name, ": metadata shape mismatch");
  return total_slices / num_parts;
}

void launch_a8_gemm_stage(
    const int8_t* x_p, const float* xsc_p, int64_t x_src_div,
    const int32_t* eids_p, const int32_t* s_p, const int32_t* e_p,
    const int32_t* nt_p, const int4* ci_p, int64_t n_blocks, int64_t n_ctas,
    bool use_prefill, bool use_direct, const torch::Tensor& kcodes_i8,
    const torch::Tensor& bucket_off, const torch::Tensor& row_scale_i8,
    const torch::Tensor& part_off, const torch::Tensor& row_id,
    const torch::Tensor& width_off, const torch::Tensor& cb2_i8,
    const torch::Tensor& cb3_i8, const torch::Tensor& cb4_i8, int64_t mt512,
    int64_t mt128, int64_t mt64, int64_t block_size_m, int64_t num_experts,
    int64_t num_parts, int64_t rows_per_part, int64_t k, int64_t pairs,
    __half* o_p, hipStream_t stream) {
  namespace hv4 = vllm::hi2;
  const auto* kc_p =
      reinterpret_cast<const uint32_t*>(kcodes_i8.data_ptr<int32_t>());
  const auto* bo_p = bucket_off.data_ptr<int32_t>();
  const auto* rs_p = row_scale_i8.data_ptr<float>();
  const auto* po_p = part_off.data_ptr<int32_t>();
  const auto* rid_p = reinterpret_cast<const uint16_t*>(row_id.data_ptr());
  const auto* wo_p = width_off.data_ptr<int32_t>();
  const auto* cb2_p = cb2_i8.data_ptr<int32_t>();
  const auto* cb3_p = cb3_i8.data_ptr<int32_t>();
  const auto* cb4_p = cb4_i8.data_ptr<int32_t>();

  if (use_prefill) {
    if (n_ctas == 0 || mt512 <= 0) return;
    const dim3 grid(static_cast<unsigned>(n_ctas), static_cast<unsigned>(mt512),
                    static_cast<unsigned>(num_parts));
    hv4::moe_prefill_a8_v8_kernel<<<grid, dim3(hv4::kPrefillA8NT), 0, stream>>>(
        x_p, xsc_p, static_cast<int>(x_src_div), s_p, ci_p, kc_p, bo_p, rs_p,
        po_p, rid_p, wo_p, cb2_p, cb3_p, cb4_p, o_p, static_cast<int>(pairs),
        static_cast<int>(num_experts), static_cast<int>(num_parts),
        static_cast<int>(rows_per_part), static_cast<int>(k));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  if (use_direct) {
    if (pairs == 0 || mt128 <= 0) return;
    const dim3 dgrid(static_cast<unsigned>(pairs), static_cast<unsigned>(mt128),
                     static_cast<unsigned>(num_parts));
    auto launch_direct = [&]<int SPLIT_K>() {
      hv4::moe_gemm_a8_direct_splitk_kernel<SPLIT_K>
          <<<dgrid, dim3(SPLIT_K * 32), 0, stream>>>(
              x_p, xsc_p, static_cast<int>(x_src_div), eids_p, kc_p, bo_p, rs_p,
              po_p, rid_p, wo_p, cb2_p, cb3_p, cb4_p, o_p,
              static_cast<int>(pairs), static_cast<int>(num_experts),
              static_cast<int>(num_parts), static_cast<int>(rows_per_part),
              static_cast<int>(k));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (pairs <= 64) {
      launch_direct.template operator()<8>();
    } else {
      launch_direct.template operator()<4>();
    }
    return;
  }

  const int64_t grid_y = (block_size_m < 8) ? mt128 : mt64;
  if (n_blocks == 0 || grid_y <= 0) return;
  const dim3 grid(static_cast<unsigned>(n_blocks),
                  static_cast<unsigned>(grid_y),
                  static_cast<unsigned>(num_parts));
  auto launch_splitk = [&]<int BM, int SPLIT_K>() {
    hv4::moe_gemm_a8_v8_splitk_kernel<BM, SPLIT_K>
        <<<grid, dim3(SPLIT_K * 32), 0, stream>>>(
            x_p, xsc_p, static_cast<int>(x_src_div), s_p, e_p, nt_p, kc_p, bo_p,
            rs_p, po_p, rid_p, wo_p, cb2_p, cb3_p, cb4_p, o_p,
            static_cast<int>(pairs), static_cast<int>(num_experts),
            static_cast<int>(num_parts), static_cast<int>(rows_per_part),
            static_cast<int>(k));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  if (block_size_m == 1) {
    launch_splitk.template operator()<1, 8>();
  } else if (block_size_m == 2) {
    launch_splitk.template operator()<2, 4>();
  } else if (block_size_m == 4) {
    launch_splitk.template operator()<4, 2>();
  } else {
    hv4::moe_gemm_a8_v6_kernel<8>
        <<<grid, dim3(hv4::kDecodeThreads), 0, stream>>>(
            x_p, xsc_p, static_cast<int>(x_src_div), s_p, e_p, nt_p, kc_p, bo_p,
            rs_p, po_p, rid_p, wo_p, cb2_p, cb3_p, cb4_p, o_p,
            static_cast<int>(pairs), static_cast<int>(num_experts),
            static_cast<int>(num_parts), static_cast<int>(rows_per_part),
            static_cast<int>(k));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

void launch_swiglu_transform_i8(const __half* gate_up, const int32_t* eids,
                                const __half* inv_cs, int64_t col_off,
                                int64_t act_offset, double gate_cap,
                                double up_cap, int8_t* out_i8, float* out_sc,
                                int64_t P, int64_t act_len, int64_t k_pad,
                                bool has_cs, int64_t act_mode,
                                hipStream_t stream) {
  namespace hv4 = vllm::hi2;
  auto launch = [&](auto mode_tag) {
    constexpr int kMode = decltype(mode_tag)::value;
    hv4::moe_swiglu_transform_i8_kernel<kMode>
        <<<dim3(static_cast<unsigned>(P)), dim3(hv4::kXformI8Threads), 0,
           stream>>>(gate_up, eids, inv_cs, col_off, act_offset,
                     static_cast<float>(gate_cap), static_cast<float>(up_cap),
                     out_i8, out_sc, P, act_len, k_pad, has_cs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  switch (act_mode) {
    case 0:
      launch(std::integral_constant<int, 0>{});
      break;
    case 1:
      launch(std::integral_constant<int, 1>{});
      break;
    case 2:
      launch(std::integral_constant<int, 2>{});
      break;
  }
}

}  // namespace

void hi2_moe_forward_a8_rdna2(
    torch::Tensor x, torch::Tensor flat_expert_ids, torch::Tensor topk_w,
    torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor ntpp,
    torch::Tensor cta_info, torch::Tensor w13_kcodes_i8,
    torch::Tensor w13_bucket_off, torch::Tensor w13_row_scale_i8,
    torch::Tensor w13_part_off, torch::Tensor w13_row_id,
    torch::Tensor w13_width_off, torch::Tensor w13_cb2_i8,
    torch::Tensor w13_cb3_i8, torch::Tensor w13_cb4_i8,
    torch::Tensor w13_inv_col_scale, torch::Tensor w2_kcodes_i8,
    torch::Tensor w2_bucket_off, torch::Tensor w2_row_scale_i8,
    torch::Tensor w2_part_off, torch::Tensor w2_row_id,
    torch::Tensor w2_width_off, torch::Tensor w2_cb2_i8,
    torch::Tensor w2_cb3_i8, torch::Tensor w2_cb4_i8,
    torch::Tensor w2_inv_col_scale, int64_t w13_col_off, int64_t w13_act_offset,
    int64_t w2_col_off, int64_t w2_act_offset, int64_t w13_mt512,
    int64_t w13_mt128, int64_t w13_mt64, int64_t w2_mt512, int64_t w2_mt128,
    int64_t w2_mt64, int64_t block_size_m, int64_t inter_dim,
    int64_t hidden_dim, int64_t k13, int64_t k2, double gate_cap, double up_cap,
    int64_t act_mode, torch::Tensor act_i8, torch::Tensor act_sc,
    torch::Tensor inter_f16, torch::Tensor out) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
                  x.scalar_type() == torch::kFloat16,
              "hi2_moe_forward_a8: x must be [T, H] fp16");
  TORCH_CHECK(topk_w.is_cuda() && topk_w.is_contiguous() && topk_w.dim() == 2 &&
                  topk_w.scalar_type() == torch::kFloat32,
              "hi2_moe_forward_a8: topk_w must be [T, K] fp32");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16,
              "hi2_moe_forward_a8: out must be [T, H] fp16");
  const int64_t T = x.size(0);
  const int64_t top_k = topk_w.size(1);
  const int64_t P = T * top_k;
  TORCH_CHECK(x.size(1) == hidden_dim && topk_w.size(0) == T &&
                  out.size(0) == T && out.size(1) == hidden_dim,
              "hi2_moe_forward_a8: T/H/top_k shape mismatch");
  TORCH_CHECK(top_k > 0 && inter_dim > 0 && hidden_dim > 0,
              "hi2_moe_forward_a8: invalid dimensions");
  TORCH_CHECK(
      k13 > 0 && k13 % hv4::kTile == 0 && k2 > 0 && k2 % hv4::kTile == 0,
      "hi2_moe_forward_a8: k13 and k2 must be multiples of 128");
  TORCH_CHECK(w13_act_offset >= 0 && w13_act_offset + hidden_dim <= k13 &&
                  w2_act_offset >= 0 && w2_act_offset + inter_dim <= k2,
              "hi2_moe_forward_a8: act_offset/len outside K");
  TORCH_CHECK(block_size_m == 1 || block_size_m == 2 || block_size_m == 4 ||
                  block_size_m == 8,
              "hi2_moe_forward_a8: block_size_m must be 1, 2, 4 or 8");
  TORCH_CHECK(act_mode >= 0 && act_mode <= 2,
              "hi2_moe_forward_a8: act_mode must be 0, 1 or 2");

  TORCH_CHECK(flat_expert_ids.is_cuda() && flat_expert_ids.is_contiguous() &&
                  flat_expert_ids.dim() == 1 &&
                  flat_expert_ids.scalar_type() == torch::kInt32 &&
                  flat_expert_ids.size(0) == P,
              "hi2_moe_forward_a8: flat_expert_ids must be [T*K] int32");
  TORCH_CHECK(sorted_ids.is_cuda() && sorted_ids.is_contiguous() &&
                  sorted_ids.scalar_type() == torch::kInt32 &&
                  expert_ids.is_cuda() && expert_ids.is_contiguous() &&
                  expert_ids.scalar_type() == torch::kInt32 && ntpp.is_cuda() &&
                  ntpp.numel() >= 1 && ntpp.scalar_type() == torch::kInt32 &&
                  cta_info.is_cuda() && cta_info.is_contiguous() &&
                  cta_info.scalar_type() == torch::kInt32,
              "hi2_moe_forward_a8: invalid routing/cta tensors");

  const bool use_prefill = cta_info.numel() > 0;
  const bool use_direct = !use_prefill && (sorted_ids.numel() == 0);
  if (use_prefill) {
    TORCH_CHECK(cta_info.dim() == 2 && cta_info.size(1) == 4,
                "hi2_moe_forward_a8: cta_info must be [n_ctas, 4]");
  }
  const int64_t n_blocks = expert_ids.numel();
  const int64_t n_ctas = use_prefill ? cta_info.size(0) : 0;
  if (!use_prefill && !use_direct && n_blocks > 0) {
    TORCH_CHECK(sorted_ids.numel() >= n_blocks * block_size_m,
                "hi2_moe_forward_a8: sorted_ids smaller than expert_ids * BM");
  }

  const int64_t num_experts = validate_a8_stack_meta(
      "hi2_moe_forward_a8(w13)", w13_kcodes_i8, w13_bucket_off,
      w13_row_scale_i8, w13_part_off, w13_row_id, w13_width_off, w13_cb2_i8,
      w13_cb3_i8, w13_cb4_i8, 2, inter_dim);
  const int64_t num_experts_w2 = validate_a8_stack_meta(
      "hi2_moe_forward_a8(w2)", w2_kcodes_i8, w2_bucket_off, w2_row_scale_i8,
      w2_part_off, w2_row_id, w2_width_off, w2_cb2_i8, w2_cb3_i8, w2_cb4_i8, 1,
      hidden_dim);
  TORCH_CHECK(num_experts == num_experts_w2,
              "hi2_moe_forward_a8: w13/w2 expert count mismatch");

  const bool has_cs13 = w13_inv_col_scale.numel() > 0;
  if (has_cs13) {
    TORCH_CHECK(
        w13_inv_col_scale.is_cuda() && w13_inv_col_scale.is_contiguous() &&
            w13_inv_col_scale.dim() == 2 && w13_inv_col_scale.size(1) == k13 &&
            w13_inv_col_scale.scalar_type() == torch::kFloat16,
        "hi2_moe_forward_a8: w13_inv_col_scale must be [E, k13] fp16");
  }
  const bool has_cs2 = w2_inv_col_scale.numel() > 0;
  if (has_cs2) {
    TORCH_CHECK(
        w2_inv_col_scale.is_cuda() && w2_inv_col_scale.is_contiguous() &&
            w2_inv_col_scale.dim() == 2 && w2_inv_col_scale.size(1) == k2 &&
            w2_inv_col_scale.scalar_type() == torch::kFloat16,
        "hi2_moe_forward_a8: w2_inv_col_scale must be [E, k2] fp16");
  }

  const int64_t x13_rows = has_cs13 ? P : T;
  const int64_t x13_sdiv = has_cs13 ? top_k : 1;
  const int64_t gemm13_sdiv = has_cs13 ? 1 : top_k;
  const int64_t need_i8 = std::max(x13_rows * k13, P * k2);
  const int64_t need_sc = std::max(x13_rows, P);
  const int64_t need_f16 = std::max(P * 2 * inter_dim, P * hidden_dim);

  TORCH_CHECK(act_i8.is_cuda() && act_i8.is_contiguous() &&
                  act_i8.scalar_type() == torch::kChar &&
                  act_i8.numel() >= need_i8 &&
                  (reinterpret_cast<uintptr_t>(act_i8.data_ptr()) & 15u) == 0u,
              "hi2_moe_forward_a8: act_i8 workspace too small or unaligned");
  TORCH_CHECK(act_sc.is_cuda() && act_sc.is_contiguous() &&
                  act_sc.scalar_type() == torch::kFloat32 &&
                  act_sc.numel() >= need_sc,
              "hi2_moe_forward_a8: act_sc workspace too small");
  TORCH_CHECK(
      inter_f16.is_cuda() && inter_f16.is_contiguous() &&
          inter_f16.scalar_type() == torch::kFloat16 &&
          inter_f16.numel() >= need_f16 &&
          (reinterpret_cast<uintptr_t>(inter_f16.data_ptr()) & 15u) == 0u,
      "hi2_moe_forward_a8: inter_f16 workspace too small or unaligned");

  if (T == 0) return;
  if (!use_direct && (n_blocks == 0 || (use_prefill && n_ctas == 0))) {
    out.zero_();
    return;
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream();

  int8_t* i8_ptr = act_i8.data_ptr<int8_t>();
  float* sc_ptr = act_sc.data_ptr<float>();
  __half* inter_ptr = reinterpret_cast<__half*>(inter_f16.data_ptr<at::Half>());
  const int32_t* eids_ptr = flat_expert_ids.data_ptr<int32_t>();
  const int32_t* s_p = use_direct ? nullptr : sorted_ids.data_ptr<int32_t>();
  const int32_t* e_p = use_direct ? nullptr : expert_ids.data_ptr<int32_t>();
  const int32_t* nt_p = use_direct ? nullptr : ntpp.data_ptr<int32_t>();
  const int4* ci_p =
      use_prefill ? reinterpret_cast<const int4*>(cta_info.data_ptr<int32_t>())
                  : nullptr;

  // 1. x -> rotated symmetric int8 activations for w13
  hv4::moe_transform_i8_kernel<<<dim3(static_cast<unsigned>(x13_rows)),
                                 dim3(hv4::kXformI8Threads), 0, stream>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()), x13_sdiv,
      has_cs13 ? eids_ptr : nullptr,
      has_cs13 ? reinterpret_cast<const __half*>(
                     w13_inv_col_scale.data_ptr<at::Half>())
               : nullptr,
      w13_col_off, w13_act_offset, i8_ptr, sc_ptr, x13_rows, hidden_dim, k13,
      has_cs13, has_cs13);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // 2. w13 grouped A8 sdot4 GEMM -> gate_up in inter_f16
  launch_a8_gemm_stage(
      i8_ptr, sc_ptr, gemm13_sdiv, eids_ptr, s_p, e_p, nt_p, ci_p, n_blocks,
      n_ctas, use_prefill, use_direct, w13_kcodes_i8, w13_bucket_off,
      w13_row_scale_i8, w13_part_off, w13_row_id, w13_width_off, w13_cb2_i8,
      w13_cb3_i8, w13_cb4_i8, w13_mt512, w13_mt128, w13_mt64, block_size_m,
      num_experts, 2, inter_dim, k13, P, inter_ptr, stream);

  // 3. Fused SwiGLU (act_mode 0/1/2) + FWHT-128 + per-token sym int8 -> act_i8
  launch_swiglu_transform_i8(
      inter_ptr, eids_ptr,
      has_cs2 ? reinterpret_cast<const __half*>(
                    w2_inv_col_scale.data_ptr<at::Half>())
              : nullptr,
      w2_col_off, w2_act_offset, gate_cap, up_cap, i8_ptr, sc_ptr, P, inter_dim,
      k2, has_cs2, act_mode, stream);

  // 4. w2 grouped A8 sdot4 GEMM -> per-pair rows in inter_f16
  launch_a8_gemm_stage(i8_ptr, sc_ptr, 1, eids_ptr, s_p, e_p, nt_p, ci_p,
                       n_blocks, n_ctas, use_prefill, use_direct, w2_kcodes_i8,
                       w2_bucket_off, w2_row_scale_i8, w2_part_off, w2_row_id,
                       w2_width_off, w2_cb2_i8, w2_cb3_i8, w2_cb4_i8, w2_mt512,
                       w2_mt128, w2_mt64, block_size_m, num_experts, 1,
                       hidden_dim, k2, P, inter_ptr, stream);

  // 5. Weighted top-k reduction (uint4 vec8 fast path) -> out
  launch_reduce_v4(inter_ptr, topk_w.data_ptr<float>(), eids_ptr,
                   reinterpret_cast<__half*>(out.data_ptr<at::Half>()), T,
                   top_k, hidden_dim, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2v5_transform_i8_rdna2(torch::Tensor x, torch::Tensor inv_col_scale,
                              int64_t col_seed, int64_t col_off, int64_t rot_in,
                              torch::Tensor out_i8, torch::Tensor out_sc) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
                  x.scalar_type() == torch::kFloat16,
              "hi2v5_transform_i8_rdna2: x must be contiguous [M, K] fp16");
  TORCH_CHECK(
      out_i8.is_cuda() && out_i8.is_contiguous() && out_i8.dim() == 2 &&
          out_i8.scalar_type() == torch::kChar,
      "hi2v5_transform_i8_rdna2: out_i8 must be contiguous [M, K] int8");
  TORCH_CHECK(
      out_sc.is_cuda() && out_sc.is_contiguous() && out_sc.dim() == 1 &&
          out_sc.scalar_type() == torch::kFloat32,
      "hi2v5_transform_i8_rdna2: out_sc must be contiguous [M] float32");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(out_i8.size(0) == M && out_i8.size(1) == K && out_sc.size(0) == M,
              "hi2v5_transform_i8_rdna2: shape mismatch");
  TORCH_CHECK(rot_in == 128 || rot_in == 256 || rot_in == 512,
              "hi2v5_transform_i8_rdna2: rot_in must be 128, 256 or 512");
  TORCH_CHECK(
      K > 0 && K % rot_in == 0,
      "hi2v5_transform_i8_rdna2: K must be a positive multiple of rot_in");
  const bool has_inv_cs = inv_col_scale.numel() > 0;
  if (has_inv_cs) {
    TORCH_CHECK(inv_col_scale.is_cuda() && inv_col_scale.is_contiguous() &&
                    inv_col_scale.numel() == K &&
                    inv_col_scale.scalar_type() == torch::kFloat16,
                "hi2v5_transform_i8_rdna2: inv_col_scale must be [K] fp16");
  }
  if (M == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const auto* sp =
      has_inv_cs
          ? reinterpret_cast<const __half*>(inv_col_scale.data_ptr<at::Half>())
          : nullptr;
  auto* i8p = out_i8.data_ptr<int8_t>();
  auto* scp = out_sc.data_ptr<float>();
  const uint32_t seed_u = static_cast<uint32_t>(col_seed);
  if (rot_in == 128) {
    hv4::hi2v5_transform_i8_kernel<128, false>
        <<<dim3(static_cast<unsigned>(M)), dim3(hv4::kXformI8Threads), 0,
           stream>>>(xp, sp, seed_u, col_off, i8p, scp, M, K, has_inv_cs);
  } else if (rot_in == 256) {
    hv4::hi2v5_transform_i8_kernel<256, false>
        <<<dim3(static_cast<unsigned>(M)), dim3(hv4::kXformI8Threads), 0,
           stream>>>(xp, sp, seed_u, col_off, i8p, scp, M, K, has_inv_cs);
  } else {
    hv4::hi2v5_transform_i8_kernel<512, false>
        <<<dim3(static_cast<unsigned>(M)), dim3(hv4::kXformI8Threads), 0,
           stream>>>(xp, sp, seed_u, col_off, i8p, scp, M, K, has_inv_cs);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2v5_transform_i8_batched_rdna2(torch::Tensor x,
                                      torch::Tensor inv_col_scales,
                                      int64_t col_seed, int64_t col_off,
                                      int64_t rot_in, torch::Tensor out_i8,
                                      torch::Tensor out_sc) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
                  x.scalar_type() == torch::kFloat16,
              "hi2v5_transform_i8_batched_rdna2: x must be [M, K] fp16");
  TORCH_CHECK(inv_col_scales.is_cuda() && inv_col_scales.is_contiguous() &&
                  inv_col_scales.dim() == 2 &&
                  inv_col_scales.scalar_type() == torch::kFloat16,
              "hi2v5_transform_i8_batched_rdna2: inv_col_scales [S, K] fp16");
  TORCH_CHECK(out_i8.is_cuda() && out_i8.is_contiguous() && out_i8.dim() == 3 &&
                  out_i8.scalar_type() == torch::kChar,
              "hi2v5_transform_i8_batched_rdna2: out_i8 [S, M, K] int8");
  TORCH_CHECK(out_sc.is_cuda() && out_sc.is_contiguous() && out_sc.dim() == 2 &&
                  out_sc.scalar_type() == torch::kFloat32,
              "hi2v5_transform_i8_batched_rdna2: out_sc [S, M] fp32");
  const int64_t S = inv_col_scales.size(0);
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(S >= 1 && inv_col_scales.size(1) == K && out_i8.size(0) == S &&
                  out_i8.size(1) == M && out_i8.size(2) == K &&
                  out_sc.size(0) == S && out_sc.size(1) == M,
              "hi2v5_transform_i8_batched_rdna2: shape mismatch");
  TORCH_CHECK(rot_in == 128 || rot_in == 256 || rot_in == 512,
              "hi2v5_transform_i8_batched_rdna2: rot_in 128/256/512");
  TORCH_CHECK(K > 0 && K % rot_in == 0,
              "hi2v5_transform_i8_batched_rdna2: K % rot_in == 0");
  if (M == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const auto* sp =
      reinterpret_cast<const __half*>(inv_col_scales.data_ptr<at::Half>());
  auto* i8p = out_i8.data_ptr<int8_t>();
  auto* scp = out_sc.data_ptr<float>();
  const uint32_t seed_u = static_cast<uint32_t>(col_seed);
  const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(S));
  const dim3 block(hv4::kXformI8Threads);
  if (rot_in == 128) {
    hv4::hi2v5_transform_i8_kernel<128, true><<<grid, block, 0, stream>>>(
        xp, sp, seed_u, col_off, i8p, scp, M, K, true);
  } else if (rot_in == 256) {
    hv4::hi2v5_transform_i8_kernel<256, true><<<grid, block, 0, stream>>>(
        xp, sp, seed_u, col_off, i8p, scp, M, K, true);
  } else {
    hv4::hi2v5_transform_i8_kernel<512, true><<<grid, block, 0, stream>>>(
        xp, sp, seed_u, col_off, i8p, scp, M, K, true);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2v5_dense_gemm_a8_rdna2(torch::Tensor x_i8, torch::Tensor x_sc,
                               torch::Tensor codes, torch::Tensor block_off,
                               torch::Tensor block_nbits,
                               torch::Tensor row_scale, torch::Tensor cb2_i8,
                               torch::Tensor cb3_i8, torch::Tensor cb4_i8,
                               torch::Tensor out, int64_t out_col_off) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(x_i8.is_cuda() && x_i8.is_contiguous() && x_i8.dim() == 2 &&
                  x_i8.scalar_type() == torch::kChar,
              "hi2v5_dense_gemm_a8: x_i8 must be contiguous [M, K] int8");
  TORCH_CHECK(x_sc.is_cuda() && x_sc.is_contiguous() && x_sc.dim() == 1 &&
                  x_sc.scalar_type() == torch::kFloat32,
              "hi2v5_dense_gemm_a8: x_sc must be contiguous [M] float32");
  TORCH_CHECK(codes.is_cuda() && codes.is_contiguous() &&
                  codes.scalar_type() == torch::kInt32,
              "hi2v5_dense_gemm_a8: codes must be int32");
  TORCH_CHECK(block_off.is_cuda() && block_off.is_contiguous() &&
                  block_off.scalar_type() == torch::kInt32 &&
                  block_nbits.is_cuda() && block_nbits.is_contiguous() &&
                  block_nbits.scalar_type() == torch::kUInt8 &&
                  row_scale.is_cuda() && row_scale.is_contiguous() &&
                  row_scale.scalar_type() == torch::kFloat32,
              "hi2v5_dense_gemm_a8: invalid block metadata/row_scale");
  TORCH_CHECK(
      cb2_i8.is_cuda() && cb2_i8.is_contiguous() &&
          cb2_i8.scalar_type() == torch::kInt32 && cb2_i8.numel() == 1 &&
          cb3_i8.is_cuda() && cb3_i8.is_contiguous() &&
          cb3_i8.scalar_type() == torch::kInt32 && cb3_i8.numel() == 2 &&
          cb4_i8.is_cuda() && cb4_i8.is_contiguous() &&
          cb4_i8.scalar_type() == torch::kInt32 && cb4_i8.numel() == 4,
      "hi2v5_dense_gemm_a8: invalid codebook buffers");
  TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.stride(1) == 1 &&
                  out.scalar_type() == torch::kFloat16,
              "hi2v5_dense_gemm_a8: out must be row-major [M, R_total] fp16");

  const int64_t M = x_i8.size(0);
  const int64_t K = x_i8.size(1);
  const int64_t R = row_scale.numel();
  const int64_t g_r = block_nbits.numel();
  TORCH_CHECK(K > 0 && K % hv4::kTile == 0,
              "hi2v5_dense_gemm_a8: K must be % 128 == 0");
  TORCH_CHECK(x_sc.size(0) == M && out.size(0) == M && out_col_off >= 0 &&
                  out_col_off + R <= out.size(1),
              "hi2v5_dense_gemm_a8: out shape/col_off mismatch");
  TORCH_CHECK(block_off.numel() == g_r + 1 && g_r == (R + 63) / 64,
              "hi2v5_dense_gemm_a8: block_off/block_nbits length mismatch");
  if (M == 0 || R == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x_i8));
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* x_p = x_i8.data_ptr<int8_t>();
  const auto* xsc_p = x_sc.data_ptr<float>();
  const auto* kc_p =
      reinterpret_cast<const uint32_t*>(codes.data_ptr<int32_t>());
  const auto* bo_p = block_off.data_ptr<int32_t>();
  const auto* bn_p = block_nbits.data_ptr<uint8_t>();
  const auto* rs_p = row_scale.data_ptr<float>();
  const auto* cb2_p = cb2_i8.data_ptr<int32_t>();
  const auto* cb3_p = cb3_i8.data_ptr<int32_t>();
  const auto* cb4_p = cb4_i8.data_ptr<int32_t>();
  auto* o_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  const int out_stride = static_cast<int>(out.stride(0));
  const int col_off_i = static_cast<int>(out_col_off);

  if (M <= 8) {
    const dim3 grid(static_cast<unsigned>((R + 3) / 4));
    const dim3 block(128);
    if (M == 1) {
      hv4::hi2v5_dense_gemm_a8_decode_kernel<1><<<grid, block, 0, stream>>>(
          x_p, xsc_p, kc_p, bo_p, bn_p, rs_p, cb2_p, cb3_p, cb4_p, o_p,
          static_cast<int>(M), static_cast<int>(R), static_cast<int>(K),
          out_stride, col_off_i);
    } else if (M <= 2) {
      hv4::hi2v5_dense_gemm_a8_decode_kernel<2><<<grid, block, 0, stream>>>(
          x_p, xsc_p, kc_p, bo_p, bn_p, rs_p, cb2_p, cb3_p, cb4_p, o_p,
          static_cast<int>(M), static_cast<int>(R), static_cast<int>(K),
          out_stride, col_off_i);
    } else if (M <= 4) {
      hv4::hi2v5_dense_gemm_a8_decode_kernel<4><<<grid, block, 0, stream>>>(
          x_p, xsc_p, kc_p, bo_p, bn_p, rs_p, cb2_p, cb3_p, cb4_p, o_p,
          static_cast<int>(M), static_cast<int>(R), static_cast<int>(K),
          out_stride, col_off_i);
    } else {
      hv4::hi2v5_dense_gemm_a8_decode_kernel<8><<<grid, block, 0, stream>>>(
          x_p, xsc_p, kc_p, bo_p, bn_p, rs_p, cb2_p, cb3_p, cb4_p, o_p,
          static_cast<int>(M), static_cast<int>(R), static_cast<int>(K),
          out_stride, col_off_i);
    }
  } else {
    const dim3 grid(static_cast<unsigned>(g_r),
                    static_cast<unsigned>((M + 31) / 32));
    hv4::hi2v5_dense_gemm_a8_prefill_kernel<<<grid, dim3(64), 0, stream>>>(
        x_p, xsc_p, kc_p, bo_p, bn_p, rs_p, cb2_p, cb3_p, cb4_p, o_p,
        static_cast<int>(M), static_cast<int>(R), static_cast<int>(K),
        out_stride, col_off_i);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2v5_int8row_lookup_rdna2(torch::Tensor weight_i8,
                                torch::Tensor scale_f16, torch::Tensor ids,
                                torch::Tensor out, int64_t start, int64_t end) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK((weight_i8.is_cuda() || weight_i8.is_pinned()) &&
                  weight_i8.is_contiguous() && weight_i8.dim() == 2 &&
                  weight_i8.scalar_type() == torch::kChar,
              "hi2v5_int8row_lookup: weight_i8 must be contiguous pinned/CUDA "
              "[V, H] int8");
  TORCH_CHECK((scale_f16.is_cuda() || scale_f16.is_pinned()) &&
                  scale_f16.is_contiguous() && scale_f16.dim() == 1 &&
                  scale_f16.scalar_type() == torch::kFloat16,
              "hi2v5_int8row_lookup: scale_f16 must be contiguous pinned/CUDA "
              "[V] fp16");
  TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() &&
                  (ids.scalar_type() == torch::kInt64 ||
                   ids.scalar_type() == torch::kInt32),
              "hi2v5_int8row_lookup: ids must be contiguous int32/int64 CUDA");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() &&
                  out.scalar_type() == torch::kFloat16,
              "hi2v5_int8row_lookup: out must be contiguous fp16 CUDA");

  const int64_t V_local = weight_i8.size(0);
  const int64_t H = weight_i8.size(1);
  const int64_t N = ids.numel();
  TORCH_CHECK(scale_f16.size(0) == V_local && out.numel() == N * H,
              "hi2v5_int8row_lookup: shape mismatch");
  if (N == 0 || H == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(out));
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* w_p = weight_i8.data_ptr<int8_t>();
  const auto* s_p =
      reinterpret_cast<const __half*>(scale_f16.data_ptr<at::Half>());
  auto* o_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  if (ids.scalar_type() == torch::kInt64) {
    hv4::hi2v5_int8row_lookup_kernel<int64_t>
        <<<dim3(static_cast<unsigned>(N)), dim3(64), 0, stream>>>(
            w_p, s_p, ids.data_ptr<int64_t>(), o_p, N, H, V_local, start, end);
  } else {
    hv4::hi2v5_int8row_lookup_kernel<int32_t>
        <<<dim3(static_cast<unsigned>(N)), dim3(64), 0, stream>>>(
            w_p, s_p, ids.data_ptr<int32_t>(), o_p, N, H, V_local, start, end);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2v5_gate_sigmoid_mul_rdna2(torch::Tensor x, torch::Tensor gate_weight,
                                  torch::Tensor out) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
                  x.scalar_type() == torch::kFloat16,
              "hi2v5_gate_sigmoid_mul_rdna2: x must be [M, H] fp16 CUDA");
  TORCH_CHECK(gate_weight.is_cuda() && gate_weight.is_contiguous() &&
                  gate_weight.scalar_type() == torch::kFloat16,
              "hi2v5_gate_sigmoid_mul_rdna2: gate_weight must be fp16 CUDA");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16,
              "hi2v5_gate_sigmoid_mul_rdna2: out must be [M, H] fp16 CUDA");
  const int64_t M = x.size(0);
  const int64_t H = x.size(1);
  TORCH_CHECK(gate_weight.numel() == H && out.size(0) == M && out.size(1) == H,
              "hi2v5_gate_sigmoid_mul_rdna2: shape mismatch");
  if (M == 0 || H == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(out));
  auto stream = at::cuda::getCurrentCUDAStream();
  hv4::hi2v5_gate_sigmoid_mul_kernel<<<dim3(static_cast<unsigned>(M)), dim3(64),
                                       0, stream>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(gate_weight.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()), M, H);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

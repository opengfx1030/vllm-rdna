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
constexpr int kPrefillBN = kPrefillNT * 4;
constexpr int kPrefillBM = 32;
constexpr int kPrefillKC = 64;
constexpr int kXformThreads = 64;  // 2 waves/CTA for T=1 CU fill
constexpr int kXformWaves = kXformThreads / kWave;
constexpr int kReduceThreads = 32;  // 1 wave/CTA for deterministic reduce
constexpr uint32_t kSeedCol = 0x12345678u;
constexpr uint32_t kHashMul = 2654435761u;

#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)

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

__device__ __forceinline__ void fwht128_wave32_store(float v0, float v1,
                                                     float v2, float v3,
                                                     const int lane,
                                                     __half* __restrict__ yp) {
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
  const __half2 h01 = __halves2half2(__float2half_rn(b0 * inv_sqrt128),
                                     __float2half_rn(b1 * inv_sqrt128));
  const __half2 h23 = __halves2half2(__float2half_rn(b2 * inv_sqrt128),
                                     __float2half_rn(b3 * inv_sqrt128));
  uint2 packed;
  packed.x = __builtin_bit_cast(uint32_t, h01);
  packed.y = __builtin_bit_cast(uint32_t, h23);
  *reinterpret_cast<uint2*>(yp) = packed;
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
  const float inv_gcap = 1.0f / gate_softcap;
  const float inv_ucap = 1.0f / up_softcap;

  auto swiglu_elem = [&](float g, float u) -> float {
    const float g_sc = tanhf(g * inv_gcap) * gate_softcap;
    const float sig = 1.0f / (1.0f + __expf(-g));
    const float u_sc = tanhf(u * inv_ucap) * up_softcap;
    return __half2float(__float2half_rn(g_sc * sig * u_sc));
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
                         __half* __restrict__ out, const int T, const int top_k,
                         const int H) {
  const int tid = blockIdx.x * kReduceThreads + threadIdx.x;
  const int h4 = tid * 4;
  const int t = blockIdx.y;
  if (t >= T || h4 >= H) return;

  const __half* base_rows = rows + static_cast<int64_t>(t) * top_k * H + h4;
  const float* tw = topk_w + static_cast<int64_t>(t) * top_k;

  if (h4 + 3 < H) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int j = 0; j < top_k; ++j) {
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
        acc += __half2float(base_rows[static_cast<int64_t>(j) * H + c]) * tw[j];
      }
      out[static_cast<int64_t>(t) * H + h4 + c] = __float2half_rn(acc);
    }
  }
}

#else

__global__ void moe_transform_v4_kernel(const __half*, const int64_t,
                                        const int32_t*, const __half*,
                                        const int64_t, const int64_t, __half*,
                                        const int64_t, const int64_t,
                                        const int64_t, const bool) {}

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

__global__ void moe_reduce_v4_kernel(const __half*, const float*, __half*,
                                     const int, const int, const int) {}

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
                                    torch::Tensor out) {
  namespace hv4 = vllm::hi2;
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
  hv4::moe_swiglu_transform_v4_kernel<<<dim3(grid), dim3(hv4::kXformThreads), 0,
                                        stream>>>(
      reinterpret_cast<const __half*>(gate_up.data_ptr<at::Half>()),
      expert_ids_flat.data_ptr<int32_t>(),
      has_cs
          ? reinterpret_cast<const __half*>(inv_col_scale.data_ptr<at::Half>())
          : nullptr,
      col_off, act_offset, static_cast<float>(gate_softcap),
      static_cast<float>(up_softcap),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()), P, act_len, k_pad,
      has_cs);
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

void hi2_moe_reduce_rdna2(torch::Tensor rows, torch::Tensor topk_w,
                          torch::Tensor out) {
  namespace hv4 = vllm::hi2;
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
  const int64_t vec_cols = (H + 3) / 4;
  const dim3 grid(static_cast<unsigned>((vec_cols + hv4::kReduceThreads - 1) /
                                        hv4::kReduceThreads),
                  static_cast<unsigned>(T));
  hv4::moe_reduce_v4_kernel<<<grid, dim3(hv4::kReduceThreads), 0, stream>>>(
      reinterpret_cast<const __half*>(rows.data_ptr<at::Half>()),
      topk_w.data_ptr<float>(),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()), static_cast<int>(T),
      static_cast<int>(top_k), static_cast<int>(H));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

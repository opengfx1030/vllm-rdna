// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// hi2 (HadamardINT2-FP16 spec v4.0/v4.1) RDNA2 (gfx1030) kernels.
//
// Normative contract (see hi2/docs/format-spec-v4.md):
//   * 1D FWHT-128 activation transform with Knuth hash signs
//   SEED_COL=0x12345678
//     keyed by global column offset col_off (+ optional 1/col_scale).
//     Zero-LDS wave32 butterfly (4 elements per lane, 2 in-lane + 5
//     __shfl_xor).
//   * Per-row 2/3/4-bit ragged weights with hoisted fp16 row_scale applied once
//     in the wave reduction epilogue.
//   * Plane-major SoA INT3 groups (w0[0..ng-1], w1[ng..2*ng-1],
//   s[2*ng..3*ng-1])
//     repacked in-place at load time for coalesced wave32 HBM reads.
//   * Direct consumption of inkling2_glue_moe_route's BM in {1, 2, 4, 8}
//   layout:
//       - BM=1: 2 rows/wave sharing uint4 x_rot reads when both rows match
//       width
//       - BM=2/4/8: weight-stationary multi-token register tiling acc[BM]
//       - Per-CTA LDS LUTs (3.25 KiB total) populated from per-slice
//       cb2/cb3/cb4
//         tensors (fallback to normative gauss_lm tables when omitted)
//       - Plain deterministic fp16 row stores + fp32 ascending-k topk
//       reduction.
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
constexpr int kThreads = 256;
constexpr int kWavesPerBlk = kThreads / kWave;  // 8
constexpr uint32_t kSeedCol = 0x12345678u;
constexpr uint32_t kHashMul = 2654435761u;

#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)

typedef _Float16 v2h __attribute__((ext_vector_type(2)));

__device__ __forceinline__ v2h as_v2h(uint32_t u) {
  union {
    uint32_t u;
    v2h h;
  } cvt;
  cvt.u = u;
  return cvt.h;
}

__device__ __forceinline__ float pw_sgn(uint32_t seed, int64_t idx) {
  const uint32_t h = (seed ^ static_cast<uint32_t>(idx)) * kHashMul;
  return ((h >> 31) & 1u) ? -1.0f : 1.0f;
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
  // Stage 1 & 2 (strides 1, 2 in registers)
  const float a0 = v0 + v1, a1 = v0 - v1;
  const float a2 = v2 + v3, a3 = v2 - v3;
  float b0 = a0 + a2, b1 = a1 + a3;
  float b2 = a0 - a2, b3 = a1 - a3;

  // Stages 3..7 (strides 4..64 across wave32 lanes)
  #pragma unroll
  for (int bit = 1; bit < kWave; bit <<= 1) {
    const float sgn = (lane & bit) ? -1.0f : 1.0f;
    b0 = sgn * b0 + __shfl_xor(b0, bit, kWave);
    b1 = sgn * b1 + __shfl_xor(b1, bit, kWave);
    b2 = sgn * b2 + __shfl_xor(b2, bit, kWave);
    b3 = sgn * b3 + __shfl_xor(b3, bit, kWave);
  }

  constexpr float inv_sqrt128 = 0.08838834764831844f;
  yp[0] = __float2half_rn(b0 * inv_sqrt128);
  yp[1] = __float2half_rn(b1 * inv_sqrt128);
  yp[2] = __float2half_rn(b2 * inv_sqrt128);
  yp[3] = __float2half_rn(b3 * inv_sqrt128);
}

// ---------------------------------------------------------------------------
// 1. Wave32 zero-LDS MoE 1D FWHT-128 activation transform
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads)
    moe_transform_v4_kernel(const __half* __restrict__ x, const int64_t src_div,
                            const int32_t* __restrict__ expert_ids_flat,
                            const __half* __restrict__ col_scale,
                            const int64_t col_off, const int64_t act_offset,
                            __half* __restrict__ out, const int64_t P,
                            const int64_t act_len, const int64_t k_pad,
                            const bool has_col_scale) {
  const int64_t wave_idx =
      static_cast<int64_t>(blockIdx.x) * kWavesPerBlk + (threadIdx.x / kWave);
  const int64_t tiles_per_row = k_pad / kTile;
  const int64_t p = wave_idx / tiles_per_row;
  if (p >= P) return;
  const int64_t t = wave_idx % tiles_per_row;
  const int lane = threadIdx.x & (kWave - 1);
  const int64_t base_col = t * kTile + lane * 4;
  __half* yp = out + p * k_pad + base_col;

  const int32_t e = expert_ids_flat[p];
  if (e < 0) {
    yp[0] = __float2half(0.0f);
    yp[1] = __float2half(0.0f);
    yp[2] = __float2half(0.0f);
    yp[3] = __float2half(0.0f);
    return;
  }

  const __half* xp = x + (p / src_div) * act_len;
  const __half* sp =
      has_col_scale ? (col_scale + static_cast<int64_t>(e) * k_pad + base_col)
                    : nullptr;

  float v[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int64_t local_c = base_col + j;
    const int64_t src_c = local_c - act_offset;
    float val = 0.0f;
    if (src_c >= 0 && src_c < act_len) {
      val = __half2float(xp[src_c]);
      if (sp != nullptr) {
        val /= __half2float(sp[j]);
      }
      val *= pw_sgn(kSeedCol, col_off + local_c);
    }
    v[j] = val;
  }
  fwht128_wave32_store(v[0], v[1], v[2], v[3], lane, yp);
}

// ---------------------------------------------------------------------------
// 2. Fused Inkling-2 Softcapped SwiGLU + Wave32 zero-LDS 1D FWHT-128
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads) moe_swiglu_transform_v4_kernel(
    const __half* __restrict__ gate_up,
    const int32_t* __restrict__ expert_ids_flat,
    const __half* __restrict__ col_scale, const int64_t col_off,
    const int64_t act_offset, const float gate_softcap, const float up_softcap,
    __half* __restrict__ out, const int64_t P, const int64_t act_len,
    const int64_t k_pad, const bool has_col_scale) {
  const int64_t wave_idx =
      static_cast<int64_t>(blockIdx.x) * kWavesPerBlk + (threadIdx.x / kWave);
  const int64_t tiles_per_row = k_pad / kTile;
  const int64_t p = wave_idx / tiles_per_row;
  if (p >= P) return;
  const int64_t t = wave_idx % tiles_per_row;
  const int lane = threadIdx.x & (kWave - 1);
  const int64_t base_col = t * kTile + lane * 4;
  __half* yp = out + p * k_pad + base_col;

  const int32_t e = expert_ids_flat[p];
  if (e < 0) {
    yp[0] = __float2half(0.0f);
    yp[1] = __float2half(0.0f);
    yp[2] = __float2half(0.0f);
    yp[3] = __float2half(0.0f);
    return;
  }

  const __half* gate_p = gate_up + p * (2 * act_len);
  const __half* up_p = gate_p + act_len;
  const __half* sp =
      has_col_scale ? (col_scale + static_cast<int64_t>(e) * k_pad + base_col)
                    : nullptr;
  const float inv_gcap = 1.0f / gate_softcap;
  const float inv_ucap = 1.0f / up_softcap;

  float v[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int64_t local_c = base_col + j;
    const int64_t src_c = local_c - act_offset;
    float val = 0.0f;
    if (src_c >= 0 && src_c < act_len) {
      const float g = __half2float(gate_p[src_c]);
      const float u = __half2float(up_p[src_c]);
      const float g_sc = tanhf(g * inv_gcap) * gate_softcap;
      const float sig = 1.0f / (1.0f + expf(-g));
      const float u_sc = tanhf(u * inv_ucap) * up_softcap;
      // Round SwiGLU output once to fp16 to match standalone
      // inkling2_glue_swiglu.
      val = __half2float(__float2half_rn(g_sc * sig * u_sc));
      if (sp != nullptr) {
        val /= __half2float(sp[j]);
      }
      val *= pw_sgn(kSeedCol, col_off + local_c);
    }
    v[j] = val;
  }
  fwht128_wave32_store(v[0], v[1], v[2], v[3], lane, yp);
}

// ---------------------------------------------------------------------------
// 3. Per-CTA LDS codebook initialization + SoA INT3/INT4/INT2 MoE GEMM
// ---------------------------------------------------------------------------
__device__ __forceinline__ void populate_codebook_lds(
    const int cb_idx, const uint16_t* __restrict__ cb2,
    const uint16_t* __restrict__ cb3, const uint16_t* __restrict__ cb4,
    const bool has_cb2, const bool has_cb3, const bool has_cb4,
    uint2* __restrict__ lds_i2, uint32_t* __restrict__ lds_i3_s64,
    uint32_t* __restrict__ lds_i4) {
  // Normative gauss_lm fp16 bit patterns (format-spec-v4.md Section 2.3).
  static constexpr uint16_t kGauss2[4] = {0xbe0bu, 0xb73fu, 0x373fu, 0x3e0bu};
  static constexpr uint16_t kGauss3[8] = {0xc04eu, 0xbd60u, 0xba0cu, 0xb3d8u,
                                          0x33d8u, 0x3a0cu, 0x3d60u, 0x404eu};
  static constexpr uint16_t kGauss4[16] = {
      0xc177u, 0xc023u, 0xbe78u, 0xbd06u, 0xbb89u, 0xb940u, 0xb635u, 0xb01bu,
      0x301bu, 0x3635u, 0x3940u, 0x3b89u, 0x3d06u, 0x3e78u, 0x4023u, 0x4177u};

  __shared__ uint16_t s_cb2[4];
  __shared__ uint16_t s_cb3[8];
  __shared__ uint16_t s_cb4[16];

  const uint32_t t = threadIdx.x;
  if (t < 4u) {
    s_cb2[t] = has_cb2 ? cb2[static_cast<int64_t>(cb_idx) * 4 + t] : kGauss2[t];
  } else if (t < 12u) {
    const uint32_t i = t - 4u;
    s_cb3[i] = has_cb3 ? cb3[static_cast<int64_t>(cb_idx) * 8 + i] : kGauss3[i];
  } else if (t < 28u) {
    const uint32_t i = t - 12u;
    s_cb4[i] =
        has_cb4 ? cb4[static_cast<int64_t>(cb_idx) * 16 + i] : kGauss4[i];
  }
  __syncthreads();

  if (t < 256u) {
    const uint32_t w2_lo = static_cast<uint32_t>(s_cb2[t & 3u]) |
                           (static_cast<uint32_t>(s_cb2[(t >> 2) & 3u]) << 16);
    const uint32_t w2_hi = static_cast<uint32_t>(s_cb2[(t >> 4) & 3u]) |
                           (static_cast<uint32_t>(s_cb2[(t >> 6) & 3u]) << 16);
    lds_i2[t] = make_uint2(w2_lo, w2_hi);
    lds_i4[t] = static_cast<uint32_t>(s_cb4[t & 0xFu]) |
                (static_cast<uint32_t>(s_cb4[t >> 4]) << 16);
    if (t < 64u) {
      const uint32_t u4 = t & 0xFu;
      const uint32_t s2 = t >> 4;
      const uint32_t m0 = u4 & 3u;
      const uint32_t m1 = u4 >> 2;
      const uint32_t c0 = (s2 & 1u) ? (3u - m0) : (4u + m0);
      const uint32_t c1 = (s2 & 2u) ? (3u - m1) : (4u + m1);
      lds_i3_s64[t] = static_cast<uint32_t>(s_cb3[c0]) |
                      (static_cast<uint32_t>(s_cb3[c1]) << 16);
    }
  }
  __syncthreads();
}

__device__ __forceinline__ float dot8_i3_s64(
    const uint32_t w, const uint32_t s16, const uint4 xa, const uint4 xb,
    const uint32_t* __restrict__ lds_i3_s64, float acc) {
  acc = __builtin_amdgcn_fdot2(
      as_v2h(lds_i3_s64[((s16 & 0x0003u) << 4) | (w & 0xFu)]), as_v2h(xa.x),
      acc, false);
  acc = __builtin_amdgcn_fdot2(
      as_v2h(lds_i3_s64[((s16 & 0x000Cu) << 2) | ((w >> 4) & 0xFu)]),
      as_v2h(xa.y), acc, false);
  acc = __builtin_amdgcn_fdot2(
      as_v2h(lds_i3_s64[(s16 & 0x0030u) | ((w >> 8) & 0xFu)]), as_v2h(xa.z),
      acc, false);
  acc = __builtin_amdgcn_fdot2(
      as_v2h(lds_i3_s64[((s16 >> 2) & 0x30u) | ((w >> 12) & 0xFu)]),
      as_v2h(xa.w), acc, false);
  acc = __builtin_amdgcn_fdot2(
      as_v2h(lds_i3_s64[((s16 >> 4) & 0x30u) | ((w >> 16) & 0xFu)]),
      as_v2h(xb.x), acc, false);
  acc = __builtin_amdgcn_fdot2(
      as_v2h(lds_i3_s64[((s16 >> 6) & 0x30u) | ((w >> 20) & 0xFu)]),
      as_v2h(xb.y), acc, false);
  acc = __builtin_amdgcn_fdot2(
      as_v2h(lds_i3_s64[((s16 >> 8) & 0x30u) | ((w >> 24) & 0xFu)]),
      as_v2h(xb.z), acc, false);
  acc = __builtin_amdgcn_fdot2(
      as_v2h(lds_i3_s64[((s16 >> 10) & 0x30u) | ((w >> 28) & 0xFu)]),
      as_v2h(xb.w), acc, false);
  return acc;
}

__device__ __forceinline__ float single_row_dot_v4(
    const int nb, const uint32_t* __restrict__ row_w,
    const uint4* __restrict__ xv4, const int k, const int lane,
    const uint2* __restrict__ lds_i2, const uint32_t* __restrict__ lds_i3_s64,
    const uint32_t* __restrict__ lds_i4) {
  float acc = 0.0f;
  if (nb == 4) {
    const int nwords = k / 8;
    for (int wi = lane; wi < nwords; wi += kWave) {
      const uint4 x4 = xv4[wi];
      const uint32_t w = row_w[wi];
      acc = __builtin_amdgcn_fdot2(as_v2h(lds_i4[w & 0xFFu]), as_v2h(x4.x), acc,
                                   false);
      acc = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w >> 8) & 0xFFu]),
                                   as_v2h(x4.y), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w >> 16) & 0xFFu]),
                                   as_v2h(x4.z), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w >> 24) & 0xFFu]),
                                   as_v2h(x4.w), acc, false);
    }
  } else if (nb == 3) {
    const int ng = k / 32;
    for (int g = lane; g < ng; g += kWave) {
      const uint4 x0 = xv4[g * 4 + 0];
      const uint4 x1 = xv4[g * 4 + 1];
      const uint4 x2 = xv4[g * 4 + 2];
      const uint4 x3 = xv4[g * 4 + 3];
      const uint32_t w0 = row_w[g];
      const uint32_t w1 = row_w[ng + g];
      const uint32_t s = row_w[2 * ng + g];
      acc = dot8_i3_s64(w0, s & 0xFFFFu, x0, x1, lds_i3_s64, acc);
      acc = dot8_i3_s64(w1, s >> 16, x2, x3, lds_i3_s64, acc);
    }
  } else {
    const int nwords = k / 16;
    for (int wi = lane; wi < nwords; wi += kWave) {
      const uint4 x0 = xv4[wi * 2 + 0];
      const uint4 x1 = xv4[wi * 2 + 1];
      const uint32_t w = row_w[wi];
      const uint2 a0 = lds_i2[w & 0xFFu];
      const uint2 a1 = lds_i2[(w >> 8) & 0xFFu];
      const uint2 a2 = lds_i2[(w >> 16) & 0xFFu];
      const uint2 a3 = lds_i2[(w >> 24) & 0xFFu];
      acc = __builtin_amdgcn_fdot2(as_v2h(a0.x), as_v2h(x0.x), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a0.y), as_v2h(x0.y), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a1.x), as_v2h(x0.z), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a1.y), as_v2h(x0.w), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a2.x), as_v2h(x1.x), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a2.y), as_v2h(x1.y), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a3.x), as_v2h(x1.z), acc, false);
      acc = __builtin_amdgcn_fdot2(as_v2h(a3.y), as_v2h(x1.w), acc, false);
    }
  }
  return wave_reduce_sum(acc);
}

// BM == 1 kernel: 2 rows per wave32 sharing uint4 x_rot loads when row0/row1
// match width.
__global__ void __launch_bounds__(kThreads) moe_gemm_v4_bm1_kernel(
    const __half* __restrict__ x_rot, const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ ntpp,
    const uint32_t* __restrict__ codes, const int32_t* __restrict__ code_off,
    const __half* __restrict__ row_scale, const uint8_t* __restrict__ row_nbits,
    const int32_t* __restrict__ part_off, const uint16_t* __restrict__ cb2,
    const uint16_t* __restrict__ cb3, const uint16_t* __restrict__ cb4,
    __half* __restrict__ out, const int pairs, const int num_experts,
    const int num_parts, const int rows_per_part, const int k,
    const bool has_cb2, const bool has_cb3, const bool has_cb4) {
  __shared__ uint2 lds_i2[256];
  __shared__ uint32_t lds_i3_s64[64];
  __shared__ uint32_t lds_i4[256];

  const int bid = blockIdx.x;
  if (bid >= ntpp[0]) return;
  const int pid = sorted_ids[bid];
  if (pid < 0 || pid >= pairs) return;
  const int part = blockIdx.z;
  const int64_t out_stride = static_cast<int64_t>(num_parts) * rows_per_part;
  __half* out_row = out + static_cast<int64_t>(pid) * out_stride +
                    static_cast<int64_t>(part) * rows_per_part;
  const int e = expert_ids[bid];
  if (e < 0 || e >= num_experts) {
    const int wave = threadIdx.x / kWave;
    const int lane = threadIdx.x & (kWave - 1);
    if (lane == 0) {
      const int lrow0 = (blockIdx.y * kWavesPerBlk + wave) * 2;
      if (lrow0 < rows_per_part) out_row[lrow0] = __float2half(0.0f);
      if (lrow0 + 1 < rows_per_part) out_row[lrow0 + 1] = __float2half(0.0f);
    }
    return;
  }

  const int cb_idx = e * num_parts + part;
  populate_codebook_lds(cb_idx, cb2, cb3, cb4, has_cb2, has_cb3, has_cb4,
                        lds_i2, lds_i3_s64, lds_i4);

  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x & (kWave - 1);
  const int lrow0 = (blockIdx.y * kWavesPerBlk + wave) * 2;
  if (lrow0 >= rows_per_part) return;
  const int lrow1 = lrow0 + 1;
  const bool has1 = lrow1 < rows_per_part;

  const int base_row = part_off[cb_idx];
  const int grow0 = base_row + lrow0;
  const int grow1 = base_row + lrow1;
  const int nb0 = row_nbits[grow0];
  const int nb1 = has1 ? row_nbits[grow1] : 0;

  const uint4* xv4 =
      reinterpret_cast<const uint4*>(x_rot + static_cast<int64_t>(pid) * k);

  const uint32_t* r0_w = codes + static_cast<int64_t>(code_off[grow0]);

  if (has1 && nb0 == nb1) {
    const uint32_t* r1_w = codes + static_cast<int64_t>(code_off[grow1]);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (nb0 == 4) {
      const int nwords = k / 8;
      for (int wi = lane; wi < nwords; wi += kWave) {
        const uint4 x4 = xv4[wi];
        const uint32_t w0 = r0_w[wi];
        const uint32_t w1 = r1_w[wi];
        acc0 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[w0 & 0xFFu]), as_v2h(x4.x),
                                      acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w0 >> 8) & 0xFFu]),
                                      as_v2h(x4.y), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w0 >> 16) & 0xFFu]),
                                      as_v2h(x4.z), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w0 >> 24) & 0xFFu]),
                                      as_v2h(x4.w), acc0, false);

        acc1 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[w1 & 0xFFu]), as_v2h(x4.x),
                                      acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w1 >> 8) & 0xFFu]),
                                      as_v2h(x4.y), acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w1 >> 16) & 0xFFu]),
                                      as_v2h(x4.z), acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(lds_i4[(w1 >> 24) & 0xFFu]),
                                      as_v2h(x4.w), acc1, false);
      }
    } else if (nb0 == 3) {
      const int ng = k / 32;
      for (int g = lane; g < ng; g += kWave) {
        const uint4 x0 = xv4[g * 4 + 0];
        const uint4 x1 = xv4[g * 4 + 1];
        const uint4 x2 = xv4[g * 4 + 2];
        const uint4 x3 = xv4[g * 4 + 3];

        const uint32_t r0_w0 = r0_w[g];
        const uint32_t r0_w1 = r0_w[ng + g];
        const uint32_t r0_s = r0_w[2 * ng + g];
        acc0 = dot8_i3_s64(r0_w0, r0_s & 0xFFFFu, x0, x1, lds_i3_s64, acc0);
        acc0 = dot8_i3_s64(r0_w1, r0_s >> 16, x2, x3, lds_i3_s64, acc0);

        const uint32_t r1_w0 = r1_w[g];
        const uint32_t r1_w1 = r1_w[ng + g];
        const uint32_t r1_s = r1_w[2 * ng + g];
        acc1 = dot8_i3_s64(r1_w0, r1_s & 0xFFFFu, x0, x1, lds_i3_s64, acc1);
        acc1 = dot8_i3_s64(r1_w1, r1_s >> 16, x2, x3, lds_i3_s64, acc1);
      }
    } else {
      const int nwords = k / 16;
      for (int wi = lane; wi < nwords; wi += kWave) {
        const uint4 x0 = xv4[wi * 2 + 0];
        const uint4 x1 = xv4[wi * 2 + 1];
        const uint32_t w0 = r0_w[wi];
        const uint32_t w1 = r1_w[wi];

        const uint2 a0 = lds_i2[w0 & 0xFFu];
        const uint2 a1 = lds_i2[(w0 >> 8) & 0xFFu];
        const uint2 a2 = lds_i2[(w0 >> 16) & 0xFFu];
        const uint2 a3 = lds_i2[(w0 >> 24) & 0xFFu];
        acc0 = __builtin_amdgcn_fdot2(as_v2h(a0.x), as_v2h(x0.x), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(a0.y), as_v2h(x0.y), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(a1.x), as_v2h(x0.z), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(a1.y), as_v2h(x0.w), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(a2.x), as_v2h(x1.x), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(a2.y), as_v2h(x1.y), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(a3.x), as_v2h(x1.z), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(a3.y), as_v2h(x1.w), acc0, false);

        const uint2 b0 = lds_i2[w1 & 0xFFu];
        const uint2 b1 = lds_i2[(w1 >> 8) & 0xFFu];
        const uint2 b2 = lds_i2[(w1 >> 16) & 0xFFu];
        const uint2 b3 = lds_i2[(w1 >> 24) & 0xFFu];
        acc1 = __builtin_amdgcn_fdot2(as_v2h(b0.x), as_v2h(x0.x), acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(b0.y), as_v2h(x0.y), acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(b1.x), as_v2h(x0.z), acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(b1.y), as_v2h(x0.w), acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(b2.x), as_v2h(x1.x), acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(b2.y), as_v2h(x1.y), acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(b3.x), as_v2h(x1.z), acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(b3.y), as_v2h(x1.w), acc1, false);
      }
    }
    acc0 = wave_reduce_sum(acc0);
    acc1 = wave_reduce_sum(acc1);
    if (lane == 0) {
      out_row[lrow0] = __float2half_rn(acc0 * __half2float(row_scale[grow0]));
      out_row[lrow1] = __float2half_rn(acc1 * __half2float(row_scale[grow1]));
    }
    return;
  }

  const float acc0 =
      single_row_dot_v4(nb0, r0_w, xv4, k, lane, lds_i2, lds_i3_s64, lds_i4);
  if (lane == 0) {
    out_row[lrow0] = __float2half_rn(acc0 * __half2float(row_scale[grow0]));
  }
  if (has1) {
    const uint32_t* r1_w = codes + static_cast<int64_t>(code_off[grow1]);
    const float acc1 =
        single_row_dot_v4(nb1, r1_w, xv4, k, lane, lds_i2, lds_i3_s64, lds_i4);
    if (lane == 0) {
      out_row[lrow1] = __float2half_rn(acc1 * __half2float(row_scale[grow1]));
    }
  }
}

// BM in {2, 4, 8}: weight-stationary register tiling across up to BM tokens per
// expert block.
template <int BM>
__global__ void __launch_bounds__(kThreads) moe_gemm_v4_bm_kernel(
    const __half* __restrict__ x_rot, const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ ntpp,
    const uint32_t* __restrict__ codes, const int32_t* __restrict__ code_off,
    const __half* __restrict__ row_scale, const uint8_t* __restrict__ row_nbits,
    const int32_t* __restrict__ part_off, const uint16_t* __restrict__ cb2,
    const uint16_t* __restrict__ cb3, const uint16_t* __restrict__ cb4,
    __half* __restrict__ out, const int pairs, const int num_experts,
    const int num_parts, const int rows_per_part, const int k,
    const bool has_cb2, const bool has_cb3, const bool has_cb4) {
  __shared__ uint2 lds_i2[256];
  __shared__ uint32_t lds_i3_s64[64];
  __shared__ uint32_t lds_i4[256];

  const int bid = blockIdx.x;
  if (bid * BM >= ntpp[0]) return;
  const int e = expert_ids[bid];
  if (e < 0 || e >= num_experts) {
    const int wave = threadIdx.x / kWave;
    const int lane = threadIdx.x & (kWave - 1);
    const int lrow = blockIdx.y * kWavesPerBlk + wave;
    if (lrow < rows_per_part && lane < BM) {
      const int pid = sorted_ids[bid * BM + lane];
      if (pid >= 0 && pid < pairs) {
        const int64_t out_stride =
            static_cast<int64_t>(num_parts) * rows_per_part;
        const int64_t out_col =
            static_cast<int64_t>(blockIdx.z) * rows_per_part + lrow;
        out[static_cast<int64_t>(pid) * out_stride + out_col] =
            __float2half(0.0f);
      }
    }
    return;
  }

  const int part = blockIdx.z;
  const int cb_idx = e * num_parts + part;
  populate_codebook_lds(cb_idx, cb2, cb3, cb4, has_cb2, has_cb3, has_cb4,
                        lds_i2, lds_i3_s64, lds_i4);

  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x & (kWave - 1);
  const int lrow = blockIdx.y * kWavesPerBlk + wave;
  if (lrow >= rows_per_part) return;

  const int grow = part_off[cb_idx] + lrow;
  const int nb = row_nbits[grow];
  const uint32_t* row_w = codes + static_cast<int64_t>(code_off[grow]);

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

  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  if (nb == 4) {
    const int nwords = k / 8;
    for (int wi = lane; wi < nwords; wi += kWave) {
      const uint32_t w = row_w[wi];
      const v2h wv0 = as_v2h(lds_i4[w & 0xFFu]);
      const v2h wv1 = as_v2h(lds_i4[(w >> 8) & 0xFFu]);
      const v2h wv2 = as_v2h(lds_i4[(w >> 16) & 0xFFu]);
      const v2h wv3 = as_v2h(lds_i4[(w >> 24) & 0xFFu]);
  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (xv4[m] != nullptr) {
          const uint4 x4 = xv4[m][wi];
          float c = acc[m];
          c = __builtin_amdgcn_fdot2(wv0, as_v2h(x4.x), c, false);
          c = __builtin_amdgcn_fdot2(wv1, as_v2h(x4.y), c, false);
          c = __builtin_amdgcn_fdot2(wv2, as_v2h(x4.z), c, false);
          c = __builtin_amdgcn_fdot2(wv3, as_v2h(x4.w), c, false);
          acc[m] = c;
        }
      }
    }
  } else if (nb == 3) {
    const int ng = k / 32;
    for (int g = lane; g < ng; g += kWave) {
      const uint32_t w0 = row_w[g];
      const uint32_t w1 = row_w[ng + g];
      const uint32_t s = row_w[2 * ng + g];
      const uint32_t s0 = s & 0xFFFFu;
      const uint32_t s1 = s >> 16;

      const v2h a0 = as_v2h(lds_i3_s64[((s0 & 0x0003u) << 4) | (w0 & 0xFu)]);
      const v2h a1 =
          as_v2h(lds_i3_s64[((s0 & 0x000Cu) << 2) | ((w0 >> 4) & 0xFu)]);
      const v2h a2 = as_v2h(lds_i3_s64[(s0 & 0x0030u) | ((w0 >> 8) & 0xFu)]);
      const v2h a3 =
          as_v2h(lds_i3_s64[((s0 >> 2) & 0x30u) | ((w0 >> 12) & 0xFu)]);
      const v2h a4 =
          as_v2h(lds_i3_s64[((s0 >> 4) & 0x30u) | ((w0 >> 16) & 0xFu)]);
      const v2h a5 =
          as_v2h(lds_i3_s64[((s0 >> 6) & 0x30u) | ((w0 >> 20) & 0xFu)]);
      const v2h a6 =
          as_v2h(lds_i3_s64[((s0 >> 8) & 0x30u) | ((w0 >> 24) & 0xFu)]);
      const v2h a7 =
          as_v2h(lds_i3_s64[((s0 >> 10) & 0x30u) | ((w0 >> 28) & 0xFu)]);

      const v2h b0 = as_v2h(lds_i3_s64[((s1 & 0x0003u) << 4) | (w1 & 0xFu)]);
      const v2h b1 =
          as_v2h(lds_i3_s64[((s1 & 0x000Cu) << 2) | ((w1 >> 4) & 0xFu)]);
      const v2h b2 = as_v2h(lds_i3_s64[(s1 & 0x0030u) | ((w1 >> 8) & 0xFu)]);
      const v2h b3 =
          as_v2h(lds_i3_s64[((s1 >> 2) & 0x30u) | ((w1 >> 12) & 0xFu)]);
      const v2h b4 =
          as_v2h(lds_i3_s64[((s1 >> 4) & 0x30u) | ((w1 >> 16) & 0xFu)]);
      const v2h b5 =
          as_v2h(lds_i3_s64[((s1 >> 6) & 0x30u) | ((w1 >> 20) & 0xFu)]);
      const v2h b6 =
          as_v2h(lds_i3_s64[((s1 >> 8) & 0x30u) | ((w1 >> 24) & 0xFu)]);
      const v2h b7 =
          as_v2h(lds_i3_s64[((s1 >> 10) & 0x30u) | ((w1 >> 28) & 0xFu)]);

  #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (xv4[m] != nullptr) {
          const uint4 x0 = xv4[m][g * 4 + 0];
          const uint4 x1 = xv4[m][g * 4 + 1];
          const uint4 x2 = xv4[m][g * 4 + 2];
          const uint4 x3 = xv4[m][g * 4 + 3];
          float c = acc[m];
          c = __builtin_amdgcn_fdot2(a0, as_v2h(x0.x), c, false);
          c = __builtin_amdgcn_fdot2(a1, as_v2h(x0.y), c, false);
          c = __builtin_amdgcn_fdot2(a2, as_v2h(x0.z), c, false);
          c = __builtin_amdgcn_fdot2(a3, as_v2h(x0.w), c, false);
          c = __builtin_amdgcn_fdot2(a4, as_v2h(x1.x), c, false);
          c = __builtin_amdgcn_fdot2(a5, as_v2h(x1.y), c, false);
          c = __builtin_amdgcn_fdot2(a6, as_v2h(x1.z), c, false);
          c = __builtin_amdgcn_fdot2(a7, as_v2h(x1.w), c, false);
          c = __builtin_amdgcn_fdot2(b0, as_v2h(x2.x), c, false);
          c = __builtin_amdgcn_fdot2(b1, as_v2h(x2.y), c, false);
          c = __builtin_amdgcn_fdot2(b2, as_v2h(x2.z), c, false);
          c = __builtin_amdgcn_fdot2(b3, as_v2h(x2.w), c, false);
          c = __builtin_amdgcn_fdot2(b4, as_v2h(x3.x), c, false);
          c = __builtin_amdgcn_fdot2(b5, as_v2h(x3.y), c, false);
          c = __builtin_amdgcn_fdot2(b6, as_v2h(x3.z), c, false);
          c = __builtin_amdgcn_fdot2(b7, as_v2h(x3.w), c, false);
          acc[m] = c;
        }
      }
    }
  } else {
    const int nwords = k / 16;
    for (int wi = lane; wi < nwords; wi += kWave) {
      const uint32_t w = row_w[wi];
      const uint2 a0 = lds_i2[w & 0xFFu];
      const uint2 a1 = lds_i2[(w >> 8) & 0xFFu];
      const uint2 a2 = lds_i2[(w >> 16) & 0xFFu];
      const uint2 a3 = lds_i2[(w >> 24) & 0xFFu];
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
  }

  const float sc = __half2float(row_scale[grow]);
  const int64_t out_stride = static_cast<int64_t>(num_parts) * rows_per_part;
  const int64_t out_col = static_cast<int64_t>(part) * rows_per_part + lrow;
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float sum = wave_reduce_sum(acc[m]);
    if (lane == 0 && xv4[m] != nullptr) {
      out[static_cast<int64_t>(pids[m]) * out_stride + out_col] =
          __float2half_rn(sum * sc);
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Deterministic ascending-k fp32 top-k weighted sum -> fp16 output
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads)
    moe_reduce_v4_kernel(const __half* __restrict__ rows,
                         const float* __restrict__ topk_w,
                         __half* __restrict__ out, const int T, const int top_k,
                         const int H) {
  const int tid = blockIdx.x * kThreads + threadIdx.x;
  const int h4 = tid * 4;
  const int t = blockIdx.y;
  if (t >= T || h4 >= H) return;

  const __half* base_rows = rows + static_cast<int64_t>(t) * top_k * H + h4;
  const float* tw = topk_w + static_cast<int64_t>(t) * top_k;

  if (h4 + 3 < H) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int j = 0; j < top_k; ++j) {
      const float w = tw[j];
      const __half* rp = base_rows + static_cast<int64_t>(j) * H;
      a0 += __half2float(rp[0]) * w;
      a1 += __half2float(rp[1]) * w;
      a2 += __half2float(rp[2]) * w;
      a3 += __half2float(rp[3]) * w;
    }
    __half* op = out + static_cast<int64_t>(t) * H + h4;
    op[0] = __float2half_rn(a0);
    op[1] = __float2half_rn(a1);
    op[2] = __float2half_rn(a2);
    op[3] = __float2half_rn(a3);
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

__global__ void moe_gemm_v4_bm1_kernel(
    const __half*, const int32_t*, const int32_t*, const int32_t*,
    const uint32_t*, const int32_t*, const __half*, const uint8_t*,
    const int32_t*, const uint16_t*, const uint16_t*, const uint16_t*, __half*,
    const int, const int, const int, const int, const int, const bool,
    const bool, const bool) {}

template <int BM>
__global__ void moe_gemm_v4_bm_kernel(
    const __half*, const int32_t*, const int32_t*, const int32_t*,
    const uint32_t*, const int32_t*, const __half*, const uint8_t*,
    const int32_t*, const uint16_t*, const uint16_t*, const uint16_t*, __half*,
    const int, const int, const int, const int, const int, const bool,
    const bool, const bool) {}

__global__ void moe_reduce_v4_kernel(const __half*, const float*, __half*,
                                     const int, const int, const int) {}

#endif  // __HIP__RDNA2__ || !__HIP_DEVICE_COMPILE__

}  // namespace hi2
}  // namespace vllm

void hi2_moe_transform_rdna2(torch::Tensor x, int64_t src_div,
                             torch::Tensor expert_ids_flat,
                             torch::Tensor col_scale, int64_t col_off,
                             int64_t act_offset, torch::Tensor out) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
                  x.scalar_type() == torch::kFloat16,
              "hi2v4_moe_transform: x must be contiguous [M, act_len] fp16");
  TORCH_CHECK(src_div > 0, "hi2v4_moe_transform: src_div must be positive");
  TORCH_CHECK(expert_ids_flat.is_cuda() && expert_ids_flat.is_contiguous() &&
                  expert_ids_flat.dim() == 1 &&
                  expert_ids_flat.scalar_type() == torch::kInt32,
              "hi2v4_moe_transform: expert_ids_flat must be [P] int32");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16,
              "hi2v4_moe_transform: out must be contiguous [P, K_pad] fp16");
  const int64_t P = expert_ids_flat.size(0);
  const int64_t act_len = x.size(1);
  const int64_t k_pad = out.size(1);
  TORCH_CHECK(out.size(0) == P,
              "hi2v4_moe_transform: out rows must match expert_ids_flat");
  TORCH_CHECK(x.size(0) * src_div == P,
              "hi2v4_moe_transform: P != x.size(0) * src_div");
  TORCH_CHECK(k_pad > 0 && k_pad % hv4::kTile == 0,
              "hi2v4_moe_transform: K_pad must be a multiple of 128");
  TORCH_CHECK(act_offset >= 0 && act_offset + act_len <= k_pad,
              "hi2v4_moe_transform: act_offset/act_len outside K_pad");

  const bool has_cs = col_scale.numel() > 0;
  if (has_cs) {
    TORCH_CHECK(col_scale.is_cuda() && col_scale.is_contiguous() &&
                    col_scale.dim() == 2 && col_scale.size(1) == k_pad &&
                    col_scale.scalar_type() == torch::kFloat16,
                "hi2v4_moe_transform: col_scale must be [E, K_pad] fp16");
  }
  if (P == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t waves = P * (k_pad / hv4::kTile);
  const unsigned grid = static_cast<unsigned>((waves + hv4::kWavesPerBlk - 1) /
                                              hv4::kWavesPerBlk);
  hv4::moe_transform_v4_kernel<<<dim3(grid), dim3(hv4::kThreads), 0, stream>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()), src_div,
      expert_ids_flat.data_ptr<int32_t>(),
      has_cs ? reinterpret_cast<const __half*>(col_scale.data_ptr<at::Half>())
             : nullptr,
      col_off, act_offset, reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      P, act_len, k_pad, has_cs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2_moe_swiglu_transform_rdna2(torch::Tensor gate_up,
                                    torch::Tensor expert_ids_flat,
                                    torch::Tensor col_scale, int64_t col_off,
                                    int64_t act_offset, double gate_softcap,
                                    double up_softcap, torch::Tensor out) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(
      gate_up.is_cuda() && gate_up.is_contiguous() && gate_up.dim() == 2 &&
          gate_up.scalar_type() == torch::kFloat16 && gate_up.size(1) % 2 == 0,
      "hi2v4_moe_swiglu_transform: gate_up must be [P, 2*inter] fp16");
  TORCH_CHECK(expert_ids_flat.is_cuda() && expert_ids_flat.is_contiguous() &&
                  expert_ids_flat.dim() == 1 &&
                  expert_ids_flat.scalar_type() == torch::kInt32,
              "hi2v4_moe_swiglu_transform: expert_ids_flat must be [P] int32");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16,
              "hi2v4_moe_swiglu_transform: out must be [P, K_pad] fp16");
  const int64_t P = gate_up.size(0);
  const int64_t act_len = gate_up.size(1) / 2;
  const int64_t k_pad = out.size(1);
  TORCH_CHECK(expert_ids_flat.size(0) == P && out.size(0) == P,
              "hi2v4_moe_swiglu_transform: P mismatch");
  TORCH_CHECK(k_pad > 0 && k_pad % hv4::kTile == 0,
              "hi2v4_moe_swiglu_transform: K_pad must be a multiple of 128");
  TORCH_CHECK(act_offset >= 0 && act_offset + act_len <= k_pad,
              "hi2v4_moe_swiglu_transform: act_offset/act_len outside K_pad");

  const bool has_cs = col_scale.numel() > 0;
  if (has_cs) {
    TORCH_CHECK(
        col_scale.is_cuda() && col_scale.is_contiguous() &&
            col_scale.dim() == 2 && col_scale.size(1) == k_pad &&
            col_scale.scalar_type() == torch::kFloat16,
        "hi2v4_moe_swiglu_transform: col_scale must be [E, K_pad] fp16");
  }
  if (P == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(gate_up));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t waves = P * (k_pad / hv4::kTile);
  const unsigned grid = static_cast<unsigned>((waves + hv4::kWavesPerBlk - 1) /
                                              hv4::kWavesPerBlk);
  hv4::moe_swiglu_transform_v4_kernel<<<dim3(grid), dim3(hv4::kThreads), 0,
                                        stream>>>(
      reinterpret_cast<const __half*>(gate_up.data_ptr<at::Half>()),
      expert_ids_flat.data_ptr<int32_t>(),
      has_cs ? reinterpret_cast<const __half*>(col_scale.data_ptr<at::Half>())
             : nullptr,
      col_off, act_offset, static_cast<float>(gate_softcap),
      static_cast<float>(up_softcap),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()), P, act_len, k_pad,
      has_cs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2_moe_gemm_rdna2(torch::Tensor x_rot, torch::Tensor sorted_ids,
                        torch::Tensor expert_ids, torch::Tensor ntpp,
                        torch::Tensor codes, torch::Tensor code_off,
                        torch::Tensor row_scale, torch::Tensor row_nbits,
                        torch::Tensor part_off, torch::Tensor cb2,
                        torch::Tensor cb3, torch::Tensor cb4,
                        int64_t block_size_m, int64_t num_parts,
                        int64_t rows_per_part, int64_t k, torch::Tensor out) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(x_rot.is_cuda() && x_rot.is_contiguous() && x_rot.dim() == 2 &&
                  x_rot.scalar_type() == torch::kFloat16,
              "hi2v4_moe_gemm: x_rot must be [pairs, K] fp16");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x_rot.data_ptr()) & 15u) == 0u,
              "hi2v4_moe_gemm: x_rot must be 16-byte aligned");
  TORCH_CHECK(
      k > 0 && k % hv4::kTile == 0 && x_rot.size(1) == k,
      "hi2v4_moe_gemm: K must be a positive multiple of 128 matching x_rot");
  TORCH_CHECK(block_size_m == 1 || block_size_m == 2 || block_size_m == 4 ||
                  block_size_m == 8,
              "hi2v4_moe_gemm: block_size_m must be 1, 2, 4 or 8");
  TORCH_CHECK(num_parts >= 1 && rows_per_part > 0,
              "hi2v4_moe_gemm: invalid num_parts/rows_per_part");
  TORCH_CHECK(sorted_ids.is_cuda() && sorted_ids.is_contiguous() &&
                  sorted_ids.scalar_type() == torch::kInt32,
              "hi2v4_moe_gemm: sorted_ids must be int32");
  TORCH_CHECK(expert_ids.is_cuda() && expert_ids.is_contiguous() &&
                  expert_ids.scalar_type() == torch::kInt32,
              "hi2v4_moe_gemm: expert_ids must be int32");
  TORCH_CHECK(ntpp.is_cuda() && ntpp.numel() >= 1 &&
                  ntpp.scalar_type() == torch::kInt32,
              "hi2v4_moe_gemm: ntpp must be int32");
  TORCH_CHECK(
      codes.is_cuda() && codes.is_contiguous() &&
          codes.scalar_type() == torch::kInt32 && code_off.is_cuda() &&
          code_off.is_contiguous() && code_off.scalar_type() == torch::kInt32 &&
          row_scale.is_cuda() && row_scale.is_contiguous() &&
          row_scale.scalar_type() == torch::kFloat16 && row_nbits.is_cuda() &&
          row_nbits.is_contiguous() &&
          row_nbits.scalar_type() == torch::kUInt8 && part_off.is_cuda() &&
          part_off.is_contiguous() && part_off.scalar_type() == torch::kInt32,
      "hi2v4_moe_gemm: invalid weight metadata tensors");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16 &&
                  out.size(0) == x_rot.size(0) &&
                  out.size(1) == num_parts * rows_per_part,
              "hi2v4_moe_gemm: out shape/dtype mismatch");

  const int64_t total_slices = part_off.size(0) - 1;
  TORCH_CHECK(total_slices > 0 && total_slices % num_parts == 0,
              "hi2v4_moe_gemm: invalid part_off length");
  const int64_t num_experts = total_slices / num_parts;
  const int64_t n_blocks = expert_ids.numel();
  const int64_t pairs = x_rot.size(0);
  if (pairs == 0 || n_blocks == 0) return;
  TORCH_CHECK(sorted_ids.numel() >= n_blocks * block_size_m,
              "hi2v4_moe_gemm: sorted_ids smaller than expert_ids * BM");

  const bool has_cb2 = cb2.numel() > 0;
  const bool has_cb3 = cb3.numel() > 0;
  const bool has_cb4 = cb4.numel() > 0;
  if (has_cb2) {
    TORCH_CHECK(cb2.is_cuda() && cb2.is_contiguous() &&
                    cb2.scalar_type() == torch::kFloat16 &&
                    cb2.numel() == total_slices * 4,
                "hi2v4_moe_gemm: cb2 shape mismatch");
  }
  if (has_cb3) {
    TORCH_CHECK(cb3.is_cuda() && cb3.is_contiguous() &&
                    cb3.scalar_type() == torch::kFloat16 &&
                    cb3.numel() == total_slices * 8,
                "hi2v4_moe_gemm: cb3 shape mismatch");
  }
  if (has_cb4) {
    TORCH_CHECK(cb4.is_cuda() && cb4.is_contiguous() &&
                    cb4.scalar_type() == torch::kFloat16 &&
                    cb4.numel() == total_slices * 16,
                "hi2v4_moe_gemm: cb4 shape mismatch");
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x_rot));
  auto stream = at::cuda::getCurrentCUDAStream();

  const auto* x_p = reinterpret_cast<const __half*>(x_rot.data_ptr<at::Half>());
  const auto* s_p = sorted_ids.data_ptr<int32_t>();
  const auto* e_p = expert_ids.data_ptr<int32_t>();
  const auto* nt_p = ntpp.data_ptr<int32_t>();
  const auto* c_p =
      reinterpret_cast<const uint32_t*>(codes.data_ptr<int32_t>());
  const auto* co_p = code_off.data_ptr<int32_t>();
  const auto* rs_p =
      reinterpret_cast<const __half*>(row_scale.data_ptr<at::Half>());
  const auto* nb_p = row_nbits.data_ptr<uint8_t>();
  const auto* po_p = part_off.data_ptr<int32_t>();
  const uint16_t* cb2_p =
      has_cb2 ? reinterpret_cast<const uint16_t*>(cb2.data_ptr<at::Half>())
              : nullptr;
  const uint16_t* cb3_p =
      has_cb3 ? reinterpret_cast<const uint16_t*>(cb3.data_ptr<at::Half>())
              : nullptr;
  const uint16_t* cb4_p =
      has_cb4 ? reinterpret_cast<const uint16_t*>(cb4.data_ptr<at::Half>())
              : nullptr;
  auto* o_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  if (block_size_m == 1) {
    const dim3 grid(static_cast<unsigned>(n_blocks),
                    static_cast<unsigned>((rows_per_part + 15) / 16),
                    static_cast<unsigned>(num_parts));
    hv4::moe_gemm_v4_bm1_kernel<<<grid, dim3(hv4::kThreads), 0, stream>>>(
        x_p, s_p, e_p, nt_p, c_p, co_p, rs_p, nb_p, po_p, cb2_p, cb3_p, cb4_p,
        o_p, static_cast<int>(pairs), static_cast<int>(num_experts),
        static_cast<int>(num_parts), static_cast<int>(rows_per_part),
        static_cast<int>(k), has_cb2, has_cb3, has_cb4);
  } else {
    const dim3 grid(static_cast<unsigned>(n_blocks),
                    static_cast<unsigned>((rows_per_part + 7) / 8),
                    static_cast<unsigned>(num_parts));
    switch (block_size_m) {
      case 2:
        hv4::moe_gemm_v4_bm_kernel<2><<<grid, dim3(hv4::kThreads), 0, stream>>>(
            x_p, s_p, e_p, nt_p, c_p, co_p, rs_p, nb_p, po_p, cb2_p, cb3_p,
            cb4_p, o_p, static_cast<int>(pairs), static_cast<int>(num_experts),
            static_cast<int>(num_parts), static_cast<int>(rows_per_part),
            static_cast<int>(k), has_cb2, has_cb3, has_cb4);
        break;
      case 4:
        hv4::moe_gemm_v4_bm_kernel<4><<<grid, dim3(hv4::kThreads), 0, stream>>>(
            x_p, s_p, e_p, nt_p, c_p, co_p, rs_p, nb_p, po_p, cb2_p, cb3_p,
            cb4_p, o_p, static_cast<int>(pairs), static_cast<int>(num_experts),
            static_cast<int>(num_parts), static_cast<int>(rows_per_part),
            static_cast<int>(k), has_cb2, has_cb3, has_cb4);
        break;
      default:
        hv4::moe_gemm_v4_bm_kernel<8><<<grid, dim3(hv4::kThreads), 0, stream>>>(
            x_p, s_p, e_p, nt_p, c_p, co_p, rs_p, nb_p, po_p, cb2_p, cb3_p,
            cb4_p, o_p, static_cast<int>(pairs), static_cast<int>(num_experts),
            static_cast<int>(num_parts), static_cast<int>(rows_per_part),
            static_cast<int>(k), has_cb2, has_cb3, has_cb4);
        break;
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hi2_moe_reduce_rdna2(torch::Tensor rows, torch::Tensor topk_w,
                          torch::Tensor out) {
  namespace hv4 = vllm::hi2;
  TORCH_CHECK(rows.is_cuda() && rows.is_contiguous() && rows.dim() == 2 &&
                  rows.scalar_type() == torch::kFloat16,
              "hi2v4_moe_reduce: rows must be [T*K, H] fp16");
  TORCH_CHECK(topk_w.is_cuda() && topk_w.is_contiguous() && topk_w.dim() == 2 &&
                  topk_w.scalar_type() == torch::kFloat32,
              "hi2v4_moe_reduce: topk_w must be [T, K] fp32");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 &&
                  out.scalar_type() == torch::kFloat16,
              "hi2v4_moe_reduce: out must be [T, H] fp16");
  const int64_t T = topk_w.size(0);
  const int64_t top_k = topk_w.size(1);
  const int64_t H = out.size(1);
  TORCH_CHECK(
      out.size(0) == T && rows.size(0) == T * top_k && rows.size(1) == H,
      "hi2v4_moe_reduce: shape mismatch");
  if (T == 0 || H == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(rows));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t vec_cols = (H + 3) / 4;
  const dim3 grid(
      static_cast<unsigned>((vec_cols + hv4::kThreads - 1) / hv4::kThreads),
      static_cast<unsigned>(T));
  hv4::moe_reduce_v4_kernel<<<grid, dim3(hv4::kThreads), 0, stream>>>(
      reinterpret_cast<const __half*>(rows.data_ptr<at::Half>()),
      topk_w.data_ptr<float>(),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()), static_cast<int>(T),
      static_cast<int>(top_k), static_cast<int>(H));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

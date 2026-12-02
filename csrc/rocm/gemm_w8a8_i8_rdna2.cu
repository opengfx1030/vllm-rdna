// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Native W8A8 (INT8 weights x dynamic INT8 activations, v_dot4_i32_i8) dense
// prefill GEMM for AMD RDNA2 (gfx1030), fp16 I/O.
//
//   C[M, N] (fp16) = A[M, K] (fp16) @ W[N, K]^T (int8 * w_scale[N]) + bias[N]
//
// Designed for models with per-output-channel symmetric int8 dense weights
// (VLLM_RDNA_DENSE_INT8_ONLY=1), replacing on-the-fly fp16 dequant + rocBLAS
// fp16 GEMM (v_dot2_f32_f16, ~20.6 TMAC/s ceiling) with native v_dot4_i32_i8
// (~39.2 TMAC/s ceiling, zero group flushes in K, single epilogue scale).
//
// Architecture follows csrc/rocm/rdna_hint_flex_dense_gemm_kernel.cuh:
// Wave32 register-tiled BMxBNxBK (BK=64 int8 = 64 B/LDS row), raw buffer
// 16-byte global loads (BUF=1), XOR-swizzled conflict-free LDS (SWZ=1),
// double-buffered LDS stages (NBUF=2), rotated B dwords in LDS (BROT=1) so
// v_dot4 sources sit in distinct VGPR banks, and tail wave skip (SKIP=1).

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "ops.h"

#if defined(__HIPCC__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
  #define __HIP__RDNA2_W8A8__
#endif

namespace vllm {
namespace gemm_w8a8_i8_rdna2 {

template <int BM_, int BN_, int BK_, int TM_, int TN_, int RAST_,
          int MIN_WGP_ = 1>
struct DesignI8 {
  static constexpr int BM = BM_, BN = BN_, BK = BK_, TM = TM_, TN = TN_;
  static constexpr int RAST = RAST_;
  static constexpr int MIN_WGP = MIN_WGP_;
  static constexpr int NBUF = 2;
  static constexpr int LW = 8;   // 8-byte LDS fragment (ds_read_b64, 2 dwords)
  static constexpr int ND = 2;   // dwords per fragment
  static constexpr int KS = 8;   // int8 elements per k step
  static constexpr int CH = 16;  // int8 elements per 16-byte global chunk
  static constexpr int CPR = BK / CH;  // chunks per tile row (4 for BK=64)
  static constexpr int TX = BN / TN, TY = BM / TM, T = TX * TY;
  static constexpr int A_CHUNKS = BM * CPR, B_CHUNKS = BN * CPR;
  static constexpr int A_PER_T = (A_CHUNKS + T - 1) / T;
  static constexpr int B_PER_T = (B_CHUNKS + T - 1) / T;
  static constexpr int A_LDS = BM * BK, B_LDS = BN * BK;  // bytes
  static constexpr int STAGE = A_LDS + B_LDS;             // bytes per buffer
  static constexpr int SRP = CPR <= 8 ? 8 / CPR : 1;      // rows/swizzle step
  static constexpr int LDS_BYTES = NBUF * STAGE;

  static_assert((BK == 64 && CPR == 4) || (BK == 32 && CPR == 2),
                "BK=64 (4 chunks) or BK=32 (2 chunks) int8");
  static_assert(TX % 8 == 0 && TY % 8 == 0, "SWZ requires TX, TY % 8 == 0");
  static_assert(BM % TM == 0 && BN % TN == 0, "tile divisibility");
  static_assert(T >= 32 && T <= 1024 && T % 32 == 0, "block size");
  static_assert(LDS_BYTES <= 65536, "LDS <= 64 KiB");
};

using D1_I8 = DesignI8<128, 128, 64, 8, 16, 8, 1>;  // 128 thr, 32 KiB LDS
using D4_I8 = DesignI8<256, 128, 64, 8, 16, 4, 1>;  // 256 thr, 48 KiB LDS
using D6_I8 = DesignI8<64, 128, 64, 8, 8, 0, 1>;    // 128 thr, 24 KiB LDS
using D7_I8 = DesignI8<64, 64, 64, 8, 8, 4, 1>;     //  64 thr, 16 KiB LDS (skinny N)
using D8_I8 =
    DesignI8<32, 64, 64, 4, 8, 4, 1>;  //  64 thr, 12 KiB LDS (small M <= 32)
using D9_I8 =
    DesignI8<64, 128, 32, 8, 8, 0, 1>;  // 128 thr, 12 KiB LDS (K%32==0, small M)
using D10_I8 =
    DesignI8<128, 128, 32, 8, 16, 8, 1>;  // 128 thr, 16 KiB LDS (K%32==0, large M)

#if defined(__HIP__RDNA2_W8A8__) || !defined(__HIP_DEVICE_COMPILE__)

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ int32_t sdot4u(uint32_t a, uint32_t b, int32_t c) {
  return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), c,
                                /*clamp=*/false);
}

__device__ __forceinline__ float fdot2u(f16x2_t a, f16x2_t b, float c) {
  return __builtin_amdgcn_fdot2(a, b, c, false);
}

__device__ __forceinline__ float fast_sigmoid_f(float x) {
  return __builtin_amdgcn_rcpf(1.0f + __expf(-x));
}

// Deterministic +/-1 sign flip per input channel (matches rdna_w8a8_rot.py).
// Breaks the all-+1 DC row of Sylvester Hadamard on one-sided activations.
__device__ __forceinline__ float rot_sign(int k) {
  uint32_t h = static_cast<uint32_t>(k) * 0x9e3779b1u;
  h ^= h >> 16;
  return (h & 1u) ? -1.0f : 1.0f;
}

// ---------------------------------------------------------------------------
// Kernel 1: Dynamic per-token INT8 quantization (fp16 -> int8 + f32 scale/base)
// 1 block (256 threads) per row m. K must be a multiple of 8 (guaranteed: %64).
// Fast single-pass path when K <= 4096 (<= 2 uint4 loads/thread kept in regs).
//
// `asym` uses the row [min, max] range with a zero point so a one-sided
// activation (the silu output) does not waste half the int8 codes; the GEMM
// epilogue adds `a_base[m] * colsum(w)` back. Otherwise the row absmax
// symmetric rule is used and `a_base` is zero.
// ---------------------------------------------------------------------------
template <bool WITH_GATE = false>
__global__ void __launch_bounds__(256) w8a8_act_quant_per_token_k(
    const _Float16* __restrict__ x, int8_t* __restrict__ a_i8,
    float* __restrict__ a_scale, float* __restrict__ a_base,
    const float* __restrict__ chan_shift, const _Float16* __restrict__ w_gate,
    float* __restrict__ row_gate_out, int M, int K, bool asym) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int nvec = K >> 3;  // 8 fp16 = 16 bytes per vector
  const uint4* x_row = reinterpret_cast<const uint4*>(x + (int64_t)m * K);
  const uint4* wg_vec =
      WITH_GATE ? reinterpret_cast<const uint4*>(w_gate) : nullptr;
  uint2* out_row = reinterpret_cast<uint2*>(a_i8 + (int64_t)m * K);

  float local_lo = 1e30f;
  float local_hi = -1e30f;
  float gate_acc = 0.0f;
  // The calibrated per-channel mean is removed before the row range is taken,
  // so the int8 grid is centred on the real values instead of on the outliers.
  auto scan = [&](const uint4& v, int idx) {
    const int kc = idx << 3;
    if constexpr (WITH_GATE) {
      const uint4 wv = wg_vec[idx];
      const f16x2_t* xh = reinterpret_cast<const f16x2_t*>(&v);
      const f16x2_t* wh = reinterpret_cast<const f16x2_t*>(&wv);
  #pragma unroll
      for (int j = 0; j < 4; ++j) gate_acc = fdot2u(xh[j], wh[j], gate_acc);
    }
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(h2[j]);
      float x0 = f.x, x1 = f.y;
      if (chan_shift) {
        x0 -= chan_shift[kc + 2 * j];
        x1 -= chan_shift[kc + 2 * j + 1];
      }
      local_lo = fminf(local_lo, fminf(x0, x1));
      local_hi = fmaxf(local_hi, fmaxf(x0, x1));
    }
  };
  uint4 reg_v[5];
  const bool single_pass = (nvec <= 1280);
  if (single_pass) {
  #pragma unroll
    for (int s = 0; s < 5; ++s) {
      const int idx = tid + s * 256;
      if (idx < nvec) {
        reg_v[s] = x_row[idx];
        scan(reg_v[s], idx);
      }
    }
  } else {
    for (int i = tid; i < nvec; i += 256) {
      uint4 v = x_row[i];
      scan(v, i);
    }
  }

  // Wave32 reduction
  const int lane = tid & 31;
  const int wave = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_lo = fminf(local_lo, __shfl_xor(local_lo, off, 32));
    local_hi = fmaxf(local_hi, __shfl_xor(local_hi, off, 32));
    if constexpr (WITH_GATE) gate_acc += __shfl_xor(gate_acc, off, 32);
  }

  __shared__ float smin[8];
  __shared__ float smax[8];
  __shared__ float sgate[8];
  if (lane == 0) {
    smin[wave] = local_lo;
    smax[wave] = local_hi;
    if constexpr (WITH_GATE) sgate[wave] = gate_acc;
  }
  __syncthreads();

  float row_lo = (tid < 8) ? smin[tid] : 1e30f;
  float row_hi = (tid < 8) ? smax[tid] : -1e30f;
  float row_g = (WITH_GATE && tid < 8) ? sgate[tid] : 0.0f;
  if (wave == 0) {
  #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      row_lo = fminf(row_lo, __shfl_xor(row_lo, off, 32));
      row_hi = fmaxf(row_hi, __shfl_xor(row_hi, off, 32));
      if constexpr (WITH_GATE) row_g += __shfl_xor(row_g, off, 32);
    }
    if (lane == 0) {
      smin[0] = row_lo;
      smax[0] = row_hi;
      if constexpr (WITH_GATE) row_gate_out[m] = fast_sigmoid_f(row_g);
    }
  }
  __syncthreads();

  row_lo = smin[0];
  row_hi = smax[0];
  float scale, inv_scale, shift, base;
  if (asym) {
    const float range = row_hi - row_lo;
    scale = (range > 0.0f) ? (range * (1.0f / 255.0f)) : 0.0f;
    inv_scale = (range > 0.0f) ? (255.0f / range) : 0.0f;
    shift = -row_lo * inv_scale - 128.0f;
    base = scale * 128.0f + row_lo;
  } else {
    const float amax = fmaxf(row_hi, -row_lo);
    scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    shift = 0.0f;
    base = 0.0f;
  }
  if (tid == 0) {
    a_scale[m] = scale;
    a_base[m] = base;
  }

  auto quant_store = [&](int idx, const uint4& v) {
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
    uint32_t p[2] = {0u, 0u};
    const int kc = idx << 3;
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(h2[j]);
      float x0 = f.x, x1 = f.y;
      if (chan_shift) {
        x0 -= chan_shift[kc + 2 * j];
        x1 -= chan_shift[kc + 2 * j + 1];
      }
      uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(
          max(-128, min(127, __float2int_rn(x0 * inv_scale + shift)))));
      uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(
          max(-128, min(127, __float2int_rn(x1 * inv_scale + shift)))));
      p[j >> 1] |= (q0 | (q1 << 8)) << ((j & 1) * 16);
    }
    out_row[idx] = make_uint2(p[0], p[1]);
  };

  if (single_pass) {
  #pragma unroll
    for (int s = 0; s < 5; ++s) {
      const int idx = tid + s * 256;
      if (idx < nvec) quant_store(idx, reg_v[s]);
    }
  } else {
    for (int i = tid; i < nvec; i += 256) {
      quant_store(i, x_row[i]);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Register-tiled Wave32 W8A8 sdot4 GEMM
//   A: [M, K] int8 (row-major, 16-byte aligned)
//   W: [N, K] int8 (row-major, 16-byte aligned)
//   C: [M, N] fp16 (row-major)
// ---------------------------------------------------------------------------
template <class P, typename WScaleT = _Float16, bool SPLITK = false,
          bool ROW_SCALE = false>
__global__ void __launch_bounds__(P::T, P::MIN_WGP)
    gemm_w8a8_i8_kernel(const char* __restrict__ A, const char* __restrict__ W,
                        const float* __restrict__ a_scale,
                        const float* __restrict__ a_base,
                        const int32_t* __restrict__ w_colsum,
                        const WScaleT* __restrict__ w_scale,
                        const _Float16* __restrict__ bias,
                        const float* __restrict__ row_scale,
                        _Float16* __restrict__ Cout,
                        int32_t* __restrict__ part_out, int M, int N, int K,
                        int out_stride, int out_col_off, int k_splits) {
  using Chunk = u32x4;  // 16-byte global chunk (16 int8)
  using Frag = u32x2;   // 8-byte LDS fragment (8 int8 = 2 dwords)
  constexpr int BM = P::BM, BN = P::BN, BK = P::BK, TM = P::TM, TN = P::TN;
  constexpr int TX = P::TX, TY = P::TY, T = P::T, CH = P::CH, CPR = P::CPR;
  constexpr int A_PER_T = P::A_PER_T, B_PER_T = P::B_PER_T;

  __shared__ __attribute__((aligned(16))) char lds[P::LDS_BYTES];

  const int tid = threadIdx.x;
  const int tx = tid % TX, ty = tid / TX;
  const int swa = (ty / P::SRP) & (CPR - 1);
  const int swb = (tx / P::SRP) & (CPR - 1);

  auto store_off = [](int r, int kcc) {
    return r * BK + ((kcc ^ ((r / P::SRP) & (CPR - 1))) << 4);
  };
  auto frag_off = [](int kk, int sw) {
    return (((kk >> 4) ^ sw) << 4) + (kk & 15);
  };

  // Block rasterization (L2/Infinity-Cache weight reuse)
  const int ntm = (M + BM - 1) / BM, ntn = (N + BN - 1) / BN;
  int tm, tn;
  const int bid = blockIdx.x;
  if constexpr (P::RAST == 0) {
    tn = bid % ntn;
    tm = bid / ntn;
  } else {
    constexpr int GM = P::RAST;
    const int per_group = GM * ntn;
    const int group = bid / per_group;
    const int first_m = group * GM;
    const int gsz = min(ntm - first_m, GM);
    tm = first_m + (bid % per_group) % gsz;
    tn = (bid % per_group) / gsz;
  }
  const int m0 = tm * BM, n0 = tn * BN;
  const int nk = K / BK;

  // Tail wave skip
  const int w0 = __builtin_amdgcn_readfirstlane(tid) & ~31;
  const bool wave_live =
      (m0 + w0 / TX < M) && (n0 + (TX >= 32 ? w0 % TX : 0) < N);

  uint32_t aoff[A_PER_T], boff[B_PER_T];
  #pragma unroll
  for (int v = 0; v < A_PER_T; ++v) {
    const int c = tid + v * T;
    const int row = min(c / CPR, BM - 1);
    const int kc = (c % CPR) * CH;
    const int grow = min(m0 + row, M - 1);
    aoff[v] = static_cast<uint32_t>(grow * K + kc);
  }
  #pragma unroll
  for (int v = 0; v < B_PER_T; ++v) {
    const int c = tid + v * T;
    const int row = min(c / CPR, BN - 1);
    const int kc = (c % CPR) * CH;
    const int grow = min(n0 + row, N - 1);
    boff[v] = static_cast<uint32_t>(grow * K + kc);
  }

  Chunk ra[A_PER_T], rb[B_PER_T];
  const __amdgpu_buffer_rsrc_t rsa = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<char*>(A), static_cast<short>(0),
      static_cast<int>(static_cast<uint32_t>(M) * static_cast<uint32_t>(K)),
      0x31014000);
  const __amdgpu_buffer_rsrc_t rsw = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<char*>(W), static_cast<short>(0),
      static_cast<int>(static_cast<uint32_t>(N) * static_cast<uint32_t>(K)),
      0x31014000);

  auto gload = [&](int kt) {
    const uint32_t kb = static_cast<uint32_t>(kt * BK);
  #pragma unroll
    for (int v = 0; v < A_PER_T; ++v)
      if (A_PER_T * T == P::A_CHUNKS || tid + v * T < P::A_CHUNKS)
        ra[v] = __builtin_amdgcn_raw_buffer_load_b128(rsa, aoff[v], kb, 0);
  #pragma unroll
    for (int v = 0; v < B_PER_T; ++v)
      if (B_PER_T * T == P::B_CHUNKS || tid + v * T < P::B_CHUNKS)
        rb[v] = __builtin_amdgcn_raw_buffer_load_b128(rsw, boff[v], kb, 0);
  };

  auto lstore = [&](int buf) {
    char* as = lds + buf * P::STAGE;
    char* bs = as + P::A_LDS;
  #pragma unroll
    for (int v = 0; v < A_PER_T; ++v) {
      const int c = tid + v * T;
      if (A_PER_T * T == P::A_CHUNKS || c < P::A_CHUNKS)
        *reinterpret_cast<Chunk*>(as + store_off(c / CPR, c % CPR)) = ra[v];
    }
  #pragma unroll
    for (int v = 0; v < B_PER_T; ++v) {
      const int c = tid + v * T;
      if (B_PER_T * T == P::B_CHUNKS || c < P::B_CHUNKS) {
        // BROT=1: rotate dwords within each 8-byte fragment so A and B sit in
        // distinct VGPR banks for v_dot4c_i32_i8.
        const Chunk q = rb[v];
        *reinterpret_cast<Chunk*>(bs + store_off(c / CPR, c % CPR)) =
            Chunk{q.y, q.x, q.w, q.z};
      }
    }
  };

  int32_t acc[TM][TN];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
  #pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0;

  auto compute = [&](int buf) {
    if (!wave_live) return;
    const char* as = lds + buf * P::STAGE;
    const char* bs = as + P::A_LDS;
  #pragma unroll 1
    for (int kk = 0; kk < BK; kk += P::KS) {
      Frag af[TM], bf[TN];
  #pragma unroll
      for (int i = 0; i < TM; ++i)
        af[i] = *reinterpret_cast<const Frag*>(as + (ty + TY * i) * BK +
                                               frag_off(kk, swa));
  #pragma unroll
      for (int j = 0; j < TN; ++j)
        bf[j] = *reinterpret_cast<const Frag*>(bs + (tx + TX * j) * BK +
                                               frag_off(kk, swb));
  #pragma unroll
      for (int i = 0; i < TM; ++i)
  #pragma unroll
        for (int j = 0; j < TN; ++j) {
          acc[i][j] = sdot4u(af[i][0], bf[j][1], acc[i][j]);
          acc[i][j] = sdot4u(af[i][1], bf[j][0], acc[i][j]);
        }
    }
  };

  // Double-buffered K loop (1 barrier per tile)
  const int ks = SPLITK ? static_cast<int>(blockIdx.y) : 0;
  const int kt0 = SPLITK ? (ks * nk) / k_splits : 0;
  const int kt1 = SPLITK ? ((ks + 1) * nk) / k_splits : nk;
  if (kt0 < kt1) {
    gload(kt0);
    lstore(0);
    __syncthreads();
    int buf = 0;
    for (int kt = kt0 + 1; kt < kt1; ++kt) {
      gload(kt);
      compute(buf);
      buf ^= 1;
      lstore(buf);
      __syncthreads();
    }
    compute(buf);
  }

  // Epilogue: split-K writes exact int32 partials; single-K scales -> fp16.
  if (!wave_live) return;
  if constexpr (SPLITK) {
    int32_t* pbase = part_out + (int64_t)ks * M * N;
  #pragma unroll
    for (int i = 0; i < TM; ++i) {
      const int row = m0 + ty + TY * i;
      if (row >= M) continue;
      int32_t* out_r = pbase + (int64_t)row * N;
  #pragma unroll
      for (int j = 0; j < TN; ++j) {
        const int col = n0 + tx + TX * j;
        if (col < N) out_r[col] = acc[i][j];
      }
    }
    return;
  }
  float asc[TM], ab[TM], rsc[TM], wsc[TN], bi[TN], cs[TN];
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = m0 + ty + TY * i;
    asc[i] = (row < M) ? a_scale[row] : 0.0f;
    ab[i] = (row < M && a_base) ? a_base[row] : 0.0f;
    if constexpr (ROW_SCALE) rsc[i] = (row < M && row_scale) ? row_scale[row] : 1.0f;
  }
  #pragma unroll
  for (int j = 0; j < TN; ++j) {
    const int col = n0 + tx + TX * j;
    wsc[j] = (col < N) ? static_cast<float>(w_scale[col]) : 0.0f;
    bi[j] = (bias && col < N) ? static_cast<float>(bias[col]) : 0.0f;
    cs[j] = (w_colsum && col < N) ? static_cast<float>(w_colsum[col]) : 0.0f;
  }
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = m0 + ty + TY * i;
    if (row >= M) continue;
    _Float16* out_r = Cout + (int64_t)row * out_stride + out_col_off;
  #pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = n0 + tx + TX * j;
      if (col < N) {
        float val = static_cast<float>(acc[i][j]) * asc[i] + ab[i] * cs[j];
        val = val * wsc[j] + bi[j];
        if constexpr (ROW_SCALE) val *= rsc[i];
        out_r[col] = static_cast<_Float16>(val);
      }
    }
  }
}

template <typename WScaleT = _Float16>
__global__ void __launch_bounds__(256) gemm_w8a8_i8_splitk_reduce_k(
    const int32_t* __restrict__ part, const float* __restrict__ a_scale,
    const float* __restrict__ a_base, const int32_t* __restrict__ w_colsum,
    const WScaleT* __restrict__ w_scale, const _Float16* __restrict__ bias,
    const float* __restrict__ row_scale, _Float16* __restrict__ Cout, int M,
    int N, int out_stride, int out_col_off, int k_splits) {
  const int64_t total = (int64_t)M * N;
  const int64_t idx = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / N);
  const int col = static_cast<int>(idx - (int64_t)row * N);
  int32_t sum = 0;
  #pragma unroll 4
  for (int ks = 0; ks < k_splits; ++ks) {
    sum += part[(int64_t)ks * total + idx];
  }
  const float ab = a_base ? a_base[row] : 0.0f;
  const float cs = w_colsum ? static_cast<float>(w_colsum[col]) : 0.0f;
  const float bi = bias ? static_cast<float>(bias[col]) : 0.0f;
  float val = static_cast<float>(sum) * a_scale[row] + ab * cs;
  val = val * static_cast<float>(w_scale[col]) + bi;
  if (row_scale) val *= row_scale[row];
  Cout[(int64_t)row * out_stride + out_col_off + col] =
      static_cast<_Float16>(val);
}

template <int WAVES, int MT, bool GUARD = false, bool MULTI_SEG = false>
__global__ void __launch_bounds__(WAVES * 32)
    gemv_w8a8_i8_prequant_kernel(const int8_t* __restrict__ x_i8,
                                 const float* __restrict__ x_sc,
                                 const int8_t* __restrict__ w_i8,
                                 const float* __restrict__ row_scale,
                                 _Float16* __restrict__ out, const int M,
                                 const int N, const int K, const int out_stride,
                                 const int out_col_off, const int end0,
                                 const int end1) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = static_cast<int>(blockIdx.x) * WAVES + wave;
  if (n >= N) return;
  const int m0 = static_cast<int>(blockIdx.y) * MT;

  int s = 0;
  if constexpr (MULTI_SEG) {
    s = (n < end0) ? 0 : ((n < end1) ? 1 : 2);
  }
  const int8_t* __restrict__ x_seg =
      x_i8 + (MULTI_SEG ? static_cast<int64_t>(s) * M * K : 0);
  const float* __restrict__ xsc_seg =
      x_sc + (MULTI_SEG ? static_cast<int64_t>(s) * M : 0);
  const int K16 = K >> 4;
  const uint4* __restrict__ wrow =
      reinterpret_cast<const uint4*>(w_i8 + static_cast<int64_t>(n) * K);

  int32_t acc[MT];
  #pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0;

  constexpr int UNROLL = (MT <= 4) ? 4 : ((MT <= 8) ? 2 : 1);
  for (int i = lane; i < K16; i += 32 * UNROLL) {
    uint4 wq[UNROLL];
  #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const int idx = i + 32 * u;
      wq[u] = (idx < K16) ? wrow[idx] : make_uint4(0u, 0u, 0u, 0u);
    }
  #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const int idx = i + 32 * u;
      if (idx < K16) {
        const uint4 wv = wq[u];
  #pragma unroll
        for (int m = 0; m < MT; ++m) {
          const int row_m = m0 + m;
          if (GUARD && row_m >= M) continue;
          const uint4 av = reinterpret_cast<const uint4*>(
              x_seg + static_cast<int64_t>(row_m) * K)[idx];
          int32_t c = acc[m];
          c = sdot4u(wv.x, av.x, c);
          c = sdot4u(wv.y, av.y, c);
          c = sdot4u(wv.z, av.z, c);
          c = sdot4u(wv.w, av.w, c);
          acc[m] = c;
        }
      }
    }
  }

  const float wsc = (lane == 0) ? row_scale[n] : 0.0f;
  #pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int row_m = m0 + m;
    if (GUARD && row_m >= M) continue;
    int32_t sum = acc[m];
  #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum += __shfl_xor(sum, off, 32);
    }
    if (lane == 0) {
      out[static_cast<int64_t>(row_m) * out_stride + out_col_off + n] =
          static_cast<_Float16>(static_cast<float>(sum) *
                                (wsc * xsc_seg[row_m]));
    }
  }
}

template <int SPLIT_K, int MT, bool GUARD = false>
__global__ void __launch_bounds__(SPLIT_K * 32)
    gemv_w8a8_i8_prequant_splitk_kernel(
        const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc,
        const int8_t* __restrict__ w_i8, const float* __restrict__ row_scale,
        _Float16* __restrict__ out, const int M, const int N, const int K,
        const int out_stride, const int out_col_off) {
  const int n = static_cast<int>(blockIdx.x);
  if (n >= N) return;
  const int m0 = static_cast<int>(blockIdx.y) * MT;
  const int ks = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int K16 = K >> 4;
  const uint4* __restrict__ wrow =
      reinterpret_cast<const uint4*>(w_i8 + static_cast<int64_t>(n) * K);

  int32_t acc[MT];
  #pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0;

  for (int i = ks * 32 + lane; i < K16; i += SPLIT_K * 64) {
    const uint4 w0 = wrow[i];
    const int i1 = i + SPLIT_K * 32;
    const uint4 w1 = (i1 < K16) ? wrow[i1] : make_uint4(0u, 0u, 0u, 0u);
  #pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int row_m = m0 + m;
      if (GUARD && row_m >= M) continue;
      const uint4* xp = reinterpret_cast<const uint4*>(
          x_i8 + static_cast<int64_t>(row_m) * K);
      const uint4 a0 = xp[i];
      int32_t c = acc[m];
      c = sdot4u(w0.x, a0.x, c);
      c = sdot4u(w0.y, a0.y, c);
      c = sdot4u(w0.z, a0.z, c);
      c = sdot4u(w0.w, a0.w, c);
      if (i1 < K16) {
        const uint4 a1 = xp[i1];
        c = sdot4u(w1.x, a1.x, c);
        c = sdot4u(w1.y, a1.y, c);
        c = sdot4u(w1.z, a1.z, c);
        c = sdot4u(w1.w, a1.w, c);
      }
      acc[m] = c;
    }
  }

  __shared__ int32_t sh_red[SPLIT_K][MT];
  #pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int row_m = m0 + m;
    if (!GUARD || row_m < M) {
      int32_t s = acc[m];
  #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor(s, off, 32);
      }
      if (lane == 0) sh_red[ks][m] = s;
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    const float wsc = row_scale[n];
  #pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int row_m = m0 + m;
      if (GUARD && row_m >= M) continue;
      int32_t total = 0;
  #pragma unroll
      for (int k = 0; k < SPLIT_K; ++k) total += sh_red[k][m];
      out[static_cast<int64_t>(row_m) * out_stride + out_col_off + n] =
          static_cast<_Float16>(static_cast<float>(total) *
                                (wsc * x_sc[row_m]));
    }
  }
}

#else  // non-RDNA2 device pass: signature parity, empty body.

template <bool WITH_GATE = false>
__global__ void __launch_bounds__(256)
    w8a8_act_quant_per_token_k(const _Float16*, int8_t*, float*, float*,
                               const float*, const _Float16*, float*, int, int,
                               bool) {}

template <class P, typename WScaleT = _Float16, bool SPLITK = false,
          bool ROW_SCALE = false>
__global__ void __launch_bounds__(P::T, P::MIN_WGP)
    gemm_w8a8_i8_kernel(const char*, const char*, const float*, const float*,
                        const int32_t*, const WScaleT*, const _Float16*,
                        const float*, _Float16*, int32_t*, int, int, int, int,
                        int, int) {}

template <typename WScaleT = _Float16>
__global__ void __launch_bounds__(256)
    gemm_w8a8_i8_splitk_reduce_k(const int32_t*, const float*, const float*,
                                 const int32_t*, const WScaleT*,
                                 const _Float16*, const float*, _Float16*, int,
                                 int, int, int, int) {}

template <int WAVES, int MT, bool GUARD = false, bool MULTI_SEG = false>
__global__ void __launch_bounds__(WAVES * 32)
    gemv_w8a8_i8_prequant_kernel(const int8_t*, const float*, const int8_t*,
                                 const float*, _Float16*, const int, const int,
                                 const int, const int, const int, const int,
                                 const int) {}

template <int SPLIT_K, int MT, bool GUARD = false>
__global__ void __launch_bounds__(SPLIT_K * 32)
    gemv_w8a8_i8_prequant_splitk_kernel(const int8_t*, const float*,
                                        const int8_t*, const float*, _Float16*,
                                        const int, const int, const int,
                                        const int, const int) {}

#endif  // __HIP__RDNA2_W8A8__ || !__HIP_DEVICE_COMPILE__

namespace {

// Allocate transient quantization / split-K scratch through PyTorch's caching
// allocator (same pattern as moe_fp32_scratch in moe_accum_rdna2.cuh).
// In eager mode the caching allocator reuses blocks across sequential ops on
// the same stream while keeping concurrent streams isolated; under HIP graph
// capture it allocates from the graph's private pool so pointers never alias
// across graphs or get invalidated by a later eager reallocation.
void get_scratch(int /*dev*/, int64_t M, int64_t K, torch::Tensor& a_i8,
                 torch::Tensor& a_scale, const torch::Device& device) {
  a_i8 = torch::empty(
      {M * K}, torch::TensorOptions().dtype(torch::kInt8).device(device));
  a_scale = torch::empty(
      {2 * M}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
}

template <class P, typename WScaleT = _Float16, bool ROW_SCALE = false>
void launch_i8(const int8_t* A, const int8_t* W, const float* a_scale,
               const float* a_base, const int32_t* w_colsum,
               const WScaleT* w_scale, const _Float16* bias, _Float16* C,
               int64_t M, int64_t N, int64_t K, int64_t out_stride,
               int64_t out_col_off, hipStream_t stream, int k_splits = 1,
               int /*dev*/ = 0, const torch::Device& device = torch::kCUDA,
               const float* row_scale = nullptr) {
  const int64_t ntm = (M + P::BM - 1) / P::BM;
  const int64_t ntn = (N + P::BN - 1) / P::BN;
  if (k_splits > 1) {
    torch::Tensor part_buf = torch::empty(
        {(int64_t)k_splits * M * N},
        torch::TensorOptions().dtype(torch::kInt32).device(device));
    int32_t* part = part_buf.data_ptr<int32_t>();
    gemm_w8a8_i8_kernel<P, WScaleT, true, false><<<
        dim3(static_cast<unsigned>(ntm * ntn), static_cast<unsigned>(k_splits)),
        dim3(P::T), 0, stream>>>(
        reinterpret_cast<const char*>(A), reinterpret_cast<const char*>(W),
        a_scale, a_base, w_colsum, w_scale, bias, nullptr, C, part,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        static_cast<int>(out_stride), static_cast<int>(out_col_off), k_splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int64_t total = M * N;
    gemm_w8a8_i8_splitk_reduce_k<WScaleT>
        <<<dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256), 0,
           stream>>>(part, a_scale, a_base, w_colsum, w_scale, bias, row_scale,
                     C, static_cast<int>(M), static_cast<int>(N),
                     static_cast<int>(out_stride),
                     static_cast<int>(out_col_off), k_splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  gemm_w8a8_i8_kernel<P, WScaleT, false, ROW_SCALE>
      <<<dim3(static_cast<unsigned>(ntm * ntn)), dim3(P::T), 0, stream>>>(
          reinterpret_cast<const char*>(A), reinterpret_cast<const char*>(W),
          a_scale, a_base, w_colsum, w_scale, bias, row_scale, C, nullptr,
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
          static_cast<int>(out_stride), static_cast<int>(out_col_off), 1);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int MT, bool GUARD, bool MULTI_SEG>
void launch_gemv_w8a8_prequant_mt(const int8_t* a_ptr, const float* asc_ptr,
                                  const int8_t* w_ptr, const float* wsc_ptr,
                                  _Float16* out_ptr, int M, int N, int K,
                                  int out_stride, int out_col_off, int end0,
                                  int end1, hipStream_t stream,
                                  unsigned gy = 1) {
  if constexpr (!MULTI_SEG) {
    if (N <= 256 && K >= 512) {
      gemv_w8a8_i8_prequant_splitk_kernel<4, MT, GUARD>
          <<<dim3(static_cast<unsigned>(N), gy), dim3(128), 0, stream>>>(
              a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, M, N, K, out_stride,
              out_col_off);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    if (N <= 512 && K >= 512) {
      gemv_w8a8_i8_prequant_splitk_kernel<2, MT, GUARD>
          <<<dim3(static_cast<unsigned>(N), gy), dim3(64), 0, stream>>>(
              a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, M, N, K, out_stride,
              out_col_off);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }
  if (N >= 1152) {
    gemv_w8a8_i8_prequant_kernel<8, MT, GUARD, MULTI_SEG>
        <<<dim3(static_cast<unsigned>((N + 7) / 8), gy), dim3(256), 0,
           stream>>>(a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, M, N, K,
                     out_stride, out_col_off, end0, end1);
  } else if (N >= 576) {
    gemv_w8a8_i8_prequant_kernel<4, MT, GUARD, MULTI_SEG>
        <<<dim3(static_cast<unsigned>((N + 3) / 4), gy), dim3(128), 0,
           stream>>>(a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, M, N, K,
                     out_stride, out_col_off, end0, end1);
  } else if (N >= 288) {
    gemv_w8a8_i8_prequant_kernel<2, MT, GUARD, MULTI_SEG>
        <<<dim3(static_cast<unsigned>((N + 1) / 2), gy), dim3(64), 0, stream>>>(
            a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, M, N, K, out_stride,
            out_col_off, end0, end1);
  } else {
    gemv_w8a8_i8_prequant_kernel<1, MT, GUARD, MULTI_SEG>
        <<<dim3(static_cast<unsigned>(N), gy), dim3(32), 0, stream>>>(
            a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, M, N, K, out_stride,
            out_col_off, end0, end1);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool MULTI_SEG>
void launch_gemv_w8a8_prequant(const int8_t* a_ptr, const float* asc_ptr,
                               const int8_t* w_ptr, const float* wsc_ptr,
                               _Float16* out_ptr, int64_t M, int64_t N,
                               int64_t K, int64_t out_stride,
                               int64_t out_col_off, int64_t end0, int64_t end1,
                               hipStream_t stream) {
  const int m = static_cast<int>(M);
  const int n = static_cast<int>(N);
  const int k = static_cast<int>(K);
  const int os = static_cast<int>(out_stride);
  const int oc = static_cast<int>(out_col_off);
  const int e0 = static_cast<int>(end0);
  const int e1 = static_cast<int>(end1);
  switch (m) {
    case 1:
      launch_gemv_w8a8_prequant_mt<1, false, MULTI_SEG>(
          a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, m, n, k, os, oc, e0, e1,
          stream);
      break;
    case 2:
      launch_gemv_w8a8_prequant_mt<2, false, MULTI_SEG>(
          a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, m, n, k, os, oc, e0, e1,
          stream);
      break;
    case 3:
      launch_gemv_w8a8_prequant_mt<3, false, MULTI_SEG>(
          a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, m, n, k, os, oc, e0, e1,
          stream);
      break;
    case 4:
      launch_gemv_w8a8_prequant_mt<4, false, MULTI_SEG>(
          a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, m, n, k, os, oc, e0, e1,
          stream);
      break;
    case 5:
      launch_gemv_w8a8_prequant_mt<6, true, MULTI_SEG>(
          a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, m, n, k, os, oc, e0, e1,
          stream);
      break;
    case 6:
      launch_gemv_w8a8_prequant_mt<6, false, MULTI_SEG>(
          a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, m, n, k, os, oc, e0, e1,
          stream);
      break;
    case 7:
      launch_gemv_w8a8_prequant_mt<8, true, MULTI_SEG>(
          a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, m, n, k, os, oc, e0, e1,
          stream);
      break;
    case 8:
      launch_gemv_w8a8_prequant_mt<8, false, MULTI_SEG>(
          a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, m, n, k, os, oc, e0, e1,
          stream);
      break;
    default: {
      const unsigned gy = static_cast<unsigned>((m + 11) / 12);
      if (m == 12 || m == 24) {
        launch_gemv_w8a8_prequant_mt<12, false, MULTI_SEG>(
            a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, m, n, k, os, oc, e0, e1,
            stream, gy);
      } else {
        launch_gemv_w8a8_prequant_mt<12, true, MULTI_SEG>(
            a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, m, n, k, os, oc, e0, e1,
            stream, gy);
      }
      break;
    }
  }
}

void dispatch_gemm_prequant_i8(const int8_t* a_ptr, const float* asc_ptr,
                               const int8_t* w_ptr, const float* wsc_ptr,
                               _Float16* out_ptr, int64_t M, int64_t N,
                               int64_t K, int64_t out_stride,
                               int64_t out_col_off, int pick,
                               hipStream_t stream) {
  if (pick < 0) {
    if ((K & 15) == 0 && (M <= 8 || (M <= 24 && N <= 8192))) {
      launch_gemv_w8a8_prequant<false>(a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr,
                                       M, N, K, out_stride, out_col_off, 0, 0,
                                       stream);
      return;
    }
    if (M <= 32)
      pick = 4;  // D8_I8 (32x64x64, 64 thr, 12 KiB LDS)
    else if (N <= 384 && M >= 512)
      pick = 3;  // D7_I8 (64x64x64)
    else if (M <= 256 || N <= 384)
      pick = 2;  // D6_I8 (64x128x64)
    else
      pick = 0;  // D1_I8 (128x128x64)
  }

  if (pick == 1) {
    launch_i8<D4_I8, float>(a_ptr, w_ptr, asc_ptr, nullptr, nullptr, wsc_ptr,
                            nullptr, out_ptr, M, N, K, out_stride, out_col_off,
                            stream);
  } else if (pick == 2) {
    launch_i8<D6_I8, float>(a_ptr, w_ptr, asc_ptr, nullptr, nullptr, wsc_ptr,
                            nullptr, out_ptr, M, N, K, out_stride, out_col_off,
                            stream);
  } else if (pick == 3) {
    launch_i8<D7_I8, float>(a_ptr, w_ptr, asc_ptr, nullptr, nullptr, wsc_ptr,
                            nullptr, out_ptr, M, N, K, out_stride, out_col_off,
                            stream);
  } else if (pick == 4) {
    launch_i8<D8_I8, float>(a_ptr, w_ptr, asc_ptr, nullptr, nullptr, wsc_ptr,
                            nullptr, out_ptr, M, N, K, out_stride, out_col_off,
                            stream);
  } else {
    launch_i8<D1_I8, float>(a_ptr, w_ptr, asc_ptr, nullptr, nullptr, wsc_ptr,
                            nullptr, out_ptr, M, N, K, out_stride, out_col_off,
                            stream);
  }
}

void launch_w8a8_dispatch(const int8_t* a_ptr, const int8_t* w_ptr,
                          const float* asc_ptr, const float* gemm_abase,
                          const int32_t* cs_ptr, const _Float16* wsc_ptr,
                          const _Float16* bias_ptr, _Float16* out_ptr,
                          int64_t M, int64_t N, int64_t K, int64_t design,
                          hipStream_t stream, const torch::Device& device) {
  int pick = static_cast<int>(design);
  int auto_ks = 1;
  if (K % 64 != 0) {
    pick = (M >= 512) ? 9 : 8;  // D10_I8 (128x128x32) / D9_I8 (64x128x32)
  } else if (pick < 0) {
    if (N <= 384 && K >= 1024) {
      if (M >= 512 && K >= 4096) {
        pick = 6;  // D7_I8 split-K=3 (hc_down large M)
      } else if (M < 512) {
        const int64_t tiles = ((M + 63) / 64) * ((N + 63) / 64);
        const int max_ks = std::max<int>(1, static_cast<int>((K / 64) / 4));
        auto_ks = std::min<int>(
            std::min<int>(8, max_ks),
            std::max<int>(2, static_cast<int>((96 + tiles - 1) / tiles)));
        pick = 10;  // D7_I8 adaptive split-K
      } else {
        pick = 3;  // D7_I8 single-K
      }
    } else if (N <= 640 && K >= 1024 && M <= 512) {
      // Skinny N (MoE router N=512, QSA index_qk N=640) at M<=512: D7_I8
      // split-K fills 72 CUs (2.1x faster at M=320..448, 1.8x at M=192..256).
      const int64_t tiles = ((M + 63) / 64) * ((N + 63) / 64);
      const int max_ks = std::max<int>(1, static_cast<int>((K / 64) / 4));
      auto_ks = std::min<int>(
          std::min<int>(4, max_ks),
          std::max<int>(2, static_cast<int>((144 + tiles - 1) / tiles)));
      pick = 10;
    } else if (M < 512) {
      // D7_I8 (64x64x64) avoids BM=128 padding waste at M=192..448 and keeps
      // higher wave count on 72 CUs across gdn_qkvz/gdn_out/qsa_qkv/qsa_o.
      pick = 3;
    } else {
      pick = 0;  // D1_I8 (128x128x64, 32 KiB LDS, 4 blocks/WGP)
    }
  }

  if (pick == 1) {
    launch_i8<D4_I8>(a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr,
                     bias_ptr, out_ptr, M, N, K, N, 0, stream);
  } else if (pick == 2) {
    launch_i8<D6_I8>(a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr,
                     bias_ptr, out_ptr, M, N, K, N, 0, stream);
  } else if (pick == 3) {
    launch_i8<D7_I8>(a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr,
                     bias_ptr, out_ptr, M, N, K, N, 0, stream);
  } else if (pick == 4) {
    launch_i8<D8_I8>(a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr,
                     bias_ptr, out_ptr, M, N, K, N, 0, stream);
  } else if (pick == 5) {
    launch_i8<D7_I8>(a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr,
                     bias_ptr, out_ptr, M, N, K, N, 0, stream, 2,
                     device.index(), device);
  } else if (pick == 6) {
    launch_i8<D7_I8>(a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr,
                     bias_ptr, out_ptr, M, N, K, N, 0, stream, 3,
                     device.index(), device);
  } else if (pick == 7) {
    launch_i8<D7_I8>(a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr,
                     bias_ptr, out_ptr, M, N, K, N, 0, stream, 4,
                     device.index(), device);
  } else if (pick == 8) {
    launch_i8<D9_I8>(a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr,
                     bias_ptr, out_ptr, M, N, K, N, 0, stream);
  } else if (pick == 9) {
    launch_i8<D10_I8>(a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr,
                      bias_ptr, out_ptr, M, N, K, N, 0, stream);
  } else if (pick == 10) {
    launch_i8<D7_I8>(a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr,
                     bias_ptr, out_ptr, M, N, K, N, 0, stream, auto_ks,
                     device.index(), device);
  } else {
    launch_i8<D1_I8>(a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr,
                     bias_ptr, out_ptr, M, N, K, N, 0, stream);
  }
  }
}

}  // namespace

}  // namespace gemm_w8a8_i8_rdna2
}  // namespace vllm

at::Tensor gemm_w8a8_i8_rdna2(const at::Tensor& x, const at::Tensor& w_i8,
                              const at::Tensor& w_scale,
                              const std::optional<at::Tensor>& bias,
                              int64_t design,
                              const std::optional<at::Tensor>& w_colsum,
                              bool asym,
                              const std::optional<at::Tensor>& shift) {
  TORCH_CHECK(x.is_cuda() && w_i8.is_cuda() && w_scale.is_cuda(),
              "gemm_w8a8_i8_rdna2: tensors must be on CUDA/HIP");
  TORCH_CHECK(x.dtype() == torch::kFloat16,
              "gemm_w8a8_i8_rdna2: x must be fp16");
  TORCH_CHECK(w_i8.dtype() == torch::kInt8,
              "gemm_w8a8_i8_rdna2: w_i8 must be int8");
  TORCH_CHECK(w_scale.dtype() == torch::kFloat16,
              "gemm_w8a8_i8_rdna2: w_scale must be fp16");
  TORCH_CHECK(x.dim() == 2 && w_i8.dim() == 2,
              "gemm_w8a8_i8_rdna2: 2D tensors expected");

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = w_i8.size(0);
  TORCH_CHECK(w_i8.size(1) == K && w_scale.numel() == N,
              "gemm_w8a8_i8_rdna2: shape mismatch");
  TORCH_CHECK(K % 32 == 0, "gemm_w8a8_i8_rdna2: K must be a multiple of 32");
  TORCH_CHECK(M * K <= INT32_MAX && N * K <= INT32_MAX,
              "gemm_w8a8_i8_rdna2: tensor element count exceeds int32 buffer");
  TORCH_CHECK(!asym || (w_colsum.has_value() && w_colsum->defined()),
              "gemm_w8a8_i8_rdna2: asym needs the int8 weight column sums");
  TORCH_CHECK(!w_colsum.has_value() || !w_colsum->defined() ||
                  (w_colsum->dtype() == torch::kInt32 &&
                   w_colsum->numel() == N && w_colsum->is_cuda()),
              "gemm_w8a8_i8_rdna2: w_colsum must be int32 [N]");

  const at::Tensor x_c = x.contiguous();
  const at::Tensor w_c = w_i8.contiguous();
  const at::Tensor s_c = w_scale.contiguous();
  const _Float16* bias_ptr = nullptr;
  at::Tensor b_c;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->dtype() == torch::kFloat16 && bias->numel() == N,
                "gemm_w8a8_i8_rdna2: bias must be fp16 [N]");
    b_c = bias->contiguous();
    bias_ptr = reinterpret_cast<const _Float16*>(b_c.data_ptr());
  }
  const int32_t* cs_ptr = nullptr;
  at::Tensor cs_c;
  if (asym && w_colsum.has_value() && w_colsum->defined()) {
    cs_c = w_colsum->contiguous();
    cs_ptr = cs_c.data_ptr<int32_t>();
  }

  c10::cuda::CUDAGuard device_guard(x_c.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  at::Tensor out = at::empty({M, N}, x_c.options());
  if (M == 0 || N == 0 || K == 0) return out;

  torch::Tensor a_i8, a_scale;
  vllm::gemm_w8a8_i8_rdna2::get_scratch(x_c.device().index(), M, K, a_i8,
                                        a_scale, x_c.device());
  float* asc_ptr = a_scale.data_ptr<float>();
  float* abase_ptr = asc_ptr + M;

  const float* shift_ptr = nullptr;
  at::Tensor shift_c;
  if (shift.has_value() && shift->defined()) {
    TORCH_CHECK(shift->dtype() == torch::kFloat32 && shift->numel() == K,
                "gemm_w8a8_i8_rdna2: shift must be fp32 [K]");
    shift_c = shift->contiguous();
    shift_ptr = shift_c.data_ptr<float>();
  }
  vllm::gemm_w8a8_i8_rdna2::w8a8_act_quant_per_token_k<false><<<
      dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
      reinterpret_cast<const _Float16*>(x_c.data_ptr()),
      a_i8.data_ptr<int8_t>(), asc_ptr, abase_ptr, shift_ptr, nullptr, nullptr,
      static_cast<int>(M), static_cast<int>(K), asym);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  vllm::gemm_w8a8_i8_rdna2::launch_w8a8_dispatch(
      a_i8.data_ptr<int8_t>(), w_c.data_ptr<int8_t>(), asc_ptr,
      asym ? abase_ptr : nullptr, cs_ptr,
      reinterpret_cast<const _Float16*>(s_c.data_ptr()), bias_ptr,
      reinterpret_cast<_Float16*>(out.data_ptr()), M, N, K, design, stream,
      x_c.device());
  return out;
}

void gemm_w8a8_i8_prequant_rdna2(const at::Tensor& x_i8, const at::Tensor& x_sc,
                                 const at::Tensor& w_i8,
                                 const at::Tensor& w_scale_f32, at::Tensor& out,
                                 int64_t out_col_off, int64_t design) {
  TORCH_CHECK(x_i8.is_cuda() && x_sc.is_cuda() && w_i8.is_cuda() &&
                  w_scale_f32.is_cuda() && out.is_cuda(),
              "gemm_w8a8_i8_prequant_rdna2: tensors must be on CUDA/HIP");
  TORCH_CHECK(x_i8.scalar_type() == torch::kChar &&
                  w_i8.scalar_type() == torch::kChar &&
                  x_sc.scalar_type() == torch::kFloat32 &&
                  w_scale_f32.scalar_type() == torch::kFloat32 &&
                  out.scalar_type() == torch::kFloat16,
              "gemm_w8a8_i8_prequant_rdna2: invalid dtypes");
  TORCH_CHECK(x_i8.dim() == 2 && w_i8.dim() == 2 && out.dim() == 2,
              "gemm_w8a8_i8_prequant_rdna2: 2D tensors expected");
  const int64_t M = x_i8.size(0);
  const int64_t K = x_i8.size(1);
  const int64_t N = w_i8.size(0);
  TORCH_CHECK(w_i8.size(1) == K && x_sc.numel() == M &&
                  w_scale_f32.numel() == N && out.size(0) == M &&
                  out_col_off >= 0 && out_col_off + N <= out.size(1),
              "gemm_w8a8_i8_prequant_rdna2: shape mismatch");
  TORCH_CHECK(x_i8.is_contiguous() && x_sc.is_contiguous() &&
                  w_i8.is_contiguous() && w_scale_f32.is_contiguous() &&
                  out.stride(1) == 1,
              "gemm_w8a8_i8_prequant_rdna2: inputs must be contiguous");
  TORCH_CHECK(K > 0 && K % 64 == 0,
              "gemm_w8a8_i8_prequant_rdna2: K must be positive multiple of 64");
  TORCH_CHECK(M * K <= INT_MAX && N * K <= INT_MAX,
              "gemm_w8a8_i8_prequant_rdna2: tensor size exceeds int32 buffer");
  if (M == 0 || N == 0) return;

  c10::cuda::CUDAGuard device_guard(x_i8.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  vllm::gemm_w8a8_i8_rdna2::dispatch_gemm_prequant_i8(
      x_i8.data_ptr<int8_t>(), x_sc.data_ptr<float>(), w_i8.data_ptr<int8_t>(),
      w_scale_f32.data_ptr<float>(),
      reinterpret_cast<_Float16*>(out.data_ptr()), M, N, K, out.stride(0),
      out_col_off, static_cast<int>(design), stream);
}

void gemm_w8a8_i8_prequant_multiseg_rdna2(const at::Tensor& x_i8_all,
                                          const at::Tensor& x_sc_all,
                                          const at::Tensor& w_i8,
                                          const at::Tensor& w_scale_f32,
                                          at::Tensor& out, int64_t end0,
                                          int64_t end1) {
  TORCH_CHECK(x_i8_all.is_cuda() && x_sc_all.is_cuda() && w_i8.is_cuda() &&
                  w_scale_f32.is_cuda() && out.is_cuda(),
              "gemm_w8a8_i8_prequant_multiseg_rdna2: tensors must be on "
              "CUDA/HIP");
  TORCH_CHECK(x_i8_all.scalar_type() == torch::kChar &&
                  w_i8.scalar_type() == torch::kChar &&
                  x_sc_all.scalar_type() == torch::kFloat32 &&
                  w_scale_f32.scalar_type() == torch::kFloat32 &&
                  out.scalar_type() == torch::kFloat16,
              "gemm_w8a8_i8_prequant_multiseg_rdna2: invalid dtypes");
  TORCH_CHECK(x_i8_all.dim() == 3 && x_sc_all.dim() == 2 && w_i8.dim() == 2 &&
                  out.dim() == 2,
              "gemm_w8a8_i8_prequant_multiseg_rdna2: rank mismatch");
  const int64_t S = x_i8_all.size(0);
  const int64_t M = x_i8_all.size(1);
  const int64_t K = x_i8_all.size(2);
  const int64_t N = w_i8.size(0);
  TORCH_CHECK(S >= 2 && S <= 3 && x_sc_all.size(0) == S &&
                  x_sc_all.size(1) == M && w_i8.size(1) == K &&
                  w_scale_f32.numel() == N && out.size(0) == M &&
                  out.size(1) == N,
              "gemm_w8a8_i8_prequant_multiseg_rdna2: shape mismatch");
  TORCH_CHECK(end0 > 0 && end0 <= end1 &&
                  ((S == 2 && end1 == N) || (S == 3 && end1 <= N)),
              "gemm_w8a8_i8_prequant_multiseg_rdna2: invalid segment ends");
  TORCH_CHECK(
      x_i8_all.is_contiguous() && x_sc_all.is_contiguous() &&
          w_i8.is_contiguous() && w_scale_f32.is_contiguous() &&
          out.is_contiguous(),
      "gemm_w8a8_i8_prequant_multiseg_rdna2: inputs must be contiguous");
  TORCH_CHECK(K > 0 && K % 64 == 0,
              "gemm_w8a8_i8_prequant_multiseg_rdna2: K % 64 == 0");
  TORCH_CHECK(S * M * K <= INT_MAX && N * K <= INT_MAX,
              "gemm_w8a8_i8_prequant_multiseg_rdna2: tensor size > int32");
  if (M == 0 || N == 0) return;

  c10::cuda::CUDAGuard device_guard(x_i8_all.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const int8_t* a_ptr = x_i8_all.data_ptr<int8_t>();
  const float* asc_ptr = x_sc_all.data_ptr<float>();
  const int8_t* w_ptr = w_i8.data_ptr<int8_t>();
  const float* wsc_ptr = w_scale_f32.data_ptr<float>();
  _Float16* out_ptr = reinterpret_cast<_Float16*>(out.data_ptr());

  if ((K & 15) == 0 && (M <= 8 || (M <= 24 && N <= 8192))) {
    vllm::gemm_w8a8_i8_rdna2::launch_gemv_w8a8_prequant<true>(
        a_ptr, asc_ptr, w_ptr, wsc_ptr, out_ptr, M, N, K, N, 0, end0, end1,
        stream);
    return;
  }

  const int64_t r_starts[3] = {0, end0, end1};
  const int64_t r_ends[3] = {end0, end1, N};
  for (int64_t s = 0; s < S; ++s) {
    const int64_t r0 = r_starts[s];
    const int64_t rn = r_ends[s] - r0;
    if (rn <= 0) continue;
    vllm::gemm_w8a8_i8_rdna2::dispatch_gemm_prequant_i8(
        a_ptr + s * M * K, asc_ptr + s * M, w_ptr + r0 * K, wsc_ptr + r0,
        out_ptr, M, rn, K, N, r0, -1, stream);
  }
}

// Pre-quantized entry point (used by W5-B hc_combine_norm_quant_rdna2): skips
// w8a8_act_quant_per_token_k and runs the exact same INT8 sdot4 GEMM dispatch.
at::Tensor gemm_w8a8_i8_prequant_act_rdna2(
    const at::Tensor& a_i8, const at::Tensor& a_scale, const at::Tensor& a_base,
    const at::Tensor& w_i8, const at::Tensor& w_scale,
    const std::optional<at::Tensor>& bias, int64_t design,
    const std::optional<at::Tensor>& w_colsum, bool asym) {
  TORCH_CHECK(a_i8.is_cuda() && w_i8.is_cuda() && w_scale.is_cuda(),
              "gemm_w8a8_i8_prequant_act_rdna2: CUDA tensors required");
  TORCH_CHECK(a_i8.dtype() == torch::kInt8 && w_i8.dtype() == torch::kInt8 &&
                  w_scale.dtype() == torch::kFloat16,
              "gemm_w8a8_i8_prequant_act_rdna2: dtype mismatch");
  TORCH_CHECK(a_i8.dim() == 2 && w_i8.dim() == 2 && w_scale.dim() == 1,
              "gemm_w8a8_i8_prequant_act_rdna2: rank mismatch");
  const int64_t M = a_i8.size(0);
  const int64_t K = a_i8.size(1);
  const int64_t N = w_i8.size(0);
  TORCH_CHECK(w_i8.size(1) == K && w_scale.size(0) == N,
              "gemm_w8a8_i8_prequant_act_rdna2: shape mismatch");
  TORCH_CHECK(K % 32 == 0, "gemm_w8a8_i8_prequant_act_rdna2: K must be % 32");

  const at::Tensor a_c = a_i8.contiguous();
  const at::Tensor asc_c = a_scale.contiguous();
  const at::Tensor ab_c = a_base.contiguous();
  const at::Tensor w_c = w_i8.contiguous();
  const at::Tensor s_c = w_scale.contiguous();
  const _Float16* bias_ptr = nullptr;
  at::Tensor b_c;
  if (bias.has_value() && bias->defined()) {
    b_c = bias->contiguous();
    bias_ptr = reinterpret_cast<const _Float16*>(b_c.data_ptr());
  }
  const int32_t* cs_ptr = nullptr;
  at::Tensor cs_c;
  if (asym && w_colsum.has_value() && w_colsum->defined()) {
    cs_c = w_colsum->contiguous();
    cs_ptr = cs_c.data_ptr<int32_t>();
  }

  c10::cuda::CUDAGuard device_guard(a_c.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  at::Tensor out = at::empty({M, N}, w_scale.options());
  if (M == 0 || N == 0 || K == 0) return out;

  vllm::gemm_w8a8_i8_rdna2::launch_w8a8_dispatch(
      a_c.data_ptr<int8_t>(), w_c.data_ptr<int8_t>(), asc_c.data_ptr<float>(),
      asym ? ab_c.data_ptr<float>() : nullptr, cs_ptr,
      reinterpret_cast<const _Float16*>(s_c.data_ptr()), bias_ptr,
      reinterpret_cast<_Float16*>(out.data_ptr()), M, N, K, design, stream,
      a_c.device());
  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> w8a8_quant_act_rdna2(
    const at::Tensor& x, bool asym, const std::optional<at::Tensor>& shift) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.dim() == 2,
              "w8a8_quant_act_rdna2: 2D fp16 CUDA tensor required");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(K % 8 == 0, "w8a8_quant_act_rdna2: K must be % 8");
  const at::Tensor x_c = x.contiguous();
  c10::cuda::CUDAGuard device_guard(x_c.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  at::Tensor a_i8 =
      at::empty({M, K}, x_c.options().dtype(torch::kInt8));
  at::Tensor a_scale =
      at::empty({M}, x_c.options().dtype(torch::kFloat32));
  at::Tensor a_base =
      at::empty({M}, x_c.options().dtype(torch::kFloat32));
  if (M == 0 || K == 0) return {a_i8, a_scale, a_base};

  const float* shift_ptr = nullptr;
  at::Tensor shift_c;
  if (shift.has_value() && shift->defined()) {
    TORCH_CHECK(shift->dtype() == torch::kFloat32 && shift->numel() == K,
                "w8a8_quant_act_rdna2: shift must be fp32 [K]");
    shift_c = shift->contiguous();
    shift_ptr = shift_c.data_ptr<float>();
  }
  vllm::gemm_w8a8_i8_rdna2::w8a8_act_quant_per_token_k<false>
      <<<dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
          reinterpret_cast<const _Float16*>(x_c.data_ptr()),
          a_i8.data_ptr<int8_t>(), a_scale.data_ptr<float>(),
          a_base.data_ptr<float>(), shift_ptr, nullptr, nullptr,
          static_cast<int>(M), static_cast<int>(K), asym);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {a_i8, a_scale, a_base};
}

// ===========================================================================
// Phase 1.2.3: Native INT8 v_dot4 HC up-projection + sigmoid + gated mean
//   lora[m, r] = silu(dai[m, r] / 4) -> quantize to int8 + f32 scale
//   out[m, h]  = (1/4) * sum_{c=0..3} sigmoid(lora[m] . w_up[c*H+h]) * xn[m,
//   c*H+h]
// ===========================================================================
namespace vllm {
namespace gemm_w8a8_i8_rdna2 {

#if defined(__HIP__RDNA2_W8A8__) || !defined(__HIP_DEVICE_COMPILE__)

__device__ __forceinline__ float hc_sigmoid_f(float x) {
  return __builtin_amdgcn_rcpf(1.0f + __expf(-x));
}

// In-place block Hadamard H64: eight lanes x eight values, normalized.
// Matches the offline rotation exactly (H H^T = I).
__device__ __forceinline__ void h64_rotate(float y[8], int lane8) {
  #pragma unroll
  for (int h = 1; h < 8; h <<= 1) {
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      if ((i & h) == 0) {
        const float a = y[i], b = y[i | h];
        y[i] = a + b;
        y[i | h] = a - b;
      }
    }
  }
  #pragma unroll
  for (int h = 1; h < 8; h <<= 1) {
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float o = __shfl_xor(y[i], h, 32);
      y[i] = (lane8 & h) ? (o - y[i]) : (y[i] + o);
    }
  }
  constexpr float kNorm = 0.125f;  // 1/sqrt(64)
  #pragma unroll
  for (int i = 0; i < 8; ++i) y[i] *= kNorm;
}
// Fused silu(dai / HC) + per-token symmetric int8 quantization.
// 1 block of 128 threads per row m. R must be a multiple of 64.
// Fast single-pass path when R <= 1024 (<= 1 uint4/thread kept in regs).
// rot_mode: 0=none, 1=plain H64, 2=sign-flipped D*H64 + cross-block
// Householder.
template <int NTHR>
__global__ void __launch_bounds__(NTHR)
    hc_silu_quant_k(const _Float16* __restrict__ dai, int ld_dai,
                    int8_t* __restrict__ lora_i8,
                    float* __restrict__ lora_scale,
                    float* __restrict__ lora_base,
                    const float* __restrict__ chan_shift,
                    _Float16* __restrict__ inj_out, int inj_cols, int M, int R,
                    bool asym, int rot_mode) {
  constexpr int kMaxBlk = NTHR / 8;
  constexpr int kWaves = NTHR / 32;
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int nvec = R >> 3;  // 8 fp16 = 16 bytes
  const int nblk = R >> 6;  // number of 64-channel blocks (<= kMaxBlk)
  const _Float16* row_in = dai + (int64_t)m * ld_dai;
  uint2* row_out = reinterpret_cast<uint2*>(lora_i8 + (int64_t)m * R);
  if (inj_out && tid < inj_cols) {
    inj_out[(int64_t)m * inj_cols + tid] = row_in[R + tid];
  }

  __shared__ float sh_blk[kMaxBlk][64];

  float local_lo = 1e30f;
  float local_hi = -1e30f;
  float reg_y[8];
  const bool single_pass = (nvec <= NTHR);
  auto load_y = [&](const uint4& v, int kc) {
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(h2[j]);
      float x0 = f.x * 0.25f;
      float x1 = f.y * 0.25f;
      float y0 = x0 * hc_sigmoid_f(x0);
      float y1 = x1 * hc_sigmoid_f(x1);
      if (chan_shift) {
        y0 -= chan_shift[kc + 2 * j];
        y1 -= chan_shift[kc + 2 * j + 1];
      }
      reg_y[2 * j + 0] = y0;
      reg_y[2 * j + 1] = y1;
    }
  };
  if (single_pass) {
    if (tid < nvec) {
      uint4 v = reinterpret_cast<const uint4*>(row_in)[tid];
      const int kc = tid << 3;
      load_y(v, kc);
      if (rot_mode == 2) {
  #pragma unroll
        for (int i = 0; i < 8; ++i) reg_y[i] *= rot_sign(kc + i);
      }
      if (rot_mode >= 1) h64_rotate(reg_y, tid & 7);
    }
    if (rot_mode == 2 && nblk > 1) {
      if (tid < nvec) {
        const int b = tid >> 3;
        const int j0 = (tid & 7) << 3;
  #pragma unroll
        for (int i = 0; i < 8; ++i) sh_blk[b][j0 + i] = reg_y[i];
      }
      __syncthreads();
      if (tid < nvec) {
        const int j0 = (tid & 7) << 3;
        const float coeff = 2.0f / static_cast<float>(nblk);
  #pragma unroll
        for (int i = 0; i < 8; ++i) {
          float s = 0.0f;
          for (int bb = 0; bb < nblk; ++bb) s += sh_blk[bb][j0 + i];
          reg_y[i] -= coeff * s;
        }
      }
    }
    if (tid < nvec) {
  #pragma unroll
      for (int i = 0; i < 8; ++i) {
        local_lo = fminf(local_lo, reg_y[i]);
        local_hi = fmaxf(local_hi, reg_y[i]);
      }
    }
  } else {
    for (int i = tid; i < nvec; i += NTHR) {
      uint4 v = reinterpret_cast<const uint4*>(row_in)[i];
      const __half2* h2 = reinterpret_cast<const __half2*>(&v);
  #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(h2[j]);
        float x0 = f.x * 0.25f;
        float x1 = f.y * 0.25f;
        float y0 = x0 * hc_sigmoid_f(x0);
        float y1 = x1 * hc_sigmoid_f(x1);
        if (chan_shift) {
          y0 -= chan_shift[(i << 3) + 2 * j];
          y1 -= chan_shift[(i << 3) + 2 * j + 1];
        }
        local_lo = fminf(local_lo, fminf(y0, y1));
        local_hi = fmaxf(local_hi, fmaxf(y0, y1));
      }
    }
  }

  const int lane = tid & 31;
  const int wave = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_lo = fminf(local_lo, __shfl_xor(local_lo, off, 32));
    local_hi = fmaxf(local_hi, __shfl_xor(local_hi, off, 32));
  }
  __shared__ float smin[kWaves];
  __shared__ float smax[kWaves];
  if (lane == 0) {
    smin[wave] = local_lo;
    smax[wave] = local_hi;
  }
  __syncthreads();
  float row_lo = (tid < kWaves) ? smin[tid] : 1e30f;
  float row_hi = (tid < kWaves) ? smax[tid] : -1e30f;
  if (wave == 0) {
    if constexpr (kWaves > 2) {
      row_lo = fminf(row_lo, __shfl_xor(row_lo, 2, 32));
      row_hi = fmaxf(row_hi, __shfl_xor(row_hi, 2, 32));
    }
    row_lo = fminf(row_lo, __shfl_xor(row_lo, 1, 32));
    row_hi = fmaxf(row_hi, __shfl_xor(row_hi, 1, 32));
    if (lane == 0) {
      smin[0] = row_lo;
      smax[0] = row_hi;
    }
  }
  __syncthreads();

  row_lo = smin[0];
  row_hi = smax[0];
  float scale, inv_scale, zoff, base;
  if (asym) {
    const float range = row_hi - row_lo;
    scale = (range > 0.0f) ? (range * (1.0f / 255.0f)) : 0.0f;
    inv_scale = (range > 0.0f) ? (255.0f / range) : 0.0f;
    zoff = -row_lo * inv_scale - 128.0f;
    base = scale * 128.0f + row_lo;
  } else {
    const float amax = fmaxf(row_hi, -row_lo);
    scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    zoff = 0.0f;
    base = 0.0f;
  }
  if (tid == 0) {
    lora_scale[m] = scale;
    lora_base[m] = base;
  }

  auto quant_store = [&](uint32_t q[2], int j, float y0, float y1) {
    uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(
        max(-128, min(127, __float2int_rn(y0 * inv_scale + zoff)))));
    uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(
        max(-128, min(127, __float2int_rn(y1 * inv_scale + zoff)))));
    q[j >> 1] |= (q0 | (q1 << 8)) << ((j & 1) * 16);
  };

  if (single_pass) {
    if (tid < nvec) {
      uint32_t p[2] = {0u, 0u};
  #pragma unroll
      for (int j = 0; j < 4; ++j)
        quant_store(p, j, reg_y[2 * j + 0], reg_y[2 * j + 1]);
      row_out[tid] = make_uint2(p[0], p[1]);
    }
  } else {
    for (int i = tid; i < nvec; i += NTHR) {
      uint4 v = reinterpret_cast<const uint4*>(row_in)[i];
      const __half2* h2 = reinterpret_cast<const __half2*>(&v);
      uint32_t p[2] = {0u, 0u};
  #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(h2[j]);
        float x0 = f.x * 0.25f;
        float x1 = f.y * 0.25f;
        float y0 = x0 * hc_sigmoid_f(x0);
        float y1 = x1 * hc_sigmoid_f(x1);
        if (chan_shift) {  // the scan above subtracted it; keep both passes
                           // equal
          y0 -= chan_shift[(i << 3) + 2 * j];
          y1 -= chan_shift[(i << 3) + 2 * j + 1];
        }
        quant_store(p, j, y0, y1);
      }
      row_out[i] = make_uint2(p[0], p[1]);
    }
  }
}

// Fused INT8 v_dot4 HC up-GEMM + sigmoid + gated mean.
// Templated on <TM, kKT>:
//   <8, 32>: BM=128, BN=128, kKT=32 (16.8 KiB LDS, A_LD=1, B_LD=1)
//   <4, 64>: BM=64,  BN=128, kKT=64 (24.75 KiB LDS, A_LD=1, B_LD=2, half as
//            many K-loop barriers, zero M-padding at M=192/320/448)
// waves_per_eu(4, 8) + unroll 1 on kp keeps VGPRs <= 128 (2 WGs/CU).
template <int TM, int kKT>
__global__ void __launch_bounds__(256)
    __attribute__((amdgpu_waves_per_eu(4, 8)))
    hc_up_mix_prefill_i8_k(const int8_t* __restrict__ lora_i8,
                           const float* __restrict__ lora_scale,
                           const float* __restrict__ lora_base,
                           const int8_t* __restrict__ w_up_i8,
                           const int32_t* __restrict__ w_colsum,
                           const _Float16* __restrict__ w_up_scale,
                           const float* __restrict__ bias,
                           const half* __restrict__ xn, half* __restrict__ out,
                           int M, int H, int R) {
  constexpr int kHC = 4;
  constexpr int TY = 16, HH = 2;
  constexpr int BM = TY * TM;           // 128 or 64
  constexpr int BH = 16 * HH;           // 32
  constexpr int BN = kHC * BH;          // 128
  constexpr int kKP = kKT / 4;          // 8 or 16 dwords per slab
  constexpr int SA = BM + 4;            // 132 or 68 dwords (conflict-free b128)
  constexpr int SB = BN + 2;            // 130 dwords (conflict-free)
  constexpr int kVecPerRow = kKT / 16;  // 2 or 4 uint4/row
  constexpr int kRowsPerPass = 256 / kVecPerRow;  // 128 or 64
  constexpr int kBPasses = BN / kRowsPerPass;     // 1 or 2
  static_assert(BM == kRowsPerPass, "one A uint4 per thread");
  static_assert(BN % kRowsPerPass == 0, "B passes must divide BN");

  __shared__ uint32_t As[2][kKP][SA];
  __shared__ uint32_t Bs[2][kKP][SB];

  const int t = threadIdx.x;
  const int tx = t & 15, ty = t >> 4;
  const int h0 = blockIdx.x * BH;
  const int m0 = blockIdx.y * BM;
  const int HCH = kHC * H;

  const int a_m = t / kVecPerRow;
  const int a_j = t & (kVecPerRow - 1);
  const bool a_ok = (m0 + a_m) < M;
  const int8_t* a_src =
      lora_i8 + (size_t)(a_ok ? (m0 + a_m) : 0) * R + a_j * 16;

  const int b_n0 = t / kVecPerRow;
  const int b_j = t & (kVecPerRow - 1);
  const int8_t* b_src[kBPasses];
  #pragma unroll
  for (int p = 0; p < kBPasses; ++p) {
    const int b_n = b_n0 + p * kRowsPerPass;
    const int b_c = b_n / BH, b_hh = b_n % BH;
    b_src[p] = w_up_i8 + (size_t)(b_c * H + h0 + b_hh) * R + b_j * 16;
  }

  uint4 ra;
  uint4 rb[kBPasses];
  auto fetch = [&](int k0) {
    ra = a_ok ? *reinterpret_cast<const uint4*>(a_src + k0)
              : make_uint4(0, 0, 0, 0);
  #pragma unroll
    for (int p = 0; p < kBPasses; ++p) {
      rb[p] = *reinterpret_cast<const uint4*>(b_src[p] + k0);
    }
  };

  auto stage = [&](int buf) {
    const uint32_t* av = reinterpret_cast<const uint32_t*>(&ra);
  #pragma unroll
    for (int q = 0; q < 4; ++q) {
      As[buf][a_j * 4 + q][a_m] = av[q];
    }
  #pragma unroll
    for (int p = 0; p < kBPasses; ++p) {
      const uint32_t* bv = reinterpret_cast<const uint32_t*>(&rb[p]);
      const int bn = b_n0 + p * kRowsPerPass;
  #pragma unroll
      for (int q = 0; q < 4; ++q) {
        Bs[buf][b_j * 4 + q][bn] = bv[q];
      }
    }
  };

  int32_t acc[TM][kHC][HH];
  #pragma unroll
  for (int i = 0; i < TM; ++i)
  #pragma unroll
    for (int c = 0; c < kHC; ++c)
  #pragma unroll
      for (int e = 0; e < HH; ++e) acc[i][c][e] = 0;

  fetch(0);
  stage(0);
  __syncthreads();

  int cur = 0;
  for (int k0 = 0; k0 < R; k0 += kKT) {
    const bool has_next = (k0 + kKT) < R;
    if (has_next) fetch(k0 + kKT);
  #pragma unroll 1
    for (int kp = 0; kp < kKP; ++kp) {
      uint32_t a[TM];
  #pragma unroll
      for (int i = 0; i < TM; i += 4)
        *reinterpret_cast<uint4*>(&a[i]) =
            *reinterpret_cast<const uint4*>(&As[cur][kp][ty * TM + i]);
      uint32_t b[kHC][HH];
  #pragma unroll
      for (int c = 0; c < kHC; ++c)
        *reinterpret_cast<uint2*>(&b[c][0]) =
            *reinterpret_cast<const uint2*>(&Bs[cur][kp][c * BH + tx * 2]);
  #pragma unroll
      for (int i = 0; i < TM; ++i)
  #pragma unroll
        for (int c = 0; c < kHC; ++c)
  #pragma unroll
          for (int e = 0; e < HH; ++e)
            acc[i][c][e] = sdot4u(a[i], b[c][e], acc[i][c][e]);
    }
    if (has_next) {
      stage(cur ^ 1);
      __syncthreads();
      cur ^= 1;
    }
  }

  // Epilogue: dequant -> sigmoid -> gated mean over 4 HC streams.
  // Keep VGPR pressure under the 128-VGPR / 2-WGs-per-CU cliff: do not hoard
  // bias[4][2] across the TM loop (L1-cached per channel anyway).
  const int h = h0 + tx * HH;
  float wsc[kHC][HH], cs[kHC][HH];
  #pragma unroll
  for (int c = 0; c < kHC; ++c) {
    wsc[c][0] = static_cast<float>(w_up_scale[c * H + h + 0]);
    wsc[c][1] = static_cast<float>(w_up_scale[c * H + h + 1]);
    cs[c][0] = w_colsum ? static_cast<float>(w_colsum[c * H + h + 0]) : 0.0f;
    cs[c][1] = w_colsum ? static_cast<float>(w_colsum[c * H + h + 1]) : 0.0f;
  }
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = m0 + ty * TM + i;
    if (row >= M) continue;
    const float asc = lora_scale[row];
    const float ab = lora_base ? lora_base[row] : 0.0f;
    const half* xr = xn + (size_t)row * HCH + h;
    float mix0 = 0.0f, mix1 = 0.0f;
  #pragma unroll
    for (int c = 0; c < kHC; ++c) {
      const float2 xv =
          __half22float2(*reinterpret_cast<const half2*>(xr + c * H));
      // `bias` carries the exact term z W^T of the activation shift.
      const float g0 =
          (static_cast<float>(acc[i][c][0]) * asc + ab * cs[c][0]) * wsc[c][0] +
          (bias ? bias[c * H + h + 0] : 0.0f);
      const float g1 =
          (static_cast<float>(acc[i][c][1]) * asc + ab * cs[c][1]) * wsc[c][1] +
          (bias ? bias[c * H + h + 1] : 0.0f);
      mix0 += hc_sigmoid_f(g0) * xv.x;
      mix1 += hc_sigmoid_f(g1) * xv.y;
    }
    *reinterpret_cast<half2*>(out + (size_t)row * H + h) =
        __floats2half2_rn(mix0 * 0.25f, mix1 * 0.25f);
  }
}

// Phase 2 (#2): Fused HC down split-K reduce + inj copy + silu(dai/4) +
// optional D*H64+Householder rotation + per-token int8 quant for HC-up.
// Eliminates gemm_w8a8_i8_splitk_reduce_k and the fp16 dai [M, N_down] buffer.
template <int NTHR>
__global__ void __launch_bounds__(NTHR) hc_down_splitk_silu_quant_k(
    const int32_t* __restrict__ part, const float* __restrict__ y_scale,
    const float* __restrict__ y_base, const int32_t* __restrict__ wd_colsum,
    const _Float16* __restrict__ wd_scale, const _Float16* __restrict__ wd_bias,
    int8_t* __restrict__ lora_i8, float* __restrict__ lora_scale,
    float* __restrict__ lora_base, const float* __restrict__ up_shift,
    _Float16* __restrict__ inj_out, int inj_cols, int M, int N_down, int R,
    int k_splits, bool asym_up, int rot_mode) {
  constexpr int kMaxBlk = NTHR / 8;
  constexpr int kWaves = NTHR / 32;
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int nvec = R >> 3;
  const int nblk = R >> 6;
  const int64_t stride_ks = (int64_t)M * N_down;
  const int64_t row_off = (int64_t)m * N_down;
  const float ysc = y_scale[m];
  const float yb = y_base ? y_base[m] : 0.0f;
  uint2* row_out = reinterpret_cast<uint2*>(lora_i8 + (int64_t)m * R);

  if (inj_out && tid < inj_cols) {
    const int c = R + tid;
    int32_t sum = 0;
  #pragma unroll 4
    for (int ks = 0; ks < k_splits; ++ks) {
      sum += part[(int64_t)ks * stride_ks + row_off + c];
    }
    const float cs = wd_colsum ? static_cast<float>(wd_colsum[c]) : 0.0f;
    const float bi = wd_bias ? static_cast<float>(wd_bias[c]) : 0.0f;
    const float val =
        (static_cast<float>(sum) * ysc + yb * cs) *
            static_cast<float>(wd_scale[c]) +
        bi;
    inj_out[(int64_t)m * inj_cols + tid] = static_cast<_Float16>(val);
  }

  __shared__ float sh_blk[kMaxBlk][64];

  float local_lo = 1e30f;
  float local_hi = -1e30f;
  float reg_y[8];
  const bool single_pass = (nvec <= NTHR);

  auto eval_vec8 = [&](int vec_idx, float out_y[8]) {
    const int kc = vec_idx << 3;
    int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  #pragma unroll 4
    for (int ks = 0; ks < k_splits; ++ks) {
      const int4* p4 = reinterpret_cast<const int4*>(
          part + (int64_t)ks * stride_ks + row_off + kc);
      const int4 v0 = p4[0];
      const int4 v1 = p4[1];
      acc[0] += v0.x;
      acc[1] += v0.y;
      acc[2] += v0.z;
      acc[3] += v0.w;
      acc[4] += v1.x;
      acc[5] += v1.y;
      acc[6] += v1.z;
      acc[7] += v1.w;
    }
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = kc + i;
      const float cs = wd_colsum ? static_cast<float>(wd_colsum[c]) : 0.0f;
      const float bi = wd_bias ? static_cast<float>(wd_bias[c]) : 0.0f;
      const float dai_v =
          (static_cast<float>(acc[i]) * ysc + yb * cs) *
              static_cast<float>(wd_scale[c]) +
          bi;
      const float x0 = dai_v * 0.25f;
      float y0 = x0 * hc_sigmoid_f(x0);
      if (up_shift) y0 -= up_shift[c];
      out_y[i] = y0;
    }
  };

  if (single_pass) {
    if (tid < nvec) {
      const int kc = tid << 3;
      eval_vec8(tid, reg_y);
      if (rot_mode == 2) {
  #pragma unroll
        for (int i = 0; i < 8; ++i) reg_y[i] *= rot_sign(kc + i);
      }
      if (rot_mode >= 1) h64_rotate(reg_y, tid & 7);
    }
    if (rot_mode == 2 && nblk > 1) {
      if (tid < nvec) {
        const int b = tid >> 3;
        const int j0 = (tid & 7) << 3;
  #pragma unroll
        for (int i = 0; i < 8; ++i) sh_blk[b][j0 + i] = reg_y[i];
      }
      __syncthreads();
      if (tid < nvec) {
        const int j0 = (tid & 7) << 3;
        const float coeff = 2.0f / static_cast<float>(nblk);
  #pragma unroll
        for (int i = 0; i < 8; ++i) {
          float s = 0.0f;
          for (int bb = 0; bb < nblk; ++bb) s += sh_blk[bb][j0 + i];
          reg_y[i] -= coeff * s;
        }
      }
    }
    if (tid < nvec) {
  #pragma unroll
      for (int i = 0; i < 8; ++i) {
        local_lo = fminf(local_lo, reg_y[i]);
        local_hi = fmaxf(local_hi, reg_y[i]);
      }
    }
  } else {
    for (int v = tid; v < nvec; v += NTHR) {
      float tmp[8];
      eval_vec8(v, tmp);
  #pragma unroll
      for (int i = 0; i < 8; ++i) {
        local_lo = fminf(local_lo, tmp[i]);
        local_hi = fmaxf(local_hi, tmp[i]);
      }
    }
  }

  const int lane = tid & 31;
  const int wave = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_lo = fminf(local_lo, __shfl_xor(local_lo, off, 32));
    local_hi = fmaxf(local_hi, __shfl_xor(local_hi, off, 32));
  }
  __shared__ float smin[kWaves];
  __shared__ float smax[kWaves];
  if (lane == 0) {
    smin[wave] = local_lo;
    smax[wave] = local_hi;
  }
  __syncthreads();
  float row_lo = (tid < kWaves) ? smin[tid] : 1e30f;
  float row_hi = (tid < kWaves) ? smax[tid] : -1e30f;
  if (wave == 0) {
    if constexpr (kWaves > 2) {
      row_lo = fminf(row_lo, __shfl_xor(row_lo, 2, 32));
      row_hi = fmaxf(row_hi, __shfl_xor(row_hi, 2, 32));
    }
    row_lo = fminf(row_lo, __shfl_xor(row_lo, 1, 32));
    row_hi = fmaxf(row_hi, __shfl_xor(row_hi, 1, 32));
    if (lane == 0) {
      smin[0] = row_lo;
      smax[0] = row_hi;
    }
  }
  __syncthreads();

  row_lo = smin[0];
  row_hi = smax[0];
  float scale, inv_scale, zoff, base;
  if (asym_up) {
    const float range = row_hi - row_lo;
    scale = (range > 0.0f) ? (range * (1.0f / 255.0f)) : 0.0f;
    inv_scale = (range > 0.0f) ? (255.0f / range) : 0.0f;
    zoff = -row_lo * inv_scale - 128.0f;
    base = scale * 128.0f + row_lo;
  } else {
    const float amax = fmaxf(row_hi, -row_lo);
    scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    zoff = 0.0f;
    base = 0.0f;
  }
  if (tid == 0) {
    lora_scale[m] = scale;
    lora_base[m] = base;
  }

  auto quant_store = [&](uint32_t q[2], int j, float y0, float y1) {
    uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(
        max(-128, min(127, __float2int_rn(y0 * inv_scale + zoff)))));
    uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(
        max(-128, min(127, __float2int_rn(y1 * inv_scale + zoff)))));
    q[j >> 1] |= (q0 | (q1 << 8)) << ((j & 1) * 16);
  };

  if (single_pass) {
    if (tid < nvec) {
      uint32_t p[2] = {0u, 0u};
  #pragma unroll
      for (int j = 0; j < 4; ++j)
        quant_store(p, j, reg_y[2 * j + 0], reg_y[2 * j + 1]);
      row_out[tid] = make_uint2(p[0], p[1]);
    }
  } else {
    for (int v = tid; v < nvec; v += NTHR) {
      float tmp[8];
      eval_vec8(v, tmp);
      uint32_t p[2] = {0u, 0u};
  #pragma unroll
      for (int j = 0; j < 4; ++j)
        quant_store(p, j, tmp[2 * j + 0], tmp[2 * j + 1]);
      row_out[v] = make_uint2(p[0], p[1]);
    }
  }
}

#else  // non-RDNA2 device pass: signature parity, empty body.

template <int NTHR>
__global__ void __launch_bounds__(NTHR)
    hc_silu_quant_k(const _Float16*, int, int8_t*, float*, float*, const float*,
                    _Float16*, int, int, int, bool, int) {}

template <int TM, int kKT>
__global__ void __launch_bounds__(256)
    hc_up_mix_prefill_i8_k(const int8_t*, const float*, const float*,
                           const int8_t*, const int32_t*, const _Float16*,
                           const float*, const half*, half*, int, int, int) {}

template <int NTHR>
__global__ void __launch_bounds__(NTHR)
    hc_down_splitk_silu_quant_k(const int32_t*, const float*, const float*,
                                const int32_t*, const _Float16*,
                                const _Float16*, int8_t*, float*, float*,
                                const float*, _Float16*, int, int, int, int,
                                int, bool, int) {}

#endif  // __HIP__RDNA2_W8A8__ || !__HIP_DEVICE_COMPILE__

static inline void launch_hc_up_mix_prefill_i8(
    const int8_t* lora_i8, const float* lora_scale, const float* lora_base,
    const int8_t* w_up_i8, const int32_t* w_colsum, const _Float16* w_up_scale,
    const float* bias, const half* xn, half* out, int64_t M, int64_t H,
    int64_t R, hipStream_t stream) {
  int tile = 0;  // 0=auto, 1=BM128_K32, 2=BM64_K64
  if (const char* e = ::getenv("VLLM_RDNA_HC_UP_TILE")) {
    if (e[0] >= '0' && e[0] <= '2' && e[1] == '\0') tile = e[0] - '0';
  }
  const bool use_bm64 =
      (R % 64 == 0) &&
      (tile == 2 || (tile == 0 && (M <= 192 || (M <= 384 && (M % 128) != 0))));
  if (use_bm64) {
    const dim3 grid(static_cast<unsigned>(H / 32),
                    static_cast<unsigned>((M + 63) / 64));
    hc_up_mix_prefill_i8_k<4, 64><<<grid, dim3(256), 0, stream>>>(
        lora_i8, lora_scale, lora_base, w_up_i8, w_colsum, w_up_scale, bias, xn,
        out, static_cast<int>(M), static_cast<int>(H), static_cast<int>(R));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    const dim3 grid(static_cast<unsigned>(H / 32),
                    static_cast<unsigned>((M + 127) / 128));
    hc_up_mix_prefill_i8_k<8, 32><<<grid, dim3(256), 0, stream>>>(
        lora_i8, lora_scale, lora_base, w_up_i8, w_colsum, w_up_scale, bias, xn,
        out, static_cast<int>(M), static_cast<int>(H), static_cast<int>(R));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

}  // namespace gemm_w8a8_i8_rdna2
}  // namespace vllm

at::Tensor rdna_hc_up_gate_mix_prefill_i8(
    const at::Tensor& dai, const at::Tensor& w_up_i8,
    const at::Tensor& w_up_scale, const at::Tensor& xn, int64_t lora_rank,
    int64_t hc_count, const std::optional<at::Tensor>& w_colsum, bool asym,
    const std::optional<at::Tensor>& shift,
    const std::optional<at::Tensor>& bias, int64_t rot,
    const std::optional<at::Tensor>& inj_out) {
  TORCH_CHECK(hc_count == 4, "rdna_hc_up_gate_mix_prefill_i8: hc_count == 4");
  TORCH_CHECK(dai.dtype() == torch::kFloat16 && xn.dtype() == torch::kFloat16,
              "rdna_hc_up_gate_mix_prefill_i8: dai and xn must be fp16");
  TORCH_CHECK(
      w_up_i8.dtype() == torch::kInt8 && w_up_scale.dtype() == torch::kFloat16,
      "rdna_hc_up_gate_mix_prefill_i8: w_up_i8 int8, scale fp16");
  const int64_t M = dai.size(0);
  const int64_t ld_dai = dai.stride(0);
  const int64_t R = lora_rank;
  const int64_t H = xn.size(1) / hc_count;
  const int64_t N = w_up_i8.size(0);
  TORCH_CHECK(R % 64 == 0 && H % 32 == 0,
              "rdna_hc_up_gate_mix_prefill_i8: R%64==0, H%32==0");
  TORCH_CHECK(dai.dim() == 2 && dai.stride(1) == 1 && ld_dai % 8 == 0,
              "rdna_hc_up_gate_mix_prefill_i8: dai must be contiguous with "
              "stride(0)%8==0");
  TORCH_CHECK(xn.dim() == 2 && xn.is_contiguous() && w_up_i8.is_contiguous() &&
                  w_up_scale.is_contiguous(),
              "rdna_hc_up_gate_mix_prefill_i8: xn, w_up_i8, w_up_scale must be "
              "contiguous");
  TORCH_CHECK(!asym || (w_colsum.has_value() && w_colsum->defined()),
              "rdna_hc_up_gate_mix_prefill_i8: asym needs the weight column "
              "sums");
  TORCH_CHECK(!w_colsum.has_value() || !w_colsum->defined() ||
                  (w_colsum->dtype() == torch::kInt32 &&
                   w_colsum->numel() == N && w_colsum->is_cuda()),
              "rdna_hc_up_gate_mix_prefill_i8: w_colsum must be int32 [N]");

  using namespace vllm::gemm_w8a8_i8_rdna2;
  c10::cuda::CUDAGuard device_guard(dai.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  at::Tensor out = at::empty({M, H}, xn.options());
  if (M == 0) return out;

  const int32_t* cs_ptr = nullptr;
  at::Tensor cs_c;
  if (asym && w_colsum.has_value() && w_colsum->defined()) {
    cs_c = w_colsum->contiguous();
    cs_ptr = cs_c.data_ptr<int32_t>();
  }

  torch::Tensor lora_i8, lora_scale;
  get_scratch(dai.device().index(), M, R, lora_i8, lora_scale, dai.device());
  float* lsc_ptr = lora_scale.data_ptr<float>();
  float* lbase_ptr = lsc_ptr + M;

  const float* shift_ptr = nullptr;
  at::Tensor shift_c;
  if (shift.has_value() && shift->defined()) {
    TORCH_CHECK(shift->dtype() == torch::kFloat32 && shift->numel() == R,
                "rdna_hc_up_gate_mix_prefill_i8: shift must be fp32 [R]");
    shift_c = shift->contiguous();
    shift_ptr = shift_c.data_ptr<float>();
  }
  const float* bias_ptr = nullptr;
  at::Tensor bias_c;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->dtype() == torch::kFloat32 && bias->numel() == N,
                "rdna_hc_up_gate_mix_prefill_i8: bias must be fp32 [N]");
    bias_c = bias->contiguous();
    bias_ptr = bias_c.data_ptr<float>();
  }
  _Float16* inj_ptr = nullptr;
  int inj_cols = 0;
  if (inj_out.has_value() && inj_out->defined()) {
    TORCH_CHECK(inj_out->dtype() == torch::kFloat16 && inj_out->is_cuda() &&
                    inj_out->is_contiguous() && inj_out->dim() == 2 &&
                    inj_out->size(0) == M &&
                    R + inj_out->size(1) <= dai.size(1) &&
                    inj_out->size(1) <= 128,
                "rdna_hc_up_gate_mix_prefill_i8: invalid inj_out");
    inj_ptr = reinterpret_cast<_Float16*>(inj_out->data_ptr());
    inj_cols = static_cast<int>(inj_out->size(1));
  }
  const int rot_mode = (rot == 64) ? 1 : ((rot == 65) ? 2 : 0);
  TORCH_CHECK(rot == 0 || (rot_mode > 0 && R % 64 == 0 && R <= 1024),
              "rdna_hc_up_gate_mix_prefill_i8: rot must be 0, 64 or 65 with "
              "R%64==0 and R<=1024");
  hc_silu_quant_k<128>
      <<<dim3(static_cast<unsigned>(M)), dim3(128), 0, stream>>>(
          reinterpret_cast<const _Float16*>(dai.data_ptr()),
          static_cast<int>(ld_dai), lora_i8.data_ptr<int8_t>(), lsc_ptr,
          lbase_ptr, shift_ptr, inj_ptr, inj_cols, static_cast<int>(M),
          static_cast<int>(R), asym, rot_mode);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  const float* mix_lbase = asym ? lbase_ptr : nullptr;
  launch_hc_up_mix_prefill_i8(
      lora_i8.data_ptr<int8_t>(), lsc_ptr, mix_lbase,
      w_up_i8.data_ptr<int8_t>(), cs_ptr,
      reinterpret_cast<const _Float16*>(w_up_scale.data_ptr()), bias_ptr,
      reinterpret_cast<const half*>(xn.data_ptr()),
      reinterpret_cast<half*>(out.data_ptr()), M, H, R, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// Phase 2 (#2): Fused HC down split-K GEMM + silu/rot/quant + HC up mix.
// Consumes pre-quantized (y_i8, y_scale, y_base) from hc_combine_norm_quant
// and skips both gemm_w8a8_i8_splitk_reduce_k and the fp16 dai buffer.
at::Tensor rdna_hc_down_up_mix_prefill_i8(
    const at::Tensor& y_i8, const at::Tensor& y_scale, const at::Tensor& y_base,
    const at::Tensor& w_down_i8, const at::Tensor& w_down_scale,
    const std::optional<at::Tensor>& w_down_bias,
    const std::optional<at::Tensor>& w_down_colsum, bool asym_down,
    const at::Tensor& w_up_i8, const at::Tensor& w_up_scale,
    const at::Tensor& xn, int64_t lora_rank, int64_t hc_count,
    const std::optional<at::Tensor>& w_up_colsum, bool asym_up,
    const std::optional<at::Tensor>& up_shift,
    const std::optional<at::Tensor>& up_bias, int64_t rot,
    const std::optional<at::Tensor>& inj_out) {
  TORCH_CHECK(hc_count == 4, "rdna_hc_down_up_mix_prefill_i8: hc_count == 4");
  TORCH_CHECK(y_i8.is_cuda() && w_down_i8.is_cuda() && w_up_i8.is_cuda() &&
                  xn.is_cuda(),
              "rdna_hc_down_up_mix_prefill_i8: CUDA tensors required");
  TORCH_CHECK(y_i8.dtype() == torch::kInt8 &&
                  w_down_i8.dtype() == torch::kInt8 &&
                  w_down_scale.dtype() == torch::kFloat16 &&
                  w_up_i8.dtype() == torch::kInt8 &&
                  w_up_scale.dtype() == torch::kFloat16 &&
                  xn.dtype() == torch::kFloat16,
              "rdna_hc_down_up_mix_prefill_i8: dtype mismatch");
  const int64_t M = y_i8.size(0);
  const int64_t K = y_i8.size(1);
  const int64_t N_down = w_down_i8.size(0);
  const int64_t R = lora_rank;
  const int64_t H = K / hc_count;
  const int64_t N_up = w_up_i8.size(0);
  TORCH_CHECK(K % 64 == 0 && R % 64 == 0 && H % 32 == 0 && N_down % 8 == 0 &&
                  w_down_i8.size(1) == K && w_up_i8.size(1) == R &&
                  N_up == K && xn.size(0) == M && xn.size(1) == K,
              "rdna_hc_down_up_mix_prefill_i8: shape mismatch");

  const at::Tensor y_c = y_i8.contiguous();
  const at::Tensor ysc_c = y_scale.contiguous();
  const at::Tensor yb_c = y_base.contiguous();
  const at::Tensor wd_c = w_down_i8.contiguous();
  const at::Tensor wds_c = w_down_scale.contiguous();
  const at::Tensor wu_c = w_up_i8.contiguous();
  const at::Tensor wus_c = w_up_scale.contiguous();
  const at::Tensor xn_c = xn.contiguous();

  using namespace vllm::gemm_w8a8_i8_rdna2;
  c10::cuda::CUDAGuard device_guard(y_c.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  at::Tensor out = at::empty({M, H}, xn_c.options());
  if (M == 0) return out;

  at::Tensor wdb_c, wdcs_c, wucs_c, ush_c, ubi_c;
  const _Float16* wdb_ptr = nullptr;
  const int32_t* wdcs_ptr = nullptr;
  const int32_t* wucs_ptr = nullptr;
  const float* ush_ptr = nullptr;
  const float* ubi_ptr = nullptr;
  if (w_down_bias.has_value() && w_down_bias->defined()) {
    wdb_c = w_down_bias->contiguous();
    wdb_ptr = reinterpret_cast<const _Float16*>(wdb_c.data_ptr());
  }
  const bool use_asym_down =
      asym_down && w_down_colsum.has_value() && w_down_colsum->defined();
  if (use_asym_down) {
    wdcs_c = w_down_colsum->contiguous();
    wdcs_ptr = wdcs_c.data_ptr<int32_t>();
  }
  const bool use_asym_up =
      asym_up && w_up_colsum.has_value() && w_up_colsum->defined();
  if (use_asym_up) {
    wucs_c = w_up_colsum->contiguous();
    wucs_ptr = wucs_c.data_ptr<int32_t>();
  }
  if (up_shift.has_value() && up_shift->defined()) {
    ush_c = up_shift->contiguous();
    ush_ptr = ush_c.data_ptr<float>();
  }
  if (up_bias.has_value() && up_bias->defined()) {
    ubi_c = up_bias->contiguous();
    ubi_ptr = ubi_c.data_ptr<float>();
  }
  _Float16* inj_ptr = nullptr;
  int inj_cols = 0;
  if (inj_out.has_value() && inj_out->defined()) {
    TORCH_CHECK(inj_out->dtype() == torch::kFloat16 && inj_out->is_cuda() &&
                    inj_out->is_contiguous() && inj_out->dim() == 2 &&
                    inj_out->size(0) == M &&
                    R + inj_out->size(1) <= N_down && inj_out->size(1) <= 128,
                "rdna_hc_down_up_mix_prefill_i8: invalid inj_out");
    inj_ptr = reinterpret_cast<_Float16*>(inj_out->data_ptr());
    inj_cols = static_cast<int>(inj_out->size(1));
  }
  const int rot_mode = (rot == 64) ? 1 : ((rot == 65) ? 2 : 0);
  TORCH_CHECK(rot == 0 || (rot_mode > 0 && R % 64 == 0 && R <= 1024),
              "rdna_hc_down_up_mix_prefill_i8: invalid rot");

  // Optimal split-K on D7_I8 (64x64x64) for N_down=336, K=10240:
  // M=64..128 -> sk=8, M=192..448 -> sk=4 (fills 72..168 WGs), M>=512 -> sk=3.
  const int64_t ntm = (M + D7_I8::BM - 1) / D7_I8::BM;
  const int64_t ntn = (N_down + D7_I8::BN - 1) / D7_I8::BN;
  const int max_ks = std::max<int>(1, static_cast<int>((K / 64) / 4));
  int k_splits = 3;
  if (M <= 128) {
    k_splits = std::min<int>(8, max_ks);
  } else if (M < 512) {
    const int64_t tiles = ntm * ntn;
    k_splits = std::min<int>(
        std::min<int>(6, max_ks),
        std::max<int>(3, static_cast<int>((96 + tiles - 1) / tiles)));
  }

  torch::Tensor part_buf = torch::empty(
      {(int64_t)k_splits * M * N_down},
      torch::TensorOptions().dtype(torch::kInt32).device(y_c.device()));
  int32_t* part = part_buf.data_ptr<int32_t>();

  const float* ysc_ptr = ysc_c.data_ptr<float>();
  const float* yb_ptr = use_asym_down ? yb_c.data_ptr<float>() : nullptr;
  const _Float16* wds_ptr =
      reinterpret_cast<const _Float16*>(wds_c.data_ptr());

  // 1. HC down split-K GEMM -> int32 partials
  gemm_w8a8_i8_kernel<D7_I8, true, false>
      <<<dim3(static_cast<unsigned>(ntm * ntn),
              static_cast<unsigned>(k_splits)),
         dim3(D7_I8::T), 0, stream>>>(
          reinterpret_cast<const char*>(y_c.data_ptr<int8_t>()),
          reinterpret_cast<const char*>(wd_c.data_ptr<int8_t>()), ysc_ptr,
          yb_ptr, wdcs_ptr, wds_ptr, wdb_ptr, nullptr, nullptr, part,
          static_cast<int>(M), static_cast<int>(N_down), static_cast<int>(K),
          k_splits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // 2. Fused split-K reduce + inj copy + silu(dai/4) + rot + int8 quant
  torch::Tensor lora_i8, lora_scale;
  get_scratch(y_c.device().index(), M, R, lora_i8, lora_scale, y_c.device());
  float* lsc_ptr = lora_scale.data_ptr<float>();
  float* lbase_ptr = lsc_ptr + M;

  hc_down_splitk_silu_quant_k<128>
      <<<dim3(static_cast<unsigned>(M)), dim3(128), 0, stream>>>(
          part, ysc_ptr, yb_ptr, wdcs_ptr, wds_ptr, wdb_ptr,
          lora_i8.data_ptr<int8_t>(), lsc_ptr, lbase_ptr, ush_ptr, inj_ptr,
          inj_cols, static_cast<int>(M), static_cast<int>(N_down),
          static_cast<int>(R), k_splits, use_asym_up, rot_mode);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // 3. HC up GEMM + sigmoid + gated mean -> block_input [M, H]
  const float* mix_lbase = use_asym_up ? lbase_ptr : nullptr;
  launch_hc_up_mix_prefill_i8(
      lora_i8.data_ptr<int8_t>(), lsc_ptr, mix_lbase, wu_c.data_ptr<int8_t>(),
      wucs_ptr, reinterpret_cast<const _Float16*>(wus_c.data_ptr()), ubi_ptr,
      reinterpret_cast<const half*>(xn_c.data_ptr()),
      reinterpret_cast<half*>(out.data_ptr()), M, H, R, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// ===========================================================================
// W4: Fused shared-expert gate dot + sigmoid + in-place scale, and exact FP16
// skinny-N (1..32) v_dot2 GEMM for GDN in_proj_ba (N=24, K=2560).
// ===========================================================================
namespace vllm {
namespace gemm_w8a8_i8_rdna2 {

#if defined(__HIP__RDNA2_W8A8__) || !defined(__HIP_DEVICE_COMPILE__)

using f16x2 = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float fdot2_rdna2(f16x2 a, f16x2 b, float c) {
  return __builtin_amdgcn_fdot2(a, b, c, false);
}

// In-place out[m, :] *= sigmoid(dot(x[m, :], w_gate[:])).
// 1 block of 256 threads per row m; K % 8 == 0.
__global__ void __launch_bounds__(256)
    se_gate_mul_f16_k(const _Float16* __restrict__ x,
                      const _Float16* __restrict__ w_gate,
                      _Float16* __restrict__ out, int M, int K) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int nvec = K >> 3;  // 8 fp16 = 16 bytes
  const uint4* x_row = reinterpret_cast<const uint4*>(x + (int64_t)m * K);
  const uint4* w_vec = reinterpret_cast<const uint4*>(w_gate);
  uint4* o_row = reinterpret_cast<uint4*>(out + (int64_t)m * K);

  float acc = 0.0f;
  for (int i = tid; i < nvec; i += 256) {
    const uint4 xv = x_row[i];
    const uint4 wv = w_vec[i];
    const f16x2* xh = reinterpret_cast<const f16x2*>(&xv);
    const f16x2* wh = reinterpret_cast<const f16x2*>(&wv);
  #pragma unroll
    for (int j = 0; j < 4; ++j) acc = fdot2_rdna2(xh[j], wh[j], acc);
  }

  const int lane = tid & 31;
  const int wave = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
  __shared__ float ssum[8];
  if (lane == 0) ssum[wave] = acc;
  __syncthreads();
  float tot = (tid < 8) ? ssum[tid] : 0.0f;
  if (wave == 0) {
  #pragma unroll
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor(tot, off, 32);
    if (lane == 0) ssum[0] = hc_sigmoid_f(tot);
  }
  __syncthreads();

  const float g = ssum[0];
  for (int i = tid; i < nvec; i += 256) {
    uint4 ov = o_row[i];
    __half2* oh = reinterpret_cast<__half2*>(&ov);
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(oh[j]);
      oh[j] = __floats2half2_rn(f.x * g, f.y * g);
    }
    o_row[i] = ov;
  }
}

// Exact FP16 v_dot2 GEMM for skinny N (1 <= N <= 32, K % 64 == 0).
// BM=16, BN=32, BK=64 fp16; 256 threads (8 warps, 2 rows/warp, 1 col/lane).
// Double-buffered LDS: sX[2][16][64] (4 KiB) + sW[2][32][66] (8.45 KiB).
__global__ void __launch_bounds__(256)
    gemm_skinny_n_f16_k(const _Float16* __restrict__ X,
                        const _Float16* __restrict__ W,
                        const _Float16* __restrict__ bias,
                        _Float16* __restrict__ C, int M, int N, int K) {
  constexpr int BM = 16;
  constexpr int BN = 32;
  constexpr int BK = 64;
  constexpr int W_STRIDE =
      BK + 2;  // 66 halves -> conflict-free half2 across 32 lanes

  __shared__ __attribute__((aligned(16))) _Float16 sX[2][BM][BK];
  __shared__ __attribute__((aligned(16))) _Float16 sW[2][BN][W_STRIDE];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;  // 0..7 -> owns rows 2*wave, 2*wave+1
  const int m0 = blockIdx.x * BM;

  // Global load indices: 256 threads load 32x8=256 uint4 for W, first 128 load
  // 16x8=128 uint4 for X.
  const int w_row = tid >> 3;  // 0..31
  const int w_vec = tid & 7;   // 0..7 (each uint4 = 8 fp16)
  const int x_row = tid >> 3;  // 0..15 for tid < 128
  const int x_vec = tid & 7;   // 0..7
  const bool w_ok = (w_row < N);
  const bool x_ok = (tid < 128) && (m0 + x_row < M);

  const uint4* w_base =
      reinterpret_cast<const uint4*>(W + (int64_t)(w_ok ? w_row : 0) * K) +
      w_vec;
  const uint4* x_base = reinterpret_cast<const uint4*>(
                            X + (int64_t)(x_ok ? (m0 + x_row) : 0) * K) +
                        x_vec;

  const int nk = K / BK;
  uint4 rx = make_uint4(0, 0, 0, 0);
  uint4 rw = make_uint4(0, 0, 0, 0);

  auto load_g = [&](int kt) {
    const int koff = kt * 8;  // 64 fp16 = 8 uint4
    if (x_ok) rx = x_base[koff];
    rw = w_ok ? w_base[koff] : make_uint4(0, 0, 0, 0);
  };
  auto store_s = [&](int buf) {
    if (tid < 128) {
      *reinterpret_cast<uint4*>(&sX[buf][x_row][x_vec * 8]) = rx;
    }
    // W_STRIDE=66 is 4-byte aligned, not 16-byte; store 4 uint32 dwords.
    const uint32_t* rw32 = reinterpret_cast<const uint32_t*>(&rw);
    uint32_t* dst = reinterpret_cast<uint32_t*>(&sW[buf][w_row][w_vec * 8]);
  #pragma unroll
    for (int q = 0; q < 4; ++q) dst[q] = rw32[q];
  };

  float acc0 = 0.0f, acc1 = 0.0f;
  const int r0 = wave * 2;
  const int r1 = r0 + 1;

  load_g(0);
  store_s(0);
  __syncthreads();

  int buf = 0;
  for (int kt = 1; kt < nk; ++kt) {
    load_g(kt);
    const f16x2* px0 = reinterpret_cast<const f16x2*>(sX[buf][r0]);
    const f16x2* px1 = reinterpret_cast<const f16x2*>(sX[buf][r1]);
    const f16x2* pw = reinterpret_cast<const f16x2*>(sW[buf][lane]);
  #pragma unroll
    for (int kp = 0; kp < BK / 2; ++kp) {
      const f16x2 wv = pw[kp];
      acc0 = fdot2_rdna2(px0[kp], wv, acc0);
      acc1 = fdot2_rdna2(px1[kp], wv, acc1);
    }
    buf ^= 1;
    store_s(buf);
    __syncthreads();
  }
  {
    const f16x2* px0 = reinterpret_cast<const f16x2*>(sX[buf][r0]);
    const f16x2* px1 = reinterpret_cast<const f16x2*>(sX[buf][r1]);
    const f16x2* pw = reinterpret_cast<const f16x2*>(sW[buf][lane]);
  #pragma unroll
    for (int kp = 0; kp < BK / 2; ++kp) {
      const f16x2 wv = pw[kp];
      acc0 = fdot2_rdna2(px0[kp], wv, acc0);
      acc1 = fdot2_rdna2(px1[kp], wv, acc1);
    }
  }

  if (lane < N) {
    const float b = bias ? static_cast<float>(bias[lane]) : 0.0f;
    if (m0 + r0 < M)
      C[(int64_t)(m0 + r0) * N + lane] = static_cast<_Float16>(acc0 + b);
    if (m0 + r1 < M)
      C[(int64_t)(m0 + r1) * N + lane] = static_cast<_Float16>(acc1 + b);
  }
}

#else

__global__ void __launch_bounds__(256)
    se_gate_mul_f16_k(const _Float16*, const _Float16*, _Float16*, int, int) {}

__global__ void __launch_bounds__(256)
    gemm_skinny_n_f16_k(const _Float16*, const _Float16*, const _Float16*,
                        _Float16*, int, int, int) {}

#endif

}  // namespace gemm_w8a8_i8_rdna2
}  // namespace vllm

void se_gate_mul_f16_rdna2(const at::Tensor& x, const at::Tensor& w_gate,
                           at::Tensor& out) {
  TORCH_CHECK(x.is_cuda() && w_gate.is_cuda() && out.is_cuda(),
              "se_gate_mul_f16_rdna2: CUDA/HIP tensors required");
  TORCH_CHECK(x.dtype() == torch::kFloat16 &&
                  w_gate.dtype() == torch::kFloat16 &&
                  out.dtype() == torch::kFloat16,
              "se_gate_mul_f16_rdna2: fp16 tensors required");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(x.dim() == 2 && out.dim() == 2 && out.size(0) == M &&
                  out.size(1) == K && w_gate.numel() == K,
              "se_gate_mul_f16_rdna2: shape mismatch");
  TORCH_CHECK(K % 8 == 0 && x.is_contiguous() && w_gate.is_contiguous() &&
                  out.is_contiguous(),
              "se_gate_mul_f16_rdna2: contiguous fp16 with K%8==0 required");
  if (M == 0) return;
  c10::cuda::CUDAGuard device_guard(x.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  vllm::gemm_w8a8_i8_rdna2::se_gate_mul_f16_k<<<dim3(static_cast<unsigned>(M)),
                                                dim3(256), 0, stream>>>(
      reinterpret_cast<const _Float16*>(x.data_ptr()),
      reinterpret_cast<const _Float16*>(w_gate.data_ptr()),
      reinterpret_cast<_Float16*>(out.data_ptr()), static_cast<int>(M),
      static_cast<int>(K));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor gemm_skinny_n_f16_rdna2(const at::Tensor& x, const at::Tensor& w,
                                   const std::optional<at::Tensor>& bias) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda(),
              "gemm_skinny_n_f16_rdna2: CUDA/HIP tensors required");
  TORCH_CHECK(x.dtype() == torch::kFloat16 && w.dtype() == torch::kFloat16,
              "gemm_skinny_n_f16_rdna2: fp16 required");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2,
              "gemm_skinny_n_f16_rdna2: 2D tensors required");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = w.size(0);
  TORCH_CHECK(w.size(1) == K && N >= 1 && N <= 32 && K % 64 == 0,
              "gemm_skinny_n_f16_rdna2: require 1<=N<=32 and K%64==0");
  const at::Tensor x_c = x.contiguous();
  const at::Tensor w_c = w.contiguous();
  const _Float16* bias_ptr = nullptr;
  at::Tensor b_c;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->dtype() == torch::kFloat16 && bias->numel() == N,
                "gemm_skinny_n_f16_rdna2: bias must be fp16 [N]");
    b_c = bias->contiguous();
    bias_ptr = reinterpret_cast<const _Float16*>(b_c.data_ptr());
  }
  c10::cuda::CUDAGuard device_guard(x_c.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  at::Tensor out = at::empty({M, N}, x_c.options());
  if (M == 0) return out;
  const dim3 grid(static_cast<unsigned>((M + 15) / 16));
  vllm::gemm_w8a8_i8_rdna2::gemm_skinny_n_f16_k<<<grid, dim3(256), 0, stream>>>(
      reinterpret_cast<const _Float16*>(x_c.data_ptr()),
      reinterpret_cast<const _Float16*>(w_c.data_ptr()), bias_ptr,
      reinterpret_cast<_Float16*>(out.data_ptr()), static_cast<int>(M),
      static_cast<int>(N), static_cast<int>(K));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// ===========================================================================
// Phase 1 (#3): Fused W8A8 Shared Expert Prefill
//   1. w8a8_act_quant_per_token_k<true>: quantize x -> x_i8 + compute
//      row_gate[m] = sigmoid(dot(x[m], w_gate)) in the same register pass.
//   2. w1 GEMM (D7_I8 split-K for skinny N, or single-K D7/D6/D1).
//   3. se_{splitk_,}silu_mul_quant_i8_k: (reduce split-K +) silu(gate)*up +
//      optional chan_shift + per-token int8 quant -> act_i8/scale/base.
//   4. w2 GEMM with ROW_SCALE=true epilogue multiplying by row_gate[m].
// ===========================================================================
namespace vllm {
namespace gemm_w8a8_i8_rdna2 {

#if defined(__HIP__RDNA2_W8A8__) || !defined(__HIP_DEVICE_COMPILE__)

template <int STEPS>
__global__ void __launch_bounds__(256) se_silu_mul_quant_f16_k(
    const _Float16* __restrict__ gu, const float* __restrict__ chan_shift,
    int8_t* __restrict__ act_i8, float* __restrict__ act_scale,
    float* __restrict__ act_base, int M, int I, bool asym) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const _Float16* row = gu + (int64_t)m * (2 * I);
  int8_t* out_row = act_i8 + (int64_t)m * I;

  float local_lo = 1e30f;
  float local_hi = -1e30f;
  float reg_y[STEPS > 0 ? STEPS : 1];

  if constexpr (STEPS > 0) {
  #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
      const int c = tid + s * 256;
      if (c < I) {
        const float g = static_cast<float>(row[c]);
        const float u = static_cast<float>(row[c + I]);
        float y = (g * fast_sigmoid_f(g)) * u;
        if (chan_shift) y -= chan_shift[c];
        reg_y[s] = y;
        local_lo = fminf(local_lo, y);
        local_hi = fmaxf(local_hi, y);
      }
    }
  } else {
    for (int c = tid; c < I; c += 256) {
      const float g = static_cast<float>(row[c]);
      const float u = static_cast<float>(row[c + I]);
      float y = (g * fast_sigmoid_f(g)) * u;
      if (chan_shift) y -= chan_shift[c];
      local_lo = fminf(local_lo, y);
      local_hi = fmaxf(local_hi, y);
    }
  }

  const int lane = tid & 31;
  const int wave = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_lo = fminf(local_lo, __shfl_xor(local_lo, off, 32));
    local_hi = fmaxf(local_hi, __shfl_xor(local_hi, off, 32));
  }
  __shared__ float smin[8];
  __shared__ float smax[8];
  if (lane == 0) {
    smin[wave] = local_lo;
    smax[wave] = local_hi;
  }
  __syncthreads();

  float row_lo = (tid < 8) ? smin[tid] : 1e30f;
  float row_hi = (tid < 8) ? smax[tid] : -1e30f;
  if (wave == 0) {
  #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      row_lo = fminf(row_lo, __shfl_xor(row_lo, off, 32));
      row_hi = fmaxf(row_hi, __shfl_xor(row_hi, off, 32));
    }
    if (lane == 0) {
      smin[0] = row_lo;
      smax[0] = row_hi;
    }
  }
  __syncthreads();

  row_lo = smin[0];
  row_hi = smax[0];
  float scale, inv_scale, zoff, base;
  if (asym) {
    const float range = row_hi - row_lo;
    scale = (range > 0.0f) ? (range * (1.0f / 255.0f)) : 0.0f;
    inv_scale = (range > 0.0f) ? (255.0f / range) : 0.0f;
    zoff = -row_lo * inv_scale - 128.0f;
    base = scale * 128.0f + row_lo;
  } else {
    const float amax = fmaxf(row_hi, -row_lo);
    scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    zoff = 0.0f;
    base = 0.0f;
  }
  if (tid == 0) {
    act_scale[m] = scale;
    act_base[m] = base;
  }

  if constexpr (STEPS > 0) {
  #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
      const int c = tid + s * 256;
      if (c < I) {
        out_row[c] = static_cast<int8_t>(
            max(-128, min(127, __float2int_rn(reg_y[s] * inv_scale + zoff))));
      }
    }
  } else {
    for (int c = tid; c < I; c += 256) {
      const float g = static_cast<float>(row[c]);
      const float u = static_cast<float>(row[c + I]);
      float y = (g * fast_sigmoid_f(g)) * u;
      if (chan_shift) y -= chan_shift[c];
      out_row[c] = static_cast<int8_t>(
          max(-128, min(127, __float2int_rn(y * inv_scale + zoff))));
    }
  }
}

template <int STEPS>
__global__ void __launch_bounds__(256) se_splitk_silu_mul_quant_i8_k(
    const int32_t* __restrict__ part, const float* __restrict__ a_scale,
    const float* __restrict__ a_base, const int32_t* __restrict__ w1_colsum,
    const _Float16* __restrict__ w1_scale, const _Float16* __restrict__ w1_bias,
    const float* __restrict__ chan_shift, int8_t* __restrict__ act_i8,
    float* __restrict__ act_scale, float* __restrict__ act_base, int M, int I,
    int k_splits, bool asym) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int N2 = 2 * I;
  const int64_t stride_ks = (int64_t)M * N2;
  const int64_t row_off = (int64_t)m * N2;
  const float asc = a_scale[m];
  const float ab = a_base ? a_base[m] : 0.0f;
  int8_t* out_row = act_i8 + (int64_t)m * I;

  auto eval_col = [&](int c) -> float {
    int32_t g_acc = 0;
    int32_t u_acc = 0;
  #pragma unroll 4
    for (int ks = 0; ks < k_splits; ++ks) {
      const int32_t* pr = part + (int64_t)ks * stride_ks + row_off;
      g_acc += pr[c];
      u_acc += pr[c + I];
    }
    const float csg =
        w1_colsum ? static_cast<float>(w1_colsum[c]) : 0.0f;
    const float csu =
        w1_colsum ? static_cast<float>(w1_colsum[c + I]) : 0.0f;
    const float bg = w1_bias ? static_cast<float>(w1_bias[c]) : 0.0f;
    const float bu = w1_bias ? static_cast<float>(w1_bias[c + I]) : 0.0f;
    const float g =
        (static_cast<float>(g_acc) * asc + ab * csg) *
            static_cast<float>(w1_scale[c]) +
        bg;
    const float u =
        (static_cast<float>(u_acc) * asc + ab * csu) *
            static_cast<float>(w1_scale[c + I]) +
        bu;
    float y = (g * fast_sigmoid_f(g)) * u;
    if (chan_shift) y -= chan_shift[c];
    return y;
  };

  float local_lo = 1e30f;
  float local_hi = -1e30f;
  float reg_y[STEPS > 0 ? STEPS : 1];

  if constexpr (STEPS > 0) {
  #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
      const int c = tid + s * 256;
      if (c < I) {
        const float y = eval_col(c);
        reg_y[s] = y;
        local_lo = fminf(local_lo, y);
        local_hi = fmaxf(local_hi, y);
      }
    }
  } else {
    for (int c = tid; c < I; c += 256) {
      const float y = eval_col(c);
      local_lo = fminf(local_lo, y);
      local_hi = fmaxf(local_hi, y);
    }
  }

  const int lane = tid & 31;
  const int wave = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_lo = fminf(local_lo, __shfl_xor(local_lo, off, 32));
    local_hi = fmaxf(local_hi, __shfl_xor(local_hi, off, 32));
  }
  __shared__ float smin[8];
  __shared__ float smax[8];
  if (lane == 0) {
    smin[wave] = local_lo;
    smax[wave] = local_hi;
  }
  __syncthreads();

  float row_lo = (tid < 8) ? smin[tid] : 1e30f;
  float row_hi = (tid < 8) ? smax[tid] : -1e30f;
  if (wave == 0) {
  #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      row_lo = fminf(row_lo, __shfl_xor(row_lo, off, 32));
      row_hi = fmaxf(row_hi, __shfl_xor(row_hi, off, 32));
    }
    if (lane == 0) {
      smin[0] = row_lo;
      smax[0] = row_hi;
    }
  }
  __syncthreads();

  row_lo = smin[0];
  row_hi = smax[0];
  float scale, inv_scale, zoff, base;
  if (asym) {
    const float range = row_hi - row_lo;
    scale = (range > 0.0f) ? (range * (1.0f / 255.0f)) : 0.0f;
    inv_scale = (range > 0.0f) ? (255.0f / range) : 0.0f;
    zoff = -row_lo * inv_scale - 128.0f;
    base = scale * 128.0f + row_lo;
  } else {
    const float amax = fmaxf(row_hi, -row_lo);
    scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    zoff = 0.0f;
    base = 0.0f;
  }
  if (tid == 0) {
    act_scale[m] = scale;
    act_base[m] = base;
  }

  if constexpr (STEPS > 0) {
  #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
      const int c = tid + s * 256;
      if (c < I) {
        out_row[c] = static_cast<int8_t>(
            max(-128, min(127, __float2int_rn(reg_y[s] * inv_scale + zoff))));
      }
    }
  } else {
    for (int c = tid; c < I; c += 256) {
      const float y = eval_col(c);
      out_row[c] = static_cast<int8_t>(
          max(-128, min(127, __float2int_rn(y * inv_scale + zoff))));
    }
  }
}

#else

template <int STEPS>
__global__ void __launch_bounds__(256)
    se_silu_mul_quant_f16_k(const _Float16*, const float*, int8_t*, float*,
                            float*, int, int, bool) {}

template <int STEPS>
__global__ void __launch_bounds__(256)
    se_splitk_silu_mul_quant_i8_k(const int32_t*, const float*, const float*,
                                  const int32_t*, const _Float16*,
                                  const _Float16*, const float*, int8_t*,
                                  float*, float*, int, int, int, bool) {}

#endif

// ===========================================================================
// Phase 3 (#1): Fused GDN Gated RMSNorm + per-token int8 quantization.
// Replaces gated_rms_norm (fp16) + w8a8_act_quant_per_token_k in one pass
// while natively reading strided z [M, HV, V=128] without copying.
// ===========================================================================
#if defined(__HIP__RDNA2_W8A8__) || !defined(__HIP_DEVICE_COMPILE__)

template <int MAX_PASSES>
__global__ void __launch_bounds__(256) gdn_gated_rms_norm_quant_k(
    const _Float16* __restrict__ x, const _Float16* __restrict__ z,
    const _Float16* __restrict__ weight, const float* __restrict__ chan_shift,
    int8_t* __restrict__ y_i8, float* __restrict__ y_scale,
    float* __restrict__ y_base, int M, int HV, int64_t z_tok_stride, float eps,
    int act_is_sigmoid, bool asym, bool vec_z) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int nwarps = blockDim.x >> 5;
  const int num_subs = blockDim.x >> 4;  // 16-lane sub-warps (1 per head)
  const int sub = tid >> 4;
  const int lane16 = tid & 15;
  const int col = lane16 * 8;
  const int64_t dim = (int64_t)HV * 128;

  const _Float16* x_tok = x + (int64_t)m * dim;
  const _Float16* z_tok = z + (int64_t)m * z_tok_stride;
  int8_t* o_tok = y_i8 + (int64_t)m * dim;

  // Load 8 fp16 weights for this lane's columns (shared across all heads).
  const uint4 wraw = *reinterpret_cast<const uint4*>(weight + col);
  const __half2* wh = reinterpret_cast<const __half2*>(&wraw);
  float wf[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __half22float2(wh[j]);
    wf[2 * j + 0] = f.x;
    wf[2 * j + 1] = f.y;
  }

  float local_lo = 1e30f;
  float local_hi = -1e30f;
  float reg_y[MAX_PASSES > 0 ? MAX_PASSES : 1][8];

  auto compute_head = [&](int h, float out_y[8]) {
    float xv[8] = {};
    float ssq = 0.0f;
    const bool ok = (h < HV);
    if (ok) {
      const uint4 xraw = *reinterpret_cast<const uint4*>(x_tok + h * 128 + col);
      const __half2* xh = reinterpret_cast<const __half2*>(&xraw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(xh[j]);
        xv[2 * j + 0] = f.x;
        xv[2 * j + 1] = f.y;
        ssq += f.x * f.x + f.y * f.y;
      }
    }
    // 16-lane butterfly across the head (uniform across all 32 warp lanes).
    ssq += __shfl_xor(ssq, 1, 32);
    ssq += __shfl_xor(ssq, 2, 32);
    ssq += __shfl_xor(ssq, 4, 32);
    ssq += __shfl_xor(ssq, 8, 32);
    if (!ok) return;

    const float rstd = rsqrtf(ssq * (1.0f / 128.0f) + eps);
    float zv[8];
    if (vec_z) {
      const uint4 zraw = *reinterpret_cast<const uint4*>(z_tok + h * 128 + col);
      const __half2* zh = reinterpret_cast<const __half2*>(&zraw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(zh[j]);
        zv[2 * j + 0] = f.x;
        zv[2 * j + 1] = f.y;
      }
    } else {
      const _Float16* zp = z_tok + h * 128 + col;
#pragma unroll
      for (int j = 0; j < 8; ++j) zv[j] = static_cast<float>(zp[j]);
    }
    const int64_t ch_off = (int64_t)h * 128 + col;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float sig = 1.0f / (1.0f + expf(-zv[j]));
      const float gate = act_is_sigmoid ? sig : (zv[j] * sig);
      float y = xv[j] * rstd * wf[j] * gate;
      if (chan_shift) y -= chan_shift[ch_off + j];
      out_y[j] = y;
      local_lo = fminf(local_lo, y);
      local_hi = fmaxf(local_hi, y);
    }
  };

  if constexpr (MAX_PASSES > 0) {
#pragma unroll
    for (int p = 0; p < MAX_PASSES; ++p) {
      compute_head(sub + p * num_subs, reg_y[p]);
    }
  } else {
    const int passes = (HV + num_subs - 1) / num_subs;
    for (int p = 0; p < passes; ++p) {
      float tmp[8];
      compute_head(sub + p * num_subs, tmp);
    }
  }

  const int lane = tid & 31;
  const int wave = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_lo = fminf(local_lo, __shfl_xor(local_lo, off, 32));
    local_hi = fmaxf(local_hi, __shfl_xor(local_hi, off, 32));
  }
  __shared__ float smin[8];
  __shared__ float smax[8];
  if (lane == 0) {
    smin[wave] = local_lo;
    smax[wave] = local_hi;
  }
  __syncthreads();

  float row_lo = (tid < nwarps) ? smin[tid] : 1e30f;
  float row_hi = (tid < nwarps) ? smax[tid] : -1e30f;
  if (wave == 0) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      row_lo = fminf(row_lo, __shfl_xor(row_lo, off, 32));
      row_hi = fmaxf(row_hi, __shfl_xor(row_hi, off, 32));
    }
    if (lane == 0) {
      smin[0] = row_lo;
      smax[0] = row_hi;
    }
  }
  __syncthreads();

  row_lo = smin[0];
  row_hi = smax[0];
  float scale, inv_scale, zoff, base;
  if (asym) {
    const float range = row_hi - row_lo;
    scale = (range > 0.0f) ? (range * (1.0f / 255.0f)) : 0.0f;
    inv_scale = (range > 0.0f) ? (255.0f / range) : 0.0f;
    zoff = -row_lo * inv_scale - 128.0f;
    base = scale * 128.0f + row_lo;
  } else {
    const float amax = fmaxf(row_hi, -row_lo);
    scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    zoff = 0.0f;
    base = 0.0f;
  }
  if (tid == 0) {
    y_scale[m] = scale;
    y_base[m] = base;
  }

  auto store_quant8 = [&](int h, const float vals[8]) {
    uint32_t p0 = 0u, p1 = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t q = static_cast<uint8_t>(static_cast<int8_t>(
          max(-128, min(127, __float2int_rn(vals[j] * inv_scale + zoff)))));
      p0 |= q << (j * 8);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t q = static_cast<uint8_t>(static_cast<int8_t>(
          max(-128, min(127, __float2int_rn(vals[j + 4] * inv_scale + zoff)))));
      p1 |= q << (j * 8);
    }
    *reinterpret_cast<uint2*>(o_tok + h * 128 + col) = make_uint2(p0, p1);
  };

  if constexpr (MAX_PASSES > 0) {
#pragma unroll
    for (int p = 0; p < MAX_PASSES; ++p) {
      const int h = sub + p * num_subs;
      if (h < HV) store_quant8(h, reg_y[p]);
    }
  } else {
    const int passes = (HV + num_subs - 1) / num_subs;
    for (int p = 0; p < passes; ++p) {
      const int h = sub + p * num_subs;
      float tmp[8];
      compute_head(h, tmp);
      if (h < HV) store_quant8(h, tmp);
    }
  }
}

#else

template <int MAX_PASSES>
__global__ void __launch_bounds__(256)
    gdn_gated_rms_norm_quant_k(const _Float16*, const _Float16*,
                               const _Float16*, const float*, int8_t*, float*,
                               float*, int, int, int64_t, float, int, bool,
                               bool) {}

#endif

}  // namespace gemm_w8a8_i8_rdna2
}  // namespace vllm

at::Tensor se_prefill_w8a8_rdna2(
    const at::Tensor& x, const at::Tensor& w1_i8, const at::Tensor& s1,
    const std::optional<at::Tensor>& b1,
    const std::optional<at::Tensor>& w1_colsum,
    const std::optional<at::Tensor>& shift1, const at::Tensor& w2_i8,
    const at::Tensor& s2, const std::optional<at::Tensor>& b2,
    const std::optional<at::Tensor>& w2_colsum,
    const std::optional<at::Tensor>& shift2, const at::Tensor& w_gate,
    bool asym, const std::optional<at::Tensor>& x_i8_out,
    const std::optional<at::Tensor>& x_scale_out,
    const std::optional<at::Tensor>& x_base_out) {
  TORCH_CHECK(x.is_cuda() && w1_i8.is_cuda() && s1.is_cuda() &&
                  w2_i8.is_cuda() && s2.is_cuda() && w_gate.is_cuda(),
              "se_prefill_w8a8_rdna2: CUDA/HIP tensors required");
  TORCH_CHECK(x.dtype() == torch::kFloat16 && w1_i8.dtype() == torch::kInt8 &&
                  s1.dtype() == torch::kFloat16 &&
                  w2_i8.dtype() == torch::kInt8 &&
                  s2.dtype() == torch::kFloat16 &&
                  w_gate.dtype() == torch::kFloat16,
              "se_prefill_w8a8_rdna2: dtype mismatch");
  TORCH_CHECK(x.dim() == 2 && w1_i8.dim() == 2 && w2_i8.dim() == 2,
              "se_prefill_w8a8_rdna2: 2D tensors required");
  const int64_t M = x.size(0);
  const int64_t H = x.size(1);
  const int64_t N1 = w1_i8.size(0);
  const int64_t I = N1 / 2;
  const int64_t H_out = w2_i8.size(0);
  TORCH_CHECK(N1 == 2 * I && w1_i8.size(1) == H && s1.numel() == N1 &&
                  w2_i8.size(1) == I && s2.numel() == H_out &&
                  w_gate.numel() == H,
              "se_prefill_w8a8_rdna2: shape mismatch");
  TORCH_CHECK(H % 64 == 0 && I % 32 == 0,
              "se_prefill_w8a8_rdna2: require H%64==0 and I%32==0");

  const at::Tensor x_c = x.contiguous();
  const at::Tensor w1_c = w1_i8.contiguous();
  const at::Tensor s1_c = s1.contiguous();
  const at::Tensor w2_c = w2_i8.contiguous();
  const at::Tensor s2_c = s2.contiguous();
  const at::Tensor wg_c = w_gate.reshape({H}).contiguous();

  at::Tensor b1_c, b2_c, cs1_c, cs2_c, z1_c, z2_c;
  const _Float16* b1_ptr = nullptr;
  const _Float16* b2_ptr = nullptr;
  const int32_t* cs1_ptr = nullptr;
  const int32_t* cs2_ptr = nullptr;
  const float* z1_ptr = nullptr;
  const float* z2_ptr = nullptr;
  if (b1.has_value() && b1->defined()) {
    b1_c = b1->contiguous();
    b1_ptr = reinterpret_cast<const _Float16*>(b1_c.data_ptr());
  }
  if (b2.has_value() && b2->defined()) {
    b2_c = b2->contiguous();
    b2_ptr = reinterpret_cast<const _Float16*>(b2_c.data_ptr());
  }
  const bool asym1 = asym && w1_colsum.has_value() && w1_colsum->defined();
  const bool asym2 = asym && w2_colsum.has_value() && w2_colsum->defined();
  if (asym1) {
    cs1_c = w1_colsum->contiguous();
    cs1_ptr = cs1_c.data_ptr<int32_t>();
  }
  if (asym2) {
    cs2_c = w2_colsum->contiguous();
    cs2_ptr = cs2_c.data_ptr<int32_t>();
  }
  if (shift1.has_value() && shift1->defined()) {
    z1_c = shift1->contiguous();
    z1_ptr = z1_c.data_ptr<float>();
  }
  if (shift2.has_value() && shift2->defined()) {
    z2_c = shift2->contiguous();
    z2_ptr = z2_c.data_ptr<float>();
  }

  c10::cuda::CUDAGuard device_guard(x_c.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  at::Tensor out = at::empty({M, H_out}, x_c.options());
  if (M == 0 || H == 0 || I == 0 || H_out == 0) return out;

  using namespace vllm::gemm_w8a8_i8_rdna2;

  // Step 1: quantize x -> x_i8 AND compute row_gate = sigmoid(x . w_gate).
  // When caller supplies x_i8_out/x_scale_out/x_base_out, write directly into
  // them so the downstream MoE router reuses the quantized activation for free.
  const bool export_quant = x_i8_out.has_value() && x_i8_out->defined() &&
                            x_scale_out.has_value() &&
                            x_scale_out->defined() && x_base_out.has_value() &&
                            x_base_out->defined();
  torch::Tensor x_i8, x_meta, row_gate_buf;
  int8_t* x_i8_wptr;
  float* x_sc;
  float* x_base;
  float* row_gate;
  if (export_quant) {
    TORCH_CHECK(x_i8_out->is_contiguous() &&
                    x_i8_out->dtype() == torch::kInt8 &&
                    x_i8_out->numel() == M * H &&
                    x_scale_out->is_contiguous() &&
                    x_scale_out->dtype() == torch::kFloat32 &&
                    x_scale_out->numel() == M &&
                    x_base_out->is_contiguous() &&
                    x_base_out->dtype() == torch::kFloat32 &&
                    x_base_out->numel() == M,
                "se_prefill_w8a8_rdna2: invalid x_i8_out/x_scale_out/x_base_out");
    x_i8_wptr = x_i8_out->data_ptr<int8_t>();
    x_sc = x_scale_out->data_ptr<float>();
    x_base = x_base_out->data_ptr<float>();
    row_gate_buf = torch::empty(
        {M},
        torch::TensorOptions().dtype(torch::kFloat32).device(x_c.device()));
    row_gate = row_gate_buf.data_ptr<float>();
  } else {
    x_i8 = torch::empty(
        {M * H},
        torch::TensorOptions().dtype(torch::kInt8).device(x_c.device()));
    x_meta = torch::empty(
        {3 * M},
        torch::TensorOptions().dtype(torch::kFloat32).device(x_c.device()));
    x_i8_wptr = x_i8.data_ptr<int8_t>();
    x_sc = x_meta.data_ptr<float>();
    x_base = x_sc + M;
    row_gate = x_sc + 2 * M;
  }

  w8a8_act_quant_per_token_k<true>
      <<<dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
          reinterpret_cast<const _Float16*>(x_c.data_ptr()), x_i8_wptr, x_sc,
          x_base, z1_ptr, reinterpret_cast<const _Float16*>(wg_c.data_ptr()),
          row_gate, static_cast<int>(M), static_cast<int>(H), asym1);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Step 2 + 3: w1 GEMM + fused silu(gate)*up + int8 quant -> act_i8
  torch::Tensor act_i8 = torch::empty(
      {M * I}, torch::TensorOptions().dtype(torch::kInt8).device(x_c.device()));
  torch::Tensor act_meta = torch::empty(
      {2 * M},
      torch::TensorOptions().dtype(torch::kFloat32).device(x_c.device()));
  float* act_sc = act_meta.data_ptr<float>();
  float* act_base = act_sc + M;

  const int8_t* x_i8_ptr = x_i8_wptr;
  const int8_t* w1_ptr = w1_c.data_ptr<int8_t>();
  const _Float16* s1_ptr = reinterpret_cast<const _Float16*>(s1_c.data_ptr());
  const float* w1_abase = asym1 ? x_base : nullptr;

  // Decide split-K for skinny N1 (e.g. TP=4 N1=320, K=2560 -> D7_I8 64x64)
  int k_splits = 1;
  if (N1 <= 384 && H >= 1024) {
    const int64_t tiles = ((M + 63) / 64) * ((N1 + 63) / 64);
    if (tiles < 72) {
      const int max_ks = std::max<int>(1, static_cast<int>((H / 64) / 4));
      k_splits = std::min<int>(
          std::min<int>(8, max_ks),
          std::max<int>(1, static_cast<int>((72 + tiles - 1) / tiles)));
    }
  }

  if (k_splits > 1) {
    const int64_t ntm = (M + D7_I8::BM - 1) / D7_I8::BM;
    const int64_t ntn = (N1 + D7_I8::BN - 1) / D7_I8::BN;
    torch::Tensor part_buf = torch::empty(
        {(int64_t)k_splits * M * N1},
        torch::TensorOptions().dtype(torch::kInt32).device(x_c.device()));
    int32_t* part = part_buf.data_ptr<int32_t>();
    gemm_w8a8_i8_kernel<D7_I8, _Float16, true, false>
        <<<dim3(static_cast<unsigned>(ntm * ntn),
                static_cast<unsigned>(k_splits)),
           dim3(D7_I8::T), 0, stream>>>(
            reinterpret_cast<const char*>(x_i8_ptr),
            reinterpret_cast<const char*>(w1_ptr), x_sc, w1_abase, cs1_ptr,
            s1_ptr, b1_ptr, nullptr, nullptr, part, static_cast<int>(M),
            static_cast<int>(N1), static_cast<int>(H), static_cast<int>(N1), 0,
            k_splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (I <= 256) {
      se_splitk_silu_mul_quant_i8_k<1>
          <<<dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
              part, x_sc, w1_abase, cs1_ptr, s1_ptr, b1_ptr, z2_ptr,
              act_i8.data_ptr<int8_t>(), act_sc, act_base, static_cast<int>(M),
              static_cast<int>(I), k_splits, asym2);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else if (I <= 1024) {
      se_splitk_silu_mul_quant_i8_k<4>
          <<<dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
              part, x_sc, w1_abase, cs1_ptr, s1_ptr, b1_ptr, z2_ptr,
              act_i8.data_ptr<int8_t>(), act_sc, act_base, static_cast<int>(M),
              static_cast<int>(I), k_splits, asym2);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      se_splitk_silu_mul_quant_i8_k<0>
          <<<dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
              part, x_sc, w1_abase, cs1_ptr, s1_ptr, b1_ptr, z2_ptr,
              act_i8.data_ptr<int8_t>(), act_sc, act_base, static_cast<int>(M),
              static_cast<int>(I), k_splits, asym2);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  } else {
    torch::Tensor gu = at::empty({M, N1}, x_c.options());
    _Float16* gu_ptr = reinterpret_cast<_Float16*>(gu.data_ptr());
    if (N1 <= 640) {
      launch_i8<D7_I8, _Float16, false>(x_i8_ptr, w1_ptr, x_sc, w1_abase,
                                        cs1_ptr, s1_ptr, b1_ptr, gu_ptr, M, N1,
                                        H, N1, 0, stream);
    } else if (M <= 256) {
      launch_i8<D7_I8, _Float16, false>(x_i8_ptr, w1_ptr, x_sc, w1_abase,
                                        cs1_ptr, s1_ptr, b1_ptr, gu_ptr, M, N1,
                                        H, N1, 0, stream);
    } else {
      launch_i8<D1_I8, _Float16, false>(x_i8_ptr, w1_ptr, x_sc, w1_abase,
                                        cs1_ptr, s1_ptr, b1_ptr, gu_ptr, M, N1,
                                        H, N1, 0, stream);
    }
    if (I <= 256) {
      se_silu_mul_quant_f16_k<1>
          <<<dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
              gu_ptr, z2_ptr, act_i8.data_ptr<int8_t>(), act_sc, act_base,
              static_cast<int>(M), static_cast<int>(I), asym2);
    } else if (I <= 1024) {
      se_silu_mul_quant_f16_k<4>
          <<<dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
              gu_ptr, z2_ptr, act_i8.data_ptr<int8_t>(), act_sc, act_base,
              static_cast<int>(M), static_cast<int>(I), asym2);
    } else {
      se_silu_mul_quant_f16_k<0>
          <<<dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
              gu_ptr, z2_ptr, act_i8.data_ptr<int8_t>(), act_sc, act_base,
              static_cast<int>(M), static_cast<int>(I), asym2);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  // Step 4: w2 GEMM with fused row_gate epilogue
  const int8_t* act_ptr = act_i8.data_ptr<int8_t>();
  const int8_t* w2_ptr = w2_c.data_ptr<int8_t>();
  const _Float16* s2_ptr = reinterpret_cast<const _Float16*>(s2_c.data_ptr());
  const float* w2_abase = asym2 ? act_base : nullptr;
  _Float16* out_ptr = reinterpret_cast<_Float16*>(out.data_ptr());

  if (I % 64 != 0) {
    if (M >= 512) {
      launch_i8<D10_I8, _Float16, true>(act_ptr, w2_ptr, act_sc, w2_abase,
                                        cs2_ptr, s2_ptr, b2_ptr, out_ptr, M,
                                        H_out, I, H_out, 0, stream, 1, 0,
                                        x_c.device(), row_gate);
    } else {
      launch_i8<D9_I8, _Float16, true>(act_ptr, w2_ptr, act_sc, w2_abase,
                                       cs2_ptr, s2_ptr, b2_ptr, out_ptr, M,
                                       H_out, I, H_out, 0, stream, 1, 0,
                                       x_c.device(), row_gate);
    }
  } else if (M <= 256) {
    launch_i8<D6_I8, _Float16, true>(act_ptr, w2_ptr, act_sc, w2_abase, cs2_ptr,
                                     s2_ptr, b2_ptr, out_ptr, M, H_out, I,
                                     H_out, 0, stream, 1, 0, x_c.device(),
                                     row_gate);
  } else {
    launch_i8<D1_I8, _Float16, true>(act_ptr, w2_ptr, act_sc, w2_abase, cs2_ptr,
                                     s2_ptr, b2_ptr, out_ptr, M, H_out, I,
                                     H_out, 0, stream, 1, 0, x_c.device(),
                                     row_gate);
  }
  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> gdn_gated_rms_norm_quant_rdna2(
    const at::Tensor& x, const at::Tensor& z, const at::Tensor& weight,
    double eps, int64_t act_is_sigmoid, bool asym,
    const std::optional<at::Tensor>& shift) {
  TORCH_CHECK(x.is_cuda() && z.is_cuda() && weight.is_cuda(),
              "gdn_gated_rms_norm_quant_rdna2: CUDA/HIP tensors required");
  TORCH_CHECK(x.dtype() == torch::kFloat16 && z.dtype() == torch::kFloat16 &&
                  weight.dtype() == torch::kFloat16,
              "gdn_gated_rms_norm_quant_rdna2: fp16 tensors required");
  TORCH_CHECK(x.dim() == 3 && z.dim() == 3 && weight.dim() == 1,
              "gdn_gated_rms_norm_quant_rdna2: x/z must be 3D [M, HV, V], "
              "weight 1D [V]");
  const int64_t M = x.size(0);
  const int64_t HV = x.size(1);
  const int64_t V = x.size(2);
  TORCH_CHECK(V == 128 && z.size(0) == M && z.size(1) == HV && z.size(2) == V &&
                  weight.size(0) == V,
              "gdn_gated_rms_norm_quant_rdna2: require V==128 and matching "
              "shapes");
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && z.stride(2) == 1 &&
                  z.stride(1) == V,
              "gdn_gated_rms_norm_quant_rdna2: contiguous x/weight and "
              "heads-contiguous z required");

  const float* shift_ptr = nullptr;
  at::Tensor shift_c;
  if (shift.has_value() && shift->defined()) {
    TORCH_CHECK(shift->dtype() == torch::kFloat32 && shift->numel() == HV * V,
                "gdn_gated_rms_norm_quant_rdna2: shift must be fp32 [HV*V]");
    shift_c = shift->contiguous();
    shift_ptr = shift_c.data_ptr<float>();
  }

  c10::cuda::CUDAGuard device_guard(x.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  at::Tensor y_i8 =
      at::empty({M, HV * V}, x.options().dtype(torch::kInt8));
  at::Tensor y_scale =
      at::empty({M}, x.options().dtype(torch::kFloat32));
  at::Tensor y_base =
      at::empty({M}, x.options().dtype(torch::kFloat32));
  if (M == 0 || HV == 0) return {y_i8, y_scale, y_base};

  const int64_t z_tok_stride = z.stride(0);
  const bool vec_z =
      ((z_tok_stride & 7) == 0) && ((((uintptr_t)z.data_ptr()) & 15) == 0);

  using namespace vllm::gemm_w8a8_i8_rdna2;
  const _Float16* x_ptr = reinterpret_cast<const _Float16*>(x.data_ptr());
  const _Float16* z_ptr = reinterpret_cast<const _Float16*>(z.data_ptr());
  const _Float16* w_ptr = reinterpret_cast<const _Float16*>(weight.data_ptr());
  if (HV <= 16) {
    const unsigned nthr =
        static_cast<unsigned>(((HV * 16 + 31) / 32) * 32);
    gdn_gated_rms_norm_quant_k<1>
        <<<dim3(static_cast<unsigned>(M)), dim3(nthr), 0, stream>>>(
            x_ptr, z_ptr, w_ptr, shift_ptr, y_i8.data_ptr<int8_t>(),
            y_scale.data_ptr<float>(), y_base.data_ptr<float>(),
            static_cast<int>(M), static_cast<int>(HV), z_tok_stride,
            static_cast<float>(eps), static_cast<int>(act_is_sigmoid), asym,
            vec_z);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (HV <= 64) {
    gdn_gated_rms_norm_quant_k<4>
        <<<dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
            x_ptr, z_ptr, w_ptr, shift_ptr, y_i8.data_ptr<int8_t>(),
            y_scale.data_ptr<float>(), y_base.data_ptr<float>(),
            static_cast<int>(M), static_cast<int>(HV), z_tok_stride,
            static_cast<float>(eps), static_cast<int>(act_is_sigmoid), asym,
            vec_z);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    gdn_gated_rms_norm_quant_k<0>
        <<<dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
            x_ptr, z_ptr, w_ptr, shift_ptr, y_i8.data_ptr<int8_t>(),
            y_scale.data_ptr<float>(), y_base.data_ptr<float>(),
            static_cast<int>(M), static_cast<int>(HV), z_tok_stride,
            static_cast<float>(eps), static_cast<int>(act_is_sigmoid), asym,
            vec_z);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {y_i8, y_scale, y_base};
}

// ===========================================================================
// Phase 3 (#3c): Native HIP QSA output gate (x * sigmoid(gate)) + per-token
// INT8 quant for W8A8 o_proj prefill, and exact fp16 mul_sigmoid for decode /
// W8A8-excluded fallback (eliminates TorchInductor Triton pointwise kernel).
// ===========================================================================
namespace vllm {
namespace gemm_w8a8_i8_rdna2 {

#if defined(__HIP__RDNA2_W8A8__) || !defined(__HIP_DEVICE_COMPILE__)

template <int MAX_PASSES>
__global__ void __launch_bounds__(256)
    qsa_gate_mul_quant_k(const _Float16* __restrict__ x,
                         const _Float16* __restrict__ gate,
                         const float* __restrict__ chan_shift,
                         int8_t* __restrict__ y_i8, float* __restrict__ y_scale,
                         float* __restrict__ y_base, int M, int K, bool asym) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int nthr = blockDim.x;
  const int nwarps = nthr >> 5;
  const int nvec = K >> 3;  // 8 fp16 = 16 bytes
  const uint4* x_row = reinterpret_cast<const uint4*>(x + (int64_t)m * K);
  const uint4* g_row = reinterpret_cast<const uint4*>(gate + (int64_t)m * K);
  uint2* o_row = reinterpret_cast<uint2*>(y_i8 + (int64_t)m * K);

  float local_lo = 1e30f;
  float local_hi = -1e30f;
  float reg_y[MAX_PASSES > 0 ? MAX_PASSES : 1][8];

  auto compute_vec = [&](int v, float out_y[8]) {
    if (v >= nvec) return;
    const uint4 xraw = x_row[v];
    const uint4 graw = g_row[v];
    const __half2* xh = reinterpret_cast<const __half2*>(&xraw);
    const __half2* gh = reinterpret_cast<const __half2*>(&graw);
    const int c0 = v << 3;
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __half22float2(xh[j]);
      const float2 gf = __half22float2(gh[j]);
      float y0 = xf.x / (1.0f + expf(-gf.x));
      float y1 = xf.y / (1.0f + expf(-gf.y));
      if (chan_shift) {
        y0 -= chan_shift[c0 + 2 * j];
        y1 -= chan_shift[c0 + 2 * j + 1];
      }
      out_y[2 * j + 0] = y0;
      out_y[2 * j + 1] = y1;
      local_lo = fminf(local_lo, fminf(y0, y1));
      local_hi = fmaxf(local_hi, fmaxf(y0, y1));
    }
  };

  if constexpr (MAX_PASSES > 0) {
  #pragma unroll
    for (int p = 0; p < MAX_PASSES; ++p) {
      compute_vec(tid + p * nthr, reg_y[p]);
    }
  } else {
    for (int v = tid; v < nvec; v += nthr) {
      float tmp[8];
      compute_vec(v, tmp);
    }
  }

  const int lane = tid & 31;
  const int wave = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_lo = fminf(local_lo, __shfl_xor(local_lo, off, 32));
    local_hi = fmaxf(local_hi, __shfl_xor(local_hi, off, 32));
  }
  __shared__ float smin[8];
  __shared__ float smax[8];
  if (lane == 0) {
    smin[wave] = local_lo;
    smax[wave] = local_hi;
  }
  __syncthreads();

  float row_lo = (tid < nwarps) ? smin[tid] : 1e30f;
  float row_hi = (tid < nwarps) ? smax[tid] : -1e30f;
  if (wave == 0) {
  #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      row_lo = fminf(row_lo, __shfl_xor(row_lo, off, 32));
      row_hi = fmaxf(row_hi, __shfl_xor(row_hi, off, 32));
    }
    if (lane == 0) {
      smin[0] = row_lo;
      smax[0] = row_hi;
    }
  }
  __syncthreads();

  row_lo = smin[0];
  row_hi = smax[0];
  float scale, inv_scale, zoff, base;
  if (asym) {
    const float range = row_hi - row_lo;
    scale = (range > 0.0f) ? (range * (1.0f / 255.0f)) : 0.0f;
    inv_scale = (range > 0.0f) ? (255.0f / range) : 0.0f;
    zoff = -row_lo * inv_scale - 128.0f;
    base = scale * 128.0f + row_lo;
  } else {
    const float amax = fmaxf(row_hi, -row_lo);
    scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    zoff = 0.0f;
    base = 0.0f;
  }
  if (tid == 0) {
    y_scale[m] = scale;
    y_base[m] = base;
  }

  auto store_quant8 = [&](int v, const float vals[8]) {
    uint32_t p0 = 0u, p1 = 0u;
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t q = static_cast<uint8_t>(static_cast<int8_t>(
          max(-128, min(127, __float2int_rn(vals[j] * inv_scale + zoff)))));
      p0 |= q << (j * 8);
    }
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t q = static_cast<uint8_t>(static_cast<int8_t>(
          max(-128, min(127, __float2int_rn(vals[j + 4] * inv_scale + zoff)))));
      p1 |= q << (j * 8);
    }
    o_row[v] = make_uint2(p0, p1);
  };

  if constexpr (MAX_PASSES > 0) {
  #pragma unroll
    for (int p = 0; p < MAX_PASSES; ++p) {
      const int v = tid + p * nthr;
      if (v < nvec) store_quant8(v, reg_y[p]);
    }
  } else {
    for (int v = tid; v < nvec; v += nthr) {
      float tmp[8];
      compute_vec(v, tmp);
      store_quant8(v, tmp);
    }
  }
}

__global__ void __launch_bounds__(256)
    qsa_gate_mul_f16_k(const _Float16* __restrict__ x,
                       const _Float16* __restrict__ gate,
                       _Float16* __restrict__ out, int64_t total_vec) {
  const int64_t idx = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (idx >= total_vec) return;
  const uint4 xraw = reinterpret_cast<const uint4*>(x)[idx];
  const uint4 graw = reinterpret_cast<const uint4*>(gate)[idx];
  const __half2* xh = reinterpret_cast<const __half2*>(&xraw);
  const __half2* gh = reinterpret_cast<const __half2*>(&graw);
  uint4 oraw;
  __half2* oh = reinterpret_cast<__half2*>(&oraw);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 xf = __half22float2(xh[j]);
    const float2 gf = __half22float2(gh[j]);
    const float y0 = xf.x / (1.0f + expf(-gf.x));
    const float y1 = xf.y / (1.0f + expf(-gf.y));
    oh[j] = __floats2half2_rn(y0, y1);
  }
  reinterpret_cast<uint4*>(out)[idx] = oraw;
}

#else

template <int MAX_PASSES>
__global__ void __launch_bounds__(256)
    qsa_gate_mul_quant_k(const _Float16*, const _Float16*, const float*,
                         int8_t*, float*, float*, int, int, bool) {}

__global__ void __launch_bounds__(256)
    qsa_gate_mul_f16_k(const _Float16*, const _Float16*, _Float16*, int64_t) {}

#endif

}  // namespace gemm_w8a8_i8_rdna2
}  // namespace vllm

std::tuple<at::Tensor, at::Tensor, at::Tensor> qsa_gate_mul_quant_rdna2(
    const at::Tensor& x, const at::Tensor& gate, bool asym,
    const std::optional<at::Tensor>& shift) {
  TORCH_CHECK(x.is_cuda() && gate.is_cuda(),
              "qsa_gate_mul_quant_rdna2: CUDA/HIP tensors required");
  TORCH_CHECK(x.dtype() == torch::kFloat16 && gate.dtype() == torch::kFloat16,
              "qsa_gate_mul_quant_rdna2: fp16 tensors required");
  TORCH_CHECK(x.dim() == 2 && gate.dim() == 2 && x.sizes() == gate.sizes(),
              "qsa_gate_mul_quant_rdna2: matching 2D [M, K] tensors required");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(K % 8 == 0, "qsa_gate_mul_quant_rdna2: K must be divisible by 8");

  const at::Tensor x_c = x.contiguous();
  const at::Tensor g_c = gate.contiguous();
  TORCH_CHECK(
      (((uintptr_t)x_c.data_ptr() | (uintptr_t)g_c.data_ptr()) & 15) == 0,
      "qsa_gate_mul_quant_rdna2: 16-byte aligned inputs required");

  const float* shift_ptr = nullptr;
  at::Tensor shift_c;
  if (shift.has_value() && shift->defined()) {
    TORCH_CHECK(shift->dtype() == torch::kFloat32 && shift->numel() == K,
                "qsa_gate_mul_quant_rdna2: shift must be fp32 [K]");
    shift_c = shift->contiguous();
    shift_ptr = shift_c.data_ptr<float>();
  }

  c10::cuda::CUDAGuard device_guard(x_c.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  at::Tensor y_i8 = at::empty({M, K}, x_c.options().dtype(torch::kInt8));
  at::Tensor y_scale = at::empty({M}, x_c.options().dtype(torch::kFloat32));
  at::Tensor y_base = at::empty({M}, x_c.options().dtype(torch::kFloat32));
  if (M == 0 || K == 0) return {y_i8, y_scale, y_base};

  using namespace vllm::gemm_w8a8_i8_rdna2;
  const _Float16* x_ptr = reinterpret_cast<const _Float16*>(x_c.data_ptr());
  const _Float16* g_ptr = reinterpret_cast<const _Float16*>(g_c.data_ptr());
  const int64_t nvec = K >> 3;
  if (nvec <= 128) {
    qsa_gate_mul_quant_k<1>
        <<<dim3(static_cast<unsigned>(M)), dim3(128), 0, stream>>>(
            x_ptr, g_ptr, shift_ptr, y_i8.data_ptr<int8_t>(),
            y_scale.data_ptr<float>(), y_base.data_ptr<float>(),
            static_cast<int>(M), static_cast<int>(K), asym);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (nvec <= 256) {
    qsa_gate_mul_quant_k<1>
        <<<dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
            x_ptr, g_ptr, shift_ptr, y_i8.data_ptr<int8_t>(),
            y_scale.data_ptr<float>(), y_base.data_ptr<float>(),
            static_cast<int>(M), static_cast<int>(K), asym);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (nvec <= 512) {
    qsa_gate_mul_quant_k<2>
        <<<dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
            x_ptr, g_ptr, shift_ptr, y_i8.data_ptr<int8_t>(),
            y_scale.data_ptr<float>(), y_base.data_ptr<float>(),
            static_cast<int>(M), static_cast<int>(K), asym);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    qsa_gate_mul_quant_k<0>
        <<<dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
            x_ptr, g_ptr, shift_ptr, y_i8.data_ptr<int8_t>(),
            y_scale.data_ptr<float>(), y_base.data_ptr<float>(),
            static_cast<int>(M), static_cast<int>(K), asym);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {y_i8, y_scale, y_base};
}

at::Tensor qsa_gate_mul_f16_rdna2(const at::Tensor& x, const at::Tensor& gate) {
  TORCH_CHECK(x.is_cuda() && gate.is_cuda(),
              "qsa_gate_mul_f16_rdna2: CUDA/HIP tensors required");
  TORCH_CHECK(x.dtype() == torch::kFloat16 && gate.dtype() == torch::kFloat16,
              "qsa_gate_mul_f16_rdna2: fp16 tensors required");
  TORCH_CHECK(x.dim() == 2 && gate.dim() == 2 && x.sizes() == gate.sizes(),
              "qsa_gate_mul_f16_rdna2: matching 2D [M, K] tensors required");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(K % 8 == 0, "qsa_gate_mul_f16_rdna2: K must be divisible by 8");

  const at::Tensor x_c = x.contiguous();
  const at::Tensor g_c = gate.contiguous();
  TORCH_CHECK(
      (((uintptr_t)x_c.data_ptr() | (uintptr_t)g_c.data_ptr()) & 15) == 0,
      "qsa_gate_mul_f16_rdna2: 16-byte aligned inputs required");

  c10::cuda::CUDAGuard device_guard(x_c.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  at::Tensor out = at::empty({M, K}, x_c.options());
  const int64_t total_vec = (M * K) >> 3;
  if (total_vec == 0) return out;
  const dim3 grid(static_cast<unsigned>((total_vec + 255) / 256));
  vllm::gemm_w8a8_i8_rdna2::qsa_gate_mul_f16_k<<<grid, dim3(256), 0, stream>>>(
      reinterpret_cast<const _Float16*>(x_c.data_ptr()),
      reinterpret_cast<const _Float16*>(g_c.data_ptr()),
      reinterpret_cast<_Float16*>(out.data_ptr()), total_vec);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

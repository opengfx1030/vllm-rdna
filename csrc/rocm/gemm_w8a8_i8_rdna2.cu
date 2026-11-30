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
using D8_I8 = DesignI8<64, 128, 32, 8, 8, 0, 1>;    // 128 thr, 12 KiB LDS (K%32==0)

#if defined(__HIP__RDNA2_W8A8__) || !defined(__HIP_DEVICE_COMPILE__)

using u32x4 = unsigned int __attribute__((ext_vector_type(4)));
using u32x2 = unsigned int __attribute__((ext_vector_type(2)));

__device__ __forceinline__ int32_t sdot4u(uint32_t a, uint32_t b, int32_t c) {
  return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), c,
                                /*clamp=*/false);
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
__global__ void __launch_bounds__(256) w8a8_act_quant_per_token_k(
    const _Float16* __restrict__ x, int8_t* __restrict__ a_i8,
    float* __restrict__ a_scale, float* __restrict__ a_base,
    const float* __restrict__ chan_shift, int M, int K, bool asym) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int nvec = K >> 3;  // 8 fp16 = 16 bytes per vector
  const uint4* x_row = reinterpret_cast<const uint4*>(x + (int64_t)m * K);
  uint2* out_row = reinterpret_cast<uint2*>(a_i8 + (int64_t)m * K);

  float local_lo = 1e30f;
  float local_hi = -1e30f;
  // The calibrated per-channel mean is removed before the row range is taken,
  // so the int8 grid is centred on the real values instead of on the outliers.
  auto scan = [&](const uint4& v, int kc) {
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
        scan(reg_v[s], idx << 3);
      }
    }
  } else {
    for (int i = tid; i < nvec; i += 256) {
      uint4 v = x_row[i];
      scan(v, i << 3);
    }
  }

  // Wave32 reduction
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
template <class P, bool SPLITK = false>
__global__ void __launch_bounds__(P::T, P::MIN_WGP)
    gemm_w8a8_i8_kernel(const char* __restrict__ A, const char* __restrict__ W,
                        const float* __restrict__ a_scale,
                        const float* __restrict__ a_base,
                        const int32_t* __restrict__ w_colsum,
                        const _Float16* __restrict__ w_scale,
                        const _Float16* __restrict__ bias,
                        _Float16* __restrict__ Cout,
                        int32_t* __restrict__ part_out, int M, int N, int K,
                        int k_splits) {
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
  float asc[TM], ab[TM], wsc[TN], bi[TN], cs[TN];
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = m0 + ty + TY * i;
    asc[i] = (row < M) ? a_scale[row] : 0.0f;
    ab[i] = (row < M && a_base) ? a_base[row] : 0.0f;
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
    _Float16* out_r = Cout + (int64_t)row * N;
  #pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = n0 + tx + TX * j;
      if (col < N) {
        float val = static_cast<float>(acc[i][j]) * asc[i] + ab[i] * cs[j];
        val = val * wsc[j] + bi[j];
        out_r[col] = static_cast<_Float16>(val);
      }
    }
  }
}

__global__ void __launch_bounds__(256) gemm_w8a8_i8_splitk_reduce_k(
    const int32_t* __restrict__ part, const float* __restrict__ a_scale,
    const float* __restrict__ a_base, const int32_t* __restrict__ w_colsum,
    const _Float16* __restrict__ w_scale, const _Float16* __restrict__ bias,
    _Float16* __restrict__ Cout, int M, int N, int k_splits) {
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
  Cout[idx] = static_cast<_Float16>(val);
}

#else  // non-RDNA2 device pass: signature parity, empty body.

__global__ void __launch_bounds__(256)
    w8a8_act_quant_per_token_k(const _Float16*, int8_t*, float*, float*,
                               const float*, int, int, bool) {}

template <class P, bool SPLITK = false>
__global__ void __launch_bounds__(P::T, P::MIN_WGP)
    gemm_w8a8_i8_kernel(const char*, const char*, const float*, const float*,
                        const int32_t*, const _Float16*, const _Float16*,
                        _Float16*, int32_t*, int, int, int, int) {}

__global__ void __launch_bounds__(256)
    gemm_w8a8_i8_splitk_reduce_k(const int32_t*, const float*, const float*,
                                 const int32_t*, const _Float16*,
                                 const _Float16*, _Float16*, int, int, int) {}

#endif  // __HIP__RDNA2_W8A8__ || !__HIP_DEVICE_COMPILE__

namespace {

struct Scratch {
  torch::Tensor a_i8;
  torch::Tensor a_scale;
  torch::Tensor splitk_part;
  int64_t cap_elems = 0;
  int64_t cap_rows = 0;
  int64_t cap_part = 0;
};

std::mutex g_scratch_mu;
std::map<int, Scratch> g_scratch;

void get_scratch(int dev, int64_t M, int64_t K, torch::Tensor& a_i8,
                 torch::Tensor& a_scale, const torch::Device& device) {
  std::lock_guard<std::mutex> lk(g_scratch_mu);
  Scratch& s = g_scratch[dev];
  const int64_t need_elems = M * K;
  if (s.cap_elems < need_elems) {
    s.a_i8 =
        torch::empty({need_elems},
                     torch::TensorOptions().dtype(torch::kInt8).device(device));
    s.cap_elems = need_elems;
  }
  if (s.cap_rows < M) {
    s.a_scale = torch::empty(
        {2 * M}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    s.cap_rows = M;
  }
  a_i8 = s.a_i8;
  a_scale = s.a_scale;
}

int32_t* get_splitk_part(int dev, int64_t elems, const torch::Device& device) {
  std::lock_guard<std::mutex> lk(g_scratch_mu);
  Scratch& s = g_scratch[dev];
  if (s.cap_part < elems) {
    s.splitk_part = torch::empty(
        {elems}, torch::TensorOptions().dtype(torch::kInt32).device(device));
    s.cap_part = elems;
  }
  return s.splitk_part.data_ptr<int32_t>();
}

template <class P>
void launch_i8(const int8_t* A, const int8_t* W, const float* a_scale,
               const float* a_base, const int32_t* w_colsum,
               const _Float16* w_scale, const _Float16* bias, _Float16* C,
               int64_t M, int64_t N, int64_t K, hipStream_t stream,
               int k_splits = 1, int dev = 0,
               const torch::Device& device = torch::kCUDA) {
  const int64_t ntm = (M + P::BM - 1) / P::BM;
  const int64_t ntn = (N + P::BN - 1) / P::BN;
  if (k_splits > 1) {
    int32_t* part = get_splitk_part(dev, (int64_t)k_splits * M * N, device);
    gemm_w8a8_i8_kernel<P, true>
        <<<dim3(static_cast<unsigned>(ntm * ntn),
                static_cast<unsigned>(k_splits)),
           dim3(P::T), 0, stream>>>(
            reinterpret_cast<const char*>(A), reinterpret_cast<const char*>(W),
            a_scale, a_base, w_colsum, w_scale, bias, C, part,
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
            k_splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int64_t total = M * N;
    gemm_w8a8_i8_splitk_reduce_k<<<dim3(static_cast<unsigned>((total + 255) /
                                                              256)),
                                   dim3(256), 0, stream>>>(
        part, a_scale, a_base, w_colsum, w_scale, bias, C, static_cast<int>(M),
        static_cast<int>(N), k_splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  gemm_w8a8_i8_kernel<P, false>
      <<<dim3(static_cast<unsigned>(ntm * ntn)), dim3(P::T), 0, stream>>>(
          reinterpret_cast<const char*>(A), reinterpret_cast<const char*>(W),
          a_scale, a_base, w_colsum, w_scale, bias, C, nullptr,
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), 1);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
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
  vllm::gemm_w8a8_i8_rdna2::w8a8_act_quant_per_token_k<<<
      dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
      reinterpret_cast<const _Float16*>(x_c.data_ptr()),
      a_i8.data_ptr<int8_t>(), asc_ptr, abase_ptr, shift_ptr,
      static_cast<int>(M), static_cast<int>(K), asym);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  int pick = static_cast<int>(design);
  if (K % 64 != 0) {
    pick = 4;  // D8_I8 (BK=32 for K % 32 == 0, e.g., shared_expert down K=160)
  } else if (pick < 0) {
    if (N <= 384 && M >= 512 && K >= 4096)
      pick = 6;  // D7_I8 split-K=3 (576 WGs = 8.0 WGs/CU exact for hc_down)
    else if (N <= 640 && M >= 512)
      pick = 3;  // D7_I8 (64x64x64, 64 thr, better wave fit for N<=640)
    else if (M <= 256 || N <= 384)
      pick = 2;  // D6_I8 (64x128x64)
    else
      pick = 0;  // D1_I8 (128x128x64, 32 KiB LDS, 4 blocks/WGP)
  }

  const int8_t* a_ptr = a_i8.data_ptr<int8_t>();
  const int8_t* w_ptr = w_c.data_ptr<int8_t>();
  const _Float16* wsc_ptr = reinterpret_cast<const _Float16*>(s_c.data_ptr());
  const float* gemm_abase = asym ? abase_ptr : nullptr;
  _Float16* out_ptr = reinterpret_cast<_Float16*>(out.data_ptr());

  if (pick == 1) {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D4_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream);
  } else if (pick == 2) {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D6_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream);
  } else if (pick == 3) {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D7_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream);
  } else if (pick == 4) {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D8_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream);
  } else if (pick == 5) {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D7_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream, 2, x_c.device().index(), x_c.device());
  } else if (pick == 6) {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D7_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream, 3, x_c.device().index(), x_c.device());
  } else if (pick == 7) {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D7_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream, 4, x_c.device().index(), x_c.device());
  } else {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D1_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream);
  }
  return out;
}

// Pre-quantized entry point (used by W5-B hc_combine_norm_quant_rdna2): skips
// w8a8_act_quant_per_token_k and runs the exact same INT8 sdot4 GEMM dispatch.
at::Tensor gemm_w8a8_i8_prequant_rdna2(
    const at::Tensor& a_i8, const at::Tensor& a_scale, const at::Tensor& a_base,
    const at::Tensor& w_i8, const at::Tensor& w_scale,
    const std::optional<at::Tensor>& bias, int64_t design,
    const std::optional<at::Tensor>& w_colsum, bool asym) {
  TORCH_CHECK(a_i8.is_cuda() && w_i8.is_cuda() && w_scale.is_cuda(),
              "gemm_w8a8_i8_prequant_rdna2: CUDA tensors required");
  TORCH_CHECK(a_i8.dtype() == torch::kInt8 && w_i8.dtype() == torch::kInt8 &&
                  w_scale.dtype() == torch::kFloat16,
              "gemm_w8a8_i8_prequant_rdna2: dtype mismatch");
  TORCH_CHECK(a_i8.dim() == 2 && w_i8.dim() == 2 && w_scale.dim() == 1,
              "gemm_w8a8_i8_prequant_rdna2: rank mismatch");
  const int64_t M = a_i8.size(0);
  const int64_t K = a_i8.size(1);
  const int64_t N = w_i8.size(0);
  TORCH_CHECK(w_i8.size(1) == K && w_scale.size(0) == N,
              "gemm_w8a8_i8_prequant_rdna2: shape mismatch");
  TORCH_CHECK(K % 32 == 0, "gemm_w8a8_i8_prequant_rdna2: K must be % 32");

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

  int pick = static_cast<int>(design);
  if (K % 64 != 0) {
    pick = 4;
  } else if (pick < 0) {
    if (N <= 384 && M >= 512 && K >= 4096)
      pick = 6;
    else if (N <= 640 && M >= 512)
      pick = 3;
    else if (M <= 256 || N <= 384)
      pick = 2;
    else
      pick = 0;
  }

  const int8_t* a_ptr = a_c.data_ptr<int8_t>();
  const float* asc_ptr = asc_c.data_ptr<float>();
  const float* gemm_abase = asym ? ab_c.data_ptr<float>() : nullptr;
  const int8_t* w_ptr = w_c.data_ptr<int8_t>();
  const _Float16* wsc_ptr = reinterpret_cast<const _Float16*>(s_c.data_ptr());
  _Float16* out_ptr = reinterpret_cast<_Float16*>(out.data_ptr());

  if (pick == 1) {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D4_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream);
  } else if (pick == 2) {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D6_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream);
  } else if (pick == 3) {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D7_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream);
  } else if (pick == 4) {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D8_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream);
  } else if (pick == 5) {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D7_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream, 2, a_c.device().index(), a_c.device());
  } else if (pick == 6) {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D7_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream, 3, a_c.device().index(), a_c.device());
  } else if (pick == 7) {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D7_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream, 4, a_c.device().index(), a_c.device());
  } else {
    vllm::gemm_w8a8_i8_rdna2::launch_i8<vllm::gemm_w8a8_i8_rdna2::D1_I8>(
        a_ptr, w_ptr, asc_ptr, gemm_abase, cs_ptr, wsc_ptr, bias_ptr, out_ptr,
        M, N, K, stream);
  }
  return out;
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
// rot_mode: 0=none, 1=plain H64, 2=sign-flipped D*H64 + cross-block Householder.
template <int NTHR>
__global__ void __launch_bounds__(NTHR) hc_silu_quant_k(
    const _Float16* __restrict__ dai, int ld_dai, int8_t* __restrict__ lora_i8,
    float* __restrict__ lora_scale, float* __restrict__ lora_base,
    const float* __restrict__ chan_shift, _Float16* __restrict__ inj_out,
    int inj_cols, int M, int R, bool asym, int rot_mode) {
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
// TY=16, TM=8 -> BM=128; TX=16, HH=2 -> BH=32, BN=128; double-buffered kKT=32
// (8 dwords/slab, 16.8 KiB LDS, A_LD=1, B_LD=1, 1 barrier/slab).
// waves_per_eu(4, 8) + unroll 1 on kp keeps VGPRs <= 128 (2 WGs/CU vs 216).
__global__ void __launch_bounds__(256)
    __attribute__((amdgpu_waves_per_eu(4, 8))) hc_up_mix_prefill_i8_k(
    const int8_t* __restrict__ lora_i8, const float* __restrict__ lora_scale,
    const float* __restrict__ lora_base, const int8_t* __restrict__ w_up_i8,
    const int32_t* __restrict__ w_colsum,
    const _Float16* __restrict__ w_up_scale, const float* __restrict__ bias,
    const half* __restrict__ xn, half* __restrict__ out, int M, int H, int R) {
  constexpr int kHC = 4;
  constexpr int TY = 16, TM = 8, HH = 2;
  constexpr int BM = TY * TM;   // 128
  constexpr int BH = 16 * HH;   // 32
  constexpr int BN = kHC * BH;  // 128
  constexpr int kKT = 32;       // 32 int8 elements per slab
  constexpr int kKP = kKT / 4;  // 8 dwords per slab
  constexpr int SA = BM + 4;    // 132 dwords (conflict-free b128)
  constexpr int SB = BN + 2;    // 130 dwords (conflict-free)

  __shared__ uint32_t As[2][kKP][SA];
  __shared__ uint32_t Bs[2][kKP][SB];

  const int t = threadIdx.x;
  const int tx = t & 15, ty = t >> 4;
  const int h0 = blockIdx.x * BH;
  const int m0 = blockIdx.y * BM;
  const int HCH = kHC * H;

  const int a_m = t >> 1;  // 0..127
  const int a_j = t & 1;   // 0..1 (16 bytes each -> 32 bytes/row)
  const bool a_ok = (m0 + a_m) < M;
  const int8_t* a_src = lora_i8 + (size_t)(a_ok ? (m0 + a_m) : 0) * R + a_j * 16;

  const int b_n = t >> 1;  // 0..127
  const int b_j = t & 1;   // 0..1
  const int b_c = b_n / BH, b_hh = b_n % BH;
  const int8_t* b_src = w_up_i8 + (size_t)(b_c * H + h0 + b_hh) * R + b_j * 16;

  uint4 ra, rb;
  auto fetch = [&](int k0) {
    ra = a_ok ? *reinterpret_cast<const uint4*>(a_src + k0)
              : make_uint4(0, 0, 0, 0);
    rb = *reinterpret_cast<const uint4*>(b_src + k0);
  };

  auto stage = [&](int buf) {
    const uint32_t* av = reinterpret_cast<const uint32_t*>(&ra);
    const uint32_t* bv = reinterpret_cast<const uint32_t*>(&rb);
  #pragma unroll
    for (int q = 0; q < 4; ++q) {
      As[buf][a_j * 4 + q][a_m] = av[q];
      Bs[buf][b_j * 4 + q][b_n] = bv[q];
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

  // Epilogue: dequant -> sigmoid -> gated mean over 4 HC streams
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

#else  // non-RDNA2 device pass: signature parity, empty body.

template <int NTHR>
__global__ void __launch_bounds__(NTHR)
    hc_silu_quant_k(const _Float16*, int, int8_t*, float*, float*, const float*,
                    _Float16*, int, int, int, bool, int) {}

__global__ void __launch_bounds__(256)
    hc_up_mix_prefill_i8_k(const int8_t*, const float*, const float*,
                           const int8_t*, const int32_t*, const _Float16*,
                           const float*, const half*, half*, int, int, int) {}

#endif  // __HIP__RDNA2_W8A8__ || !__HIP_DEVICE_COMPILE__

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
  const dim3 grid(static_cast<unsigned>(H / 32),
                  static_cast<unsigned>((M + 127) / 128));
  hc_up_mix_prefill_i8_k<<<grid, dim3(256), 0, stream>>>(
      lora_i8.data_ptr<int8_t>(), lsc_ptr, mix_lbase,
      w_up_i8.data_ptr<int8_t>(), cs_ptr,
      reinterpret_cast<const _Float16*>(w_up_scale.data_ptr()), bias_ptr,
      reinterpret_cast<const half*>(xn.data_ptr()),
      reinterpret_cast<half*>(out.data_ptr()), static_cast<int>(M),
      static_cast<int>(H), static_cast<int>(R));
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
__global__ void __launch_bounds__(256) se_gate_mul_f16_k(
    const _Float16* __restrict__ x, const _Float16* __restrict__ w_gate,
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
__global__ void __launch_bounds__(256) gemm_skinny_n_f16_k(
    const _Float16* __restrict__ X, const _Float16* __restrict__ W,
    const _Float16* __restrict__ bias, _Float16* __restrict__ C, int M, int N,
    int K) {
  constexpr int BM = 16;
  constexpr int BN = 32;
  constexpr int BK = 64;
  constexpr int W_STRIDE = BK + 2;  // 66 halves -> conflict-free half2 across 32 lanes

  __shared__ __attribute__((aligned(16))) _Float16 sX[2][BM][BK];
  __shared__ __attribute__((aligned(16))) _Float16 sW[2][BN][W_STRIDE];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;  // 0..7 -> owns rows 2*wave, 2*wave+1
  const int m0 = blockIdx.x * BM;

  // Global load indices: 256 threads load 32x8=256 uint4 for W, first 128 load 16x8=128 uint4 for X.
  const int w_row = tid >> 3;         // 0..31
  const int w_vec = tid & 7;          // 0..7 (each uint4 = 8 fp16)
  const int x_row = tid >> 3;         // 0..15 for tid < 128
  const int x_vec = tid & 7;          // 0..7
  const bool w_ok = (w_row < N);
  const bool x_ok = (tid < 128) && (m0 + x_row < M);

  const uint4* w_base =
      reinterpret_cast<const uint4*>(W + (int64_t)(w_ok ? w_row : 0) * K) +
      w_vec;
  const uint4* x_base =
      reinterpret_cast<const uint4*>(X + (int64_t)(x_ok ? (m0 + x_row) : 0) * K) +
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
    uint32_t* dst =
        reinterpret_cast<uint32_t*>(&sW[buf][w_row][w_vec * 8]);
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
  vllm::gemm_w8a8_i8_rdna2::se_gate_mul_f16_k<<<
      dim3(static_cast<unsigned>(M)), dim3(256), 0, stream>>>(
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

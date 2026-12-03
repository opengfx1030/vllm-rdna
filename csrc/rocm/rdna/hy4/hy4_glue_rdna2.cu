// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Small RDNA2 (gfx1030) elementwise, metadata & FP32 linear HIP kernels for
// HYV4 Flash:
//   - sigmoid_gate_mul_rdna2: out = x * sigmoid(gate) (replaces Triton kernel)
//   - gather_lookback_rdna2:  populates per-request lookback token history for
//                             Engram hashing (replaces _gather_lookback_kernel)
//   - hy4_linear_f32_rdna2:   batch- and row-shift-invariant FP32 GEMM
//                             (0-ULP sequential K-order FMA, no split-K)

#include <torch/all.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include "../common/convert.cuh"

#if defined(__HIPCC__) && defined(__gfx1030__)
  #define __HIP__RDNA2__
#endif

namespace vllm {
namespace rdna {
namespace hy4 {

__device__ __forceinline__ float sigmoidf(float v) {
  return 1.0f / (1.0f + expf(-v));
}

#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)

template <typename T>
__global__ void sigmoid_gate_mul_scalar_kernel(const T* __restrict__ x,
                                               const T* __restrict__ gate,
                                               T* __restrict__ out,
                                               int64_t numel) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const uint16_t xb = reinterpret_cast<const uint16_t*>(x)[idx];
  const uint16_t gb = reinterpret_cast<const uint16_t*>(gate)[idx];
  const float xv = T::to_float(xb);
  const float gv = T::to_float(gb);
  reinterpret_cast<uint16_t*>(out)[idx] = T::from_float(xv * sigmoidf(gv));
}

template <typename T>
__global__ void sigmoid_gate_mul_vec8_kernel(const uint4* __restrict__ x,
                                             const uint4* __restrict__ gate,
                                             uint4* __restrict__ out,
                                             int64_t n_vec8) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec8) return;
  const uint4 xv = x[idx];
  const uint4 gv = gate[idx];
  uint4 ov;
  uint16_t* xo = reinterpret_cast<uint16_t*>(&ov);
  const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
  const uint16_t* gp = reinterpret_cast<const uint16_t*>(&gv);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    xo[i] = T::from_float(T::to_float(xp[i]) * sigmoidf(T::to_float(gp[i])));
  }
  out[idx] = ov;
}

__global__ void gather_lookback_kernel(
    int32_t* __restrict__ lookback,             // [max_reqs, depth]
    const int32_t* __restrict__ idx_mapping,    // [num_reqs]
    const int32_t* __restrict__ query_start,    // [num_reqs + 1]
    const int32_t* __restrict__ positions,      // [total_tokens]
    const int32_t* __restrict__ all_token_ids,  // [max_req_states, stride]
    int64_t all_token_ids_stride, int32_t num_reqs, int32_t depth,
    int32_t lookback_stride) {
  const int batch_idx = blockIdx.x;
  const int col = threadIdx.x;
  if (col >= depth) return;

  int32_t token_id = -1;
  if (batch_idx < num_reqs) {
    const int32_t begin = query_start[batch_idx];
    const int32_t end = query_start[batch_idx + 1];
    if (end > begin) {
      const int32_t num_computed = positions[begin];
      const int32_t pos = num_computed - 1 - col;
      if (pos >= 0) {
        const int64_t req_state_idx =
            static_cast<int64_t>(idx_mapping[batch_idx]);
        token_id = all_token_ids[req_state_idx * all_token_ids_stride + pos];
      }
    }
  }
  lookback[static_cast<int64_t>(batch_idx) * lookback_stride + col] = token_id;
}

struct Fp16In {
  using ElemT = uint16_t;
  static constexpr uintptr_t kVecAlignMask = 7u;
  static __device__ __forceinline__ float load(const ElemT* p, int64_t idx) {
    return vllm::rdna::Fp16::to_float(p[idx]);
  }
  static __device__ __forceinline__ void load4(const ElemT* p, int64_t idx,
                                               float (&dst)[4]) {
    const uint2 v = *reinterpret_cast<const uint2*>(p + idx);
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&v);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      dst[i] = vllm::rdna::Fp16::to_float(h[i]);
    }
  }
};

struct Bf16In {
  using ElemT = uint16_t;
  static constexpr uintptr_t kVecAlignMask = 7u;
  static __device__ __forceinline__ float load(const ElemT* p, int64_t idx) {
    return vllm::rdna::Bf16::to_float(p[idx]);
  }
  static __device__ __forceinline__ void load4(const ElemT* p, int64_t idx,
                                               float (&dst)[4]) {
    const uint2 v = *reinterpret_cast<const uint2*>(p + idx);
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&v);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      dst[i] = vllm::rdna::Bf16::to_float(h[i]);
    }
  }
};

struct Fp32In {
  using ElemT = float;
  static constexpr uintptr_t kVecAlignMask = 15u;
  static __device__ __forceinline__ float load(const ElemT* p, int64_t idx) {
    return p[idx];
  }
  static __device__ __forceinline__ void load4(const ElemT* p, int64_t idx,
                                               float (&dst)[4]) {
    const float4 v = *reinterpret_cast<const float4*>(p + idx);
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  }
};

template <typename InTag>
__global__ __launch_bounds__(128) void hy4_linear_f32_smallm_kernel(
    const typename InTag::ElemT* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ out, int M, int N, int K, bool x_vec4, bool w_vec4) {
  constexpr int BM = 16;
  constexpr int BN = 8;
  constexpr int BK = 32;
  const int tid = threadIdx.x;
  const int m_base = static_cast<int>(blockIdx.y) * BM;
  const int n_base = static_cast<int>(blockIdx.x) * BN;
  const int m_local = tid >> 3;
  const int n_local = tid & 7;
  const int m = m_base + m_local;
  const int n = n_base + n_local;

  __shared__ float sA[BM][BK + 1];
  __shared__ float sB[BN][BK + 1];

  float acc = 0.0f;
  for (int k0 = 0; k0 < K; k0 += BK) {
    if (tid < 64) {
      const int br = tid >> 3;
      const int bc = (tid & 7) * 4;
      const int gn = n_base + br;
      if (gn < N && w_vec4 && k0 + bc + 4 <= K) {
        const float4 v = *reinterpret_cast<const float4*>(
            w + static_cast<int64_t>(gn) * K + k0 + bc);
        sB[br][bc + 0] = v.x;
        sB[br][bc + 1] = v.y;
        sB[br][bc + 2] = v.z;
        sB[br][bc + 3] = v.w;
      } else {
  #pragma unroll
        for (int i = 0; i < 4; ++i) {
          sB[br][bc + i] = (gn < N && k0 + bc + i < K)
                               ? w[static_cast<int64_t>(gn) * K + k0 + bc + i]
                               : 0.0f;
        }
      }
    }

    const int ar = tid >> 3;
    const int ac = (tid & 7) * 4;
    const int gm = m_base + ar;
    if (gm < M && x_vec4 && k0 + ac + 4 <= K) {
      float v[4];
      InTag::load4(x, static_cast<int64_t>(gm) * K + k0 + ac, v);
  #pragma unroll
      for (int i = 0; i < 4; ++i) {
        sA[ar][ac + i] = v[i];
      }
    } else {
  #pragma unroll
      for (int i = 0; i < 4; ++i) {
        sA[ar][ac + i] =
            (gm < M && k0 + ac + i < K)
                ? InTag::load(x, static_cast<int64_t>(gm) * K + k0 + ac + i)
                : 0.0f;
      }
    }
    __syncthreads();

    const int k_len = min(BK, K - k0);
    if (m < M && n < N) {
      if (k_len == BK) {
  #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
          acc = fmaf(sA[m_local][kk], sB[n_local][kk], acc);
        }
      } else {
        for (int kk = 0; kk < k_len; ++kk) {
          acc = fmaf(sA[m_local][kk], sB[n_local][kk], acc);
        }
      }
    }
    __syncthreads();
  }

  if (m < M && n < N) {
    out[static_cast<int64_t>(m) * N + n] = acc;
  }
}

template <typename InTag>
__global__ __launch_bounds__(128) void hy4_linear_f32_tiled_kernel(
    const typename InTag::ElemT* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ out, int M, int N, int K, bool x_vec4, bool w_vec4) {
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 16;
  const int tid = threadIdx.x;
  const int m_base = static_cast<int>(blockIdx.y) * BM;
  const int n_base = static_cast<int>(blockIdx.x) * BN;
  const int tm = tid >> 3;  // 0..15
  const int tn = tid & 7;   // 0..7

  __shared__ float sA[BM][BK + 1];
  __shared__ float sB[BN][BK + 1];

  float acc[4][8];
  #pragma unroll
  for (int rm = 0; rm < 4; ++rm) {
  #pragma unroll
    for (int rn = 0; rn < 8; ++rn) {
      acc[rm][rn] = 0.0f;
    }
  }

  for (int k0 = 0; k0 < K; k0 += BK) {
  #pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int idx = tid + s * 128;
      const int row = idx >> 2;
      const int col = (idx & 3) * 4;

      const int gm = m_base + row;
      if (gm < M && x_vec4 && k0 + col + 4 <= K) {
        float v[4];
        InTag::load4(x, static_cast<int64_t>(gm) * K + k0 + col, v);
  #pragma unroll
        for (int i = 0; i < 4; ++i) {
          sA[row][col + i] = v[i];
        }
      } else {
  #pragma unroll
        for (int i = 0; i < 4; ++i) {
          sA[row][col + i] =
              (gm < M && k0 + col + i < K)
                  ? InTag::load(x, static_cast<int64_t>(gm) * K + k0 + col + i)
                  : 0.0f;
        }
      }

      const int gn = n_base + row;
      if (gn < N && w_vec4 && k0 + col + 4 <= K) {
        const float4 v = *reinterpret_cast<const float4*>(
            w + static_cast<int64_t>(gn) * K + k0 + col);
        sB[row][col + 0] = v.x;
        sB[row][col + 1] = v.y;
        sB[row][col + 2] = v.z;
        sB[row][col + 3] = v.w;
      } else {
  #pragma unroll
        for (int i = 0; i < 4; ++i) {
          sB[row][col + i] =
              (gn < N && k0 + col + i < K)
                  ? w[static_cast<int64_t>(gn) * K + k0 + col + i]
                  : 0.0f;
        }
      }
    }
    __syncthreads();

    const int k_len = min(BK, K - k0);
    auto step_k = [&](int kk) {
      float a_reg[4];
      float b_reg[8];
  #pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
        a_reg[rm] = sA[tm * 4 + rm][kk];
      }
  #pragma unroll
      for (int rn = 0; rn < 8; ++rn) {
        b_reg[rn] = sB[tn * 8 + rn][kk];
      }
  #pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
  #pragma unroll
        for (int rn = 0; rn < 8; ++rn) {
          acc[rm][rn] = fmaf(a_reg[rm], b_reg[rn], acc[rm][rn]);
        }
      }
    };
    if (k_len == BK) {
  #pragma unroll
      for (int kk = 0; kk < BK; ++kk) {
        step_k(kk);
      }
    } else {
      for (int kk = 0; kk < k_len; ++kk) {
        step_k(kk);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int rm = 0; rm < 4; ++rm) {
    const int m = m_base + tm * 4 + rm;
    if (m < M) {
  #pragma unroll
      for (int rn = 0; rn < 8; ++rn) {
        const int n = n_base + tn * 8 + rn;
        if (n < N) {
          out[static_cast<int64_t>(m) * N + n] = acc[rm][rn];
        }
      }
    }
  }
}

typedef _Float16 bmm_f16x2 __attribute__((ext_vector_type(2)));

// Batch- and row-shift-invariant FP16 batched GEMM using sequential-K
// v_dot2_f32_f16 (BK=32, strict ascending k2=0..15).
template <bool B_K_CONTIG>
__global__ __launch_bounds__(128) void hy4_mla_bmm_f16_smallm_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out, int M, int N, int K, int64_t a_s0, int64_t a_s1,
    int64_t b_s0, int64_t b_s1, int64_t b_s2, int64_t o_s0, int64_t o_s1,
    bool a_vec2, bool b_vec4) {
  constexpr int BM = 16;
  constexpr int BN = 32;
  constexpr int BK = 32;
  constexpr int BK2 = BK / 2;
  constexpr int LDS_DW = BK2 + 1;
  const int tid = static_cast<int>(threadIdx.x);
  const int m_base = static_cast<int>(blockIdx.y) * BM;
  const int n_base = static_cast<int>(blockIdx.x) * BN;
  const int bi = static_cast<int>(blockIdx.z);
  const int m_local = tid >> 3;  // 0..15
  const int n_grp = tid & 7;     // 0..7
  const uint16_t* a_bi = a + static_cast<int64_t>(bi) * a_s0;
  const uint16_t* b_bi = b + static_cast<int64_t>(bi) * b_s0;

  __shared__ uint32_t sA[BM][LDS_DW];
  __shared__ uint32_t sB[BN][LDS_DW];

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int k0 = 0; k0 < K; k0 += BK) {
    // Load A [16 x 32]: 128 threads x 4 halves = 512 halves.
    {
      const int ar = tid >> 3;
      const int ac = (tid & 7) * 4;
      const int gm = m_base + ar;
      uint2 v = make_uint2(0u, 0u);
      if (gm < M) {
        const int64_t a_off = static_cast<int64_t>(gm) * a_s1 + k0 + ac;
        if (a_vec2 && k0 + ac + 4 <= K) {
          v = *reinterpret_cast<const uint2*>(a_bi + a_off);
        } else {
          uint16_t* vp = reinterpret_cast<uint16_t*>(&v);
  #pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (k0 + ac + i < K) vp[i] = a_bi[a_off + i];
          }
        }
      }
      const int k2 = ac >> 1;
      sA[ar][k2 + 0] = v.x;
      sA[ar][k2 + 1] = v.y;
    }

    // Load B [32 x 32]: 128 threads x 8 halves = 1024 halves.
    if constexpr (B_K_CONTIG) {
      const int rn = tid >> 2;
      const int ck = (tid & 3) * 8;
      const int gn = n_base + rn;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gn < N) {
        const int64_t b_off = static_cast<int64_t>(gn) * b_s2 + k0 + ck;
        if (b_vec4 && k0 + ck + 8 <= K) {
          v = *reinterpret_cast<const uint4*>(b_bi + b_off);
        } else {
          uint16_t* vp = reinterpret_cast<uint16_t*>(&v);
  #pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (k0 + ck + i < K) vp[i] = b_bi[b_off + i];
          }
        }
      }
      const int k2 = ck >> 1;
      sB[rn][k2 + 0] = v.x;
      sB[rn][k2 + 1] = v.y;
      sB[rn][k2 + 2] = v.z;
      sB[rn][k2 + 3] = v.w;
    } else {
      const int rk = tid >> 2;
      const int cn = (tid & 3) * 8;
      const int gk = k0 + rk;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gk < K) {
        const int64_t b_off = static_cast<int64_t>(gk) * b_s1 + n_base + cn;
        if (b_vec4 && n_base + cn + 8 <= N) {
          v = *reinterpret_cast<const uint4*>(b_bi + b_off);
        } else {
          uint16_t* vp = reinterpret_cast<uint16_t*>(&v);
  #pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (n_base + cn + i < N) vp[i] = b_bi[b_off + i];
          }
        }
      }
      const uint16_t* vp = reinterpret_cast<const uint16_t*>(&v);
      uint16_t* sb_h = reinterpret_cast<uint16_t*>(sB);
  #pragma unroll
      for (int i = 0; i < 8; ++i) {
        sb_h[(cn + i) * (LDS_DW * 2) + rk] = vp[i];
      }
    }
    __syncthreads();

    if (m_base + m_local < M) {
  #pragma unroll
      for (int k2 = 0; k2 < BK2; ++k2) {
        const bmm_f16x2 av = __builtin_bit_cast(bmm_f16x2, sA[m_local][k2]);
  #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const bmm_f16x2 bv =
              __builtin_bit_cast(bmm_f16x2, sB[n_grp * 4 + j][k2]);
          acc[j] = __builtin_amdgcn_fdot2(av, bv, acc[j], false);
        }
      }
    }
    __syncthreads();
  }

  const int gm = m_base + m_local;
  if (gm < M) {
    uint16_t* out_row =
        out + static_cast<int64_t>(bi) * o_s0 + static_cast<int64_t>(gm) * o_s1;
    const int n0 = n_base + n_grp * 4;
  #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (n0 + j < N) {
        out_row[n0 + j] = vllm::rdna::Fp16::from_float(acc[j]);
      }
    }
  }
}

template <bool B_K_CONTIG>
__global__ __launch_bounds__(128) void hy4_mla_bmm_f16_tiled_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out, int M, int N, int K, int64_t a_s0, int64_t a_s1,
    int64_t b_s0, int64_t b_s1, int64_t b_s2, int64_t o_s0, int64_t o_s1,
    bool a_vec4, bool b_vec4, bool out_vec4) {
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr int BK2 = BK / 2;
  constexpr int LDS_DW = BK2 + 1;  // 17 dwords: odd -> 0 bank conflicts
  const int tid = static_cast<int>(threadIdx.x);
  const int m_base = static_cast<int>(blockIdx.y) * BM;
  const int n_base = static_cast<int>(blockIdx.x) * BN;
  const int bi = static_cast<int>(blockIdx.z);
  const int tm = tid >> 3;  // 0..15 -> 4 rows/thread
  const int tn = tid & 7;   // 0..7  -> 8 cols/thread

  const uint16_t* a_bi = a + static_cast<int64_t>(bi) * a_s0;
  const uint16_t* b_bi = b + static_cast<int64_t>(bi) * b_s0;

  __shared__ uint32_t sA[2][BM][LDS_DW];
  __shared__ uint32_t sB[2][BN][LDS_DW];

  float acc[4][8];
  #pragma unroll
  for (int rm = 0; rm < 4; ++rm) {
  #pragma unroll
    for (int rn = 0; rn < 8; ++rn) acc[rm][rn] = 0.0f;
  }

  auto load_tile = [&](int k0, int buf) {
  #pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int idx = tid + s * 128;
      const int row = idx >> 2;       // 0..63
      const int col = (idx & 3) * 8;  // 0, 8, 16, 24
      const int gm = m_base + row;
      uint4 av = make_uint4(0u, 0u, 0u, 0u);
      if (gm < M) {
        const int64_t a_off = static_cast<int64_t>(gm) * a_s1 + k0 + col;
        if (a_vec4 && k0 + col + 8 <= K) {
          av = *reinterpret_cast<const uint4*>(a_bi + a_off);
        } else {
          uint16_t* vp = reinterpret_cast<uint16_t*>(&av);
  #pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (k0 + col + i < K) vp[i] = a_bi[a_off + i];
          }
        }
      }
      const int k2 = col >> 1;
      sA[buf][row][k2 + 0] = av.x;
      sA[buf][row][k2 + 1] = av.y;
      sA[buf][row][k2 + 2] = av.z;
      sA[buf][row][k2 + 3] = av.w;

      if constexpr (B_K_CONTIG) {
        const int gn = n_base + row;
        uint4 bv = make_uint4(0u, 0u, 0u, 0u);
        if (gn < N) {
          const int64_t b_off = static_cast<int64_t>(gn) * b_s2 + k0 + col;
          if (b_vec4 && k0 + col + 8 <= K) {
            bv = *reinterpret_cast<const uint4*>(b_bi + b_off);
          } else {
            uint16_t* vp = reinterpret_cast<uint16_t*>(&bv);
  #pragma unroll
            for (int i = 0; i < 8; ++i) {
              if (k0 + col + i < K) vp[i] = b_bi[b_off + i];
            }
          }
        }
        sB[buf][row][k2 + 0] = bv.x;
        sB[buf][row][k2 + 1] = bv.y;
        sB[buf][row][k2 + 2] = bv.z;
        sB[buf][row][k2 + 3] = bv.w;
      } else {
        const int rk = idx >> 3;       // 0..31
        const int cn = (idx & 7) * 8;  // 0, 8, ..., 56
        const int gk = k0 + rk;
        uint4 bv = make_uint4(0u, 0u, 0u, 0u);
        if (gk < K) {
          const int64_t b_off = static_cast<int64_t>(gk) * b_s1 + n_base + cn;
          if (b_vec4 && n_base + cn + 8 <= N) {
            bv = *reinterpret_cast<const uint4*>(b_bi + b_off);
          } else {
            uint16_t* vp = reinterpret_cast<uint16_t*>(&bv);
  #pragma unroll
            for (int i = 0; i < 8; ++i) {
              if (n_base + cn + i < N) vp[i] = b_bi[b_off + i];
            }
          }
        }
        const uint16_t* vp = reinterpret_cast<const uint16_t*>(&bv);
        uint16_t* sb_h = reinterpret_cast<uint16_t*>(sB[buf]);
  #pragma unroll
        for (int i = 0; i < 8; ++i) {
          sb_h[(cn + i) * (LDS_DW * 2) + rk] = vp[i];
        }
      }
    }
  };

  if (K > 0) {
    load_tile(0, 0);
    __syncthreads();
  }

  for (int k0 = 0, step = 0; k0 < K; k0 += BK, ++step) {
    const int buf = step & 1;
    if (k0 + BK < K) {
      load_tile(k0 + BK, buf ^ 1);
    }

  #pragma unroll
    for (int k2 = 0; k2 < BK2; ++k2) {
      bmm_f16x2 ar[4], br[8];
  #pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
        ar[rm] = __builtin_bit_cast(bmm_f16x2, sA[buf][tm * 4 + rm][k2]);
      }
  #pragma unroll
      for (int rn = 0; rn < 8; ++rn) {
        br[rn] = __builtin_bit_cast(bmm_f16x2, sB[buf][tn * 8 + rn][k2]);
      }
  #pragma unroll
      for (int rm = 0; rm < 4; ++rm) {
  #pragma unroll
        for (int rn = 0; rn < 8; ++rn) {
          acc[rm][rn] =
              __builtin_amdgcn_fdot2(ar[rm], br[rn], acc[rm][rn], false);
        }
      }
    }
    __syncthreads();
  }

  uint16_t* out_bi = out + static_cast<int64_t>(bi) * o_s0;
  const int n0 = n_base + tn * 8;
  #pragma unroll
  for (int rm = 0; rm < 4; ++rm) {
    const int m = m_base + tm * 4 + rm;
    if (m < M) {
      uint16_t* out_row = out_bi + static_cast<int64_t>(m) * o_s1;
      if (out_vec4 && n0 + 8 <= N) {
        uint4 ov;
        uint16_t* op = reinterpret_cast<uint16_t*>(&ov);
  #pragma unroll
        for (int rn = 0; rn < 8; ++rn) {
          op[rn] = vllm::rdna::Fp16::from_float(acc[rm][rn]);
        }
        *reinterpret_cast<uint4*>(out_row + n0) = ov;
      } else {
  #pragma unroll
        for (int rn = 0; rn < 8; ++rn) {
          if (n0 + rn < N) {
            out_row[n0 + rn] = vllm::rdna::Fp16::from_float(acc[rm][rn]);
          }
        }
      }
    }
  }
}

#endif  // __HIP__RDNA2__ || !__HIP_DEVICE_COMPILE__

}  // namespace hy4
}  // namespace rdna
}  // namespace vllm

torch::Tensor sigmoid_gate_mul_rdna2(torch::Tensor const& x,
                                     torch::Tensor const& gate) {
  TORCH_CHECK(x.is_cuda() && gate.is_cuda(), "x and gate must be GPU tensors");
  TORCH_CHECK(x.sizes() == gate.sizes(), "x and gate shapes must match");
  TORCH_CHECK(x.scalar_type() == gate.scalar_type(),
              "x and gate dtypes must match");
  TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
              "sigmoid_gate_mul_rdna2 supports fp16 and bf16");
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  torch::Tensor xc = x.contiguous();
  torch::Tensor gc = gate.contiguous();
  auto out = torch::empty_like(xc);
  const int64_t numel = xc.numel();
  if (numel == 0) return out;

  const c10::cuda::OptionalCUDAGuard device_guard(device_of(xc));
  hipStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr int kThreads = 256;
  const bool vec8_ok =
      ((numel & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(xc.data_ptr()) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(gc.data_ptr()) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u);
  auto launch = [&]<typename Tag>() {
    if (vec8_ok) {
      const int64_t nvec = numel / 8;
      const unsigned grid =
          static_cast<unsigned>((nvec + kThreads - 1) / kThreads);
      vllm::rdna::hy4::sigmoid_gate_mul_vec8_kernel<Tag>
          <<<grid, kThreads, 0, stream>>>(
              reinterpret_cast<const uint4*>(xc.data_ptr()),
              reinterpret_cast<const uint4*>(gc.data_ptr()),
              reinterpret_cast<uint4*>(out.data_ptr()), nvec);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      const unsigned grid =
          static_cast<unsigned>((numel + kThreads - 1) / kThreads);
      vllm::rdna::hy4::sigmoid_gate_mul_scalar_kernel<Tag>
          <<<grid, kThreads, 0, stream>>>(
              reinterpret_cast<const Tag*>(xc.data_ptr()),
              reinterpret_cast<const Tag*>(gc.data_ptr()),
              reinterpret_cast<Tag*>(out.data_ptr()), numel);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };
  if (xc.scalar_type() == at::kHalf) {
    launch.template operator()<vllm::rdna::Fp16>();
  } else {
    launch.template operator()<vllm::rdna::Bf16>();
  }
  return out;
#else
  TORCH_CHECK(false, "sigmoid_gate_mul_rdna2 requires gfx1030");
  return torch::empty_like(x);
#endif
}

void gather_lookback_rdna2(torch::Tensor lookback, torch::Tensor idx_mapping,
                           torch::Tensor query_start_loc,
                           torch::Tensor positions, torch::Tensor all_token_ids,
                           int64_t num_reqs) {
  TORCH_CHECK(lookback.is_cuda() && idx_mapping.is_cuda() &&
                  query_start_loc.is_cuda() && positions.is_cuda() &&
                  all_token_ids.is_cuda(),
              "gather_lookback_rdna2: all tensors must be on GPU");
  TORCH_CHECK(lookback.dim() == 2 && lookback.stride(1) == 1 &&
                  lookback.scalar_type() == at::kInt,
              "lookback must be int32 [total_reqs, depth] with unit stride(1)");
  TORCH_CHECK(all_token_ids.dim() == 2 && all_token_ids.stride(1) == 1 &&
                  all_token_ids.scalar_type() == at::kInt,
              "all_token_ids must be 2D int32 with unit stride(1)");
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const int64_t total_reqs = lookback.size(0);
  const int64_t depth = lookback.size(1);
  if (total_reqs == 0 || depth == 0) return;
  TORCH_CHECK(depth <= 256, "gather_lookback_rdna2: depth must be <= 256");

  const c10::cuda::OptionalCUDAGuard device_guard(device_of(lookback));
  hipStream_t stream = at::cuda::getCurrentCUDAStream();
  int threads = 32;
  while (threads < depth) threads <<= 1;
  vllm::rdna::hy4::gather_lookback_kernel<<<static_cast<unsigned>(total_reqs),
                                            threads, 0, stream>>>(
      lookback.data_ptr<int32_t>(), idx_mapping.data_ptr<int32_t>(),
      query_start_loc.data_ptr<int32_t>(), positions.data_ptr<int32_t>(),
      all_token_ids.data_ptr<int32_t>(), all_token_ids.stride(0),
      static_cast<int32_t>(num_reqs), static_cast<int32_t>(depth),
      static_cast<int32_t>(lookback.stride(0)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  TORCH_CHECK(false, "gather_lookback_rdna2 requires gfx1030");
#endif
}

torch::Tensor hy4_linear_f32_rdna2(torch::Tensor const& x,
                                   torch::Tensor const& weight) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() && x.device() == weight.device(),
              "hy4_linear_f32_rdna2: x and weight must be on the same GPU");
  TORCH_CHECK(x.dim() == 2 && weight.dim() == 2,
              "hy4_linear_f32_rdna2: x [M, K] and weight [N, K] must be 2D");
  TORCH_CHECK(x.size(1) == weight.size(1),
              "hy4_linear_f32_rdna2: K dimension mismatch");
  TORCH_CHECK(weight.scalar_type() == at::kFloat,
              "hy4_linear_f32_rdna2: weight must be float32");
  TORCH_CHECK(x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16 ||
                  x.scalar_type() == at::kFloat,
              "hy4_linear_f32_rdna2: x must be fp16, bf16, or fp32");
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const int64_t M = x.size(0);
  const int64_t N = weight.size(0);
  const int64_t K = x.size(1);
  auto out = torch::empty({M, N}, weight.options());
  if (M == 0 || N == 0) return out;
  if (K == 0) {
    out.zero_();
    return out;
  }

  torch::Tensor xc = x.contiguous();
  torch::Tensor wc = weight.contiguous();
  const c10::cuda::OptionalCUDAGuard device_guard(device_of(xc));
  hipStream_t stream = at::cuda::getCurrentCUDAStream();

  const float* w_ptr = wc.data_ptr<float>();
  const bool w_vec4 =
      ((K & 3) == 0) && ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u);

  auto launch = [&]<typename InTag>() {
    const auto* x_ptr =
        reinterpret_cast<const typename InTag::ElemT*>(xc.data_ptr());
    const bool x_vec4 =
        ((K & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_ptr) & InTag::kVecAlignMask) == 0u);
    if (M <= 16) {
      const dim3 grid(static_cast<unsigned>((N + 7) / 8),
                      static_cast<unsigned>((M + 15) / 16));
      vllm::rdna::hy4::hy4_linear_f32_smallm_kernel<InTag>
          <<<grid, 128, 0, stream>>>(x_ptr, w_ptr, out.data_ptr<float>(),
                                     static_cast<int>(M), static_cast<int>(N),
                                     static_cast<int>(K), x_vec4, w_vec4);
    } else {
      const dim3 grid(static_cast<unsigned>((N + 63) / 64),
                      static_cast<unsigned>((M + 63) / 64));
      vllm::rdna::hy4::hy4_linear_f32_tiled_kernel<InTag>
          <<<grid, 128, 0, stream>>>(x_ptr, w_ptr, out.data_ptr<float>(),
                                     static_cast<int>(M), static_cast<int>(N),
                                     static_cast<int>(K), x_vec4, w_vec4);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };

  if (xc.scalar_type() == at::kHalf) {
    launch.template operator()<vllm::rdna::hy4::Fp16In>();
  } else if (xc.scalar_type() == at::kBFloat16) {
    launch.template operator()<vllm::rdna::hy4::Bf16In>();
  } else {
    launch.template operator()<vllm::rdna::hy4::Fp32In>();
  }
  return out;
#else
  TORCH_CHECK(false, "hy4_linear_f32_rdna2 requires gfx1030");
  return torch::empty({x.size(0), weight.size(0)}, weight.options());
#endif
}

void hy4_mla_bmm_f16_rdna2(torch::Tensor const& a, torch::Tensor const& b,
                           torch::Tensor& out) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && out.is_cuda(),
              "hy4_mla_bmm_f16_rdna2: tensors must be on GPU");
  TORCH_CHECK(a.dim() == 3 && b.dim() == 3 && out.dim() == 3,
              "hy4_mla_bmm_f16_rdna2: inputs must be 3D [B, M, K] x [B, K, N]");
  TORCH_CHECK(a.scalar_type() == at::kHalf && b.scalar_type() == at::kHalf &&
                  out.scalar_type() == at::kHalf,
              "hy4_mla_bmm_f16_rdna2: tensors must be float16");
  const int64_t B = a.size(0);
  const int64_t M = a.size(1);
  const int64_t K = a.size(2);
  const int64_t N = b.size(2);
  TORCH_CHECK(b.size(0) == B && b.size(1) == K && out.size(0) == B &&
                  out.size(1) == M && out.size(2) == N,
              "hy4_mla_bmm_f16_rdna2: shape mismatch");
  if (B == 0 || M == 0 || N == 0) return;
  if (K == 0) {
    out.zero_();
    return;
  }
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const int64_t a_s0 = a.stride(0), a_s1 = a.stride(1), a_s2 = a.stride(2);
  const int64_t b_s0 = b.stride(0), b_s1 = b.stride(1), b_s2 = b.stride(2);
  const int64_t o_s0 = out.stride(0), o_s1 = out.stride(1),
                o_s2 = out.stride(2);
  if (a_s2 != 1 || o_s2 != 1 || (b_s1 != 1 && b_s2 != 1)) {
    torch::bmm_out(out, a, b);
    return;
  }

  const c10::cuda::OptionalCUDAGuard device_guard(device_of(a));
  hipStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto* a_ptr = reinterpret_cast<const uint16_t*>(a.data_ptr());
  const auto* b_ptr = reinterpret_cast<const uint16_t*>(b.data_ptr());
  auto* out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());

  const bool a_vec2 = ((K & 3) == 0) && ((a_s0 & 3) == 0) &&
                      ((a_s1 & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(a_ptr) & 7u) == 0u);
  const bool a_vec4 = ((K & 7) == 0) && ((a_s0 & 7) == 0) &&
                      ((a_s1 & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(a_ptr) & 15u) == 0u);
  const bool out_vec4 = ((N & 7) == 0) && ((o_s0 & 7) == 0) &&
                        ((o_s1 & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u);
  const bool b_k_contig = (b_s1 == 1);
  const bool b_vec4 =
      b_k_contig ? (((K & 7) == 0) && ((b_s0 & 7) == 0) && ((b_s2 & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(b_ptr) & 15u) == 0u))
                 : (((N & 7) == 0) && ((b_s0 & 7) == 0) && ((b_s1 & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(b_ptr) & 15u) == 0u));

  auto dispatch_b = [&]<bool BK>() {
    if (M <= 16) {
      const dim3 grid(static_cast<unsigned>((N + 31) / 32),
                      static_cast<unsigned>((M + 15) / 16),
                      static_cast<unsigned>(B));
      vllm::rdna::hy4::hy4_mla_bmm_f16_smallm_kernel<BK>
          <<<grid, 128, 0, stream>>>(a_ptr, b_ptr, out_ptr, static_cast<int>(M),
                                     static_cast<int>(N), static_cast<int>(K),
                                     a_s0, a_s1, b_s0, b_s1, b_s2, o_s0, o_s1,
                                     a_vec2, b_vec4);
    } else {
      const dim3 grid(static_cast<unsigned>((N + 63) / 64),
                      static_cast<unsigned>((M + 63) / 64),
                      static_cast<unsigned>(B));
      vllm::rdna::hy4::hy4_mla_bmm_f16_tiled_kernel<BK>
          <<<grid, 128, 0, stream>>>(a_ptr, b_ptr, out_ptr, static_cast<int>(M),
                                     static_cast<int>(N), static_cast<int>(K),
                                     a_s0, a_s1, b_s0, b_s1, b_s2, o_s0, o_s1,
                                     a_vec4, b_vec4, out_vec4);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };

  if (b_k_contig) {
    dispatch_b.template operator()<true>();
  } else {
    dispatch_b.template operator()<false>();
  }
#else
  TORCH_CHECK(false, "hy4_mla_bmm_f16_rdna2 requires gfx1030");
#endif
}

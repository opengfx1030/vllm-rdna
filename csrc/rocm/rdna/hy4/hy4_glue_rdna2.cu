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

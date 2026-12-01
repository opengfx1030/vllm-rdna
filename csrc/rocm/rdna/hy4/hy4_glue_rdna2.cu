// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Small RDNA2 (gfx1030) elementwise & metadata HIP kernels for HYV4 Flash:
//   - sigmoid_gate_mul_rdna2: out = x * sigmoid(gate) (replaces Triton kernel)
//   - gather_lookback_rdna2:  populates per-request lookback token history for
//                             Engram hashing (replaces _gather_lookback_kernel)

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

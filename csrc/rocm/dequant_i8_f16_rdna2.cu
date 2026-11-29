// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// int8 -> fp16 weight dequant for the VLLM_RDNA_DENSE_INT8_ONLY prefill path
// on AMD RDNA2 (gfx1030), bit-identical to
//
//   torch.mul(weight_i8, scale[:, None], out=fp16_buffer)
//
// (int8 and fp16 promote to fp16, whose CUDA opmath type is float, so the
// product is computed in fp32 from the fp16 scale and rounded once to fp16).
// One launch reads 16 int8 per thread with a 16-byte load and writes two
// 16-byte stores, so the pass is bounded by the 3 bytes of DRAM traffic per
// element instead of the generic TensorIterator kernel.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include <cstdint>
#include <cstring>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "ops.h"

#if defined(__HIPCC__) &&                                                    \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
     defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || \
     defined(__gfx1036__))
  #define __HIP__RDNA2_DEQUANT__
#endif

namespace vllm {
namespace dequant_i8_f16_rdna2 {

constexpr int kVec = 16;  // int8 per load, half per 2 stores
constexpr int kThreads = 256;

#if defined(__HIP__RDNA2_DEQUANT__) || !defined(__HIP_DEVICE_COMPILE__)

__global__ void __launch_bounds__(kThreads)
    dequant_i8_f16_k(const int8_t* __restrict__ w,
                     const half* __restrict__ scale, half* __restrict__ out,
                     int64_t vec_per_row, int64_t total_vec) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                      static_cast<int64_t>(threadIdx.x);
  if (idx >= total_vec) return;
  const int64_t row = idx / vec_per_row;
  const int64_t col = (idx - row * vec_per_row) * kVec;
  const float s = __half2float(scale[row]);

  const int4 v = *reinterpret_cast<const int4*>(w + idx * kVec);
  const uint32_t words[4] = {
      static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y),
      static_cast<uint32_t>(v.z), static_cast<uint32_t>(v.w)};
  uint32_t packed[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t lo_w = words[i / 2];
    const uint32_t hi_w = words[i / 2];
    const int lo_shift = (2 * i % 4) * 8;
    const int hi_shift = (2 * i % 4 + 1) * 8;
    const float lo =
        static_cast<float>(static_cast<int8_t>(lo_w >> lo_shift)) * s;
    const float hi =
        static_cast<float>(static_cast<int8_t>(hi_w >> hi_shift)) * s;
    union {
      half2 h;
      uint32_t u;
    } cv;
    cv.h = __floats2half2_rn(lo, hi);
    packed[i] = cv.u;
  }

  int4* dst = reinterpret_cast<int4*>(out + row * (vec_per_row * kVec) + col);
  dst[0] = make_int4(packed[0], packed[1], packed[2], packed[3]);
  dst[1] = make_int4(packed[4], packed[5], packed[6], packed[7]);
}

#else  // non-RDNA2 device pass: signature parity, empty body.

__global__ void __launch_bounds__(kThreads)
    dequant_i8_f16_k(const int8_t*, const half*, half*, int64_t, int64_t) {}

#endif  // __HIP__RDNA2_DEQUANT__ || !__HIP_DEVICE_COMPILE__

}  // namespace dequant_i8_f16_rdna2
}  // namespace vllm

void dequant_i8_f16_rdna2(const at::Tensor& weight_i8, const at::Tensor& scale,
                          at::Tensor& out) {
  TORCH_CHECK(weight_i8.is_cuda() && scale.is_cuda() && out.is_cuda() &&
                  weight_i8.device() == scale.device() &&
                  weight_i8.device() == out.device(),
              "dequant_i8_f16_rdna2: CUDA tensors on one device required");
  TORCH_CHECK(weight_i8.dim() == 2 && out.dim() == 2,
              "dequant_i8_f16_rdna2: weight_i8 and out must be 2-D");
  TORCH_CHECK(weight_i8.scalar_type() == at::kChar,
              "dequant_i8_f16_rdna2: weight_i8 must be int8");
  TORCH_CHECK(scale.scalar_type() == at::kHalf,
              "dequant_i8_f16_rdna2: scale must be fp16");
  TORCH_CHECK(out.scalar_type() == at::kHalf,
              "dequant_i8_f16_rdna2: out must be fp16");
  TORCH_CHECK(
      weight_i8.is_contiguous() && scale.is_contiguous() && out.is_contiguous(),
      "dequant_i8_f16_rdna2: tensors must be contiguous");
  const int64_t n = weight_i8.size(0);
  const int64_t k = weight_i8.size(1);
  TORCH_CHECK(scale.numel() == n,
              "dequant_i8_f16_rdna2: scale must have one value per row");
  TORCH_CHECK(out.size(0) == n && out.size(1) == k,
              "dequant_i8_f16_rdna2: out must be [n, k]");
  TORCH_CHECK(k % vllm::dequant_i8_f16_rdna2::kVec == 0,
              "dequant_i8_f16_rdna2: k must be a multiple of 16");
  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(weight_i8.data_ptr()) & 15) == 0 &&
          (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15) == 0,
      "dequant_i8_f16_rdna2: weight_i8 and out must be 16-byte aligned");
  if (n == 0 || k == 0) return;

  using namespace vllm::dequant_i8_f16_rdna2;
  c10::cuda::CUDAGuard device_guard(weight_i8.device());
  // Outside gfx103x the device pass is the empty body, so a drifted caller
  // must error here rather than launch a no-op over `out`.
  const int dev = weight_i8.get_device();
  static thread_local int arch_checked = -1;
  if (arch_checked != dev) {
    const hipDeviceProp_t* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(std::strncmp(prop->gcnArchName, "gfx103", 6) == 0,
                "dequant_i8_f16_rdna2: the device pass is built for "
                "gfx103x only, but the current device is ",
                prop->gcnArchName);
    arch_checked = dev;
  }
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const int64_t vec_per_row = k / kVec;
  const int64_t total_vec = n * vec_per_row;
  const int64_t blocks = (total_vec + kThreads - 1) / kThreads;
  dequant_i8_f16_k<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
      weight_i8.data_ptr<int8_t>(),
      reinterpret_cast<const half*>(scale.data_ptr()),
      reinterpret_cast<half*>(out.data_ptr()), vec_per_row, total_vec);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

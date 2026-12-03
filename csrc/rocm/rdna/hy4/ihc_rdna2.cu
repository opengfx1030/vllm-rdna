// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// HYV4 / HYV4-Flash independent Hyper-Connections (iHC) HIP kernels for RDNA2:
//   - hy4_ihc_post_rdna2:     residual_out = residual + post * x
//   - hy4_ihc_boundary_rdna2: fused optional post-update + pre-mix + stream
//                             collapse + RMSNorm
//   - hy4_ihc_head_rdna2:     final [T, 4, H] -> [T, H] head merge
//
// Unlike DeepSeek-V4 mHC, HYV4 iHC uses no 4x4 comb matrix and no Sinkhorn.
// Matches `vllm/models/hy_v4/nvidia/hc.py` math in fp32 throughout.

#include <torch/all.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <algorithm>
#include <vector>

#include "../common/convert.cuh"

#if defined(__HIPCC__) && defined(__gfx1030__)
  #define __HIP__RDNA2__
#endif

namespace vllm {
namespace rdna {
namespace hy4 {

constexpr int kHc = 4;

#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)

constexpr int kMix = 2 * kHc;  // 8 (4 pre + 4 post)
constexpr int kThreads = 256;
constexpr int kPreSplits = 16;

__device__ __forceinline__ float ihc_sigmoidf(float x) {
  return 1.0f / (1.0f + expf(-x));
}

template <typename T>
__global__ void ihc_post_kernel(const uint16_t* __restrict__ x,    // [T, H]
                                const uint16_t* __restrict__ res,  // [T, 4, H]
                                const float* __restrict__ post,    // [T, 4]
                                uint16_t* __restrict__ out,        // [T, 4, H]
                                int hidden) {
  const int t = blockIdx.y;
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= hidden) return;
  const float xv = T::to_float(x[static_cast<int64_t>(t) * hidden + h]);
  const int64_t base = static_cast<int64_t>(t) * kHc * hidden;
  #pragma unroll
  for (int c = 0; c < kHc; ++c) {
    const float rv = T::to_float(res[base + c * hidden + h]);
    const float pv = post[t * kHc + c];
    out[base + c * hidden + h] = T::from_float(rv + pv * xv);
  }
}

// Compute res_next (when prev_x != nullptr) + split-K sum(res_next^2) +
// res_next @ fn^T into partials [T, splits, 1 + n_mix].
template <typename T, int N_MIX>
__global__ __launch_bounds__(kThreads) void ihc_pre_partial_kernel(
    const uint16_t* __restrict__ residual,  // [T, 4, H]
    const uint16_t* __restrict__ prev_x,    // [T, H] or nullptr
    const float* __restrict__ prev_post,    // [T, 4] or nullptr
    uint16_t* __restrict__ res_out,         // [T, 4, H] when prev_x != nullptr
    const float* __restrict__ fn,           // [N_MIX, 4*H]
    float* __restrict__ partials,           // [T, splits, 1 + N_MIX]
    int hidden, int chunk) {
  const int t = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x;
  const int n = kHc * hidden;
  const int begin = s * chunk;
  const int end = min(begin + chunk, n);
  const uint16_t* res = residual + static_cast<int64_t>(t) * n;
  const uint16_t* px =
      prev_x ? prev_x + static_cast<int64_t>(t) * hidden : nullptr;
  const float* pp = prev_post ? prev_post + t * kHc : nullptr;
  uint16_t* ro = res_out ? res_out + static_cast<int64_t>(t) * n : nullptr;

  float p_sq = 0.0f;
  float p_mix[N_MIX];
  #pragma unroll
  for (int k = 0; k < N_MIX; ++k) p_mix[k] = 0.0f;

  for (int i = begin + tid; i < end; i += kThreads) {
    float v = T::to_float(res[i]);
    if (px != nullptr) {
      const int c = i / hidden;
      const int h = i % hidden;
      v += pp[c] * T::to_float(px[h]);
      ro[i] = T::from_float(v);
    }
    p_sq += v * v;
  #pragma unroll
    for (int k = 0; k < N_MIX; ++k) {
      p_mix[k] += v * fn[static_cast<int64_t>(k) * n + i];
    }
  }

  for (int off = warpSize / 2; off > 0; off >>= 1) {
    p_sq += __shfl_down(p_sq, off);
  #pragma unroll
    for (int k = 0; k < N_MIX; ++k) p_mix[k] += __shfl_down(p_mix[k], off);
  }

  __shared__ float s_w[kThreads / 32][1 + N_MIX];
  const int lane = tid % warpSize;
  const int warp = tid / warpSize;
  if (lane == 0) {
    s_w[warp][0] = p_sq;
  #pragma unroll
    for (int k = 0; k < N_MIX; ++k) s_w[warp][1 + k] = p_mix[k];
  }
  __syncthreads();

  if (tid <= N_MIX) {
    float acc = 0.0f;
    constexpr int kWarps = kThreads / 32;
    for (int w = 0; w < kWarps; ++w) acc += s_w[w][tid];
    partials[(static_cast<int64_t>(t) * gridDim.y + s) * (1 + N_MIX) + tid] =
        acc;
  }
}

// Reduce split-K partials (or prefill rocBLAS mixes) -> pre/post gates ->
// stream collapse + optional RMSNorm in one pass over res_active [T, 4, H].
template <typename T>
__global__ __launch_bounds__(kThreads) void ihc_boundary_reduce_kernel(
    const uint16_t* __restrict__ res_active,  // [T, 4, H]
    const float* __restrict__ mixes,          // [T, 8] or nullptr
    const float* __restrict__ partials,       // [T, splits, 9] or nullptr
    int num_splits,
    const float* __restrict__ hc_scale,  // [2]
    const float* __restrict__ hc_base,   // [8]
    const uint16_t* __restrict__ rms_w,  // [H] or nullptr (when prefill
                                         // no-norm)
    float* __restrict__ next_post,       // [T, 4]
    uint16_t* __restrict__ out,          // [T, H]
    int hidden, float rms_eps, float hc_eps, float hc_magnitude) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int n = kHc * hidden;
  const uint16_t* res = res_active + static_cast<int64_t>(t) * n;

  __shared__ float s_red[kThreads];
  __shared__ float s_mix[kMix];
  __shared__ float s_pre[kHc];

  if (mixes == nullptr) {
    if (tid <= kMix) {
      float acc = 0.0f;
      for (int sp = 0; sp < num_splits; ++sp) {
        acc +=
            partials[(static_cast<int64_t>(t) * num_splits + sp) * (1 + kMix) +
                     tid];
      }
      if (tid == 0)
        s_red[0] = acc;
      else
        s_mix[tid - 1] = acc;
    }
  } else {
    float sq = 0.0f;
    for (int i = tid; i < n; i += kThreads) {
      const float v = T::to_float(res[i]);
      sq += v * v;
    }
    s_red[tid] = sq;
    __syncthreads();
    if (tid == 0) {
      float acc = 0.0f;
      for (int r = 0; r < kThreads; ++r) acc += s_red[r];
      s_red[0] = acc;
    }
  }
  __syncthreads();

  if (tid < kHc) {
    const float rsqrt_all = rsqrtf(s_red[0] / static_cast<float>(n) + rms_eps);
    const float m_pre =
        (mixes == nullptr ? s_mix[tid] : mixes[t * kMix + tid]) * rsqrt_all;
    const float m_post =
        (mixes == nullptr ? s_mix[kHc + tid] : mixes[t * kMix + kHc + tid]) *
        rsqrt_all;
    s_pre[tid] = ihc_sigmoidf(m_pre * hc_scale[0] + hc_base[tid]) + hc_eps;
    next_post[t * kHc + tid] =
        hc_magnitude * ihc_sigmoidf(m_post * hc_scale[1] + hc_base[kHc + tid]) +
        hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  uint16_t* dst = out + static_cast<int64_t>(t) * hidden;

  if (rms_w == nullptr) {
    for (int h = tid; h < hidden; h += kThreads) {
      const float y = p0 * T::to_float(res[h]) +
                      p1 * T::to_float(res[hidden + h]) +
                      p2 * T::to_float(res[2 * hidden + h]) +
                      p3 * T::to_float(res[3 * hidden + h]);
      dst[h] = T::from_float(y);
    }
    return;
  }

  float local_sq = 0.0f;
  for (int h = tid; h < hidden; h += kThreads) {
    const float y = p0 * T::to_float(res[h]) +
                    p1 * T::to_float(res[hidden + h]) +
                    p2 * T::to_float(res[2 * hidden + h]) +
                    p3 * T::to_float(res[3 * hidden + h]);
    // Store collapsed fp16-rounded value temporarily in out so pass 2 matches
    // eager RMSNorm(T(y)).
    const uint16_t yh = T::from_float(y);
    dst[h] = yh;
    const float yf = T::to_float(yh);
    local_sq += yf * yf;
  }
  s_red[tid] = local_sq;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) s_red[tid] += s_red[tid + stride];
    __syncthreads();
  }
  const float rms = rsqrtf(s_red[0] / static_cast<float>(hidden) + rms_eps);
  for (int h = tid; h < hidden; h += kThreads) {
    const float yf = T::to_float(dst[h]);
    const float gf = T::to_float(rms_w[h]);
    dst[h] = T::from_float(yf * rms * gf);
  }
}

template <typename T>
__global__ __launch_bounds__(kThreads) void ihc_head_reduce_kernel(
    const uint16_t* __restrict__ res,    // [T, 4, H]
    const float* __restrict__ mixes,     // [T, 4] or nullptr
    const float* __restrict__ partials,  // [T, splits, 5] or nullptr
    int num_splits,
    const float* __restrict__ hc_scale,  // [1] or [4]
    int scale_len,
    const float* __restrict__ hc_base,  // [4]
    uint16_t* __restrict__ out,         // [T, H]
    int hidden, float rms_eps, float hc_eps) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int n = kHc * hidden;
  const uint16_t* r = res + static_cast<int64_t>(t) * n;

  __shared__ float s_red[kThreads];
  __shared__ float s_mix[kHc];
  __shared__ float s_pre[kHc];

  if (mixes == nullptr) {
    if (tid <= kHc) {
      float acc = 0.0f;
      for (int sp = 0; sp < num_splits; ++sp) {
        acc +=
            partials[(static_cast<int64_t>(t) * num_splits + sp) * (1 + kHc) +
                     tid];
      }
      if (tid == 0)
        s_red[0] = acc;
      else
        s_mix[tid - 1] = acc;
    }
  } else {
    float sq = 0.0f;
    for (int i = tid; i < n; i += kThreads) {
      const float v = T::to_float(r[i]);
      sq += v * v;
    }
    s_red[tid] = sq;
    __syncthreads();
    if (tid == 0) {
      float acc = 0.0f;
      for (int k = 0; k < kThreads; ++k) acc += s_red[k];
      s_red[0] = acc;
    }
  }
  __syncthreads();

  if (tid < kHc) {
    const float rsqrt_all = rsqrtf(s_red[0] / static_cast<float>(n) + rms_eps);
    const float mv =
        (mixes == nullptr ? s_mix[tid] : mixes[t * kHc + tid]) * rsqrt_all;
    const float sv = hc_scale[scale_len > 1 ? tid : 0];
    s_pre[tid] = ihc_sigmoidf(mv * sv + hc_base[tid]) + hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  uint16_t* dst = out + static_cast<int64_t>(t) * hidden;
  for (int h = tid; h < hidden; h += kThreads) {
    const float y = p0 * T::to_float(r[h]) + p1 * T::to_float(r[hidden + h]) +
                    p2 * T::to_float(r[2 * hidden + h]) +
                    p3 * T::to_float(r[3 * hidden + h]);
    dst[h] = T::from_float(y);
  }
}

template <typename T>
__device__ __forceinline__ void load_vec8_f32(const uint4& v, float (&out)[8]) {
  const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
  #pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = T::to_float(p[i]);
}

template <typename T>
__device__ __forceinline__ uint4 pack_vec8_f32(const float (&in)[8]) {
  uint4 v;
  uint16_t* p = reinterpret_cast<uint16_t*>(&v);
  #pragma unroll
  for (int i = 0; i < 8; ++i) p[i] = T::from_float(in[i]);
  return v;
}

// Fused vectorized (uint4 + float4) residual post-update + sum_sq + fn GEMM
// over BT=2 tokens and 1 stream c=blockIdx.y per CTA -> partials [T, 4,
// 1+N_MIX]. Per-token accumulation order is strictly identical for any T or row
// shift.
template <typename ScalarT, int N_MIX>
__global__ __launch_bounds__(128) void ihc_pre_partial_vec8_kernel(
    const uint4* __restrict__ residual,   // [T, 4 * hidden_v8]
    const uint4* __restrict__ prev_x,     // [T, hidden_v8] or nullptr
    const float* __restrict__ prev_post,  // [T, 4] or nullptr
    uint4* __restrict__ res_out,          // [T, 4 * hidden_v8] or nullptr
    const float* __restrict__ fn,         // [N_MIX, 4 * H]
    float* __restrict__ partials,         // [T, 4, 1 + N_MIX]
    int num_tokens, int hidden_v8) {
  constexpr int kVecThreads = 128;
  constexpr int kBT = 2;
  const int t0 = static_cast<int>(blockIdx.x) * kBT;
  const int c = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int hidden = hidden_v8 * 8;
  const int64_t n = static_cast<int64_t>(kHc) * hidden;
  const int64_t fn_c_off = static_cast<int64_t>(c) * hidden;

  float pp[kBT];
  #pragma unroll
  for (int bt = 0; bt < kBT; ++bt) {
    const int t = t0 + bt;
    pp[bt] = (prev_x != nullptr && t < num_tokens)
                 ? prev_post[static_cast<int64_t>(t) * kHc + c]
                 : 0.0f;
  }

  float p_sq[kBT];
  float p_mix[kBT][N_MIX];
  #pragma unroll
  for (int bt = 0; bt < kBT; ++bt) {
    p_sq[bt] = 0.0f;
  #pragma unroll
    for (int k = 0; k < N_MIX; ++k) p_mix[bt][k] = 0.0f;
  }

  for (int hv = tid; hv < hidden_v8; hv += kVecThreads) {
    float v[kBT][8];
  #pragma unroll
    for (int bt = 0; bt < kBT; ++bt) {
      const int t = t0 + bt;
      if (t < num_tokens) {
        const int64_t res_idx =
            (static_cast<int64_t>(t) * kHc + c) * hidden_v8 + hv;
        load_vec8_f32<ScalarT>(residual[res_idx], v[bt]);
        if (prev_x != nullptr) {
          float xf[8];
          load_vec8_f32<ScalarT>(
              prev_x[static_cast<int64_t>(t) * hidden_v8 + hv], xf);
          const float pv = pp[bt];
  #pragma unroll
          for (int d = 0; d < 8; ++d) v[bt][d] += pv * xf[d];
          res_out[res_idx] = pack_vec8_f32<ScalarT>(v[bt]);
        }
  #pragma unroll
        for (int d = 0; d < 8; ++d) p_sq[bt] += v[bt][d] * v[bt][d];
      }
    }

  #pragma unroll
    for (int k = 0; k < N_MIX; ++k) {
      const float* fn_p = fn + static_cast<int64_t>(k) * n + fn_c_off + hv * 8;
      const float4 fn0 = *reinterpret_cast<const float4*>(fn_p);
      const float4 fn1 = *reinterpret_cast<const float4*>(fn_p + 4);
  #pragma unroll
      for (int bt = 0; bt < kBT; ++bt) {
        if (t0 + bt < num_tokens) {
          p_mix[bt][k] = fmaf(v[bt][0], fn0.x, p_mix[bt][k]);
          p_mix[bt][k] = fmaf(v[bt][1], fn0.y, p_mix[bt][k]);
          p_mix[bt][k] = fmaf(v[bt][2], fn0.z, p_mix[bt][k]);
          p_mix[bt][k] = fmaf(v[bt][3], fn0.w, p_mix[bt][k]);
          p_mix[bt][k] = fmaf(v[bt][4], fn1.x, p_mix[bt][k]);
          p_mix[bt][k] = fmaf(v[bt][5], fn1.y, p_mix[bt][k]);
          p_mix[bt][k] = fmaf(v[bt][6], fn1.z, p_mix[bt][k]);
          p_mix[bt][k] = fmaf(v[bt][7], fn1.w, p_mix[bt][k]);
        }
      }
    }
  }

  #pragma unroll
  for (int bt = 0; bt < kBT; ++bt) {
    for (int off = 16; off > 0; off >>= 1) {
      p_sq[bt] += __shfl_down(p_sq[bt], off);
  #pragma unroll
      for (int k = 0; k < N_MIX; ++k)
        p_mix[bt][k] += __shfl_down(p_mix[bt][k], off);
    }
  }

  __shared__ float s_w[kBT][kVecThreads / 32][1 + N_MIX];
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) {
  #pragma unroll
    for (int bt = 0; bt < kBT; ++bt) {
      s_w[bt][warp][0] = p_sq[bt];
  #pragma unroll
      for (int k = 0; k < N_MIX; ++k) s_w[bt][warp][1 + k] = p_mix[bt][k];
    }
  }
  __syncthreads();

  if (tid < kBT * (1 + N_MIX)) {
    const int bt = tid / (1 + N_MIX);
    const int col = tid - bt * (1 + N_MIX);
    const int t = t0 + bt;
    if (t < num_tokens) {
      float acc = 0.0f;
  #pragma unroll
      for (int w = 0; w < kVecThreads / 32; ++w) acc += s_w[bt][w][col];
      partials[(static_cast<int64_t>(t) * kHc + c) * (1 + N_MIX) + col] = acc;
    }
  }
}

// Vectorized collapse + optional register-cached RMSNorm in a single global
// store.
template <typename T>
__global__ __launch_bounds__(kThreads) void ihc_boundary_reduce_vec8_kernel(
    const uint4* __restrict__ res_active,  // [T, 4, H/8]
    const float* __restrict__ partials,    // [T, 4, 9]
    const float* __restrict__ hc_scale,    // [2]
    const float* __restrict__ hc_base,     // [8]
    const uint4* __restrict__ rms_w,       // [H/8] or nullptr
    float* __restrict__ next_post,         // [T, 4]
    uint4* __restrict__ out,               // [T, H/8]
    int hidden_v8, float rms_eps, float hc_eps, float hc_magnitude) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int hidden = hidden_v8 * 8;
  const int n = kHc * hidden;
  const uint4* res = res_active + static_cast<int64_t>(t) * kHc * hidden_v8;

  __shared__ float s_sq;
  __shared__ float s_mix[kMix];
  __shared__ float s_pre[kHc];
  if (tid <= kMix) {
    float acc = 0.0f;
  #pragma unroll
    for (int sp = 0; sp < kHc; ++sp) {
      acc += partials[(static_cast<int64_t>(t) * kHc + sp) * (1 + kMix) + tid];
    }
    if (tid == 0)
      s_sq = acc;
    else
      s_mix[tid - 1] = acc;
  }
  __syncthreads();

  if (tid < kHc) {
    const float rsqrt_all = rsqrtf(s_sq / static_cast<float>(n) + rms_eps);
    const float m_pre = s_mix[tid] * rsqrt_all;
    const float m_post = s_mix[kHc + tid] * rsqrt_all;
    s_pre[tid] = ihc_sigmoidf(m_pre * hc_scale[0] + hc_base[tid]) + hc_eps;
    next_post[t * kHc + tid] =
        hc_magnitude * ihc_sigmoidf(m_post * hc_scale[1] + hc_base[kHc + tid]) +
        hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  uint4* dst = out + static_cast<int64_t>(t) * hidden_v8;

  if (rms_w == nullptr) {
    for (int i = tid; i < hidden_v8; i += kThreads) {
      float f0[8], f1[8], f2[8], f3[8], fy[8];
      load_vec8_f32<T>(res[i], f0);
      load_vec8_f32<T>(res[hidden_v8 + i], f1);
      load_vec8_f32<T>(res[2 * hidden_v8 + i], f2);
      load_vec8_f32<T>(res[3 * hidden_v8 + i], f3);
  #pragma unroll
      for (int k = 0; k < 8; ++k) {
        fy[k] = p0 * f0[k] + p1 * f1[k] + p2 * f2[k] + p3 * f3[k];
      }
      dst[i] = pack_vec8_f32<T>(fy);
    }
    return;
  }

  // Register cache up to hidden <= 4096 (hidden_v8 <= 512 -> 2 vec8s/thread).
  float reg_y[2][8];
  float local_sq = 0.0f;
  const bool in_reg = (hidden_v8 <= kThreads * 2);
  if (in_reg) {
  #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int i = tid + iter * kThreads;
      if (i < hidden_v8) {
        float f0[8], f1[8], f2[8], f3[8], fy[8];
        load_vec8_f32<T>(res[i], f0);
        load_vec8_f32<T>(res[hidden_v8 + i], f1);
        load_vec8_f32<T>(res[2 * hidden_v8 + i], f2);
        load_vec8_f32<T>(res[3 * hidden_v8 + i], f3);
  #pragma unroll
        for (int k = 0; k < 8; ++k) {
          fy[k] = p0 * f0[k] + p1 * f1[k] + p2 * f2[k] + p3 * f3[k];
        }
        // Round to T cleanly in registers to match eager RMSNorm(T(y)).
        const uint4 yh_v = pack_vec8_f32<T>(fy);
        load_vec8_f32<T>(yh_v, reg_y[iter]);
  #pragma unroll
        for (int k = 0; k < 8; ++k) local_sq += reg_y[iter][k] * reg_y[iter][k];
      }
    }
  } else {
    for (int i = tid; i < hidden_v8; i += kThreads) {
      float f0[8], f1[8], f2[8], f3[8], fy[8];
      load_vec8_f32<T>(res[i], f0);
      load_vec8_f32<T>(res[hidden_v8 + i], f1);
      load_vec8_f32<T>(res[2 * hidden_v8 + i], f2);
      load_vec8_f32<T>(res[3 * hidden_v8 + i], f3);
  #pragma unroll
      for (int k = 0; k < 8; ++k) {
        fy[k] = p0 * f0[k] + p1 * f1[k] + p2 * f2[k] + p3 * f3[k];
      }
      const uint4 yh_v = pack_vec8_f32<T>(fy);
      dst[i] = yh_v;
      load_vec8_f32<T>(yh_v, fy);
  #pragma unroll
      for (int k = 0; k < 8; ++k) local_sq += fy[k] * fy[k];
    }
  }

  for (int off = warpSize / 2; off > 0; off >>= 1) {
    local_sq += __shfl_down(local_sq, off);
  }
  __shared__ float s_w[kThreads / 32];
  if ((tid & 31) == 0) s_w[tid >> 5] = local_sq;
  __syncthreads();
  __shared__ float s_rms;
  if (tid == 0) {
    float tot = 0.0f;
  #pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) tot += s_w[w];
    s_rms = rsqrtf(tot / static_cast<float>(hidden) + rms_eps);
  }
  __syncthreads();
  const float rms = s_rms;

  if (in_reg) {
  #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int i = tid + iter * kThreads;
      if (i < hidden_v8) {
        float gf[8], out_f[8];
        load_vec8_f32<T>(rms_w[i], gf);
  #pragma unroll
        for (int k = 0; k < 8; ++k) out_f[k] = reg_y[iter][k] * rms * gf[k];
        dst[i] = pack_vec8_f32<T>(out_f);
      }
    }
  } else {
    for (int i = tid; i < hidden_v8; i += kThreads) {
      float yf[8], gf[8], out_f[8];
      load_vec8_f32<T>(dst[i], yf);
      load_vec8_f32<T>(rms_w[i], gf);
  #pragma unroll
      for (int k = 0; k < 8; ++k) out_f[k] = yf[k] * rms * gf[k];
      dst[i] = pack_vec8_f32<T>(out_f);
    }
  }
}

template <typename T>
__global__ __launch_bounds__(kThreads) void ihc_head_reduce_vec8_kernel(
    const uint4* __restrict__ res,       // [T, 4, H/8]
    const float* __restrict__ partials,  // [T, 4, 5]
    const float* __restrict__ hc_scale,  // [1] or [4]
    int scale_len,
    const float* __restrict__ hc_base,  // [4]
    uint4* __restrict__ out,            // [T, H/8]
    int hidden_v8, float rms_eps, float hc_eps) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int n = kHc * (hidden_v8 * 8);
  const uint4* r = res + static_cast<int64_t>(t) * kHc * hidden_v8;

  __shared__ float s_sq;
  __shared__ float s_mix[kHc];
  __shared__ float s_pre[kHc];
  if (tid <= kHc) {
    float acc = 0.0f;
  #pragma unroll
    for (int sp = 0; sp < kHc; ++sp) {
      acc += partials[(static_cast<int64_t>(t) * kHc + sp) * (1 + kHc) + tid];
    }
    if (tid == 0)
      s_sq = acc;
    else
      s_mix[tid - 1] = acc;
  }
  __syncthreads();

  if (tid < kHc) {
    const float rsqrt_all = rsqrtf(s_sq / static_cast<float>(n) + rms_eps);
    const float mv = s_mix[tid] * rsqrt_all;
    const float sv = hc_scale[scale_len > 1 ? tid : 0];
    s_pre[tid] = ihc_sigmoidf(mv * sv + hc_base[tid]) + hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  uint4* dst = out + static_cast<int64_t>(t) * hidden_v8;
  for (int i = tid; i < hidden_v8; i += kThreads) {
    float f0[8], f1[8], f2[8], f3[8], fy[8];
    load_vec8_f32<T>(r[i], f0);
    load_vec8_f32<T>(r[hidden_v8 + i], f1);
    load_vec8_f32<T>(r[2 * hidden_v8 + i], f2);
    load_vec8_f32<T>(r[3 * hidden_v8 + i], f3);
  #pragma unroll
    for (int k = 0; k < 8; ++k) {
      fy[k] = p0 * f0[k] + p1 * f1[k] + p2 * f2[k] + p3 * f3[k];
    }
    dst[i] = pack_vec8_f32<T>(fy);
  }
}

#endif  // __HIP__RDNA2__ || !__HIP_DEVICE_COMPILE__

}  // namespace hy4
}  // namespace rdna
}  // namespace vllm

torch::Tensor hy4_ihc_post_rdna2(torch::Tensor const& x,
                                 torch::Tensor const& residual,
                                 torch::Tensor const& post) {
  namespace hy = vllm::rdna::hy4;
  TORCH_CHECK(x.is_cuda() && residual.is_cuda() && post.is_cuda(),
              "hy4_ihc_post_rdna2: tensors must be on GPU");
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && residual.dim() == 3 &&
                  residual.is_contiguous() && residual.size(1) == hy::kHc &&
                  residual.size(0) == x.size(0) &&
                  residual.size(2) == x.size(1),
              "hy4_ihc_post_rdna2: shape mismatch");
  TORCH_CHECK(post.dim() == 2 && post.is_contiguous() &&
                  post.scalar_type() == at::kFloat &&
                  post.size(0) == x.size(0) && post.size(1) == hy::kHc,
              "hy4_ihc_post_rdna2: post must be fp32 [T, 4]");
  TORCH_CHECK(
      x.scalar_type() == residual.scalar_type() &&
          (x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16),
      "hy4_ihc_post_rdna2: x and residual must match (fp16/bf16)");
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const int64_t T = x.size(0), H = x.size(1);
  auto out = torch::empty_like(residual);
  if (T == 0 || H == 0) return out;
  const c10::cuda::OptionalCUDAGuard device_guard(device_of(x));
  hipStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>((H + hy::kThreads - 1) / hy::kThreads),
            static_cast<unsigned>(T));
  if (x.scalar_type() == at::kHalf) {
    hy::ihc_post_kernel<vllm::rdna::Fp16><<<grid, hy::kThreads, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x.data_ptr()),
        reinterpret_cast<const uint16_t*>(residual.data_ptr()),
        post.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()),
        static_cast<int>(H));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    hy::ihc_post_kernel<vllm::rdna::Bf16><<<grid, hy::kThreads, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x.data_ptr()),
        reinterpret_cast<const uint16_t*>(residual.data_ptr()),
        post.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()),
        static_cast<int>(H));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
#else
  TORCH_CHECK(false, "hy4_ihc_post_rdna2 requires gfx1030");
  return torch::empty_like(residual);
#endif
}

std::vector<torch::Tensor> hy4_ihc_boundary_rdna2(
    torch::Tensor const& residual,   // [T, 4, H]
    torch::Tensor const& prev_x,     // [T, H] or empty
    torch::Tensor const& prev_post,  // [T, 4] or empty
    torch::Tensor const& fn,         // [8, 4*H] fp32
    torch::Tensor const& hc_scale,   // [2] fp32
    torch::Tensor const& hc_base,    // [8] fp32
    torch::Tensor const& rms_w,      // [H] or empty
    double rms_eps, double hc_eps, double hc_magnitude) {
  namespace hy = vllm::rdna::hy4;
  TORCH_CHECK(residual.is_cuda() && residual.dim() == 3 &&
                  residual.is_contiguous() && residual.size(1) == hy::kHc,
              "residual must be contiguous [T, 4, H]");
  TORCH_CHECK(residual.scalar_type() == at::kHalf ||
                  residual.scalar_type() == at::kBFloat16,
              "residual must be fp16 or bf16");
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const int64_t T = residual.size(0), H = residual.size(2);
  const bool has_prev = prev_x.defined() && prev_x.numel() > 0;
  const bool has_rms = rms_w.defined() && rms_w.numel() > 0;
  torch::Tensor res_active = has_prev ? torch::empty_like(residual) : residual;
  auto norm_out = torch::empty({T, H}, residual.options());
  auto next_post =
      torch::empty({T, hy::kHc}, residual.options().dtype(at::kFloat));
  if (T == 0 || H == 0) return {res_active, norm_out, next_post};

  const c10::cuda::OptionalCUDAGuard device_guard(device_of(residual));
  hipStream_t stream = at::cuda::getCurrentCUDAStream();

  const uint16_t* px_ptr =
      has_prev ? reinterpret_cast<const uint16_t*>(prev_x.data_ptr()) : nullptr;
  const float* pp_ptr = has_prev ? prev_post.data_ptr<float>() : nullptr;
  uint16_t* ro_ptr =
      has_prev ? reinterpret_cast<uint16_t*>(res_active.data_ptr()) : nullptr;
  const uint16_t* rw_ptr =
      has_rms ? reinterpret_cast<const uint16_t*>(rms_w.data_ptr()) : nullptr;

  auto run = [&]<typename Tag>() {
    const bool vec8_ok =
        ((H & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(residual.data_ptr()) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(res_active.data_ptr()) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(norm_out.data_ptr()) & 15u) == 0u) &&
        (!has_prev ||
         ((reinterpret_cast<uintptr_t>(prev_x.data_ptr()) & 15u) == 0u)) &&
        (!has_rms ||
         ((reinterpret_cast<uintptr_t>(rms_w.data_ptr()) & 15u) == 0u)) &&
        fn.is_contiguous() && fn.scalar_type() == at::kFloat &&
        ((reinterpret_cast<uintptr_t>(fn.data_ptr()) & 15u) == 0u);
    if (vec8_ok) {
      const int hidden_v8 = static_cast<int>(H / 8);
      auto partials = torch::empty({T, hy::kHc, 1 + hy::kMix},
                                   residual.options().dtype(at::kFloat));
      dim3 pgrid(static_cast<unsigned>((T + 1) / 2), hy::kHc);
      hy::ihc_pre_partial_vec8_kernel<Tag, hy::kMix><<<pgrid, 128, 0, stream>>>(
          reinterpret_cast<const uint4*>(residual.data_ptr()),
          reinterpret_cast<const uint4*>(px_ptr), pp_ptr,
          reinterpret_cast<uint4*>(ro_ptr), fn.data_ptr<float>(),
          partials.data_ptr<float>(), static_cast<int>(T), hidden_v8);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      hy::ihc_boundary_reduce_vec8_kernel<Tag>
          <<<static_cast<unsigned>(T), hy::kThreads, 0, stream>>>(
              reinterpret_cast<const uint4*>(res_active.data_ptr()),
              partials.data_ptr<float>(), hc_scale.data_ptr<float>(),
              hc_base.data_ptr<float>(), reinterpret_cast<const uint4*>(rw_ptr),
              next_post.data_ptr<float>(),
              reinterpret_cast<uint4*>(norm_out.data_ptr()), hidden_v8,
              static_cast<float>(rms_eps), static_cast<float>(hc_eps),
              static_cast<float>(hc_magnitude));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }

    const int n = hy::kHc * static_cast<int>(H);
    const int chunk = ((n + hy::kPreSplits - 1) / hy::kPreSplits + 7) & ~7;
    const int splits = std::max(1, (n + chunk - 1) / chunk);
    auto partials = torch::empty({T, splits, 1 + hy::kMix},
                                 residual.options().dtype(at::kFloat));
    dim3 pgrid(static_cast<unsigned>(T), static_cast<unsigned>(splits));
    hy::ihc_pre_partial_kernel<Tag, hy::kMix>
        <<<pgrid, hy::kThreads, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(residual.data_ptr()), px_ptr,
            pp_ptr, ro_ptr, fn.data_ptr<float>(), partials.data_ptr<float>(),
            static_cast<int>(H), chunk);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    hy::ihc_boundary_reduce_kernel<Tag>
        <<<static_cast<unsigned>(T), hy::kThreads, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(res_active.data_ptr()), nullptr,
            partials.data_ptr<float>(), splits, hc_scale.data_ptr<float>(),
            hc_base.data_ptr<float>(), rw_ptr, next_post.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(norm_out.data_ptr()),
            static_cast<int>(H), static_cast<float>(rms_eps),
            static_cast<float>(hc_eps), static_cast<float>(hc_magnitude));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  if (residual.scalar_type() == at::kHalf) {
    run.template operator()<vllm::rdna::Fp16>();
  } else {
    run.template operator()<vllm::rdna::Bf16>();
  }
  return {res_active, norm_out, next_post};
#else
  TORCH_CHECK(false, "hy4_ihc_boundary_rdna2 requires gfx1030");
  return {};
#endif
}

torch::Tensor hy4_ihc_head_rdna2(torch::Tensor const& x,   // [T, 4, H]
                                 torch::Tensor const& fn,  // [4, 4*H] fp32
                                 torch::Tensor const& hc_scale,  // [1] or [4]
                                 torch::Tensor const& hc_base,   // [4] fp32
                                 double rms_eps, double hc_eps) {
  namespace hy = vllm::rdna::hy4;
  TORCH_CHECK(
      x.is_cuda() && x.dim() == 3 && x.is_contiguous() && x.size(1) == hy::kHc,
      "x must be contiguous [T, 4, H]");
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  const int64_t T = x.size(0), H = x.size(2);
  auto out = torch::empty({T, H}, x.options());
  if (T == 0 || H == 0) return out;
  const c10::cuda::OptionalCUDAGuard device_guard(device_of(x));
  hipStream_t stream = at::cuda::getCurrentCUDAStream();
  auto run = [&]<typename Tag>() {
    const bool vec8_ok =
        ((H & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u) &&
        fn.is_contiguous() && fn.scalar_type() == at::kFloat &&
        ((reinterpret_cast<uintptr_t>(fn.data_ptr()) & 15u) == 0u);
    if (vec8_ok) {
      const int hidden_v8 = static_cast<int>(H / 8);
      auto partials = torch::empty({T, hy::kHc, 1 + hy::kHc},
                                   x.options().dtype(at::kFloat));
      dim3 pgrid(static_cast<unsigned>((T + 1) / 2), hy::kHc);
      hy::ihc_pre_partial_vec8_kernel<Tag, hy::kHc><<<pgrid, 128, 0, stream>>>(
          reinterpret_cast<const uint4*>(x.data_ptr()), nullptr, nullptr,
          nullptr, fn.data_ptr<float>(), partials.data_ptr<float>(),
          static_cast<int>(T), hidden_v8);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      hy::ihc_head_reduce_vec8_kernel<Tag>
          <<<static_cast<unsigned>(T), hy::kThreads, 0, stream>>>(
              reinterpret_cast<const uint4*>(x.data_ptr()),
              partials.data_ptr<float>(), hc_scale.data_ptr<float>(),
              static_cast<int>(hc_scale.numel()), hc_base.data_ptr<float>(),
              reinterpret_cast<uint4*>(out.data_ptr()), hidden_v8,
              static_cast<float>(rms_eps), static_cast<float>(hc_eps));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }

    const int n = hy::kHc * static_cast<int>(H);
    const int chunk = ((n + hy::kPreSplits - 1) / hy::kPreSplits + 7) & ~7;
    const int splits = std::max(1, (n + chunk - 1) / chunk);
    auto partials =
        torch::empty({T, splits, 1 + hy::kHc}, x.options().dtype(at::kFloat));
    dim3 pgrid(static_cast<unsigned>(T), static_cast<unsigned>(splits));
    hy::ihc_pre_partial_kernel<Tag, hy::kHc>
        <<<pgrid, hy::kThreads, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x.data_ptr()), nullptr, nullptr,
            nullptr, fn.data_ptr<float>(), partials.data_ptr<float>(),
            static_cast<int>(H), chunk);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    hy::ihc_head_reduce_kernel<Tag>
        <<<static_cast<unsigned>(T), hy::kThreads, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x.data_ptr()), nullptr,
            partials.data_ptr<float>(), splits, hc_scale.data_ptr<float>(),
            static_cast<int>(hc_scale.numel()), hc_base.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(out.data_ptr()), static_cast<int>(H),
            static_cast<float>(rms_eps), static_cast<float>(hc_eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  if (x.scalar_type() == at::kHalf) {
    run.template operator()<vllm::rdna::Fp16>();
  } else {
    run.template operator()<vllm::rdna::Bf16>();
  }
  return out;
#else
  TORCH_CHECK(false, "hy4_ihc_head_rdna2 requires gfx1030");
  return torch::empty({x.size(0), x.size(2)}, x.options());
#endif
}

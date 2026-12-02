#include <cuda_fp16.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <torch/all.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>

namespace vllm {
namespace rdna2_mrope {

// M-RoPE (multi-modal rotary) forward for gfx1030. Port of
// vllm/model_executor/layers/rotary_embedding/mrope.py::_triton_mrope_forward.
//
// One program per token. The rotary pairs are applied to the query and key
// in-place. `cos`/`sin` are [3, num_tokens, rd/2] (the T/H/W sections).
//
// is_neox_style: the rotary pairs are (i, i+rd/2) (split-half). Otherwise the
// pairs are (2i, 2i+1) (GPT-J adjacent).
// is_interleaved: the T/H/W sections are interleaved (cos_offsets % 3).
//
// The two values of a rotary pair live in columns `col` and `col + pair`.
// Batching B heads' loads before any of their stores is worth ~13 % at the
// 2048-token prefill shape (rd=256, n_qh=24): the compiler cannot raise the
// next head's load above the current head's store, both of which go through the
// same __restrict__ base pointer, so the serial pair-by-pair loop keeps one
// load per wave in flight while the memory system wants >= 4.
constexpr int kQBatch = 4;
constexpr int kKVBatch = 2;

template <int B>
__device__ __forceinline__ void rotate_pair_heads(__half* __restrict__ p,
                                                  int col, int pair, int hd,
                                                  int nh, float c, float s) {
  int h = 0;
  for (; h + B <= nh; h += B) {
    float a[B], b[B];
#pragma unroll
    for (int u = 0; u < B; ++u) {
      a[u] = __half2float(p[(long)(h + u) * hd + col]);
      b[u] = __half2float(p[(long)(h + u) * hd + col + pair]);
    }
#pragma unroll
    for (int u = 0; u < B; ++u) {
      p[(long)(h + u) * hd + col] = __float2half(a[u] * c - b[u] * s);
      p[(long)(h + u) * hd + col + pair] = __float2half(b[u] * c + a[u] * s);
    }
  }
  for (; h < nh; ++h) {
    const float a = __half2float(p[(long)h * hd + col]);
    const float b = __half2float(p[(long)h * hd + col + pair]);
    p[(long)h * hd + col] = __float2half(a * c - b * s);
    p[(long)h * hd + col + pair] = __float2half(b * c + a * s);
  }
}

__global__ void mrope_forward_rdna2_kernel(
    __half* __restrict__ q,          // [num_tokens, n_qh * hd]
    __half* __restrict__ k,          // [num_tokens, n_kh * hd]
    const __half* __restrict__ cos,  // [3, num_tokens, rd/2] (stride2 == 1)
    const __half* __restrict__ sin,  // [3, num_tokens, rd/2] (stride2 == 1)
    const int64_t cos_s0, const int64_t cos_s1, const int64_t sin_s0,
    const int64_t sin_s1, const int num_tokens, const int n_qh, const int n_kh,
    const int hd, const int rd, const int sec_t, const int sec_h,
    const int sec_w, const bool is_interleaved, const bool is_neox_style) {
  const int pid = blockIdx.x;
  if (pid >= num_tokens) return;
  const int half_rd = rd >> 1;

  __half* q_ptr = q + (long)pid * n_qh * hd;
  __half* k_ptr = k + (long)pid * n_kh * hd;

  const __half* t_cos = cos + (long)pid * cos_s1;
  const __half* h_cos = t_cos + cos_s0;
  const __half* w_cos = h_cos + cos_s0;
  const __half* t_sin = sin + (long)pid * sin_s1;
  const __half* h_sin = t_sin + sin_s0;
  const __half* w_sin = h_sin + sin_s0;

  const int t_end = sec_t;
  const int h_end = t_end + sec_h;

  for (int i = threadIdx.x; i < half_rd; i += blockDim.x) {
    bool h_mask = false, w_mask = false;
    if (is_interleaved) {
      h_mask = (i % 3 == 1) && (i <= 3 * sec_h);
      w_mask = (i % 3 == 2) && (i <= 3 * sec_w);
    } else {
      h_mask = (t_end <= i) && (i < h_end);
      w_mask = (h_end <= i) && (i < half_rd);
    }
    const bool t_mask = !(h_mask || w_mask);
    const float c = (t_mask ? __half2float(t_cos[i]) : 0.0f) +
                    (h_mask ? __half2float(h_cos[i]) : 0.0f) +
                    (w_mask ? __half2float(w_cos[i]) : 0.0f);
    const float s = (t_mask ? __half2float(t_sin[i]) : 0.0f) +
                    (h_mask ? __half2float(h_sin[i]) : 0.0f) +
                    (w_mask ? __half2float(w_sin[i]) : 0.0f);

    if (is_neox_style) {
      rotate_pair_heads<kQBatch>(q_ptr, i, half_rd, hd, n_qh, c, s);
      rotate_pair_heads<kKVBatch>(k_ptr, i, half_rd, hd, n_kh, c, s);
    } else {
      rotate_pair_heads<kQBatch>(q_ptr, 2 * i, 1, hd, n_qh, c, s);
      rotate_pair_heads<kKVBatch>(k_ptr, 2 * i, 1, hd, n_kh, c, s);
    }
  }
}

}  // namespace rdna2_mrope
}  // namespace vllm

// Host wrapper stays at global scope so the torch_bindings importer resolves
// ::mrope_forward_rdna2 (same pattern as causal_conv1d_rdna2.cu).
void mrope_forward_rdna2(torch::Tensor q, torch::Tensor k, torch::Tensor cos,
                         torch::Tensor sin, int64_t num_tokens, int64_t n_qh,
                         int64_t n_kh, int64_t hd, int64_t rd, int64_t sec_t,
                         int64_t sec_h, int64_t sec_w, bool is_interleaved,
                         bool is_neox_style) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && cos.is_cuda() && sin.is_cuda(),
              "mrope_forward_rdna2: all tensors must be on HIP");
  TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf &&
                  cos.scalar_type() == at::kHalf &&
                  sin.scalar_type() == at::kHalf,
              "mrope_forward_rdna2: fp16 only");
  TORCH_CHECK(q.dim() == 2 && k.dim() == 2, "q/k must be [tokens, heads*hd]");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous(), "q/k must be contiguous");

  const int num_tokens_i = (int)num_tokens;
  const int n_qh_i = (int)n_qh;
  const int n_kh_i = (int)n_kh;
  const int hd_i = (int)hd;
  const int rd_i = (int)rd;
  const int half_rd = rd_i >> 1;
  TORCH_CHECK(rd_i % 2 == 0, "mrope_forward_rdna2: rotary_dim must be even");
  TORCH_CHECK(cos.dim() == 3 && cos.size(0) == 3 &&
                  cos.size(1) == num_tokens_i && cos.size(2) == half_rd &&
                  cos.stride(2) == 1,
              "cos must be [3, num_tokens, rd/2] with stride(2) == 1");
  TORCH_CHECK(sin.dim() == 3 && sin.size(0) == 3 &&
                  sin.size(1) == num_tokens_i && sin.size(2) == half_rd &&
                  sin.stride(2) == 1,
              "sin must be [3, num_tokens, rd/2] with stride(2) == 1");

  const at::cuda::OptionalCUDAGuard guard(device_of(q));
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(num_tokens_i);
  // One block per token; the block strides over the rotary index. One thread
  // per token left the decode step (3 tokens) running 3 live threads on a
  // 72-CU part: 495 us per call against 10 us here, same tensors, back-to-back.
  // VLLM_RDNA_MROPE_BLOCK overrides the block size (1 = the old launch shape).
  const char* block_env = std::getenv("VLLM_RDNA_MROPE_BLOCK");
  int nthreads = ((half_rd + 31) / 32) * 32;
  if (nthreads > 128) nthreads = 128;
  if (nthreads < 1) nthreads = 1;
  if (block_env != nullptr) {
    const int b = std::atoi(block_env);
    if (b > 0) nthreads = b;
  }
  using vllm::rdna2_mrope::mrope_forward_rdna2_kernel;
  // hipify needs the kernel name on the same line as <<<.
  mrope_forward_rdna2_kernel<<<grid, nthreads, 0, stream.stream()>>>(
      reinterpret_cast<__half*>(q.data_ptr()),
      reinterpret_cast<__half*>(k.data_ptr()),
      reinterpret_cast<const __half*>(cos.data_ptr()),
      reinterpret_cast<const __half*>(sin.data_ptr()), cos.stride(0),
      cos.stride(1), sin.stride(0), sin.stride(1), num_tokens_i, n_qh_i, n_kh_i,
      hd_i, rd_i, (int)sec_t, (int)sec_h, (int)sec_w, is_interleaved,
      is_neox_style);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ===========================================================================
// Native HIP replacement for
// vllm/model_executor/layers/fused_qk_norm_rope.py::_fused_qk_rmsnorm_rope_gate_kernel
// ===========================================================================
namespace vllm {
namespace rdna2_mrope {

template <typename T>
__device__ __forceinline__ float qkn_to_f32(T v);

template <>
__device__ __forceinline__ float qkn_to_f32<__half>(__half v) {
  return __half2float(v);
}

template <>
__device__ __forceinline__ float qkn_to_f32<__hip_bfloat16>(__hip_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T qkn_from_f32(float v);

template <>
__device__ __forceinline__ __half qkn_from_f32<__half>(float v) {
  return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __hip_bfloat16
qkn_from_f32<__hip_bfloat16>(float v) {
  return __float2bfloat16(v);
}

__device__ __forceinline__ float qkn_load_f32(const void* ptr, int64_t idx,
                                              int dtype_tag) {
  if (dtype_tag == 0) {
    return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
  }
  if (dtype_tag == 1) {
    return __bfloat162float(reinterpret_cast<const __hip_bfloat16*>(ptr)[idx]);
  }
  return reinterpret_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ float qkn_block_reduce_sum(float v, float* smem) {
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_down(v, o);
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  __syncthreads();
  if (lane == 0) {
    smem[warp] = v;
  }
  __syncthreads();
  if (warp == 0) {
    float s = (lane < num_warps) ? smem[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) {
      s += __shfl_down(s, o);
    }
    if (lane == 0) {
      smem[0] = s;
    }
  }
  __syncthreads();
  return smem[0];
}

template <typename T, typename PosT>
__global__ void fused_qk_rmsnorm_rope_gate_kernel(
    const T* __restrict__ q_gate_ptr, const T* __restrict__ k_ptr,
    T* __restrict__ q_out_ptr, T* __restrict__ k_out_ptr,
    T* __restrict__ gate_out_ptr, const void* __restrict__ q_weight_ptr,
    int qw_tag, const void* __restrict__ k_weight_ptr, int kw_tag,
    const void* __restrict__ cos_sin_cache_ptr, int cache_tag,
    const PosT* __restrict__ positions_ptr, int64_t q_gate_stride_t,
    int64_t k_stride_t, int64_t q_out_stride_t, int64_t k_out_stride_t,
    int64_t gate_out_stride_t, int64_t cache_stride_p,
    int64_t positions_stride_m, int64_t positions_stride_t, int32_t num_q_heads,
    int32_t head_dim, int32_t rotary_dim, float eps, float norm_beta,
    bool has_mrope, int32_t mrope_section_h, int32_t mrope_section_w) {
  __shared__ float smem[32];
  const int64_t token = (int64_t)blockIdx.x;
  const int32_t head = (int32_t)blockIdx.y;
  const bool is_k = head >= num_q_heads;
  const int32_t local_head = is_k ? (head - num_q_heads) : head;

  const T* in_base;
  const void* w_ptr;
  int w_tag;
  T* out_base;
  if (is_k) {
    in_base = k_ptr + token * k_stride_t + (int64_t)local_head * head_dim;
    w_ptr = k_weight_ptr;
    w_tag = kw_tag;
    out_base =
        k_out_ptr + token * k_out_stride_t + (int64_t)local_head * head_dim;
  } else {
    in_base = q_gate_ptr + token * q_gate_stride_t +
              (int64_t)local_head * 2 * head_dim;
    w_ptr = q_weight_ptr;
    w_tag = qw_tag;
    out_base =
        q_out_ptr + token * q_out_stride_t + (int64_t)local_head * head_dim;
  }

  // Fast path: head_dim <= blockDim.x (covers head_dim <= 256 in 1 pass,
  // zero global re-reads for RMSNorm + RoPE).
  __shared__ float s_xn[256];
  const int32_t half_rotary = rotary_dim >> 1;
  const int64_t pos_t = (int64_t)positions_ptr[token * positions_stride_t];
  int64_t pos_h = pos_t;
  int64_t pos_w = pos_t;
  if (has_mrope) {
    pos_h =
        (int64_t)positions_ptr[positions_stride_m + token * positions_stride_t];
    pos_w = (int64_t)
        positions_ptr[2 * positions_stride_m + token * positions_stride_t];
  }

  if (head_dim <= (int32_t)blockDim.x) {
    const int32_t i = (int32_t)threadIdx.x;
    const bool active = i < head_dim;
    const float xv = active ? qkn_to_f32(in_base[i]) : 0.0f;
    const float inv_rms =
        rsqrtf(qkn_block_reduce_sum(xv * xv, smem) / (float)head_dim + eps);
    if (active) {
      const float wv = qkn_load_f32(w_ptr, i, w_tag) + norm_beta;
      const T xn_t = qkn_from_f32<T>(xv * inv_rms * wv);
      if (i >= rotary_dim) {
        out_base[i] = xn_t;
      } else {
        s_xn[i] = qkn_to_f32(xn_t);
      }
      if (!is_k) {
        T* gate_out = gate_out_ptr + token * gate_out_stride_t +
                      (int64_t)local_head * head_dim;
        gate_out[i] = in_base[head_dim + i];
      }
    }
    __syncthreads();
    if (i < half_rotary) {
      const float x1 = s_xn[i];
      const float x2 = s_xn[half_rotary + i];
      int64_t pos = pos_t;
      if (has_mrope) {
        if ((i % 3 == 1) && (i < 3 * mrope_section_h)) {
          pos = pos_h;
        } else if ((i % 3 == 2) && (i < 3 * mrope_section_w)) {
          pos = pos_w;
        }
      }
      const int64_t cache_off = pos * cache_stride_p;
      const float c = qkn_load_f32(cos_sin_cache_ptr, cache_off + i, cache_tag);
      const float s = qkn_load_f32(cos_sin_cache_ptr,
                                   cache_off + half_rotary + i, cache_tag);
      out_base[i] = qkn_from_f32<T>(x1 * c - x2 * s);
      out_base[half_rotary + i] = qkn_from_f32<T>(x2 * c + x1 * s);
    }
    return;
  }

  // General fallback for head_dim > 256.
  float ss = 0.0f;
  for (int32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
    const float xv = qkn_to_f32(in_base[i]);
    ss += xv * xv;
  }
  const float inv_rms =
      rsqrtf(qkn_block_reduce_sum(ss, smem) / (float)head_dim + eps);

  for (int32_t i = rotary_dim + threadIdx.x; i < head_dim; i += blockDim.x) {
    const float xv = qkn_to_f32(in_base[i]);
    const float wv = qkn_load_f32(w_ptr, i, w_tag) + norm_beta;
    out_base[i] = qkn_from_f32<T>(xv * inv_rms * wv);
  }

  for (int32_t i = threadIdx.x; i < half_rotary; i += blockDim.x) {
    const float x1_raw = qkn_to_f32(in_base[i]);
    const float x2_raw = qkn_to_f32(in_base[half_rotary + i]);
    const float w1 = qkn_load_f32(w_ptr, i, w_tag) + norm_beta;
    const float w2 = qkn_load_f32(w_ptr, half_rotary + i, w_tag) + norm_beta;
    const float x1 = qkn_to_f32(qkn_from_f32<T>(x1_raw * inv_rms * w1));
    const float x2 = qkn_to_f32(qkn_from_f32<T>(x2_raw * inv_rms * w2));

    int64_t pos = pos_t;
    if (has_mrope) {
      if ((i % 3 == 1) && (i < 3 * mrope_section_h)) {
        pos = pos_h;
      } else if ((i % 3 == 2) && (i < 3 * mrope_section_w)) {
        pos = pos_w;
      }
    }
    const int64_t cache_off = pos * cache_stride_p;
    const float c = qkn_load_f32(cos_sin_cache_ptr, cache_off + i, cache_tag);
    const float s =
        qkn_load_f32(cos_sin_cache_ptr, cache_off + half_rotary + i, cache_tag);
    out_base[i] = qkn_from_f32<T>(x1 * c - x2 * s);
    out_base[half_rotary + i] = qkn_from_f32<T>(x2 * c + x1 * s);
  }

  if (!is_k) {
    const T* gate_in = in_base + head_dim;
    T* gate_out = gate_out_ptr + token * gate_out_stride_t +
                  (int64_t)local_head * head_dim;
    for (int32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
      gate_out[i] = gate_in[i];
    }
  }
}

static int qkn_dtype_tag(at::ScalarType dt) {
  if (dt == at::kHalf) return 0;
  if (dt == at::kBFloat16) return 1;
  TORCH_CHECK(dt == at::kFloat,
              "fused_qk_rmsnorm_rope_gate_rdna2: fp16/bf16/fp32 expected");
  return 2;
}

}  // namespace rdna2_mrope
}  // namespace vllm

void fused_qk_rmsnorm_rope_gate_rdna2(
    torch::Tensor q_gate, torch::Tensor k, torch::Tensor q_out,
    torch::Tensor k_out, torch::Tensor gate_out, torch::Tensor q_weight,
    torch::Tensor k_weight, torch::Tensor cos_sin_cache,
    torch::Tensor positions, double eps, double norm_beta, int64_t num_q_heads,
    int64_t num_kv_heads, int64_t head_dim, int64_t rotary_dim, bool has_mrope,
    int64_t mrope_section_h, int64_t mrope_section_w) {
  using namespace vllm::rdna2_mrope;
  TORCH_CHECK(q_gate.is_cuda() && k.is_cuda() && q_out.is_cuda() &&
                  k_out.is_cuda() && gate_out.is_cuda() && q_weight.is_cuda() &&
                  k_weight.is_cuda() && cos_sin_cache.is_cuda() &&
                  positions.is_cuda(),
              "fused_qk_rmsnorm_rope_gate_rdna2: tensors must be CUDA");
  TORCH_CHECK(q_gate.scalar_type() == k.scalar_type() &&
                  q_gate.scalar_type() == q_out.scalar_type() &&
                  q_gate.scalar_type() == k_out.scalar_type() &&
                  q_gate.scalar_type() == gate_out.scalar_type(),
              "fused_qk_rmsnorm_rope_gate_rdna2: activation dtypes must match");
  TORCH_CHECK(rotary_dim > 0 && rotary_dim <= head_dim && (rotary_dim % 2 == 0),
              "fused_qk_rmsnorm_rope_gate_rdna2: invalid rotary_dim");

  const int64_t n_tokens = q_gate.size(0);
  const int64_t total_heads = num_q_heads + num_kv_heads;
  if (n_tokens == 0 || total_heads == 0) {
    return;
  }

  const int64_t positions_stride_m = has_mrope ? positions.stride(0) : 0;
  const int64_t positions_stride_t =
      has_mrope ? positions.stride(1) : positions.stride(0);
  const int qw_tag = qkn_dtype_tag(q_weight.scalar_type());
  const int kw_tag = qkn_dtype_tag(k_weight.scalar_type());
  const int cache_tag = qkn_dtype_tag(cos_sin_cache.scalar_type());

  int threads = 32;
  while (threads < head_dim && threads < 256) {
    threads <<= 1;
  }
  const dim3 grid((unsigned)n_tokens, (unsigned)total_heads);
  const at::cuda::OptionalCUDAGuard guard(device_of(q_gate));
  auto stream = at::cuda::getCurrentCUDAStream();

  auto launch = [&](auto type_tag, auto pos_tag) {
    using T = decltype(type_tag);
    using PosT = decltype(pos_tag);
    fused_qk_rmsnorm_rope_gate_kernel<T, PosT>
        <<<grid, (unsigned)threads, 0, stream.stream()>>>(
            reinterpret_cast<const T*>(q_gate.data_ptr()),
            reinterpret_cast<const T*>(k.data_ptr()),
            reinterpret_cast<T*>(q_out.data_ptr()),
            reinterpret_cast<T*>(k_out.data_ptr()),
            reinterpret_cast<T*>(gate_out.data_ptr()), q_weight.data_ptr(),
            qw_tag, k_weight.data_ptr(), kw_tag, cos_sin_cache.data_ptr(),
            cache_tag, positions.data_ptr<PosT>(), q_gate.stride(0),
            k.stride(0), q_out.stride(0), k_out.stride(0), gate_out.stride(0),
            cos_sin_cache.stride(0), positions_stride_m, positions_stride_t,
            (int32_t)num_q_heads, (int32_t)head_dim, (int32_t)rotary_dim,
            (float)eps, (float)norm_beta, has_mrope, (int32_t)mrope_section_h,
            (int32_t)mrope_section_w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };

  if (q_gate.scalar_type() == at::kHalf) {
    if (positions.scalar_type() == at::kInt) {
      launch(__half{}, int32_t{});
    } else {
      TORCH_CHECK(positions.scalar_type() == at::kLong,
                  "fused_qk_rmsnorm_rope_gate_rdna2: positions int32/int64");
      launch(__half{}, int64_t{});
    }
  } else {
    TORCH_CHECK(q_gate.scalar_type() == at::kBFloat16,
                "fused_qk_rmsnorm_rope_gate_rdna2: fp16/bf16 only");
    if (positions.scalar_type() == at::kInt) {
      launch(__hip_bfloat16{}, int32_t{});
    } else {
      TORCH_CHECK(positions.scalar_type() == at::kLong,
                  "fused_qk_rmsnorm_rope_gate_rdna2: positions int32/int64");
      launch(__hip_bfloat16{}, int64_t{});
    }
  }
}

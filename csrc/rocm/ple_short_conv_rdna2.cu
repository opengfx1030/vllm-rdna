// T49 — Dilated PLE short-conv (depthwise) for Qwen3.8-Flash-Next on gfx1030.
//
// The PLE block on a PLE-layer (1-indexed layer in ``ple_layer_ids``)
// inserts a depthwise dilated 1D conv between the multi-stream combine
// and the next HC mix. The Triton/``F.conv1d`` reference path lives in
// ``_short_conv_dilated_decode_batched`` and
// ``_short_conv_dilated_prefill_batched`` of
// ``vllm/models/qwen4_exp/amd/ple_layer.py``; both share the same
// underlying math:
//
//     history[b, d, :] = [initial_state[b, d, :], x[b, d, :]]   // state_len +
//     L out[b, d, t]     = silu( sum_{k=0}^{K-1} w[d, k] * history[b, d, k*D +
//     t] ) new_state[b, d, i] = history[b, d, L + i]                 // last
//     state_len
//
// where D is the dilation (``short_conv_dilation``) and K = D + state_len
// + 1 (the dilated kernel spans state_len * D + 1 taps).
//
// We collapse the per-channel work to one program per (request, channel
// block of CH_TILE channels); each thread within a CTA streams one
// channel. Channels are independent (depthwise conv1d).
//
// Opt-in: VLLM_RDNA_PLE_CONV_HIP=1 + on_gfx10x() in the Python dispatcher.
// Default off (torch F.conv1d fallback) until the HIP path is verified
// end-to-end.

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <type_traits>

namespace {

__device__ __forceinline__ half silu_h(half x) {
  float f = __half2float(x);
  return __float2half(f / (1.f + __expf(-f)));
}

// ---------------------------------------------------------------------------
// ple_short_conv_decode_rdna2:
//   x:            [B, D] fp16 (current step activations)
//   conv_state:   [num_lines, D, state_len] fp16, in-place updated
//   weight:       [D, K] fp16 (the dilated conv weights)
//   bias:         [D]   fp16 (optional)
//   out:          [B, D] fp16
//   state_idx:    [B]   int32 (per-batch slot in conv_state)
//   has_init:     [B]   uint8/bool (per-batch use cached state)
//   silu:         bool
//   dilation:     int32 (>= 1)
//   state_len:    int32 (K - dilation)
//   null_block:   int32 (rows whose state_idx == null_block write 0, leave
//   state)
// ---------------------------------------------------------------------------

__global__ void ple_short_conv_decode_kernel(
    const half* __restrict__ x, half* __restrict__ conv_state,
    const half* __restrict__ weight, const half* __restrict__ bias,
    half* __restrict__ out, const int32_t* __restrict__ state_idx,
    const uint8_t* __restrict__ has_init, int B, int D, int K, int state_len,
    int dilation, bool silu, int null_block) {
  const int b = blockIdx.x;
  const int d = blockIdx.y * blockDim.x + threadIdx.x;
  if (b >= B || d >= D) return;

  const int slot = state_idx[b];
  const bool valid = slot != null_block;
  const int safe_slot = max(slot, 0);
  const bool use_init = valid && (has_init == nullptr || has_init[b] != 0);

  // history[d, k] for k in [0..K): prefer cached state for first state_len,
  // then x for the last dilation taps.
  half history_buf[64];  // K up to 64 (state_len + dilation + 1)
  if (K > 64) {
    // Should not happen for Qwen4Exp PLE; bail by writing zero output.
    if (valid) out[b * D + d] = __float2half(0.f);
    return;
  }

  // Load state into history[0..state_len)
  if (state_len > 0 && use_init) {
    const half* st =
        conv_state + (size_t)safe_slot * D * state_len + (size_t)d * state_len;
#pragma unroll
    for (int i = 0; i < state_len; i++) {
      history_buf[i] = st[i];
    }
  } else {
#pragma unroll
    for (int i = 0; i < 64; i++) history_buf[i] = __float2half(0.f);
  }
  // Load x[d] into history[state_len] (single new token)
  history_buf[state_len] = x[b * D + d];

  // Convolution: sum_{k=0..K-1} w[d, k] * history_buf[k * dilation]
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < 64; k++) {
    if (k < K) {
      acc += __half2float(weight[d * K + k]) *
             __half2float(history_buf[k * dilation]);
    }
  }
  if (bias != nullptr) acc += __half2float(bias[d]);
  if (silu) acc = acc / (1.f + __expf(-acc));

  if (valid) out[b * D + d] = __float2half(acc);

  // Write next state: history_buf[state_len..K) (the most recent
  // state_len + 1 taps), shifted to keep only the last state_len.
  // Simpler: shift left by dilation (the model's expected behaviour
  // mirrors causal_conv1d_update: drop the oldest ``dilation`` taps,
  // append the new tap).
  if (valid && state_len > 0) {
    half* st =
        conv_state + (size_t)safe_slot * D * state_len + (size_t)d * state_len;
    // Left-shift by ``dilation`` (the PLE dilated conv emits
    // ``state_len / dilation`` new state rows per step in the
    // eager path, but the conv_state only has state_len slots, so
    // we keep the last state_len taps).
    for (int i = 0; i < state_len; i++) {
      int src = i + dilation;
      half v = (src <= state_len) ? history_buf[src] : history_buf[state_len];
      st[i] = v;
    }
  }
}

void ple_short_conv_decode(const at::Tensor& x, at::Tensor& conv_state,
                           const at::Tensor& weight,
                           const std::optional<at::Tensor>& bias,
                           at::Tensor& out, const at::Tensor& state_idx,
                           const std::optional<at::Tensor>& has_init,
                           int64_t dilation, int64_t state_len, bool silu,
                           int64_t null_block) {
  TORCH_CHECK(x.is_cuda() && conv_state.is_cuda() && weight.is_cuda(),
              "ple_short_conv_decode_rdna2: tensors on HIP/CUDA");
  TORCH_CHECK(x.scalar_type() == at::kHalf, "fp16 only");
  TORCH_CHECK(conv_state.scalar_type() == at::kHalf, "conv_state fp16 only");
  TORCH_CHECK(weight.scalar_type() == at::kHalf, "weight fp16 only");
  TORCH_CHECK(out.scalar_type() == at::kHalf, "out fp16 only");
  TORCH_CHECK(x.dim() == 2, "x must be [B, D]");
  TORCH_CHECK(weight.dim() == 2, "weight must be [D, K]");
  const int B = x.size(0);
  const int D = x.size(1);
  const int K = weight.size(1);
  TORCH_CHECK(weight.size(0) == D, "weight.size(0) must equal D");
  TORCH_CHECK(K == state_len + dilation + 1,
              "K must equal state_len + dilation + 1");
  TORCH_CHECK(K <= 64, "K must be <= 64");
  TORCH_CHECK(conv_state.size(2) == state_len,
              "conv_state.size(2) must equal state_len");
  TORCH_CHECK(state_idx.scalar_type() == at::kInt, "state_idx int32");
  const at::cuda::OptionalCUDAGuard guard(x.device());

  const int TPB = 64;
  dim3 grid(B, (D + TPB - 1) / TPB);
  ple_short_conv_decode_kernel<<<grid, TPB>>>(
      reinterpret_cast<const half*>(x.const_data_ptr()),
      reinterpret_cast<half*>(conv_state.mutable_data_ptr()),
      reinterpret_cast<const half*>(weight.const_data_ptr()),
      bias.has_value() ? reinterpret_cast<const half*>(bias->const_data_ptr())
                       : nullptr,
      reinterpret_cast<half*>(out.mutable_data_ptr()),
      state_idx.const_data_ptr<int32_t>(),
      has_init.has_value() ? has_init->const_data_ptr<uint8_t>() : nullptr, B,
      D, K, (int)state_len, (int)dilation, silu, (int)null_block);
}

// ---------------------------------------------------------------------------
// ple_short_conv_prefill_rdna2:
//   x_packed:     [B, D, max_len]   fp16 (input tokens, padded with 0)
//   initial_state:[B, D, state_len] fp16 (cached state, or 0)
//   weight:       [D, K]            fp16
//   bias:         [D]               fp16 (optional)
//   out:          [B, D, max_len]   fp16
//   lengths:      [B]               int32 (true length per request; padded
//                                  positions are dropped via valid_mask)
//   valid_state:  [B]               uint8/bool (use cached state vs zero)
//   silu, dilation, state_len, null_block as above
// ---------------------------------------------------------------------------

__global__ void ple_short_conv_prefill_kernel(
    const half* __restrict__ x_packed, const half* __restrict__ init_state,
    const half* __restrict__ weight, const half* __restrict__ bias,
    half* __restrict__ out, const int32_t* __restrict__ lengths,
    const uint8_t* __restrict__ valid_state, int B, int D, int K, int state_len,
    int max_len, int dilation, bool silu, int null_block_slot) {
  // One program per (request, channel); each thread does one channel.
  // For each output position t in [0, max_len):
  //   history[d, i] = (i < state_len) ? init_state[d, i] : x_packed[d, i -
  //   state_len] out[d, t]     = silu( sum_k w[d, k] * history[d, k * dilation
  //   + t] )
  //
  // We unroll K taps (K up to 64).
  const int b = blockIdx.x;
  const int d = blockIdx.y * blockDim.x + threadIdx.x;
  if (b >= B || d >= D) return;

  const bool vstate = valid_state == nullptr || valid_state[b] != 0;
  const int L = lengths[b];

  // History for one channel: in registers.
  // Index convention: history[i] where i in [0, K * dilation).
  // taps covered: dilation * k for k in [0..K-1].
  // For position t: tap value is history[k * dilation + t].

  float acc[128];  // max_len up to 128
#pragma unroll 1
  for (int t = 0; t < 128; t++) {
    if (t < max_len) acc[t] = 0.f;
  }

#pragma unroll
  for (int k = 0; k < 64; k++) {
    if (k >= K) break;
    // Index in history buffer for tap k of position t:
    //   idx = k * dilation + t
    // Equivalent: history[k * dilation + t] for each t in [0, max_len).
    float w_k = __half2float(weight[d * K + k]);

    // We'll contribute w_k * history[k * dilation + t] to acc[t].
    // Read history for k in [k * dilation, k * dilation + max_len).
    // History layout: init_state for [0..state_len), then x_packed
    // for [state_len..state_len + max_len) (== K * dilation for the
    // largest tap).
    const int base_idx = k * dilation;
#pragma unroll
    for (int t = 0; t < 128; t++) {
      if (t >= max_len) break;
      const int idx = base_idx + t;
      float h = 0.f;
      if (idx < state_len) {
        if (vstate)
          h = __half2float(init_state[b * D * state_len + d * state_len + idx]);
      } else {
        const int xt = idx - state_len;
        if (xt < max_len) {
          h = __half2float(x_packed[b * D * max_len + d * max_len + xt]);
        }
      }
      acc[t] += w_k * h;
    }
  }

#pragma unroll
  for (int t = 0; t < 128; t++) {
    if (t < max_len) {
      float v = acc[t];
      if (bias != nullptr) v += __half2float(bias[d]);
      if (silu) v = v / (1.f + __expf(-v));
      // Mask out positions >= L (pad tokens).
      if (t >= L) v = 0.f;
      out[b * D * max_len + d * max_len + t] = __float2half(v);
    }
  }
}

void ple_short_conv_prefill(const at::Tensor& x_packed,
                            const at::Tensor& init_state,
                            const at::Tensor& weight,
                            const std::optional<at::Tensor>& bias,
                            at::Tensor& out, const at::Tensor& lengths,
                            const std::optional<at::Tensor>& valid_state,
                            int64_t dilation, int64_t state_len, bool silu) {
  TORCH_CHECK(x_packed.is_cuda(), "x_packed on HIP/CUDA");
  TORCH_CHECK(x_packed.dim() == 3, "x_packed must be [B, D, max_len]");
  TORCH_CHECK(x_packed.scalar_type() == at::kHalf, "fp16 only");
  TORCH_CHECK(init_state.scalar_type() == at::kHalf, "init_state fp16");
  TORCH_CHECK(weight.scalar_type() == at::kHalf, "weight fp16");
  TORCH_CHECK(out.scalar_type() == at::kHalf, "out fp16");
  TORCH_CHECK(lengths.scalar_type() == at::kInt, "lengths int32 only");
  const int B = x_packed.size(0);
  const int D = x_packed.size(1);
  const int max_len = x_packed.size(2);
  const int K = weight.size(1);
  TORCH_CHECK(K == state_len + dilation + 1,
              "K must equal state_len + dilation + 1");
  TORCH_CHECK(K <= 64, "K must be <= 64");
  TORCH_CHECK(max_len <= 128, "max_len must be <= 128 (per-CTA channel tiles)");
  TORCH_CHECK(init_state.size(2) == state_len,
              "init_state.size(2) must equal state_len");
  const at::cuda::OptionalCUDAGuard guard(x_packed.device());

  const int TPB = 64;
  dim3 grid(B, (D + TPB - 1) / TPB);
  ple_short_conv_prefill_kernel<<<grid, TPB>>>(
      reinterpret_cast<const half*>(x_packed.const_data_ptr()),
      reinterpret_cast<const half*>(init_state.const_data_ptr()),
      reinterpret_cast<const half*>(weight.const_data_ptr()),
      bias.has_value() ? reinterpret_cast<const half*>(bias->const_data_ptr())
                       : nullptr,
      reinterpret_cast<half*>(out.mutable_data_ptr()),
      lengths.const_data_ptr<int32_t>(),
      valid_state.has_value() ? valid_state->const_data_ptr<uint8_t>()
                              : nullptr,
      B, D, K, (int)state_len, max_len, (int)dilation, silu,
      /*null_block_slot=*/-1);
}

}  // namespace

// ---------------------------------------------------------------------------
// Public host wrappers.
// ---------------------------------------------------------------------------

void ple_short_conv_decode_rdna2(
    torch::Tensor x,           // [B, D] fp16
    torch::Tensor conv_state,  // [num_lines, D, state_len] fp16 (in-place)
    torch::Tensor weight,      // [D, K] fp16
    std::optional<at::Tensor> bias,      // [D] fp16 or undefined
    torch::Tensor out,                   // [B, D] fp16
    torch::Tensor state_idx,             // [B] int32
    std::optional<at::Tensor> has_init,  // [B] uint8 or undefined
    int64_t dilation, int64_t state_len, bool silu, int64_t null_block) {
  ple_short_conv_decode(x, conv_state, weight, bias, out, state_idx, has_init,
                        dilation, state_len, silu, null_block);
}

void ple_short_conv_prefill_rdna2(
    torch::Tensor x_packed,                 // [B, D, max_len] fp16
    torch::Tensor init_state,               // [B, D, state_len] fp16
    torch::Tensor weight,                   // [D, K] fp16
    std::optional<at::Tensor> bias,         // [D] fp16 or undefined
    torch::Tensor out,                      // [B, D, max_len] fp16
    torch::Tensor lengths,                  // [B] int32
    std::optional<at::Tensor> valid_state,  // [B] uint8 or undefined
    int64_t dilation, int64_t state_len, bool silu) {
  ple_short_conv_prefill(x_packed, init_state, weight, bias, out, lengths,
                         valid_state, dilation, state_len, silu);
}

// ===========================================================================
// Native HIP replacements for vllm/models/qwen4_exp/common/ops/ple.py:
//   - ple_ngram_ids_rdna2  (_ple_ngram_ids_kernel)
//   - ple_gate_rdna2       (_ple_gate_kernel)
//   - ple_conv_rdna2       (_ple_conv_kernel + _ple_conv_writeback_kernel)
// ===========================================================================
namespace vllm {
namespace rdna2_ple {

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
  return __half2float(v);
}

template <>
__device__ __forceinline__ float to_f32<__hip_bfloat16>(__hip_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
  return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __hip_bfloat16 from_f32<__hip_bfloat16>(float v) {
  return __float2bfloat16(v);
}

__device__ __forceinline__ float load_weight_f32(const void* ptr, int64_t idx,
                                                 int dtype_tag) {
  if (dtype_tag == 0) {
    return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
  }
  if (dtype_tag == 1) {
    return __bfloat162float(reinterpret_cast<const __hip_bfloat16*>(ptr)[idx]);
  }
  return reinterpret_cast<const float*>(ptr)[idx];
}

__device__ __forceinline__ int64_t load_index_i64(const void* ptr, int64_t idx,
                                                  bool is_i64) {
  if (is_i64) {
    return reinterpret_cast<const int64_t*>(ptr)[idx];
  }
  return static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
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

// ---------------------------------------------------------------------------
// ple_ngram_ids_kernel
// ---------------------------------------------------------------------------
__global__ void ple_ngram_ids_kernel(
    const void* __restrict__ input_ids_ptr, bool ids_is_i64,
    const int32_t* __restrict__ qsl_ptr, const void* __restrict__ ctx_ptr,
    bool ctx_is_i64, const int64_t* __restrict__ multipliers_ptr,
    const int64_t* __restrict__ sizes_ptr,
    const int64_t* __restrict__ offsets_ptr, int64_t* __restrict__ out_ptr,
    int64_t num_tokens, int32_t num_reqs, int64_t eos_token_id, int32_t ctx_len,
    int32_t heads_per_ngram) {
  const int32_t ngram_heads = ctx_len * heads_per_ngram;
  const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total = num_tokens * (int64_t)ngram_heads;
  if (tid >= total) {
    return;
  }
  const int64_t tok = tid / ngram_heads;
  const int32_t g = (int32_t)(tid % ngram_heads);

  // Binary search request boundaries in qsl[0..num_reqs].
  int32_t lo = 1;
  int32_t hi = num_reqs + 1;
  while (lo < hi) {
    const int32_t mid = (lo + hi) >> 1;
    if (mid <= num_reqs && qsl_ptr[mid] <= tok) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const int32_t req = (lo - 1 < num_reqs) ? (lo - 1) : (num_reqs - 1);
  const int64_t req_start = (int64_t)qsl_ptr[req];
  const int64_t chunk_pos = tok - req_start;

  const int64_t current_token = load_index_i64(input_ids_ptr, tok, ids_is_i64);
  uint64_t mixed = (uint64_t)current_token * (uint64_t)multipliers_ptr[0];
  const int32_t ngram_order = g / heads_per_ngram + 2;

  bool crossed = false;
  for (int32_t shift = 1; shift <= ctx_len; ++shift) {
    const bool in_step = chunk_pos >= shift;
    int64_t candidate;
    if (in_step) {
      candidate = load_index_i64(input_ids_ptr, tok - shift, ids_is_i64);
    } else {
      const int64_t ctx_col = (int64_t)ctx_len - shift + chunk_pos;
      candidate =
          load_index_i64(ctx_ptr, (int64_t)req * ctx_len + ctx_col, ctx_is_i64);
    }
    if (crossed) {
      candidate = eos_token_id;
    }
    crossed = crossed || (candidate == eos_token_id);
    if (ngram_order > shift) {
      const uint64_t term =
          (uint64_t)candidate * (uint64_t)multipliers_ptr[shift];
      mixed ^= term;
    }
  }

  const int64_t sz = sizes_ptr[g];
  int64_t rem = static_cast<int64_t>(mixed) % sz;
  if (rem < 0) {
    rem += sz;
  }
  out_ptr[tid] = rem + offsets_ptr[g];
}

// ---------------------------------------------------------------------------
// ple_gate_kernel: 1 CTA per (token t, stream s)
// Vectorized 128-bit (uint4 = 8 x fp16/bf16) fast path when H % 8 == 0 and
// H <= 4096 (up to 2 uint4 chunks per thread at blockDim.x=256, zero register
// spilling), plus a general scalar fallback for arbitrary H / unaligned rows.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void ple_gate_vec8_kernel(
    const T* __restrict__ key_ptr, const T* __restrict__ value_ptr,
    const T* __restrict__ hidden_ptr, const void* __restrict__ nk_ptr,
    const void* __restrict__ nq_ptr, const void* __restrict__ ncw_ptr,
    int w_dtype_tag, T* __restrict__ gated_ptr, T* __restrict__ normed_ptr,
    int64_t key_rs, int64_t value_rs, float eps, int32_t H, int32_t HC) {
  __shared__ float smem[32];
  const int64_t t = (int64_t)blockIdx.x;
  const int64_t s = (int64_t)blockIdx.y;
  const int64_t s_off = s * H;
  const int64_t t_hc_h = t * HC * H + s_off;
  const uint4* k_row =
      reinterpret_cast<const uint4*>(key_ptr + t * key_rs + s_off);
  const uint4* q_row = reinterpret_cast<const uint4*>(hidden_ptr + t_hc_h);
  const uint4* v_row = reinterpret_cast<const uint4*>(value_ptr + t * value_rs);
  uint4* gated_row = reinterpret_cast<uint4*>(gated_ptr + t_hc_h);
  uint4* normed_row = reinterpret_cast<uint4*>(normed_ptr + t_hc_h);

  const int32_t nvec = H >> 3;
  const int32_t tid = (int32_t)threadIdx.x;
  const int32_t tid1 = tid + (int32_t)blockDim.x;
  const bool a0 = tid < nvec;
  const bool a1 = tid1 < nvec;

  union U8 {
    uint4 u4;
    T v[8];
  };
  U8 k0, k1, q0, q1;
  float k2 = 0.0f;
  float q2 = 0.0f;
  if (a0) {
    k0.u4 = k_row[tid];
    q0.u4 = q_row[tid];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float kv = to_f32(k0.v[u]);
      const float qv = to_f32(q0.v[u]);
      k2 += kv * kv;
      q2 += qv * qv;
    }
  }
  if (a1) {
    k1.u4 = k_row[tid1];
    q1.u4 = q_row[tid1];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float kv = to_f32(k1.v[u]);
      const float qv = to_f32(q1.v[u]);
      k2 += kv * kv;
      q2 += qv * qv;
    }
  }
  const float inv_k = rsqrtf(block_reduce_sum(k2, smem) / (float)H + eps);
  const float inv_q = rsqrtf(block_reduce_sum(q2, smem) / (float)H + eps);

  float dot = 0.0f;
  if (a0) {
    const int64_t base = s_off + (int64_t)tid * 8;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float nk = load_weight_f32(nk_ptr, base + u, w_dtype_tag);
      const float nq = load_weight_f32(nq_ptr, base + u, w_dtype_tag);
      const T k_n = from_f32<T>(to_f32(k0.v[u]) * inv_k * (1.0f + nk));
      const T q_n = from_f32<T>(to_f32(q0.v[u]) * inv_q * (1.0f + nq));
      const T prod = from_f32<T>(to_f32(k_n) * to_f32(q_n));
      dot += to_f32(prod);
    }
  }
  if (a1) {
    const int64_t base = s_off + (int64_t)tid1 * 8;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float nk = load_weight_f32(nk_ptr, base + u, w_dtype_tag);
      const float nq = load_weight_f32(nq_ptr, base + u, w_dtype_tag);
      const T k_n = from_f32<T>(to_f32(k1.v[u]) * inv_k * (1.0f + nk));
      const T q_n = from_f32<T>(to_f32(q1.v[u]) * inv_q * (1.0f + nq));
      const T prod = from_f32<T>(to_f32(k_n) * to_f32(q_n));
      dot += to_f32(prod);
    }
  }
  float dot_sum = block_reduce_sum(dot, smem);
  dot_sum = to_f32(from_f32<T>(dot_sum));
  const float d = to_f32(from_f32<T>(dot_sum / sqrtf((float)H)));
  const float sign = (d < 0.0f) ? -1.0f : ((d > 0.0f) ? 1.0f : 0.0f);
  const float mag = to_f32(from_f32<T>(sqrtf(fmaxf(fabsf(d), 1e-6f))));
  const float sm = sign * mag;
  const float g = to_f32(from_f32<T>(1.0f / (1.0f + expf(-sm))));

  float g2 = 0.0f;
  if (a0) {
    U8 v0;
    v0.u4 = v_row[tid];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const T gv = from_f32<T>(g * to_f32(v0.v[u]));
      k0.v[u] = gv;
      const float gf = to_f32(gv);
      g2 += gf * gf;
    }
    gated_row[tid] = k0.u4;
  }
  if (a1) {
    U8 v1;
    v1.u4 = v_row[tid1];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const T gv = from_f32<T>(g * to_f32(v1.v[u]));
      k1.v[u] = gv;
      const float gf = to_f32(gv);
      g2 += gf * gf;
    }
    gated_row[tid1] = k1.u4;
  }
  const float inv_g = rsqrtf(block_reduce_sum(g2, smem) / (float)H + eps);
  if (a0) {
    const int64_t base = s_off + (int64_t)tid * 8;
    U8 out0;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float ncw = load_weight_f32(ncw_ptr, base + u, w_dtype_tag);
      out0.v[u] = from_f32<T>(to_f32(k0.v[u]) * inv_g * (1.0f + ncw));
    }
    normed_row[tid] = out0.u4;
  }
  if (a1) {
    const int64_t base = s_off + (int64_t)tid1 * 8;
    U8 out1;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float ncw = load_weight_f32(ncw_ptr, base + u, w_dtype_tag);
      out1.v[u] = from_f32<T>(to_f32(k1.v[u]) * inv_g * (1.0f + ncw));
    }
    normed_row[tid1] = out1.u4;
  }
}

template <typename T>
__global__ void ple_gate_kernel(
    const T* __restrict__ key_ptr, const T* __restrict__ value_ptr,
    const T* __restrict__ hidden_ptr, const void* __restrict__ nk_ptr,
    const void* __restrict__ nq_ptr, const void* __restrict__ ncw_ptr,
    int w_dtype_tag, T* __restrict__ gated_ptr, T* __restrict__ normed_ptr,
    int64_t key_rs, int64_t value_rs, float eps, int32_t H, int32_t HC) {
  __shared__ float smem[32];
  const int64_t t = (int64_t)blockIdx.x;
  const int64_t s = (int64_t)blockIdx.y;
  const int64_t s_off = s * H;
  const int64_t t_hc_h = t * HC * H + s_off;
  const T* k_row = key_ptr + t * key_rs + s_off;
  const T* q_row = hidden_ptr + t_hc_h;
  const T* v_row = value_ptr + t * value_rs;
  T* gated_row = gated_ptr + t_hc_h;
  T* normed_row = normed_ptr + t_hc_h;

  float k2 = 0.0f;
  float q2 = 0.0f;
  for (int32_t i = threadIdx.x; i < H; i += blockDim.x) {
    const float kv = to_f32(k_row[i]);
    const float qv = to_f32(q_row[i]);
    k2 += kv * kv;
    q2 += qv * qv;
  }
  const float inv_k = rsqrtf(block_reduce_sum(k2, smem) / (float)H + eps);
  const float inv_q = rsqrtf(block_reduce_sum(q2, smem) / (float)H + eps);

  float dot = 0.0f;
  for (int32_t i = threadIdx.x; i < H; i += blockDim.x) {
    const float kv = to_f32(k_row[i]);
    const float qv = to_f32(q_row[i]);
    const float nk = load_weight_f32(nk_ptr, s_off + i, w_dtype_tag);
    const float nq = load_weight_f32(nq_ptr, s_off + i, w_dtype_tag);
    const T k_n = from_f32<T>(kv * inv_k * (1.0f + nk));
    const T q_n = from_f32<T>(qv * inv_q * (1.0f + nq));
    const T prod = from_f32<T>(to_f32(k_n) * to_f32(q_n));
    dot += to_f32(prod);
  }
  float dot_sum = block_reduce_sum(dot, smem);
  dot_sum = to_f32(from_f32<T>(dot_sum));
  const float d = to_f32(from_f32<T>(dot_sum / sqrtf((float)H)));
  const float sign = (d < 0.0f) ? -1.0f : ((d > 0.0f) ? 1.0f : 0.0f);
  const float mag = to_f32(from_f32<T>(sqrtf(fmaxf(fabsf(d), 1e-6f))));
  const float sm = sign * mag;
  const float g = to_f32(from_f32<T>(1.0f / (1.0f + expf(-sm))));

  float g2 = 0.0f;
  for (int32_t i = threadIdx.x; i < H; i += blockDim.x) {
    const float vv = to_f32(v_row[i]);
    const T gv = from_f32<T>(g * vv);
    gated_row[i] = gv;
    const float gf = to_f32(gv);
    g2 += gf * gf;
  }
  const float inv_g = rsqrtf(block_reduce_sum(g2, smem) / (float)H + eps);
  for (int32_t i = threadIdx.x; i < H; i += blockDim.x) {
    const float gf = to_f32(gated_row[i]);
    const float ncw = load_weight_f32(ncw_ptr, s_off + i, w_dtype_tag);
    normed_row[i] = from_f32<T>(gf * inv_g * (1.0f + ncw));
  }
}

// ---------------------------------------------------------------------------
// ple_conv_fwd_kernel + ple_conv_writeback_kernel
// mode_id: 0 = decode, 1 = spec, 2 = prefill
// ---------------------------------------------------------------------------
template <typename T, int kMode>
__global__ void ple_conv_fwd_kernel(
    const T* __restrict__ x_ptr, T* __restrict__ state_ptr,
    const T* __restrict__ w_ptr, T* __restrict__ residual_ptr,
    const T* __restrict__ outer_residual_ptr,
    const void* __restrict__ state_idx_ptr, bool state_idx_is_i64,
    const int32_t* __restrict__ qsl_ptr,
    const int32_t* __restrict__ num_acc_ptr,
    const uint8_t* __restrict__ has_init_ptr, int64_t has_init_stride,
    const void* __restrict__ token_idx_ptr, bool token_idx_is_i64,
    int32_t num_reqs, int64_t state_idx_stride, int64_t state_bs,
    int64_t state_ws, int64_t state_cs, int32_t C, int32_t state_len,
    int32_t dilation, int32_t kernel_size, int32_t spec_query_len,
    int64_t null_state_id) {
  const int32_t t = (int32_t)blockIdx.x;
  const int32_t c = (int32_t)blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= C) {
    return;
  }

  const int64_t output_t =
      (token_idx_ptr != nullptr)
          ? load_index_i64(token_idx_ptr, t, token_idx_is_i64)
          : (int64_t)t;

  int32_t r;
  int32_t q_start;
  int32_t j;
  int32_t slot_off;
  bool in_range;
  if constexpr (kMode == 0) {
    r = t;
    q_start = t;
    j = 0;
    slot_off = 0;
    in_range = true;
  } else {
    int32_t lo = 1;
    int32_t hi = num_reqs + 1;
    while (lo < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (mid <= num_reqs && qsl_ptr[mid] <= t) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    r = (lo - 1 < num_reqs) ? (lo - 1) : (num_reqs - 1);
    q_start = qsl_ptr[r];
    j = t - q_start;
    const int32_t total_real = qsl_ptr[num_reqs];
    in_range = (t < total_real);
    if constexpr (kMode == 1) {
      const int32_t num_acc = num_acc_ptr[r];
      int32_t off = num_acc - 1;
      if (off < 0) off = 0;
      if (off > spec_query_len - 1) off = spec_query_len - 1;
      slot_off = off;
    } else {
      slot_off = 0;
    }
  }

  const int64_t sid = load_index_i64(
      state_idx_ptr, (int64_t)r * state_idx_stride, state_idx_is_i64);
  const bool state_ok = (sid != null_state_id);
  const int64_t sid_safe = state_ok ? sid : 0;
  const bool has_init =
      (has_init_ptr != nullptr)
          ? (state_ok && (has_init_ptr[(int64_t)r * has_init_stride] != 0))
          : state_ok;
  const bool read_state = (kMode == 1) ? state_ok : (state_ok && has_init);
  const bool out_ok = (kMode == 1) ? in_range : (in_range && state_ok);

  T* base_state = state_ptr + sid_safe * state_bs + (int64_t)c * state_cs;
  const T* w_row = w_ptr + (int64_t)c * kernel_size;
  float acc = 0.0f;
  for (int32_t k = 0; k < kernel_size; ++k) {
    const int32_t h = j + dilation * k;
    float tap = 0.0f;
    if (h <= state_len - 1) {
      if (read_state) {
        tap = to_f32(base_state[(int64_t)(h + slot_off) * state_ws]);
      }
    } else if (out_ok) {
      int64_t in_t = (int64_t)q_start + h - state_len;
      if (token_idx_ptr != nullptr) {
        in_t = load_index_i64(token_idx_ptr, in_t, token_idx_is_i64);
      }
      tap = to_f32(x_ptr[in_t * C + c]);
    }
    acc += to_f32(w_row[k]) * tap;
  }

  const float conv = to_f32(from_f32<T>(acc));
  const float y = conv * (1.0f / (1.0f + expf(-conv)));
  const T conv_out = from_f32<T>(out_ok ? y : 0.0f);
  T ple_out = conv_out;
  if (outer_residual_ptr != nullptr) {
    const T res_v = residual_ptr[output_t * C + c];
    const T sum1 = from_f32<T>(to_f32(res_v) + to_f32(conv_out));
    const T outer_v = outer_residual_ptr[output_t * C + c];
    ple_out = from_f32<T>(to_f32(outer_v) + to_f32(sum1));
  }
  residual_ptr[output_t * C + c] = ple_out;

  if constexpr (kMode == 0) {
    if (state_ok) {
      const T decode_in = x_ptr[output_t * C + c];
      const T zero_v = from_f32<T>(0.0f);
      for (int32_t i = 0; i < state_len; ++i) {
        T next_v;
        if (i < state_len - 1) {
          next_v = has_init ? base_state[(int64_t)(i + 1) * state_ws] : zero_v;
        } else {
          next_v = decode_in;
        }
        base_state[(int64_t)i * state_ws] = next_v;
      }
    }
  }
}

template <typename T, int kMode>
__global__ void ple_conv_writeback_kernel(
    const T* __restrict__ x_ptr, T* __restrict__ state_ptr,
    const void* __restrict__ state_idx_ptr, bool state_idx_is_i64,
    const int32_t* __restrict__ qsl_ptr,
    const int32_t* __restrict__ num_acc_ptr,
    const uint8_t* __restrict__ has_init_ptr, int64_t has_init_stride,
    const void* __restrict__ token_idx_ptr, bool token_idx_is_i64,
    int64_t state_idx_stride, int64_t state_bs, int64_t state_ws,
    int64_t state_cs, int32_t C, int32_t state_len, int32_t spec_query_len,
    int32_t state_width, int64_t null_state_id) {
  const int32_t r = (int32_t)blockIdx.x;
  const int32_t c = (int32_t)blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= C) {
    return;
  }

  const int64_t sid = load_index_i64(
      state_idx_ptr, (int64_t)r * state_idx_stride, state_idx_is_i64);
  if (sid == null_state_id) {
    return;
  }

  const int32_t q_start = qsl_ptr[r];
  const int32_t q_end = qsl_ptr[r + 1];
  const int32_t qlen = q_end - q_start;

  int32_t slot_off;
  int32_t shift;
  if constexpr (kMode == 1) {
    const int32_t num_acc = num_acc_ptr[r];
    int32_t off = num_acc - 1;
    if (off < 0) off = 0;
    if (off > spec_query_len - 1) off = spec_query_len - 1;
    slot_off = off;
    shift = 1;
  } else {
    slot_off = 0;
    shift = qlen;
    if (qlen <= 0) {
      return;
    }
  }

  const bool has_init = (has_init_ptr != nullptr)
                            ? (has_init_ptr[(int64_t)r * has_init_stride] != 0)
                            : true;
  const bool src_ok = (kMode == 1) ? true : has_init;
  const int32_t write_w = (kMode == 1) ? state_width : state_len;

  T* base_state = state_ptr + sid * state_bs + (int64_t)c * state_cs;
  const T zero_v = from_f32<T>(0.0f);
  for (int32_t i = 0; i < write_w; ++i) {
    if constexpr (kMode == 1) {
      if (i >= state_len + qlen - 1) {
        continue;
      }
    }
    const int32_t m = shift + i;
    T val;
    if (m <= state_len - 1) {
      val = src_ok ? base_state[(int64_t)(slot_off + m) * state_ws] : zero_v;
    } else {
      int64_t in_t = (int64_t)q_start + m - state_len;
      if (token_idx_ptr != nullptr) {
        in_t = load_index_i64(token_idx_ptr, in_t, token_idx_is_i64);
      }
      val = x_ptr[in_t * C + c];
    }
    base_state[(int64_t)i * state_ws] = val;
  }
}

// Vectorized 8-channel-per-thread (128-bit uint4) fast path for PLE short-conv
// when state_cs == 1 and C % 8 == 0 (Flash-Next: C = 10240, state_cs = 1).
template <typename T, int kMode>
__global__ void ple_conv_fwd_vec8_kernel(
    const T* __restrict__ x_ptr, T* __restrict__ state_ptr,
    const T* __restrict__ w_ptr, T* __restrict__ residual_ptr,
    const T* __restrict__ outer_residual_ptr,
    const void* __restrict__ state_idx_ptr, bool state_idx_is_i64,
    const int32_t* __restrict__ qsl_ptr,
    const int32_t* __restrict__ num_acc_ptr,
    const uint8_t* __restrict__ has_init_ptr, int64_t has_init_stride,
    const void* __restrict__ token_idx_ptr, bool token_idx_is_i64,
    int32_t num_reqs, int64_t state_idx_stride, int64_t state_bs,
    int64_t state_ws, int32_t C, int32_t state_len, int32_t dilation,
    int32_t kernel_size, int32_t spec_query_len, int64_t null_state_id) {
  const int32_t t = (int32_t)blockIdx.x;
  const int32_t c0 = ((int32_t)blockIdx.y * blockDim.x + threadIdx.x) * 8;
  if (c0 >= C) {
    return;
  }

  const int64_t output_t =
      (token_idx_ptr != nullptr)
          ? load_index_i64(token_idx_ptr, t, token_idx_is_i64)
          : (int64_t)t;

  int32_t r;
  int32_t q_start;
  int32_t j;
  int32_t slot_off;
  bool in_range;
  if constexpr (kMode == 0) {
    r = t;
    q_start = t;
    j = 0;
    slot_off = 0;
    in_range = true;
  } else {
    int32_t lo = 1;
    int32_t hi = num_reqs + 1;
    while (lo < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (mid <= num_reqs && qsl_ptr[mid] <= t) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    r = (lo - 1 < num_reqs) ? (lo - 1) : (num_reqs - 1);
    q_start = qsl_ptr[r];
    j = t - q_start;
    const int32_t total_real = qsl_ptr[num_reqs];
    in_range = (t < total_real);
    if constexpr (kMode == 1) {
      const int32_t num_acc = num_acc_ptr[r];
      int32_t off = num_acc - 1;
      if (off < 0) off = 0;
      if (off > spec_query_len - 1) off = spec_query_len - 1;
      slot_off = off;
    } else {
      slot_off = 0;
    }
  }

  const int64_t sid = load_index_i64(
      state_idx_ptr, (int64_t)r * state_idx_stride, state_idx_is_i64);
  const bool state_ok = (sid != null_state_id);
  const int64_t sid_safe = state_ok ? sid : 0;
  const bool has_init =
      (has_init_ptr != nullptr)
          ? (state_ok && (has_init_ptr[(int64_t)r * has_init_stride] != 0))
          : state_ok;
  const bool read_state = (kMode == 1) ? state_ok : (state_ok && has_init);
  const bool out_ok = (kMode == 1) ? in_range : (in_range && state_ok);

  T* base_state = state_ptr + sid_safe * state_bs + c0;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t k = 0; k < kernel_size; ++k) {
    const int32_t h = j + dilation * k;
    union {
      uint4 u4;
      T v[8];
    } tap_u;
    tap_u.u4 = make_uint4(0u, 0u, 0u, 0u);
    if (h <= state_len - 1) {
      if (read_state) {
        tap_u.u4 = *reinterpret_cast<const uint4*>(
            base_state + (int64_t)(h + slot_off) * state_ws);
      }
    } else if (out_ok) {
      int64_t in_t = (int64_t)q_start + h - state_len;
      if (token_idx_ptr != nullptr) {
        in_t = load_index_i64(token_idx_ptr, in_t, token_idx_is_i64);
      }
      tap_u.u4 = *reinterpret_cast<const uint4*>(x_ptr + in_t * C + c0);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float wv = to_f32(w_ptr[(int64_t)(c0 + u) * kernel_size + k]);
      acc[u] += wv * to_f32(tap_u.v[u]);
    }
  }

  union {
    uint4 u4;
    T v[8];
  } out_u, res_u, outer_u;
  if (outer_residual_ptr != nullptr) {
    res_u.u4 =
        *reinterpret_cast<const uint4*>(residual_ptr + output_t * C + c0);
    outer_u.u4 =
        *reinterpret_cast<const uint4*>(outer_residual_ptr + output_t * C + c0);
  }
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const float conv = to_f32(from_f32<T>(acc[u]));
    const float y = conv * (1.0f / (1.0f + expf(-conv)));
    const T conv_out = from_f32<T>(out_ok ? y : 0.0f);
    if (outer_residual_ptr != nullptr) {
      const T sum1 = from_f32<T>(to_f32(res_u.v[u]) + to_f32(conv_out));
      out_u.v[u] = from_f32<T>(to_f32(outer_u.v[u]) + to_f32(sum1));
    } else {
      out_u.v[u] = conv_out;
    }
  }
  *reinterpret_cast<uint4*>(residual_ptr + output_t * C + c0) = out_u.u4;

  if constexpr (kMode == 0) {
    if (state_ok) {
      const uint4 decode_in =
          *reinterpret_cast<const uint4*>(x_ptr + output_t * C + c0);
      const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
      for (int32_t i = 0; i < state_len; ++i) {
        uint4 next_v;
        if (i < state_len - 1) {
          next_v = has_init ? *reinterpret_cast<const uint4*>(
                                  base_state + (int64_t)(i + 1) * state_ws)
                            : zero4;
        } else {
          next_v = decode_in;
        }
        *reinterpret_cast<uint4*>(base_state + (int64_t)i * state_ws) = next_v;
      }
    }
  }
}

template <typename T, int kMode>
__global__ void ple_conv_writeback_vec8_kernel(
    const T* __restrict__ x_ptr, T* __restrict__ state_ptr,
    const void* __restrict__ state_idx_ptr, bool state_idx_is_i64,
    const int32_t* __restrict__ qsl_ptr,
    const int32_t* __restrict__ num_acc_ptr,
    const uint8_t* __restrict__ has_init_ptr, int64_t has_init_stride,
    const void* __restrict__ token_idx_ptr, bool token_idx_is_i64,
    int64_t state_idx_stride, int64_t state_bs, int64_t state_ws, int32_t C,
    int32_t state_len, int32_t spec_query_len, int32_t state_width,
    int64_t null_state_id) {
  const int32_t r = (int32_t)blockIdx.x;
  const int32_t c0 = ((int32_t)blockIdx.y * blockDim.x + threadIdx.x) * 8;
  if (c0 >= C) {
    return;
  }

  const int64_t sid = load_index_i64(
      state_idx_ptr, (int64_t)r * state_idx_stride, state_idx_is_i64);
  if (sid == null_state_id) {
    return;
  }

  const int32_t q_start = qsl_ptr[r];
  const int32_t q_end = qsl_ptr[r + 1];
  const int32_t qlen = q_end - q_start;

  int32_t slot_off;
  int32_t shift;
  if constexpr (kMode == 1) {
    const int32_t num_acc = num_acc_ptr[r];
    int32_t off = num_acc - 1;
    if (off < 0) off = 0;
    if (off > spec_query_len - 1) off = spec_query_len - 1;
    slot_off = off;
    shift = 1;
  } else {
    slot_off = 0;
    shift = qlen;
    if (qlen <= 0) {
      return;
    }
  }

  const bool has_init = (has_init_ptr != nullptr)
                            ? (has_init_ptr[(int64_t)r * has_init_stride] != 0)
                            : true;
  const bool src_ok = (kMode == 1) ? true : has_init;
  const int32_t write_w = (kMode == 1) ? state_width : state_len;

  T* base_state = state_ptr + sid * state_bs + c0;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  for (int32_t i = 0; i < write_w; ++i) {
    if constexpr (kMode == 1) {
      if (i >= state_len + qlen - 1) {
        continue;
      }
    }
    const int32_t m = shift + i;
    uint4 val;
    if (m <= state_len - 1) {
      val = src_ok ? *reinterpret_cast<const uint4*>(
                         base_state + (int64_t)(slot_off + m) * state_ws)
                   : zero4;
    } else {
      int64_t in_t = (int64_t)q_start + m - state_len;
      if (token_idx_ptr != nullptr) {
        in_t = load_index_i64(token_idx_ptr, in_t, token_idx_is_i64);
      }
      val = *reinterpret_cast<const uint4*>(x_ptr + in_t * C + c0);
    }
    *reinterpret_cast<uint4*>(base_state + (int64_t)i * state_ws) = val;
  }
}

static int weight_dtype_tag(at::ScalarType dt) {
  if (dt == at::kHalf) return 0;
  if (dt == at::kBFloat16) return 1;
  TORCH_CHECK(dt == at::kFloat,
              "ple_gate_rdna2: weight must be fp16/bf16/fp32");
  return 2;
}

}  // namespace rdna2_ple
}  // namespace vllm

void ple_ngram_ids_rdna2(torch::Tensor input_ids, torch::Tensor query_start_loc,
                         torch::Tensor ngram_context,
                         torch::Tensor layer_multipliers,
                         torch::Tensor ngram_heads_vocab_sizes,
                         torch::Tensor ngram_heads_offsets,
                         torch::Tensor output, int64_t eos_token_id,
                         int64_t heads_per_ngram) {
  using namespace vllm::rdna2_ple;
  TORCH_CHECK(input_ids.is_cuda() && query_start_loc.is_cuda() &&
                  ngram_context.is_cuda() && layer_multipliers.is_cuda() &&
                  ngram_heads_vocab_sizes.is_cuda() &&
                  ngram_heads_offsets.is_cuda() && output.is_cuda(),
              "ple_ngram_ids_rdna2: tensors must be CUDA");
  TORCH_CHECK(input_ids.is_contiguous() && query_start_loc.is_contiguous() &&
                  ngram_context.is_contiguous() &&
                  layer_multipliers.is_contiguous() &&
                  ngram_heads_vocab_sizes.is_contiguous() &&
                  ngram_heads_offsets.is_contiguous() && output.is_contiguous(),
              "ple_ngram_ids_rdna2: tensors must be contiguous");
  TORCH_CHECK(query_start_loc.scalar_type() == at::kInt,
              "ple_ngram_ids_rdna2: query_start_loc must be int32");
  TORCH_CHECK(layer_multipliers.scalar_type() == at::kLong &&
                  ngram_heads_vocab_sizes.scalar_type() == at::kLong &&
                  ngram_heads_offsets.scalar_type() == at::kLong &&
                  output.scalar_type() == at::kLong,
              "ple_ngram_ids_rdna2: tables and output must be int64");
  const bool ids_is_i64 = input_ids.scalar_type() == at::kLong;
  TORCH_CHECK(ids_is_i64 || input_ids.scalar_type() == at::kInt,
              "ple_ngram_ids_rdna2: input_ids must be int32/int64");
  const bool ctx_is_i64 = ngram_context.scalar_type() == at::kLong;
  TORCH_CHECK(ctx_is_i64 || ngram_context.scalar_type() == at::kInt,
              "ple_ngram_ids_rdna2: ngram_context must be int32/int64");

  const int64_t num_tokens = input_ids.numel();
  const int32_t num_reqs = (int32_t)(query_start_loc.numel() - 1);
  const int32_t ctx_len = (int32_t)ngram_context.size(1);
  const int64_t total = num_tokens * (int64_t)(ctx_len * heads_per_ngram);
  if (total == 0 || num_reqs <= 0) {
    return;
  }

  const at::cuda::OptionalCUDAGuard guard(device_of(input_ids));
  auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int kThreads = 256;
  const int64_t blocks = (total + kThreads - 1) / kThreads;
  ple_ngram_ids_kernel<<<(unsigned)blocks, kThreads, 0, stream.stream()>>>(
      input_ids.data_ptr(), ids_is_i64, query_start_loc.data_ptr<int32_t>(),
      ngram_context.data_ptr(), ctx_is_i64,
      layer_multipliers.data_ptr<int64_t>(),
      ngram_heads_vocab_sizes.data_ptr<int64_t>(),
      ngram_heads_offsets.data_ptr<int64_t>(), output.data_ptr<int64_t>(),
      num_tokens, num_reqs, eos_token_id, ctx_len, (int32_t)heads_per_ngram);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ple_gate_rdna2(torch::Tensor key, torch::Tensor value,
                    torch::Tensor hidden, torch::Tensor norm_key_w,
                    torch::Tensor norm_query_w, torch::Tensor norm_conv_w,
                    torch::Tensor gated, torch::Tensor normed, double eps) {
  using namespace vllm::rdna2_ple;
  TORCH_CHECK(key.is_cuda() && value.is_cuda() && hidden.is_cuda() &&
                  norm_key_w.is_cuda() && norm_query_w.is_cuda() &&
                  norm_conv_w.is_cuda() && gated.is_cuda() && normed.is_cuda(),
              "ple_gate_rdna2: tensors must be CUDA");
  TORCH_CHECK(key.scalar_type() == value.scalar_type() &&
                  key.scalar_type() == hidden.scalar_type() &&
                  key.scalar_type() == gated.scalar_type() &&
                  key.scalar_type() == normed.scalar_type(),
              "ple_gate_rdna2: activation dtypes must match");
  TORCH_CHECK(norm_key_w.scalar_type() == norm_query_w.scalar_type() &&
                  norm_key_w.scalar_type() == norm_conv_w.scalar_type(),
              "ple_gate_rdna2: norm weight dtypes must match");
  TORCH_CHECK(key.stride(1) == 1 && value.stride(1) == 1 &&
                  hidden.is_contiguous() && gated.is_contiguous() &&
                  normed.is_contiguous() && norm_key_w.is_contiguous() &&
                  norm_query_w.is_contiguous() && norm_conv_w.is_contiguous(),
              "ple_gate_rdna2: invalid strides");

  const int64_t T = hidden.size(0);
  const int32_t H = (int32_t)value.size(1);
  const int32_t HC = (int32_t)(hidden.size(1) / H);
  if (T == 0 || H == 0 || HC == 0) {
    return;
  }
  const int w_tag = weight_dtype_tag(norm_key_w.scalar_type());
  const bool use_vec8 = (H % 8 == 0) && (H <= 4096) &&
                        (key.stride(0) % 8 == 0) &&
                        (value.stride(0) % 8 == 0) &&
                        ((reinterpret_cast<uintptr_t>(key.data_ptr()) |
                          reinterpret_cast<uintptr_t>(value.data_ptr()) |
                          reinterpret_cast<uintptr_t>(hidden.data_ptr()) |
                          reinterpret_cast<uintptr_t>(gated.data_ptr()) |
                          reinterpret_cast<uintptr_t>(normed.data_ptr())) %
                             16 ==
                         0);
  int threads = 32;
  const int work = use_vec8 ? (H >> 3) : H;
  while (threads < work && threads < 256) {
    threads <<= 1;
  }
  const dim3 grid((unsigned)T, (unsigned)HC);
  const at::cuda::OptionalCUDAGuard guard(device_of(key));
  auto stream = at::cuda::getCurrentCUDAStream();

  if (key.scalar_type() == at::kHalf) {
    if (use_vec8) {
      ple_gate_vec8_kernel<__half>
          <<<grid, (unsigned)threads, 0, stream.stream()>>>(
              reinterpret_cast<const __half*>(key.data_ptr()),
              reinterpret_cast<const __half*>(value.data_ptr()),
              reinterpret_cast<const __half*>(hidden.data_ptr()),
              norm_key_w.data_ptr(), norm_query_w.data_ptr(),
              norm_conv_w.data_ptr(), w_tag,
              reinterpret_cast<__half*>(gated.data_ptr()),
              reinterpret_cast<__half*>(normed.data_ptr()), key.stride(0),
              value.stride(0), (float)eps, H, HC);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      ple_gate_kernel<__half><<<grid, (unsigned)threads, 0, stream.stream()>>>(
          reinterpret_cast<const __half*>(key.data_ptr()),
          reinterpret_cast<const __half*>(value.data_ptr()),
          reinterpret_cast<const __half*>(hidden.data_ptr()),
          norm_key_w.data_ptr(), norm_query_w.data_ptr(),
          norm_conv_w.data_ptr(), w_tag,
          reinterpret_cast<__half*>(gated.data_ptr()),
          reinterpret_cast<__half*>(normed.data_ptr()), key.stride(0),
          value.stride(0), (float)eps, H, HC);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  } else {
    TORCH_CHECK(key.scalar_type() == at::kBFloat16,
                "ple_gate_rdna2: only fp16/bf16 supported");
    if (use_vec8) {
      ple_gate_vec8_kernel<__hip_bfloat16>
          <<<grid, (unsigned)threads, 0, stream.stream()>>>(
              reinterpret_cast<const __hip_bfloat16*>(key.data_ptr()),
              reinterpret_cast<const __hip_bfloat16*>(value.data_ptr()),
              reinterpret_cast<const __hip_bfloat16*>(hidden.data_ptr()),
              norm_key_w.data_ptr(), norm_query_w.data_ptr(),
              norm_conv_w.data_ptr(), w_tag,
              reinterpret_cast<__hip_bfloat16*>(gated.data_ptr()),
              reinterpret_cast<__hip_bfloat16*>(normed.data_ptr()),
              key.stride(0), value.stride(0), (float)eps, H, HC);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      ple_gate_kernel<__hip_bfloat16>
          <<<grid, (unsigned)threads, 0, stream.stream()>>>(
              reinterpret_cast<const __hip_bfloat16*>(key.data_ptr()),
              reinterpret_cast<const __hip_bfloat16*>(value.data_ptr()),
              reinterpret_cast<const __hip_bfloat16*>(hidden.data_ptr()),
              norm_key_w.data_ptr(), norm_query_w.data_ptr(),
              norm_conv_w.data_ptr(), w_tag,
              reinterpret_cast<__hip_bfloat16*>(gated.data_ptr()),
              reinterpret_cast<__hip_bfloat16*>(normed.data_ptr()),
              key.stride(0), value.stride(0), (float)eps, H, HC);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }
}

void ple_conv_rdna2(torch::Tensor inputs, torch::Tensor residual,
                    torch::Tensor conv_state, torch::Tensor conv_weights,
                    torch::Tensor state_indices,
                    const std::optional<torch::Tensor>& outer_residual,
                    const std::optional<torch::Tensor>& query_start_loc,
                    const std::optional<torch::Tensor>& num_accepted_tokens,
                    const std::optional<torch::Tensor>& has_initial_states,
                    const std::optional<torch::Tensor>& token_indices,
                    int64_t mode_id, int64_t dilation, int64_t spec_query_len,
                    int64_t null_state_id) {
  using namespace vllm::rdna2_ple;
  TORCH_CHECK(inputs.is_cuda() && residual.is_cuda() && conv_state.is_cuda() &&
                  conv_weights.is_cuda() && state_indices.is_cuda(),
              "ple_conv_rdna2: tensors must be CUDA");
  TORCH_CHECK(
      inputs.is_contiguous() && residual.is_contiguous() &&
          conv_weights.is_contiguous(),
      "ple_conv_rdna2: inputs/residual/conv_weights must be contiguous");
  TORCH_CHECK(inputs.scalar_type() == residual.scalar_type() &&
                  inputs.scalar_type() == conv_state.scalar_type() &&
                  inputs.scalar_type() == conv_weights.scalar_type(),
              "ple_conv_rdna2: dtypes must match");
  TORCH_CHECK(
      mode_id >= 0 && mode_id <= 2,
      "ple_conv_rdna2: mode_id must be 0 (decode), 1 (spec), 2 (prefill)");

  const int32_t C = (int32_t)inputs.size(1);
  const int32_t K = (int32_t)conv_weights.size(1);
  const int32_t state_len = (int32_t)((K - 1) * dilation);
  const int32_t eff_spec_qlen = (mode_id == 1) ? (int32_t)spec_query_len : 1;
  const int32_t state_width = state_len + eff_spec_qlen - 1;
  const int32_t T = token_indices.has_value() ? (int32_t)token_indices->numel()
                                              : (int32_t)inputs.size(0);
  const int32_t num_reqs = (mode_id == 0) ? T : (int32_t)state_indices.numel();
  if (T == 0 || C == 0) {
    return;
  }

  TORCH_CHECK(conv_state.size(1) == C && conv_state.size(2) >= state_width,
              "ple_conv_rdna2: invalid conv_state shape");
  const bool state_idx_is_i64 = state_indices.scalar_type() == at::kLong;
  TORCH_CHECK(state_idx_is_i64 || state_indices.scalar_type() == at::kInt,
              "ple_conv_rdna2: state_indices must be int32/int64");

  const void* token_idx_ptr = nullptr;
  bool token_idx_is_i64 = false;
  if (token_indices.has_value()) {
    TORCH_CHECK(token_indices->is_contiguous(),
                "ple_conv_rdna2: token_indices must be contiguous");
    token_idx_is_i64 = token_indices->scalar_type() == at::kLong;
    TORCH_CHECK(token_idx_is_i64 || token_indices->scalar_type() == at::kInt,
                "ple_conv_rdna2: token_indices must be int32/int64");
    token_idx_ptr = token_indices->data_ptr();
  }

  const int32_t* qsl_ptr = nullptr;
  if (mode_id != 0) {
    TORCH_CHECK(query_start_loc.has_value() &&
                    query_start_loc->scalar_type() == at::kInt &&
                    query_start_loc->is_contiguous(),
                "ple_conv_rdna2: contiguous int32 query_start_loc required");
    qsl_ptr = query_start_loc->data_ptr<int32_t>();
  }

  const int32_t* num_acc_ptr = nullptr;
  if (mode_id == 1) {
    TORCH_CHECK(
        num_accepted_tokens.has_value() &&
            num_accepted_tokens->scalar_type() == at::kInt &&
            num_accepted_tokens->is_contiguous(),
        "ple_conv_rdna2: contiguous int32 num_accepted_tokens required");
    num_acc_ptr = num_accepted_tokens->data_ptr<int32_t>();
  }

  const uint8_t* has_init_ptr = nullptr;
  int64_t has_init_stride = 1;
  if (has_initial_states.has_value() && mode_id != 1) {
    TORCH_CHECK(has_initial_states->scalar_type() == at::kBool ||
                    has_initial_states->scalar_type() == at::kByte,
                "ple_conv_rdna2: has_initial_states must be bool/uint8");
    has_init_ptr =
        reinterpret_cast<const uint8_t*>(has_initial_states->data_ptr());
    has_init_stride = has_initial_states->stride(0);
  }

  const void* outer_ptr = nullptr;
  if (outer_residual.has_value()) {
    TORCH_CHECK(outer_residual->is_contiguous() &&
                    outer_residual->scalar_type() == inputs.scalar_type(),
                "ple_conv_rdna2: outer_residual must be contiguous same dtype");
    outer_ptr = outer_residual->data_ptr();
  }

  const int64_t state_bs = conv_state.stride(0);
  const int64_t state_cs = conv_state.stride(1);
  const int64_t state_ws = conv_state.stride(2);
  const int64_t state_idx_stride = state_indices.stride(0);

  const at::cuda::OptionalCUDAGuard guard(device_of(inputs));
  auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int kThreads = 256;
  const bool use_vec8 = (C % 8 == 0) && (state_cs == 1) &&
                        (state_bs % 8 == 0) && (state_ws % 8 == 0) &&
                        ((reinterpret_cast<uintptr_t>(inputs.data_ptr()) |
                          reinterpret_cast<uintptr_t>(residual.data_ptr()) |
                          reinterpret_cast<uintptr_t>(conv_state.data_ptr()) |
                          reinterpret_cast<uintptr_t>(outer_ptr)) %
                             16 ==
                         0);
  const unsigned c_blocks =
      use_vec8 ? (unsigned)(((C / 8) + kThreads - 1) / kThreads)
               : (unsigned)((C + kThreads - 1) / kThreads);
  const dim3 fwd_grid((unsigned)T, c_blocks);
  const dim3 wb_grid((unsigned)num_reqs, c_blocks);

  auto dispatch_mode = [&](auto type_tag) {
    using T = decltype(type_tag);
    const T* x_p = reinterpret_cast<const T*>(inputs.data_ptr());
    T* st_p = reinterpret_cast<T*>(conv_state.data_ptr());
    const T* w_p = reinterpret_cast<const T*>(conv_weights.data_ptr());
    T* res_p = reinterpret_cast<T*>(residual.data_ptr());
    const T* out_p = reinterpret_cast<const T*>(outer_ptr);
    if (use_vec8) {
      if (mode_id == 0) {
        ple_conv_fwd_vec8_kernel<T, 0>
            <<<fwd_grid, kThreads, 0, stream.stream()>>>(
                x_p, st_p, w_p, res_p, out_p, state_indices.data_ptr(),
                state_idx_is_i64, qsl_ptr, num_acc_ptr, has_init_ptr,
                has_init_stride, token_idx_ptr, token_idx_is_i64, num_reqs,
                state_idx_stride, state_bs, state_ws, C, state_len,
                (int32_t)dilation, K, eff_spec_qlen, null_state_id);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else if (mode_id == 1) {
        ple_conv_fwd_vec8_kernel<T, 1>
            <<<fwd_grid, kThreads, 0, stream.stream()>>>(
                x_p, st_p, w_p, res_p, out_p, state_indices.data_ptr(),
                state_idx_is_i64, qsl_ptr, num_acc_ptr, has_init_ptr,
                has_init_stride, token_idx_ptr, token_idx_is_i64, num_reqs,
                state_idx_stride, state_bs, state_ws, C, state_len,
                (int32_t)dilation, K, eff_spec_qlen, null_state_id);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (num_reqs > 0) {
          ple_conv_writeback_vec8_kernel<T, 1>
              <<<wb_grid, kThreads, 0, stream.stream()>>>(
                  x_p, st_p, state_indices.data_ptr(), state_idx_is_i64,
                  qsl_ptr, num_acc_ptr, has_init_ptr, has_init_stride,
                  token_idx_ptr, token_idx_is_i64, state_idx_stride, state_bs,
                  state_ws, C, state_len, eff_spec_qlen, state_width,
                  null_state_id);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
      } else {
        ple_conv_fwd_vec8_kernel<T, 2>
            <<<fwd_grid, kThreads, 0, stream.stream()>>>(
                x_p, st_p, w_p, res_p, out_p, state_indices.data_ptr(),
                state_idx_is_i64, qsl_ptr, num_acc_ptr, has_init_ptr,
                has_init_stride, token_idx_ptr, token_idx_is_i64, num_reqs,
                state_idx_stride, state_bs, state_ws, C, state_len,
                (int32_t)dilation, K, eff_spec_qlen, null_state_id);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (num_reqs > 0) {
          ple_conv_writeback_vec8_kernel<T, 2>
              <<<wb_grid, kThreads, 0, stream.stream()>>>(
                  x_p, st_p, state_indices.data_ptr(), state_idx_is_i64,
                  qsl_ptr, num_acc_ptr, has_init_ptr, has_init_stride,
                  token_idx_ptr, token_idx_is_i64, state_idx_stride, state_bs,
                  state_ws, C, state_len, eff_spec_qlen, state_width,
                  null_state_id);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
      }
      return;
    }
    if (mode_id == 0) {
      ple_conv_fwd_kernel<T, 0><<<fwd_grid, kThreads, 0, stream.stream()>>>(
          x_p, st_p, w_p, res_p, out_p, state_indices.data_ptr(),
          state_idx_is_i64, qsl_ptr, num_acc_ptr, has_init_ptr, has_init_stride,
          token_idx_ptr, token_idx_is_i64, num_reqs, state_idx_stride, state_bs,
          state_ws, state_cs, C, state_len, (int32_t)dilation, K, eff_spec_qlen,
          null_state_id);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else if (mode_id == 1) {
      ple_conv_fwd_kernel<T, 1><<<fwd_grid, kThreads, 0, stream.stream()>>>(
          x_p, st_p, w_p, res_p, out_p, state_indices.data_ptr(),
          state_idx_is_i64, qsl_ptr, num_acc_ptr, has_init_ptr, has_init_stride,
          token_idx_ptr, token_idx_is_i64, num_reqs, state_idx_stride, state_bs,
          state_ws, state_cs, C, state_len, (int32_t)dilation, K, eff_spec_qlen,
          null_state_id);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      if (num_reqs > 0) {
        ple_conv_writeback_kernel<T, 1>
            <<<wb_grid, kThreads, 0, stream.stream()>>>(
                x_p, st_p, state_indices.data_ptr(), state_idx_is_i64, qsl_ptr,
                num_acc_ptr, has_init_ptr, has_init_stride, token_idx_ptr,
                token_idx_is_i64, state_idx_stride, state_bs, state_ws,
                state_cs, C, state_len, eff_spec_qlen, state_width,
                null_state_id);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
    } else {
      ple_conv_fwd_kernel<T, 2><<<fwd_grid, kThreads, 0, stream.stream()>>>(
          x_p, st_p, w_p, res_p, out_p, state_indices.data_ptr(),
          state_idx_is_i64, qsl_ptr, num_acc_ptr, has_init_ptr, has_init_stride,
          token_idx_ptr, token_idx_is_i64, num_reqs, state_idx_stride, state_bs,
          state_ws, state_cs, C, state_len, (int32_t)dilation, K, eff_spec_qlen,
          null_state_id);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      if (num_reqs > 0) {
        ple_conv_writeback_kernel<T, 2>
            <<<wb_grid, kThreads, 0, stream.stream()>>>(
                x_p, st_p, state_indices.data_ptr(), state_idx_is_i64, qsl_ptr,
                num_acc_ptr, has_init_ptr, has_init_stride, token_idx_ptr,
                token_idx_is_i64, state_idx_stride, state_bs, state_ws,
                state_cs, C, state_len, eff_spec_qlen, state_width,
                null_state_id);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
    }
  };

  if (inputs.scalar_type() == at::kHalf) {
    dispatch_mode(__half{});
  } else {
    TORCH_CHECK(inputs.scalar_type() == at::kBFloat16,
                "ple_conv_rdna2: only fp16/bf16 supported");
    dispatch_mode(__hip_bfloat16{});
  }
}

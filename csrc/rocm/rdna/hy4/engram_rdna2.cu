// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// HYV4-Flash Engram HIP kernels for RDNA2 (gfx1030) — zero Triton on hot path:
//   - engram_hash_ids_rdna2:                compute [L, T, n_hash_cols] int32
//   hashes
//   - engram_uva_lookup_dequant_norm_rdna2: fused pinned-host UVA read +
//   sym/fp8 dequant + RMSNorm
//   - engram_gated_update_rdna2:            fused key/query RMSNorm +
//   sqrt(|dot|) gate + hc update
//
// Matches `vllm/models/hy_v4_flash/nvidia/engram_ops.py` and `engram.py` math.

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

#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)

__device__ __forceinline__ float warp_reduce_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
  return v;
}

template <typename IdT, typename LookbackT>
__global__ void engram_hash_ids_kernel(
    const IdT* __restrict__ input_ids,            // [T]
    const int32_t* __restrict__ token_map,        // [vocab]
    const int32_t* __restrict__ query_start_loc,  // [num_reqs + 1]
    const int32_t* __restrict__ seq_lens,         // [num_reqs]
    const LookbackT* __restrict__ lookback_ids,   // [max_reqs, lookback_depth]
    const int64_t* __restrict__ multipliers,      // [num_layers, max_ngram]
    const int64_t* __restrict__ primes,           // [num_layers, n_hash_cols]
    const int64_t* __restrict__ offsets,          // [num_layers, n_hash_cols]
    const int64_t* __restrict__ visual_ids,       // [num_visual] or nullptr
    int32_t* __restrict__ out,  // [num_layers, T, n_hash_cols]
    int num_tokens, int num_reqs, int num_layers, int max_ngram, int num_heads,
    int n_hash_cols, int vocab_size, int lookback_depth, int lookback_stride0,
    int lookback_stride1, int num_visual, int64_t num_actual_tokens,
    int64_t pad_id, int64_t layout_pad_token_id, int64_t dead_id) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int layer = blockIdx.y;
  if (t >= num_tokens || layer >= num_layers) return;

  const int32_t total_valid_tokens = query_start_loc[num_reqs];
  const IdT raw_id_val = input_ids[t];
  const int64_t raw_id = static_cast<int64_t>(raw_id_val);
  const bool dead = (raw_id < 0) || (raw_id >= vocab_size);

  bool is_visual = false;
  for (int v = 0; v < num_visual; ++v) {
    if (raw_id == visual_ids[v]) is_visual = true;
  }
  const bool no_hash = dead || (static_cast<int64_t>(t) >= num_actual_tokens) ||
                       (t >= total_valid_tokens) ||
                       (raw_id == layout_pad_token_id) || is_visual;

  int32_t* dst =
      out + (static_cast<int64_t>(layer) * num_tokens + t) * n_hash_cols;
  if (no_hash) {
    for (int col = 0; col < n_hash_cols; ++col) dst[col] = -1;
    return;
  }

  // Upper bound in query_start_loc[1:] (matching searchsorted right=True).
  int lo = 0;
  int hi = num_reqs;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (query_start_loc[mid + 1] <= t) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const int req = min(lo, num_reqs - 1);
  const int32_t start = query_start_loc[req];
  const int32_t end = query_start_loc[req + 1];
  const int64_t chunk_start =
      static_cast<int64_t>(seq_lens[req]) - static_cast<int64_t>(end - start);
  const int64_t logical = chunk_start + static_cast<int64_t>(t - start);

  bool blocked = false;
  uint64_t rolling_u = 0;
  for (int shift = 0; shift < max_ngram; ++shift) {
    const int64_t lookback = logical - shift;
    const bool in_batch = (lookback >= chunk_start);
    int64_t source;
    if (in_batch) {
      const int batch_idx = t - shift;
      const int64_t bid = static_cast<int64_t>(input_ids[batch_idx]);
      if (bid < 0 || bid >= vocab_size) {
        source = dead_id;
      } else {
        source = static_cast<int64_t>(token_map[bid]);
      }
    } else {
      const int64_t col = chunk_start - 1 - lookback;
      if (col >= 0 && col < lookback_depth) {
        const int64_t wid = static_cast<int64_t>(
            lookback_ids[static_cast<int64_t>(req) * lookback_stride0 +
                         col * lookback_stride1]);
        if (wid < 0) {
          source = pad_id;
        } else if (wid >= vocab_size) {
          source = dead_id;
        } else {
          source = static_cast<int64_t>(token_map[wid]);
        }
      } else {
        source = pad_id;
      }
    }
    if (lookback < 0 || source == dead_id) blocked = true;
    const int64_t value = blocked ? pad_id : source;
    const int64_t mult = multipliers[layer * max_ngram + shift];
    rolling_u ^= static_cast<uint64_t>(value) * static_cast<uint64_t>(mult);
    if (shift > 0) {
      const int64_t rolling_s = static_cast<int64_t>(rolling_u);
      const int col_base = (shift - 1) * num_heads;
      for (int h = 0; h < num_heads; ++h) {
        const int col = col_base + h;
        const int64_t param_off =
            static_cast<int64_t>(layer) * n_hash_cols + col;
        const int64_t prime = primes[param_off];
        const int64_t offset = offsets[param_off];
        int64_t hashed = (rolling_s % prime) + offset;
        if (hashed < offset) hashed += prime;
        dst[col] = static_cast<int32_t>(hashed);
      }
    }
  }
}

enum class EngramWeightKind { kInt8, kFp8E4M3, kFp16, kBf16 };
enum class EngramScaleKind { kNone, kFp16, kBf16, kFp32 };

template <typename OutT, EngramWeightKind WKind, EngramScaleKind SKind>
__global__ __launch_bounds__(32) void engram_uva_lookup_dequant_norm_kernel(
    const void* __restrict__ weight_uva,  // [vocab_rows, dim]
    const void* __restrict__ scale_uva,   // [vocab_rows] or nullptr
    const int32_t* __restrict__ hashes,   // [T, total_cols]
    int hashes_stride0, int head_start, int local_cols, int dim,
    int64_t vocab_start, int64_t vocab_rows,
    const uint16_t* __restrict__ gamma,  // [local_cols, dim]
    float eps, uint16_t* __restrict__ out) {
  const int lh = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x;
  if (lh >= local_cols) return;

  const int32_t h =
      hashes[static_cast<int64_t>(t) * hashes_stride0 + head_start + lh];
  uint16_t* dst = out + (static_cast<int64_t>(t) * local_cols + lh) * dim;

  if (h < 0) {
    for (int d = lane; d < dim; d += 32) {
      dst[d] = 0;
    }
    return;
  }

  const int64_t row = static_cast<int64_t>(h) - vocab_start;
  if (row < 0 || row >= vocab_rows) {
    for (int d = lane; d < dim; d += 32) {
      dst[d] = 0;
    }
    return;
  }

  float scale = 1.0f;
  if constexpr (SKind == EngramScaleKind::kFp16) {
    scale = Fp16::to_float(static_cast<const uint16_t*>(scale_uva)[row]);
  } else if constexpr (SKind == EngramScaleKind::kBf16) {
    scale = Bf16::to_float(static_cast<const uint16_t*>(scale_uva)[row]);
  } else if constexpr (SKind == EngramScaleKind::kFp32) {
    scale = static_cast<const float*>(scale_uva)[row];
  }

  // Up to 256 dims fit directly in 8 registers per lane (Engram head_dim=96 ->
  // 3), avoiding a second pinned-host UVA read over PCIe.
  constexpr int kMaxRegs = 8;
  float vals[kMaxRegs];
  float sq = 0.0f;
  const int64_t row_off = row * dim;

  if (dim <= 32 * kMaxRegs) {
    int idx = 0;
    for (int d = lane; d < dim; d += 32, ++idx) {
      float x = 0.0f;
      if constexpr (WKind == EngramWeightKind::kInt8) {
        x = static_cast<float>(
            static_cast<const int8_t*>(weight_uva)[row_off + d]);
      } else if constexpr (WKind == EngramWeightKind::kFp8E4M3) {
        x = fp8_e4m3fn_to_float(
            static_cast<const uint8_t*>(weight_uva)[row_off + d]);
      } else if constexpr (WKind == EngramWeightKind::kFp16) {
        x = Fp16::to_float(
            static_cast<const uint16_t*>(weight_uva)[row_off + d]);
      } else {
        x = Bf16::to_float(
            static_cast<const uint16_t*>(weight_uva)[row_off + d]);
      }
      x *= scale;
      vals[idx] = x;
      sq += x * x;
    }
    sq = warp_reduce_sum(sq);
    const float rstd = rsqrtf(sq / static_cast<float>(dim) + eps);
    const uint16_t* g = gamma + static_cast<int64_t>(lh) * dim;
    idx = 0;
    for (int d = lane; d < dim; d += 32, ++idx) {
      const float gf = OutT::to_float(g[d]);
      dst[d] = OutT::from_float(vals[idx] * rstd * gf);
    }
  } else {
    for (int d = lane; d < dim; d += 32) {
      float x = 0.0f;
      if constexpr (WKind == EngramWeightKind::kInt8) {
        x = static_cast<float>(
            static_cast<const int8_t*>(weight_uva)[row_off + d]);
      } else if constexpr (WKind == EngramWeightKind::kFp8E4M3) {
        x = fp8_e4m3fn_to_float(
            static_cast<const uint8_t*>(weight_uva)[row_off + d]);
      } else if constexpr (WKind == EngramWeightKind::kFp16) {
        x = Fp16::to_float(
            static_cast<const uint16_t*>(weight_uva)[row_off + d]);
      } else {
        x = Bf16::to_float(
            static_cast<const uint16_t*>(weight_uva)[row_off + d]);
      }
      x *= scale;
      sq += x * x;
    }
    sq = warp_reduce_sum(sq);
    const float rstd = rsqrtf(sq / static_cast<float>(dim) + eps);
    const uint16_t* g = gamma + static_cast<int64_t>(lh) * dim;
    for (int d = lane; d < dim; d += 32) {
      float x = 0.0f;
      if constexpr (WKind == EngramWeightKind::kInt8) {
        x = static_cast<float>(
            static_cast<const int8_t*>(weight_uva)[row_off + d]);
      } else if constexpr (WKind == EngramWeightKind::kFp8E4M3) {
        x = fp8_e4m3fn_to_float(
            static_cast<const uint8_t*>(weight_uva)[row_off + d]);
      } else if constexpr (WKind == EngramWeightKind::kFp16) {
        x = Fp16::to_float(
            static_cast<const uint16_t*>(weight_uva)[row_off + d]);
      } else {
        x = Bf16::to_float(
            static_cast<const uint16_t*>(weight_uva)[row_off + d]);
      }
      x *= scale;
      dst[d] = OutT::from_float(x * rstd * OutT::to_float(g[d]));
    }
  }
}

template <typename T>
__global__ __launch_bounds__(256) void engram_gated_update_kernel(
    const uint16_t* __restrict__ hidden,      // [T, hc, dim]
    const uint16_t* __restrict__ proj,        // [T, (hc + 1) * dim]
    const int32_t* __restrict__ hashes,       // [T, n_hash_cols]
    const uint16_t* __restrict__ key_norm,    // [hc, dim]
    const uint16_t* __restrict__ query_norm,  // [hc, dim]
    const uint16_t* __restrict__ pre_gamma,   // [dim]
    const uint16_t* __restrict__ hc_scales,   // [hc, dim]
    uint16_t* __restrict__ out,               // [T, hc, dim]
    int hidden_s0, int hidden_s1, int proj_s0, int hashes_s0, int out_s0,
    int out_s1, int n_hash_cols, int dim, int hc_mult, float eps) {
  const int program = blockIdx.x;
  const int t = program / hc_mult;
  const int c = program % hc_mult;
  const int tid = threadIdx.x;

  const uint16_t* h_ptr = hidden + static_cast<int64_t>(t) * hidden_s0 +
                          static_cast<int64_t>(c) * hidden_s1;
  uint16_t* o_ptr =
      out + static_cast<int64_t>(t) * out_s0 + static_cast<int64_t>(c) * out_s1;

  bool any_live = false;
  const int32_t* hr = hashes + static_cast<int64_t>(t) * hashes_s0;
  for (int i = tid; i < n_hash_cols; i += blockDim.x) {
    if (hr[i] >= 0) any_live = true;
  }
  const int live_int = __syncthreads_or(any_live ? 1 : 0);
  if (live_int == 0) {
    for (int d = tid; d < dim; d += blockDim.x) {
      o_ptr[d] = h_ptr[d];
    }
    return;
  }

  const uint16_t* k_ptr =
      proj + static_cast<int64_t>(t) * proj_s0 + static_cast<int64_t>(c) * dim;
  const uint16_t* v_ptr = proj + static_cast<int64_t>(t) * proj_s0 +
                          static_cast<int64_t>(hc_mult) * dim;

  float sq_k = 0.0f;
  float sq_q = 0.0f;
  float sq_v = 0.0f;
  for (int d = tid; d < dim; d += blockDim.x) {
    const float kv = T::to_float(k_ptr[d]);
    const float qv = T::to_float(h_ptr[d]);
    const float vv = T::to_float(v_ptr[d]);
    sq_k += kv * kv;
    sq_q += qv * qv;
    sq_v += vv * vv;
  }

  // Reduce 3 sums across block (256 threads = 8 waves).
  sq_k = warp_reduce_sum(sq_k);
  sq_q = warp_reduce_sum(sq_q);
  sq_v = warp_reduce_sum(sq_v);
  __shared__ float s_red[3][8];
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) {
    s_red[0][warp] = sq_k;
    s_red[1][warp] = sq_q;
    s_red[2][warp] = sq_v;
  }
  __syncthreads();
  __shared__ float s_scalars[4];  // rstd_k, rstd_q, rstd_v, gate
  if (tid == 0) {
    float ak = 0.0f, aq = 0.0f, av = 0.0f;
    for (int w = 0; w < 8; ++w) {
      ak += s_red[0][w];
      aq += s_red[1][w];
      av += s_red[2][w];
    }
    s_scalars[0] = rsqrtf(ak / static_cast<float>(dim) + eps);
    s_scalars[1] = rsqrtf(aq / static_cast<float>(dim) + eps);
    s_scalars[2] = rsqrtf(av / static_cast<float>(dim) + eps);
  }
  __syncthreads();

  const float rstd_k = s_scalars[0];
  const float rstd_q = s_scalars[1];
  const float rstd_v = s_scalars[2];
  const uint16_t* kn_w = key_norm + static_cast<int64_t>(c) * dim;
  const uint16_t* qn_w = query_norm + static_cast<int64_t>(c) * dim;

  float dot_sum = 0.0f;
  for (int d = tid; d < dim; d += blockDim.x) {
    const float nk =
        T::round(T::to_float(k_ptr[d]) * rstd_k * T::to_float(kn_w[d]));
    const float nq =
        T::round(T::to_float(h_ptr[d]) * rstd_q * T::to_float(qn_w[d]));
    dot_sum += T::round(nk * nq);
  }
  dot_sum = warp_reduce_sum(dot_sum);
  if (lane == 0) s_red[0][warp] = dot_sum;
  __syncthreads();
  if (tid == 0) {
    float acc = 0.0f;
    for (int w = 0; w < 8; ++w) acc += s_red[0][w];
    float dot = T::round(acc);
    dot = T::round(dot * rsqrtf(static_cast<float>(dim)));
    const float mag = T::round(sqrtf(fmaxf(fabsf(dot), 1e-6f)));
    const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
    const float gate = T::round(1.0f / (1.0f + expf(-(sgn * mag))));
    s_scalars[3] = gate;
  }
  __syncthreads();

  const float gate = s_scalars[3];
  const uint16_t* hs_w = hc_scales + static_cast<int64_t>(c) * dim;
  for (int d = tid; d < dim; d += blockDim.x) {
    const float qv = T::to_float(h_ptr[d]);
    const float vv = T::to_float(v_ptr[d]);
    const float pg = T::to_float(pre_gamma[d]);
    const float hs = T::to_float(hs_w[d]);
    const float signal = pg * vv * rstd_v;
    const float update = T::round((gate + hs) * signal);
    o_ptr[d] = T::from_float(qv + update);
  }
}

template <typename OutT>
void dispatch_uva_lookup(const torch::Tensor& weight_uva,
                         const c10::optional<torch::Tensor>& scale_uva,
                         const torch::Tensor& hashes, int head_start,
                         int local_cols, int dim, int64_t vocab_start,
                         int64_t vocab_rows, const torch::Tensor& gamma,
                         float eps, torch::Tensor& out, int num_tokens,
                         hipStream_t stream) {
  dim3 grid(local_cols, num_tokens);
  dim3 block(32);

  EngramWeightKind wk;
  if (weight_uva.scalar_type() == at::kChar) {
    wk = EngramWeightKind::kInt8;
  } else if (weight_uva.scalar_type() == at::kFloat8_e4m3fn) {
    wk = EngramWeightKind::kFp8E4M3;
  } else if (weight_uva.scalar_type() == at::kHalf) {
    wk = EngramWeightKind::kFp16;
  } else if (weight_uva.scalar_type() == at::kBFloat16) {
    wk = EngramWeightKind::kBf16;
  } else {
    TORCH_CHECK(
        false,
        "engram_uva_lookup_dequant_norm_rdna2: unsupported weight dtype ",
        weight_uva.scalar_type());
  }

  EngramScaleKind sk = EngramScaleKind::kNone;
  const void* scale_ptr = nullptr;
  if (scale_uva.has_value() && scale_uva->defined() && scale_uva->numel() > 0) {
    scale_ptr = scale_uva->data_ptr();
    if (scale_uva->scalar_type() == at::kHalf) {
      sk = EngramScaleKind::kFp16;
    } else if (scale_uva->scalar_type() == at::kBFloat16) {
      sk = EngramScaleKind::kBf16;
    } else if (scale_uva->scalar_type() == at::kFloat) {
      sk = EngramScaleKind::kFp32;
    } else {
      TORCH_CHECK(
          false,
          "engram_uva_lookup_dequant_norm_rdna2: unsupported scale dtype ",
          scale_uva->scalar_type());
    }
  }

  const void* w_ptr = weight_uva.data_ptr();
  const int32_t* h_ptr = hashes.data_ptr<int32_t>();
  const int h_s0 = static_cast<int>(hashes.stride(0));
  const uint16_t* g_ptr = reinterpret_cast<const uint16_t*>(gamma.data_ptr());
  uint16_t* o_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());

  #define LAUNCH_UVA(WK, SK)                                                   \
    engram_uva_lookup_dequant_norm_kernel<OutT, WK, SK>                        \
        <<<grid, block, 0, stream>>>(w_ptr, scale_ptr, h_ptr, h_s0,            \
                                     head_start, local_cols, dim, vocab_start, \
                                     vocab_rows, g_ptr, eps, o_ptr)

  switch (wk) {
    case EngramWeightKind::kInt8:
      switch (sk) {
        case EngramScaleKind::kNone:
          LAUNCH_UVA(EngramWeightKind::kInt8, EngramScaleKind::kNone);
          break;
        case EngramScaleKind::kFp16:
          LAUNCH_UVA(EngramWeightKind::kInt8, EngramScaleKind::kFp16);
          break;
        case EngramScaleKind::kBf16:
          LAUNCH_UVA(EngramWeightKind::kInt8, EngramScaleKind::kBf16);
          break;
        case EngramScaleKind::kFp32:
          LAUNCH_UVA(EngramWeightKind::kInt8, EngramScaleKind::kFp32);
          break;
      }
      break;
    case EngramWeightKind::kFp8E4M3:
      switch (sk) {
        case EngramScaleKind::kNone:
          LAUNCH_UVA(EngramWeightKind::kFp8E4M3, EngramScaleKind::kNone);
          break;
        case EngramScaleKind::kFp16:
          LAUNCH_UVA(EngramWeightKind::kFp8E4M3, EngramScaleKind::kFp16);
          break;
        case EngramScaleKind::kBf16:
          LAUNCH_UVA(EngramWeightKind::kFp8E4M3, EngramScaleKind::kBf16);
          break;
        case EngramScaleKind::kFp32:
          LAUNCH_UVA(EngramWeightKind::kFp8E4M3, EngramScaleKind::kFp32);
          break;
      }
      break;
    case EngramWeightKind::kFp16:
      LAUNCH_UVA(EngramWeightKind::kFp16, EngramScaleKind::kNone);
      break;
    case EngramWeightKind::kBf16:
      LAUNCH_UVA(EngramWeightKind::kBf16, EngramScaleKind::kNone);
      break;
  }
  #undef LAUNCH_UVA
}

#endif  // __HIP__RDNA2__ || !__HIP_DEVICE_COMPILE__

}  // namespace hy4
}  // namespace rdna
}  // namespace vllm

torch::Tensor engram_hash_ids_rdna2(
    torch::Tensor input_ids, torch::Tensor token_map,
    torch::Tensor query_start_loc, torch::Tensor seq_lens,
    torch::Tensor lookback_token_ids, torch::Tensor multipliers,
    torch::Tensor primes, torch::Tensor offsets, torch::Tensor visual_ids,
    int64_t num_actual_tokens, int64_t pad_id, int64_t layout_pad_token_id,
    int64_t dead_id) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  TORCH_CHECK(input_ids.dim() == 1, "engram_hash_ids_rdna2: 1D input_ids");
  TORCH_CHECK(token_map.scalar_type() == at::kInt && token_map.is_contiguous());
  TORCH_CHECK(query_start_loc.scalar_type() == at::kInt &&
              query_start_loc.is_contiguous());
  TORCH_CHECK(seq_lens.scalar_type() == at::kInt && seq_lens.is_contiguous());
  TORCH_CHECK(multipliers.scalar_type() == at::kLong &&
              multipliers.is_contiguous());
  TORCH_CHECK(primes.scalar_type() == at::kLong && primes.is_contiguous());
  TORCH_CHECK(offsets.scalar_type() == at::kLong && offsets.is_contiguous());
  TORCH_CHECK(visual_ids.scalar_type() == at::kLong &&
              visual_ids.is_contiguous());

  const at::cuda::CUDAGuard device_guard(input_ids.device());
  const int num_tokens = static_cast<int>(input_ids.numel());
  const int num_layers = static_cast<int>(multipliers.size(0));
  const int max_ngram = static_cast<int>(multipliers.size(1));
  const int n_hash_cols = static_cast<int>(offsets.size(1));
  TORCH_CHECK(
      max_ngram >= 2 && n_hash_cols % (max_ngram - 1) == 0,
      "engram_hash_ids_rdna2: n_hash_cols must be divisible by max_ngram - 1");
  const int num_heads = n_hash_cols / (max_ngram - 1);
  TORCH_CHECK(primes.numel() == static_cast<int64_t>(num_layers) * n_hash_cols,
              "engram_hash_ids_rdna2: primes element count mismatch");
  const int num_reqs = static_cast<int>(seq_lens.numel());

  auto out = torch::empty({num_layers, num_tokens, n_hash_cols},
                          input_ids.options().dtype(torch::kInt32));
  if (num_tokens == 0) return out;
  if (num_reqs == 0 || num_actual_tokens == 0) {
    out.fill_(-1);
    return out;
  }

  TORCH_CHECK(lookback_token_ids.dim() == 2 &&
              lookback_token_ids.size(1) == max_ngram - 1);

  auto input_c = input_ids.contiguous();
  const int threads = 128;
  dim3 grid((num_tokens + threads - 1) / threads, num_layers);
  dim3 block(threads);
  auto stream = at::cuda::getCurrentCUDAStream();

  const int32_t* tmap = token_map.data_ptr<int32_t>();
  const int32_t* qsl = query_start_loc.data_ptr<int32_t>();
  const int32_t* sl = seq_lens.data_ptr<int32_t>();
  const int64_t* mult = multipliers.data_ptr<int64_t>();
  const int64_t* prm = primes.data_ptr<int64_t>();
  const int64_t* off = offsets.data_ptr<int64_t>();
  const int64_t* vis =
      visual_ids.numel() > 0 ? visual_ids.data_ptr<int64_t>() : nullptr;

  #define DISPATCH_HASH(IDT, LBT)                                            \
    vllm::rdna::hy4::engram_hash_ids_kernel<IDT, LBT>                        \
        <<<grid, block, 0, stream>>>(                                        \
            input_c.data_ptr<IDT>(), tmap, qsl, sl,                          \
            lookback_token_ids.data_ptr<LBT>(), mult, prm, off, vis,         \
            out.data_ptr<int32_t>(), num_tokens, num_reqs, num_layers,       \
            max_ngram, num_heads, n_hash_cols,                               \
            static_cast<int>(token_map.numel()),                             \
            static_cast<int>(lookback_token_ids.size(1)),                    \
            static_cast<int>(lookback_token_ids.stride(0)),                  \
            static_cast<int>(lookback_token_ids.stride(1)),                  \
            static_cast<int>(visual_ids.numel()), num_actual_tokens, pad_id, \
            layout_pad_token_id, dead_id)

  if (input_c.scalar_type() == at::kInt &&
      lookback_token_ids.scalar_type() == at::kInt) {
    DISPATCH_HASH(int32_t, int32_t);
  } else if (input_c.scalar_type() == at::kInt &&
             lookback_token_ids.scalar_type() == at::kLong) {
    DISPATCH_HASH(int32_t, int64_t);
  } else if (input_c.scalar_type() == at::kLong &&
             lookback_token_ids.scalar_type() == at::kInt) {
    DISPATCH_HASH(int64_t, int32_t);
  } else if (input_c.scalar_type() == at::kLong &&
             lookback_token_ids.scalar_type() == at::kLong) {
    DISPATCH_HASH(int64_t, int64_t);
  } else {
    TORCH_CHECK(false, "engram_hash_ids_rdna2: expected int32/int64 ids");
  }
  #undef DISPATCH_HASH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
#else
  TORCH_CHECK(false, "engram_hash_ids_rdna2 requires gfx1030");
#endif
}

torch::Tensor engram_uva_lookup_dequant_norm_rdna2(
    torch::Tensor weight_uva, c10::optional<torch::Tensor> scale_uva,
    torch::Tensor hashes, int64_t head_start, int64_t head_end,
    int64_t vocab_start, torch::Tensor gamma, double eps) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  TORCH_CHECK(weight_uva.dim() == 2 && weight_uva.is_contiguous());
  TORCH_CHECK(hashes.dim() == 2 && hashes.scalar_type() == at::kInt &&
              hashes.stride(1) == 1);
  TORCH_CHECK(gamma.dim() == 2 && gamma.is_contiguous());
  const int num_tokens = static_cast<int>(hashes.size(0));
  const int local_cols = static_cast<int>(head_end - head_start);
  const int dim = static_cast<int>(weight_uva.size(1));
  TORCH_CHECK(gamma.size(0) == local_cols && gamma.size(1) == dim);

  const at::cuda::CUDAGuard device_guard(gamma.device());
  auto out = torch::empty({num_tokens, local_cols * dim}, gamma.options());
  if (num_tokens == 0 || local_cols == 0) {
    if (out.numel() > 0) out.zero_();
    return out;
  }

  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t vocab_rows = weight_uva.size(0);
  if (gamma.scalar_type() == at::kHalf) {
    vllm::rdna::hy4::dispatch_uva_lookup<vllm::rdna::Fp16>(
        weight_uva, scale_uva, hashes, static_cast<int>(head_start), local_cols,
        dim, vocab_start, vocab_rows, gamma, static_cast<float>(eps), out,
        num_tokens, stream);
  } else if (gamma.scalar_type() == at::kBFloat16) {
    vllm::rdna::hy4::dispatch_uva_lookup<vllm::rdna::Bf16>(
        weight_uva, scale_uva, hashes, static_cast<int>(head_start), local_cols,
        dim, vocab_start, vocab_rows, gamma, static_cast<float>(eps), out,
        num_tokens, stream);
  } else {
    TORCH_CHECK(
        false, "engram_uva_lookup_dequant_norm_rdna2: gamma must be fp16/bf16");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
#else
  TORCH_CHECK(false, "engram_uva_lookup_dequant_norm_rdna2 requires gfx1030");
#endif
}

torch::Tensor engram_gated_update_rdna2(
    torch::Tensor hidden, torch::Tensor proj, torch::Tensor hashes,
    torch::Tensor key_norm, torch::Tensor query_norm, torch::Tensor pre_gamma,
    torch::Tensor hc_scales, double eps) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  TORCH_CHECK(hidden.dim() == 3 && proj.dim() == 2 && hashes.dim() == 2);
  TORCH_CHECK(hidden.stride(2) == 1 && proj.stride(1) == 1 &&
              hashes.stride(1) == 1);
  TORCH_CHECK(hashes.scalar_type() == at::kInt);
  const int num_tokens = static_cast<int>(hidden.size(0));
  const int hc_mult = static_cast<int>(hidden.size(1));
  const int dim = static_cast<int>(hidden.size(2));
  TORCH_CHECK(proj.size(0) == num_tokens &&
              proj.size(1) == (hc_mult + 1) * dim);

  const at::cuda::CUDAGuard device_guard(hidden.device());
  auto out = torch::empty_like(hidden);
  if (num_tokens == 0) return out;

  auto kn = key_norm.contiguous();
  auto qn = query_norm.contiguous();
  auto pg = pre_gamma.contiguous();
  auto hs = hc_scales.contiguous();

  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(num_tokens * hc_mult);
  dim3 block(256);

  if (hidden.scalar_type() == at::kHalf) {
    vllm::rdna::hy4::engram_gated_update_kernel<vllm::rdna::Fp16>
        <<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(hidden.data_ptr()),
            reinterpret_cast<const uint16_t*>(proj.data_ptr()),
            hashes.data_ptr<int32_t>(),
            reinterpret_cast<const uint16_t*>(kn.data_ptr()),
            reinterpret_cast<const uint16_t*>(qn.data_ptr()),
            reinterpret_cast<const uint16_t*>(pg.data_ptr()),
            reinterpret_cast<const uint16_t*>(hs.data_ptr()),
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            static_cast<int>(hidden.stride(0)),
            static_cast<int>(hidden.stride(1)),
            static_cast<int>(proj.stride(0)),
            static_cast<int>(hashes.stride(0)), static_cast<int>(out.stride(0)),
            static_cast<int>(out.stride(1)), static_cast<int>(hashes.size(1)),
            dim, hc_mult, static_cast<float>(eps));
  } else if (hidden.scalar_type() == at::kBFloat16) {
    vllm::rdna::hy4::engram_gated_update_kernel<vllm::rdna::Bf16>
        <<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(hidden.data_ptr()),
            reinterpret_cast<const uint16_t*>(proj.data_ptr()),
            hashes.data_ptr<int32_t>(),
            reinterpret_cast<const uint16_t*>(kn.data_ptr()),
            reinterpret_cast<const uint16_t*>(qn.data_ptr()),
            reinterpret_cast<const uint16_t*>(pg.data_ptr()),
            reinterpret_cast<const uint16_t*>(hs.data_ptr()),
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            static_cast<int>(hidden.stride(0)),
            static_cast<int>(hidden.stride(1)),
            static_cast<int>(proj.stride(0)),
            static_cast<int>(hashes.stride(0)), static_cast<int>(out.stride(0)),
            static_cast<int>(out.stride(1)), static_cast<int>(hashes.size(1)),
            dim, hc_mult, static_cast<float>(eps));
  } else {
    TORCH_CHECK(false, "engram_gated_update_rdna2: expected fp16 or bf16");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
#else
  TORCH_CHECK(false, "engram_gated_update_rdna2 requires gfx1030");
#endif
}

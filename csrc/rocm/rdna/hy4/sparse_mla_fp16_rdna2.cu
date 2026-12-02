// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Sparse & Sliding-Window FP16/BF16 MLA attention kernel for HYV4-Flash on
// RDNA2 (gfx1030) — zero Triton on the hot path:
//   - Mode A (sliding_window <= 0): top-k sparse token indices [T, K] with
//     inline logical->physical page lookup via block_table[req, tok / bs].
//   - Mode B (sliding_window > 0): inline causal sliding window
//     [max(0, pos - sliding_window + 1), pos] without external index buffers.
//
// Architecture:
//   - Wave32 (32 threads) per CTA holding Q (576 dims -> 16 NoPE + 2 RoPE/lane)
//     and FP32 accumulator (16 NoPE dims/lane -> zero LDS reduction for V).
//   - Double-buffered 2 * 576 * 2B = 2304 B LDS for coalesced uint4 KV loads.
//   - Split-KV flash-decoding when num_actual_tokens <= 32, using persistent
//     per-device workspace tensors (no per-step cudaMalloc / fragmentation).
//   - Exact learnable per-head attention sink folded cleanly into online
//   softmax.

#include <torch/all.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <cmath>
#include <unordered_map>

#include "../common/convert.cuh"

#if defined(__HIPCC__) && defined(__gfx1030__)
  #define __HIP__RDNA2__
#endif

namespace vllm {
namespace rdna {
namespace hy4 {

#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)

constexpr int kNopeDim = 512;
constexpr int kRopeDim = 64;
constexpr int kCombDim = kNopeDim + kRopeDim;  // 576
constexpr int kNopePerLane = kNopeDim / 32;    // 16
constexpr int kRopePerLane = kRopeDim / 32;    // 2
constexpr int kHeadsPerCta = 2;  // 2 heads/CTA -> 56 VGPRs, high occupancy
constexpr int kMaxDecodeSplits = 32;
constexpr int kSplitKvChunk = 128;

struct SparseMLAWorkspace {
  torch::Tensor partial_ml;   // [max_q * max_h * max_splits, 2] float32 (m, l)
  torch::Tensor partial_acc;  // [max_q * max_h * max_splits, 512] float32

  void ensure(int64_t total_slots, const at::Device& dev) {
    if (!partial_ml.defined() || partial_ml.device() != dev ||
        partial_ml.size(0) < total_slots) {
      const auto opts = torch::TensorOptions().dtype(torch::kFloat).device(dev);
      partial_ml = torch::empty({total_slots, 2}, opts);
      partial_acc = torch::empty({total_slots, kNopeDim}, opts);
    }
  }
};

static SparseMLAWorkspace& get_sparse_mla_workspace() {
  static SparseMLAWorkspace ws;
  return ws;
}

template <typename ScalarT, bool IS_SWA, bool SPLIT>
__global__ __launch_bounds__(32) void sparse_mla_fp16_kernel(
    const uint16_t* __restrict__ q_nope,  // [T, H, 512]
    const uint16_t* __restrict__ q_pe,    // [T, H, 64]
    int q_nope_s0, int q_nope_s1, int q_pe_s0, int q_pe_s1,
    const uint16_t* __restrict__ kv_cache,  // [num_blocks, block_size, 576]
    int64_t kv_s0, int64_t kv_s1, int block_size,
    const int32_t* __restrict__ block_table,  // [num_reqs, max_blocks]
    int block_table_s0, int max_blocks,
    const int32_t* __restrict__ query_start_loc,  // [num_reqs + 1]
    const int32_t* __restrict__ seq_lens,         // [num_reqs]
    const int32_t* __restrict__ topk_indices,     // [T, K] or nullptr
    int topk_s0, int topk_k,
    const float* __restrict__ attn_sink,  // [H] or nullptr
    uint16_t* __restrict__ out,           // [T, H, 512]
    int out_s0, int out_s1,
    float* __restrict__ partial_ml,   // [T, H, S, 2]
    float* __restrict__ partial_acc,  // [T, H, S, 512]
    float sm_scale, int sliding_window, int num_actual_tokens, int num_reqs,
    int num_heads, int num_splits, int split_kv_chunk) {
  const int t = blockIdx.x;
  const int h_base = blockIdx.y * kHeadsPerCta;
  const int split = SPLIT ? blockIdx.z : 0;
  const int lane = threadIdx.x;

  if (t >= num_actual_tokens) {
    if (!SPLIT && split == 0 && t < num_actual_tokens) return;
    if (!SPLIT && t >= num_actual_tokens) {
  #pragma unroll
      for (int hh = 0; hh < kHeadsPerCta; ++hh) {
        const int h = h_base + hh;
        if (h < num_heads) {
          uint16_t* dst = out + static_cast<int64_t>(t) * out_s0 +
                          static_cast<int64_t>(h) * out_s1;
          for (int d = 0; d < kNopePerLane; ++d) {
            dst[lane * kNopePerLane + d] = 0;
          }
        }
      }
    }
    return;
  }

  // Locate request id from query_start_loc[1..num_reqs].
  int lo_r = 0;
  int hi_r = num_reqs;
  while (lo_r < hi_r) {
    const int mid = (lo_r + hi_r) >> 1;
    if (t >= query_start_loc[mid + 1]) {
      lo_r = mid + 1;
    } else {
      hi_r = mid;
    }
  }
  const int req = min(lo_r, num_reqs - 1);
  const int start = query_start_loc[req];
  const int end = query_start_loc[req + 1];
  const int seq_len = seq_lens[req];

  int total_kv = 0;
  int win_start = 0;
  if constexpr (IS_SWA) {
    const int pos = seq_len - (end - start) + (t - start);
    if (pos >= 0 && t < query_start_loc[num_reqs]) {
      win_start = max(0, pos - sliding_window + 1);
      total_kv = pos - win_start + 1;
    }
  } else {
    if (t < query_start_loc[num_reqs]) {
      total_kv = topk_k;
    }
  }

  const int kv_lo = SPLIT ? (split * split_kv_chunk) : 0;
  const int kv_hi = SPLIT ? min(total_kv, kv_lo + split_kv_chunk) : total_kv;

  // Load query vectors for this CTA's head slice into registers.
  float qn[kHeadsPerCta][kNopePerLane];
  float qr[kHeadsPerCta][kRopePerLane];
  float acc[kHeadsPerCta][kNopePerLane];
  float m_i[kHeadsPerCta];
  float l_i[kHeadsPerCta];

  #pragma unroll
  for (int hh = 0; hh < kHeadsPerCta; ++hh) {
    const int h = h_base + hh;
    m_i[hh] = -INFINITY;
    l_i[hh] = 0.0f;
  #pragma unroll
    for (int j = 0; j < kNopePerLane; ++j) acc[hh][j] = 0.0f;
    if (h < num_heads) {
      const uint16_t* qn_p = q_nope + static_cast<int64_t>(t) * q_nope_s0 +
                             static_cast<int64_t>(h) * q_nope_s1;
      const uint16_t* qr_p = q_pe + static_cast<int64_t>(t) * q_pe_s0 +
                             static_cast<int64_t>(h) * q_pe_s1;
  #pragma unroll
      for (int j = 0; j < kNopePerLane; ++j) {
        qn[hh][j] = ScalarT::to_float(qn_p[lane * kNopePerLane + j]);
      }
  #pragma unroll
      for (int j = 0; j < kRopePerLane; ++j) {
        qr[hh][j] = ScalarT::to_float(qr_p[lane * kRopePerLane + j]);
      }
    }
  }

  if (kv_hi > kv_lo) {
    // Double-buffered 576-half LDS = 2 * 576 * 2 = 2304 bytes.
    // 576 halves = 72 uint4 (128-bit) vectors; 32 threads load 72 -> 2.25
    // iters.
    __shared__ uint4 s_kv[2][kCombDim / 8];
    const int32_t* bt_row =
        block_table + static_cast<int64_t>(req) * block_table_s0;
    const int32_t* tk_row =
        IS_SWA ? nullptr : (topk_indices + static_cast<int64_t>(t) * topk_s0);

    auto resolve_tok = [&](int k_idx) -> int {
      if constexpr (IS_SWA) {
        return win_start + k_idx;
      } else {
        return tk_row[k_idx];
      }
    };

    auto load_kv_buf = [&](int tok_pos, int buf) {
      if (tok_pos < 0 || tok_pos >= seq_len) return;
      const int blk_idx = tok_pos / block_size;
      if (blk_idx >= max_blocks) return;
      const int phys_blk = bt_row[blk_idx];
      if (phys_blk < 0) return;
      const int blk_off = tok_pos % block_size;
      const uint16_t* src_u16 = kv_cache +
                                static_cast<int64_t>(phys_blk) * kv_s0 +
                                static_cast<int64_t>(blk_off) * kv_s1;
      const uint4* src = reinterpret_cast<const uint4*>(src_u16);
  #pragma unroll
      for (int i = lane; i < kCombDim / 8; i += 32) {
        s_kv[buf][i] = src[i];
      }
    };

    int cur_tok = resolve_tok(kv_lo);
    load_kv_buf(cur_tok, 0);
    __syncthreads();

    for (int k = kv_lo; k < kv_hi; ++k) {
      const int buf = (k - kv_lo) & 1;
      const int next_tok = (k + 1 < kv_hi) ? resolve_tok(k + 1) : -1;
      if (k + 1 < kv_hi) {
        // In sparse mode, topk indices are packed ascending followed by -1
        // padding.
        load_kv_buf(next_tok, buf ^ 1);
      }

      if (cur_tok >= 0 && cur_tok < seq_len) {
        const uint16_t* smem_h = reinterpret_cast<const uint16_t*>(s_kv[buf]);
        float kn[kNopePerLane];
        float kr[kRopePerLane];
  #pragma unroll
        for (int j = 0; j < kNopePerLane; ++j) {
          kn[j] = ScalarT::to_float(smem_h[lane * kNopePerLane + j]);
        }
  #pragma unroll
        for (int j = 0; j < kRopePerLane; ++j) {
          kr[j] = ScalarT::to_float(smem_h[kNopeDim + lane * kRopePerLane + j]);
        }

  #pragma unroll
        for (int hh = 0; hh < kHeadsPerCta; ++hh) {
          if (h_base + hh >= num_heads) continue;
          float partial = 0.0f;
  #pragma unroll
          for (int j = 0; j < kNopePerLane; ++j) {
            partial += qn[hh][j] * kn[j];
          }
  #pragma unroll
          for (int j = 0; j < kRopePerLane; ++j) {
            partial += qr[hh][j] * kr[j];
          }
  #pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            partial += __shfl_xor(partial, off);
          }
          const float score = partial * sm_scale;
          const float m_new = fmaxf(m_i[hh], score);
          const float alpha =
              (m_i[hh] == -INFINITY) ? 0.0f : expf(m_i[hh] - m_new);
          const float p = expf(score - m_new);
          l_i[hh] = l_i[hh] * alpha + p;
  #pragma unroll
          for (int j = 0; j < kNopePerLane; ++j) {
            acc[hh][j] = acc[hh][j] * alpha + p * kn[j];
          }
          m_i[hh] = m_new;
        }
      }
      cur_tok = next_tok;
      __syncthreads();
    }
  }

  if constexpr (SPLIT) {
  #pragma unroll
    for (int hh = 0; hh < kHeadsPerCta; ++hh) {
      const int h = h_base + hh;
      if (h >= num_heads) continue;
      const int64_t slot =
          (static_cast<int64_t>(t) * num_heads + h) * num_splits + split;
      if (lane == 0) {
        partial_ml[slot * 2 + 0] = m_i[hh];
        partial_ml[slot * 2 + 1] = l_i[hh];
      }
      float* pacc = partial_acc + slot * kNopeDim;
  #pragma unroll
      for (int j = 0; j < kNopePerLane; ++j) {
        pacc[lane * kNopePerLane + j] = acc[hh][j];
      }
    }
  } else {
  #pragma unroll
    for (int hh = 0; hh < kHeadsPerCta; ++hh) {
      const int h = h_base + hh;
      if (h >= num_heads) continue;
      uint16_t* dst = out + static_cast<int64_t>(t) * out_s0 +
                      static_cast<int64_t>(h) * out_s1;
      if (l_i[hh] <= 0.0f) {
  #pragma unroll
        for (int j = 0; j < kNopePerLane; ++j) dst[lane * kNopePerLane + j] = 0;
        continue;
      }
      const float sink = attn_sink ? attn_sink[h] : -INFINITY;
      float m_fin = m_i[hh];
      if (sink > -1e30f) m_fin = fmaxf(m_fin, sink);
      const float alpha = expf(m_i[hh] - m_fin);
      const float l_fin =
          ((sink > -1e30f) ? expf(sink - m_fin) : 0.0f) + l_i[hh] * alpha;
      const float inv_l = (l_fin > 0.0f) ? (1.0f / l_fin) : 0.0f;
  #pragma unroll
      for (int j = 0; j < kNopePerLane; ++j) {
        dst[lane * kNopePerLane + j] =
            ScalarT::from_float((alpha * acc[hh][j]) * inv_l);
      }
    }
  }
}

template <typename ScalarT>
__global__ __launch_bounds__(32) void sparse_mla_combine_kernel(
    const float* __restrict__ partial_ml,   // [T, H, S, 2]
    const float* __restrict__ partial_acc,  // [T, H, S, 512]
    const float* __restrict__ attn_sink,    // [H] or nullptr
    uint16_t* __restrict__ out,             // [T, H, 512]
    int out_s0, int out_s1, int num_actual_tokens, int num_heads,
    int num_splits) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int lane = threadIdx.x;
  if (h >= num_heads) return;

  uint16_t* dst =
      out + static_cast<int64_t>(t) * out_s0 + static_cast<int64_t>(h) * out_s1;
  if (t >= num_actual_tokens) {
  #pragma unroll
    for (int j = 0; j < kNopePerLane; ++j) dst[lane * kNopePerLane + j] = 0;
    return;
  }

  const int64_t base_slot =
      (static_cast<int64_t>(t) * num_heads + h) * num_splits;
  float m_max = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    if (partial_ml[(base_slot + s) * 2 + 1] > 0.0f) {
      m_max = fmaxf(m_max, partial_ml[(base_slot + s) * 2 + 0]);
    }
  }
  if (m_max == -INFINITY) {
  #pragma unroll
    for (int j = 0; j < kNopePerLane; ++j) dst[lane * kNopePerLane + j] = 0;
    return;
  }

  const float sink = attn_sink ? attn_sink[h] : -INFINITY;
  if (sink > -1e30f) m_max = fmaxf(m_max, sink);

  float l_tot = (sink > -1e30f) ? expf(sink - m_max) : 0.0f;
  float acc[kNopePerLane];
  #pragma unroll
  for (int j = 0; j < kNopePerLane; ++j) acc[j] = 0.0f;

  for (int s = 0; s < num_splits; ++s) {
    const float ls = partial_ml[(base_slot + s) * 2 + 1];
    if (ls <= 0.0f) continue;
    const float ms = partial_ml[(base_slot + s) * 2 + 0];
    const float alpha = expf(ms - m_max);
    l_tot += ls * alpha;
    const float* pacc = partial_acc + (base_slot + s) * kNopeDim;
  #pragma unroll
    for (int j = 0; j < kNopePerLane; ++j) {
      acc[j] += alpha * pacc[lane * kNopePerLane + j];
    }
  }
  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  #pragma unroll
  for (int j = 0; j < kNopePerLane; ++j) {
    dst[lane * kNopePerLane + j] = ScalarT::from_float(acc[j] * inv_l);
  }
}

#endif  // __HIP__RDNA2__ || !__HIP_DEVICE_COMPILE__

}  // namespace hy4
}  // namespace rdna
}  // namespace vllm

torch::Tensor sparse_mla_fp16_rdna2(
    torch::Tensor q_nope, torch::Tensor q_pe, torch::Tensor kv_cache,
    torch::Tensor block_table, torch::Tensor query_start_loc,
    torch::Tensor seq_lens, c10::optional<torch::Tensor> topk_indices,
    torch::Tensor attn_sink, double sm_scale, int64_t sliding_window,
    int64_t num_actual_tokens) {
#if defined(__HIP__RDNA2__) || !defined(__HIP_DEVICE_COMPILE__)
  TORCH_CHECK(q_nope.dim() == 3 && q_nope.size(2) == 512);
  TORCH_CHECK(q_pe.dim() == 3 && q_pe.size(2) == 64);
  TORCH_CHECK(q_nope.size(0) == q_pe.size(0) && q_nope.size(1) == q_pe.size(1));
  TORCH_CHECK(kv_cache.dim() == 3 && kv_cache.size(2) == 576);
  TORCH_CHECK(q_nope.stride(2) == 1 && q_pe.stride(2) == 1 &&
              kv_cache.stride(2) == 1);
  TORCH_CHECK(block_table.scalar_type() == at::kInt &&
              query_start_loc.scalar_type() == at::kInt &&
              seq_lens.scalar_type() == at::kInt);

  const at::cuda::CUDAGuard device_guard(q_nope.device());
  const int total_tokens = static_cast<int>(q_nope.size(0));
  const int num_heads = static_cast<int>(q_nope.size(1));
  const int num_reqs = static_cast<int>(seq_lens.numel());
  const int block_size = static_cast<int>(kv_cache.size(1));
  const int max_blocks = static_cast<int>(block_table.size(1));

  auto out = torch::empty({total_tokens, num_heads, 512}, q_nope.options());
  if (total_tokens == 0) return out;
  if (num_actual_tokens == 0 || num_reqs == 0) {
    out.zero_();
    return out;
  }

  const bool is_swa = (sliding_window > 0);
  int topk_k = 0;
  int topk_s0 = 0;
  const int32_t* topk_ptr = nullptr;
  if (!is_swa) {
    TORCH_CHECK(topk_indices.has_value() && topk_indices->defined());
    TORCH_CHECK(topk_indices->scalar_type() == at::kInt &&
                topk_indices->dim() == 2 && topk_indices->stride(1) == 1);
    topk_ptr = topk_indices->data_ptr<int32_t>();
    topk_k = static_cast<int>(topk_indices->size(1));
    topk_s0 = static_cast<int>(topk_indices->stride(0));
  }

  auto sink_c = attn_sink.defined() && attn_sink.numel() > 0
                    ? attn_sink.to(torch::kFloat).contiguous()
                    : torch::Tensor();
  const float* sink_ptr = sink_c.defined() ? sink_c.data_ptr<float>() : nullptr;

  const int head_blocks = (num_heads + vllm::rdna::hy4::kHeadsPerCta - 1) /
                          vllm::rdna::hy4::kHeadsPerCta;
  const int n_tok = static_cast<int>(num_actual_tokens);

  int num_splits = 1;
  int split_kv_chunk = vllm::rdna::hy4::kSplitKvChunk;
  if (n_tok <= 64) {
    const int max_kv = is_swa ? static_cast<int>(sliding_window) : topk_k;
    const int max_cover =
        vllm::rdna::hy4::kMaxDecodeSplits * vllm::rdna::hy4::kSplitKvChunk;
    if (max_kv > max_cover) {
      split_kv_chunk = (max_kv + vllm::rdna::hy4::kMaxDecodeSplits - 1) /
                       vllm::rdna::hy4::kMaxDecodeSplits;
    }
    num_splits =
        std::min(vllm::rdna::hy4::kMaxDecodeSplits,
                 std::max(1, (max_kv + split_kv_chunk - 1) / split_kv_chunk));
  }

  auto stream = at::cuda::getCurrentCUDAStream();
  auto bt = block_table.contiguous();
  auto qsl = query_start_loc.contiguous();
  auto sl = seq_lens.contiguous();

  float* pml = nullptr;
  float* pacc = nullptr;
  if (num_splits > 1) {
    auto& ws = vllm::rdna::hy4::get_sparse_mla_workspace();
    const int64_t needed_slots = std::max<int64_t>(
        static_cast<int64_t>(total_tokens) * num_heads * num_splits,
        64LL * 16 * 16);
    ws.ensure(needed_slots, q_nope.device());
    pml = ws.partial_ml.data_ptr<float>();
    pacc = ws.partial_acc.data_ptr<float>();
  }

  dim3 grid(total_tokens, head_blocks, num_splits);

  auto launch = [&](auto scalar_tag, auto swa_tag, auto split_tag) {
    using ScalarT = decltype(scalar_tag);
    constexpr bool SWA = decltype(swa_tag)::value;
    constexpr bool SPL = decltype(split_tag)::value;
    vllm::rdna::hy4::sparse_mla_fp16_kernel<ScalarT, SWA, SPL>
        <<<grid, 32, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(q_nope.data_ptr()),
            reinterpret_cast<const uint16_t*>(q_pe.data_ptr()),
            static_cast<int>(q_nope.stride(0)),
            static_cast<int>(q_nope.stride(1)),
            static_cast<int>(q_pe.stride(0)), static_cast<int>(q_pe.stride(1)),
            reinterpret_cast<const uint16_t*>(kv_cache.data_ptr()),
            kv_cache.stride(0), kv_cache.stride(1), block_size,
            bt.data_ptr<int32_t>(), static_cast<int>(bt.stride(0)), max_blocks,
            qsl.data_ptr<int32_t>(), sl.data_ptr<int32_t>(), topk_ptr, topk_s0,
            topk_k, sink_ptr, reinterpret_cast<uint16_t*>(out.data_ptr()),
            static_cast<int>(out.stride(0)), static_cast<int>(out.stride(1)),
            pml, pacc, static_cast<float>(sm_scale),
            static_cast<int>(sliding_window), n_tok, num_reqs, num_heads,
            num_splits, split_kv_chunk);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if constexpr (SPL) {
      dim3 cgrid(total_tokens, num_heads);
      vllm::rdna::hy4::sparse_mla_combine_kernel<ScalarT>
          <<<cgrid, 32, 0, stream>>>(
              pml, pacc, sink_ptr, reinterpret_cast<uint16_t*>(out.data_ptr()),
              static_cast<int>(out.stride(0)), static_cast<int>(out.stride(1)),
              n_tok, num_heads, num_splits);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };

  auto dispatch_mode = [&](auto scalar_tag) {
    if (is_swa && num_splits > 1)
      launch(scalar_tag, std::true_type{}, std::true_type{});
    else if (is_swa && num_splits == 1)
      launch(scalar_tag, std::true_type{}, std::false_type{});
    else if (!is_swa && num_splits > 1)
      launch(scalar_tag, std::false_type{}, std::true_type{});
    else
      launch(scalar_tag, std::false_type{}, std::false_type{});
  };

  if (q_nope.scalar_type() == at::kHalf) {
    dispatch_mode(vllm::rdna::Fp16{});
  } else if (q_nope.scalar_type() == at::kBFloat16) {
    dispatch_mode(vllm::rdna::Bf16{});
  } else {
    TORCH_CHECK(false, "sparse_mla_fp16_rdna2: q_nope must be fp16/bf16");
  }
  return out;
#else
  TORCH_CHECK(false, "sparse_mla_fp16_rdna2 requires gfx1030");
#endif
}

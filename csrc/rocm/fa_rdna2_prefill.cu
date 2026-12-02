// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// GQA paged varlen prefill instantiations (FP16/BF16, 4D-V/5D-V) for
// FA-RDNA2 (gfx1030).

#include "fa_rdna2_common.cuh"
#include "fa_rdna2_kv_traits.cuh"
#include "fa_rdna2_prefill_gqa.cuh"

namespace {

using vllm::fa_rdna2::Bf16Paged5DTraits;
using vllm::fa_rdna2::Bf16SlotInnermostVTraits;
using vllm::fa_rdna2::Bf16SymmetricX8Traits;
using vllm::fa_rdna2::Fp16Paged5DTraits;
using vllm::fa_rdna2::Fp16SlotInnermostVTraits;
using vllm::fa_rdna2::Fp16SymmetricX8Traits;
using vllm::fa_rdna2::make_paged_5d_params;

bool is_u4_16b_aligned(const torch::Tensor& t, int innermost_dim) {
  return t.stride(innermost_dim) == 1 &&
         (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) == 0 &&
         ((t.stride(0) | t.stride(1) | t.stride(2)) & 7) == 0 &&
         (innermost_dim == 4 ? (t.stride(3) & 7) == 0 : (t.stride(4) & 7) == 0);
}

template <int HEAD_DIM, int HEADS_PER_CTA, int BR_STEP, typename Traits>
void launch_prefill_gqa(const torch::Tensor& Q, const torch::Tensor& key_cache,
                        const torch::Tensor& value_cache,
                        const torch::Tensor& block_table,
                        const torch::Tensor& cu_query_lens,
                        const torch::Tensor& seq_lens, int64_t block_size,
                        int64_t causal, int64_t sliding_window, double scale,
                        const torch::Tensor& out) {
  using IoT = typename Traits::IoT;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int H_kv = key_cache.size(1);
  const int max_blocks = block_table.size(0) > 1 ? (int)block_table.stride(0)
                                                 : (int)block_table.size(1);
  const int x_dim = key_cache.size(4);
  const int num_seqs = seq_lens.size(0);
  const int kv_group_num = H_q / H_kv;

  constexpr int BC_GQA = 32;
  constexpr int THREADS = 256;
  constexpr int DSK = HEAD_DIM + 8;
  const int num_groups = kv_group_num / HEADS_PER_CTA;
  const int max_q_blocks = (num_tokens + BR_STEP - 1) / BR_STEP;
  const dim3 grid(max_q_blocks * num_groups, H_kv, num_seqs);
  const dim3 block(THREADS);
  size_t smem;
  if constexpr (HEAD_DIM == 128) {
    smem = HEADS_PER_CTA * BR_STEP * DSK * sizeof(half) +
           2 * BC_GQA * DSK * sizeof(half) +
           2 * (BC_GQA / 2) * HEAD_DIM * sizeof(uint32_t);
  } else {
    smem = HEADS_PER_CTA * BR_STEP * DSK * sizeof(half) +
           BC_GQA * DSK * sizeof(half);
  }
  const auto kv_params =
      make_paged_5d_params(key_cache, value_cache, (int)block_size, x_dim);
  hipFuncSetAttribute(
      reinterpret_cast<const void*>(
          fa_prefill_paged_varlen_gqa_kernel<HEAD_DIM, HEADS_PER_CTA, BR_STEP,
                                             Traits>),
      hipFuncAttributeMaxDynamicSharedMemorySize, smem);
  fa_prefill_paged_varlen_gqa_kernel<HEAD_DIM, HEADS_PER_CTA, BR_STEP, Traits>
      <<<grid, block, smem, stream.stream()>>>(
          reinterpret_cast<const IoT*>(Q.data_ptr()),
          reinterpret_cast<const IoT*>(key_cache.data_ptr()),
          reinterpret_cast<const IoT*>(value_cache.data_ptr()),
          block_table.data_ptr<int>(), cu_query_lens.data_ptr<int>(),
          seq_lens.data_ptr<int>(), max_blocks, num_seqs,
          reinterpret_cast<IoT*>(out.data_ptr()), H_q, H_kv, kv_group_num,
          (float)scale, (int)causal, (int)sliding_window, kv_params);
  hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess,
              "fa_rdna2 GQA prefill launch failed: ", hipGetErrorString(err));
}

template <int HEAD_DIM, typename Traits>
void dispatch_gqa_heads(const torch::Tensor& Q, const torch::Tensor& key_cache,
                        const torch::Tensor& value_cache,
                        const torch::Tensor& block_table,
                        const torch::Tensor& cu_query_lens,
                        const torch::Tensor& seq_lens, int64_t block_size,
                        int64_t causal, int64_t sliding_window, double scale,
                        const torch::Tensor& out) {
  const int kv_group_num = Q.size(1) / key_cache.size(1);
  constexpr int ROWS = (HEAD_DIM == 128) ? 64 : 32;
  if (kv_group_num % 4 == 0) {
    launch_prefill_gqa<HEAD_DIM, 4, ROWS / 4, Traits>(
        Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
        block_size, causal, sliding_window, scale, out);
  } else if (kv_group_num % 2 == 0) {
    launch_prefill_gqa<HEAD_DIM, 2, ROWS / 2, Traits>(
        Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
        block_size, causal, sliding_window, scale, out);
  } else {
    launch_prefill_gqa<HEAD_DIM, 1, ROWS, Traits>(
        Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
        block_size, causal, sliding_window, scale, out);
  }
}

}  // namespace

void fa_rdna2_prefill_paged_varlen_gqa(
    torch::Tensor Q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor block_table, torch::Tensor cu_query_lens,
    torch::Tensor seq_lens, int64_t block_size, int64_t causal,
    int64_t sliding_window, double scale, torch::Tensor out) {
  TORCH_CHECK(Q.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda(),
              "Q/key_cache/value_cache must be on HIP device");
  TORCH_CHECK(
      block_table.is_cuda() && cu_query_lens.is_cuda() && seq_lens.is_cuda(),
      "block_table/cu_query_lens/seq_lens must be on HIP device");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32 &&
                  cu_query_lens.scalar_type() == torch::kInt32 &&
                  seq_lens.scalar_type() == torch::kInt32,
              "block_table/cu_query_lens/seq_lens must be int32");
  TORCH_CHECK(Q.dim() == 3 && key_cache.dim() == 5 && value_cache.dim() == 5 &&
                  key_cache.size(1) > 0,
              "Q must be [num_tokens, H_q, D] and key/value caches 5D");
  TORCH_CHECK(block_table.dim() == 2,
              "block_table must be [num_seqs, max_blocks]");
  TORCH_CHECK(Q.size(2) == 128 || Q.size(2) == 256,
              "GQA prefill supports D=128 and D=256");
  TORCH_CHECK(
      Q.scalar_type() == torch::kHalf || Q.scalar_type() == torch::kBFloat16,
      "GQA prefill supports fp16 and bf16");
  TORCH_CHECK(key_cache.scalar_type() == Q.scalar_type() &&
                  value_cache.scalar_type() == Q.scalar_type(),
              "key_cache/value_cache must match Q dtype");
  fa_check_io(Q, out);

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int H_kv = key_cache.size(1);
  const int num_seqs = seq_lens.size(0);
  TORCH_CHECK(num_tokens > 0 && num_seqs > 0,
              "num_tokens/num_seqs must be > 0");
  TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
  TORCH_CHECK(cu_query_lens.size(0) >= (int64_t)num_seqs + 1,
              "cu_query_lens must be at least [num_seqs+1]");

  const int x_dim = key_cache.size(4);
  const bool k_u4 = (x_dim == 8) && is_u4_16b_aligned(key_cache, 4);
  const bool slot_innermost_v =
      k_u4 && ((block_size & 7) == 0) && is_u4_16b_aligned(value_cache, 3);
  const bool symmetric_x8 =
      k_u4 && !slot_innermost_v && is_u4_16b_aligned(value_cache, 4);
  const bool bf16 = Q.scalar_type() == torch::kBFloat16;
  const int D = Q.size(2);

  if (D == 128) {
    if (bf16) {
      if (slot_innermost_v) {
        dispatch_gqa_heads<128, Bf16SlotInnermostVTraits>(
            Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
            block_size, causal, sliding_window, scale, out);
      } else if (symmetric_x8) {
        dispatch_gqa_heads<128, Bf16SymmetricX8Traits>(
            Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
            block_size, causal, sliding_window, scale, out);
      } else {
        dispatch_gqa_heads<128, Bf16Paged5DTraits>(
            Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
            block_size, causal, sliding_window, scale, out);
      }
    } else if (slot_innermost_v) {
      dispatch_gqa_heads<128, Fp16SlotInnermostVTraits>(
          Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
          block_size, causal, sliding_window, scale, out);
    } else if (symmetric_x8) {
      dispatch_gqa_heads<128, Fp16SymmetricX8Traits>(
          Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
          block_size, causal, sliding_window, scale, out);
    } else {
      dispatch_gqa_heads<128, Fp16Paged5DTraits>(
          Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
          block_size, causal, sliding_window, scale, out);
    }
  } else {
    if (bf16) {
      if (slot_innermost_v) {
        dispatch_gqa_heads<256, Bf16SlotInnermostVTraits>(
            Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
            block_size, causal, sliding_window, scale, out);
      } else if (symmetric_x8) {
        dispatch_gqa_heads<256, Bf16SymmetricX8Traits>(
            Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
            block_size, causal, sliding_window, scale, out);
      } else {
        dispatch_gqa_heads<256, Bf16Paged5DTraits>(
            Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
            block_size, causal, sliding_window, scale, out);
      }
    } else if (slot_innermost_v) {
      dispatch_gqa_heads<256, Fp16SlotInnermostVTraits>(
          Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
          block_size, causal, sliding_window, scale, out);
    } else if (symmetric_x8) {
      dispatch_gqa_heads<256, Fp16SymmetricX8Traits>(
          Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
          block_size, causal, sliding_window, scale, out);
    } else {
      dispatch_gqa_heads<256, Fp16Paged5DTraits>(
          Q, key_cache, value_cache, block_table, cu_query_lens, seq_lens,
          block_size, causal, sliding_window, scale, out);
    }
  }
}

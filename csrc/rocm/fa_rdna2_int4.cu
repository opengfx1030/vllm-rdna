// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Packed INT4 + FP16 block-scale (with optional Wave32 RHT) decode and prefill
// attention kernels for FA-RDNA2 (gfx1030).

#include <climits>
#include <cmath>

#include "fa_rdna2_common.cuh"
#include "fa_rdna2_kv_traits.cuh"
#include "fa_rdna2_prefill_gqa.cuh"
#include "rdna2_scratch.cuh"

namespace {

using vllm::fa_rdna2::Int4BlockTraits;
using vllm::fa_rdna2::make_int4_params;
using vllm::int4_kv::Int4KvLayout;

// Register-streaming INT4 split-K decode kernel (D=128 | D=256).
// Always runs 128 threads (4 Wave32s) for higher Wave32 CU occupancy, uses
// pipelined QK loads + coalesced 4-token pipelined V loads (uint32 = 8 nibbles
// per lane), and defers reduction to a single epilogue pass via ~4 KB LDS.
template <int HEAD_DIM>
__global__ __launch_bounds__(128)
    __attribute__((amdgpu_waves_per_eu(4, 8))) void fa_decode_paged_splitk_int4_reg_kernel(
        const half* __restrict__ Q, const uint8_t* __restrict__ key_cache,
        const uint8_t* __restrict__ value_cache,
        const int* __restrict__ block_table, const int* __restrict__ seq_lens,
        const int max_blocks, const int block_size,
        float* __restrict__ O_partial, float* __restrict__ M_partial,
        float* __restrict__ L_partial, const int num_tokens, const int H_q,
        const int H_kv, const int kv_splits, const int kv_group_num,
        const float scale, const int sliding_window,
        const int* __restrict__ cu_query_lens, const int num_seqs,
        const Int4KvLayout int4) {
  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256,
                "fa_decode_paged_splitk_int4_reg_kernel requires D=128 or 256");
  constexpr int THREADS = 128;
  constexpr int BC_INT4 = 32;
  constexpr int QK_LANES = HEAD_DIM / 16;               // 8 or 16
  constexpr int QK_TOKS_PER_STEP = THREADS / QK_LANES;  // 16 or 8
  constexpr int QK_STEPS = BC_INT4 / QK_TOKS_PER_STEP;  // 2 or 4
  constexpr int PV_LANES = HEAD_DIM / 8;                // 16 or 32
  constexpr int PV_GROUPS = THREADS / PV_LANES;         // 8 or 4
  constexpr int PV_STEPS = BC_INT4 / PV_GROUPS;         // 4 or 8
  constexpr int PV_BATCH = 4;

  const int token_idx = blockIdx.x;
  const int h_q = blockIdx.y;
  const int split = blockIdx.z;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (token_idx >= num_tokens || h_q >= H_q || split >= kv_splits) return;

  int seq_len;
  const int seq = fa_decode_token_seq(cu_query_lens, num_seqs, token_idx,
                                      seq_lens, seq_len);
  const int64_t partial_base =
      (static_cast<int64_t>(token_idx) * H_q + h_q) * kv_splits + split;
  if (seq_len <= 0) {
    for (int d = t; d < HEAD_DIM; d += THREADS) {
      O_partial[partial_base * HEAD_DIM + d] = 0.0f;
    }
    if (t == 0) {
      M_partial[partial_base] = -INFINITY;
      L_partial[partial_base] = 0.0f;
    }
    return;
  }

  __shared__ alignas(16) half sQ[HEAD_DIM];
  __shared__ float sScore[BC_INT4];
  __shared__ float sP[BC_INT4];
  __shared__ uint64_t s_int4_data[2][BC_INT4];
  __shared__ uint64_t s_int4_scales[2][BC_INT4];
  __shared__ float sReduce[PV_GROUPS * HEAD_DIM];
  __shared__ float sM_new;
  __shared__ float sL_inc;

  for (int d = t; d < HEAD_DIM; d += THREADS) {
    sQ[d] = Q[(static_cast<int64_t>(token_idx) * H_q + h_q) * HEAD_DIM + d];
  }
  __syncthreads();
  if (int4.use_rht) {
    vllm::int4_kv::rdna2_rht32_shared(sQ, HEAD_DIM, t, THREADS);
  }

  const int sub = t & (QK_LANES - 1);
  const int tok_in_step = t / QK_LANES;
  const int q_grp = sub >> 1;
  const uint4 q_u4_0 = *reinterpret_cast<const uint4*>(&sQ[sub * 16]);
  const uint4 q_u4_1 = *reinterpret_cast<const uint4*>(&sQ[sub * 16 + 8]);
  const half2* q_h2_0 = reinterpret_cast<const half2*>(&q_u4_0);
  const half2* q_h2_1 = reinterpret_cast<const half2*>(&q_u4_1);

  const int pv_lane = t & (PV_LANES - 1);
  const int pv_grp = t / PV_LANES;
  const int pv_meta_grp = pv_lane >> 2;
  const int64_t k_ss3 = int4.scale_stride[0][3];
  const int64_t v_meta_off =
      static_cast<int64_t>(pv_meta_grp) * int4.scale_stride[1][3];

  const float scale_log2 = scale * 1.4426950408889634f;
  float m_i = -INFINITY;
  float l_i = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float acc_bias = 0.0f;

  const int* my_block_table =
      block_table + static_cast<int64_t>(seq) * max_blocks;
  const int kv_lo = sliding_window > 0
                        ? max(0, seq_len - sliding_window) / BC_INT4 * BC_INT4
                        : 0;
  const int tokens_per_split =
      ((seq_len - kv_lo + kv_splits - 1) / kv_splits + BC_INT4 - 1) / BC_INT4 *
      BC_INT4;
  const int blk_start = kv_lo + split * tokens_per_split;
  const int blk_end = min(blk_start + tokens_per_split, seq_len);

  for (int n = blk_start; n < blk_end; n += BC_INT4) {
    const int blk_size = min(BC_INT4, blk_end - n);
    if (t < BC_INT4) {
      const int n_global = n + t;
      const bool ok = (t < blk_size);
      const int64_t physical_block =
          ok ? my_block_table[n_global / block_size] : 0;
      const int64_t slot = ok ? (n_global % block_size) : 0;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const auto& ds = int4.data_stride[side];
        const auto& ss = int4.scale_stride[side];
        const uint8_t* data = (side == 0) ? key_cache : value_cache;
        s_int4_data[side][t] = reinterpret_cast<uint64_t>(
            data + physical_block * ds[0] + static_cast<int64_t>(h_kv) * ds[1] +
            slot * ds[2]);
        s_int4_scales[side][t] = reinterpret_cast<uint64_t>(
            int4.scales[side] + physical_block * ss[0] +
            static_cast<int64_t>(h_kv) * ss[1] + slot * ss[2]);
      }
    }
    __syncthreads();

    uint32_t k_w0[QK_STEPS];
    uint32_t k_w1[QK_STEPS];
    uint32_t k_m[QK_STEPS];
    bool k_act[QK_STEPS];
#pragma unroll
    for (int step = 0; step < QK_STEPS; ++step) {
      const int n_local = step * QK_TOKS_PER_STEP + tok_in_step;
      const int kv_idx = n + n_local;
      const bool active =
          (n_local < blk_size) &&
          ((sliding_window <= 0) || (kv_idx >= seq_len - sliding_window));
      k_act[step] = active;
      if (active) {
        using GlobalDword = const uint32_t __attribute__((address_space(1)));
        const auto* k_ptr = reinterpret_cast<GlobalDword*>(
            s_int4_data[0][n_local] + static_cast<uint64_t>(sub * 8));
        k_w0[step] = k_ptr[0];
        k_w1[step] = k_ptr[1];
        const auto* k_meta_ptr = reinterpret_cast<GlobalDword*>(
            s_int4_scales[0][n_local] +
            static_cast<uint64_t>(static_cast<int64_t>(q_grp) * k_ss3));
        k_m[step] = *k_meta_ptr;
      } else {
        k_w0[step] = 0u;
        k_w1[step] = 0u;
        k_m[step] = 0u;
      }
    }

#pragma unroll
    for (int step = 0; step < QK_STEPS; ++step) {
      const int n_local = step * QK_TOKS_PER_STEP + tok_in_step;
      float partial = 0.0f;
      if (k_act[step]) {
        half2 scale_h2, min_h2;
        vllm::int4_kv::unpack_meta_word(k_m[step], scale_h2, min_h2);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const half2 k_h2 = vllm::int4_kv::int4_pair_from_meta(
              static_cast<uint8_t>((k_w0[step] >> (b * 8)) & 0xffu), scale_h2,
              min_h2);
          acc0 = fdot2(q_h2_0[b], k_h2, acc0);
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const half2 k_h2 = vllm::int4_kv::int4_pair_from_meta(
              static_cast<uint8_t>((k_w1[step] >> (b * 8)) & 0xffu), scale_h2,
              min_h2);
          acc1 = fdot2(q_h2_1[b], k_h2, acc1);
        }
        partial = acc0 + acc1;
      }
#pragma unroll
      for (int off = QK_LANES / 2; off > 0; off >>= 1) {
        partial += __shfl_xor(partial, off, QK_LANES);
      }
      if (sub == 0) {
        sScore[n_local] = k_act[step] ? (partial * scale_log2) : -INFINITY;
      }
    }
    __syncthreads();

    if (t < 32) {
      const float s_k = (t < blk_size) ? sScore[t] : -INFINITY;
      float mx = s_k;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, off, 32));
      }
      const float m_new = fmaxf(m_i, mx);
      const float p_k = (m_new > -INFINITY && t < blk_size && s_k > -INFINITY)
                            ? exp2f(s_k - m_new)
                            : 0.0f;
      float sm = p_k;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sm += __shfl_xor(sm, off, 32);
      }
      sP[t] = p_k;
      if (t == 0) {
        sM_new = m_new;
        sL_inc = sm;
      }
    }
    __syncthreads();

    const float m_new = sM_new;
    if (m_new > -INFINITY) {
      const float alpha = exp2f(m_i - m_new);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[j] *= alpha;
      }
      acc_bias *= alpha;

#pragma unroll
      for (int sb = 0; sb < PV_STEPS; sb += PV_BATCH) {
        uint32_t v_w[PV_BATCH];
        uint32_t v_m[PV_BATCH];
        float v_p[PV_BATCH];
#pragma unroll
        for (int b = 0; b < PV_BATCH; ++b) {
          const int k = (sb + b) * PV_GROUPS + pv_grp;
          const bool ok =
              (k < blk_size) &&
              ((sliding_window <= 0) || (n + k >= seq_len - sliding_window));
          v_p[b] = ok ? sP[k] : 0.0f;
          if (ok) {
            using GlobalDword =
                const uint32_t __attribute__((address_space(1)));
            v_w[b] = *reinterpret_cast<GlobalDword*>(
                s_int4_data[1][k] + static_cast<uint64_t>(pv_lane * 4));
            v_m[b] = *reinterpret_cast<GlobalDword*>(
                s_int4_scales[1][k] + static_cast<uint64_t>(v_meta_off));
          } else {
            v_w[b] = 0u;
            v_m[b] = 0u;
          }
        }
#pragma unroll
        for (int b = 0; b < PV_BATCH; ++b) {
          half2 sm;
          __builtin_memcpy(&sm, &v_m[b], sizeof(half2));
          const float v_sc = __half2float(__low2half(sm));
          const float v_mn = __half2float(__high2half(sm));
          const float ps = v_p[b] * v_sc;
          acc_bias = fmaf(v_p[b], v_mn, acc_bias);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            acc[j] =
                fmaf(ps, static_cast<float>((v_w[b] >> (j * 4)) & 15u), acc[j]);
          }
        }
      }
      m_i = m_new;
      l_i = alpha * l_i + sL_inc;
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < 8; ++j) {
    sReduce[pv_grp * HEAD_DIM + pv_lane * 8 + j] = acc[j] + acc_bias;
  }
  __syncthreads();

  for (int d = t; d < HEAD_DIM; d += THREADS) {
    float sum = 0.0f;
#pragma unroll
    for (int g = 0; g < PV_GROUPS; ++g) {
      sum += sReduce[g * HEAD_DIM + d];
    }
    O_partial[partial_base * HEAD_DIM + d] = sum;
  }
  if (t == 0) {
    M_partial[partial_base] =
        (m_i == -INFINITY) ? -INFINITY : (m_i * 0.6931471805599453f);
    L_partial[partial_base] = l_i;
  }
}

template <int D, int HEADS, int BR>
void fa_int4_prefill_launch(const half* q, const uint8_t* kc, const uint8_t* vc,
                            const int* bt, const int* cu, const int* lens,
                            half* o, int nt, int hq, int hk, int ns,
                            int table_stride, int block_size, int window,
                            float scale, const Int4KvLayout& layout,
                            hipStream_t stream) {
  constexpr int TILE_N = 32;
  constexpr int DSK = D + 8;
  constexpr int THREADS = 256;
  const int groups = hq / hk;
  const int num_groups = groups / HEADS;
  const dim3 grid(((nt + BR - 1) / BR) * num_groups, hk, ns);
  size_t smem;
  if constexpr (D == 128) {
    smem = HEADS * BR * DSK * sizeof(half) + 2 * TILE_N * DSK * sizeof(half) +
           2 * (TILE_N / 2) * D * sizeof(uint32_t);
  } else {
    smem = HEADS * BR * DSK * sizeof(half) + TILE_N * DSK * sizeof(half);
  }
  const auto params = make_int4_params(layout, block_size);
  hipFuncSetAttribute(
      reinterpret_cast<const void*>(
          fa_prefill_paged_varlen_gqa_kernel<D, HEADS, BR, Int4BlockTraits>),
      hipFuncAttributeMaxDynamicSharedMemorySize, smem);
  fa_prefill_paged_varlen_gqa_kernel<D, HEADS, BR, Int4BlockTraits>
      <<<grid, THREADS, smem, stream>>>(q, kc, vc, bt, cu, lens, table_stride,
                                        ns, o, hq, hk, groups, scale, 1, window,
                                        params);
}

Rdna2PersistBuf g_int4_Op, g_int4_Mp, g_int4_Lp;

}  // namespace

void fa_rdna2_paged_int4_fp16_block(
    torch::Tensor Q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor block_table,
    torch::Tensor cu_query_lens, torch::Tensor seq_lens, int64_t block_size,
    int64_t kv_splits, int64_t sliding_window, double scale, bool decode,
    torch::Tensor out, bool use_rht) {
  TORCH_CHECK(Q.is_cuda() && Q.dim() == 3 && Q.scalar_type() == torch::kHalf,
              "Q must be HIP fp16 [tokens, H_q, D]");
  fa_check_io(Q, out);
  TORCH_CHECK(out.device() == Q.device(), "out must be on Q's device");
  const int64_t D64 = Q.size(2);
  TORCH_CHECK(D64 == 128 || D64 == 256, "INT4 FA requires D=128 or 256");
  TORCH_CHECK(block_size > 0 && block_size <= INT32_MAX,
              "block_size must fit positive int32");
  TORCH_CHECK(kv_splits >= 1 && kv_splits <= MAX_SPLITS,
              "kv_splits must be in [1,16]");
  TORCH_CHECK(sliding_window >= 0 && sliding_window <= INT32_MAX,
              "sliding_window must fit nonnegative int32");
  TORCH_CHECK(std::isfinite(scale) && scale > 0,
              "scale must be finite positive");
  TORCH_CHECK(key_cache.dim() == 4 && value_cache.dim() == 4,
              "packed caches must be [blocks,H_kv,block_size,D/2]");
  TORCH_CHECK(key_cache.sizes() == value_cache.sizes() &&
                  key_cache.size(0) > 0 && key_cache.size(1) > 0 &&
                  key_cache.size(2) == block_size &&
                  key_cache.size(3) == D64 / 2,
              "invalid packed cache geometry");

  const torch::Tensor caches[2] = {key_cache, value_cache};
  const torch::Tensor scales[2] = {k_scale, v_scale};
  for (int side = 0; side < 2; ++side) {
    const auto& data = caches[side];
    const auto& meta = scales[side];
    TORCH_CHECK(
        data.device() == Q.device() && data.scalar_type() == torch::kUInt8,
        "packed cache must be uint8 on Q's device");
    TORCH_CHECK(meta.device() == Q.device() && meta.dim() == 4 &&
                    meta.scalar_type() == torch::kInt32,
                "metadata words must be HIP int32 half2(scale, min) values");
    TORCH_CHECK(meta.size(0) == data.size(0) && meta.size(1) == data.size(1) &&
                    meta.size(2) == block_size && meta.size(3) == D64 / 32,
                "scales must be [blocks,H_kv,block_size,D/32]");
    for (int dim = 0; dim < 4; ++dim) {
      TORCH_CHECK(data.stride(dim) > 0 && meta.stride(dim) > 0,
                  "cache/scale strides must be positive");
    }
  }
  const Int4KvLayout layout = vllm::int4_kv::make_layout(
      key_cache, value_cache, k_scale, v_scale, use_rht);

  for (const auto& tensor : {block_table, cu_query_lens, seq_lens}) {
    TORCH_CHECK(
        tensor.device() == Q.device() && tensor.scalar_type() == torch::kInt32,
        "attention metadata must be int32 on Q's device");
  }
  TORCH_CHECK(block_table.dim() == 2 && block_table.stride(1) == 1 &&
                  cu_query_lens.dim() == 1 && cu_query_lens.is_contiguous() &&
                  seq_lens.dim() == 1 && seq_lens.is_contiguous(),
              "invalid attention metadata layout");
  const int64_t nseq64 = seq_lens.size(0);
  TORCH_CHECK(
      nseq64 > 0 && nseq64 <= INT32_MAX &&
          cu_query_lens.size(0) == nseq64 + 1 &&
          block_table.size(0) == nseq64 && block_table.size(1) > 0 &&
          block_table.stride(0) <= INT32_MAX,
      "metadata requires one block-table row and query range per sequence");
  TORCH_CHECK(Q.size(0) <= INT32_MAX && Q.size(1) > 0 &&
                  key_cache.size(1) <= INT32_MAX &&
                  Q.size(1) % key_cache.size(1) == 0 && Q.numel() <= INT32_MAX,
              "invalid/oversized query geometry");
  if (Q.size(0) == 0) return;

  const at::cuda::OptionalCUDAGuard guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int nt = Q.size(0), hq = Q.size(1), d = D64;
  const int hk = key_cache.size(1), ns = nseq64;
  const int groups = hq / hk, splits = kv_splits;
  const int table_stride = block_table.stride(0);
  const half* q = reinterpret_cast<const half*>(Q.data_ptr());
  const uint8_t* kc = key_cache.data_ptr<uint8_t>();
  const uint8_t* vc = value_cache.data_ptr<uint8_t>();
  const int* bt = block_table.data_ptr<int>();
  const int* cu = cu_query_lens.data_ptr<int>();
  const int* lens = seq_lens.data_ptr<int>();
  half* o = reinterpret_cast<half*>(out.data_ptr());

  if (decode) {
    const auto opts = Q.options().dtype(torch::kFloat32);
    auto op = rdna2_persist_empty(g_int4_Op, {nt, hq, splits, d}, opts);
    auto mp = rdna2_persist_empty(g_int4_Mp, {nt, hq, splits}, opts);
    auto lp = rdna2_persist_empty(g_int4_Lp, {nt, hq, splits}, opts);
    const dim3 grid(nt, hq, splits);
    if (layout.vector8) {
      if (d == 128) {
        fa_decode_paged_splitk_int4_reg_kernel<128>
            <<<grid, 128, 0, stream.stream()>>>(
                q, kc, vc, bt, lens, table_stride, block_size,
                op.data_ptr<float>(), mp.data_ptr<float>(),
                lp.data_ptr<float>(), nt, hq, hk, splits, groups, scale,
                sliding_window, cu, ns, layout);
      } else {
        fa_decode_paged_splitk_int4_reg_kernel<256>
            <<<grid, 128, 0, stream.stream()>>>(
                q, kc, vc, bt, lens, table_stride, block_size,
                op.data_ptr<float>(), mp.data_ptr<float>(),
                lp.data_ptr<float>(), nt, hq, hk, splits, groups, scale,
                sliding_window, cu, ns, layout);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      fa_rdna2_launch_int4_decode_fallback(
          q, kc, vc, bt, lens, table_stride, block_size, op.data_ptr<float>(),
          mp.data_ptr<float>(), lp.data_ptr<float>(), nt, hq, hk, splits,
          groups, scale, sliding_window, cu, ns, d, layout, stream.stream());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    fa_rdna2_launch_decode_combine(op.data_ptr<float>(), mp.data_ptr<float>(),
                                   lp.data_ptr<float>(), o, nt, hq, splits, d,
                                   stream.stream());
    return;
  }

  const bool group_of_four = groups % 4 == 0;
  const bool even_group = groups % 2 == 0;
  if (d == 128) {
    if (group_of_four) {
      fa_int4_prefill_launch<128, 4, 16>(
          q, kc, vc, bt, cu, lens, o, nt, hq, hk, ns, table_stride, block_size,
          sliding_window, scale, layout, stream.stream());
    } else if (even_group) {
      fa_int4_prefill_launch<128, 2, 32>(
          q, kc, vc, bt, cu, lens, o, nt, hq, hk, ns, table_stride, block_size,
          sliding_window, scale, layout, stream.stream());
    } else {
      fa_int4_prefill_launch<128, 1, 64>(
          q, kc, vc, bt, cu, lens, o, nt, hq, hk, ns, table_stride, block_size,
          sliding_window, scale, layout, stream.stream());
    }
  } else if (group_of_four) {
    fa_int4_prefill_launch<256, 4, 8>(
        q, kc, vc, bt, cu, lens, o, nt, hq, hk, ns, table_stride, block_size,
        sliding_window, scale, layout, stream.stream());
  } else if (even_group) {
    fa_int4_prefill_launch<256, 2, 16>(
        q, kc, vc, bt, cu, lens, o, nt, hq, hk, ns, table_stride, block_size,
        sliding_window, scale, layout, stream.stream());
  } else {
    fa_int4_prefill_launch<256, 1, 32>(
        q, kc, vc, bt, cu, lens, o, nt, hq, hk, ns, table_stride, block_size,
        sliding_window, scale, layout, stream.stream());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

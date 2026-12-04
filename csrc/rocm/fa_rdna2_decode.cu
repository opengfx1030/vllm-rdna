// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Paged split-K decode kernels and Stage 2 combine for FA-RDNA2 (gfx1030).

#include <cstdlib>

#include "fa_rdna2_common.cuh"
#include "fa_rdna2_kv_traits.cuh"
#include "rdna2_scratch.cuh"

namespace {

using vllm::fa_rdna2::Fp16Paged5DTraits;
using vllm::fa_rdna2::Fp16SlotInnermostVTraits;
using vllm::fa_rdna2::Int4BlockTraits;
using vllm::fa_rdna2::make_int4_params;
using vllm::fa_rdna2::make_paged_5d_params;

Rdna2PersistBuf g_dec_Op, g_dec_Mp, g_dec_Lp;

bool fa_gqa_decode_enabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("VLLM_FA_RDNA2_GQA_DECODE");
    return v != nullptr && v[0] == '1';
  }();
  return enabled;
}

template <int HEAD_DIM, int BC_LOC, typename Traits>
__global__ __launch_bounds__(HEAD_DIM)
    __attribute__((amdgpu_waves_per_eu(4, 8))) void fa_decode_paged_splitk_kernel(
        const half* __restrict__ Q,
        const typename Traits::ElemT* __restrict__ key_cache,
        const typename Traits::ElemT* __restrict__ value_cache,
        const int* __restrict__ block_table, const int* __restrict__ seq_lens,
        const int max_blocks, const int block_size,
        float* __restrict__ O_partial, float* __restrict__ M_partial,
        float* __restrict__ L_partial, const int num_tokens, const int H_q,
        const int H_kv, const int kv_splits, const int kv_group_num,
        const float scale, const int sliding_window,
        const int* __restrict__ cu_query_lens, const int num_seqs,
        const typename Traits::Params kv_params) {
  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256,
                "fa_decode_paged_splitk_kernel requires D=128 or D=256");
  constexpr int THREADS = HEAD_DIM;
  constexpr int DSK = HEAD_DIM + 8;

  const int token_idx = blockIdx.x;
  const int h_q = blockIdx.y;
  const int split = blockIdx.z;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (token_idx >= num_tokens || h_q >= H_q || split >= kv_splits) return;

  int seq_len;
  const int seq = fa_decode_token_seq(cu_query_lens, num_seqs, token_idx,
                                      seq_lens, seq_len);
  const int* my_block_table =
      block_table + static_cast<int64_t>(seq) * max_blocks;
  const int64_t partial_base =
      (static_cast<int64_t>(token_idx) * H_q + h_q) * kv_splits + split;
  if (seq_len <= 0) {
    if (t < HEAD_DIM) {
      O_partial[partial_base * HEAD_DIM + t] = 0.0f;
    }
    if (t == 0) {
      M_partial[partial_base] = -INFINITY;
      L_partial[partial_base] = 0.0f;
    }
    return;
  }

  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sK = sQ + HEAD_DIM;
  half* sV = sK + BC_LOC * DSK;
  float* sP = reinterpret_cast<float*>(sV + BC_LOC * DSK);
  float* sRed = sP + BC_LOC;
  __shared__ typename Traits::template DecodeTileMeta<BC_LOC> tm;

  sQ[t] = Q[(static_cast<int64_t>(token_idx) * H_q + h_q) * HEAD_DIM + t];
  __syncthreads();
  if constexpr (Traits::kNeedsQTransform) {
    Traits::template transform_q_shared<1, HEAD_DIM, THREADS, HEAD_DIM>(
        sQ, t, kv_params);
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float o_acc = 0.0f;

  const int kv_lo = sliding_window > 0
                        ? max(0, seq_len - sliding_window) / BC_LOC * BC_LOC
                        : 0;
  const int tokens_per_split =
      ((seq_len - kv_lo + kv_splits - 1) / kv_splits + BC_LOC - 1) / BC_LOC *
      BC_LOC;
  const int blk_start = kv_lo + split * tokens_per_split;
  const int blk_end = min(blk_start + tokens_per_split, seq_len);

  for (int n = blk_start; n < blk_end; n += BC_LOC) {
    const int blk_size = min(BC_LOC, blk_end - n);

    Traits::template resolve_decode_tile<BC_LOC>(
        tm, n, blk_size, my_block_table, key_cache, value_cache, h_kv,
        kv_params, t);
    __syncthreads();

    Traits::template load_decode_kv_to_smem<HEAD_DIM, BC_LOC, THREADS, DSK>(
        sK, sV, key_cache, value_cache, h_kv, tm, blk_size, kv_params, t);
    __syncthreads();

    float s_k = -INFINITY;
    if (t < blk_size) {
      const int kv_idx = n + t;
      const bool in_window =
          (sliding_window <= 0) || (kv_idx >= seq_len - sliding_window);
      if (in_window) {
        float acc = 0.0f;
        const half* sK_row = sK + t * DSK;
#pragma unroll
        for (int d = 0; d < HEAD_DIM; d += 2) {
          const half2 q2 = *reinterpret_cast<const half2*>(&sQ[d]);
          const half2 k2 = *reinterpret_cast<const half2*>(&sK_row[d]);
          acc = fdot2(q2, k2, acc);
        }
        s_k = acc * scale;
      }
    }

    const float s_for_max = (t < blk_size) ? s_k : -INFINITY;
    float m_new = block_reduce_max(s_for_max, sRed);
    m_new = fmaxf(m_i, m_new);

    if (m_new > -INFINITY) {
      const float alpha = expf(m_i - m_new);
      o_acc *= alpha;

      const float p_k = (t < blk_size) ? expf(s_k - m_new) : 0.0f;
      if (t < BC_LOC) sP[t] = p_k;
      __syncthreads();
      const float l_new = alpha * l_i + block_reduce_sum(p_k, sRed);

      float pv = 0.0f;
      for (int k = 0; k < blk_size; ++k) {
        pv += sP[k] * __half2float(sV[k * DSK + t]);
      }
      o_acc += pv;

      m_i = m_new;
      l_i = l_new;
    }
    __syncthreads();
  }

  O_partial[partial_base * HEAD_DIM + t] = o_acc;
  if (t == 0) {
    M_partial[partial_base] = m_i;
    L_partial[partial_base] = l_i;
  }
}

#define GQA_MAX_G 8
#define GQA_BC 32
#define GQA_DSK (256 + 8)

__global__ __launch_bounds__(256) void fa_decode_paged_splitk_gqa_kernel_256(
    const half* __restrict__ Q, const half* __restrict__ key_cache,
    const half* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ seq_lens, const int stride_kc0,
    const int stride_kc1, const int stride_kc2, const int stride_kc3,
    const int stride_vc0, const int stride_vc1, const int stride_vc2,
    const int stride_vc3, const int stride_vc4, const int max_blocks,
    const int block_size, float* __restrict__ O_partial,
    float* __restrict__ M_partial, float* __restrict__ L_partial,
    const int num_tokens, const int H_q, const int H_kv, const int kv_splits,
    const float scale, const int sliding_window,
    const int* __restrict__ cu_query_lens, const int num_seqs) {
  const int token_idx = blockIdx.x;
  const int h_kv = blockIdx.y;
  const int split = blockIdx.z;
  const int t = threadIdx.x;
  const int G = H_q / H_kv;
  if (token_idx >= num_tokens || h_kv >= H_kv || split >= kv_splits) return;
  int seq_len;
  const int seq = fa_decode_token_seq(cu_query_lens, num_seqs, token_idx,
                                      seq_lens, seq_len);
  if (seq_len <= 0) {
    if (t < 256) {
      for (int g = 0; g < G; ++g) {
        const int h_q = h_kv * G + g;
        O_partial[(((int64_t)token_idx * H_q + h_q) * kv_splits + split) * 256 +
                  t] = 0.0f;
      }
    }
    if (t == 0) {
      for (int g = 0; g < G; ++g) {
        const int h_q = h_kv * G + g;
        M_partial[(token_idx * H_q + h_q) * kv_splits + split] = -INFINITY;
        L_partial[(token_idx * H_q + h_q) * kv_splits + split] = 0.0f;
      }
    }
    return;
  }

  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sK = sQ + GQA_MAX_G * 256;
  half* sV = sK + GQA_BC * GQA_DSK;
  float* sP = reinterpret_cast<float*>(sV + GQA_BC * GQA_DSK);
  float* sMnew = sP + GQA_MAX_G * GQA_BC;
  float* sLnew = sMnew + GQA_MAX_G;
  __shared__ int s_blk[GQA_BC];
  __shared__ int s_slot[GQA_BC];

  if (t < 256) {
    for (int g = 0; g < G; ++g) {
      sQ[g * 256 + t] = Q[((int64_t)token_idx * H_q + h_kv * G + g) * 256 + t];
    }
  }
  __syncthreads();

  const int* my_bt = block_table + (int64_t)seq * max_blocks;
  float m_i[GQA_MAX_G], l_i[GQA_MAX_G], o_acc[GQA_MAX_G];
#pragma unroll
  for (int g = 0; g < GQA_MAX_G; ++g) {
    m_i[g] = -INFINITY;
    l_i[g] = 0.0f;
    o_acc[g] = 0.0f;
  }

  const int kv_lo = sliding_window > 0
                        ? max(0, seq_len - sliding_window) / GQA_BC * GQA_BC
                        : 0;
  const int tokens_per_split =
      ((seq_len - kv_lo + kv_splits - 1) / kv_splits + GQA_BC - 1) / GQA_BC *
      GQA_BC;
  const int tok_start = kv_lo + split * tokens_per_split;
  const int tok_end = min(tok_start + tokens_per_split, seq_len);
  constexpr int NX = 256 / 8;
  constexpr int NSG = GQA_BC / 8;

  for (int n = tok_start; n < tok_end; n += GQA_BC) {
    const int blk_size = min(GQA_BC, tok_end - n);
    if (t < GQA_BC) {
      const int n_global = n + t;
      const bool ok = (t < blk_size);
      s_blk[t] = ok ? my_bt[n_global / block_size] : 0;
      s_slot[t] = ok ? (n_global % block_size) : 0;
    }
    __syncthreads();

    for (int i = t; i < GQA_BC * NX; i += 256) {
      const int n_local = i % GQA_BC;
      const int d_sub = i / GQA_BC;
      if (n_local < blk_size) {
        const half* kp = key_cache + (int64_t)s_blk[n_local] * stride_kc0 +
                         h_kv * stride_kc1 + d_sub * stride_kc2 +
                         s_slot[n_local] * stride_kc3;
        *reinterpret_cast<uint4*>(&sK[n_local * GQA_DSK + d_sub * 8]) =
            *reinterpret_cast<const uint4*>(kp);
      }
    }
    for (int i = t; i < 256 * NSG; i += 256) {
      const int sg = i % NSG;
      const int d = i / NSG;
      const int n_local = sg * 8;
      if (n_local < blk_size) {
        const half* vp = value_cache + (int64_t)s_blk[n_local] * stride_vc0 +
                         h_kv * stride_vc1 + (d / 8) * stride_vc2 +
                         (d % 8) * stride_vc4 + s_slot[n_local] * stride_vc3;
        if ((s_slot[n_local] & 7) == 0) {
          const uint4 v4 = *reinterpret_cast<const uint4*>(vp);
          const half* vv = reinterpret_cast<const half*>(&v4);
#pragma unroll
          for (int j = 0; j < 8; ++j) sV[(n_local + j) * GQA_DSK + d] = vv[j];
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int nl = n_local + j;
            if (nl < blk_size) {
              sV[nl * GQA_DSK + d] =
                  *(value_cache + (int64_t)s_blk[nl] * stride_vc0 +
                    h_kv * stride_vc1 + (d / 8) * stride_vc2 +
                    (d % 8) * stride_vc4 + s_slot[nl] * stride_vc3);
            }
          }
        }
      }
    }
    __syncthreads();

    const int wlane = t & 31;
    const int g = t >> 5;
    float s_k = -INFINITY;
    if (g < G && wlane < blk_size) {
      const int kv_idx = n + wlane;
      const bool in_window =
          (sliding_window <= 0) || (kv_idx >= seq_len - sliding_window);
      if (in_window) {
        float acc = 0.0f;
        const half* sK_row = sK + wlane * GQA_DSK;
        const half* sQ_row = sQ + g * 256;
#pragma unroll
        for (int d = 0; d < 256; d += 2) {
          half2 q2 = *reinterpret_cast<const half2*>(&sQ_row[d]);
          half2 k2 = *reinterpret_cast<const half2*>(&sK_row[d]);
          acc = fdot2(q2, k2, acc);
        }
        s_k = acc * scale;
      }
    }
    float mx = s_k;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off));
    const float m_new_g = (g < G) ? fmaxf(m_i[g], mx) : -INFINITY;
    const float p_k = (g < G && wlane < blk_size && s_k > -INFINITY)
                          ? expf(s_k - m_new_g)
                          : 0.0f;
    float sm = p_k;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor(sm, off);
    if (wlane == 0 && g < G) {
      sMnew[g] = m_new_g;
      sLnew[g] = sm;
    }
    if (g < G) sP[g * GQA_BC + wlane] = p_k;
    __syncthreads();

    if (t < 256) {
#pragma unroll
      for (int gg = 0; gg < GQA_MAX_G; ++gg) {
        if (gg < G) {
          const float m_new = sMnew[gg];
          if (m_new > -INFINITY) {
            const float en = expf(m_i[gg] - m_new);
            float pv = 0.0f;
            for (int k = 0; k < blk_size; ++k)
              pv += sP[gg * GQA_BC + k] * __half2float(sV[k * GQA_DSK + t]);
            o_acc[gg] = en * o_acc[gg] + pv;
            l_i[gg] = en * l_i[gg] + sLnew[gg];
            m_i[gg] = m_new;
          }
        }
      }
    }
    __syncthreads();
  }

  if (t < 256) {
    for (int g = 0; g < G; ++g) {
      const int h_q = h_kv * G + g;
      O_partial[(((int64_t)token_idx * H_q + h_q) * kv_splits + split) * 256 +
                t] = o_acc[g];
    }
  }
  if (t == 0) {
    for (int g = 0; g < G; ++g) {
      const int h_q = h_kv * G + g;
      M_partial[((int64_t)token_idx * H_q + h_q) * kv_splits + split] = m_i[g];
      L_partial[((int64_t)token_idx * H_q + h_q) * kv_splits + split] = l_i[g];
    }
  }
}

__global__ void fa_decode_combine_kernel(const float* __restrict__ O_partial,
                                         const float* __restrict__ M_partial,
                                         const float* __restrict__ L_partial,
                                         half* __restrict__ O, const int B,
                                         const int H_q, const int kv_splits,
                                         const int D) {
  const int b = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  if (b >= B || h_q >= H_q) return;

  extern __shared__ unsigned char smem_raw[];
  float* sM = reinterpret_cast<float*>(smem_raw);
  float* sL = sM + kv_splits;
  float* sWg = sL + kv_splits;

  if (t < kv_splits) {
    sM[t] = M_partial[(static_cast<int64_t>(b) * H_q + h_q) * kv_splits + t];
    sL[t] = L_partial[(static_cast<int64_t>(b) * H_q + h_q) * kv_splits + t];
  }
  __syncthreads();

  if (t == 0) {
    float m_global = -INFINITY;
    for (int s = 0; s < kv_splits; ++s) {
      m_global = fmaxf(m_global, sM[s]);
    }
    float den = 0.0f;
    for (int s = 0; s < kv_splits; ++s) {
      const float w = (sM[s] == -INFINITY) ? 0.0f : expf(sM[s] - m_global);
      sWg[s] = w;
      den += w * sL[s];
    }
    sWg[kv_splits] = den;
  }
  __syncthreads();

  if (t < D) {
    float num = 0.0f;
    for (int s = 0; s < kv_splits; ++s) {
      num += sWg[s] *
             O_partial[((static_cast<int64_t>(b) * H_q + h_q) * kv_splits + s) *
                           D +
                       t];
    }
    const float den = sWg[kv_splits];
    O[(static_cast<int64_t>(b) * H_q + h_q) * D + t] =
        __float2half_rn(den > 0.0f ? num / den : 0.0f);
  }
}

template <int HEAD_DIM, int BC_LOC, typename Traits>
void launch_fp16_decode(const half* q, const half* kc, const half* vc,
                        const int* bt, const int* lens, int max_blocks,
                        int block_size, float* op, float* mp, float* lp,
                        int num_tokens, int H_q, int H_kv, int kv_splits,
                        int kv_group_num, float scale, int sliding_window,
                        const int* cu_ptr, int num_seqs,
                        const typename Traits::Params& params,
                        hipStream_t stream) {
  constexpr int THREADS = HEAD_DIM;
  const dim3 grid1(num_tokens, H_q, kv_splits);
  const dim3 block1(THREADS);
  const size_t smem1 =
      HEAD_DIM * sizeof(half) + BC_LOC * (HEAD_DIM + 8) * sizeof(half) * 2 +
      BC_LOC * sizeof(float) + (THREADS / 32 + 1) * sizeof(float);
  hipFuncSetAttribute(
      reinterpret_cast<const void*>(
          fa_decode_paged_splitk_kernel<HEAD_DIM, BC_LOC, Traits>),
      hipFuncAttributeMaxDynamicSharedMemorySize, smem1);
  fa_decode_paged_splitk_kernel<HEAD_DIM, BC_LOC, Traits>
      <<<grid1, block1, smem1, stream>>>(
          q, kc, vc, bt, lens, max_blocks, block_size, op, mp, lp, num_tokens,
          H_q, H_kv, kv_splits, kv_group_num, scale, sliding_window, cu_ptr,
          num_seqs, params);
}

}  // namespace

void fa_rdna2_launch_decode_combine(const float* O_p, const float* M_p,
                                    const float* L_p, half* O, int num_tokens,
                                    int H_q, int kv_splits, int D,
                                    hipStream_t stream) {
  const dim3 grid2(num_tokens, H_q);
  const dim3 block2(D);
  const size_t smem2 = (3 * kv_splits + 1) * sizeof(float);
  fa_decode_combine_kernel<<<grid2, block2, smem2, stream>>>(
      O_p, M_p, L_p, O, num_tokens, H_q, kv_splits, D);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fa_rdna2_launch_int4_decode_fallback(
    const half* q, const uint8_t* kc, const uint8_t* vc, const int* bt,
    const int* lens, int max_blocks, int block_size, float* op, float* mp,
    float* lp, int nt, int hq, int hk, int splits, int groups, float scale,
    int sliding_window, const int* cu, int ns, int d,
    const vllm::int4_kv::Int4KvLayout& layout, hipStream_t stream) {
  const auto params = make_int4_params(layout, block_size);
  const dim3 grid(nt, hq, splits);
  if (d == 128) {
    const size_t smem = 128 * sizeof(half) + BC * (128 + 8) * sizeof(half) * 2 +
                        BC * sizeof(float) + (128 / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(
        reinterpret_cast<const void*>(
            fa_decode_paged_splitk_kernel<128, BC, Int4BlockTraits>),
        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_decode_paged_splitk_kernel<128, BC, Int4BlockTraits>
        <<<grid, 128, smem, stream>>>(
            q, kc, vc, bt, lens, max_blocks, block_size, op, mp, lp, nt, hq, hk,
            splits, groups, scale, sliding_window, cu, ns, params);
  } else {
    const size_t smem = 256 * sizeof(half) +
                        BC_256 * (256 + 8) * sizeof(half) * 2 +
                        BC_256 * sizeof(float) + (256 / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(
        reinterpret_cast<const void*>(
            fa_decode_paged_splitk_kernel<256, BC_256, Int4BlockTraits>),
        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_decode_paged_splitk_kernel<256, BC_256, Int4BlockTraits>
        <<<grid, 256, smem, stream>>>(
            q, kc, vc, bt, lens, max_blocks, block_size, op, mp, lp, nt, hq, hk,
            splits, groups, scale, sliding_window, cu, ns, params);
  }
}

void fa_rdna2_decode_paged(torch::Tensor Q, torch::Tensor key_cache,
                           torch::Tensor value_cache, torch::Tensor block_table,
                           torch::Tensor seq_lens, int64_t block_size,
                           int64_t kv_splits, int64_t sliding_window,
                           double scale, torch::Tensor out,
                           c10::optional<torch::Tensor> cu_query_lens) {
  TORCH_CHECK(Q.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda(),
              "Q/key_cache/value_cache must be on HIP device");
  TORCH_CHECK(block_table.is_cuda() && seq_lens.is_cuda(),
              "block_table and seq_lens must be on HIP device");
  TORCH_CHECK(Q.scalar_type() == torch::kHalf, "Q must be fp16");
  TORCH_CHECK(key_cache.scalar_type() == torch::kHalf,
              "key_cache must be fp16");
  TORCH_CHECK(value_cache.scalar_type() == torch::kHalf,
              "value_cache must be fp16");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32,
              "block_table must be int32");
  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32,
              "seq_lens must be int32");
  TORCH_CHECK(Q.dim() == 3, "Q must be [num_tokens, H_q, D]");
  TORCH_CHECK(key_cache.dim() == 5,
              "key_cache must be 5D [num_blocks, H_kv, D/x, block_size, x]");
  TORCH_CHECK(value_cache.dim() == 5, "value_cache must be 5D");
  TORCH_CHECK(Q.size(2) == 128 || Q.size(2) == 256, "D must be 128 or 256");
  TORCH_CHECK(key_cache.size(4) == value_cache.size(4), "x packing must match");
  TORCH_CHECK(key_cache.size(2) * key_cache.size(4) == (int64_t)Q.size(2),
              "D/x * x must equal D");
  TORCH_CHECK(kv_splits >= 1 && kv_splits <= MAX_SPLITS,
              "kv_splits must be in [1, 16]");
  fa_check_io(Q, out);

  const int* cu_ptr = nullptr;
  int num_seqs = 0;
  if (cu_query_lens.has_value() && cu_query_lens->defined()) {
    TORCH_CHECK(cu_query_lens->is_cuda() &&
                    cu_query_lens->scalar_type() == torch::kInt32 &&
                    cu_query_lens->dim() == 1 && cu_query_lens->size(0) >= 2,
                "cu_query_lens must be a [num_seqs + 1] int32 tensor");
    num_seqs = (int)cu_query_lens->size(0) - 1;
    TORCH_CHECK(seq_lens.size(0) >= num_seqs && block_table.size(0) >= num_seqs,
                "seq_lens/block_table need a row per sequence");
    cu_ptr = cu_query_lens->data_ptr<int>();
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int D = (int)Q.size(2);
  const int H_kv = key_cache.size(1);
  const int max_blocks = block_table.size(0) > 1 ? (int)block_table.stride(0)
                                                 : (int)block_table.size(1);
  const int x_dim = key_cache.size(4);
  TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
  const int kv_group_num = H_q / H_kv;

  auto float_opts =
      torch::TensorOptions().dtype(torch::kFloat32).device(Q.device());
  auto O_partial = rdna2_persist_empty(
      g_dec_Op, {num_tokens, H_q, (int)kv_splits, D}, float_opts);
  auto M_partial = rdna2_persist_empty(
      g_dec_Mp, {num_tokens, H_q, (int)kv_splits}, float_opts);
  auto L_partial = rdna2_persist_empty(
      g_dec_Lp, {num_tokens, H_q, (int)kv_splits}, float_opts);

  const auto params =
      make_paged_5d_params(key_cache, value_cache, (int)block_size, x_dim);
  const bool slot_innermost_v = (key_cache.stride(4) == 1) &&
                                (value_cache.stride(3) == 1) && (x_dim == 8) &&
                                ((block_size & 7) == 0);

  const half* q_ptr = reinterpret_cast<const half*>(Q.data_ptr());
  const half* kc_ptr = reinterpret_cast<const half*>(key_cache.data_ptr());
  const half* vc_ptr = reinterpret_cast<const half*>(value_cache.data_ptr());
  const int* bt_ptr = block_table.data_ptr<int>();
  const int* lens_ptr = seq_lens.data_ptr<int>();
  float* op_ptr = O_partial.data_ptr<float>();
  float* mp_ptr = M_partial.data_ptr<float>();
  float* lp_ptr = L_partial.data_ptr<float>();

  if (D == 128) {
    if (slot_innermost_v) {
      launch_fp16_decode<128, BC, Fp16SlotInnermostVTraits>(
          q_ptr, kc_ptr, vc_ptr, bt_ptr, lens_ptr, max_blocks, (int)block_size,
          op_ptr, mp_ptr, lp_ptr, num_tokens, H_q, H_kv, (int)kv_splits,
          kv_group_num, (float)scale, (int)sliding_window, cu_ptr, num_seqs,
          params, stream.stream());
    } else {
      launch_fp16_decode<128, BC, Fp16Paged5DTraits>(
          q_ptr, kc_ptr, vc_ptr, bt_ptr, lens_ptr, max_blocks, (int)block_size,
          op_ptr, mp_ptr, lp_ptr, num_tokens, H_q, H_kv, (int)kv_splits,
          kv_group_num, (float)scale, (int)sliding_window, cu_ptr, num_seqs,
          params, stream.stream());
    }
  } else if (fa_gqa_decode_enabled() && (int64_t)num_tokens * H_kv >= 4 &&
             slot_innermost_v && kv_group_num > 1 &&
             kv_group_num <= GQA_MAX_G) {
    const dim3 grid_gqa(num_tokens, H_kv, (int)kv_splits);
    const dim3 block_gqa(256);
    const size_t smem_gqa = GQA_MAX_G * 256 * sizeof(half) +
                            2 * (size_t)GQA_BC * GQA_DSK * sizeof(half) +
                            GQA_MAX_G * GQA_BC * sizeof(float) +
                            2 * GQA_MAX_G * sizeof(float);
    hipFuncSetAttribute(
        reinterpret_cast<const void*>(fa_decode_paged_splitk_gqa_kernel_256),
        hipFuncAttributeMaxDynamicSharedMemorySize, smem_gqa);
    fa_decode_paged_splitk_gqa_kernel_256<<<grid_gqa, block_gqa, smem_gqa,
                                            stream.stream()>>>(
        q_ptr, kc_ptr, vc_ptr, bt_ptr, lens_ptr, (int)key_cache.stride(0),
        (int)key_cache.stride(1), (int)key_cache.stride(2),
        (int)key_cache.stride(3), (int)value_cache.stride(0),
        (int)value_cache.stride(1), (int)value_cache.stride(2),
        (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
        (int)block_size, op_ptr, mp_ptr, lp_ptr, num_tokens, H_q, H_kv,
        (int)kv_splits, (float)scale, (int)sliding_window, cu_ptr, num_seqs);
  } else if (slot_innermost_v) {
    launch_fp16_decode<256, BC_256, Fp16SlotInnermostVTraits>(
        q_ptr, kc_ptr, vc_ptr, bt_ptr, lens_ptr, max_blocks, (int)block_size,
        op_ptr, mp_ptr, lp_ptr, num_tokens, H_q, H_kv, (int)kv_splits,
        kv_group_num, (float)scale, (int)sliding_window, cu_ptr, num_seqs,
        params, stream.stream());
  } else {
    launch_fp16_decode<256, BC_256, Fp16Paged5DTraits>(
        q_ptr, kc_ptr, vc_ptr, bt_ptr, lens_ptr, max_blocks, (int)block_size,
        op_ptr, mp_ptr, lp_ptr, num_tokens, H_q, H_kv, (int)kv_splits,
        kv_group_num, (float)scale, (int)sliding_window, cu_ptr, num_seqs,
        params, stream.stream());
  }
  hipError_t err1 = hipGetLastError();
  TORCH_CHECK(err1 == hipSuccess,
              "fa_rdna2 paged splitk launch failed: ", hipGetErrorString(err1));

  fa_rdna2_launch_decode_combine(
      op_ptr, mp_ptr, lp_ptr, reinterpret_cast<half*>(out.data_ptr()),
      num_tokens, H_q, (int)kv_splits, D, stream.stream());
}

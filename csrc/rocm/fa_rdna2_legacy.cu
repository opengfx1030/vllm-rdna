// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Quarantined non-default prefill fallbacks (GQA_MODE != "subgroup") and
// test-only legacy INT8 per-(token, head) ops for FA-RDNA2 (gfx1030).

#include <cmath>
#include <cstdint>
#include <vector>

#include "fa_rdna2_common.cuh"
#include "rdna2_scratch.cuh"

namespace {

Rdna2PersistBuf g_pref_Op, g_pref_Mp, g_pref_Lp;
Rdna2PersistBuf g_pref_i8_Op, g_pref_i8_Mp, g_pref_i8_Lp;

__global__ __launch_bounds__(128, 1) void fa_prefill_paged_varlen_kernel_128(
    const half* __restrict__ Q, const half* __restrict__ key_cache,
    const half* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ cu_query_lens, const int* __restrict__ seq_lens,
    const int stride_kc0, const int stride_kc1, const int stride_kc2,
    const int stride_kc3, const int stride_kc4, const int stride_vc0,
    const int stride_vc1, const int stride_vc2, const int stride_vc3,
    const int stride_vc4, const int max_blocks, const int block_size,
    const int x_dim, const int num_seqs, half* __restrict__ O, const int H_q,
    const int H_kv, const int kv_group_num, const float scale, const int causal,
    const int sliding_window) {
  // Grid: (max_q_blocks_per_seq, H_q, num_seqs). Each CTA handles one
  // sequence's query block — blockIdx.z = seq_idx, blockIdx.x = q_block
  // within that sequence. This guarantees every token is covered by
  // exactly one CTA (no boundary gaps when q_block spans two sequences).
  const int seq_idx = blockIdx.z;
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (seq_idx >= num_seqs || h_q >= H_q) return;

  const int q_start_in_seq = q_block * BR_PREFILL;
  const int seq_query_len = cu_query_lens[seq_idx + 1] - cu_query_lens[seq_idx];
  if (q_start_in_seq >= seq_query_len) return;
  const int q_start_global = cu_query_lens[seq_idx] + q_start_in_seq;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR_PREFILL, seq_query_len - q_start_in_seq);

  // block_table is [num_seqs, max_blocks] — slice to this sequence.
  const int* seq_block_table = block_table + seq_idx * max_blocks;

  // O and Q have shape [N_q, H_q, D]. Stride: token dim = H_q*D, head dim = D.
  const int stride_qo_tok = H_q * 128;
  const int stride_qo_h = 128;

  if (seq_len <= 0) {
    for (int idx = t; idx < BR_PREFILL * 128; idx += THREADS_PREFILL) {
      const int br = idx / 128;
      const int d = idx % 128;
      if (br < br_size) {
        O[(q_start_global + br) * stride_qo_tok + h_q * stride_qo_h + d] =
            __float2half(0.0f);
      }
    }
    return;
  }

  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sK = sQ + BR_PREFILL * 128;
  half* sV = sK + BC * 128;
  float* sP = reinterpret_cast<float*>(sV + BC * 128);
  float* sM = sP + BC * BR_PREFILL;
  float* sL = sM + BR_PREFILL;
  float* sO = sL + BR_PREFILL;

  // Load Q[Br x D] into shared memory.
  {
    const half* Q_row =
        Q + (q_start_global * stride_qo_tok + h_q * stride_qo_h);
    for (int i = t; i < BR_PREFILL * 128; i += THREADS_PREFILL) {
      const int br = i / 128;
      const int d = i % 128;
      sQ[i] =
          (br < br_size) ? Q_row[br * stride_qo_tok + d] : __float2half(0.0f);
    }
  }
  __syncthreads();

  if (t < BR_PREFILL) {
    sM[t] = -INFINITY;
    sL[t] = 0.0f;
  }
  for (int i = t; i < BR_PREFILL * 128; i += THREADS_PREFILL) {
    sO[i] = 0.0f;
  }
  __syncthreads();

  // Stream over the KV tiles this q block can see.
  const int q_first = (seq_len - seq_query_len) + q_start_in_seq;
  int kv_lo = 0, kv_hi = seq_len;
  fa_clip_kv_walk(kv_lo, kv_hi, q_first, br_size, causal, sliding_window, BC);
  for (int n = kv_lo; n < kv_hi; n += BC) {
    const int blk_size = min(BC, kv_hi - n);

    // Cooperative load sK[BC][D] and sV[BC][D] from paged cache.
    // STORAGE: write at swizzled offset to match the QK^T / PV reads below.
    for (int i = t; i < BC * 128; i += THREADS_PREFILL) {
      const int n_local = i / 128;
      const int d = i % 128;
      if (n_local < blk_size) {
        const int n_global = n + n_local;
        const int block_idx = seq_block_table[n_global / block_size];
        const int slot = n_global % block_size;
        const int d_sub = d / x_dim;
        const int x_idx = d % x_dim;
        const half* k_ptr = key_cache + block_idx * stride_kc0 +
                            h_kv * stride_kc1 + d_sub * stride_kc2 +
                            slot * stride_kc3 + x_idx * stride_kc4;
        const half* v_ptr = value_cache + block_idx * stride_vc0 +
                            h_kv * stride_vc1 + d_sub * stride_vc2 +
                            slot * stride_vc3 + x_idx * stride_vc4;
        const int d_swz = fa_swz_d(d, n_local);
        sK[n_local * 128 + d_swz] = *k_ptr;
        sV[n_local * 128 + d_swz] = *v_ptr;
      }
    }
    __syncthreads();

    // Compute sP[br, k] = sum_d sQ[br, d] * sK[k, d] * scale.
    for (int idx = t; idx < BR_PREFILL * BC; idx += THREADS_PREFILL) {
      const int br = idx / BC;
      const int k = idx % BC;
      float acc = 0.0f;
      if (br < br_size && k < blk_size) {
        if (!fa_masked(q_first + br, n + k, causal, sliding_window)) {
          const half* sQ_row = sQ + br * 128;
          const half* sK_row = sK + k * 128;
#pragma unroll
          for (int d = 0; d < 128; d += 2) {
            // Read sK at the SAME swizzled offset it was stored at.
            half2 q2 = *reinterpret_cast<const half2*>(&sQ_row[d]);
            half2 k2 = *reinterpret_cast<const half2*>(&sK_row[fa_swz_d(d, k)]);
            acc = fdot2(q2, k2, acc);
          }
          sP[br * BC + k] = acc * scale;
        } else {
          sP[br * BC + k] = -INFINITY;
        }
      } else {
        sP[br * BC + k] = 0.0f;
      }
    }
    __syncthreads();

    // Online softmax update.
    if (t < BR_PREFILL && t < br_size) {
      float row_max = -INFINITY;
      for (int k = 0; k < blk_size; ++k) {
        row_max = fmaxf(row_max, sP[t * BC + k]);
      }
      // Skip update if all positions in this block are masked (causal or
      // sliding window). Without this guard, exp(-INFINITY - (-INFINITY)) =
      // exp(NaN) = NaN, which corrupts sL and propagates to output.
      if (row_max > -INFINITY) {
        float new_m = fmaxf(sM[t], row_max);
        float exp_diff = expf(sM[t] - new_m);

        float sum_p = 0.0f;
        for (int k = 0; k < blk_size; ++k) {
          sum_p += expf(sP[t * BC + k] - new_m);
        }
        sL[t] = exp_diff * sL[t] + sum_p;

        for (int d = 0; d < 128; ++d) {
          sO[t * 128 + d] *= exp_diff;
        }
        sM[t] = new_m;

        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC + k] = expf(sP[t * BC + k] - new_m);
        }
      } else {
        // All-masked block: zero sP so PV loop contributes nothing.
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC + k] = 0.0f;
        }
      }
    }
    __syncthreads();

    // PV dot product. Scalar half V reads at swizzled offset to match the
    // K/V storage layout and avoid bank conflicts when lanes read different
    // rows (k) at the same column (d).
    for (int idx = t; idx < BR_PREFILL * 128; idx += THREADS_PREFILL) {
      const int br = idx / 128;
      const int d = idx % 128;
      if (br < br_size) {
        float pv = 0.0f;
#pragma unroll
        for (int k = 0; k < BC; ++k) {
          if (k < blk_size) {
            float p_val = sP[br * BC + k];
            float v_val = __half2float(sV[k * 128 + fa_swz_d(d, k)]);
            pv = fmaf(p_val, v_val, pv);
          }
        }
        sO[br * 128 + d] += pv;
      }
    }
    __syncthreads();
  }

  // Write output.
  for (int idx = t; idx < BR_PREFILL * 128; idx += THREADS_PREFILL) {
    const int br = idx / 128;
    const int d = idx % 128;
    if (br < br_size) {
      const float inv_l = 1.0f / sL[br];
      half* O_row =
          O + (q_start_global + br) * stride_qo_tok + h_q * stride_qo_h;
      float final_val = sO[br * 128 + d] * inv_l;
      O_row[d] = __float2half_rn(final_val);
    }
  }
}

// Sub-4096 optimized variant: BR_PREFILL=32, THREADS_PREFILL=256.
// Larger BR (32 vs 16) processes more query tokens per CTA, reducing
// grid overhead. More threads (256 vs 128) improve warp utilization
// for the larger BR. Shared memory usage: ~48 KB (fits 64 KB limit).
// Trade-off: fewer CTAs (1024/32=32 q_blocks for N=1024, so
// 32*H_q=32*16=512 CTAs total for H_q=16). Triton autotunes this
// shape and finds similar configs, so this variant is designed to
// match or beat Triton at N<4096 where the default BR=16 kernel
// underutilizes the 72 CUs of V620.
__global__
__launch_bounds__(256, 1) void fa_prefill_paged_varlen_kernel_128_short(
    const half* __restrict__ Q, const half* __restrict__ key_cache,
    const half* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ cu_query_lens, const int* __restrict__ seq_lens,
    const int stride_kc0, const int stride_kc1, const int stride_kc2,
    const int stride_kc3, const int stride_kc4, const int stride_vc0,
    const int stride_vc1, const int stride_vc2, const int stride_vc3,
    const int stride_vc4, const int max_blocks, const int block_size,
    const int x_dim, const int num_seqs, half* __restrict__ O, const int H_q,
    const int H_kv, const int kv_group_num, const float scale, const int causal,
    const int sliding_window) {
  constexpr int BR_PREFILL = 32;
  constexpr int THREADS_PREFILL = 256;
  constexpr int BC = 32;
  constexpr int HEAD_DIM = 128;

  const int seq_idx = blockIdx.z;
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (seq_idx >= num_seqs || h_q >= H_q) return;

  const int q_start_in_seq = q_block * BR_PREFILL;
  const int seq_query_len = cu_query_lens[seq_idx + 1] - cu_query_lens[seq_idx];
  if (q_start_in_seq >= seq_query_len) return;
  const int q_start_global = cu_query_lens[seq_idx] + q_start_in_seq;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR_PREFILL, seq_query_len - q_start_in_seq);

  const int* seq_block_table = block_table + seq_idx * max_blocks;

  const int stride_qo_tok = H_q * HEAD_DIM;
  const int stride_qo_h = HEAD_DIM;

  if (seq_len <= 0) {
    for (int idx = t; idx < BR_PREFILL * HEAD_DIM; idx += THREADS_PREFILL) {
      const int br = idx / HEAD_DIM;
      const int d = idx % HEAD_DIM;
      if (br < br_size) {
        O[(q_start_global + br) * stride_qo_tok + h_q * stride_qo_h + d] =
            __float2half(0.0f);
      }
    }
    return;
  }

  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sK = sQ + BR_PREFILL * HEAD_DIM;
  half* sV = sK + BC * HEAD_DIM;
  float* sP = reinterpret_cast<float*>(sV + BC * HEAD_DIM);
  float* sM = sP + BC * BR_PREFILL;
  float* sL = sM + BR_PREFILL;
  float* sO = sL + BR_PREFILL;

  // Load Q[Br x D] into shared memory. Vectorized half2 loads.
  {
    const half* Q_row =
        Q + (q_start_global * stride_qo_tok + h_q * stride_qo_h);
    const int N_HALVES = BR_PREFILL * HEAD_DIM;
    for (int i = t; i < N_HALVES / 2; i += THREADS_PREFILL) {
      const int br = (i * 2) / HEAD_DIM;
      const int d = (i * 2) % HEAD_DIM;
      half2 q2;
      if (br < br_size) {
        q2 = *reinterpret_cast<const half2*>(Q_row + br * stride_qo_tok + d);
      } else {
        q2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
      }
      *reinterpret_cast<half2*>(sQ + i * 2) = q2;
    }
  }
  __syncthreads();

  if (t < BR_PREFILL) {
    sM[t] = -INFINITY;
    sL[t] = 0.0f;
  }
  // Initialize sO (vectorized).
  for (int i = t; i < BR_PREFILL * HEAD_DIM / 2; i += THREADS_PREFILL) {
    *reinterpret_cast<float2*>(sO + i * 2) = make_float2(0.0f, 0.0f);
  }
  __syncthreads();

  // Stream over the KV tiles this q block can see.
  const int q_first = (seq_len - seq_query_len) + q_start_in_seq;
  int kv_lo = 0, kv_hi = seq_len;
  fa_clip_kv_walk(kv_lo, kv_hi, q_first, br_size, causal, sliding_window, BC);
  for (int n = kv_lo; n < kv_hi; n += BC) {
    const int blk_size = min(BC, kv_hi - n);

    // Vectorized half2 K/V loads. Two consecutive d values share the same
    // d_sub when x_dim >= 2, so we can load 4 contiguous bytes per thread.
    // x_dim stride_kc4 = 1 (packed), so d and d+1 are adjacent in memory.
    // STORAGE: write to sK[n_local * HEAD_DIM + fa_swz_d(d, n_local)] so the
    // swizzled index puts each thread's half2 on a different bank.
    for (int i = t; i < (BC * HEAD_DIM) / 2; i += THREADS_PREFILL) {
      const int n_local = (i * 2) / HEAD_DIM;
      const int d = (i * 2) % HEAD_DIM;
      if (n_local < blk_size) {
        const int n_global = n + n_local;
        const int block_idx = seq_block_table[n_global / block_size];
        const int slot = n_global % block_size;
        const int d_sub = d / x_dim;
        const int x_idx = d % x_dim;
        const half* k_ptr = key_cache + block_idx * stride_kc0 +
                            h_kv * stride_kc1 + d_sub * stride_kc2 +
                            slot * stride_kc3 + x_idx * stride_kc4;
        const half* v_ptr = value_cache + block_idx * stride_vc0 +
                            h_kv * stride_vc1 + d_sub * stride_vc2 +
                            slot * stride_vc3 + x_idx * stride_vc4;
        const int d_swz = fa_swz_d(d, n_local);
        *reinterpret_cast<half2*>(sK + n_local * HEAD_DIM + d_swz) =
            *reinterpret_cast<const half2*>(k_ptr);
        // V is stored unpacked (slot-innermost), so consecutive d are NOT
        // contiguous (stride_vc4 = block_size). Scalar loads.
        sV[n_local * HEAD_DIM + d_swz] = *v_ptr;
        sV[n_local * HEAD_DIM + d_swz + 1] = *(v_ptr + stride_vc4);
      }
    }
    __syncthreads();

    // Compute sP[br, k] = sum_d sQ[br, d] * sK[k, d] * scale.
    for (int idx = t; idx < BR_PREFILL * BC; idx += THREADS_PREFILL) {
      const int br = idx / BC;
      const int k = idx % BC;
      float acc = 0.0f;
      if (br < br_size && k < blk_size) {
        if (!fa_masked(q_first + br, n + k, causal, sliding_window)) {
          const half* sQ_row = sQ + br * HEAD_DIM;
          const half* sK_row = sK + k * HEAD_DIM;
#pragma unroll
          for (int d = 0; d < HEAD_DIM; d += 2) {
            // Read sK at the SAME swizzled offset it was stored at.
            half2 q2 = *reinterpret_cast<const half2*>(&sQ_row[d]);
            half2 k2 = *reinterpret_cast<const half2*>(&sK_row[fa_swz_d(d, k)]);
            acc = fdot2(q2, k2, acc);
          }
          sP[br * BC + k] = acc * scale;
        } else {
          sP[br * BC + k] = -INFINITY;
        }
      } else {
        sP[br * BC + k] = 0.0f;
      }
    }
    __syncthreads();

    // Online softmax update. FA2-style: process BR_PREFILL rows using
    // one wavefront at a time. Each row is reduced via 32-lane butterfly
    // (__shfl_xor, which compiles to DPP v_mov_b32_dpp on RDNA2).
    // Rows are processed sequentially: each iteration uses one wave to
    // reduce one row. This keeps the butterfly correct (all 32 lanes on
    // the same row) while still using only 5 shfl instructions per reduce.
    for (int br = 0; br < BR_PREFILL; ++br) {
      if (t < 32 && br < br_size) {
        const int lane = t;  // 0..31
        float p_val = (lane < blk_size) ? sP[br * BC + lane] : -INFINITY;

        // 32-lane butterfly max reduction (5 steps, all 32 lanes participate).
        float row_max = p_val;
        row_max = fmaxf(row_max, __shfl_xor(row_max, 1));
        row_max = fmaxf(row_max, __shfl_xor(row_max, 2));
        row_max = fmaxf(row_max, __shfl_xor(row_max, 4));
        row_max = fmaxf(row_max, __shfl_xor(row_max, 8));
        row_max = fmaxf(row_max, __shfl_xor(row_max, 16));
        // All 32 lanes now hold row_max.

        if (row_max > -INFINITY) {
          float old_m = sM[br];
          float new_m = fmaxf(old_m, row_max);
          float exp_diff = expf(old_m - new_m);

          float exp_p = (lane < blk_size) ? expf(p_val - new_m) : 0.0f;

          // 32-lane butterfly sum reduction.
          float sum_p = exp_p;
          sum_p += __shfl_xor(sum_p, 1);
          sum_p += __shfl_xor(sum_p, 2);
          sum_p += __shfl_xor(sum_p, 4);
          sum_p += __shfl_xor(sum_p, 8);
          sum_p += __shfl_xor(sum_p, 16);

          // Lane 0 writes sM/sL.
          if (lane == 0) {
            sL[br] = exp_diff * sL[br] + sum_p;
            sM[br] = new_m;
          }
          // Scale sO by exp_diff. All 32 lanes stride through HEAD_DIM.
          // With HEAD_DIM=128 and 32 lanes, each lane handles 4 d-values.
          for (int d = lane; d < HEAD_DIM; d += 32) {
            sO[br * HEAD_DIM + d] *= exp_diff;
          }
          // Write exp_p back to sP for PV loop.
          if (lane < blk_size) {
            sP[br * BC + lane] = exp_p;
          }
        } else {
          // All-masked block: zero sP so PV loop contributes nothing.
          if (lane < blk_size) {
            sP[br * BC + lane] = 0.0f;
          }
        }
      }
    }
    __syncthreads();

    // PV dot product. Vectorized half2 V reads with XOR swizzle to match
    // the K/V storage layout and eliminate bank conflicts when lanes read
    // different rows (k) at the same column (d).
    for (int idx = t; idx < BR_PREFILL * (HEAD_DIM / 2);
         idx += THREADS_PREFILL) {
      const int br = idx / (HEAD_DIM / 2);
      const int d_pair = idx % (HEAD_DIM / 2);
      const int d = d_pair * 2;
      if (br < br_size) {
        float pv0 = 0.0f;
        float pv1 = 0.0f;
#pragma unroll
        for (int k = 0; k < BC; ++k) {
          if (k < blk_size) {
            float p_val = sP[br * BC + k];
            half2 v2 = *reinterpret_cast<const half2*>(sV + k * HEAD_DIM +
                                                       fa_swz_d(d, k));
            float2 v_f = __half22float2(v2);
            pv0 = fmaf(p_val, v_f.x, pv0);
            pv1 = fmaf(p_val, v_f.y, pv1);
          }
        }
        sO[br * HEAD_DIM + d] += pv0;
        sO[br * HEAD_DIM + d + 1] += pv1;
      }
    }
    __syncthreads();
  }

  // Write output. Vectorized half2 writes.
  for (int idx = t; idx < BR_PREFILL * (HEAD_DIM / 2); idx += THREADS_PREFILL) {
    const int br = idx / (HEAD_DIM / 2);
    const int d_pair = idx % (HEAD_DIM / 2);
    const int d = d_pair * 2;
    if (br < br_size) {
      const float inv_l = 1.0f / sL[br];
      half* O_row =
          O + (q_start_global + br) * stride_qo_tok + h_q * stride_qo_h;
      float final0 = sO[br * HEAD_DIM + d] * inv_l;
      float final1 = sO[br * HEAD_DIM + d + 1] * inv_l;
      *reinterpret_cast<half2*>(O_row + d) = __floats2half2_rn(final0, final1);
    }
  }
}

// HEAD_DIM = 256 varlen variant.
__global__ __launch_bounds__(256, 1) void fa_prefill_paged_varlen_kernel_256(
    const half* __restrict__ Q, const half* __restrict__ key_cache,
    const half* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ cu_query_lens, const int* __restrict__ seq_lens,
    const int stride_kc0, const int stride_kc1, const int stride_kc2,
    const int stride_kc3, const int stride_kc4, const int stride_vc0,
    const int stride_vc1, const int stride_vc2, const int stride_vc3,
    const int stride_vc4, const int max_blocks, const int block_size,
    const int x_dim, const int num_seqs, half* __restrict__ O, const int H_q,
    const int H_kv, const int kv_group_num, const float scale, const int causal,
    const int sliding_window) {
  // Grid: (max_q_blocks_per_seq, H_q, num_seqs). Each CTA handles one
  // sequence's query block — blockIdx.z = seq_idx, blockIdx.x = q_block
  // within that sequence. This guarantees every token is covered by
  // exactly one CTA (no boundary gaps when q_block spans two sequences).
  const int seq_idx = blockIdx.z;
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (seq_idx >= num_seqs || h_q >= H_q) return;

  const int q_start_in_seq = q_block * BR_PREFILL;
  const int seq_query_len = cu_query_lens[seq_idx + 1] - cu_query_lens[seq_idx];
  if (q_start_in_seq >= seq_query_len) return;
  const int q_start_global = cu_query_lens[seq_idx] + q_start_in_seq;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR_PREFILL, seq_query_len - q_start_in_seq);
  const int* seq_block_table = block_table + seq_idx * max_blocks;

  const int stride_qo_tok = H_q * 256;
  const int stride_qo_h = 256;

  if (seq_len <= 0) {
    for (int idx = t; idx < BR_PREFILL * 256; idx += 256) {
      const int br = idx / 256;
      const int d = idx % 256;
      if (br < br_size) {
        O[(q_start_global + br) * stride_qo_tok + h_q * stride_qo_h + d] =
            __float2half(0.0f);
      }
    }
    return;
  }

  // sK/sV rows padded to 264 halves so the vectorized K store (one 16B
  // write per lane across consecutive n_local) does not collapse onto a
  // single smem bank quad.
  constexpr int DSK = 256 + 8;
  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sK = sQ + BR_PREFILL * 256;
  half* sV = sK + BC_256 * DSK;
  float* sP = reinterpret_cast<float*>(sV + BC_256 * DSK);
  float* sM = sP + BC_256 * BR_PREFILL;
  float* sL = sM + BR_PREFILL;
  float* sO = sL + BR_PREFILL;
  __shared__ int s_blk[BC_256];
  __shared__ int s_slot[BC_256];

  {
    const half* Q_row =
        Q + (q_start_global * stride_qo_tok + h_q * stride_qo_h);
    for (int g = t; g < BR_PREFILL * 32; g += 256) {
      const int br = g / 32;
      const int dx = g % 32;
      uint4 q4 = make_uint4(0, 0, 0, 0);
      if (br < br_size) {
        q4 = *reinterpret_cast<const uint4*>(Q_row + br * stride_qo_tok +
                                             dx * 8);
      }
      *reinterpret_cast<uint4*>(&sQ[br * 256 + dx * 8]) = q4;
    }
  }
  __syncthreads();

  if (t < BR_PREFILL) {
    sM[t] = -INFINITY;
    sL[t] = 0.0f;
  }
  for (int i = t; i < BR_PREFILL * 256; i += 256) {
    sO[i] = 0.0f;
  }
  __syncthreads();

  // Stream over the KV tiles this q block can see.
  const int q_first = (seq_len - seq_query_len) + q_start_in_seq;
  int kv_lo = 0, kv_hi = seq_len;
  fa_clip_kv_walk(kv_lo, kv_hi, q_first, br_size, causal, sliding_window,
                  BC_256);
  for (int n = kv_lo; n < kv_hi; n += BC_256) {
    const int blk_size = min(BC_256, kv_hi - n);

    // Page mapping once per KV block: kills the per-element div/mod and
    // block_table re-reads.
    if (t < BC_256) {
      const int n_global = n + t;
      const bool ok = (t < blk_size);
      s_blk[t] = ok ? seq_block_table[n_global / block_size] : 0;
      s_slot[t] = ok ? (n_global % block_size) : 0;
    }
    __syncthreads();

    const bool kv_vec_ok = stride_kc4 == 1 && stride_vc3 == 1 && x_dim == 8 &&
                           ((block_size & 7) == 0);
    if (kv_vec_ok) {
      // K is x-packed: 8 consecutive d are contiguous per (slot, d_sub).
      // n_local-fastest mapping: each warp covers 32 consecutive slots
      // (512B contiguous global) for one d_sub; padded rows keep the 16B
      // smem stores at <=4-way bank conflicts.
      constexpr int NX = 256 / 8;
      for (int i = t; i < BC_256 * NX; i += 256) {
        const int n_local = i % BC_256;
        const int d_sub = i / BC_256;
        if (n_local < blk_size) {
          const half* kp = reinterpret_cast<const half*>(key_cache) +
                           s_blk[n_local] * stride_kc0 + h_kv * stride_kc1 +
                           d_sub * stride_kc2 + s_slot[n_local] * stride_kc3;
          *reinterpret_cast<uint4*>(&sK[n_local * DSK + d_sub * 8]) =
              *reinterpret_cast<const uint4*>(kp);
        }
      }
      // V is slot-innermost: 8 consecutive slots contiguous per d.
      // Slot-group-fastest mapping: 64B contiguous global runs per warp.
      constexpr int NSG = BC_256 / 8;
      for (int i = t; i < 256 * NSG; i += 256) {
        const int sg = i % NSG;
        const int d = i / NSG;
        const int n_local = sg * 8;
        if (n_local < blk_size) {
          const half* vp = reinterpret_cast<const half*>(value_cache) +
                           s_blk[n_local] * stride_vc0 + h_kv * stride_vc1 +
                           (d / 8) * stride_vc2 + (d % 8) * stride_vc4 +
                           s_slot[n_local] * stride_vc3;
          if ((s_slot[n_local] & 7) == 0) {
            const uint4 v4 = *reinterpret_cast<const uint4*>(vp);
            const half* vv = reinterpret_cast<const half*>(&v4);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              sV[(n_local + j) * DSK + d] = vv[j];
            }
          } else {
// Misaligned groups can straddle a block boundary — per-element
// page lookup (aligned groups never straddle: block_size%8==0).
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int nl = n_local + j;
              if (nl < blk_size) {
                sV[nl * DSK + d] =
                    *(reinterpret_cast<const half*>(value_cache) +
                      s_blk[nl] * stride_vc0 + h_kv * stride_vc1 +
                      (d / 8) * stride_vc2 + (d % 8) * stride_vc4 +
                      s_slot[nl] * stride_vc3);
              }
            }
          }
        }
      }
    } else {
      for (int i = t; i < BC_256 * 256; i += 256) {
        const int n_local = i / 256;
        const int d = i % 256;
        if (n_local < blk_size) {
          const int d_sub = d / x_dim;
          const int x_idx = d % x_dim;
          const half* k_ptr = key_cache + s_blk[n_local] * stride_kc0 +
                              h_kv * stride_kc1 + d_sub * stride_kc2 +
                              s_slot[n_local] * stride_kc3 + x_idx * stride_kc4;
          const half* v_ptr = value_cache + s_blk[n_local] * stride_vc0 +
                              h_kv * stride_vc1 + d_sub * stride_vc2 +
                              s_slot[n_local] * stride_vc3 + x_idx * stride_vc4;
          sK[n_local * DSK + d] = *k_ptr;
          sV[n_local * DSK + d] = *v_ptr;
        }
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL * BC_256; idx += 256) {
      const int br = idx / BC_256;
      const int k = idx % BC_256;
      float acc = 0.0f;
      if (br < br_size && k < blk_size) {
        if (!fa_masked(q_first + br, n + k, causal, sliding_window)) {
          const half* sQ_row = sQ + br * 256;
          const half* sK_row = sK + k * DSK;
#pragma unroll
          for (int d = 0; d < 256; d += 2) {
            half2 q2 = *reinterpret_cast<const half2*>(&sQ_row[d]);
            half2 k2 = *reinterpret_cast<const half2*>(&sK_row[d]);
            acc = fdot2(q2, k2, acc);
          }
          sP[br * BC_256 + k] = acc * scale;
        } else {
          sP[br * BC_256 + k] = -INFINITY;
        }
      } else {
        sP[br * BC_256 + k] = 0.0f;
      }
    }
    __syncthreads();

    if (t < BR_PREFILL && t < br_size) {
      float row_max = -INFINITY;
      for (int k = 0; k < blk_size; ++k) {
        row_max = fmaxf(row_max, sP[t * BC_256 + k]);
      }
      // Skip update if all KV positions in this block are masked (causal).
      // Without this guard, exp(-INFINITY - (-INFINITY)) = exp(NaN) = NaN,
      // which corrupts sL and propagates to L_partial -> NaN output.
      if (row_max > -INFINITY) {
        float new_m = fmaxf(sM[t], row_max);
        float exp_diff = expf(sM[t] - new_m);

        float sum_p = 0.0f;
        for (int k = 0; k < blk_size; ++k) {
          sum_p += expf(sP[t * BC_256 + k] - new_m);
        }
        sL[t] = exp_diff * sL[t] + sum_p;

        for (int d = 0; d < 256; ++d) {
          sO[t * 256 + d] *= exp_diff;
        }
        sM[t] = new_m;

        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_256 + k] = expf(sP[t * BC_256 + k] - new_m);
        }
      } else {
        // All-masked block: zero sP so PV loop contributes nothing.
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_256 + k] = 0.0f;
        }
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL * 256; idx += 256) {
      const int br = idx / 256;
      const int d = idx % 256;
      if (br < br_size) {
        float pv = 0.0f;
#pragma unroll
        for (int k = 0; k < BC_256; ++k) {
          if (k < blk_size) {
            float p_val = sP[br * BC_256 + k];
            float v_val = __half2float(sV[k * DSK + d]);
            pv = fmaf(p_val, v_val, pv);
          }
        }
        sO[br * 256 + d] += pv;
      }
    }
    __syncthreads();
  }

  for (int idx = t; idx < BR_PREFILL * 256; idx += 256) {
    const int br = idx / 256;
    const int d = idx % 256;
    if (br < br_size) {
      const float inv_l = 1.0f / sL[br];
      half* O_row =
          O + (q_start_global + br) * stride_qo_tok + h_q * stride_qo_h;
      float final_val = sO[br * 256 + d] * inv_l;
      O_row[d] = __float2half_rn(final_val);
    }
  }
}

// =====================================================================
// SPLIT-K PREFILL (PAGED, VARLEN): Multiple CTAs per (seq, q_block, h_q)
// =====================================================================
//
// Partitions the KV sequence dimension across multiple CTAs when
// seq_len is large. Each split CTA processes a different KV range and
// outputs partial O (unnormalized), M (row max), L (row sum).
// A separate reduction kernel combines the partials using the standard
// online softmax merge formula.
//
// Grid:
//   x: max_q_blocks_per_seq
//   y: H_q
//   z: num_seqs * kv_splits
// where the z dim encodes both seq_idx and split_idx.
//
// This increases grid utilization from H_q to H_q * kv_splits, which is
// important for large seq_len where the non-split kernel only launches
// H_q CTAs per q_block (40 for Qwen3.5, underutilizing 72 CUs).
// =====================================================================

__global__
__launch_bounds__(128, 1) void fa_prefill_paged_varlen_splitk_kernel_128(
    const half* __restrict__ Q, const half* __restrict__ key_cache,
    const half* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ cu_query_lens, const int* __restrict__ seq_lens,
    const int stride_kc0, const int stride_kc1, const int stride_kc2,
    const int stride_kc3, const int stride_kc4, const int stride_vc0,
    const int stride_vc1, const int stride_vc2, const int stride_vc3,
    const int stride_vc4, const int max_blocks, const int block_size,
    const int x_dim, const int num_seqs, const int kv_splits,
    float* __restrict__ O_partial, float* __restrict__ M_partial,
    float* __restrict__ L_partial, const int H_q, const int H_kv,
    const int kv_group_num, const float scale, const int causal,
    const int sliding_window) {
  const int seq_idx = blockIdx.z / kv_splits;
  const int split_idx = blockIdx.z % kv_splits;
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (seq_idx >= num_seqs || h_q >= H_q) return;

  const int q_start_in_seq = q_block * BR_PREFILL;
  const int seq_query_len = cu_query_lens[seq_idx + 1] - cu_query_lens[seq_idx];
  if (q_start_in_seq >= seq_query_len) return;
  const int q_start_global = cu_query_lens[seq_idx] + q_start_in_seq;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR_PREFILL, seq_query_len - q_start_in_seq);
  const int* seq_block_table = block_table + seq_idx * max_blocks;

  // Split the KV range [0, seq_len) into kv_splits chunks, then drop the
  // tiles this q block cannot see.
  const int kv_per_split = (seq_len + kv_splits - 1) / kv_splits;
  const int q_first = (seq_len - seq_query_len) + q_start_in_seq;
  int kv_start = split_idx * kv_per_split;
  int kv_end = min(kv_start + kv_per_split, seq_len);
  fa_clip_kv_walk(kv_start, kv_end, q_first, br_size, causal, sliding_window,
                  BC);
  if (kv_start >= kv_end) {
    // Empty split: write zero partials.
    const int partial_base_empty =
        ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
    for (int br = 0; br < br_size; ++br) {
      M_partial[partial_base_empty + br * (H_q * kv_splits)] = -INFINITY;
      L_partial[partial_base_empty + br * (H_q * kv_splits)] = 0.0f;
      for (int d = t; d < 128; d += 128) {
        O_partial[(partial_base_empty + br * (H_q * kv_splits)) * 128 + d] =
            0.0f;
      }
    }
    return;
  }

  // O and Q have shape [N_q, H_q, D]. Stride: token dim = H_q*D, head dim = D.
  const int stride_qo_tok = H_q * 128;
  const int stride_qo_h = 128;

  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sK = sQ + BR_PREFILL * 128;
  half* sV = sK + BC * 128;
  float* sP = reinterpret_cast<float*>(sV + BC * 128);
  float* sM = sP + BC * BR_PREFILL;
  float* sL = sM + BR_PREFILL;
  float* sO = sL + BR_PREFILL;

  // Load Q[Br x D] into shared memory.
  {
    const half* Q_row =
        Q + (q_start_global * stride_qo_tok + h_q * stride_qo_h);
    for (int i = t; i < BR_PREFILL * 128; i += THREADS_PREFILL) {
      const int br = i / 128;
      const int d = i % 128;
      sQ[i] =
          (br < br_size) ? Q_row[br * stride_qo_tok + d] : __float2half(0.0f);
    }
  }
  __syncthreads();

  if (t < BR_PREFILL) {
    sM[t] = -INFINITY;
    sL[t] = 0.0f;
  }
  for (int i = t; i < BR_PREFILL * 128; i += THREADS_PREFILL) {
    sO[i] = 0.0f;
  }
  __syncthreads();

  // Stream over this split's KV range.
  for (int n = kv_start; n < kv_end; n += BC) {
    const int blk_size = min(BC, kv_end - n);

    for (int i = t; i < BC * 128; i += THREADS_PREFILL) {
      const int n_local = i / 128;
      const int d = i % 128;
      if (n_local < blk_size) {
        const int n_global = n + n_local;
        const int block_idx = seq_block_table[n_global / block_size];
        const int slot = n_global % block_size;
        const int d_sub = d / x_dim;
        const int x_idx = d % x_dim;
        const half* k_ptr = key_cache + block_idx * stride_kc0 +
                            h_kv * stride_kc1 + d_sub * stride_kc2 +
                            slot * stride_kc3 + x_idx * stride_kc4;
        const half* v_ptr = value_cache + block_idx * stride_vc0 +
                            h_kv * stride_vc1 + d_sub * stride_vc2 +
                            slot * stride_vc3 + x_idx * stride_vc4;
        sK[i] = *k_ptr;
        sV[i] = *v_ptr;
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL * BC; idx += THREADS_PREFILL) {
      const int br = idx / BC;
      const int k = idx % BC;
      float acc = 0.0f;
      if (br < br_size && k < blk_size) {
        if (!fa_masked(q_first + br, n + k, causal, sliding_window)) {
          const half* sQ_row = sQ + br * 128;
          const half* sK_row = sK + k * 128;
#pragma unroll
          for (int d = 0; d < 128; d += 2) {
            half2 q2 = *reinterpret_cast<const half2*>(&sQ_row[d]);
            half2 k2 = *reinterpret_cast<const half2*>(&sK_row[d]);
            acc = fdot2(q2, k2, acc);
          }
          sP[br * BC + k] = acc * scale;
        } else {
          sP[br * BC + k] = -INFINITY;
        }
      } else {
        sP[br * BC + k] = 0.0f;
      }
    }
    __syncthreads();

    if (t < BR_PREFILL && t < br_size) {
      float row_max = -INFINITY;
      for (int k = 0; k < blk_size; ++k) {
        row_max = fmaxf(row_max, sP[t * BC + k]);
      }
      // Skip update if all KV positions in this block are masked (causal).
      // Without this guard, exp(-INFINITY - (-INFINITY)) = exp(NaN) = NaN,
      // which corrupts sL and propagates to L_partial -> NaN output.
      if (row_max > -INFINITY) {
        float new_m = fmaxf(sM[t], row_max);
        float exp_diff = expf(sM[t] - new_m);

        float sum_p = 0.0f;
        for (int k = 0; k < blk_size; ++k) {
          sum_p += expf(sP[t * BC + k] - new_m);
        }
        sL[t] = exp_diff * sL[t] + sum_p;

        for (int d = 0; d < 128; ++d) {
          sO[t * 128 + d] *= exp_diff;
        }
        sM[t] = new_m;

        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC + k] = expf(sP[t * BC + k] - new_m);
        }
      } else {
        // All-masked block: zero sP so PV loop contributes nothing.
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC + k] = 0.0f;
        }
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL * 128; idx += THREADS_PREFILL) {
      const int br = idx / 128;
      const int d = idx % 128;
      if (br < br_size) {
        float pv = 0.0f;
#pragma unroll
        for (int k = 0; k < BC; ++k) {
          if (k < blk_size) {
            float p_val = sP[br * BC + k];
            float v_val = __half2float(sV[k * 128 + d]);
            pv = fmaf(p_val, v_val, pv);
          }
        }
        sO[br * 128 + d] += pv;
      }
    }
    __syncthreads();
  }

  // Write partial O (unnormalized), M, L. Layout [N, H_q, kv_splits, D]:
  // row br is token q_start_global + br, at slot
  // (token * H_q + h_q) * kv_splits + split_idx. Thread t < br_size writes
  // row t's M/L; all threads cooperate on each D-dim row (strided loop).
  const int partial_base =
      ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
  // Only real rows (br < br_size) are written: the partial buffers are
  // sized [N, H_q, kv_splits, *], so writing padding rows of the last
  // q_block would index past the allocation when N % BR_PREFILL != 0.
  if (t < br_size) {
    const int br = t;
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    M_partial[slot] = sM[br];
    L_partial[slot] = sL[br];
  }
  for (int br = 0; br < br_size; ++br) {
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    for (int d = t; d < 128; d += THREADS_PREFILL) {
      O_partial[slot * 128 + d] = sO[br * 128 + d];
    }
  }
}

// Reduction kernel: combine the kv_splits partials of each (token, h_q) into
// the final O. Partial layout [N, H_q, kv_splits, D] (M/L without D), slot
// (token * H_q + h_q) * kv_splits + split, as the split-K kernels write it.
// Grid: (max_q_blocks, H_q, 1). One CTA per (q_block, h_q); loops over the
// BR_PREFILL tokens q_block * BR_PREFILL + br of the flat token axis.
__global__ void fa_prefill_paged_varlen_splitk_reduce_kernel_128(
    const float* __restrict__ O_partial, const float* __restrict__ M_partial,
    const float* __restrict__ L_partial, half* __restrict__ O,
    const int max_q_blocks, const int H_q, const int kv_splits,
    const int stride_qo_tok, const int stride_qo_h, const int num_tokens) {
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int d = threadIdx.x;
  if (q_block >= max_q_blocks || h_q >= H_q || d >= 128) return;

  const int q_start_global = q_block * BR_PREFILL;

  for (int br = 0; br < BR_PREFILL; ++br) {
    const int token = q_start_global + br;
    // Padding rows of the last q_block have no partials written for them;
    // skip so we never read/write past the [N, ...] buffers.
    if (token >= num_tokens) break;
    // Partial slot base of this token.
    const int64_t slot_base =
        ((int64_t)((q_start_global + br) * H_q + h_q)) * (int64_t)kv_splits;

    float m_global = -INFINITY;
    for (int s = 0; s < kv_splits; ++s) {
      m_global = fmaxf(m_global, M_partial[slot_base + s]);
    }
    if (m_global == -INFINITY) {
      O[token * stride_qo_tok + h_q * stride_qo_h + d] = __float2half(0.0f);
      continue;
    }
    float l_combined = 0.0f;
    float o_combined = 0.0f;
    for (int s = 0; s < kv_splits; ++s) {
      const float w = expf(M_partial[slot_base + s] - m_global);
      l_combined += w * L_partial[slot_base + s];
      o_combined += w * O_partial[(slot_base + s) * 128 + d];
    }
    O[token * stride_qo_tok + h_q * stride_qo_h + d] =
        __float2half_rn(o_combined / l_combined);
  }
}

// HEAD_DIM = 256 split-K prefill kernel.
__global__
__launch_bounds__(256, 1) void fa_prefill_paged_varlen_splitk_kernel_256(
    const half* __restrict__ Q, const half* __restrict__ key_cache,
    const half* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ cu_query_lens, const int* __restrict__ seq_lens,
    const int stride_kc0, const int stride_kc1, const int stride_kc2,
    const int stride_kc3, const int stride_kc4, const int stride_vc0,
    const int stride_vc1, const int stride_vc2, const int stride_vc3,
    const int stride_vc4, const int max_blocks, const int block_size,
    const int x_dim, const int num_seqs, const int kv_splits,
    float* __restrict__ O_partial, float* __restrict__ M_partial,
    float* __restrict__ L_partial, const int H_q, const int H_kv,
    const int kv_group_num, const float scale, const int causal,
    const int sliding_window) {
  const int seq_idx = blockIdx.z / kv_splits;
  const int split_idx = blockIdx.z % kv_splits;
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (seq_idx >= num_seqs || h_q >= H_q) return;

  const int q_start_in_seq = q_block * BR_PREFILL;
  const int seq_query_len = cu_query_lens[seq_idx + 1] - cu_query_lens[seq_idx];
  if (q_start_in_seq >= seq_query_len) return;
  const int q_start_global = cu_query_lens[seq_idx] + q_start_in_seq;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR_PREFILL, seq_query_len - q_start_in_seq);
  const int* seq_block_table = block_table + seq_idx * max_blocks;

  // Split the KV range [0, seq_len) into kv_splits chunks, then drop the
  // tiles this q block cannot see.
  const int kv_per_split = (seq_len + kv_splits - 1) / kv_splits;
  const int q_first = (seq_len - seq_query_len) + q_start_in_seq;
  int kv_start = split_idx * kv_per_split;
  int kv_end = min(kv_start + kv_per_split, seq_len);
  fa_clip_kv_walk(kv_start, kv_end, q_first, br_size, causal, sliding_window,
                  BC_256);
  if (kv_start >= kv_end) {
    const int partial_base_empty =
        ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
    for (int br = 0; br < br_size; ++br) {
      M_partial[partial_base_empty + br * (H_q * kv_splits)] = -INFINITY;
      L_partial[partial_base_empty + br * (H_q * kv_splits)] = 0.0f;
      for (int d = t; d < 256; d += 256) {
        O_partial[(partial_base_empty + br * (H_q * kv_splits)) * 256 + d] =
            0.0f;
      }
    }
    return;
  }

  const int stride_qo_tok = H_q * 256;
  const int stride_qo_h = 256;

  // sK/sV rows padded to 264 halves so the vectorized K store (one 16B
  // write per lane across consecutive n_local) does not collapse onto a
  // single smem bank quad.
  constexpr int DSK = 256 + 8;
  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sK = sQ + BR_PREFILL * 256;
  half* sV = sK + BC_256 * DSK;
  float* sP = reinterpret_cast<float*>(sV + BC_256 * DSK);
  float* sM = sP + BC_256 * BR_PREFILL;
  float* sL = sM + BR_PREFILL;
  float* sO = sL + BR_PREFILL;
  __shared__ int s_blk[BC_256];
  __shared__ int s_slot[BC_256];

  {
    const half* Q_row =
        Q + (q_start_global * stride_qo_tok + h_q * stride_qo_h);
    for (int g = t; g < BR_PREFILL * 32; g += 256) {
      const int br = g / 32;
      const int dx = g % 32;
      uint4 q4 = make_uint4(0, 0, 0, 0);
      if (br < br_size) {
        q4 = *reinterpret_cast<const uint4*>(Q_row + br * stride_qo_tok +
                                             dx * 8);
      }
      *reinterpret_cast<uint4*>(&sQ[br * 256 + dx * 8]) = q4;
    }
  }
  __syncthreads();

  if (t < BR_PREFILL) {
    sM[t] = -INFINITY;
    sL[t] = 0.0f;
  }
  for (int i = t; i < BR_PREFILL * 256; i += 256) {
    sO[i] = 0.0f;
  }
  __syncthreads();

  for (int n = kv_start; n < kv_end; n += BC_256) {
    const int blk_size = min(BC_256, kv_end - n);

    // Page mapping once per KV block: kills the per-element div/mod and
    // block_table re-reads.
    if (t < BC_256) {
      const int n_global = n + t;
      const bool ok = (t < blk_size);
      s_blk[t] = ok ? seq_block_table[n_global / block_size] : 0;
      s_slot[t] = ok ? (n_global % block_size) : 0;
    }
    __syncthreads();

    const bool kv_vec_ok = (stride_kc4 == 1) && (stride_vc3 == 1) &&
                           x_dim == 8 && ((block_size & 7) == 0);
    if (kv_vec_ok) {
      // K is x-packed: 8 consecutive d are contiguous per (slot, d_sub).
      // n_local-fastest mapping: each warp covers 32 consecutive slots
      // (512B contiguous global) for one d_sub; padded rows keep the 16B
      // smem stores at <=4-way bank conflicts.
      constexpr int NX = 256 / 8;
      for (int i = t; i < BC_256 * NX; i += 256) {
        const int n_local = i % BC_256;
        const int d_sub = i / BC_256;
        if (n_local < blk_size) {
          const half* kp = reinterpret_cast<const half*>(key_cache) +
                           s_blk[n_local] * stride_kc0 + h_kv * stride_kc1 +
                           d_sub * stride_kc2 + s_slot[n_local] * stride_kc3;
          *reinterpret_cast<uint4*>(&sK[n_local * DSK + d_sub * 8]) =
              *reinterpret_cast<const uint4*>(kp);
        }
      }
      // V is slot-innermost: 8 consecutive slots contiguous per d.
      // Slot-group-fastest mapping: 64B contiguous global runs per warp.
      constexpr int NSG = BC_256 / 8;
      for (int i = t; i < 256 * NSG; i += 256) {
        const int sg = i % NSG;
        const int d = i / NSG;
        const int n_local = sg * 8;
        if (n_local < blk_size) {
          const half* vp = reinterpret_cast<const half*>(value_cache) +
                           s_blk[n_local] * stride_vc0 + h_kv * stride_vc1 +
                           (d / 8) * stride_vc2 + (d % 8) * stride_vc4 +
                           s_slot[n_local] * stride_vc3;
          if ((s_slot[n_local] & 7) == 0) {
            const uint4 v4 = *reinterpret_cast<const uint4*>(vp);
            const half* vv = reinterpret_cast<const half*>(&v4);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              sV[(n_local + j) * DSK + d] = vv[j];
            }
          } else {
// Misaligned groups can straddle a block boundary — per-element
// page lookup (aligned groups never straddle: block_size%8==0).
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int nl = n_local + j;
              if (nl < blk_size) {
                sV[nl * DSK + d] =
                    *(reinterpret_cast<const half*>(value_cache) +
                      s_blk[nl] * stride_vc0 + h_kv * stride_vc1 +
                      (d / 8) * stride_vc2 + (d % 8) * stride_vc4 +
                      s_slot[nl] * stride_vc3);
              }
            }
          }
        }
      }
    } else {
      for (int i = t; i < BC_256 * 256; i += 256) {
        const int n_local = i / 256;
        const int d = i % 256;
        if (n_local < blk_size) {
          const int d_sub = d / x_dim;
          const int x_idx = d % x_dim;
          const half* k_ptr = key_cache + s_blk[n_local] * stride_kc0 +
                              h_kv * stride_kc1 + d_sub * stride_kc2 +
                              s_slot[n_local] * stride_kc3 + x_idx * stride_kc4;
          const half* v_ptr = value_cache + s_blk[n_local] * stride_vc0 +
                              h_kv * stride_vc1 + d_sub * stride_vc2 +
                              s_slot[n_local] * stride_vc3 + x_idx * stride_vc4;
          sK[n_local * DSK + d] = *k_ptr;
          sV[n_local * DSK + d] = *v_ptr;
        }
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL * BC_256; idx += 256) {
      const int br = idx / BC_256;
      const int k = idx % BC_256;
      float acc = 0.0f;
      if (br < br_size && k < blk_size) {
        if (!fa_masked(q_first + br, n + k, causal, sliding_window)) {
          const half* sQ_row = sQ + br * 256;
          const half* sK_row = sK + k * DSK;
#pragma unroll
          for (int d = 0; d < 256; d += 2) {
            half2 q2 = *reinterpret_cast<const half2*>(&sQ_row[d]);
            half2 k2 = *reinterpret_cast<const half2*>(&sK_row[d]);
            acc = fdot2(q2, k2, acc);
          }
          sP[br * BC_256 + k] = acc * scale;
        } else {
          sP[br * BC_256 + k] = -INFINITY;
        }
      } else {
        sP[br * BC_256 + k] = 0.0f;
      }
    }
    __syncthreads();

    if (t < BR_PREFILL && t < br_size) {
      float row_max = -INFINITY;
      for (int k = 0; k < blk_size; ++k) {
        row_max = fmaxf(row_max, sP[t * BC_256 + k]);
      }
      // Skip update if all KV positions in this block are masked (causal).
      // Without this guard, exp(-INFINITY - (-INFINITY)) = exp(NaN) = NaN,
      // which corrupts sL and propagates to L_partial -> NaN output.
      if (row_max > -INFINITY) {
        float new_m = fmaxf(sM[t], row_max);
        float exp_diff = expf(sM[t] - new_m);

        float sum_p = 0.0f;
        for (int k = 0; k < blk_size; ++k) {
          sum_p += expf(sP[t * BC_256 + k] - new_m);
        }
        sL[t] = exp_diff * sL[t] + sum_p;

        for (int d = 0; d < 256; ++d) {
          sO[t * 256 + d] *= exp_diff;
        }
        sM[t] = new_m;

        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_256 + k] = expf(sP[t * BC_256 + k] - new_m);
        }
      } else {
        // All-masked block: zero sP so PV loop contributes nothing.
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_256 + k] = 0.0f;
        }
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL * 256; idx += 256) {
      const int br = idx / 256;
      const int d = idx % 256;
      if (br < br_size) {
        float pv = 0.0f;
#pragma unroll
        for (int k = 0; k < BC_256; ++k) {
          if (k < blk_size) {
            float p_val = sP[br * BC_256 + k];
            float v_val = __half2float(sV[k * DSK + d]);
            pv = fmaf(p_val, v_val, pv);
          }
        }
        sO[br * 256 + d] += pv;
      }
    }
    __syncthreads();
  }

  const int partial_base =
      ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
  // Only real rows (br < br_size) are written: the partial buffers are
  // sized [N, H_q, kv_splits, *], so writing padding rows of the last
  // q_block would index past the allocation when N % BR_PREFILL != 0.
  if (t < br_size) {
    const int br = t;
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    M_partial[slot] = sM[br];
    L_partial[slot] = sL[br];
  }
  for (int br = 0; br < br_size; ++br) {
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    for (int d = t; d < 256; d += 256) {
      O_partial[slot * 256 + d] = sO[br * 256 + d];
    }
  }
}

// HEAD_DIM = 256 reduction kernel; same layout and grid as the D=128 one.
__global__ void fa_prefill_paged_varlen_splitk_reduce_kernel_256(
    const float* __restrict__ O_partial, const float* __restrict__ M_partial,
    const float* __restrict__ L_partial, half* __restrict__ O,
    const int max_q_blocks, const int H_q, const int kv_splits,
    const int stride_qo_tok, const int stride_qo_h, const int num_tokens) {
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int d = threadIdx.x;
  if (q_block >= max_q_blocks || h_q >= H_q || d >= 256) return;

  const int q_start_global = q_block * BR_PREFILL;

  for (int br = 0; br < BR_PREFILL; ++br) {
    const int token = q_start_global + br;
    // Padding rows of the last q_block have no partials written for them;
    // skip so we never read/write past the [N, ...] buffers.
    if (token >= num_tokens) break;
    // Partial slot base of this token.
    const int64_t slot_base =
        ((int64_t)((q_start_global + br) * H_q + h_q)) * (int64_t)kv_splits;

    float m_global = -INFINITY;
    for (int s = 0; s < kv_splits; ++s) {
      m_global = fmaxf(m_global, M_partial[slot_base + s]);
    }
    if (m_global == -INFINITY) {
      O[token * stride_qo_tok + h_q * stride_qo_h + d] = __float2half(0.0f);
      continue;
    }
    float l_combined = 0.0f;
    float o_combined = 0.0f;
    for (int s = 0; s < kv_splits; ++s) {
      const float w = expf(M_partial[slot_base + s] - m_global);
      l_combined += w * L_partial[slot_base + s];
      o_combined += w * O_partial[(slot_base + s) * 256 + d];
    }
    O[token * stride_qo_tok + h_q * stride_qo_h + d] =
        __float2half_rn(o_combined / l_combined);
  }
}

// =====================================================================
// SPLIT-K PREFILL (PAGED, VARLEN) — INT8 PER-TOKEN-HEAD
// =====================================================================
//
// Native int8 prefill kernel. Mirrors the fp16 splitk structure but uses
// the v3 wiki "live contract" pattern for the QK dot product (packed
// dword reads from sK, fused i8->fp32->scale->fp16->V_DOT2). The K/V
// cache is int8 with per-(token,head) scales; sK/sV are stored as int8
// in shared memory (½ the smem cost of the fp16 splitk kernel).
//
// Smem layout (D=128, BR=16, BC=64):
//   sQ         [BR][D] fp16    = 16 * 128 * 2  = 4 KB
//   sK, sV     [BC][D] int8    = 64 * 128 * 1  = 8 KB each (vs 16 KB fp16)
//   sP         [BC][BR] fp32   = 64 * 16 * 4   = 4 KB
//   sM, sL     [BR] fp32       = 16 * 4 * 2    = 128 B
//   sO         [BR][D] fp32    = 16 * 128 * 4  = 8 KB
//   sKscales   [BC] fp32       = 64 * 4        = 256 B
//   sVscales   [BC] fp32       = 64 * 4        = 256 B
//   sRed       [5] fp32        = 20 B
//   Total                      ≈ 32.7 KB (vs ~48 KB fp16 splitk)
//
// block_size is the caller's (any value). Partials: [N, H_q, kv_splits, D]
// at slot (token * H_q + h_q) * kv_splits + split, as the fp16 split-K
// kernels write them, so the shared reduce kernels combine them.
//
// Grid: (max_q_blocks_per_seq, H_q, num_seqs * kv_splits). z encodes
// (seq_idx, split_idx) — same convention as the fp16 splitk kernel.
// =====================================================================

__global__
__launch_bounds__(128, 1) void fa_prefill_paged_varlen_splitk_kernel_int8_128(
    const half* __restrict__ Q, const int8_t* __restrict__ key_cache,
    const int8_t* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ cu_query_lens, const int* __restrict__ seq_lens,
    const int stride_kc0, const int stride_kc1, const int stride_kc2,
    const int stride_kc3, const int stride_kc4, const int stride_vc0,
    const int stride_vc1, const int stride_vc2, const int stride_vc3,
    const int stride_vc4, const int max_blocks, const int block_size,
    const int x_dim, const int num_seqs, const int kv_splits,
    float* __restrict__ O_partial, float* __restrict__ M_partial,
    float* __restrict__ L_partial, const int H_q, const int H_kv,
    const int kv_group_num, const float scale, const int causal,
    const int sliding_window, const float* __restrict__ k_scale_ptr,
    const float* __restrict__ v_scale_ptr) {
  constexpr int HEAD_DIM = 128;
  constexpr int THREADS_PREFILL_LOC = 128;
  constexpr int BC_LOC = 64;
  constexpr int BR_PREFILL_LOC = 16;
  constexpr int NDWORDS = HEAD_DIM / 4;

  const int seq_idx = blockIdx.z / kv_splits;
  const int split_idx = blockIdx.z % kv_splits;
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (seq_idx >= num_seqs || h_q >= H_q) return;

  const int q_start_in_seq = q_block * BR_PREFILL_LOC;
  const int seq_query_len = cu_query_lens[seq_idx + 1] - cu_query_lens[seq_idx];
  if (q_start_in_seq >= seq_query_len) return;
  const int q_start_global = cu_query_lens[seq_idx] + q_start_in_seq;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR_PREFILL_LOC, seq_query_len - q_start_in_seq);
  const int* seq_block_table = block_table + seq_idx * max_blocks;

  // Split the KV range [0, seq_len) into kv_splits chunks, then drop the
  // tiles this q block cannot see.
  const int kv_per_split = (seq_len + kv_splits - 1) / kv_splits;
  const int q_first = (seq_len - seq_query_len) + q_start_in_seq;
  int kv_start = split_idx * kv_per_split;
  int kv_end = min(kv_start + kv_per_split, seq_len);
  fa_clip_kv_walk(kv_start, kv_end, q_first, br_size, causal, sliding_window,
                  BC_LOC);
  if (kv_start >= kv_end) {
    // Empty split: write zero partials.
    const int partial_base_empty =
        ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
    for (int br = 0; br < br_size; ++br) {
      M_partial[partial_base_empty + br * (H_q * kv_splits)] = -INFINITY;
      L_partial[partial_base_empty + br * (H_q * kv_splits)] = 0.0f;
      for (int d = t; d < HEAD_DIM; d += THREADS_PREFILL_LOC) {
        O_partial[(partial_base_empty + br * (H_q * kv_splits)) * HEAD_DIM +
                  d] = 0.0f;
      }
    }
    return;
  }

  const int stride_qo_tok = H_q * HEAD_DIM;
  const int stride_qo_h = HEAD_DIM;

  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  int8_t* sK = reinterpret_cast<int8_t*>(sQ + BR_PREFILL_LOC * HEAD_DIM);
  int8_t* sV = sK + BC_LOC * HEAD_DIM;
  float* sP = reinterpret_cast<float*>(sV + BC_LOC * HEAD_DIM);
  float* sM = sP + BC_LOC * BR_PREFILL_LOC;
  float* sL = sM + BR_PREFILL_LOC;
  float* sO = sL + BR_PREFILL_LOC;
  float* sKscales = sO + BR_PREFILL_LOC * HEAD_DIM;
  float* sVscales = sKscales + BC_LOC;

  // Load Q[Br x D] into shared memory (fp16).
  {
    const half* Q_row =
        Q + (q_start_global * stride_qo_tok + h_q * stride_qo_h);
    for (int i = t; i < BR_PREFILL_LOC * HEAD_DIM; i += THREADS_PREFILL_LOC) {
      const int br = i / HEAD_DIM;
      const int d = i % HEAD_DIM;
      sQ[i] =
          (br < br_size) ? Q_row[br * stride_qo_tok + d] : __float2half(0.0f);
    }
  }
  __syncthreads();

  if (t < BR_PREFILL_LOC) {
    sM[t] = -INFINITY;
    sL[t] = 0.0f;
  }
  for (int i = t; i < BR_PREFILL_LOC * HEAD_DIM; i += THREADS_PREFILL_LOC) {
    sO[i] = 0.0f;
  }
  __syncthreads();

  // Stream over this split's KV range.
  for (int n = kv_start; n < kv_end; n += BC_LOC) {
    const int blk_size = min(BC_LOC, kv_end - n);

    // Cooperative load sK[BC][D] and sV[BC][D] from paged int8 cache.
    // Each byte read goes through the paged address translation; the
    // resulting sK/sV are laid out [BC][D] int8 (contiguous in d).
    for (int i = t; i < BC_LOC * HEAD_DIM; i += THREADS_PREFILL_LOC) {
      const int n_local = i / HEAD_DIM;
      const int d = i % HEAD_DIM;
      if (n_local < blk_size) {
        const int n_global = n + n_local;
        const int block_idx = seq_block_table[n_global / block_size];
        const int slot = n_global % block_size;
        const int d_sub = d / x_dim;
        const int x_idx = d % x_dim;
        const int8_t* k_ptr = key_cache + block_idx * stride_kc0 +
                              h_kv * stride_kc1 + d_sub * stride_kc2 +
                              slot * stride_kc3 + x_idx * stride_kc4;
        const int8_t* v_ptr = value_cache + block_idx * stride_vc0 +
                              h_kv * stride_vc1 + d_sub * stride_vc2 +
                              slot * stride_vc3 + x_idx * stride_vc4;
        sK[i] = *k_ptr;
        sV[i] = *v_ptr;
      }
    }
    // Pre-load per-(token,head) K and V scales for this KV block.
    for (int k = t; k < BC_LOC; k += THREADS_PREFILL_LOC) {
      if (k < blk_size) {
        const int n_global = n + k;
        sKscales[k] = k_scale_ptr[n_global * H_kv + h_kv];
        sVscales[k] = v_scale_ptr[n_global * H_kv + h_kv];
      } else {
        sKscales[k] = 1.0f;
        sVscales[k] = 1.0f;
      }
    }
    __syncthreads();

    // ---- QK: v3 wiki pattern — packed int reads from sK, fused
    //      i8->fp32 with per-(token,head) scale, promote to half2 pairs,
    //      V_DOT2_F32_F16 against pre-loaded fp16 Q. ----
    for (int idx = t; idx < BR_PREFILL_LOC * BC_LOC;
         idx += THREADS_PREFILL_LOC) {
      const int br = idx / BC_LOC;
      const int k = idx % BC_LOC;
      float acc = 0.0f;
      if (br < br_size && k < blk_size) {
        if (!fa_masked(q_first + br, n + k, causal, sliding_window)) {
          const float k_s = sKscales[k];
          const half* sQ_row = sQ + br * HEAD_DIM;
          const int8_t* sK_row = sK + k * HEAD_DIM;
#pragma unroll
          for (int w = 0; w < NDWORDS; ++w) {
            // Packed dword read from sK (contiguous within row).
            const int32_t k_packed =
                *reinterpret_cast<const int*>(&sK_row[w * 4]);
            const float kf0 = (float)(int8_t)(k_packed & 0xFF) * k_s;
            const float kf1 = (float)(int8_t)((k_packed >> 8) & 0xFF) * k_s;
            const float kf2 = (float)(int8_t)((k_packed >> 16) & 0xFF) * k_s;
            const float kf3 = (float)(int8_t)((k_packed >> 24) & 0xFF) * k_s;
            const half2 k01 =
                __halves2half2(__float2half_rn(kf0), __float2half_rn(kf1));
            const half2 k23 =
                __halves2half2(__float2half_rn(kf2), __float2half_rn(kf3));
            const half2 q01 =
                *reinterpret_cast<const half2*>(&sQ_row[w * 4 + 0]);
            const half2 q23 =
                *reinterpret_cast<const half2*>(&sQ_row[w * 4 + 2]);
            acc = fdot2(q01, k01, acc);
            acc = fdot2(q23, k23, acc);
          }
          sP[br * BC_LOC + k] = acc * scale;
        } else {
          sP[br * BC_LOC + k] = -INFINITY;
        }
      } else {
        sP[br * BC_LOC + k] = 0.0f;
      }
    }
    __syncthreads();

    // ---- Online softmax update. Same as fp16 splitk. ----
    if (t < BR_PREFILL_LOC && t < br_size) {
      float row_max = -INFINITY;
      for (int k = 0; k < blk_size; ++k) {
        row_max = fmaxf(row_max, sP[t * BC_LOC + k]);
      }
      if (row_max > -INFINITY) {
        float new_m = fmaxf(sM[t], row_max);
        float exp_diff = expf(sM[t] - new_m);
        float sum_p = 0.0f;
        for (int k = 0; k < blk_size; ++k) {
          sum_p += expf(sP[t * BC_LOC + k] - new_m);
        }
        sL[t] = exp_diff * sL[t] + sum_p;
        for (int d = 0; d < HEAD_DIM; ++d) {
          sO[t * HEAD_DIM + d] *= exp_diff;
        }
        sM[t] = new_m;
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_LOC + k] = expf(sP[t * BC_LOC + k] - new_m);
        }
      } else {
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_LOC + k] = 0.0f;
        }
      }
    }
    __syncthreads();

    // ---- PV: scalar int8 reads from sV with per-(token,head) scale. ----
    for (int idx = t; idx < BR_PREFILL_LOC * HEAD_DIM;
         idx += THREADS_PREFILL_LOC) {
      const int br = idx / HEAD_DIM;
      const int d = idx % HEAD_DIM;
      if (br < br_size) {
        float pv = 0.0f;
#pragma unroll
        for (int k = 0; k < BC_LOC; ++k) {
          if (k < blk_size) {
            float p_val = sP[br * BC_LOC + k];
            float v_val = (float)sV[k * HEAD_DIM + d] * sVscales[k];
            pv = fmaf(p_val, v_val, pv);
          }
        }
        sO[br * HEAD_DIM + d] += pv;
      }
    }
    __syncthreads();
  }

  // Write partial O (unnormalized), M, L (same layout as fp16 splitk).
  const int partial_base =
      ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
  // Only real rows (br < br_size) are written (padding rows of the last
  // q_block have no partial-buffer slots allocated for them).
  if (t < br_size) {
    const int br = t;
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    M_partial[slot] = sM[br];
    L_partial[slot] = sL[br];
  }
  for (int br = 0; br < br_size; ++br) {
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    for (int d = t; d < HEAD_DIM; d += THREADS_PREFILL_LOC) {
      O_partial[slot * HEAD_DIM + d] = sO[br * HEAD_DIM + d];
    }
  }
}

// HEAD_DIM = 256 split-K prefill kernel (int8 per-token-head).
__global__
__launch_bounds__(256, 1) void fa_prefill_paged_varlen_splitk_kernel_int8_256(
    const half* __restrict__ Q, const int8_t* __restrict__ key_cache,
    const int8_t* __restrict__ value_cache, const int* __restrict__ block_table,
    const int* __restrict__ cu_query_lens, const int* __restrict__ seq_lens,
    const int stride_kc0, const int stride_kc1, const int stride_kc2,
    const int stride_kc3, const int stride_kc4, const int stride_vc0,
    const int stride_vc1, const int stride_vc2, const int stride_vc3,
    const int stride_vc4, const int max_blocks, const int block_size,
    const int x_dim, const int num_seqs, const int kv_splits,
    float* __restrict__ O_partial, float* __restrict__ M_partial,
    float* __restrict__ L_partial, const int H_q, const int H_kv,
    const int kv_group_num, const float scale, const int causal,
    const int sliding_window, const float* __restrict__ k_scale_ptr,
    const float* __restrict__ v_scale_ptr) {
  constexpr int HEAD_DIM = 256;
  constexpr int THREADS_PREFILL_LOC = 256;
  constexpr int BC_LOC = 32;
  constexpr int BR_PREFILL_LOC = 16;
  constexpr int NDWORDS = HEAD_DIM / 4;

  const int seq_idx = blockIdx.z / kv_splits;
  const int split_idx = blockIdx.z % kv_splits;
  const int q_block = blockIdx.x;
  const int h_q = blockIdx.y;
  const int t = threadIdx.x;
  const int h_kv = h_q / kv_group_num;
  if (seq_idx >= num_seqs || h_q >= H_q) return;

  const int q_start_in_seq = q_block * BR_PREFILL_LOC;
  const int seq_query_len = cu_query_lens[seq_idx + 1] - cu_query_lens[seq_idx];
  if (q_start_in_seq >= seq_query_len) return;
  const int q_start_global = cu_query_lens[seq_idx] + q_start_in_seq;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR_PREFILL_LOC, seq_query_len - q_start_in_seq);
  const int* seq_block_table = block_table + seq_idx * max_blocks;

  // Split the KV range [0, seq_len) into kv_splits chunks, then drop the
  // tiles this q block cannot see.
  const int kv_per_split = (seq_len + kv_splits - 1) / kv_splits;
  const int q_first = (seq_len - seq_query_len) + q_start_in_seq;
  int kv_start = split_idx * kv_per_split;
  int kv_end = min(kv_start + kv_per_split, seq_len);
  fa_clip_kv_walk(kv_start, kv_end, q_first, br_size, causal, sliding_window,
                  BC_LOC);
  if (kv_start >= kv_end) {
    const int partial_base_empty =
        ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
    for (int br = 0; br < br_size; ++br) {
      M_partial[partial_base_empty + br * (H_q * kv_splits)] = -INFINITY;
      L_partial[partial_base_empty + br * (H_q * kv_splits)] = 0.0f;
      for (int d = t; d < HEAD_DIM; d += THREADS_PREFILL_LOC) {
        O_partial[(partial_base_empty + br * (H_q * kv_splits)) * HEAD_DIM +
                  d] = 0.0f;
      }
    }
    return;
  }

  const int stride_qo_tok = H_q * HEAD_DIM;
  const int stride_qo_h = HEAD_DIM;

  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  int8_t* sK = reinterpret_cast<int8_t*>(sQ + BR_PREFILL_LOC * HEAD_DIM);
  int8_t* sV = sK + BC_LOC * HEAD_DIM;
  float* sP = reinterpret_cast<float*>(sV + BC_LOC * HEAD_DIM);
  float* sM = sP + BC_LOC * BR_PREFILL_LOC;
  float* sL = sM + BR_PREFILL_LOC;
  float* sO = sL + BR_PREFILL_LOC;
  float* sKscales = sO + BR_PREFILL_LOC * HEAD_DIM;
  float* sVscales = sKscales + BC_LOC;

  {
    const half* Q_row =
        Q + (q_start_global * stride_qo_tok + h_q * stride_qo_h);
    for (int i = t; i < BR_PREFILL_LOC * HEAD_DIM; i += THREADS_PREFILL_LOC) {
      const int br = i / HEAD_DIM;
      const int d = i % HEAD_DIM;
      sQ[i] =
          (br < br_size) ? Q_row[br * stride_qo_tok + d] : __float2half(0.0f);
    }
  }
  __syncthreads();

  if (t < BR_PREFILL_LOC) {
    sM[t] = -INFINITY;
    sL[t] = 0.0f;
  }
  for (int i = t; i < BR_PREFILL_LOC * HEAD_DIM; i += THREADS_PREFILL_LOC) {
    sO[i] = 0.0f;
  }
  __syncthreads();

  for (int n = kv_start; n < kv_end; n += BC_LOC) {
    const int blk_size = min(BC_LOC, kv_end - n);

    for (int i = t; i < BC_LOC * HEAD_DIM; i += THREADS_PREFILL_LOC) {
      const int n_local = i / HEAD_DIM;
      const int d = i % HEAD_DIM;
      if (n_local < blk_size) {
        const int n_global = n + n_local;
        const int block_idx = seq_block_table[n_global / block_size];
        const int slot = n_global % block_size;
        const int d_sub = d / x_dim;
        const int x_idx = d % x_dim;
        const int8_t* k_ptr = key_cache + block_idx * stride_kc0 +
                              h_kv * stride_kc1 + d_sub * stride_kc2 +
                              slot * stride_kc3 + x_idx * stride_kc4;
        const int8_t* v_ptr = value_cache + block_idx * stride_vc0 +
                              h_kv * stride_vc1 + d_sub * stride_vc2 +
                              slot * stride_vc3 + x_idx * stride_vc4;
        sK[i] = *k_ptr;
        sV[i] = *v_ptr;
      }
    }
    for (int k = t; k < BC_LOC; k += THREADS_PREFILL_LOC) {
      if (k < blk_size) {
        const int n_global = n + k;
        sKscales[k] = k_scale_ptr[n_global * H_kv + h_kv];
        sVscales[k] = v_scale_ptr[n_global * H_kv + h_kv];
      } else {
        sKscales[k] = 1.0f;
        sVscales[k] = 1.0f;
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL_LOC * BC_LOC;
         idx += THREADS_PREFILL_LOC) {
      const int br = idx / BC_LOC;
      const int k = idx % BC_LOC;
      float acc = 0.0f;
      if (br < br_size && k < blk_size) {
        if (!fa_masked(q_first + br, n + k, causal, sliding_window)) {
          const float k_s = sKscales[k];
          const half* sQ_row = sQ + br * HEAD_DIM;
          const int8_t* sK_row = sK + k * HEAD_DIM;
#pragma unroll
          for (int w = 0; w < NDWORDS; ++w) {
            const int32_t k_packed =
                *reinterpret_cast<const int*>(&sK_row[w * 4]);
            const float kf0 = (float)(int8_t)(k_packed & 0xFF) * k_s;
            const float kf1 = (float)(int8_t)((k_packed >> 8) & 0xFF) * k_s;
            const float kf2 = (float)(int8_t)((k_packed >> 16) & 0xFF) * k_s;
            const float kf3 = (float)(int8_t)((k_packed >> 24) & 0xFF) * k_s;
            const half2 k01 =
                __halves2half2(__float2half_rn(kf0), __float2half_rn(kf1));
            const half2 k23 =
                __halves2half2(__float2half_rn(kf2), __float2half_rn(kf3));
            const half2 q01 =
                *reinterpret_cast<const half2*>(&sQ_row[w * 4 + 0]);
            const half2 q23 =
                *reinterpret_cast<const half2*>(&sQ_row[w * 4 + 2]);
            acc = fdot2(q01, k01, acc);
            acc = fdot2(q23, k23, acc);
          }
          sP[br * BC_LOC + k] = acc * scale;
        } else {
          sP[br * BC_LOC + k] = -INFINITY;
        }
      } else {
        sP[br * BC_LOC + k] = 0.0f;
      }
    }
    __syncthreads();

    if (t < BR_PREFILL_LOC && t < br_size) {
      float row_max = -INFINITY;
      for (int k = 0; k < blk_size; ++k) {
        row_max = fmaxf(row_max, sP[t * BC_LOC + k]);
      }
      if (row_max > -INFINITY) {
        float new_m = fmaxf(sM[t], row_max);
        float exp_diff = expf(sM[t] - new_m);
        float sum_p = 0.0f;
        for (int k = 0; k < blk_size; ++k) {
          sum_p += expf(sP[t * BC_LOC + k] - new_m);
        }
        sL[t] = exp_diff * sL[t] + sum_p;
        for (int d = 0; d < HEAD_DIM; ++d) {
          sO[t * HEAD_DIM + d] *= exp_diff;
        }
        sM[t] = new_m;
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_LOC + k] = expf(sP[t * BC_LOC + k] - new_m);
        }
      } else {
        for (int k = 0; k < blk_size; ++k) {
          sP[t * BC_LOC + k] = 0.0f;
        }
      }
    }
    __syncthreads();

    for (int idx = t; idx < BR_PREFILL_LOC * HEAD_DIM;
         idx += THREADS_PREFILL_LOC) {
      const int br = idx / HEAD_DIM;
      const int d = idx % HEAD_DIM;
      if (br < br_size) {
        float pv = 0.0f;
#pragma unroll
        for (int k = 0; k < BC_LOC; ++k) {
          if (k < blk_size) {
            float p_val = sP[br * BC_LOC + k];
            float v_val = (float)sV[k * HEAD_DIM + d] * sVscales[k];
            pv = fmaf(p_val, v_val, pv);
          }
        }
        sO[br * HEAD_DIM + d] += pv;
      }
    }
    __syncthreads();
  }

  const int partial_base =
      ((q_start_global * H_q + h_q) * kv_splits) + split_idx;
  // Only real rows (br < br_size) are written (padding rows of the last
  // q_block have no partial-buffer slots allocated for them).
  if (t < br_size) {
    const int br = t;
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    M_partial[slot] = sM[br];
    L_partial[slot] = sL[br];
  }
  for (int br = 0; br < br_size; ++br) {
    const int64_t slot = partial_base + br * (H_q * kv_splits);
    for (int d = t; d < HEAD_DIM; d += THREADS_PREFILL_LOC) {
      O_partial[slot * HEAD_DIM + d] = sO[br * HEAD_DIM + d];
    }
  }
}

// INT8 PER-(TOKEN, HEAD) KV-CACHE WRITER (reshape_and_cache_int8_rdna2)
// =====================================================================
//
// Symmetric signed int8 quantize + write. Layout (matches RDNA_ATTN
// `get_kv_cache_shape` for cache_dtype_str == "int8_per_token_head"):
//   kv_cache: [2, num_blocks, H_kv, D + 4, block_size] int8
//     - kv_cache[0, b, h, 0..D, s]      : K int8 bytes (packed)
//     - kv_cache[0, b, h, D..D + 4, s]  : K fp32 scale bytes (raw LE)
//     - kv_cache[1, ...]                : V same
//
// One CTA per (token, head). Block size = HEAD_DIM threads (matches the
// decode kernel's warp32 layout). Per-(token, head) absmax reduction via
// warp_reduce_max + block_reduce_max (same helpers as the decode kernel).
//
// Scale = max(absmax / 127, 1e-6) per the kv-int8.md wiki contract.
// Quantize: q[d] = round(K[d] / scale), clamp [-127, 127].
// Store one int8 per D-element per slot. Scale stored as 4 LE bytes
// (raw fp32 bits) at position D per slot.
//
// No atomic add needed — each (token, head) pair is written by exactly
// one CTA so writes are race-free.
//
template <int HEAD_DIM>
__global__
__launch_bounds__(HEAD_DIM, 4) void reshape_and_cache_int8_rdna2_kernel(
    const half* __restrict__ key,    // [num_tokens, H_kv, D]
    const half* __restrict__ value,  // [num_tokens, H_kv, D]
    int8_t* __restrict__ key_cache,  // base of K cache [num_blocks, H_kv, D+4,
                                     // block_size]
    int8_t* __restrict__ value_cache,      // base of V cache [num_blocks, H_kv,
                                           // D+4, block_size]
    const int* __restrict__ slot_mapping,  // [num_tokens]
    const int num_tokens, const int H_kv, const int block_size) {
  const int token_idx = blockIdx.x;
  const int h_kv = blockIdx.y;
  const int d = threadIdx.x;

  // Slot for this token (-1 sentinel = skip).
  const int slot = slot_mapping[token_idx];
  if (slot < 0) return;
  if (token_idx >= num_tokens || h_kv >= H_kv) return;

  const int block_idx = slot / block_size;
  const int slot_in_block = slot % block_size;

  // Per-(token, head) absmax via warp+block reduce.
  __shared__ float shared[10];
  __shared__ float s_k_scale_sh;
  __shared__ float s_v_scale_sh;

  const half* k_row = key + (token_idx * H_kv + h_kv) * HEAD_DIM;
  const half* v_row = value + (token_idx * H_kv + h_kv) * HEAD_DIM;

  float k_x = (d < HEAD_DIM) ? __half2float(k_row[d]) : 0.0f;
  float v_x = (d < HEAD_DIM) ? __half2float(v_row[d]) : 0.0f;
  float k_amax_t = fabsf(k_x);
  float v_amax_t = fabsf(v_x);

  k_amax_t = warp_reduce_max(k_amax_t);
  v_amax_t = warp_reduce_max(v_amax_t);
  k_amax_t = block_reduce_max(k_amax_t, shared);
  v_amax_t = block_reduce_max(v_amax_t, shared);

  if (d == 0) {
    s_k_scale_sh = fmaxf(k_amax_t / 127.0f, 1e-6f);
    s_v_scale_sh = fmaxf(v_amax_t / 127.0f, 1e-6f);
  }
  __syncthreads();

  const float k_inv = 1.0f / s_k_scale_sh;
  const float v_inv = 1.0f / s_v_scale_sh;

  // Contiguous-layout strides for [num_blocks, H_kv, D+4, block_size] int8.
  //   stride_block = H_kv * (D+4) * block_size
  //   stride_h     = (D+4) * block_size
  //   stride_d     = block_size  (one slot at a time)
  //   stride_s     = 1           (innermost)
  const int row_bytes = (HEAD_DIM + 4) * block_size;
  int8_t* k_dst = key_cache + block_idx * (H_kv * row_bytes) + h_kv * row_bytes;
  int8_t* v_dst =
      value_cache + block_idx * (H_kv * row_bytes) + h_kv * row_bytes;

  // Quantize + write one int8 per thread (D bytes per slot).
  if (d < HEAD_DIM) {
    const float kq = roundf(k_x * k_inv);
    const float vq = roundf(v_x * v_inv);
    const int8_t kb = (int8_t)max(-127, min(127, (int)kq));
    const int8_t vb = (int8_t)max(-127, min(127, (int)vq));
    k_dst[d * block_size + slot_in_block] = kb;
    v_dst[d * block_size + slot_in_block] = vb;
  }

  // Scale bytes (raw fp32 LE) — 4 threads (d=0..3) each write 1 byte.
  // Per the wiki, "Pack store as int (4×i8)" — equivalent to storing the
  // 4 raw fp32 bytes at consecutive int8 positions.
  if (d < 4) {
    const int32_t k_bits = __float_as_int(s_k_scale_sh);
    const int32_t v_bits = __float_as_int(s_v_scale_sh);
    k_dst[(HEAD_DIM + d) * block_size + slot_in_block] =
        (int8_t)((k_bits >> (d * 8)) & 0xFF);
    v_dst[(HEAD_DIM + d) * block_size + slot_in_block] =
        (int8_t)((v_bits >> (d * 8)) & 0xFF);
  }
}

}  // namespace

// Test hook: the persistent O, M and L partial buffers (full capacity, 1-D)
// that the fp16 (int8 == false) or the int8 (int8 == true) split-K paged
// prefill allocates from; an unallocated buffer comes back empty.
std::vector<torch::Tensor> fa_rdna2_prefill_splitk_workspaces(bool int8) {
  const Rdna2PersistBuf* slots[3] = {&g_pref_Op, &g_pref_Mp, &g_pref_Lp};
  if (int8) {
    slots[0] = &g_pref_i8_Op;
    slots[1] = &g_pref_i8_Mp;
    slots[2] = &g_pref_i8_Lp;
  }
  std::vector<torch::Tensor> out;
  for (const Rdna2PersistBuf* b : slots) {
    out.push_back(b->buf.defined() ? b->buf : torch::empty({0}));
  }
  return out;
}

void fa_rdna2_prefill_paged_varlen(torch::Tensor Q, torch::Tensor key_cache,
                                   torch::Tensor value_cache,
                                   torch::Tensor block_table,
                                   torch::Tensor cu_query_lens,
                                   torch::Tensor seq_lens, int64_t block_size,
                                   int64_t causal, int64_t sliding_window,
                                   double scale, torch::Tensor out) {
  TORCH_CHECK(Q.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda(),
              "Q/key_cache/value_cache must be on HIP device");
  TORCH_CHECK(
      block_table.is_cuda() && cu_query_lens.is_cuda() && seq_lens.is_cuda(),
      "block_table/cu_query_lens/seq_lens must be on HIP device");
  TORCH_CHECK(Q.scalar_type() == torch::kHalf, "Q must be fp16");
  TORCH_CHECK(key_cache.scalar_type() == torch::kHalf,
              "key_cache must be fp16");
  TORCH_CHECK(value_cache.scalar_type() == torch::kHalf,
              "value_cache must be fp16");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32,
              "block_table must be int32");
  TORCH_CHECK(cu_query_lens.scalar_type() == torch::kInt32,
              "cu_query_lens must be int32");
  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32,
              "seq_lens must be int32");
  TORCH_CHECK(Q.dim() == 3, "Q must be [num_tokens, H_q, D]");
  TORCH_CHECK(key_cache.dim() == 5, "key_cache must be 5D");
  TORCH_CHECK(value_cache.dim() == 5, "value_cache must be 5D");
  TORCH_CHECK(Q.size(2) == 128 || Q.size(2) == 256, "D must be 128 or 256");
  TORCH_CHECK(key_cache.size(4) == value_cache.size(4), "x packing must match");
  TORCH_CHECK(key_cache.size(2) * key_cache.size(4) == (int64_t)Q.size(2),
              "D/x * x must equal D");
  TORCH_CHECK(block_table.dim() == 2,
              "block_table must be [num_seqs, max_blocks]");
  fa_check_io(Q, out);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int D = (int)Q.size(2);
  const int H_kv = key_cache.size(1);
  const int max_blocks = block_table.size(0) > 1 ? (int)block_table.stride(0)
                                                 : (int)block_table.size(1);
  const int x_dim = key_cache.size(4);
  const int num_seqs = seq_lens.size(0);
  TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
  const int kv_group_num = H_q / H_kv;
  TORCH_CHECK(num_tokens > 0, "num_tokens must be > 0");
  TORCH_CHECK(num_seqs > 0, "num_seqs must be > 0");
  TORCH_CHECK(cu_query_lens.size(0) >= (int64_t)num_seqs + 1,
              "cu_query_lens must be at least [num_seqs+1]");

  // Grid: (max_q_blocks_per_seq, H_q, num_seqs). max_q_blocks_per_seq must
  // be large enough for the longest sequence's query blocks. We compute it
  // from the maximum per-sequence query length derived from cu_query_lens
  // and seq_lens (the max is stored implicitly in cu_query_lens[num_seqs]).
  // For simplicity we use ceil(num_tokens / BR_PREFILL) which is an upper
  // bound — some CTAs will early-exit when q_block >= seq_query_len.
  const int max_q_blocks = (num_tokens + BR_PREFILL - 1) / BR_PREFILL;

  if (D == 128) {
    constexpr int HEAD_DIM = 128;
    constexpr int THREADS = 128;
    dim3 grid(max_q_blocks, H_q, num_seqs);
    dim3 block(THREADS);
    size_t smem =
        BR_PREFILL * HEAD_DIM * sizeof(half) +
        BC * HEAD_DIM * sizeof(half) * 2 + BC * BR_PREFILL * sizeof(float) +
        BR_PREFILL * sizeof(float) * 3 + BR_PREFILL * HEAD_DIM * sizeof(float) +
        (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(
        reinterpret_cast<const void*>(fa_prefill_paged_varlen_kernel_128),
        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_prefill_paged_varlen_kernel_128<<<grid, block, smem, stream.stream()>>>(
        (const half*)Q.data_ptr(), (const half*)key_cache.data_ptr(),
        (const half*)value_cache.data_ptr(), (const int*)block_table.data_ptr(),
        (const int*)cu_query_lens.data_ptr(), (const int*)seq_lens.data_ptr(),
        (int)key_cache.stride(0), (int)key_cache.stride(1),
        (int)key_cache.stride(2), (int)key_cache.stride(3),
        (int)key_cache.stride(4), (int)value_cache.stride(0),
        (int)value_cache.stride(1), (int)value_cache.stride(2),
        (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
        (int)block_size, x_dim, num_seqs, (half*)out.data_ptr(), H_q, H_kv,
        kv_group_num, scale, (int)causal, (int)sliding_window);
  } else {
    constexpr int HEAD_DIM = 256;
    constexpr int THREADS = 256;
    constexpr int BC_LOC = BC_256;
    dim3 grid(max_q_blocks, H_q, num_seqs);
    dim3 block(THREADS);
    size_t smem = BR_PREFILL * HEAD_DIM * sizeof(half) +
                  BC_LOC * (HEAD_DIM + 8) * sizeof(half) * 2 +
                  BC_LOC * BR_PREFILL * sizeof(float) +
                  BR_PREFILL * sizeof(float) * 3 +
                  BR_PREFILL * HEAD_DIM * sizeof(float) +
                  (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(
        reinterpret_cast<const void*>(fa_prefill_paged_varlen_kernel_256),
        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_prefill_paged_varlen_kernel_256<<<grid, block, smem, stream.stream()>>>(
        (const half*)Q.data_ptr(), (const half*)key_cache.data_ptr(),
        (const half*)value_cache.data_ptr(), (const int*)block_table.data_ptr(),
        (const int*)cu_query_lens.data_ptr(), (const int*)seq_lens.data_ptr(),
        (int)key_cache.stride(0), (int)key_cache.stride(1),
        (int)key_cache.stride(2), (int)key_cache.stride(3),
        (int)key_cache.stride(4), (int)value_cache.stride(0),
        (int)value_cache.stride(1), (int)value_cache.stride(2),
        (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
        (int)block_size, x_dim, num_seqs, (half*)out.data_ptr(), H_q, H_kv,
        kv_group_num, scale, (int)causal, (int)sliding_window);
  }
  hipError_t err = hipGetLastError();
  TORCH_CHECK(
      err == hipSuccess,
      "fa_rdna2 paged prefill varlen launch failed: ", hipGetErrorString(err));
}

// Sub-4096 optimized varlen prefill host wrapper (HEAD_DIM=128 only).
// Uses BR_PREFILL=32, THREADS_PREFILL=256 for better grid utilization
// at short sequence lengths. Only valid for D=128; for D=256 the caller
// should use fa_rdna2_prefill_paged_varlen with the >=4096 path.
void fa_rdna2_prefill_paged_varlen_short(
    torch::Tensor Q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor block_table, torch::Tensor cu_query_lens,
    torch::Tensor seq_lens, int64_t block_size, int64_t causal,
    int64_t sliding_window, double scale, torch::Tensor out) {
  TORCH_CHECK(Q.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda(),
              "Q/key_cache/value_cache must be on HIP device");
  TORCH_CHECK(
      block_table.is_cuda() && cu_query_lens.is_cuda() && seq_lens.is_cuda(),
      "block_table/cu_query_lens/seq_lens must be on HIP device");
  TORCH_CHECK(Q.scalar_type() == torch::kHalf, "Q must be fp16");
  TORCH_CHECK(key_cache.scalar_type() == torch::kHalf,
              "key_cache must be fp16");
  TORCH_CHECK(value_cache.scalar_type() == torch::kHalf,
              "value_cache must be fp16");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32,
              "block_table must be int32");
  TORCH_CHECK(cu_query_lens.scalar_type() == torch::kInt32,
              "cu_query_lens must be int32");
  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32,
              "seq_lens must be int32");
  TORCH_CHECK(Q.dim() == 3, "Q must be [num_tokens, H_q, D]");
  TORCH_CHECK(key_cache.dim() == 5, "key_cache must be 5D");
  TORCH_CHECK(value_cache.dim() == 5, "value_cache must be 5D");
  TORCH_CHECK(Q.size(2) == 128, "D must be 128 for short variant");
  fa_check_io(Q, out);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int H_kv = key_cache.size(1);
  const int max_blocks = block_table.size(0) > 1 ? (int)block_table.stride(0)
                                                 : (int)block_table.size(1);
  const int x_dim = key_cache.size(4);
  const int num_seqs = seq_lens.size(0);
  TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
  const int kv_group_num = H_q / H_kv;
  TORCH_CHECK(num_tokens > 0, "num_tokens must be > 0");
  TORCH_CHECK(num_seqs > 0, "num_seqs must be > 0");
  TORCH_CHECK(cu_query_lens.size(0) >= (int64_t)num_seqs + 1,
              "cu_query_lens must be at least [num_seqs+1]");

  constexpr int BR_PREFILL = 32;
  constexpr int HEAD_DIM = 128;
  constexpr int BC = 32;
  constexpr int THREADS = 256;

  const int max_q_blocks = (num_tokens + BR_PREFILL - 1) / BR_PREFILL;
  dim3 grid(max_q_blocks, H_q, num_seqs);
  dim3 block(THREADS);
  size_t smem =
      BR_PREFILL * HEAD_DIM * sizeof(half) + BC * HEAD_DIM * sizeof(half) * 2 +
      BC * BR_PREFILL * sizeof(float) + BR_PREFILL * sizeof(float) * 3 +
      BR_PREFILL * HEAD_DIM * sizeof(float) +
      (THREADS / 32 + 1) * sizeof(float);
  hipFuncSetAttribute(
      reinterpret_cast<const void*>(fa_prefill_paged_varlen_kernel_128_short),
      hipFuncAttributeMaxDynamicSharedMemorySize, smem);
  fa_prefill_paged_varlen_kernel_128_short<<<grid, block, smem,
                                             stream.stream()>>>(
      (const half*)Q.data_ptr(), (const half*)key_cache.data_ptr(),
      (const half*)value_cache.data_ptr(), (const int*)block_table.data_ptr(),
      (const int*)cu_query_lens.data_ptr(), (const int*)seq_lens.data_ptr(),
      (int)key_cache.stride(0), (int)key_cache.stride(1),
      (int)key_cache.stride(2), (int)key_cache.stride(3),
      (int)key_cache.stride(4), (int)value_cache.stride(0),
      (int)value_cache.stride(1), (int)value_cache.stride(2),
      (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
      (int)block_size, x_dim, num_seqs, (half*)out.data_ptr(), H_q, H_kv,
      kv_group_num, scale, (int)causal, (int)sliding_window);

  hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess,
              "fa_rdna2 paged prefill varlen short launch failed: ",
              hipGetErrorString(err));
}

// Split-K paged prefill varlen host wrapper.
// Partitions the KV sequence across kv_splits CTAs, each producing
// partial O/M/L. A reduction kernel combines them into the final O.
void fa_rdna2_prefill_paged_varlen_splitk(
    torch::Tensor Q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor block_table, torch::Tensor cu_query_lens,
    torch::Tensor seq_lens, int64_t block_size, int64_t causal,
    int64_t kv_splits, int64_t sliding_window, double scale,
    torch::Tensor out) {
  TORCH_CHECK(Q.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda(),
              "Q/key_cache/value_cache must be on HIP device");
  TORCH_CHECK(
      block_table.is_cuda() && cu_query_lens.is_cuda() && seq_lens.is_cuda(),
      "block_table/cu_query_lens/seq_lens must be on HIP device");
  TORCH_CHECK(Q.scalar_type() == torch::kHalf, "Q must be fp16");
  TORCH_CHECK(key_cache.scalar_type() == torch::kHalf,
              "key_cache must be fp16");
  TORCH_CHECK(value_cache.scalar_type() == torch::kHalf,
              "value_cache must be fp16");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32,
              "block_table must be int32");
  TORCH_CHECK(cu_query_lens.scalar_type() == torch::kInt32,
              "cu_query_lens must be int32");
  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32,
              "seq_lens must be int32");
  TORCH_CHECK(Q.dim() == 3, "Q must be [num_tokens, H_q, D]");
  TORCH_CHECK(key_cache.dim() == 5, "key_cache must be 5D");
  TORCH_CHECK(value_cache.dim() == 5, "value_cache must be 5D");
  TORCH_CHECK(Q.size(2) == 128 || Q.size(2) == 256, "D must be 128 or 256");
  TORCH_CHECK(key_cache.size(4) == value_cache.size(4), "x packing must match");
  TORCH_CHECK(key_cache.size(2) * key_cache.size(4) == (int64_t)Q.size(2),
              "D/x * x must equal D");
  TORCH_CHECK(block_table.dim() == 2,
              "block_table must be [num_seqs, max_blocks]");
  TORCH_CHECK(kv_splits >= 1 && kv_splits <= MAX_SPLITS,
              "kv_splits must be in [1, 16]");
  fa_check_io(Q, out);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int D = (int)Q.size(2);
  const int H_kv = key_cache.size(1);
  const int max_blocks = block_table.size(0) > 1 ? (int)block_table.stride(0)
                                                 : (int)block_table.size(1);
  const int x_dim = key_cache.size(4);
  const int num_seqs = seq_lens.size(0);
  TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
  const int kv_group_num = H_q / H_kv;
  TORCH_CHECK(num_tokens > 0, "num_tokens must be > 0");
  TORCH_CHECK(num_seqs > 0, "num_seqs must be > 0");
  TORCH_CHECK(cu_query_lens.size(0) >= (int64_t)num_seqs + 1,
              "cu_query_lens must be at least [num_seqs+1]");

  auto float_opts =
      torch::TensorOptions().dtype(torch::kFloat32).device(Q.device());
  // Partial layout: [N, H_q, kv_splits, D] — each query token owns one
  // slot per (head, kv_split). The splitk kernel indexes
  //   ((token_idx * H_q + h_q) * kv_splits + split) * D + t
  // which matches this layout. (The earlier [N, H_q, BR_PREFILL, kv_splits,
  // D] shape allocated BR_PREFILL extra rows per token, wasting
  // BR_PREFILL x memory and OOM-ing at 16k prefill with cudagraphs.)
  auto O_partial = rdna2_persist_empty(
      g_pref_Op, {num_tokens, H_q, (int)kv_splits, D}, float_opts);
  auto M_partial = rdna2_persist_empty(
      g_pref_Mp, {num_tokens, H_q, (int)kv_splits}, float_opts);
  auto L_partial = rdna2_persist_empty(
      g_pref_Lp, {num_tokens, H_q, (int)kv_splits}, float_opts);

  const int max_q_blocks = (num_tokens + BR_PREFILL - 1) / BR_PREFILL;

  if (D == 128) {
    constexpr int HEAD_DIM = 128;
    constexpr int THREADS = 128;
    dim3 grid(max_q_blocks, H_q, num_seqs * (int)kv_splits);
    dim3 block(THREADS);
    size_t smem =
        BR_PREFILL * HEAD_DIM * sizeof(half) +
        BC * HEAD_DIM * sizeof(half) * 2 + BC * BR_PREFILL * sizeof(float) +
        BR_PREFILL * sizeof(float) * 3 + BR_PREFILL * HEAD_DIM * sizeof(float) +
        (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(reinterpret_cast<const void*>(
                            fa_prefill_paged_varlen_splitk_kernel_128),
                        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_prefill_paged_varlen_splitk_kernel_128<<<grid, block, smem,
                                                stream.stream()>>>(
        (const half*)Q.data_ptr(), (const half*)key_cache.data_ptr(),
        (const half*)value_cache.data_ptr(), (const int*)block_table.data_ptr(),
        (const int*)cu_query_lens.data_ptr(), (const int*)seq_lens.data_ptr(),
        (int)key_cache.stride(0), (int)key_cache.stride(1),
        (int)key_cache.stride(2), (int)key_cache.stride(3),
        (int)key_cache.stride(4), (int)value_cache.stride(0),
        (int)value_cache.stride(1), (int)value_cache.stride(2),
        (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
        (int)block_size, x_dim, num_seqs, (int)kv_splits,
        (float*)O_partial.data_ptr(), (float*)M_partial.data_ptr(),
        (float*)L_partial.data_ptr(), H_q, H_kv, kv_group_num, scale,
        (int)causal, (int)sliding_window);
    // Reduction: one CTA per (q_block, h_q), 128 threads; loops over BR_PREFILL
    // rows.
    dim3 reduce_grid(max_q_blocks, H_q, 1);
    dim3 reduce_block(HEAD_DIM);
    fa_prefill_paged_varlen_splitk_reduce_kernel_128<<<
        reduce_grid, reduce_block, 0, stream.stream()>>>(
        (const float*)O_partial.data_ptr(), (const float*)M_partial.data_ptr(),
        (const float*)L_partial.data_ptr(), (half*)out.data_ptr(), max_q_blocks,
        H_q, (int)kv_splits, H_q * HEAD_DIM, HEAD_DIM, num_tokens);
  } else {
    constexpr int HEAD_DIM = 256;
    constexpr int THREADS = 256;
    constexpr int BC_LOC = BC_256;
    dim3 grid(max_q_blocks, H_q, num_seqs * (int)kv_splits);
    dim3 block(THREADS);
    size_t smem = BR_PREFILL * HEAD_DIM * sizeof(half) +
                  BC_LOC * (HEAD_DIM + 8) * sizeof(half) * 2 +
                  BC_LOC * BR_PREFILL * sizeof(float) +
                  BR_PREFILL * sizeof(float) * 3 +
                  BR_PREFILL * HEAD_DIM * sizeof(float) +
                  (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(reinterpret_cast<const void*>(
                            fa_prefill_paged_varlen_splitk_kernel_256),
                        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_prefill_paged_varlen_splitk_kernel_256<<<grid, block, smem,
                                                stream.stream()>>>(
        (const half*)Q.data_ptr(), (const half*)key_cache.data_ptr(),
        (const half*)value_cache.data_ptr(), (const int*)block_table.data_ptr(),
        (const int*)cu_query_lens.data_ptr(), (const int*)seq_lens.data_ptr(),
        (int)key_cache.stride(0), (int)key_cache.stride(1),
        (int)key_cache.stride(2), (int)key_cache.stride(3),
        (int)key_cache.stride(4), (int)value_cache.stride(0),
        (int)value_cache.stride(1), (int)value_cache.stride(2),
        (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
        (int)block_size, x_dim, num_seqs, (int)kv_splits,
        (float*)O_partial.data_ptr(), (float*)M_partial.data_ptr(),
        (float*)L_partial.data_ptr(), H_q, H_kv, kv_group_num, scale,
        (int)causal, (int)sliding_window);
    dim3 reduce_grid(max_q_blocks, H_q, 1);
    dim3 reduce_block(HEAD_DIM);
    fa_prefill_paged_varlen_splitk_reduce_kernel_256<<<
        reduce_grid, reduce_block, 0, stream.stream()>>>(
        (const float*)O_partial.data_ptr(), (const float*)M_partial.data_ptr(),
        (const float*)L_partial.data_ptr(), (half*)out.data_ptr(), max_q_blocks,
        H_q, (int)kv_splits, H_q * HEAD_DIM, HEAD_DIM, num_tokens);
  }
  hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess,
              "fa_rdna2 paged prefill varlen splitk launch failed: ",
              hipGetErrorString(err));
}

// =====================================================================
// PAGED PREFILL HOST WRAPPER (INT8 PER-TOKEN-HEAD KV CACHE)
// =====================================================================
//
// Reads K/V from an int8 KV cache (K and V both [num_blocks, H_kv, D/x,
// block_size, x]), dequantizes inline using fp32 per-(position, head)
// scales, and runs the v3 wiki "live contract" pattern in the inner QK loop.
// k_scale/v_scale are [max_seq_len, H_kv] fp32: the kernels read KV position
// p of every sequence at row p. Q.K^T is scaled by 1/sqrt(D). Only tests call
// it: RDNA_ATTN rejects quantized KV caches (_can_run_fa_rdna2).
//
torch::Tensor fa_rdna2_prefill_paged_varlen_int8(
    torch::Tensor Q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor block_table, torch::Tensor cu_query_lens,
    torch::Tensor seq_lens, int64_t block_size, int64_t causal,
    int64_t sliding_window, int64_t kv_splits, torch::Tensor k_scale,
    torch::Tensor v_scale) {
  TORCH_CHECK(Q.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda(),
              "Q/key_cache/value_cache must be on HIP device");
  TORCH_CHECK(
      block_table.is_cuda() && cu_query_lens.is_cuda() && seq_lens.is_cuda(),
      "block_table/cu_query_lens/seq_lens must be on HIP device");
  TORCH_CHECK(k_scale.is_cuda() && v_scale.is_cuda(),
              "k_scale/v_scale must be on HIP device");
  TORCH_CHECK(Q.scalar_type() == torch::kHalf, "Q must be fp16");
  TORCH_CHECK(key_cache.scalar_type() == torch::kInt8,
              "int8 key_cache must be int8");
  TORCH_CHECK(value_cache.scalar_type() == torch::kInt8,
              "int8 value_cache must be int8");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32,
              "block_table must be int32");
  TORCH_CHECK(cu_query_lens.scalar_type() == torch::kInt32,
              "cu_query_lens must be int32");
  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32,
              "seq_lens must be int32");
  TORCH_CHECK(k_scale.scalar_type() == torch::kFloat32 &&
                  v_scale.scalar_type() == torch::kFloat32,
              "k_scale/v_scale must be float32");
  TORCH_CHECK(Q.dim() == 3, "Q must be [num_tokens, H_q, D]");
  TORCH_CHECK(key_cache.dim() == 5, "key_cache must be 5D");
  TORCH_CHECK(value_cache.dim() == 5, "value_cache must be 5D");
  TORCH_CHECK(Q.size(2) == 128 || Q.size(2) == 256, "D must be 128 or 256");
  TORCH_CHECK(key_cache.size(4) == value_cache.size(4), "x packing must match");
  TORCH_CHECK(key_cache.size(2) * key_cache.size(4) == (int64_t)Q.size(2),
              "D/x * x must equal D");
  TORCH_CHECK(block_table.dim() == 2,
              "block_table must be [num_seqs, max_blocks]");
  TORCH_CHECK(kv_splits >= 1 && kv_splits <= MAX_SPLITS,
              "kv_splits must be in [1, 16]");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(Q));
  auto stream = at::cuda::getCurrentCUDAStream();

  const int num_tokens = Q.size(0);
  const int H_q = Q.size(1);
  const int D = (int)Q.size(2);
  const int H_kv = key_cache.size(1);
  const int max_blocks = block_table.size(0) > 1 ? (int)block_table.stride(0)
                                                 : (int)block_table.size(1);
  const int x_dim = key_cache.size(4);
  const int num_seqs = seq_lens.size(0);
  TORCH_CHECK(H_q % H_kv == 0, "H_q must be divisible by H_kv");
  const int kv_group_num = H_q / H_kv;
  const float scale = 1.0f / sqrtf((float)D);
  TORCH_CHECK(num_tokens > 0, "num_tokens must be > 0");
  TORCH_CHECK(num_seqs > 0, "num_seqs must be > 0");
  TORCH_CHECK(cu_query_lens.size(0) >= (int64_t)num_seqs + 1,
              "cu_query_lens must be at least [num_seqs+1]");

  auto half_opts =
      torch::TensorOptions().dtype(torch::kHalf).device(Q.device());
  auto float_opts =
      torch::TensorOptions().dtype(torch::kFloat32).device(Q.device());
  // Fresh output tensor for INT8 split-K prefill.
  auto O = torch::zeros({num_tokens, H_q, D}, half_opts);
  // Partial layout [N, H_q, kv_splits, D] (M/L without D), as for the fp16
  // split-K wrapper: the int8 split-K kernels and the shared reduce kernels
  // index slot (token * H_q + h_q) * kv_splits + split. Own persist slots,
  // so an int8 call never regrows or overwrites the fp16 split-K partials.
  auto O_partial = rdna2_persist_zeros(
      g_pref_i8_Op, {num_tokens, H_q, (int)kv_splits, D}, float_opts);
  auto M_partial = rdna2_persist_zeros(
      g_pref_i8_Mp, {num_tokens, H_q, (int)kv_splits}, float_opts);
  auto L_partial = rdna2_persist_zeros(
      g_pref_i8_Lp, {num_tokens, H_q, (int)kv_splits}, float_opts);

  const int max_q_blocks = (num_tokens + BR_PREFILL - 1) / BR_PREFILL;

  if (D == 128) {
    constexpr int HEAD_DIM = 128;
    constexpr int THREADS = 128;
    constexpr int BC_LOC = 64;
    constexpr int BR_PREFILL_LOC = BR_PREFILL;
    dim3 grid(max_q_blocks, H_q, num_seqs * (int)kv_splits);
    dim3 block(THREADS);
    size_t smem = BR_PREFILL_LOC * HEAD_DIM * sizeof(half) +
                  BC_LOC * HEAD_DIM * sizeof(int8_t) * 2 +
                  BC_LOC * BR_PREFILL_LOC * sizeof(float) +
                  BR_PREFILL_LOC * sizeof(float) * 3 +
                  BR_PREFILL_LOC * HEAD_DIM * sizeof(float) +
                  BC_LOC * sizeof(float) * 2 +
                  (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(reinterpret_cast<const void*>(
                            fa_prefill_paged_varlen_splitk_kernel_int8_128),
                        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_prefill_paged_varlen_splitk_kernel_int8_128<<<grid, block, smem,
                                                     stream.stream()>>>(
        (const half*)Q.data_ptr(), (const int8_t*)key_cache.data_ptr(),
        (const int8_t*)value_cache.data_ptr(),
        (const int*)block_table.data_ptr(),
        (const int*)cu_query_lens.data_ptr(), (const int*)seq_lens.data_ptr(),
        (int)key_cache.stride(0), (int)key_cache.stride(1),
        (int)key_cache.stride(2), (int)key_cache.stride(3),
        (int)key_cache.stride(4), (int)value_cache.stride(0),
        (int)value_cache.stride(1), (int)value_cache.stride(2),
        (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
        (int)block_size, x_dim, num_seqs, (int)kv_splits,
        (float*)O_partial.data_ptr(), (float*)M_partial.data_ptr(),
        (float*)L_partial.data_ptr(), H_q, H_kv, kv_group_num, scale,
        (int)causal, (int)sliding_window, (const float*)k_scale.data_ptr(),
        (const float*)v_scale.data_ptr());
    dim3 reduce_grid(max_q_blocks, H_q, 1);
    dim3 reduce_block(HEAD_DIM);
    fa_prefill_paged_varlen_splitk_reduce_kernel_128<<<
        reduce_grid, reduce_block, 0, stream.stream()>>>(
        (const float*)O_partial.data_ptr(), (const float*)M_partial.data_ptr(),
        (const float*)L_partial.data_ptr(), (half*)O.data_ptr(), max_q_blocks,
        H_q, (int)kv_splits, H_q * HEAD_DIM, HEAD_DIM, num_tokens);
  } else {
    constexpr int HEAD_DIM = 256;
    constexpr int THREADS = 256;
    constexpr int BC_LOC = 32;
    constexpr int BR_PREFILL_LOC = BR_PREFILL;
    dim3 grid(max_q_blocks, H_q, num_seqs * (int)kv_splits);
    dim3 block(THREADS);
    size_t smem = BR_PREFILL_LOC * HEAD_DIM * sizeof(half) +
                  BC_LOC * HEAD_DIM * sizeof(int8_t) * 2 +
                  BC_LOC * BR_PREFILL_LOC * sizeof(float) +
                  BR_PREFILL_LOC * sizeof(float) * 3 +
                  BR_PREFILL_LOC * HEAD_DIM * sizeof(float) +
                  BC_LOC * sizeof(float) * 2 +
                  (THREADS / 32 + 1) * sizeof(float);
    hipFuncSetAttribute(reinterpret_cast<const void*>(
                            fa_prefill_paged_varlen_splitk_kernel_int8_256),
                        hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fa_prefill_paged_varlen_splitk_kernel_int8_256<<<grid, block, smem,
                                                     stream.stream()>>>(
        (const half*)Q.data_ptr(), (const int8_t*)key_cache.data_ptr(),
        (const int8_t*)value_cache.data_ptr(),
        (const int*)block_table.data_ptr(),
        (const int*)cu_query_lens.data_ptr(), (const int*)seq_lens.data_ptr(),
        (int)key_cache.stride(0), (int)key_cache.stride(1),
        (int)key_cache.stride(2), (int)key_cache.stride(3),
        (int)key_cache.stride(4), (int)value_cache.stride(0),
        (int)value_cache.stride(1), (int)value_cache.stride(2),
        (int)value_cache.stride(3), (int)value_cache.stride(4), max_blocks,
        (int)block_size, x_dim, num_seqs, (int)kv_splits,
        (float*)O_partial.data_ptr(), (float*)M_partial.data_ptr(),
        (float*)L_partial.data_ptr(), H_q, H_kv, kv_group_num, scale,
        (int)causal, (int)sliding_window, (const float*)k_scale.data_ptr(),
        (const float*)v_scale.data_ptr());
    dim3 reduce_grid(max_q_blocks, H_q, 1);
    dim3 reduce_block(HEAD_DIM);
    fa_prefill_paged_varlen_splitk_reduce_kernel_256<<<
        reduce_grid, reduce_block, 0, stream.stream()>>>(
        (const float*)O_partial.data_ptr(), (const float*)M_partial.data_ptr(),
        (const float*)L_partial.data_ptr(), (half*)O.data_ptr(), max_q_blocks,
        H_q, (int)kv_splits, H_q * HEAD_DIM, HEAD_DIM, num_tokens);
  }
  hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess,
              "fa_rdna2 paged prefill varlen int8 launch failed: ",
              hipGetErrorString(err));
  return O;
}

// Host wrapper: quantizes fp16 K/V to int8 with per-(token, head) scales
// and writes them into the interleaved kv_cache (D bytes data + 4 bytes
// scale per slot, per the kv-int8.md wiki contract).
//
// Inputs:
//   key            : [num_tokens, H_kv, D] fp16
//   value          : [num_tokens, H_kv, D] fp16
//   kv_cache       : [2, num_blocks, H_kv, D + 4, block_size] int8
//                    (in-place write — K cache at slice 0, V at slice 1)
//   slot_mapping   : [num_tokens] int32 — global slot per token (-1 = skip)
//
void reshape_and_cache_int8_rdna2(torch::Tensor key, torch::Tensor value,
                                  torch::Tensor kv_cache,
                                  torch::Tensor slot_mapping) {
  TORCH_CHECK(key.is_cuda() && value.is_cuda() && kv_cache.is_cuda() &&
                  slot_mapping.is_cuda(),
              "key/value/kv_cache/slot_mapping must be on HIP device");
  TORCH_CHECK(
      key.scalar_type() == torch::kHalf && value.scalar_type() == torch::kHalf,
      "key/value must be fp16");
  TORCH_CHECK(kv_cache.scalar_type() == torch::kInt8, "kv_cache must be int8");
  TORCH_CHECK(slot_mapping.scalar_type() == torch::kInt32,
              "slot_mapping must be int32");
  TORCH_CHECK(key.dim() == 3 && value.dim() == 3,
              "key/value must be [num_tokens, H_kv, D]");
  TORCH_CHECK(kv_cache.dim() == 5 && kv_cache.size(0) == 2,
              "kv_cache must be [2, num_blocks, H_kv, D + 4, block_size]");
  TORCH_CHECK(slot_mapping.dim() == 1, "slot_mapping must be [num_tokens]");

  const int num_tokens = (int)key.size(0);
  const int H_kv = (int)key.size(1);
  const int D = (int)key.size(2);
  TORCH_CHECK(value.size(0) == num_tokens && value.size(1) == H_kv &&
                  value.size(2) == D,
              "key/value shape mismatch");
  TORCH_CHECK(kv_cache.size(2) == H_kv, "H_kv mismatch");
  TORCH_CHECK(kv_cache.size(3) == D + 4,
              "kv_cache D dim must be D + 4 (interleaved scale bytes)");
  TORCH_CHECK(kv_cache.size(1) > 0, "num_blocks must be > 0");
  TORCH_CHECK(
      D == 128 || D == 256,
      "reshape_and_cache_int8_rdna2: only HEAD_DIM=128 or 256 supported");

  const int block_size = (int)kv_cache.size(4);
  TORCH_CHECK(block_size % 4 == 0,
              "block_size must be a multiple of 4 (4-byte scale alignment)");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(key));
  auto stream = at::cuda::getCurrentCUDAStream();

  int8_t* k_cache_ptr = (int8_t*)kv_cache.data_ptr();  // slice 0 base
  // Slice 1 base = base + 1 * stride(0). The slice 0/1 separation is the
  // outermost kv dim; stride(0) is num_blocks * H_kv * (D+4) * block_size.
  int8_t* v_cache_ptr = k_cache_ptr + kv_cache.stride(0);

  dim3 grid(num_tokens, H_kv);
  if (D == 128) {
    reshape_and_cache_int8_rdna2_kernel<128><<<grid, 128, 0, stream.stream()>>>(
        (const half*)key.data_ptr(), (const half*)value.data_ptr(), k_cache_ptr,
        v_cache_ptr, (const int*)slot_mapping.data_ptr(), num_tokens, H_kv,
        block_size);
  } else {
    reshape_and_cache_int8_rdna2_kernel<256><<<grid, 256, 0, stream.stream()>>>(
        (const half*)key.data_ptr(), (const half*)value.data_ptr(), k_cache_ptr,
        v_cache_ptr, (const int*)slot_mapping.data_ptr(), num_tokens, H_kv,
        block_size);
  }
  hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess, "reshape_and_cache_int8_rdna2 launch failed: ",
              hipGetErrorString(err));
}

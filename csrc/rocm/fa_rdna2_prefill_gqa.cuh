// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Shared 2D register-tiled Wave32 FlashAttention-2 GQA prefill kernel
// parameterized on a compile-time KVStorageTraits policy. Included by both
// fa_rdna2_prefill.cu (FP16/BF16) and fa_rdna2_int4.cu (INT4 + RHT) so each
// backend compiles cleanly in parallel with dead-code elimination of unused KV
// formats and layouts.

#ifndef _FA_RDNA2_PREFILL_GQA_CUH
#define _FA_RDNA2_PREFILL_GQA_CUH

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>
#include <utility>

#include "fa_rdna2_common.cuh"
#include "fa_rdna2_kv_traits.cuh"

template <int HEAD_DIM, int HEADS_PER_CTA, int BR_STEP, typename Traits>
__global__ __launch_bounds__(256, 1) void fa_prefill_paged_varlen_gqa_kernel(
    const typename Traits::IoT* __restrict__ Q,
    const typename Traits::ElemT* __restrict__ key_cache,
    const typename Traits::ElemT* __restrict__ value_cache,
    const int* __restrict__ block_table, const int* __restrict__ cu_query_lens,
    const int* __restrict__ seq_lens, const int max_blocks, const int num_seqs,
    typename Traits::IoT* __restrict__ O, const int H_q, const int H_kv,
    const int kv_group_num, const float scale, const int causal,
    const int sliding_window, const typename Traits::Params kv_params) {
  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256,
                "fa_prefill_paged_varlen_gqa_kernel requires D=128 or D=256");
  using IoT = typename Traits::IoT;
  constexpr int BR = BR_STEP;
  constexpr int BC_GQA = 32;
  constexpr int HEADS = HEADS_PER_CTA;
  constexpr int ROWS = HEADS * BR;
  constexpr int THREADS = 256;
  constexpr int RGS = THREADS / 16;   // 16 row-groups
  constexpr int RPT = ROWS / RGS;     // 4 (D=128) or 2 (D=256)
  constexpr int RDS = HEAD_DIM / 16;  // 8 (D=128) or 16 (D=256)
  constexpr int DSK = HEAD_DIM + 8;   // 136 or 264 (bank-conflict-free LDS)
  constexpr int NQ8 = HEAD_DIM / 8;   // 16 or 32
  constexpr int NKR = BC_GQA / RGS;   // 2
  constexpr int NVR = (BC_GQA / 2) / RGS;  // 1
  static_assert(
      ROWS * 16 == THREADS * RPT && (RPT == 2 || RPT == 4),
      "2D register tile expects RPT=2 or 4 rows per 16-lane row-group");
  static_assert(
      BC_GQA == 32 && (BC_GQA % RGS == 0) && ((BC_GQA / 2) % RGS == 0),
      "BC=32 must divide cleanly across row groups");

  const int NUM_GROUPS = kv_group_num / HEADS;
  const int raw_xy = blockIdx.x;
  const int h_kv = blockIdx.y;
  const int seq_idx = blockIdx.z;
  const int t = threadIdx.x;

  if (h_kv >= H_kv || seq_idx >= num_seqs) return;

  const int seq_query_start = cu_query_lens[seq_idx];
  const int seq_query_len = cu_query_lens[seq_idx + 1] - seq_query_start;
  const int seq_q_blocks = (seq_query_len + BR - 1) / BR;
  if (seq_q_blocks <= 0) return;

  // L3/Infinity-Cache swizzle: cluster groups of RAST_Q=4 q_blocks across all
  // NUM_GROUPS heads of the same h_kv so resident CTAs share KV pages in L3.
  constexpr int RAST_Q = 4;
  int q_block_raw;
  int group_idx;
  if (NUM_GROUPS > 1) {
    const int tile_span = RAST_Q * NUM_GROUPS;
    const int chunk = raw_xy / tile_span;
    const int rem = raw_xy % tile_span;
    const int q_base_c = chunk * RAST_Q;
    const int q_rem = min(RAST_Q, max(0, seq_q_blocks - q_base_c));
    if (q_rem <= 0) return;
    group_idx = rem / q_rem;
    q_block_raw = q_base_c + (rem % q_rem);
    if (group_idx >= NUM_GROUPS) return;
  } else {
    group_idx = 0;
    q_block_raw = raw_xy;
    if (q_block_raw >= seq_q_blocks) return;
  }

  // Reverse-causal scheduling: launch longest causal rows first to eliminate
  // wave-tail stragglers at the end of a sequence.
  const int q_block = causal ? (seq_q_blocks - 1 - q_block_raw) : q_block_raw;
  const int q_head_start = h_kv * kv_group_num + group_idx * HEADS;
  const int q_start_in_seq = q_block * BR;
  const int seq_len = seq_lens[seq_idx];
  const int br_size = min(BR, seq_query_len - q_start_in_seq);

  if (seq_len <= 0) {
    for (int i = t; i < HEADS * br_size * HEAD_DIM; i += THREADS) {
      const int qh_i = i / (br_size * HEAD_DIM);
      const int qr = (i / HEAD_DIM) % br_size;
      const int gt = seq_query_start + q_start_in_seq + qr;
      if constexpr (std::is_same_v<IoT, __hip_bfloat16>) {
        O[(static_cast<int64_t>(gt) * H_q + q_head_start + qh_i) * HEAD_DIM +
          i % HEAD_DIM] = __float2bfloat16(0.0f);
      } else {
        O[(static_cast<int64_t>(gt) * H_q + q_head_start + qh_i) * HEAD_DIM +
          i % HEAD_DIM] = __float2half(0.0f);
      }
    }
    return;
  }

  const int q_base_local = (seq_len - seq_query_len) + q_start_in_seq;
  const int* seq_block_table =
      block_table + static_cast<int64_t>(seq_idx) * max_blocks;

  // Dynamic shared memory layout:
  //   D=128: sQ[ROWS*DSK] + sK[2*BC*DSK] + sV_pair[2*(BC/2)*HEAD_DIM] (uint32)
  //   D=256: sQ[ROWS*DSK] + sKV[BC*DSK] (holds K during QK, pair-V during PV)
  extern __shared__ unsigned char smem_raw[];
  half* sQ = reinterpret_cast<half*>(smem_raw);
  half* sKV_base = sQ + ROWS * DSK;

  // Load Q[HEADS, BR, HEAD_DIM] -> sQ[ROWS][DSK] using 16B loads.
  for (int i = t; i < HEADS * BR * NQ8; i += THREADS) {
    const int qh_i = i / (BR * NQ8);
    const int rem = i % (BR * NQ8);
    const int qr = rem / NQ8;
    const int d8 = rem % NQ8;
    half* dst = &sQ[(qh_i * BR + qr) * DSK + d8 * 8];
    if (qr < br_size) {
      const int gt = seq_query_start + q_start_in_seq + qr;
      const IoT* src =
          Q +
          (static_cast<int64_t>(gt) * H_q + q_head_start + qh_i) * HEAD_DIM +
          d8 * 8;
      if constexpr (std::is_same_v<IoT, __hip_bfloat16>) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          dst[j] = __float2half_rn(__bfloat162float(src[j]));
        }
      } else {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
      }
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  if constexpr (Traits::kNeedsQTransform) {
    Traits::template transform_q_shared<ROWS, HEAD_DIM, THREADS, DSK>(
        sQ, t, kv_params);
  }

  const int rg = t >> 4;
  const int kg = t & 15;
  const int row0 = rg * RPT;
  const int o_d0 = kg * RDS;

  const int l_row = t >> 4;
  const int l_d8 = t & 15;
  constexpr int D_CHUNKS_PER_LANE = HEAD_DIM / 128;  // 1 for D=128, 2 for D=256

  float m_run[RPT];
  float l_run[RPT];
  float o_acc[RPT][RDS];
#pragma unroll
  for (int ri = 0; ri < RPT; ++ri) {
    m_run[ri] = -INFINITY;
    l_run[ri] = 0.0f;
#pragma unroll
    for (int d = 0; d < RDS; ++d) {
      o_acc[ri][d] = 0.0f;
    }
  }

  const float scale_log2 = scale * 1.4426950408889634f;

  // Clip KV walk to tiles visible to at least one row of this CTA.
  int kv_lo = 0, kv_hi = seq_len;
  fa_clip_kv_walk(kv_lo, kv_hi, q_base_local, br_size, causal, sliding_window,
                  BC_GQA);
  const int num_tiles =
      (kv_hi > kv_lo) ? ((kv_hi - kv_lo + BC_GQA - 1) / BC_GQA) : 0;

  if (num_tiles == 0) {
#pragma unroll
    for (int ri = 0; ri < RPT; ++ri) {
      const int row = row0 + ri;
      const int o_qh = row / BR;
      const int o_qr = row % BR;
      if (o_qr < br_size) {
        const int gt = seq_query_start + q_start_in_seq + o_qr;
        IoT* o_dst =
            O +
            (static_cast<int64_t>(gt) * H_q + q_head_start + o_qh) * HEAD_DIM +
            o_d0;
#pragma unroll
        for (int j = 0; j < RDS; j += 2) {
          if constexpr (std::is_same_v<IoT, __hip_bfloat16>) {
            o_dst[j] = __float2bfloat16(0.0f);
            o_dst[j + 1] = __float2bfloat16(0.0f);
          } else {
            *reinterpret_cast<half2*>(o_dst + j) =
                __floats2half2_rn(0.0f, 0.0f);
          }
        }
      }
    }
    return;
  }

  auto pack_v_pair = [&](const uint4& va, const uint4& vb, uint4& lo4,
                         uint4& hi4) {
    lo4.x = (va.x & 0xFFFFu) | (vb.x << 16);
    lo4.y = (va.x >> 16) | (vb.x & 0xFFFF0000u);
    lo4.z = (va.y & 0xFFFFu) | (vb.y << 16);
    lo4.w = (va.y >> 16) | (vb.y & 0xFFFF0000u);
    hi4.x = (va.z & 0xFFFFu) | (vb.z << 16);
    hi4.y = (va.z >> 16) | (vb.z & 0xFFFF0000u);
    hi4.z = (va.w & 0xFFFFu) | (vb.w << 16);
    hi4.w = (va.w >> 16) | (vb.w & 0xFFFF0000u);
  };

  auto run_qk_and_softmax = [&](const half* sK_buf, int n, int blk_size,
                                uint32_t pk_out[RPT]) {
    float sacc[RPT][2];
#pragma unroll
    for (int ri = 0; ri < RPT; ++ri) {
      sacc[ri][0] = 0.0f;
      sacc[ri][1] = 0.0f;
    }
    const half* sK_row0 = sK_buf + kg * DSK;
    const half* sK_row1 = sK_buf + (kg + 16) * DSK;
#pragma unroll 2
    for (int d8 = 0; d8 < NQ8; ++d8) {
      const uint4 k0 = *reinterpret_cast<const uint4*>(sK_row0 + d8 * 8);
      const uint4 k1 = *reinterpret_cast<const uint4*>(sK_row1 + d8 * 8);
#pragma unroll
      for (int ri = 0; ri < RPT; ++ri) {
        const uint4 qv =
            *reinterpret_cast<const uint4*>(sQ + (row0 + ri) * DSK + d8 * 8);
        float s0 = sacc[ri][0];
        s0 = fa_dot2(qv.x, k0.x, s0);
        s0 = fa_dot2(qv.y, k0.y, s0);
        s0 = fa_dot2(qv.z, k0.z, s0);
        s0 = fa_dot2(qv.w, k0.w, s0);
        sacc[ri][0] = s0;

        float s1 = sacc[ri][1];
        s1 = fa_dot2(qv.x, k1.x, s1);
        s1 = fa_dot2(qv.y, k1.y, s1);
        s1 = fa_dot2(qv.z, k1.z, s1);
        s1 = fa_dot2(qv.w, k1.w, s1);
        sacc[ri][1] = s1;
      }
    }

    const int k_idx0 = n + kg;
    const int k_idx1 = n + kg + 16;
    const bool interior =
        (blk_size == BC_GQA) && (!causal || (n + BC_GQA - 1 <= q_base_local)) &&
        (sliding_window <= 0 ||
         ((n >= q_base_local + BR - 1 - sliding_window + 1) &&
          (causal || n + BC_GQA - 1 < q_base_local + sliding_window)));

    if (interior) {
#pragma unroll
      for (int ri = 0; ri < RPT; ++ri) {
        const float s0 = sacc[ri][0] * scale_log2;
        const float s1 = sacc[ri][1] * scale_log2;
        float tmax = fmaxf(s0, s1);
        tmax = fmaxf(tmax, fa_row_xor<1>(tmax));
        tmax = fmaxf(tmax, fa_row_xor<2>(tmax));
        tmax = fmaxf(tmax, fa_row_xor<4>(tmax));
        tmax = fmaxf(tmax, fa_row_xor<8>(tmax));
        const float m_new = fmaxf(m_run[ri], tmax);
        const float o_scale =
            (m_run[ri] == -INFINITY) ? 0.0f : exp2f(m_run[ri] - m_new);
        m_run[ri] = m_new;
        const float p0 = exp2f(s0 - m_new);
        const float p1 = exp2f(s1 - m_new);
        l_run[ri] = fmaf(l_run[ri], o_scale, p0 + p1);
#pragma unroll
        for (int d = 0; d < RDS; ++d) {
          o_acc[ri][d] *= o_scale;
        }
        pk_out[ri] = fa_pack_h2(p0, p1);
      }
    } else {
#pragma unroll
      for (int ri = 0; ri < RPT; ++ri) {
        const int row = row0 + ri;
        const int qr = row % BR;
        const bool rv = (qr < br_size);
        const int q_pos = q_base_local + qr;
        const bool vis0 = rv && (kg < blk_size) &&
                          !fa_masked(q_pos, k_idx0, causal, sliding_window);
        const bool vis1 = rv && (kg + 16 < blk_size) &&
                          !fa_masked(q_pos, k_idx1, causal, sliding_window);
        const float s0 = vis0 ? (sacc[ri][0] * scale_log2) : -INFINITY;
        const float s1 = vis1 ? (sacc[ri][1] * scale_log2) : -INFINITY;
        float tmax = fmaxf(s0, s1);
        tmax = fmaxf(tmax, fa_row_xor<1>(tmax));
        tmax = fmaxf(tmax, fa_row_xor<2>(tmax));
        tmax = fmaxf(tmax, fa_row_xor<4>(tmax));
        tmax = fmaxf(tmax, fa_row_xor<8>(tmax));
        float o_scale = 1.0f;
        float p0 = 0.0f;
        float p1 = 0.0f;
        if (tmax > -INFINITY) {
          const float m_new = fmaxf(m_run[ri], tmax);
          o_scale = (m_run[ri] == -INFINITY) ? 0.0f : exp2f(m_run[ri] - m_new);
          m_run[ri] = m_new;
          p0 = (s0 == -INFINITY) ? 0.0f : exp2f(s0 - m_new);
          p1 = (s1 == -INFINITY) ? 0.0f : exp2f(s1 - m_new);
        }
        l_run[ri] = fmaf(l_run[ri], o_scale, p0 + p1);
#pragma unroll
        for (int d = 0; d < RDS; ++d) {
          o_acc[ri][d] *= o_scale;
        }
        pk_out[ri] = fa_pack_h2(p0, p1);
      }
    }
  };

  auto run_pv = [&](const uint32_t* sV_pair, const uint32_t pk[RPT]) {
    auto pv_step = [&](auto mc) {
      constexpr int m = decltype(mc)::value;
      if constexpr (RDS == 8) {
        const uint4 va =
            *reinterpret_cast<const uint4*>(sV_pair + m * HEAD_DIM + kg * 4);
        const uint4 vb = *reinterpret_cast<const uint4*>(
            sV_pair + m * HEAD_DIM + HEAD_DIM / 2 + kg * 4);
#pragma unroll
        for (int ri = 0; ri < RPT; ++ri) {
          const uint32_t pwd = fa_row_share<m>(pk[ri]);
          o_acc[ri][0] = fa_dot2(pwd, va.x, o_acc[ri][0]);
          o_acc[ri][1] = fa_dot2(pwd, va.y, o_acc[ri][1]);
          o_acc[ri][2] = fa_dot2(pwd, va.z, o_acc[ri][2]);
          o_acc[ri][3] = fa_dot2(pwd, va.w, o_acc[ri][3]);
          o_acc[ri][4] = fa_dot2(pwd, vb.x, o_acc[ri][4]);
          o_acc[ri][5] = fa_dot2(pwd, vb.y, o_acc[ri][5]);
          o_acc[ri][6] = fa_dot2(pwd, vb.z, o_acc[ri][6]);
          o_acc[ri][7] = fa_dot2(pwd, vb.w, o_acc[ri][7]);
        }
      } else {
        uint32_t pwd[RPT];
#pragma unroll
        for (int ri = 0; ri < RPT; ++ri) {
          pwd[ri] = fa_row_share<m>(pk[ri]);
        }
        const uint4 va =
            *reinterpret_cast<const uint4*>(sV_pair + m * HEAD_DIM + kg * 4);
        const uint4 vb = *reinterpret_cast<const uint4*>(
            sV_pair + m * HEAD_DIM + 128 + kg * 4);
#pragma unroll
        for (int ri = 0; ri < RPT; ++ri) {
          o_acc[ri][0] = fa_dot2(pwd[ri], va.x, o_acc[ri][0]);
          o_acc[ri][1] = fa_dot2(pwd[ri], va.y, o_acc[ri][1]);
          o_acc[ri][2] = fa_dot2(pwd[ri], va.z, o_acc[ri][2]);
          o_acc[ri][3] = fa_dot2(pwd[ri], va.w, o_acc[ri][3]);
          o_acc[ri][4] = fa_dot2(pwd[ri], vb.x, o_acc[ri][4]);
          o_acc[ri][5] = fa_dot2(pwd[ri], vb.y, o_acc[ri][5]);
          o_acc[ri][6] = fa_dot2(pwd[ri], vb.z, o_acc[ri][6]);
          o_acc[ri][7] = fa_dot2(pwd[ri], vb.w, o_acc[ri][7]);
        }
        const uint4 vc = *reinterpret_cast<const uint4*>(
            sV_pair + m * HEAD_DIM + 64 + kg * 4);
        const uint4 vd = *reinterpret_cast<const uint4*>(
            sV_pair + m * HEAD_DIM + 192 + kg * 4);
#pragma unroll
        for (int ri = 0; ri < RPT; ++ri) {
          o_acc[ri][8] = fa_dot2(pwd[ri], vc.x, o_acc[ri][8]);
          o_acc[ri][9] = fa_dot2(pwd[ri], vc.y, o_acc[ri][9]);
          o_acc[ri][10] = fa_dot2(pwd[ri], vc.z, o_acc[ri][10]);
          o_acc[ri][11] = fa_dot2(pwd[ri], vc.w, o_acc[ri][11]);
          o_acc[ri][12] = fa_dot2(pwd[ri], vd.x, o_acc[ri][12]);
          o_acc[ri][13] = fa_dot2(pwd[ri], vd.y, o_acc[ri][13]);
          o_acc[ri][14] = fa_dot2(pwd[ri], vd.z, o_acc[ri][14]);
          o_acc[ri][15] = fa_dot2(pwd[ri], vd.w, o_acc[ri][15]);
        }
#if defined(__HIPCC__)
        __builtin_amdgcn_sched_barrier(0);
#endif
      }
    };
    [&]<int... M>(std::integer_sequence<int, M...>) {
      (pv_step(std::integral_constant<int, M>{}), ...);
    }(std::make_integer_sequence<int, BC_GQA / 2>{});
  };

  if constexpr (HEAD_DIM == 128) {
    // 2-stage LDS double buffering + intra-CTA Wave32 Ping-Pong (8 waves).
    half* sK_buf[2] = {sKV_base, sKV_base + BC_GQA * DSK};
    uint32_t* sV_buf[2] = {
        reinterpret_cast<uint32_t*>(sK_buf[1] + BC_GQA * DSK),
        reinterpret_cast<uint32_t*>(sK_buf[1] + BC_GQA * DSK) +
            (BC_GQA / 2) * HEAD_DIM};

    uint4 k_stg[NKR];
    uint4 v_stg_a[NVR], v_stg_b[NVR];

    const int vd = t & 127;
    const int vhp = t >> 7;
    const int vcol = ((vd & 7) < 4) ? ((vd >> 3) * 4 + (vd & 3))
                                    : (64 + (vd >> 3) * 4 + ((vd & 7) - 4));

    auto prefetch_k = [&](int tile_idx) {
      const int n = kv_lo + tile_idx * BC_GQA;
      const int blk_size = min(BC_GQA, kv_hi - n);
#pragma unroll
      for (int u = 0; u < NKR; ++u) {
        const int key = l_row + RGS * u;
        if (key < blk_size) {
          int blk, slot;
          Traits::resolve_tile_slots(n + key, seq_block_table, kv_params, blk,
                                     slot);
          k_stg[u] =
              Traits::load_k8(key_cache, h_kv, blk, slot, l_d8, kv_params);
        } else {
          k_stg[u] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    };

    auto prefetch_v = [&](int tile_idx) {
      const int n = kv_lo + tile_idx * BC_GQA;
      const int blk_size = min(BC_GQA, kv_hi - n);
      const int n_end = n + blk_size;
      if constexpr (Traits::kSlotInnermostV) {
        Traits::load_v8_along_slot(value_cache, h_kv, n + vhp * 8, n_end, vd,
                                   seq_block_table, kv_params, v_stg_a[0]);
        Traits::load_v8_along_slot(value_cache, h_kv, n + 16 + vhp * 8, n_end,
                                   vd, seq_block_table, kv_params, v_stg_b[0]);
      } else {
#pragma unroll
        for (int u = 0; u < NVR; ++u) {
          const int mp = l_row + RGS * u;
          if (mp < blk_size) {
            int blk, slot;
            Traits::resolve_tile_slots(n + mp, seq_block_table, kv_params, blk,
                                       slot);
            v_stg_a[u] =
                Traits::load_v8(value_cache, h_kv, blk, slot, l_d8, kv_params);
          } else {
            v_stg_a[u] = make_uint4(0u, 0u, 0u, 0u);
          }
          if (mp + 16 < blk_size) {
            int blk, slot;
            Traits::resolve_tile_slots(n + mp + 16, seq_block_table, kv_params,
                                       blk, slot);
            v_stg_b[u] =
                Traits::load_v8(value_cache, h_kv, blk, slot, l_d8, kv_params);
          } else {
            v_stg_b[u] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    };

    auto store_k_lds = [&](int stage) {
      half* sK_dst = sK_buf[stage];
#pragma unroll
      for (int u = 0; u < NKR; ++u) {
        *reinterpret_cast<uint4*>(sK_dst + (l_row + RGS * u) * DSK + l_d8 * 8) =
            k_stg[u];
      }
    };

    auto store_v_lds = [&](int stage) {
      uint32_t* sV_dst = sV_buf[stage];
      if constexpr (Traits::kSlotInnermostV) {
        const uint32_t* wa = reinterpret_cast<const uint32_t*>(&v_stg_a[0]);
        const uint32_t* wb = reinterpret_cast<const uint32_t*>(&v_stg_b[0]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t p0 = (wa[j] & 0xFFFFu) | ((wb[j] & 0xFFFFu) << 16);
          const uint32_t p1 = (wa[j] >> 16) | (wb[j] & 0xFFFF0000u);
          sV_dst[(vhp * 8 + 2 * j) * HEAD_DIM + vcol] = p0;
          sV_dst[(vhp * 8 + 2 * j + 1) * HEAD_DIM + vcol] = p1;
        }
      } else {
#pragma unroll
        for (int u = 0; u < NVR; ++u) {
          const int mp = l_row + RGS * u;
          uint4 lo4, hi4;
          pack_v_pair(v_stg_a[u], v_stg_b[u], lo4, hi4);
          *reinterpret_cast<uint4*>(sV_dst + mp * HEAD_DIM + l_d8 * 4) = lo4;
          *reinterpret_cast<uint4*>(sV_dst + mp * HEAD_DIM + HEAD_DIM / 2 +
                                    l_d8 * 4) = hi4;
        }
      }
    };

    prefetch_k(0);
    prefetch_v(0);
    store_k_lds(0);
    store_v_lds(0);
    __syncthreads();

    const bool is_wg0 = (t < (THREADS / 2));
    uint32_t pk[RPT];
#pragma unroll
    for (int ri = 0; ri < RPT; ++ri) {
      pk[ri] = 0u;
    }

    for (int tile = 0; tile < num_tiles; ++tile) {
      const int cur = tile & 1;
      const int next = cur ^ 1;
      const int n_cur = kv_lo + tile * BC_GQA;
      const int bs_cur = min(BC_GQA, kv_hi - n_cur);

      if (tile + 1 < num_tiles) {
        prefetch_k(tile + 1);
      }
      if (is_wg0) {
        fa_setprio(1);
        run_qk_and_softmax(sK_buf[cur], n_cur, bs_cur, pk);
        fa_setprio(0);
      } else if (tile > 0) {
        fa_setprio(1);
        run_pv(sV_buf[next], pk);
        fa_setprio(0);
      }
      if (tile + 1 < num_tiles) {
        store_k_lds(next);
      }
      __syncthreads();

      if (tile + 1 < num_tiles) {
        prefetch_v(tile + 1);
      }
      if (is_wg0) {
        fa_setprio(1);
        run_pv(sV_buf[cur], pk);
        fa_setprio(0);
      } else {
        fa_setprio(1);
        run_qk_and_softmax(sK_buf[cur], n_cur, bs_cur, pk);
        fa_setprio(0);
      }
      if (tile + 1 < num_tiles) {
        store_v_lds(next);
      }
      __syncthreads();
    }

    if (!is_wg0) {
      run_pv(sV_buf[(num_tiles - 1) & 1], pk);
    }
  } else {
    // HEAD_DIM == 256: THREADS=256, RGS=16, RPT=2 (32 rows), shared sKV
    // (33.8 KB total LDS). Unified kv_stg[4] keeps K/V staging disjoint.
    half* sK = sKV_base;
    uint32_t* sV_pair = reinterpret_cast<uint32_t*>(sKV_base);

    uint4 kv_stg[4];

    const int vd = t;  // 0..255
    const int vc_hi = vd >> 7;
    const int vd_lo = vd & 127;
    const int vcol =
        vc_hi * 64 + (((vd_lo & 7) < 4)
                          ? ((vd_lo >> 3) * 4 + (vd_lo & 3))
                          : (128 + (vd_lo >> 3) * 4 + ((vd_lo & 7) - 4)));

    auto prefetch_k = [&](int tile_idx) {
      const int n = kv_lo + tile_idx * BC_GQA;
      const int blk_size = min(BC_GQA, kv_hi - n);
#pragma unroll
      for (int u = 0; u < NKR; ++u) {
        const int key = l_row + RGS * u;
        if (key < blk_size) {
          int blk, slot;
          Traits::resolve_tile_slots(n + key, seq_block_table, kv_params, blk,
                                     slot);
#pragma unroll
          for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
            kv_stg[u * 2 + c] = Traits::load_k8(key_cache, h_kv, blk, slot,
                                                l_d8 + c * 16, kv_params);
          }
        } else {
#pragma unroll
          for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
            kv_stg[u * 2 + c] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    };

    auto store_k_lds = [&]() {
#pragma unroll
      for (int u = 0; u < NKR; ++u) {
        const int key = l_row + RGS * u;
#pragma unroll
        for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
          *reinterpret_cast<uint4*>(sK + key * DSK + (l_d8 + c * 16) * 8) =
              kv_stg[u * 2 + c];
        }
      }
    };

    auto prefetch_v = [&](int tile_idx) {
      const int n = kv_lo + tile_idx * BC_GQA;
      const int blk_size = min(BC_GQA, kv_hi - n);
      const int n_end = n + blk_size;
      if constexpr (Traits::kSlotInnermostV) {
#pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
          Traits::load_v8_along_slot(value_cache, h_kv, n + hp * 8, n_end, vd,
                                     seq_block_table, kv_params, kv_stg[hp]);
          Traits::load_v8_along_slot(value_cache, h_kv, n + 16 + hp * 8, n_end,
                                     vd, seq_block_table, kv_params,
                                     kv_stg[2 + hp]);
        }
      } else {
        const int mp = l_row;
        if (mp < blk_size) {
          int blk, slot;
          Traits::resolve_tile_slots(n + mp, seq_block_table, kv_params, blk,
                                     slot);
#pragma unroll
          for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
            kv_stg[c] = Traits::load_v8(value_cache, h_kv, blk, slot,
                                        l_d8 + c * 16, kv_params);
          }
        } else {
#pragma unroll
          for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
            kv_stg[c] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        if (mp + 16 < blk_size) {
          int blk, slot;
          Traits::resolve_tile_slots(n + mp + 16, seq_block_table, kv_params,
                                     blk, slot);
#pragma unroll
          for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
            kv_stg[2 + c] = Traits::load_v8(value_cache, h_kv, blk, slot,
                                            l_d8 + c * 16, kv_params);
          }
        } else {
#pragma unroll
          for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
            kv_stg[2 + c] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    };

    auto store_v_lds = [&]() {
      if constexpr (Traits::kSlotInnermostV) {
#pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
          const uint32_t* wa = reinterpret_cast<const uint32_t*>(&kv_stg[hp]);
          const uint32_t* wb =
              reinterpret_cast<const uint32_t*>(&kv_stg[2 + hp]);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t p0 = (wa[j] & 0xFFFFu) | ((wb[j] & 0xFFFFu) << 16);
            const uint32_t p1 = (wa[j] >> 16) | (wb[j] & 0xFFFF0000u);
            sV_pair[(hp * 8 + 2 * j) * HEAD_DIM + vcol] = p0;
            sV_pair[(hp * 8 + 2 * j + 1) * HEAD_DIM + vcol] = p1;
          }
        }
      } else {
        const int mp = l_row;
#pragma unroll
        for (int c = 0; c < D_CHUNKS_PER_LANE; ++c) {
          uint4 lo4, hi4;
          pack_v_pair(kv_stg[c], kv_stg[2 + c], lo4, hi4);
          const int col0 = c * 64 + l_d8 * 4;
          *reinterpret_cast<uint4*>(sV_pair + mp * HEAD_DIM + col0) = lo4;
          *reinterpret_cast<uint4*>(sV_pair + mp * HEAD_DIM + 128 + col0) = hi4;
        }
      }
    };

    prefetch_k(0);

    for (int tile = 0; tile < num_tiles; ++tile) {
      const int n_cur = kv_lo + tile * BC_GQA;
      const int bs_cur = min(BC_GQA, kv_hi - n_cur);

      if (tile > 0) {
        __syncthreads();
      }
      store_k_lds();
      __syncthreads();

      prefetch_v(tile);
      uint32_t pk[RPT];
      fa_setprio(1);
      run_qk_and_softmax(sK, n_cur, bs_cur, pk);
      fa_setprio(0);
      __syncthreads();

      store_v_lds();
      if (tile + 1 < num_tiles) {
        prefetch_k(tile + 1);
      }
      __syncthreads();

      fa_setprio(1);
      run_pv(sV_pair, pk);
      fa_setprio(0);
    }
  }

  // Epilogue: deferred l_run reduction once across the 16 row lanes, then write
  // O.
#pragma unroll
  for (int ri = 0; ri < RPT; ++ri) {
    float l = l_run[ri];
    l += fa_row_xor<1>(l);
    l += fa_row_xor<2>(l);
    l += fa_row_xor<4>(l);
    l += fa_row_xor<8>(l);
    const int row = row0 + ri;
    const int o_qh = row / BR;
    const int o_qr = row % BR;
    if (o_qr < br_size) {
      const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
      const int gt = seq_query_start + q_start_in_seq + o_qr;
      IoT* o_base =
          O + (static_cast<int64_t>(gt) * H_q + q_head_start + o_qh) * HEAD_DIM;
      if constexpr (HEAD_DIM == 128) {
        IoT* o_dst = o_base + kg * 8;
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
          if constexpr (std::is_same_v<IoT, __hip_bfloat16>) {
            o_dst[j] = __float2bfloat16(o_acc[ri][j] * inv_l);
            o_dst[j + 1] = __float2bfloat16(o_acc[ri][j + 1] * inv_l);
          } else {
            *reinterpret_cast<half2*>(o_dst + j) = __floats2half2_rn(
                o_acc[ri][j] * inv_l, o_acc[ri][j + 1] * inv_l);
          }
        }
      } else {
        IoT* o_dst0 = o_base + kg * 8;
        IoT* o_dst1 = o_base + 128 + kg * 8;
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
          if constexpr (std::is_same_v<IoT, __hip_bfloat16>) {
            o_dst0[j] = __float2bfloat16(o_acc[ri][j] * inv_l);
            o_dst0[j + 1] = __float2bfloat16(o_acc[ri][j + 1] * inv_l);
            o_dst1[j] = __float2bfloat16(o_acc[ri][8 + j] * inv_l);
            o_dst1[j + 1] = __float2bfloat16(o_acc[ri][8 + j + 1] * inv_l);
          } else {
            *reinterpret_cast<half2*>(o_dst0 + j) = __floats2half2_rn(
                o_acc[ri][j] * inv_l, o_acc[ri][j + 1] * inv_l);
            *reinterpret_cast<half2*>(o_dst1 + j) = __floats2half2_rn(
                o_acc[ri][8 + j] * inv_l, o_acc[ri][8 + j + 1] * inv_l);
          }
        }
      }
    }
  }
}

#endif  // _FA_RDNA2_PREFILL_GQA_CUH

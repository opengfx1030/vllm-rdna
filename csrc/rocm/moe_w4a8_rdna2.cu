// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Fused MoE W4A8 (int4 weights x int8 activations) kernel for AMD RDNA2
// (gfx1030), fp16 only.
//
// The MoE half of the W4A8 sdot4 path: the dense kernel in
// ``w4a8_sdot4_rdna2.cu`` is unreachable for models whose quant is entirely
// ``mlp.experts.*`` (Flash-Next), so this kernel makes W4A8 able to fire at
// all. It is a drop-in for ``moe_gptq_gemm_rdna2`` (same output contract,
// same arg list plus ``use_v2_format``) and falls back to it internally on
// any ineligibility.
//
// Design
// ------
// * Activations: the dense ``w4a8_act_quant_kernel`` (per-(token, group)
//   scales, ``a8_lds_k32_ag`` layout) runs ONCE per call over the whole token
//   batch, expert-agnostic, into a per-call workspace (W4A8 is prefill-only,
//   so it never runs inside a captured graph).
// * GEMM: grid ``(num_token_blocks, ceil(N/1024), ceil(K/256))``, 256 threads,
//   4 N columns per thread, K_STEP = 32. Each block owns BLOCK_M sorted
//   tokens of one expert and 256 K positions (whole weight groups).
// * The block's A window (BLOCK_M x 256 int8) is staged into LDS in one
//   cooperative sweep. Each row is addressed through its ``[T][K/8][8][8]``
//   tile as (tile_r = row/8, m_r = row%8); padding rows clamp to tile 0/row 0
//   and are skipped by the epilogue.
// * Epilogue matches ``moe_gptq_gemm_rdna2`` (shared helper in
//   ``moe_accum_rdna2.cuh``): router-weight multiply in fp32, then either the
//   default packed fp16 CAS-64 atomic add or the opt-in fp32 accumulation
//   (atomicAdd into an fp32 scratch + one fp32 -> fp16 cast), with
//   ``output_topk`` row reduce fused.
// * ``VLLM_RDNA_W4A8_KBLOCK`` (default off) switches to the v2 kernel below:
//   runtime K block, 4/8/16-row tiles, batched CAS epilogue, direct stores
//   when a block owns its outputs.
//
// Weight format matches the W4A16 MoE kernel: [E, K/8, N] uint32 shuffled,
// [E, groups, N] scales, [E, groups, N/8] packed zeros. ``use_v2_format``
// selects ``zero_offset`` (0 for AWQ uint4, 1 for GPTQv1 uint4b8); the
// RDNA2 MoE layout currently produced by the two wired methods is GPTQv1.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include <hip/hip_runtime.h>

#include "moe_accum_rdna2.cuh"
#include "ops.h"
#include "q_gemm_rdna2_common.cuh"  // gptq_rdna2::atomic_add_pk4_f16
#include "w4a8_sdot4_rdna2.cuh"

#if defined(__HIPCC__) && defined(__gfx1030__)
  #define __HIP__RDNA2_MOE__
#endif

namespace ex = vllm::explore_w4a8;

namespace vllm {
namespace moe_w4a8_rdna2 {

constexpr int kThreads = 256;
constexpr int kNPerThread = 4;
constexpr int kNTile = kThreads * kNPerThread;    // 1024 output columns
constexpr int kKBlock = 256;                      // K positions per block
constexpr int kKStep = 32;                        // K positions per inner step
[[maybe_unused]] constexpr int kDW = kKStep / 8;  // W dwords per step
constexpr int kMTile = 8;                // act_quant tile (matches dense)
constexpr int kChunkBytes = kMTile * 8;  // bytes per 8-K chunk per row

#if defined(__HIP__RDNA2_MOE__) || !defined(__HIP_DEVICE_COMPILE__)

template <int BLOCK_M, int GROUP, typename C_T>
__global__ __launch_bounds__(kThreads) void moe_w4a8_gemm_kernel(
    const int8_t* __restrict__ a,             // [T][K/8][8][8] int8 (MT=8)
    const float* __restrict__ a_scale,        // [T][G][8] per-(token, group)
    const int32_t* __restrict__ a_sum,        // [T][G][8]
    const uint32_t* __restrict__ b_q_weight,  // [E, K/8, N] shuffled
    const uint32_t* __restrict__ b_qzeros,    // [E, G, N/8] packed
    const ex::f16_t* __restrict__ b_scales,   // [E, G, N]
    C_T* __restrict__ c,                      // [M*topk or M, N] accumulator
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded, int size_m, int size_n,
    int size_k, int top_k, int zero_offset, bool mul_topk_weight,
    int output_topk) {
  constexpr int NPT = kNPerThread;
  constexpr int DW = kDW;
  constexpr int STEPS_PER_GROUP = GROUP / kKStep;
  static_assert(GROUP == 32 || GROUP == 64 || GROUP == 128, "supported group");
  static_assert(GROUP % kKStep == 0, "a K step never straddles a group");

  const int t = ex::thread_x();
  const int token_block = ex::block_x();
  const int n = ex::block_y() * kNTile + t * NPT;
  const int offset_k = ex::block_z() * kKBlock;
  const int end_k = min(offset_k + kKBlock, size_k);
  const int groups_in_block = (end_k - offset_k) / GROUP;
  const int g_begin = offset_k / GROUP;

  // Early exit for padding blocks / invalid experts (EA expert_map = -1).
  if (token_block * BLOCK_M >= num_tokens_post_padded[0]) return;
  const int expert_id = expert_ids[token_block];
  if (expert_id == -1) return;

  const int groups = size_k / GROUP;
  const uint32_t* expert_weights =
      b_q_weight + (int64_t)expert_id * ((size_k / 8) * size_n);
  const ex::f16_t* expert_scales =
      b_scales + (int64_t)expert_id * (groups * size_n);
  const uint32_t* expert_qzeros =
      b_qzeros + (int64_t)expert_id * (groups * (size_n / 8));

  // Stage the block's whole A window (BLOCK_M x 256 int8) into LDS in one
  // cooperative sweep. Direct-global per-row A addressing kept BLOCK_M live
  // uniform pointers, pushing SGPRs to 107 and spilling; staging mirrors the
  // dense a8_lds config (46 SGPR, 0 spills) at 2 KiB of LDS. Padding rows
  // (token_row >= size_m) clamp to tile 0 / row 0 so reads stay in bounds;
  // the epilogue skips their write.
  constexpr int CHUNKS = kKBlock / 8;
  static_assert(BLOCK_M * CHUNKS <= kThreads,
                "staging needs <= THREADS chunks");
  const int offset_m_base = token_block * BLOCK_M;
  const int chunk0 = offset_k / 8;
  const int valid_chunks = (end_k - offset_k) / 8;
  __shared__ int sh_s_off[BLOCK_M];
  __shared__ int8_t lds_a[BLOCK_M * kKBlock];
  if (t < BLOCK_M) {
    const int token_id = sorted_token_ids[offset_m_base + t];
    const int token_row = token_id / top_k;
    const int tr = token_row < size_m ? (token_row >> 3) : 0;
    const int mr = token_row < size_m ? (token_row & 7) : 0;
    sh_s_off[t] = tr * groups * kMTile + mr;
  }
  if (t < BLOCK_M * CHUNKS) {
    const int m = t / CHUNKS;
    const int c = t % CHUNKS;
    ex::u32x2_t v = {0u, 0u};
    if (c < valid_chunks) {
      const int token_id = sorted_token_ids[offset_m_base + m];
      const int token_row = token_id / top_k;
      const int tr = token_row < size_m ? (token_row >> 3) : 0;
      const int mr = token_row < size_m ? (token_row & 7) : 0;
      const uint8_t* src = reinterpret_cast<const uint8_t*>(a) +
                           (size_t)tr * (size_k / 8) * kChunkBytes + mr * 8 +
                           (size_t)(chunk0 + c) * kChunkBytes;
      v = *reinterpret_cast<const ex::u32x2_t*>(src);
    }
    *reinterpret_cast<ex::u32x2_t*>(lds_a + m * kKBlock + c * 8) = v;
  }
  __syncthreads();

  // Every thread owns 4 contiguous N columns; with N % 8 == 0 an in-range n
  // keeps all four columns in range.
  if (n >= size_n) return;

  float cf[BLOCK_M][NPT];
  #pragma unroll
  for (int m = 0; m < BLOCK_M; ++m) {
  #pragma unroll
    for (int cc = 0; cc < NPT; ++cc) {
      cf[m][cc] = 0.0f;
    }
  }

  int16_t nz[NPT];
  float s[NPT];
  ex::load_group<NPT>(expert_qzeros, expert_scales, g_begin, n, size_n,
                      zero_offset, nz, s);

  const uint32_t* wp = expert_weights + (size_t)chunk0 * size_n + n;

  for (int gi = 0; gi < groups_in_block; ++gi) {
    const int g = g_begin + gi;

    // Zero fold as the accumulator init (mirrors the dense kernel): each
    // row's group sum is subtracted through the negated zero.
    int32_t acc[BLOCK_M][NPT];
  #pragma unroll
    for (int m = 0; m < BLOCK_M; ++m) {
      const int32_t as = ex::as_i24(a_sum[sh_s_off[m] + g * kMTile]);
  #pragma unroll
      for (int cc = 0; cc < NPT; ++cc) {
        acc[m][cc] = static_cast<int32_t>(nz[cc]) * as;
      }
    }

    int16_t nz_next[NPT];
    float s_next[NPT];
    const int g_next = gi + 1 < groups_in_block ? gi + 1 : gi;
    ex::load_group<NPT>(expert_qzeros, expert_scales, g_begin + g_next, n,
                        size_n, zero_offset, nz_next, s_next);

  #pragma unroll
    for (int st = 0; st < STEPS_PER_GROUP; ++st) {
      uint32_t wv[DW][NPT];
  #pragma unroll
      for (int j = 0; j < DW; ++j) {
        ex::load_w<NPT>(wp + (size_t)j * size_n, wv[j]);
      }
      wp += (size_t)DW * size_n;
      const int8_t* a_step = lds_a + gi * GROUP + st * kKStep;
  #pragma unroll
      for (int j = 0; j < DW; ++j) {
        uint32_t lo[NPT];
        uint32_t hi[NPT];
  #pragma unroll
        for (int cc = 0; cc < NPT; ++cc) {
          lo[cc] = wv[j][cc] & ex::kLoMask;
          hi[cc] = (wv[j][cc] >> 4) & ex::kLoMask;
        }
  #pragma unroll
        for (int m = 0; m < BLOCK_M; ++m) {
          const ex::u32x2_t a8 = *reinterpret_cast<const ex::u32x2_t*>(
              a_step + m * kKBlock + j * 8);
  #pragma unroll
          for (int cc = 0; cc < NPT; ++cc) {
            acc[m][cc] = ex::sdot4(a8.x, lo[cc], acc[m][cc]);
            acc[m][cc] = ex::sdot4(a8.y, hi[cc], acc[m][cc]);
          }
        }
      }
    }

  // Group flush: fp32 convert, per-(token, group) A scale, weight scale.
  #pragma unroll
    for (int m = 0; m < BLOCK_M; ++m) {
      const float sa = a_scale[sh_s_off[m] + g * kMTile];
  #pragma unroll
      for (int cc = 0; cc < NPT; ++cc) {
        const float v = static_cast<float>(acc[m][cc]) * sa;
        cf[m][cc] = __builtin_fmaf(v, s[cc], cf[m][cc]);
      }
    }
  #pragma unroll
    for (int cc = 0; cc < NPT; ++cc) {
      nz[cc] = nz_next[cc];
      s[cc] = s_next[cc];
    }
  }

  // Epilogue: identical shape to moe_gptq_gemm_rdna2 — router weight in fp32,
  // then the shared accumulator (fp32 atomics by default, fp16 CAS opt-in).
  #pragma unroll
  for (int m = 0; m < BLOCK_M; ++m) {
    const int32_t token_id = sorted_token_ids[offset_m_base + m];
    if (token_id / top_k >= size_m) continue;

    if (mul_topk_weight && topk_weights != nullptr) {
      const float tw = topk_weights[token_id];
  #pragma unroll
      for (int cc = 0; cc < NPT; ++cc) {
        cf[m][cc] *= tw;
      }
    }

    const int64_t out_row = (output_topk > 0)
                                ? (int64_t)(token_id / output_topk)
                                : (int64_t)token_id;
    C_T* out = c + out_row * size_n + n;
    vllm::gptq_rdna2::moe_accum_row<C_T>(cf[m], out);
  }
}

// ---------------------------------------------------------------------------
// v2 (opt-in, ``VLLM_RDNA_W4A8_KBLOCK``): the same arithmetic with
//   * the K positions per block a launch argument (dynamic LDS holds the
//     BLOCK_M x k_block A window), so a block can own 640 .. whole-K
//     positions instead of 256: fewer blocks per output element, fewer K-split
//     atomic reductions, less prologue/epilogue per useful dot;
//   * the A window interleaved [chunk][row] in LDS, so one step's BLOCK_M
//     rows are contiguous (wide LDS reads, constant offsets, no integer
//     division when staging);
//   * plain stores instead of atomics when the block owns its outputs (one K
//     block, no top-k reduce), otherwise the rows' CAS loops issued together
//     (``moe_accum_rows``);
//   * BLOCK_M = 16, which halves the weight bytes streamed per output row.
// ---------------------------------------------------------------------------
template <int BLOCK_M, int GROUP, typename C_T>
__global__ __launch_bounds__(kThreads) void moe_w4a8_gemm_kernel_v2(
    const int8_t* __restrict__ a,             // [T][K/8][8][8] int8 (MT=8)
    const float* __restrict__ a_scale,        // [T][G][8] per-(token, group)
    const int32_t* __restrict__ a_sum,        // [T][G][8]
    const uint32_t* __restrict__ b_q_weight,  // [E, K/8, N] shuffled
    const uint32_t* __restrict__ b_qzeros,    // [E, G, N/8] packed
    const ex::f16_t* __restrict__ b_scales,   // [E, G, N]
    C_T* __restrict__ c,                      // [M*topk or M, N] accumulator
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded, int size_m, int size_n,
    int size_k, int top_k, int zero_offset, bool mul_topk_weight,
    int output_topk, int k_block, int n_tile) {
  constexpr int NPT = kNPerThread;
  constexpr int DW = kDW;
  constexpr int STEPS_PER_GROUP = GROUP / kKStep;
  static_assert(GROUP == 32 || GROUP == 64 || GROUP == 128, "supported group");
  static_assert(GROUP % kKStep == 0, "a K step never straddles a group");
  static_assert(BLOCK_M == 4 || BLOCK_M == 8 || BLOCK_M == 16, "v2 tile sizes");

  extern __shared__ __attribute__((aligned(16))) int8_t lds_a[];

  const int t = ex::thread_x();
  const int token_block = ex::block_x();
  const int n = ex::block_y() * n_tile + t * NPT;
  const int offset_k = ex::block_z() * k_block;
  const int end_k = min(offset_k + k_block, size_k);
  const int groups_in_block = (end_k - offset_k) / GROUP;
  const int g_begin = offset_k / GROUP;

  // Early exit for padding blocks / invalid experts (EA expert_map = -1).
  if (token_block * BLOCK_M >= num_tokens_post_padded[0]) return;
  const int expert_id = expert_ids[token_block];
  if (expert_id == -1) return;

  const int groups = size_k / GROUP;
  const uint32_t* expert_weights =
      b_q_weight + (int64_t)expert_id * ((size_k / 8) * size_n);
  const ex::f16_t* expert_scales =
      b_scales + (int64_t)expert_id * (groups * size_n);
  const uint32_t* expert_qzeros =
      b_qzeros + (int64_t)expert_id * (groups * (size_n / 8));

  // Row tables, then the A window staged chunk-major: consecutive lanes take
  // consecutive rows of one 8-K chunk, so the LDS stores are contiguous and
  // the rows' next chunks sit in the cache lines the first chunk pulled in.
  // Padding rows (token_row >= size_m) clamp to tile 0 / row 0 so reads stay
  // in bounds; the epilogue skips their write.
  const int offset_m_base = token_block * BLOCK_M;
  const int chunk0 = offset_k / 8;
  const int chunks = k_block / 8;
  const int valid_chunks = (end_k - offset_k) / 8;
  __shared__ int sh_s_off[BLOCK_M];
  __shared__ int sh_src[BLOCK_M];
  if (t < BLOCK_M) {
    const int tid0 = sorted_token_ids[offset_m_base];
    const int row0 = tid0 / top_k;
    const int token_id = sorted_token_ids[offset_m_base + t];
    int token_row = token_id / top_k;
    if (token_row >= size_m) token_row = row0 < size_m ? row0 : 0;
    const int tr = token_row >> 3;
    const int mr = token_row & 7;
    sh_s_off[t] = tr * groups * kMTile + mr;
    sh_src[t] = tr * (size_k / 8) * kChunkBytes + mr * 8;
  }
  __syncthreads();
  const uint8_t* a_bytes = reinterpret_cast<const uint8_t*>(a);
  for (int idx = t; idx < BLOCK_M * chunks; idx += n_tile / NPT) {
    const int m = idx % BLOCK_M;
    const int cc = idx / BLOCK_M;
    ex::u32x2_t v = {0u, 0u};
    if (cc < valid_chunks) {
      v = *reinterpret_cast<const ex::u32x2_t*>(
          a_bytes + sh_src[m] + (size_t)(chunk0 + cc) * kChunkBytes);
    }
    *reinterpret_cast<ex::u32x2_t*>(lds_a + idx * 8) = v;
  }
  __syncthreads();

  // Every thread owns 4 contiguous N columns; with N % 8 == 0 an in-range n
  // keeps all four columns in range.
  if (n >= size_n) return;

  // Keep per-row scale/sum offsets in SGPRs so a_sum and a_scale hit the
  // scalar cache (s_load_dword) instead of 64-lane vector global loads.
  int s_off[BLOCK_M];
  #pragma unroll
  for (int m = 0; m < BLOCK_M; ++m) {
    s_off[m] = __builtin_amdgcn_readfirstlane(sh_s_off[m]);
  }

  float cf[BLOCK_M][NPT];
  #pragma unroll
  for (int m = 0; m < BLOCK_M; ++m) {
  #pragma unroll
    for (int cc = 0; cc < NPT; ++cc) {
      cf[m][cc] = 0.0f;
    }
  }

  int16_t nz[NPT];
  float s[NPT];
  ex::load_group<NPT>(expert_qzeros, expert_scales, g_begin, n, size_n,
                      zero_offset, nz, s);

  const uint32_t* wp = expert_weights + (size_t)chunk0 * size_n + n;

  for (int gi = 0; gi < groups_in_block; ++gi) {
    const int g = g_begin + gi;

    int32_t acc[BLOCK_M][NPT];
    float sa[BLOCK_M];
  #pragma unroll
    for (int m = 0; m < BLOCK_M; ++m) {
      const int idx_g = s_off[m] + g * kMTile;
      const int32_t as = ex::as_i24(a_sum[idx_g]);
      sa[m] = a_scale[idx_g];
  #pragma unroll
      for (int cc = 0; cc < NPT; ++cc) {
        acc[m][cc] = static_cast<int32_t>(nz[cc]) * as;
      }
    }

    int16_t nz_next[NPT];
    float s_next[NPT];
    const int g_next = gi + 1 < groups_in_block ? gi + 1 : gi;
    ex::load_group<NPT>(expert_qzeros, expert_scales, g_begin + g_next, n,
                        size_n, zero_offset, nz_next, s_next);

  #pragma unroll
    for (int st = 0; st < STEPS_PER_GROUP; ++st) {
      uint32_t wv[DW][NPT];
  #pragma unroll
      for (int j = 0; j < DW; ++j) {
        ex::load_w<NPT>(wp + (size_t)j * size_n, wv[j]);
      }
      wp += (size_t)DW * size_n;
      // Chunk index of this step's first 8-K chunk inside the block window.
      const int8_t* a_step =
          lds_a + (gi * (GROUP / 8) + st * DW) * (BLOCK_M * 8);
  #pragma unroll
      for (int j = 0; j < DW; ++j) {
        uint32_t lo[NPT];
        uint32_t hi[NPT];
  #pragma unroll
        for (int cc = 0; cc < NPT; ++cc) {
          lo[cc] = wv[j][cc] & ex::kLoMask;
          hi[cc] = (wv[j][cc] >> 4) & ex::kLoMask;
        }
  #pragma unroll
        for (int m = 0; m < BLOCK_M; ++m) {
          const ex::u32x2_t a8 = *reinterpret_cast<const ex::u32x2_t*>(
              a_step + (j * BLOCK_M + m) * 8);
  #pragma unroll
          for (int cc = 0; cc < NPT; ++cc) {
            acc[m][cc] = ex::sdot4(a8.x, lo[cc], acc[m][cc]);
            acc[m][cc] = ex::sdot4(a8.y, hi[cc], acc[m][cc]);
          }
        }
      }
    }

    // Group flush: fp32 convert, per-(token, group) A scale, weight scale.
  #pragma unroll
    for (int m = 0; m < BLOCK_M; ++m) {
  #pragma unroll
      for (int cc = 0; cc < NPT; ++cc) {
        const float v = static_cast<float>(acc[m][cc]) * sa[m];
        cf[m][cc] = __builtin_fmaf(v, s[cc], cf[m][cc]);
      }
    }
  #pragma unroll
    for (int cc = 0; cc < NPT; ++cc) {
      nz[cc] = nz_next[cc];
      s[cc] = s_next[cc];
    }
  }

  // Epilogue in batches of up to 8 rows: router weight in fp32, then plain
  // stores (this block is the only writer) or the batched atomic reduce.
  constexpr int R = BLOCK_M < 8 ? BLOCK_M : 8;
  const bool direct = k_block >= size_k && output_topk == 0;
  const bool use_tw = mul_topk_weight && topk_weights != nullptr;
  #pragma unroll
  for (int mb = 0; mb < BLOCK_M; mb += R) {
    C_T* outp[R];
    bool live[R];
    float vals[R][NPT];
  #pragma unroll
    for (int r = 0; r < R; ++r) {
      const int32_t token_id = sorted_token_ids[offset_m_base + mb + r];
      live[r] = token_id / top_k < size_m;
      const float tw = (use_tw && live[r]) ? topk_weights[token_id] : 1.0f;
  #pragma unroll
      for (int cc = 0; cc < NPT; ++cc) {
        vals[r][cc] = use_tw ? cf[mb + r][cc] * tw : cf[mb + r][cc];
      }
      const int64_t out_row = (output_topk > 0)
                                  ? (int64_t)(token_id / output_topk)
                                  : (int64_t)token_id;
      outp[r] = c + out_row * size_n + n;
    }
    if (direct) {
  #pragma unroll
      for (int r = 0; r < R; ++r) {
        if (live[r]) vllm::gptq_rdna2::moe_store_row<C_T>(vals[r], outp[r]);
      }
    } else {
      vllm::gptq_rdna2::moe_accum_rows<R, C_T>(vals, outp, live);
    }
  }
}

// Fused active-only SiLU-and-mul + per-(token, group=32) INT8 activation quant
// for MoE W2 on EP: reads only active local rows in sorted_token_ids (skipping
// 75% unmapped EP rows on EP=4) and eliminates the intermediate fp16 act_out
// tensor. Matches act_and_mul_kernel (fp16) + w4a8_act_quant_kernel bit-for-bit.
template <int BLOCK_M>
__global__ __launch_bounds__(256) void moe_w4a8_silu_quant_active_kernel(
    const ex::f16_t* __restrict__ w1_out, int64_t ld_in,
    int8_t* __restrict__ a_i8, float* __restrict__ a_scale,
    int32_t* __restrict__ a_sum, const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded, int size_m, int size_k,
    int groups) {
  const int tb = ex::block_x();
  if (tb * BLOCK_M >= num_tokens_post_padded[0]) return;
  if (expert_ids[tb] == -1) return;

  const int t = ex::thread_x();
  __shared__ int sh_tok[BLOCK_M];
  if (t < BLOCK_M) {
    sh_tok[t] = sorted_token_ids[tb * BLOCK_M + t];
  }
  __syncthreads();

  const int max_g_per_row = static_cast<int>(blockDim.x) / BLOCK_M;
  const int g_per_row = groups < max_g_per_row ? groups : max_g_per_row;
  const int m = t / g_per_row;
  if (m >= BLOCK_M) return;
  const int token_id = sh_tok[m];
  if (token_id >= size_m) return;

  const int tr = token_id >> 3;
  const int mr = token_id & 7;
  const ex::f16_t* row_gate = w1_out + static_cast<size_t>(token_id) * ld_in;
  const ex::f16_t* row_up = row_gate + size_k;
  int8_t* a_tile = a_i8 + static_cast<size_t>(tr) * (size_k / 8) * kChunkBytes;
  int32_t* asum_tile = a_sum + static_cast<size_t>(tr) * groups * kMTile;
  float* ascale_tile = a_scale + static_cast<size_t>(tr) * groups * kMTile;

  for (int g = t % g_per_row; g < groups; g += g_per_row) {
    ex::f16x2_t act[4][4];
    float gmax = 0.0f;
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = 8 * (g * 4 + i);
      const ex::u32x4_t vg = *reinterpret_cast<const ex::u32x4_t*>(row_gate + col);
      const ex::u32x4_t vu = *reinterpret_cast<const ex::u32x4_t*>(row_up + col);
      const ex::f16x2_t* hg = reinterpret_cast<const ex::f16x2_t*>(&vg);
      const ex::f16x2_t* hu = reinterpret_cast<const ex::f16x2_t*>(&vu);
  #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float g0 = static_cast<float>(hg[p][0]);
        const float g1 = static_cast<float>(hg[p][1]);
        const float s0 = static_cast<float>(
            static_cast<ex::f16_t>(g0 / (1.0f + expf(-g0))));
        const float s1 = static_cast<float>(
            static_cast<ex::f16_t>(g1 / (1.0f + expf(-g1))));
        const ex::f16_t y0 = static_cast<ex::f16_t>(s0 * static_cast<float>(hu[p][0]));
        const ex::f16_t y1 = static_cast<ex::f16_t>(s1 * static_cast<float>(hu[p][1]));
        act[i][p] = ex::f16x2_t{y0, y1};
        gmax = __builtin_fmaxf(gmax, __builtin_fabsf(static_cast<float>(y0)));
        gmax = __builtin_fmaxf(gmax, __builtin_fabsf(static_cast<float>(y1)));
      }
    }
    const float inv = gmax == 0.0f ? 0.0f : 127.0f / gmax;
    ascale_tile[g * kMTile + mr] = gmax / 127.0f;
    int32_t sum = 0;
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = g * 4 + i;
      int32_t q[8];
  #pragma unroll
      for (int p = 0; p < 4; ++p) {
  #pragma unroll
        for (int e = 0; e < 2; ++e) {
          float v = __builtin_rintf(static_cast<float>(act[i][p][e]) * inv);
          v = __builtin_fminf(__builtin_fmaxf(v, -128.0f), 127.0f);
          q[2 * p + e] = static_cast<int32_t>(v);
          sum += q[2 * p + e];
        }
      }
      ex::u32x2_t packed;
      packed.x = (static_cast<uint32_t>(q[ex::kAPerm[0]]) & 0xFFu) |
                 (static_cast<uint32_t>(q[ex::kAPerm[1]]) & 0xFFu) << 8 |
                 (static_cast<uint32_t>(q[ex::kAPerm[2]]) & 0xFFu) << 16 |
                 (static_cast<uint32_t>(q[ex::kAPerm[3]]) & 0xFFu) << 24;
      packed.y = (static_cast<uint32_t>(q[ex::kAPerm[4]]) & 0xFFu) |
                 (static_cast<uint32_t>(q[ex::kAPerm[5]]) & 0xFFu) << 8 |
                 (static_cast<uint32_t>(q[ex::kAPerm[6]]) & 0xFFu) << 16 |
                 (static_cast<uint32_t>(q[ex::kAPerm[7]]) & 0xFFu) << 24;
      *reinterpret_cast<ex::u32x2_t*>(
          a_tile + (static_cast<size_t>(c) * kMTile + mr) * 8) = packed;
    }
    asum_tile[g * kMTile + mr] = sum;
  }
}

#else  // non-RDNA2 device pass: signature parity, empty body.

template <int BLOCK_M, int GROUP, typename C_T>
__global__ __launch_bounds__(kThreads) void moe_w4a8_gemm_kernel(
    const int8_t*, const float*, const int32_t*, const uint32_t*,
    const uint32_t*, const ex::f16_t*, C_T*, const float*, const int32_t*,
    const int32_t*, const int32_t*, int, int, int, int, int, bool, int) {}

template <int BLOCK_M, int GROUP, typename C_T>
__global__ __launch_bounds__(kThreads) void moe_w4a8_gemm_kernel_v2(
    const int8_t*, const float*, const int32_t*, const uint32_t*,
    const uint32_t*, const ex::f16_t*, C_T*, const float*, const int32_t*,
    const int32_t*, const int32_t*, int, int, int, int, int, bool, int, int,
    int) {}

template <int BLOCK_M>
__global__ __launch_bounds__(256) void moe_w4a8_silu_quant_active_kernel(
    const ex::f16_t*, int64_t, int8_t*, float*, int32_t*, const int32_t*,
    const int32_t*, const int32_t*, int, int, int) {}

#endif  // __HIP__RDNA2_MOE__ || !__HIP_DEVICE_COMPILE__

}  // namespace moe_w4a8_rdna2
}  // namespace vllm

namespace mw = vllm::moe_w4a8_rdna2;

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------

namespace {

enum MoeErr : int {
  kOk = 0,
  kBadBlockM = -1,
  kBadGroup = -2,
  kBadLaunch = -4,
};

int group_index(int64_t group_size) {
  switch (group_size) {
    case 32:
      return 0;
    case 64:
      return 1;
    case 128:
      return 2;
    default:
      return -1;
  }
}

bool on_gfx1030() {
  thread_local int cached_dev = -1;
  thread_local bool cached_ok = false;
  const int dev = at::cuda::current_device();
  if (dev != cached_dev) {
    hipDeviceProp_t prop;
    cached_ok = hipGetDeviceProperties(&prop, dev) == hipSuccess &&
                std::strncmp(prop.gcnArchName, "gfx1030", 7) == 0;
    cached_dev = dev;
  }
  return cached_ok;
}

bool w4a8_moe_debug_enabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("VLLM_RDNA2_W4A8_MOE_DEBUG");
    return v != nullptr && std::strcmp(v, "1") == 0;
  }();
  return enabled;
}

void w4a8_moe_log_shape(int m, int k, int n, int group, int block_m) {
  static std::mutex mu;
  static std::map<std::tuple<int, int, int, int, int>, bool> seen;
  const std::tuple<int, int, int, int, int> key{m, k, n, group, block_m};
  {
    std::lock_guard<std::mutex> lock(mu);
    if (!seen.emplace(key, true).second) {
      return;
    }
  }
  fprintf(stderr,
          "[W4A8-MOE-DEBUG] fast path fired: M=%d K=%d N=%d G=%d bsm=%d\n", m,
          k, n, group, block_m);
  fflush(stderr);
}

struct MoeArgs {
  const int8_t* a_i8;
  const float* a_scale;
  const int32_t* a_sum;
  const uint32_t* w;
  const uint32_t* qzeros;
  const ex::f16_t* scales;
  void* c;  // accumulator: fp16 (CAS) or fp32 (scratch) by C_T
  const float* topk_weights;
  const int32_t* sorted_token_ids;
  const int32_t* expert_ids;
  const int32_t* num_tokens_post_padded;
  int num_token_blocks;
  int size_m;
  int size_n;
  int size_k;
  int top_k;
  int zero_offset;
  bool mul_topk_weight;
  int output_topk;
  int n_tile = mw::kNTile;  // v2 only: output columns per block
};

template <int BLOCK_M, int GROUP, typename C_T>
int launch_kernel(const MoeArgs& p, hipStream_t stream) {
  dim3 grid(p.num_token_blocks, (p.size_n + mw::kNTile - 1) / mw::kNTile,
            (p.size_k + mw::kKBlock - 1) / mw::kKBlock);
  mw::moe_w4a8_gemm_kernel<BLOCK_M, GROUP, C_T>
      <<<grid, dim3(mw::kThreads), 0, stream>>>(
          p.a_i8, p.a_scale, p.a_sum, p.w, p.qzeros, p.scales,
          static_cast<C_T*>(p.c), p.topk_weights, p.sorted_token_ids,
          p.expert_ids, p.num_tokens_post_padded, p.size_m, p.size_n, p.size_k,
          p.top_k, p.zero_offset, p.mul_topk_weight, p.output_topk);
  const hipError_t e = hipGetLastError();
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return e == hipSuccess ? kOk : kBadLaunch;
}

template <int BLOCK_M, typename C_T>
int dispatch_group(int64_t group_size, const MoeArgs& p, hipStream_t stream) {
  switch (group_size) {
    case 32:
      return launch_kernel<BLOCK_M, 32, C_T>(p, stream);
    case 64:
      return launch_kernel<BLOCK_M, 64, C_T>(p, stream);
    case 128:
      return launch_kernel<BLOCK_M, 128, C_T>(p, stream);
    default:
      return kBadGroup;
  }
}

template <typename C_T>
int dispatch_block_m(int64_t block_size_m, int64_t group_size, const MoeArgs& p,
                     hipStream_t stream) {
  switch (block_size_m) {
    case 1:
      return dispatch_group<1, C_T>(group_size, p, stream);
    case 2:
      return dispatch_group<2, C_T>(group_size, p, stream);
    case 4:
      return dispatch_group<4, C_T>(group_size, p, stream);
    case 8:
      return dispatch_group<8, C_T>(group_size, p, stream);
    default:
      return kBadBlockM;
  }
}

// VLLM_RDNA_W4A8_KBLOCK: 0 / unset keeps the original kernel. A positive
// value selects the v2 kernel with that many K positions per block (whole
// weight groups, clamped to the problem); -1 asks for the whole K range in one
// block. Read per call so a benchmark can switch variants inside one process.
int w4a8_kblock_request() {
  const char* s = std::getenv("VLLM_RDNA_W4A8_KBLOCK");
  if (s == nullptr || *s == '\0') {
    return 0;
  }
  char* end = nullptr;
  const long x = std::strtol(s, &end, 10);
  return (end != s && *end == '\0' && x >= -1 && x <= (1 << 20))
             ? static_cast<int>(x)
             : 0;
}

// K positions per block for the v2 kernel: the request (default 256) clamped
// to the problem, capped so the A window stays within 32 KiB of LDS, rounded
// down to whole weight groups.
int resolve_k_block(int request, int64_t size_k, int64_t group_size,
                    int64_t block_m) {
  int64_t kb = request > 0 ? request : (request < 0 ? size_k : mw::kKBlock);
  kb = std::min<int64_t>(kb, size_k);
  kb = std::min<int64_t>(kb, 32768 / block_m);
  kb = kb / group_size * group_size;
  return static_cast<int>(std::max<int64_t>(kb, group_size));
}

// VLLM_RDNA_W4A8_NTILE: output columns per block of the v2 kernel, a multiple
// of 128 up to 1024 (the block has n_tile / 4 threads). 0 / unset = 1024; any
// other valid value selects v2. Splitting N evenly (1280 as 2 x 640) avoids a
// last block that is mostly idle. Read per call.
int w4a8_ntile_request() {
  const char* s = std::getenv("VLLM_RDNA_W4A8_NTILE");
  if (s == nullptr || *s == '\0') {
    return 0;
  }
  char* end = nullptr;
  const long x = std::strtol(s, &end, 10);
  return (end != s && *end == '\0' && x >= 128 && x <= mw::kNTile &&
          x % 128 == 0)
             ? static_cast<int>(x)
             : 0;
}

template <int BLOCK_M, int GROUP, typename C_T>
int launch_kernel_v2(const MoeArgs& p, int k_block, hipStream_t stream) {
  dim3 grid(p.num_token_blocks, (p.size_n + p.n_tile - 1) / p.n_tile,
            (p.size_k + k_block - 1) / k_block);
  const size_t lds_bytes = static_cast<size_t>(BLOCK_M) * k_block;
  mw::moe_w4a8_gemm_kernel_v2<BLOCK_M, GROUP, C_T>
      <<<grid, dim3(p.n_tile / mw::kNPerThread), lds_bytes, stream>>>(
          p.a_i8, p.a_scale, p.a_sum, p.w, p.qzeros, p.scales,
          static_cast<C_T*>(p.c), p.topk_weights, p.sorted_token_ids,
          p.expert_ids, p.num_tokens_post_padded, p.size_m, p.size_n, p.size_k,
          p.top_k, p.zero_offset, p.mul_topk_weight, p.output_topk, k_block,
          p.n_tile);
  const hipError_t e = hipGetLastError();
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return e == hipSuccess ? kOk : kBadLaunch;
}

template <int BLOCK_M, typename C_T>
int dispatch_group_v2(int64_t group_size, const MoeArgs& p, int k_block,
                      hipStream_t stream) {
  switch (group_size) {
    case 32:
      return launch_kernel_v2<BLOCK_M, 32, C_T>(p, k_block, stream);
    case 64:
      return launch_kernel_v2<BLOCK_M, 64, C_T>(p, k_block, stream);
    case 128:
      return launch_kernel_v2<BLOCK_M, 128, C_T>(p, k_block, stream);
    default:
      return kBadGroup;
  }
}

template <typename C_T>
int dispatch_block_m_v2(int64_t block_size_m, int64_t group_size,
                        const MoeArgs& p, int k_block, hipStream_t stream) {
  switch (block_size_m) {
    case 4:
      return dispatch_group_v2<4, C_T>(group_size, p, k_block, stream);
    case 8:
      return dispatch_group_v2<8, C_T>(group_size, p, k_block, stream);
    case 16:
      return dispatch_group_v2<16, C_T>(group_size, p, k_block, stream);
    default:
      return kBadBlockM;
  }
}

// ``k_block`` 0 selects the original kernel.
template <typename C_T>
int dispatch_kernel(int64_t block_size_m, int64_t group_size, const MoeArgs& p,
                    int k_block, hipStream_t stream) {
  return k_block > 0
             ? dispatch_block_m_v2<C_T>(block_size_m, group_size, p, k_block,
                                        stream)
             : dispatch_block_m<C_T>(block_size_m, group_size, p, stream);
}

}  // namespace

// ---------------------------------------------------------------------------
// Public entry point. Same argument list as ``moe_gptq_gemm_rdna2`` plus the
// trailing zero-offset selector and the fp32-accumulation selector. Writes
// into ``c`` and falls back to ``moe_gptq_gemm_rdna2`` on any ineligibility.
// ---------------------------------------------------------------------------
void moe_w4a8_gemm_rdna2(torch::Tensor a, torch::Tensor c,
                         torch::Tensor b_q_weight, torch::Tensor b_scales,
                         torch::Tensor b_qzeros, torch::Tensor topk_weights,
                         torch::Tensor sorted_token_ids,
                         torch::Tensor expert_ids,
                         torch::Tensor num_tokens_post_padded, int64_t top_k,
                         int64_t block_size_m, bool mul_topk_weight,
                         int64_t output_topk, bool use_v2_format,
                         bool fp32_accum, bool fused_silu_mul) {
  const auto fallback = [&] {
    TORCH_CHECK(!fused_silu_mul,
                "moe_w4a8_gemm_rdna2(fused_silu_mul=True) ineligible");
    moe_gptq_gemm_rdna2(a, c, b_q_weight, b_scales, b_qzeros, topk_weights,
                        sorted_token_ids, expert_ids, num_tokens_post_padded,
                        top_k, block_size_m, mul_topk_weight, output_topk,
                        fp32_accum, use_v2_format);
  };

  if (!a.is_cuda() || !c.is_cuda() || !b_q_weight.is_cuda() ||
      a.scalar_type() != at::kHalf || a.dim() != 2 || c.dim() != 2 ||
      b_q_weight.dim() != 3 || b_scales.dim() != 3 || b_qzeros.dim() != 3) {
    TORCH_CHECK(c.scalar_type() != at::kFloat,
                "moe_w4a8_gemm_rdna2: float32 accumulator requires an eligible "
                "W4A8 gfx1030 shape");
    fallback();
    return;
  }

  const int64_t size_m = a.size(0);
  const int64_t size_k = fused_silu_mul ? (a.size(1) / 2) : a.size(1);
  const int64_t size_n = b_q_weight.size(2);
  const int64_t groups = b_scales.size(1);
  const int64_t group_size = groups > 0 ? size_k / groups : 0;

  const int64_t row_off_bytes =
      (int64_t)((size_m + 7) / 8) * (size_k / 8) * mw::kChunkBytes;
  const int64_t sum_off_elems = (int64_t)((size_m + 7) / 8) * groups * 8;
  const bool eligible =
      on_gfx1030() && size_k % 32 == 0 && groups > 0 &&
      size_k % group_size == 0 && group_index(group_size) >= 0 &&
      b_q_weight.size(1) * 8 == size_k &&
      (!fused_silu_mul ||
       (a.size(1) == 2 * size_k && group_size == 32 && top_k == 1 &&
        (block_size_m == 4 || block_size_m == 8 || block_size_m == 16))) &&
      size_n % 8 == 0 && a.scalar_type() == at::kHalf &&
      b_scales.scalar_type() == at::kHalf &&
      (c.scalar_type() == at::kHalf ||
       (c.scalar_type() == at::kFloat && c.is_contiguous())) &&
      b_q_weight.scalar_type() == at::kInt &&
      b_qzeros.scalar_type() == at::kInt &&
      sorted_token_ids.scalar_type() == at::kInt &&
      expert_ids.scalar_type() == at::kInt &&
      num_tokens_post_padded.scalar_type() == at::kInt &&
      (block_size_m == 1 || block_size_m == 2 || block_size_m == 4 ||
       block_size_m == 8 || block_size_m == 16) &&
      a.stride(1) == 1 && c.stride(1) == 1 && row_off_bytes <= INT32_MAX &&
      sum_off_elems <= INT32_MAX;
  if (!eligible) {
    TORCH_CHECK(c.scalar_type() != at::kFloat,
                "moe_w4a8_gemm_rdna2: float32 accumulator requires an eligible "
                "W4A8 gfx1030 shape");
    fallback();
    return;
  }

  // Original kernel unless the knob (or the 16-row tile / fused_silu_mul,
  // which only v2 supports) asks for v2.
  const int kreq = w4a8_kblock_request();
  const int ntile_req = w4a8_ntile_request();
  const bool v2_tile =
      block_size_m == 4 || block_size_m == 8 || block_size_m == 16;
  const int k_block =
      ((kreq != 0 || ntile_req != 0 || block_size_m == 16 || fused_silu_mul) &&
       v2_tile)
          ? resolve_k_block(kreq != 0 ? kreq : -1, size_k, group_size,
                            block_size_m)
          : 0;
  // Auto-split N evenly at 640 for N=1280 (Flash-Next W1: 2x640 vs 1024+256
  // saves ~49 us/layer by eliminating 75% idle threads in the tail N-tile).
  int n_tile = ntile_req;
  if (n_tile == 0) {
    if (k_block > 0 && size_n > mw::kNTile && size_n <= 1536 &&
        size_n % 640 == 0) {
      n_tile = 640;
    } else {
      n_tile = mw::kNTile;
    }
  }

  const at::cuda::OptionalCUDAGuard guard(a.device());
  const hipStream_t stream = at::cuda::getCurrentCUDAStream();

  // Per-call activation workspace through the caching allocator, as the dense
  // W4A8 path does: a per-shape cache grows with every new token count.
  const int64_t tiles = (size_m + mw::kMTile - 1) / mw::kMTile;
  const auto opts = a.options();
  struct {
    at::Tensor a_i8, a_scale, a_sum;
  } ws{at::empty({tiles, size_k / 8, mw::kMTile, 8}, opts.dtype(at::kChar)),
       at::empty({tiles, groups, mw::kMTile}, opts.dtype(at::kFloat)),
       at::empty({tiles, groups, mw::kMTile}, opts.dtype(at::kInt))};

  const int num_token_blocks =
      static_cast<int>(sorted_token_ids.size(0) / block_size_m);

  // int8 A: either fused active-only silu_and_mul + G=32 quant (W2) or
  // per-(token, group) quant over all rows (W1).
  if (fused_silu_mul) {
    const int g_per_row = static_cast<int>(groups < 32 ? groups : 32);
    const int blk_thr = std::min<int>(
        256, static_cast<int>(((g_per_row * block_size_m + 31) / 32) * 32));
    const dim3 grid(static_cast<unsigned>(num_token_blocks));
    if (block_size_m == 4) {
      mw::moe_w4a8_silu_quant_active_kernel<4>
          <<<grid, dim3(blk_thr), 0, stream>>>(
              reinterpret_cast<const ex::f16_t*>(a.data_ptr()), a.stride(0),
              reinterpret_cast<int8_t*>(ws.a_i8.data_ptr()),
              reinterpret_cast<float*>(ws.a_scale.data_ptr()),
              reinterpret_cast<int32_t*>(ws.a_sum.data_ptr()),
              sorted_token_ids.data_ptr<int32_t>(),
              expert_ids.data_ptr<int32_t>(),
              num_tokens_post_padded.data_ptr<int32_t>(),
              static_cast<int>(size_m), static_cast<int>(size_k),
              static_cast<int>(groups));
    } else if (block_size_m == 8) {
      mw::moe_w4a8_silu_quant_active_kernel<8>
          <<<grid, dim3(blk_thr), 0, stream>>>(
              reinterpret_cast<const ex::f16_t*>(a.data_ptr()), a.stride(0),
              reinterpret_cast<int8_t*>(ws.a_i8.data_ptr()),
              reinterpret_cast<float*>(ws.a_scale.data_ptr()),
              reinterpret_cast<int32_t*>(ws.a_sum.data_ptr()),
              sorted_token_ids.data_ptr<int32_t>(),
              expert_ids.data_ptr<int32_t>(),
              num_tokens_post_padded.data_ptr<int32_t>(),
              static_cast<int>(size_m), static_cast<int>(size_k),
              static_cast<int>(groups));
    } else {
      mw::moe_w4a8_silu_quant_active_kernel<16>
          <<<grid, dim3(blk_thr), 0, stream>>>(
              reinterpret_cast<const ex::f16_t*>(a.data_ptr()), a.stride(0),
              reinterpret_cast<int8_t*>(ws.a_i8.data_ptr()),
              reinterpret_cast<float*>(ws.a_scale.data_ptr()),
              reinterpret_cast<int32_t*>(ws.a_sum.data_ptr()),
              sorted_token_ids.data_ptr<int32_t>(),
              expert_ids.data_ptr<int32_t>(),
              num_tokens_post_padded.data_ptr<int32_t>(),
              static_cast<int>(size_m), static_cast<int>(size_k),
              static_cast<int>(groups));
    }
    const hipError_t e = hipGetLastError();
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    TORCH_CHECK(e == hipSuccess, "moe_w4a8_silu_quant_active_kernel failed");
  } else {
    const dim3 grid(
        static_cast<unsigned>((size_m + mw::kMTile - 1) / mw::kMTile));
    ex::w4a8_act_quant_kernel<mw::kThreads, mw::kMTile, /*PER_GROUP=*/true>
        <<<grid, dim3(mw::kThreads), 0, stream>>>(
            reinterpret_cast<const ex::f16_t*>(a.data_ptr()), a.stride(0),
            reinterpret_cast<int8_t*>(ws.a_i8.data_ptr()),
            reinterpret_cast<float*>(ws.a_scale.data_ptr()),
            reinterpret_cast<int32_t*>(ws.a_sum.data_ptr()),
            static_cast<int>(size_m), static_cast<int>(size_k),
            static_cast<int>(group_size));
    const hipError_t e = hipGetLastError();
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (e != hipSuccess) {
      fallback();
      return;
    }
  }

  const MoeArgs p{
      reinterpret_cast<const int8_t*>(ws.a_i8.data_ptr()),
      reinterpret_cast<const float*>(ws.a_scale.data_ptr()),
      reinterpret_cast<const int32_t*>(ws.a_sum.data_ptr()),
      reinterpret_cast<const uint32_t*>(b_q_weight.data_ptr()),
      reinterpret_cast<const uint32_t*>(b_qzeros.data_ptr()),
      reinterpret_cast<const ex::f16_t*>(b_scales.data_ptr()),
      c.data_ptr(),
      topk_weights.numel() > 0 ? topk_weights.data_ptr<float>() : nullptr,
      sorted_token_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(),
      num_tokens_post_padded.data_ptr<int32_t>(),
      static_cast<int>(sorted_token_ids.size(0) / block_size_m),
      static_cast<int>(size_m),
      static_cast<int>(size_n),
      static_cast<int>(size_k),
      static_cast<int>(top_k),
      use_v2_format ? 0 : 1,
      mul_topk_weight,
      static_cast<int>(output_topk),
      n_tile};

  if (c.scalar_type() == at::kFloat) {
    // Caller-owned fp32 accumulator (e.g. multi-pass offloaded MoE): add
    // directly into c across passes without intermediate scratch/cast.
    if (dispatch_kernel<float>(block_size_m, group_size, p, k_block, stream) !=
        kOk) {
      TORCH_CHECK(
          false,
          "moe_w4a8_gemm_rdna2: float32 accumulator kernel launch failed");
    }
  } else if (fp32_accum) {
    // fp32 accumulation: partials land in an fp32 scratch (moe_fp32_scratch,
    // shared with the W4A16 MoE kernel), then one elementwise cast rounds to
    // fp16.
    if (!c.is_contiguous()) {
      fallback();
      return;
    }
    MoeArgs p32 = p;
    const at::Tensor scratch_buf = moe_fp32_scratch(c);
    float* scratch = scratch_buf.data_ptr<float>();
    const hipError_t memset_err = hipMemsetAsync(
        scratch, 0, static_cast<size_t>(c.numel()) * sizeof(float), stream);
    if (memset_err != hipSuccess) {
      fallback();
      return;
    }
    p32.c = scratch;
    if (dispatch_kernel<float>(block_size_m, group_size, p32, k_block,
                               stream) != kOk) {
      fallback();
      return;
    }
    moe_cast_f32_to_f16(scratch, reinterpret_cast<half*>(c.data_ptr()),
                        c.numel(), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else if (dispatch_kernel<ex::f16_t>(block_size_m, group_size, p, k_block,
                                        stream) != kOk) {
    fallback();
    return;
  }

  TORCH_WARN_ONCE("RDNA2 W4A8 sdot4 MoE path active (config moe_a8_k32_ag)");
  if (w4a8_moe_debug_enabled()) {
    w4a8_moe_log_shape(static_cast<int>(size_m), static_cast<int>(size_k),
                       static_cast<int>(size_n), static_cast<int>(group_size),
                       static_cast<int>(block_size_m));
  }
}

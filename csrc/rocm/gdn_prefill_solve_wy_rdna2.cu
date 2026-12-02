// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// GatedDeltaNet (GDN) chunked-prefill fused kernel for AMD RDNA2 (gfx1030).
// Hand port of two Triton references from
// vllm/third_party/flash_linear_attention/ops/, fused into one launch:
//   1. merge_16x16_to_64x64_inverse_kernel  (solve_tril.py, BT = 64)
//   2. recompute_w_u_fwd_kernel             (wy_fast.py)
//
// Fusion rationale: both kernels share the exact same (NT, B*H) grid and
// the exact same (chunk, head) partition. Keeping A_inv = (I + A_lower)^-1
// resident in LDS between the two phases eliminates a ~64 MB write + read
// round-trip of the fp16 intermediate (BT = 64, fp16 A_inv per chunk).
//
// Workgroup = one (chunk, head). 256 threads. The two phases have disjoint
// LDS lifetimes, so they share one union and the whole workgroup stays under
// 32 KB -- 28 KB actually, which keeps two workgroups resident per WGP
// (the 64 KB / WGP LDS budget). Layout (rounded down):
//   Phase 1                     Phase 2
//   s_A    [64][64] fp32 16 KB  s_Aih  [64][64] fp16   8 KB
//   s_Ai   [10][16][16]  10 KB  s_rhsT [128][66] fp16 16.5 KB
//   s_tmp  [16][16] fp32  1 KB
//   s_beta [64] fp32   0.25 KB  -- outside the union
//   s_eg   [64] fp32   0.25 KB  -- outside the union
//   total 28 KB (union = 27 KB, plus 0.5 KB of per-row scalars)
// s_Ai is packed: only the 10 lower-triangular 16x16 blocks exist. The 6
// strictly-upper blocks are structurally zero and are never read.
//
//
// PARITY (critical, matched against the references exactly):
//
// Phase 1 -- solve_tril (merge_16x16_to_64x64_inverse_kernel)
//   * A is fp32 input (output of chunk_scaled_dot_kkt_fwd, output_dtype=fp32).
//   * Diagonal block init: A_inv[r][c] = (r > c) ? -A[r][c] : 0  within each
//     16x16 diagonal block; upper blocks stay 0 until Schur (zero-initialized
//     s_Ai gives these for free).
//   * Forward substitution: for each i in [block_base+2, block_base+16):
//       a[k]      = -A[i][k]
//       new[j]    = a[j] + sum_k a[k] * A_inv[k][j]
//       A_inv[i][j] = new[j]
//     then add identity to the block's diagonal. fp32 FMA only -- the
//     operands are fp32 (this matches Triton's `input_precision="ieee"`
//     for tl.dot on AMD, which lowers to a software FMA sequence).
//   * Schur (6 off-diagonal blocks):
//       Ai_21 = -Ai_22 @ A_21 @ Ai_11
//       Ai_32 = -Ai_33 @ A_32 @ Ai_22
//       Ai_43 = -Ai_44 @ A_43 @ Ai_33
//       Ai_31 = -Ai_33 @ (A_31 @ Ai_11 + A_32 @ Ai_21)
//       Ai_42 = -Ai_44 @ (A_42 @ Ai_22 + A_43 @ Ai_32)
//       Ai_41 = -Ai_44 @ (A_41 @ Ai_11 + A_42 @ Ai_21 + A_43 @ Ai_31)
//     All fp32 FMA. Same dot association order as the Triton reference.
//   * A_inv global store: rtne cast to fp16, write full 64-col rows for
//     valid chunk rows. OOB chunk rows (last chunk of a sequence) are
//     skipped via the row bound, exactly like the reference's
//     boundary_check=(0, 1) on the make_block_ptr store. The upper-tri
//     blocks of valid rows are written 0 (matches reference zeros_like).
//
// Phase 2 -- recompute_w_u
//   * A_inv is loaded as fp16 (V_DOT2_F32_F16 operand).
//   * u:  rhs[r][c] = __float2half_rn( v[t0+r][i_h][c] * beta[r] )
//   * w:  rhs[r][c] = __float2half_rn( (k[t0+r][i_hg][c] * beta[r]) * eg[r] )
//     where eg = exp(g_cumsum). The explicit fp16 rtne cast of these
//     intermediate products is part of the reference numerics:
//        b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)     <-- rtne fp16
//        b_kb = (b_k * b_beta[:, None] * b_g[:, None]).to(b_k.dtype)
//     Both match. Dot is V_DOT2_F32_F16 (__builtin_amdgcn_fdot2).
//   * The right-hand side is staged in LDS transposed (s_rhsT[c][r]) so
//     V_DOT2 can pair operands as __half2 vectors on the k-axis. Row-pad
//     stride (64 + 2 = 66 halves) to break LDS bank conflicts on the
//     inner-loop B reads.
//   * expf (accurate __ocml_exp) is used; NEVER __expf.
//
// Registration: this op is gated by VLLM_ROCM_GFX1030 in torch_bindings.cpp.
// No in-file ifdefs -- the conditional-compilation pattern is external.

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace {

constexpr int GDN_BT = 64;        // FLA_CHUNK_SIZE
constexpr int GDN_BLOCK = 16;     // 16x16 sub-block within BT
constexpr int GDN_K = 128;        // head_k_dim
constexpr int GDN_V = 128;        // head_v_dim
constexpr int GDN_THREADS = 256;  // 1 workgroup per (chunk, head)

// Pad on the r-axis of the transposed rhs tile (64 -> 66 halves) to avoid
// LDS bank conflicts when warp lanes stride through the c dimension.
constexpr int GDN_RHS_R_PAD = 2;
constexpr int GDN_RHS_C = 128;  // = max(K, V)

// A_inv is block lower-triangular: only the 10 blocks with br >= bc are ever
// read or written, so they are stored packed (row stride 16) instead of as a
// dense 64x64 fp32 tile. With the union below this keeps the whole workgroup
// under 32 KB so two of them fit per CU.
constexpr int GDN_AI_BLOCKS = 10;
constexpr int GDN_AI_STRIDE = GDN_BLOCK;

// ----- Shared-memory block-origin helpers ------------------------------------

__device__ __forceinline__ float* gdn_blk(float* base, int br, int bc) {
  return base + br * GDN_BLOCK * GDN_BT + bc * GDN_BLOCK;
}
__device__ __forceinline__ const float* gdn_blk(const float* base, int br,
                                                int bc) {
  return base + br * GDN_BLOCK * GDN_BT + bc * GDN_BLOCK;
}

// Packed origin of the lower-triangular block (br, bc) with br >= bc.
__device__ __forceinline__ int gdn_ai_id(int br, int bc) {
  return br * (br + 1) / 2 + bc;
}
__device__ __forceinline__ float* gdn_aib(float* base, int br, int bc) {
  return base + gdn_ai_id(br, bc) * (GDN_AI_STRIDE * GDN_AI_STRIDE);
}
__device__ __forceinline__ const float* gdn_aib(const float* base, int br,
                                                int bc) {
  return base + gdn_ai_id(br, bc) * (GDN_AI_STRIDE * GDN_AI_STRIDE);
}

// One element of a 16x16 fp32 matmul, fp32 FMA. Accumulator or assigner;
// negate applies sign at the final write so the value mirrors the
// reference's `-tl.dot(...)` convention.
__device__ __forceinline__ void gdn_mm16(float* Z, int ldz, const float* X,
                                         int ldx, const float* Y, int ldy,
                                         bool accumulate, bool negate,
                                         int tid) {
  const int r = tid >> 4;
  const int c = tid & 15;
  float acc = 0.0f;
#pragma unroll
  for (int m = 0; m < GDN_BLOCK; ++m) {
    acc += X[r * ldx + m] * Y[m * ldy + c];
  }
  if (negate) acc = -acc;
  if (accumulate)
    Z[r * ldz + c] += acc;
  else
    Z[r * ldz + c] = acc;
}

// ============================================================================
// Main kernel
// ============================================================================

template <bool IS_VARLEN>
__global__ void __launch_bounds__(GDN_THREADS)
    __attribute__((amdgpu_waves_per_eu(4, 8)))
    gdn_prefill_solve_wy_rdna2_kernel(
        const float* __restrict__ A,            // [B, T, H, BT] fp32 (from kkt)
        const __half* __restrict__ k,           // [B, T, Hg, K] fp16
        const __half* __restrict__ v,           // [B, T, H, V]  fp16
        const float* __restrict__ beta,         // [B, T, H] fp32
        const float* __restrict__ g,            // [B, T, H] fp32 (cumsum)
        __half* __restrict__ A_inv,             // [B, T, H, BT] fp16 out
        __half* __restrict__ w,                 // [B, T, H, K]  fp16 out
        __half* __restrict__ u,                 // [B, T, H, V]  fp16 out
        const int* __restrict__ cu_seqlens,     // [N+1] or null
        const int* __restrict__ chunk_indices,  // [NT, 2] or null
        long T, long H, long Hg) {
  const int i_tg = blockIdx.x;
  const int i_bh = blockIdx.y;
  const int i_b = i_bh / (int)H;
  const int i_h = i_bh % (int)H;

  // Resolve (bos, i_t_within_seq, T_local) -- varlen remaps the global chunk
  // index to a per-sequence local one and pulls the sequence length.
  long bos;
  int i_t;
  long T_local;
  if (IS_VARLEN) {
    const int i_n = chunk_indices[i_tg * 2];
    i_t = chunk_indices[i_tg * 2 + 1];
    bos = (long)cu_seqlens[i_n];
    T_local = (long)cu_seqlens[i_n + 1] - bos;
  } else {
    i_t = i_tg;
    bos = (long)i_b * T;
    T_local = T;
  }
  const int rows = (int)min((long)GDN_BT, T_local - (long)i_t * GDN_BT);
  const long t0 = bos + (long)i_t * GDN_BT;  // first token of this chunk
  const int hg = i_h / (int)(H / Hg);        // k-head index

  const int tid = threadIdx.x;
  const int rhs_c = tid & (GDN_RHS_C - 1);
  const int rhs_r0 = tid >> 7;

  // --------------------------------------------------------------------------
  // LDS layout
  // --------------------------------------------------------------------------
  // Phase 1 lives in p1, Phase 2 in p2. They overlap: s_A and s_Ai are both
  // dead by the time s_Aih / s_rhsT are written, so the two phases share
  // storage and the workgroup total stays under 32 KB (two per CU).
  union GdnLds {
    struct {
      float A[GDN_BT * GDN_BT];                        // raw A (fp32)
      float Ai[GDN_AI_BLOCKS * GDN_AI_STRIDE * GDN_AI_STRIDE];  // packed
      float tmp[GDN_BLOCK * GDN_BLOCK];                // Schur intermediate
    } p1;
    struct {
      __half Aih[GDN_BT * GDN_BT];                     // fp16 cast (rtne)
      __half rhsT[GDN_RHS_C * (GDN_BT + GDN_RHS_R_PAD)];
    } p2;
  };
  __shared__ GdnLds lds;
  float* const s_A = lds.p1.A;
  float* const s_Ai = lds.p1.Ai;
  float* const s_tmp = lds.p1.tmp;
  __half* const s_Aih = lds.p2.Aih;
  __half* const s_rhsT = lds.p2.rhsT;
  __shared__ float s_beta[GDN_BT];
  __shared__ float s_eg[GDN_BT];

  // --------------------------------------------------------------------------
  // Load s_A: cooperative row-major copy of the chunk's A tile.
  // OOB chunk rows (rows_valid < 64) are zero-filled, matching the
  // reference's boundary_check on the make_block_ptr load.
  // --------------------------------------------------------------------------
#pragma unroll
  for (int it = 0; it < (GDN_BT * GDN_BT) / GDN_THREADS; ++it) {
    const int idx = tid + it * GDN_THREADS;  // 0..4095
    const int r = idx >> 6;
    const int c = idx & 63;
    s_A[idx] = (r < rows) ? A[((t0 + r) * H + i_h) * GDN_BT + c] : 0.0f;
  }

  // Initialize s_Ai: zero everywhere (default for off-diag blocks); for the
  // 4 diagonal 16x16 blocks set A_inv[r][c] = -A[r][c] where r > c else 0.
#pragma unroll
  for (int it = 0; it < (GDN_BT * GDN_BT) / GDN_THREADS; ++it) {
    const int idx = tid + it * GDN_THREADS;
    const int r = idx >> 6;
    const int c = idx & 63;
    const int br = r >> 4;
    const int bc = c >> 4;
    const int lr = r & 15;
    const int lc = c & 15;
    if (bc <= br) {
      s_Ai[gdn_ai_id(br, bc) * (GDN_AI_STRIDE * GDN_AI_STRIDE) +
           lr * GDN_AI_STRIDE + lc] =
          (br == bc && lr > lc) ? -s_A[idx] : 0.0f;
    }
  }

  // Phase 2 broadcast caches (beta + exp(g)) -- computed by lanes 0..63
  // once now, reused per element in the rhs-staging loop.
  if (tid < GDN_BT) {
    s_beta[tid] = (tid < rows) ? beta[(t0 + tid) * H + i_h] : 0.0f;
    s_eg[tid] = (tid < rows) ? expf(g[(t0 + tid) * H + i_h]) : 0.0f;
  }
  __syncthreads();

  // --------------------------------------------------------------------------
  // Phase 1a -- 4 diagonal forward-substitution blocks, one warp each.
  // All four blocks are independent, so they run concurrently: warp w owns
  // block w, lane (lj, lk) with lj = lane/2 (output column) and lk = lane&1.
  // Each lane accumulates the k = lk, lk+2, ... half of the row's 16 terms
  // and one shfl_xor merges the halves. Readers and writers sit in the same
  // wavefront, so no __syncthreads is needed inside the row loop (the four
  // warps are joined by the single barrier below).
  // --------------------------------------------------------------------------
  {
    const int wb = tid >> 5;   // warp id -> diagonal block
    const int lane = tid & 31;
    if (wb < 4) {
      const int lj = lane >> 1;  // 0..15 output column
      const int lk = lane & 1;   // 0..1: half of the k range
      const int row_end = min(GDN_BLOCK, rows - wb * GDN_BLOCK);  // <= 16
      const int base = wb * GDN_BLOCK;
      const int ai_base =
          (wb * (wb + 3) / 2) * (GDN_AI_STRIDE * GDN_AI_STRIDE);

      for (int i = 2; i < row_end; ++i) {
        const float* arow = s_A + (base + i) * GDN_BT + base;
        float partial = 0.0f;
#pragma unroll
        for (int m = 0; m < GDN_BLOCK / 2; ++m) {
          const int k = lk + 2 * m;
          partial +=
              (-arow[k]) * s_Ai[ai_base + k * GDN_AI_STRIDE + lj];
        }
        partial += __shfl_xor_sync(0xffffffffffffffffULL, partial, 1);
        if (lk == 0) {
          s_Ai[ai_base + i * GDN_AI_STRIDE + lj] = -arow[lj] + partial;
        }
      }

      // Add identity to the block's diagonal (after the loop, exactly like
      // the reference). Lane (lk == 0) owns diagonal element lj.
      if (lk == 0) {
        s_Ai[ai_base + lj * GDN_AI_STRIDE + lj] += 1.0f;
      }
    }
  }
  __syncthreads();

  // --------------------------------------------------------------------------
  // Phase 1b -- 6 Schur-complement blocks (each a 16x16 fp32 chain).
  // Dot association order matches the Triton reference exactly so the
  // summation-order delta stays within the rtol budget on fp16 outputs.
  // --------------------------------------------------------------------------

  // Ai_21 = -Ai_22 @ A_21 @ Ai_11
  // Ai_21 = -Ai_22 @ A_21 @ Ai_11
  gdn_mm16(s_tmp, GDN_BLOCK, gdn_aib(s_Ai, 1, 1), GDN_AI_STRIDE,
           gdn_blk(s_A, 1, 0), GDN_BT, false, false, tid);
  __syncthreads();
  gdn_mm16(gdn_aib(s_Ai, 1, 0), GDN_AI_STRIDE, s_tmp, GDN_BLOCK,
           gdn_aib(s_Ai, 0, 0), GDN_AI_STRIDE, false, true, tid);
  __syncthreads();

  // Ai_32 = -Ai_33 @ A_32 @ Ai_22
  gdn_mm16(s_tmp, GDN_BLOCK, gdn_aib(s_Ai, 2, 2), GDN_AI_STRIDE,
           gdn_blk(s_A, 2, 1), GDN_BT, false, false, tid);
  __syncthreads();
  gdn_mm16(gdn_aib(s_Ai, 2, 1), GDN_AI_STRIDE, s_tmp, GDN_BLOCK,
           gdn_aib(s_Ai, 1, 1), GDN_AI_STRIDE, false, true, tid);
  __syncthreads();

  // Ai_43 = -Ai_44 @ A_43 @ Ai_33
  gdn_mm16(s_tmp, GDN_BLOCK, gdn_aib(s_Ai, 3, 3), GDN_AI_STRIDE,
           gdn_blk(s_A, 3, 2), GDN_BT, false, false, tid);
  __syncthreads();
  gdn_mm16(gdn_aib(s_Ai, 3, 2), GDN_AI_STRIDE, s_tmp, GDN_BLOCK,
           gdn_aib(s_Ai, 2, 2), GDN_AI_STRIDE, false, true, tid);
  __syncthreads();

  // Ai_31 = -Ai_33 @ (A_31 @ Ai_11 + A_32 @ Ai_21)
  gdn_mm16(s_tmp, GDN_BLOCK, gdn_blk(s_A, 2, 0), GDN_BT, gdn_aib(s_Ai, 0, 0),
           GDN_AI_STRIDE, false, false, tid);
  __syncthreads();
  gdn_mm16(s_tmp, GDN_BLOCK, gdn_blk(s_A, 2, 1), GDN_BT, gdn_aib(s_Ai, 1, 0),
           GDN_AI_STRIDE, true, false, tid);
  __syncthreads();
  gdn_mm16(gdn_aib(s_Ai, 2, 0), GDN_AI_STRIDE, gdn_aib(s_Ai, 2, 2),
           GDN_AI_STRIDE, s_tmp, GDN_BLOCK, false, true, tid);
  __syncthreads();

  // Ai_42 = -Ai_44 @ (A_42 @ Ai_22 + A_43 @ Ai_32)
  gdn_mm16(s_tmp, GDN_BLOCK, gdn_blk(s_A, 3, 1), GDN_BT, gdn_aib(s_Ai, 1, 1),
           GDN_AI_STRIDE, false, false, tid);
  __syncthreads();
  gdn_mm16(s_tmp, GDN_BLOCK, gdn_blk(s_A, 3, 2), GDN_BT, gdn_aib(s_Ai, 2, 1),
           GDN_AI_STRIDE, true, false, tid);
  __syncthreads();
  gdn_mm16(gdn_aib(s_Ai, 3, 1), GDN_AI_STRIDE, gdn_aib(s_Ai, 3, 3),
           GDN_AI_STRIDE, s_tmp, GDN_BLOCK, false, true, tid);
  __syncthreads();

  // Ai_41 = -Ai_44 @ (A_41 @ Ai_11 + A_42 @ Ai_21 + A_43 @ Ai_31)
  gdn_mm16(s_tmp, GDN_BLOCK, gdn_blk(s_A, 3, 0), GDN_BT, gdn_aib(s_Ai, 0, 0),
           GDN_AI_STRIDE, false, false, tid);
  __syncthreads();
  gdn_mm16(s_tmp, GDN_BLOCK, gdn_blk(s_A, 3, 1), GDN_BT, gdn_aib(s_Ai, 1, 0),
           GDN_AI_STRIDE, true, false, tid);
  __syncthreads();
  gdn_mm16(s_tmp, GDN_BLOCK, gdn_blk(s_A, 3, 2), GDN_BT, gdn_aib(s_Ai, 2, 0),
           GDN_AI_STRIDE, true, false, tid);
  __syncthreads();
  gdn_mm16(gdn_aib(s_Ai, 3, 0), GDN_AI_STRIDE, gdn_aib(s_Ai, 3, 3),
           GDN_AI_STRIDE, s_tmp, GDN_BLOCK, false, true, tid);
  __syncthreads();

  // --------------------------------------------------------------------------
  // Phase 1c -- Store A_inv to global AND cast to fp16 on-chip for Phase 2.
  // The on-chip s_Aih must be 0 for OOB rows so Phase 2 dot output is 0
  // for OOB rows (matches the reference's boundary_checked A reload).
  // --------------------------------------------------------------------------
#pragma unroll
  for (int it = 0; it < (GDN_BT * GDN_BT) / GDN_THREADS; ++it) {
    const int idx = tid + it * GDN_THREADS;
    const int r = idx >> 6;
    const int c = idx & 63;
    const int br = r >> 4;
    const int bc = c >> 4;
    // Upper blocks are structurally zero and are never stored when packed.
    const float v32 =
        (bc <= br) ? s_Ai[gdn_ai_id(br, bc) * (GDN_AI_STRIDE * GDN_AI_STRIDE) +
                          (r & 15) * GDN_AI_STRIDE + (c & 15)]
                   : 0.0f;
    const __half vh = __float2half_rn(v32);
    s_Aih[idx] = (r < rows) ? vh : __float2half_rn(0.0f);
    if (r < rows) {
      A_inv[((t0 + r) * H + i_h) * GDN_BT + c] = vh;
    }
  }
  __syncthreads();

  // --------------------------------------------------------------------------
  // Phase 2 -- recompute w and u. Two passes over the same [64, K|V] rhs
  // tile (re-staged between passes, with sync). The transposed + padded
  // tile layout enables vectorised __half2 loads on the k-axis inside the
  // V_DOT2 inner loop.
  // --------------------------------------------------------------------------
  const int t_rhs = GDN_BT * GDN_RHS_C / GDN_THREADS;  // = 32 for V=128
  for (int pass = 0; pass < 2; ++pass) {
    // Stage rhs[r][c] -> s_rhsT[c][r] (transposed, row-stride 66 halves).
#pragma unroll 4
    for (int it = 0; it < t_rhs; ++it) {
      const int r = rhs_r0 + 2 * it;
      __half val = __float2half_rn(0.0f);
      if (r < rows) {
        const __half rv =
            (pass == 0) ? v[((t0 + r) * H + i_h) * GDN_V + rhs_c]
                        : k[((t0 + r) * Hg + hg) * GDN_K + rhs_c];
        float x = __half2float(rv) * s_beta[r];
        if (pass == 1) x *= s_eg[r];
        val = __float2half_rn(x);
      }
      s_rhsT[rhs_c * (GDN_BT + GDN_RHS_R_PAD) + r] = val;
    }
    __syncthreads();

    // Dot: each thread owns two output columns (c0, c0+64) over a strip
    // of 16 contiguous rows. rg = tid / 64, c0 = tid % 64. Inner loop
    // pairs over k using V_DOT2_F32_F16 on __half2 operands.
    // s_Aih is strictly block-lower-triangular (zero for bc > br, i.e.
    // c >= (rg + 1) * 16), so pairs with 2*m >= (rg + 1) * 16 are always 0.
    // m_end is constant across the whole i-loop and warp-uniform.
    const int c0 = tid & 63;
    const int rg = tid >> 6;
    const int m_end = (rg + 1) * (GDN_BLOCK / 2);
    const int rhs_stride = GDN_BT + GDN_RHS_R_PAD;
    const int s_c0 = c0 * rhs_stride;
    const int s_c1 = (c0 + 64) * rhs_stride;
#pragma unroll 1
    for (int i = 0; i < GDN_BLOCK; ++i) {
      const int r = rg * GDN_BLOCK + i;
      const int s_r0 = r * GDN_BT;
      float acc0 = 0.0f;
      float acc1 = 0.0f;
#pragma unroll 4
      for (int m = 0; m < m_end; ++m) {
        const __half2 a2 =
            *reinterpret_cast<const __half2*>(&s_Aih[s_r0 + 2 * m]);
        const __half2 b20 =
            *reinterpret_cast<const __half2*>(&s_rhsT[s_c0 + 2 * m]);
        const __half2 b21 =
            *reinterpret_cast<const __half2*>(&s_rhsT[s_c1 + 2 * m]);
        acc0 = __builtin_amdgcn_fdot2(a2, b20, acc0, /*clamp=*/false);
        acc1 = __builtin_amdgcn_fdot2(a2, b21, acc1, /*clamp=*/false);
      }
      if (r < rows) {
        const long out_row = t0 + r;
        if (pass == 0) {
          const long base = (out_row * H + i_h) * GDN_V;
          u[base + c0] = __float2half_rn(acc0);
          u[base + c0 + 64] = __float2half_rn(acc1);
        } else {
          const long base = (out_row * H + i_h) * GDN_K;
          w[base + c0] = __float2half_rn(acc0);
          w[base + c0 + 64] = __float2half_rn(acc1);
        }
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// Phase 3 (#1): Fused KKT + solve_tril + recompute_w_u kernel.
// Eliminates global A (fp32) write/read and dead A_inv (fp16) write while
// keeping total LDS at 27.75 KiB (< 32 KiB -> 2 WGs/CU).
// ============================================================================

constexpr int KKT_KH = 64;
constexpr int KKT_KP = KKT_KH + 2;

__device__ __forceinline__ unsigned kkt_ld2(const __half* p) {
  return *reinterpret_cast<const unsigned*>(p);
}

__device__ __forceinline__ unsigned kkt_scale2(float beta, unsigned raw) {
  const __half2 h = *reinterpret_cast<const __half2*>(&raw);
  const __half2 out =
      __halves2half2(__float2half_rn(beta * __half2float(__low2half(h))),
                     __float2half_rn(beta * __half2float(__high2half(h))));
  return *reinterpret_cast<const unsigned*>(&out);
}

__device__ __forceinline__ float kkt_dot2(unsigned a, unsigned b, float acc) {
#if defined(__gfx1200__) || defined(__gfx1201__)
  asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
#else
  asm("v_dot2c_f32_f16 %0, %1, %2" : "+v"(acc) : "v"(a), "v"(b));
#endif
  return acc;
}

template <bool IS_VARLEN>
__global__ void __launch_bounds__(GDN_THREADS)
    __attribute__((amdgpu_waves_per_eu(4, 8)))
    gdn_prefill_kkt_solve_wy_rdna2_kernel(
        const __half* __restrict__ k,           // [B, T, Hg, K] fp16
        const __half* __restrict__ v,           // [B, T, H, V]  fp16
        const float* __restrict__ beta,         // [B, T, H] fp32
        const float* __restrict__ g,            // [B, T, H] fp32 (cumsum)
        __half* __restrict__ w,                 // [B, T, H, K]  fp16 out
        __half* __restrict__ u,                 // [B, T, H, V]  fp16 out
        const int* __restrict__ cu_seqlens,     // [N+1] or null
        const int* __restrict__ chunk_indices,  // [NT, 2] or null
        long T, long H, long Hg) {
  const int i_tg = blockIdx.x;
  const int i_bh = blockIdx.y;
  const int i_b = i_bh / (int)H;
  const int i_h = i_bh % (int)H;

  long bos;
  int i_t;
  long T_local;
  if (IS_VARLEN) {
    const int i_n = chunk_indices[i_tg * 2];
    i_t = chunk_indices[i_tg * 2 + 1];
    bos = (long)cu_seqlens[i_n];
    T_local = (long)cu_seqlens[i_n + 1] - bos;
  } else {
    i_t = i_tg;
    bos = (long)i_b * T;
    T_local = T;
  }
  const int rows = (int)min((long)GDN_BT, T_local - (long)i_t * GDN_BT);
  const long t0 = bos + (long)i_t * GDN_BT;
  const int hg = i_h / (int)(H / Hg);

  const int tid = threadIdx.x;
  const int rhs_c = tid & (GDN_RHS_C - 1);
  const int rhs_r0 = tid >> 7;

  union GdnKktLds {
    struct {
      __half s_k[GDN_BT * KKT_KP];
      __half s_kb[GDN_BT * KKT_KP];
    } p0;
    struct {
      float A[GDN_BT * GDN_BT];
      float Ai[GDN_AI_BLOCKS * GDN_AI_STRIDE * GDN_AI_STRIDE];
      float tmp[GDN_BLOCK * GDN_BLOCK];
    } p1;
    struct {
      __half Aih[GDN_BT * GDN_BT];
      __half rhsT[GDN_RHS_C * (GDN_BT + GDN_RHS_R_PAD)];
    } p2;
  };
  __shared__ GdnKktLds lds;
  __shared__ float s_beta[GDN_BT];
  __shared__ float s_g[GDN_BT];
  __shared__ float s_eg[GDN_BT];

  if (tid < GDN_BT) {
    const bool ok = (tid < rows);
    const long off = (t0 + tid) * H + i_h;
    s_beta[tid] = ok ? beta[off] : 0.0f;
    const float gv = ok ? g[off] : 0.0f;
    s_g[tid] = gv;
    s_eg[tid] = ok ? expf(gv) : 0.0f;
  }
  __syncthreads();

  // --------------------------------------------------------------------------
  // Phase 0 -- KKT: A[i, j] = beta[i] * exp(g[i] - g[j]) * (k[i] . k[j])
  // Strictly lower-triangular (i > j), computed directly into lds.p1.A.
  // --------------------------------------------------------------------------
  {
    const bool active = (tid < 136);
    int row_tile = 0, col_tile = 0;
    if (active) {
      row_tile = (int)((sqrtf(8.0f * (float)tid + 1.0f) - 1.0f) * 0.5f);
      while ((row_tile + 1) * (row_tile + 2) / 2 <= tid) ++row_tile;
      while (row_tile * (row_tile + 1) / 2 > tid) --row_tile;
      col_tile = tid - row_tile * (row_tile + 1) / 2;
    }
    const int i0 = row_tile * 4;
    const int j0 = col_tile * 4;
    const __half* __restrict__ k_row_base =
        k + t0 * (Hg * GDN_K) + (long)hg * GDN_K;

    float acc[4][4] = {};
    for (int kh = 0; kh < GDN_K; kh += KKT_KH) {
      // 64 rows * 8 int4 chunks = 512 chunks across 256 threads (2 each).
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int chunk = tid + it * GDN_THREADS;
        const int row = chunk >> 3;
        const int col = (chunk & 7) << 3;
        __half* dk = lds.p0.s_k + row * KKT_KP + col;
        __half* dkb = lds.p0.s_kb + row * KKT_KP + col;
        if (row < rows) {
          const float bval = s_beta[row];
          const int4 v_raw = *reinterpret_cast<const int4*>(
              k_row_base + (long)row * (Hg * GDN_K) + kh + col);
          const unsigned* u_raw = reinterpret_cast<const unsigned*>(&v_raw);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            *reinterpret_cast<unsigned*>(dk + 2 * q) = u_raw[q];
            *reinterpret_cast<unsigned*>(dkb + 2 * q) =
                kkt_scale2(bval, u_raw[q]);
          }
        } else {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            *reinterpret_cast<unsigned*>(dk + 2 * q) = 0u;
            *reinterpret_cast<unsigned*>(dkb + 2 * q) = 0u;
          }
        }
      }
      __syncthreads();

      if (active) {
#pragma unroll 8
        for (int kk = 0; kk < KKT_KH; kk += 2) {
          unsigned k_col[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            k_col[m] = kkt_ld2(&lds.p0.s_k[(j0 + m) * KKT_KP + kk]);
          }
#pragma unroll
          for (int l = 0; l < 4; ++l) {
            const unsigned kb_row =
                kkt_ld2(&lds.p0.s_kb[(i0 + l) * KKT_KP + kk]);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              acc[l][m] = kkt_dot2(kb_row, k_col[m], acc[l][m]);
            }
          }
        }
      }
      // Barrier after both slabs: slab 0 protects p0 reload; slab 1 makes
      // lds.p0 dead before writing lds.p1.A (which aliases lds.p0).
      __syncthreads();
    }

    float* const s_A = lds.p1.A;
    if (active) {
      float g_r[4], g_c[4];
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        g_r[l] = s_g[i0 + l];
        g_c[l] = s_g[j0 + l];
      }
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const int i = i0 + l;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int j = j0 + m;
          const bool valid = (i > j) && (i < rows) && (j < rows);
          s_A[i * GDN_BT + j] =
              valid ? (acc[l][m] * expf(g_r[l] - g_c[m])) : 0.0f;
        }
      }
    } else {
      // Threads 136..255 (120 threads) zero the 120 strictly-upper 4x4 tiles.
      const int utid = tid - 136;
      int ur = (int)((sqrtf(8.0f * (float)utid + 1.0f) - 1.0f) * 0.5f);
      while ((ur + 1) * (ur + 2) / 2 <= utid) ++ur;
      while (ur * (ur + 1) / 2 > utid) --ur;
      const int uc = utid - ur * (ur + 1) / 2;
      const int ui0 = uc * 4;
      const int uj0 = (ur + 1) * 4;
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const int i = ui0 + l;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          s_A[i * GDN_BT + uj0 + m] = 0.0f;
        }
      }
    }
    __syncthreads();
  }

  float* const s_A = lds.p1.A;
  float* const s_Ai = lds.p1.Ai;
  float* const s_tmp = lds.p1.tmp;
  __half* const s_Aih = lds.p2.Aih;
  __half* const s_rhsT = lds.p2.rhsT;

  // Initialize s_Ai from s_A.
#pragma unroll
  for (int it = 0; it < (GDN_BT * GDN_BT) / GDN_THREADS; ++it) {
    const int idx = tid + it * GDN_THREADS;
    const int r = idx >> 6;
    const int c = idx & 63;
    const int br = r >> 4;
    const int bc = c >> 4;
    const int lr = r & 15;
    const int lc = c & 15;
    if (bc <= br) {
      s_Ai[gdn_ai_id(br, bc) * (GDN_AI_STRIDE * GDN_AI_STRIDE) +
           lr * GDN_AI_STRIDE + lc] = (br == bc && lr > lc) ? -s_A[idx] : 0.0f;
    }
  }
  __syncthreads();

  // Phase 1a -- 4 diagonal forward-substitution blocks.
  {
    const int wb = tid >> 5;
    const int lane = tid & 31;
    if (wb < 4) {
      const int lj = lane >> 1;
      const int lk = lane & 1;
      const int row_end = min(GDN_BLOCK, rows - wb * GDN_BLOCK);
      const int base = wb * GDN_BLOCK;
      const int ai_base = (wb * (wb + 3) / 2) * (GDN_AI_STRIDE * GDN_AI_STRIDE);

      for (int i = 2; i < row_end; ++i) {
        const float* arow = s_A + (base + i) * GDN_BT + base;
        float partial = 0.0f;
#pragma unroll
        for (int m = 0; m < GDN_BLOCK / 2; ++m) {
          const int kk = lk + 2 * m;
          partial += (-arow[kk]) * s_Ai[ai_base + kk * GDN_AI_STRIDE + lj];
        }
        partial += __shfl_xor_sync(0xffffffffffffffffULL, partial, 1);
        if (lk == 0) {
          s_Ai[ai_base + i * GDN_AI_STRIDE + lj] = -arow[lj] + partial;
        }
      }
      if (lk == 0) {
        s_Ai[ai_base + lj * GDN_AI_STRIDE + lj] += 1.0f;
      }
    }
  }
  __syncthreads();

  // Phase 1b -- 6 Schur-complement blocks.
  gdn_mm16(s_tmp, GDN_BLOCK, gdn_aib(s_Ai, 1, 1), GDN_AI_STRIDE,
           gdn_blk(s_A, 1, 0), GDN_BT, false, false, tid);
  __syncthreads();
  gdn_mm16(gdn_aib(s_Ai, 1, 0), GDN_AI_STRIDE, s_tmp, GDN_BLOCK,
           gdn_aib(s_Ai, 0, 0), GDN_AI_STRIDE, false, true, tid);
  __syncthreads();

  gdn_mm16(s_tmp, GDN_BLOCK, gdn_aib(s_Ai, 2, 2), GDN_AI_STRIDE,
           gdn_blk(s_A, 2, 1), GDN_BT, false, false, tid);
  __syncthreads();
  gdn_mm16(gdn_aib(s_Ai, 2, 1), GDN_AI_STRIDE, s_tmp, GDN_BLOCK,
           gdn_aib(s_Ai, 1, 1), GDN_AI_STRIDE, false, true, tid);
  __syncthreads();

  gdn_mm16(s_tmp, GDN_BLOCK, gdn_aib(s_Ai, 3, 3), GDN_AI_STRIDE,
           gdn_blk(s_A, 3, 2), GDN_BT, false, false, tid);
  __syncthreads();
  gdn_mm16(gdn_aib(s_Ai, 3, 2), GDN_AI_STRIDE, s_tmp, GDN_BLOCK,
           gdn_aib(s_Ai, 2, 2), GDN_AI_STRIDE, false, true, tid);
  __syncthreads();

  gdn_mm16(s_tmp, GDN_BLOCK, gdn_blk(s_A, 2, 0), GDN_BT, gdn_aib(s_Ai, 0, 0),
           GDN_AI_STRIDE, false, false, tid);
  __syncthreads();
  gdn_mm16(s_tmp, GDN_BLOCK, gdn_blk(s_A, 2, 1), GDN_BT, gdn_aib(s_Ai, 1, 0),
           GDN_AI_STRIDE, true, false, tid);
  __syncthreads();
  gdn_mm16(gdn_aib(s_Ai, 2, 0), GDN_AI_STRIDE, gdn_aib(s_Ai, 2, 2),
           GDN_AI_STRIDE, s_tmp, GDN_BLOCK, false, true, tid);
  __syncthreads();

  gdn_mm16(s_tmp, GDN_BLOCK, gdn_blk(s_A, 3, 1), GDN_BT, gdn_aib(s_Ai, 1, 1),
           GDN_AI_STRIDE, false, false, tid);
  __syncthreads();
  gdn_mm16(s_tmp, GDN_BLOCK, gdn_blk(s_A, 3, 2), GDN_BT, gdn_aib(s_Ai, 2, 1),
           GDN_AI_STRIDE, true, false, tid);
  __syncthreads();
  gdn_mm16(gdn_aib(s_Ai, 3, 1), GDN_AI_STRIDE, gdn_aib(s_Ai, 3, 3),
           GDN_AI_STRIDE, s_tmp, GDN_BLOCK, false, true, tid);
  __syncthreads();

  gdn_mm16(s_tmp, GDN_BLOCK, gdn_blk(s_A, 3, 0), GDN_BT, gdn_aib(s_Ai, 0, 0),
           GDN_AI_STRIDE, false, false, tid);
  __syncthreads();
  gdn_mm16(s_tmp, GDN_BLOCK, gdn_blk(s_A, 3, 1), GDN_BT, gdn_aib(s_Ai, 1, 0),
           GDN_AI_STRIDE, true, false, tid);
  __syncthreads();
  gdn_mm16(s_tmp, GDN_BLOCK, gdn_blk(s_A, 3, 2), GDN_BT, gdn_aib(s_Ai, 2, 0),
           GDN_AI_STRIDE, true, false, tid);
  __syncthreads();
  gdn_mm16(gdn_aib(s_Ai, 3, 0), GDN_AI_STRIDE, gdn_aib(s_Ai, 3, 3),
           GDN_AI_STRIDE, s_tmp, GDN_BLOCK, false, true, tid);
  __syncthreads();

  // Phase 1c -- Cast s_Ai -> fp16 on-chip s_Aih (no global A_inv write).
#pragma unroll
  for (int it = 0; it < (GDN_BT * GDN_BT) / GDN_THREADS; ++it) {
    const int idx = tid + it * GDN_THREADS;
    const int r = idx >> 6;
    const int c = idx & 63;
    const int br = r >> 4;
    const int bc = c >> 4;
    const float v32 =
        (bc <= br) ? s_Ai[gdn_ai_id(br, bc) * (GDN_AI_STRIDE * GDN_AI_STRIDE) +
                          (r & 15) * GDN_AI_STRIDE + (c & 15)]
                   : 0.0f;
    s_Aih[idx] = (r < rows) ? __float2half_rn(v32) : __float2half_rn(0.0f);
  }
  __syncthreads();

  // Phase 2 -- recompute u and w.
  const int t_rhs = GDN_BT * GDN_RHS_C / GDN_THREADS;
  for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 4
    for (int it = 0; it < t_rhs; ++it) {
      const int r = rhs_r0 + 2 * it;
      __half val = __float2half_rn(0.0f);
      if (r < rows) {
        const __half rv = (pass == 0) ? v[((t0 + r) * H + i_h) * GDN_V + rhs_c]
                                      : k[((t0 + r) * Hg + hg) * GDN_K + rhs_c];
        float x = __half2float(rv) * s_beta[r];
        if (pass == 1) x *= s_eg[r];
        val = __float2half_rn(x);
      }
      s_rhsT[rhs_c * (GDN_BT + GDN_RHS_R_PAD) + r] = val;
    }
    __syncthreads();

    const int c0 = tid & 63;
    const int rg = tid >> 6;
    const int m_end = (rg + 1) * (GDN_BLOCK / 2);
    const int rhs_stride = GDN_BT + GDN_RHS_R_PAD;
    const int s_c0 = c0 * rhs_stride;
    const int s_c1 = (c0 + 64) * rhs_stride;
#pragma unroll 1
    for (int i = 0; i < GDN_BLOCK; ++i) {
      const int r = rg * GDN_BLOCK + i;
      const int s_r0 = r * GDN_BT;
      float acc0 = 0.0f;
      float acc1 = 0.0f;
#pragma unroll 4
      for (int m = 0; m < m_end; ++m) {
        const __half2 a2 =
            *reinterpret_cast<const __half2*>(&s_Aih[s_r0 + 2 * m]);
        const __half2 b20 =
            *reinterpret_cast<const __half2*>(&s_rhsT[s_c0 + 2 * m]);
        const __half2 b21 =
            *reinterpret_cast<const __half2*>(&s_rhsT[s_c1 + 2 * m]);
        acc0 = __builtin_amdgcn_fdot2(a2, b20, acc0, /*clamp=*/false);
        acc1 = __builtin_amdgcn_fdot2(a2, b21, acc1, /*clamp=*/false);
      }
      if (r < rows) {
        const long out_row = t0 + r;
        if (pass == 0) {
          const long base = (out_row * H + i_h) * GDN_V;
          u[base + c0] = __float2half_rn(acc0);
          u[base + c0 + 64] = __float2half_rn(acc1);
        } else {
          const long base = (out_row * H + i_h) * GDN_K;
          w[base + c0] = __float2half_rn(acc0);
          w[base + c0 + 64] = __float2half_rn(acc1);
        }
      }
    }
    __syncthreads();
  }
}

}  // namespace

// ============================================================================
// Host wrapper -- public symbol the orchestrator registers as
// torch.ops._rocm_C.gdn_prefill_solve_wy_rdna2. torch::Tensor arguments
// for cu_seqlens / chunk_indices may be undefined (Python None) for the
// fixed-length path.
// ============================================================================

void gdn_prefill_solve_wy_rdna2(torch::Tensor A, torch::Tensor k,
                                torch::Tensor v, torch::Tensor beta,
                                torch::Tensor g, torch::Tensor A_inv,
                                torch::Tensor w, torch::Tensor u,
                                torch::Tensor cu_seqlens,
                                torch::Tensor chunk_indices) {
  TORCH_CHECK(
      A.dim() == 4 && A.is_contiguous() && A.scalar_type() == at::kFloat,
      "A must be contiguous fp32 [B, T, H, BT]");
  TORCH_CHECK(k.dim() == 4 && k.is_contiguous() && k.scalar_type() == at::kHalf,
              "k must be contiguous fp16 [B, T, Hg, K]");
  TORCH_CHECK(v.dim() == 4 && v.is_contiguous() && v.scalar_type() == at::kHalf,
              "v must be contiguous fp16 [B, T, H, V]");
  TORCH_CHECK(beta.dim() == 3 && beta.is_contiguous() &&
                  beta.scalar_type() == at::kFloat,
              "beta must be contiguous fp32 [B, T, H]");
  TORCH_CHECK(
      g.dim() == 3 && g.is_contiguous() && g.scalar_type() == at::kFloat,
      "g must be contiguous fp32 [B, T, H]");
  TORCH_CHECK(A_inv.dim() == 4 && A_inv.is_contiguous() &&
                  A_inv.scalar_type() == at::kHalf,
              "A_inv must be contiguous fp16 [B, T, H, BT]");
  TORCH_CHECK(w.dim() == 4 && w.is_contiguous() && w.scalar_type() == at::kHalf,
              "w must be contiguous fp16 [B, T, H, K]");
  TORCH_CHECK(u.dim() == 4 && u.is_contiguous() && u.scalar_type() == at::kHalf,
              "u must be contiguous fp16 [B, T, H, V]");

  const long B = A.size(0);
  const long T = A.size(1);
  const long H = A.size(2);
  const long BT = A.size(3);
  const long Hg = k.size(2);
  const long K = k.size(3);
  const long V = v.size(3);
  TORCH_CHECK(BT == GDN_BT, "BT must be 64");
  TORCH_CHECK(K == GDN_K, "K must be 128");
  TORCH_CHECK(V == GDN_V, "V must be 128");
  TORCH_CHECK(H % Hg == 0, "H must be divisible by Hg");

  TORCH_CHECK(k.size(0) == B && k.size(1) == T, "k shape mismatch with A");
  TORCH_CHECK(v.size(0) == B && v.size(1) == T && v.size(2) == H,
              "v shape mismatch with A");
  TORCH_CHECK(beta.size(0) == B && beta.size(1) == T && beta.size(2) == H,
              "beta shape mismatch with A");
  TORCH_CHECK(g.size(0) == B && g.size(1) == T && g.size(2) == H,
              "g shape mismatch with A");
  TORCH_CHECK(A_inv.size(0) == B && A_inv.size(1) == T && A_inv.size(2) == H &&
                  A_inv.size(3) == BT,
              "A_inv shape mismatch");
  TORCH_CHECK(
      w.size(0) == B && w.size(1) == T && w.size(2) == H && w.size(3) == K,
      "w shape mismatch");
  TORCH_CHECK(
      u.size(0) == B && u.size(1) == T && u.size(2) == H && u.size(3) == V,
      "u shape mismatch");

  const bool is_varlen = cu_seqlens.defined();
  TORCH_CHECK(is_varlen == chunk_indices.defined(),
              "cu_seqlens and chunk_indices must both be provided (varlen) "
              "or both be None");
  long NT;
  if (is_varlen) {
    TORCH_CHECK(B == 1,
                "varlen path requires the flattened-batch convention B == 1");
    TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.scalar_type() == at::kInt,
                "cu_seqlens must be int32 [N+1]");
    TORCH_CHECK(chunk_indices.dim() == 2 && chunk_indices.size(1) == 2 &&
                    chunk_indices.scalar_type() == at::kInt,
                "chunk_indices must be int32 [N_chunks, 2]");
    NT = chunk_indices.size(0);
  } else {
    NT = (T + GDN_BT - 1) / GDN_BT;
  }
  if (B == 0 || T == 0 || NT == 0) return;

  const at::cuda::OptionalCUDAGuard guard(A.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned int)NT, (unsigned int)(B * H));
  auto A_ptr = A.data_ptr<float>();
  auto k_ptr = reinterpret_cast<const __half*>(k.data_ptr());
  auto v_ptr = reinterpret_cast<const __half*>(v.data_ptr());
  auto beta_ptr = beta.data_ptr<float>();
  auto g_ptr = g.data_ptr<float>();
  auto Ai_ptr = reinterpret_cast<__half*>(A_inv.data_ptr());
  auto w_ptr = reinterpret_cast<__half*>(w.data_ptr());
  auto u_ptr = reinterpret_cast<__half*>(u.data_ptr());
  if (is_varlen) {
    gdn_prefill_solve_wy_rdna2_kernel<true><<<grid, GDN_THREADS, 0, stream>>>(
        A_ptr, k_ptr, v_ptr, beta_ptr, g_ptr, Ai_ptr, w_ptr, u_ptr,
        cu_seqlens.data_ptr<int>(), chunk_indices.data_ptr<int>(), T, H, Hg);
  } else {
    gdn_prefill_solve_wy_rdna2_kernel<false><<<grid, GDN_THREADS, 0, stream>>>(
        A_ptr, k_ptr, v_ptr, beta_ptr, g_ptr, Ai_ptr, w_ptr, u_ptr, nullptr,
        nullptr, T, H, Hg);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gdn_prefill_kkt_solve_wy_rdna2(torch::Tensor k, torch::Tensor v,
                                    torch::Tensor beta, torch::Tensor g,
                                    torch::Tensor w, torch::Tensor u,
                                    torch::Tensor cu_seqlens,
                                    torch::Tensor chunk_indices) {
  TORCH_CHECK(k.dim() == 4 && k.is_contiguous() && k.scalar_type() == at::kHalf,
              "k must be contiguous fp16 [B, T, Hg, K]");
  TORCH_CHECK(v.dim() == 4 && v.is_contiguous() && v.scalar_type() == at::kHalf,
              "v must be contiguous fp16 [B, T, H, V]");
  TORCH_CHECK(beta.dim() == 3 && beta.is_contiguous() &&
                  beta.scalar_type() == at::kFloat,
              "beta must be contiguous fp32 [B, T, H]");
  TORCH_CHECK(
      g.dim() == 3 && g.is_contiguous() && g.scalar_type() == at::kFloat,
      "g must be contiguous fp32 [B, T, H]");
  TORCH_CHECK(w.dim() == 4 && w.is_contiguous() && w.scalar_type() == at::kHalf,
              "w must be contiguous fp16 [B, T, H, K]");
  TORCH_CHECK(u.dim() == 4 && u.is_contiguous() && u.scalar_type() == at::kHalf,
              "u must be contiguous fp16 [B, T, H, V]");

  const long B = k.size(0);
  const long T = k.size(1);
  const long Hg = k.size(2);
  const long K = k.size(3);
  const long H = v.size(2);
  const long V = v.size(3);
  TORCH_CHECK(K == GDN_K, "K must be 128");
  TORCH_CHECK(V == GDN_V, "V must be 128");
  TORCH_CHECK(H % Hg == 0, "H must be divisible by Hg");
  TORCH_CHECK(v.size(0) == B && v.size(1) == T, "v shape mismatch");
  TORCH_CHECK(beta.size(0) == B && beta.size(1) == T && beta.size(2) == H,
              "beta shape mismatch");
  TORCH_CHECK(g.size(0) == B && g.size(1) == T && g.size(2) == H,
              "g shape mismatch");
  TORCH_CHECK(
      w.size(0) == B && w.size(1) == T && w.size(2) == H && w.size(3) == K,
      "w shape mismatch");
  TORCH_CHECK(
      u.size(0) == B && u.size(1) == T && u.size(2) == H && u.size(3) == V,
      "u shape mismatch");

  const bool is_varlen = cu_seqlens.defined();
  TORCH_CHECK(is_varlen == chunk_indices.defined(),
              "cu_seqlens and chunk_indices must both be provided (varlen) "
              "or both be None");
  long NT;
  if (is_varlen) {
    TORCH_CHECK(B == 1,
                "varlen path requires the flattened-batch convention B == 1");
    TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.scalar_type() == at::kInt,
                "cu_seqlens must be int32 [N+1]");
    TORCH_CHECK(chunk_indices.dim() == 2 && chunk_indices.size(1) == 2 &&
                    chunk_indices.scalar_type() == at::kInt,
                "chunk_indices must be int32 [N_chunks, 2]");
    NT = chunk_indices.size(0);
  } else {
    NT = (T + GDN_BT - 1) / GDN_BT;
  }
  if (B == 0 || T == 0 || NT == 0) return;

  const at::cuda::OptionalCUDAGuard guard(k.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned int)NT, (unsigned int)(B * H));
  auto k_ptr = reinterpret_cast<const __half*>(k.data_ptr());
  auto v_ptr = reinterpret_cast<const __half*>(v.data_ptr());
  auto beta_ptr = beta.data_ptr<float>();
  auto g_ptr = g.data_ptr<float>();
  auto w_ptr = reinterpret_cast<__half*>(w.data_ptr());
  auto u_ptr = reinterpret_cast<__half*>(u.data_ptr());
  if (is_varlen) {
    gdn_prefill_kkt_solve_wy_rdna2_kernel<true>
        <<<grid, GDN_THREADS, 0, stream>>>(k_ptr, v_ptr, beta_ptr, g_ptr, w_ptr,
                                           u_ptr, cu_seqlens.data_ptr<int>(),
                                           chunk_indices.data_ptr<int>(), T, H,
                                           Hg);
  } else {
    gdn_prefill_kkt_solve_wy_rdna2_kernel<false>
        <<<grid, GDN_THREADS, 0, stream>>>(k_ptr, v_ptr, beta_ptr, g_ptr, w_ptr,
                                           u_ptr, nullptr, nullptr, T, H, Hg);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// SPDX-License-Identifier: Apache-2.0
// GatedDeltaNet (GDN) fused post-conv1d prep + chunk-local cumsum kernel
// for AMD RDNA2 (gfx1030). Hand port of
//   fused_post_conv_prep (vllm/third_party/flash_linear_attention/ops/
//                         fused_gdn_prefill_post_conv.py)
// fused with
//   chunk_local_cumsum_scalar (vllm/third_party/flash_linear_attention/ops/
//                               cumsum.py, chunk_size=64, reverse=False).
//
// The V-head path of fused_post_conv_prep writes the per-(token, V-head)
// gating values g [L, HV] (fp32) and beta [L, HV] (fp32). We fold the
// per-chunk inclusive cumsum of g into the same kernel so the orchestrator
// only launches one grid for the post-conv prep + cumsum pair.
//
// Per (chunk, V-head) the V-head workgroup:
//   1. copies v [BT, V] from mixed_qkv to the v output (passthrough, fp16);
//   2. computes g [BT] (stable softplus, threshold 20) and beta [BT]
//      (fp32 sigmoid, NO fp16 round-trip) from a, b, A_log, dt_bias;
//   3. does an inclusive cumsum of g over BT in-warp (shfl_up), the result
//      is the per-chunk g_cumsum [BT] (matches cumsum.py:66-71 exactly:
//      the cumsum resets at every chunk boundary, so no inter-chunk carry);
//   4. writes g_cumsum and beta to the [L, HV] outputs.
//
// The Q/K-head workgroups just do load + L2-normalise + store, identical to
// the Triton reference (fused_gdn_prefill_post_conv.py:69-107).
//
// Workgroup = one (token-block, head). BlockT=64 (FLA_CHUNK_SIZE) tokens
// per workgroup, 128 threads = 4 warps (wave32).
//
// Thread decomposition:
//   * For Q/K load + L2norm + store and for v passthrough the BT x K tile of
//     one head is walked as 16-byte uint4 columns (16 per 256-byte token row).
//     Lane `tid` takes uint4 index `j * PREP_THREADS + tid` for
//     j = 0..PREP_U4_PER_LANE-1, i.e. token = j * 8 + tid / 16 and column
//     = (tid % 16) * 8 halves. Consecutive lanes therefore read consecutive
//     16-byte chunks, so one warp instruction covers 512 contiguous bytes
//     (8 cache lines) instead of 32 scattered rows (32 lines, which made the
//     TA the bottleneck at 95% busy). The 16 lanes holding one token form the
//     L2 reduction group and stay inside one warp (16 divides 32).
//   * For the V-head gating/cumsum, lanes 0..63 each own one token of the
//     chunk (scan_tok = lane). The 64-wide inclusive scan is a
//     2-warp scan: warp-local shfl_up + cross-warp carry via 1-element LDS.
//
// fp16 inputs, fp32 intermediates, fp32 g/beta outputs. expf/log1pf only.

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace {

constexpr int PREP_BT = 64;            // FLA_CHUNK_SIZE
constexpr int PREP_THREADS = 128;      // 4 warps (wave32) x 32 lanes
// One MV=128 head row is 256 bytes = 16 uint4 columns.
constexpr int PREP_U4_PER_TOK = 16;
constexpr int PREP_TILE_U4 = PREP_BT * PREP_U4_PER_TOK;        // 1024
constexpr int PREP_U4_PER_LANE = PREP_TILE_U4 / PREP_THREADS;  // 8
constexpr int PREP_TOK_PER_U4_ROW = PREP_THREADS / PREP_U4_PER_TOK;  // 8
constexpr float PREP_SOFTPLUS_THRESHOLD = 20.0f;
constexpr float PREP_L2NORM_EPS = 1e-6f;

__device__ __forceinline__ uint4 gdn_ld_u4(const void* p) {
  return *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ void gdn_st_u4(void* p, uint4 v) {
  *reinterpret_cast<uint4*>(p) = v;
}

// acc + a.lo*b.lo + a.hi*b.hi in fp32 (the gfx1030 packed fp16 dot).
__device__ __forceinline__ float gdn_dot2(unsigned a, unsigned b, float acc) {
#if defined(__gfx1200__) || defined(__gfx1201__)
  asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
#else
  asm("v_dot2c_f32_f16 %0, %1, %2" : "+v"(acc) : "v"(a), "v"(b));
#endif
  return acc;
}

// Sum of squares of the 8 fp16 lanes of a uint4, accumulated in fp32.
__device__ __forceinline__ float gdn_dot8(uint4 v) {
  float s = 0.0f;
  s = gdn_dot2(v.x, v.x, s);
  s = gdn_dot2(v.y, v.y, s);
  s = gdn_dot2(v.z, v.z, s);
  s = gdn_dot2(v.w, v.w, s);
  return s;
}

// Scale the 8 fp16 lanes of a uint4 by `inv` in fp32 and round once, which is
// the arithmetic the Triton reference does (q * inv in fp32, then .to(fp16))
// and what the pre-vectorisation kernel did. Rounding `inv` to fp16 first and
// using packed __hmul2 would be one multiply cheaper per pair but costs up to
// 2 fp16 ulps on q/k, and this kernel is memory-bound, so it buys nothing.
__device__ __forceinline__ uint4 gdn_scale_u4(uint4 v, float inv) {
  const __half2* h = reinterpret_cast<const __half2*>(&v);
  uint4 r;
  __half2* o = reinterpret_cast<__half2*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(h[i]);
    o[i] = __floats2half2_rn(f.x * inv, f.y * inv);
  }
  return r;
}

__device__ __forceinline__ float gdn_to_f32(float x) { return x; }
__device__ __forceinline__ float gdn_to_f32(__half x) {
  return __half2float(x);
}

// Inclusive scan of a value across the lanes of a single warp.
__device__ __forceinline__ float warp_inclusive_scan(float x) {
  // shfl_up with delta = k adds the value from lane (lane - k) to lane.
  // delta = 1, 2, 4, 8, 16 covers a 32-wide inclusive scan.
  // Guard the addition: lane < delta means the source is out of range (self-add
  // without the guard produces 32x inflation for lane 0, 16x for lane 1, etc.)
  const int lane = threadIdx.x & 31;
  float n;
  n = __shfl_up_sync(0xffffffffffffffffULL, x, 1);
  if (lane >= 1) x += n;
  n = __shfl_up_sync(0xffffffffffffffffULL, x, 2);
  if (lane >= 2) x += n;
  n = __shfl_up_sync(0xffffffffffffffffULL, x, 4);
  if (lane >= 4) x += n;
  n = __shfl_up_sync(0xffffffffffffffffULL, x, 8);
  if (lane >= 8) x += n;
  n = __shfl_up_sync(0xffffffffffffffffULL, x, 16);
  if (lane >= 16) x += n;
  return x;
}

template <bool IS_VARLEN, typename AT, typename DT>
__global__ void __launch_bounds__(PREP_THREADS)
    gdn_prefill_prep_rdna2_kernel(
        const __half* __restrict__ mixed_qkv,  // [L, qkv_dim]
        const __half* __restrict__ a,          // [L, HV]
        const __half* __restrict__ b,          // [L, HV]
        const AT* __restrict__ A_log,          // [HV]
        const DT* __restrict__ dt_bias,        // [HV]
        __half* __restrict__ q,                // [L, H, K]
        __half* __restrict__ k_out,            // [L, H, K]
        __half* __restrict__ v,                // [L, HV, V]
        float* __restrict__ g_cumsum,          // [L, HV]
        float* __restrict__ beta,              // [L, HV]
        long stride_x_tok,                     // = qkv_dim
        long stride_a_tok,                     // = HV
        long stride_b_tok,                     // = HV
        long stride_q_tok,                     // = H * K
        long stride_k_tok,                     // = H * K
        long stride_v_tok,                     // = HV * V
        long L, long H, long HV,
        const int* __restrict__ cu_seqlens,     // [N+1] or null
        const int* __restrict__ chunk_indices,  // [NT, 2] or null
        long NT                                 // = chunk_indices.size(0)
                                                //   or ceil(L, PREP_BT)
    ) {
  // 1-element LDS carry for the cross-warp portion of the 64-wide cumsum.
  // Used in the V-head path only; harmless in the Q/K path.
  __shared__ float s_scan_carry;

  // blockIdx.x is the HEAD and blockIdx.y the chunk: the 16 head workgroups of
  // one chunk then launch together and between them cover a full 5120-byte
  // mixed_qkv row, so the DRAM stream stays dense. With the transpose (chunk
  // fastest) each workgroup pulled a 256-byte slice out of 64 rows 5120 bytes
  // apart and the accesses of neighbouring workgroups never met: 16k went from
  // 1089 us to 411 us purely by swapping the two grid dimensions.
  const int i_tb = blockIdx.y;    // chunk index within the flattened batch
  const int i_head = blockIdx.x;  // head index: [0, H) = Q/K path,
                                  //               [H, H+HV) = V+gating path

  const int tid = threadIdx.x;
  // ---- Coalesced tile decomposition (Q/K and v use the same one) ----
  // uint4 column inside the 256-byte token row, and the token sub-index.
  const int u4_col = tid & (PREP_U4_PER_TOK - 1);  // 0..15
  const int tok_sel = tid >> 4;                    // 0..7
  const int col = u4_col * 8;                      // half offset inside the row

  // For g/beta/cumsum (one lane per token, lanes 0..63 only):
  const int scan_tok = tid;  // 0..63; meaningful only when is_scan_lane
  const bool is_scan_lane = (tid < 64);

  // ---- Resolve the (eos, t_global_base) for this chunk. ----
  long eos;            // token offset of the sequence end (exclusive)
  long t_global_base;  // absolute token index of the first token in chunk
  if (IS_VARLEN) {
    const int i_n = chunk_indices[i_tb * 2];
    const int i_t = chunk_indices[i_tb * 2 + 1];
    const long bos = (long)cu_seqlens[i_n];
    eos = (long)cu_seqlens[i_n + 1];
    t_global_base = bos + (long)i_t * PREP_BT;
  } else {
    eos = L;
    t_global_base = (long)i_tb * PREP_BT;
  }
  const long t_remaining = eos - t_global_base;
  const int t_chunk = (t_remaining < PREP_BT) ? (int)t_remaining : PREP_BT;

  // Absolute token index this lane touches at step j (union of the two paths).
  const long in_row_base = t_global_base * stride_x_tok + col;

  if (i_head < H) {
    // ============ Q/K path ============
    const int i_h = i_head;
    const long HK = H * 128;
    const long q_in_off = in_row_base + (long)i_h * 128;
    const long k_in_off = in_row_base + HK + (long)i_h * 128;

    // Load the whole tile first (16 independent 16-byte loads) so the L2
    // reduction below is not serialised behind memory.
    uint4 q_local[PREP_U4_PER_LANE];
    uint4 k_local[PREP_U4_PER_LANE];
#pragma unroll
    for (int j = 0; j < PREP_U4_PER_LANE; ++j) {
      const int tok = j * PREP_TOK_PER_U4_ROW + tok_sel;
      if (tok < t_chunk) {
        const long row = tok * stride_x_tok;
        q_local[j] = gdn_ld_u4(&mixed_qkv[q_in_off + row]);
        k_local[j] = gdn_ld_u4(&mixed_qkv[k_in_off + row]);
      } else {
        q_local[j] = make_uint4(0, 0, 0, 0);
        k_local[j] = make_uint4(0, 0, 0, 0);
      }
    }

    // L2 norm over K=128. The 16 lanes sharing a token hold its 128 halves,
    // so a 16-wide shfl_xor butterfly (deltas 1,2,4,8 -- never crossing the
    // 16-lane group) gives every lane the full-K sum. rsqrtf is the hardware
    // reciprocal-square-root (one instruction) and the output is fp16, so the
    // approximation is far inside its precision.
    float q_scale[PREP_U4_PER_LANE];
    float k_scale[PREP_U4_PER_LANE];
#pragma unroll
    for (int j = 0; j < PREP_U4_PER_LANE; ++j) {
      float sq = gdn_dot8(q_local[j]);
      float sk = gdn_dot8(k_local[j]);
      sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, 1);
      sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, 2);
      sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, 4);
      sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, 8);
      sk += __shfl_xor_sync(0xffffffffffffffffULL, sk, 1);
      sk += __shfl_xor_sync(0xffffffffffffffffULL, sk, 2);
      sk += __shfl_xor_sync(0xffffffffffffffffULL, sk, 4);
      sk += __shfl_xor_sync(0xffffffffffffffffULL, sk, 8);
      q_scale[j] = rsqrtf(sq + PREP_L2NORM_EPS);
      k_scale[j] = rsqrtf(sk + PREP_L2NORM_EPS);
    }

#pragma unroll
    for (int j = 0; j < PREP_U4_PER_LANE; ++j) {
      const int tok = j * PREP_TOK_PER_U4_ROW + tok_sel;
      if (tok < t_chunk) {
        const long t_abs = t_global_base + tok;
        gdn_st_u4(&q[t_abs * stride_q_tok + (long)i_h * 128 + col],
                  gdn_scale_u4(q_local[j], q_scale[j]));
        gdn_st_u4(&k_out[t_abs * stride_k_tok + (long)i_h * 128 + col],
                  gdn_scale_u4(k_local[j], k_scale[j]));
      }
    }
  } else {
    // ============ V + gating + cumsum path ============
    const int i_hv = i_head - H;
    const long HK = H * 128;
    const long V_OFFSET = 2 * HK;

    // ---- v passthrough (all 128 threads, same coalesced tile walk) ----
    const long v_in_off = in_row_base + V_OFFSET + (long)i_hv * 128;
    const long v_out_col = (long)i_hv * 128 + col;
#pragma unroll
    for (int j = 0; j < PREP_U4_PER_LANE; ++j) {
      const int tok = j * PREP_TOK_PER_U4_ROW + tok_sel;
      if (tok < t_chunk) {
        const long t_abs = t_global_base + tok;
        gdn_st_u4(&v[t_abs * stride_v_tok + v_out_col],
                  gdn_ld_u4(&mixed_qkv[v_in_off + tok * stride_x_tok]));
      }
    }

    // ---- g, beta, and per-chunk cumsum of g ----
    // Lanes 0..63 each own one token of the chunk (scan_tok = tid).
    float g_val = 0.0f;  // default 0 for out-of-bound tokens (cumsum-safe)
    float b_val = 0.0f;
    if (is_scan_lane) {
      const bool tok_valid = (scan_tok < t_chunk);
      const long t_abs_scan = t_global_base + (long)scan_tok;
      const long a_off = t_abs_scan * stride_a_tok + i_hv;
      const long b_off = t_abs_scan * stride_b_tok + i_hv;
      const float a_raw = tok_valid ? __half2float(a[a_off]) : 0.0f;
      b_val = tok_valid ? __half2float(b[b_off]) : 0.0f;
      const float A_log_val = gdn_to_f32(A_log[i_hv]);
      const float dt_bias_val = gdn_to_f32(dt_bias[i_hv]);

      // Stable softplus: x > 0 ? x + log(1+exp(-x)) : log(1+exp(x))
      // Threshold 20: above that log(1+exp(-x)) underflows in fp32 so the
      // branch flips to sp = x (the textbook numerical identity that
      // matches the Triton reference's tl.where).
      const float x = a_raw + dt_bias_val;
      float sp;
      if (x <= PREP_SOFTPLUS_THRESHOLD) {
        sp = (x > 0.0f) ? (x + log1pf(expf(-x))) : log1pf(expf(x));
      } else {
        sp = x;
      }
      // g = -exp(A_log) * sp
      g_val = -expf(A_log_val) * sp;
    }

    // Inclusive cumsum over the 64-element chunk held by lanes 0..63.
    // Phase 1: warp-local scan within each of the first two warps.
    float local_scan = 0.0f;
    if (is_scan_lane) {
      local_scan = warp_inclusive_scan(g_val);
    }
    // Phase 2: cross-warp carry via LDS. Lane 31 of warp 0 has the total
    // of warp 0; warp 1 (lanes 32..63) adds it to every element.
    if (tid == 31) {
      s_scan_carry = local_scan;
    }
    __syncthreads();  // ALL 128 threads must reach this barrier
    float cum = 0.0f;
    if (is_scan_lane) {
      cum = (tid < 32) ? local_scan : (local_scan + s_scan_carry);
    }
    __syncthreads();  // before any thread reuses s_scan_carry (defensive)

    // ---- Store g_cumsum and beta ----
    if (is_scan_lane) {
      const bool tok_valid = (scan_tok < t_chunk);
      if (tok_valid) {
        const long t_abs_scan = t_global_base + (long)scan_tok;
        const long gb_off = t_abs_scan * HV + i_hv;
        g_cumsum[gb_off] = cum;
        // fp32 sigmoid (NO fp16 round-trip — decode rounds, prefill must not).
        const float beta_val = 1.0f / (1.0f + expf(-b_val));
        beta[gb_off] = beta_val;
      }
    }
  }
}

// ============================================================================
// Phase 3 (#1): Fused causal_conv1d_fwd (width=4) + gdn_prefill_prep kernel.
// Eliminates the [L, qkv_dim] fp16 conv_output VRAM roundtrip (21 MB/layer at
// L=2048), replaces scalar 2-byte conv1d loads/stores with coalesced 16-byte
// uint4 operations, and performs race-free conv_state writeback in chunk i_t=0.
// ============================================================================

__device__ __forceinline__ uint4
gdn_load_state_u4(const __half* __restrict__ conv_state, int slot, int c0,
                  int tap_t, int64_t stride_seq, int64_t stride_dim,
                  int64_t stride_tok, bool vec_state) {
  const __half* p = conv_state + (int64_t)slot * stride_seq +
                    (int64_t)tap_t * stride_tok + (int64_t)c0 * stride_dim;
  if (vec_state) {
    return gdn_ld_u4(p);
  }
  uint4 out;
  __half* h = reinterpret_cast<__half*>(&out);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    h[i] = p[(int64_t)i * stride_dim];
  }
  return out;
}

__device__ __forceinline__ void gdn_store_state_u4(
    __half* __restrict__ conv_state, int slot, int c0, int tap_t,
    int64_t stride_seq, int64_t stride_dim, int64_t stride_tok, bool vec_state,
    uint4 v) {
  __half* p = conv_state + (int64_t)slot * stride_seq +
              (int64_t)tap_t * stride_tok + (int64_t)c0 * stride_dim;
  if (vec_state) {
    gdn_st_u4(p, v);
    return;
  }
  const __half* h = reinterpret_cast<const __half*>(&v);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    p[(int64_t)i * stride_dim] = h[i];
  }
}

template <typename AT, typename DT>
__global__ void __launch_bounds__(PREP_THREADS)
    gdn_prefill_conv_prep_rdna2_kernel(
        const __half* __restrict__ x,       // [L, qkv_dim] fp16
        const __half* __restrict__ conv_w,  // [qkv_dim, 4] fp16
        const __half* __restrict__ conv_b,  // [qkv_dim] fp16 or nullptr
        __half* __restrict__ conv_state,    // [slots, qkv_dim, state_len]
        const __half* __restrict__ a,       // [L, HV] fp16
        const __half* __restrict__ b,       // [L, HV] fp16
        const AT* __restrict__ A_log,       // [HV]
        const DT* __restrict__ dt_bias,     // [HV]
        __half* __restrict__ q,             // [L, H, 128]
        __half* __restrict__ k_out,         // [L, H, 128]
        __half* __restrict__ v,             // [L, HV, 128]
        float* __restrict__ g_cumsum,       // [L, HV]
        float* __restrict__ beta,           // [L, HV]
        int64_t stride_x_tok, int64_t stride_a_tok, int64_t stride_b_tok,
        int64_t stride_q_tok, int64_t stride_k_tok, int64_t stride_v_tok,
        int64_t stride_istate_seq, int64_t stride_istate_dim,
        int64_t stride_istate_tok, int64_t stride_cache_indices,
        int num_cache_lines, long H, long HV,
        const int* __restrict__ cu_seqlens,
        const int* __restrict__ chunk_indices,
        const int32_t* __restrict__ cache_indices,
        const bool* __restrict__ has_initial_state, bool silu_activation,
        int null_block_id, int pad_slot_id, bool has_null_block,
        bool vec_state) {
  // 67 rows x 16 uint4 (128 halves) = 17,152 B (< 21 KiB -> 3 WGs/CU).
  __shared__ __align__(16) uint4 s_x[PREP_BT + 3][PREP_U4_PER_TOK];
  __shared__ float s_scan_carry;

  const int i_head = blockIdx.x;
  const int i_tb = blockIdx.y;
  const int tid = threadIdx.x;
  const int u4_col = tid & (PREP_U4_PER_TOK - 1);  // 0..15
  const int tok_sel = tid >> 4;                    // 0..7
  const int col = u4_col * 8;                      // 0..120 step 8

  const int i_n = chunk_indices[i_tb * 2];
  const int i_t = chunk_indices[i_tb * 2 + 1];
  const long bos = (long)cu_seqlens[i_n];
  const long eos = (long)cu_seqlens[i_n + 1];
  const int seqlen = (int)(eos - bos);
  const int t0 = i_t * PREP_BT;
  const int t_rem = seqlen - t0;
  const int t_chunk = (t_rem < PREP_BT) ? t_rem : PREP_BT;
  if (t_chunk <= 0) return;

  const int32_t slot = cache_indices[(int64_t)i_n * stride_cache_indices];
  const bool is_null = has_null_block && (slot == null_block_id);
  const bool is_pad = (slot == pad_slot_id);
  const bool valid_slot =
      (!is_null) && (!is_pad) && (slot >= 0) && (slot < num_cache_lines);
  const bool load_init =
      valid_slot && (has_initial_state != nullptr) && has_initial_state[i_n];

  auto run_head_conv = [&](int head_col_base, bool do_l2norm, __half* dst_base,
                           int64_t dst_tok_stride, int64_t dst_head_off) {
    const int c0 = head_col_base + col;

    // 1. Load 4-tap depthwise weights for channels c0..c0+7 (4 uint4 loads).
    __half2 wt[4][4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint4 wraw = gdn_ld_u4(&conv_w[(int64_t)(c0 + 2 * p) * 4]);
      const __half2* wh = reinterpret_cast<const __half2*>(&wraw);
      wt[0][p] = __halves2half2(__low2half(wh[0]), __low2half(wh[2]));
      wt[1][p] = __halves2half2(__high2half(wh[0]), __high2half(wh[2]));
      wt[2][p] = __halves2half2(__low2half(wh[1]), __low2half(wh[3]));
      wt[3][p] = __halves2half2(__high2half(wh[1]), __high2half(wh[3]));
    }
    float2 bf[4];
    if (conv_b != nullptr) {
      const uint4 braw = gdn_ld_u4(&conv_b[c0]);
      const __half2* bh = reinterpret_cast<const __half2*>(&braw);
#pragma unroll
      for (int p = 0; p < 4; ++p) bf[p] = __half22float2(bh[p]);
    } else {
#pragma unroll
      for (int p = 0; p < 4; ++p) bf[p] = make_float2(0.0f, 0.0f);
    }

    // 2. Stage 3 history rows + t_chunk token rows into s_x[0..t_chunk+2].
    const int n_rows = t_chunk + 3;
    for (int r = tok_sel; r < n_rows; r += PREP_TOK_PER_U4_ROW) {
      const int src_t = t0 + r - 3;
      uint4 xv;
      if (is_null || is_pad) {
        xv = make_uint4(0u, 0u, 0u, 0u);
      } else if (src_t < 0) {
        xv = load_init ? gdn_load_state_u4(conv_state, slot, c0, 3 + src_t,
                                           stride_istate_seq, stride_istate_dim,
                                           stride_istate_tok, vec_state)
                       : make_uint4(0u, 0u, 0u, 0u);
      } else {
        xv = gdn_ld_u4(&x[(bos + (long)src_t) * stride_x_tok + c0]);
      }
      s_x[r][u4_col] = xv;
    }
    __syncthreads();

    // 3. Race-free conv_state writeback: chunk i_t == 0 is the sole reader and
    //    sole writer of conv_state[slot] for this head slice.
    if (i_t == 0 && valid_slot && tok_sel < 3) {
      const int dst_t = tok_sel;
      const int src_seq_t = seqlen - 3 + dst_t;
      const uint4 sv =
          (src_seq_t < t_chunk)
              ? s_x[src_seq_t + 3][u4_col]
              : gdn_ld_u4(&x[(bos + (long)src_seq_t) * stride_x_tok + c0]);
      gdn_store_state_u4(conv_state, slot, c0, dst_t, stride_istate_seq,
                         stride_istate_dim, stride_istate_tok, vec_state, sv);
    }

    // 4. Compute 4-tap FIR (+ bias + SiLU) + optional L2 norm and store.
#pragma unroll
    for (int j = 0; j < PREP_U4_PER_LANE; ++j) {
      const int tok = j * PREP_TOK_PER_U4_ROW + tok_sel;
      uint4 out_u4 = make_uint4(0u, 0u, 0u, 0u);
      if (tok < t_chunk && !is_null && !is_pad) {
        const uint4 x0 = s_x[tok + 0][u4_col];
        const uint4 x1 = s_x[tok + 1][u4_col];
        const uint4 x2 = s_x[tok + 2][u4_col];
        const uint4 x3 = s_x[tok + 3][u4_col];
        const __half2* h0 = reinterpret_cast<const __half2*>(&x0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&x1);
        const __half2* h2 = reinterpret_cast<const __half2*>(&x2);
        const __half2* h3 = reinterpret_cast<const __half2*>(&x3);
        __half2* oh = reinterpret_cast<__half2*>(&out_u4);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 f0 = __half22float2(__hmul2(wt[0][p], h0[p]));
          const float2 f1 = __half22float2(__hmul2(wt[1][p], h1[p]));
          const float2 f2 = __half22float2(__hmul2(wt[2][p], h2[p]));
          const float2 f3 = __half22float2(__hmul2(wt[3][p], h3[p]));
          float ax = bf[p].x + f0.x + f1.x + f2.x + f3.x;
          float ay = bf[p].y + f0.y + f1.y + f2.y + f3.y;
          if (silu_activation) {
            ax = ax / (1.0f + __expf(-ax));
            ay = ay / (1.0f + __expf(-ay));
          }
          oh[p] = __floats2half2_rn(ax, ay);
        }
      }
      if (do_l2norm) {
        float sq = gdn_dot8(out_u4);
        sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, 1);
        sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, 2);
        sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, 4);
        sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, 8);
        const float inv = rsqrtf(sq + PREP_L2NORM_EPS);
        if (tok < t_chunk) {
          const long t_abs = bos + (long)(t0 + tok);
          gdn_st_u4(&dst_base[t_abs * dst_tok_stride + dst_head_off + col],
                    gdn_scale_u4(out_u4, inv));
        }
      } else if (tok < t_chunk) {
        const long t_abs = bos + (long)(t0 + tok);
        gdn_st_u4(&dst_base[t_abs * dst_tok_stride + dst_head_off + col],
                  out_u4);
      }
    }
  };

  if (i_head < H) {
    const int i_h = i_head;
    run_head_conv(i_h * 128, /*do_l2norm=*/true, q, stride_q_tok,
                  (int64_t)i_h * 128);
  } else if (i_head < 2 * H) {
    const int i_h = i_head - (int)H;
    const int HK = (int)(H * 128);
    run_head_conv(HK + i_h * 128, /*do_l2norm=*/true, k_out, stride_k_tok,
                  (int64_t)i_h * 128);
  } else {
    const int i_hv = i_head - (int)(2 * H);
    const int V_OFFSET = (int)(2 * H * 128);
    run_head_conv(V_OFFSET + i_hv * 128, /*do_l2norm=*/false, v, stride_v_tok,
                  (int64_t)i_hv * 128);

    // ---- g, beta, and per-chunk cumsum of g (identical to prep kernel) ----
    const int scan_tok = tid;
    const bool is_scan_lane = (tid < 64);
    float g_val = 0.0f;
    float b_val = 0.0f;
    if (is_scan_lane) {
      const bool tok_valid = (scan_tok < t_chunk);
      const long t_abs_scan = bos + (long)(t0 + scan_tok);
      const float a_raw =
          tok_valid ? __half2float(a[t_abs_scan * stride_a_tok + i_hv]) : 0.0f;
      b_val =
          tok_valid ? __half2float(b[t_abs_scan * stride_b_tok + i_hv]) : 0.0f;
      const float A_log_val = gdn_to_f32(A_log[i_hv]);
      const float dt_bias_val = gdn_to_f32(dt_bias[i_hv]);
      const float xv = a_raw + dt_bias_val;
      float sp;
      if (xv <= PREP_SOFTPLUS_THRESHOLD) {
        sp = (xv > 0.0f) ? (xv + log1pf(expf(-xv))) : log1pf(expf(xv));
      } else {
        sp = xv;
      }
      g_val = -expf(A_log_val) * sp;
    }
    float local_scan = 0.0f;
    if (is_scan_lane) {
      local_scan = warp_inclusive_scan(g_val);
    }
    if (tid == 31) {
      s_scan_carry = local_scan;
    }
    __syncthreads();
    float cum = 0.0f;
    if (is_scan_lane) {
      cum = (tid < 32) ? local_scan : (local_scan + s_scan_carry);
    }
    if (is_scan_lane && scan_tok < t_chunk) {
      const long t_abs_scan = bos + (long)(t0 + scan_tok);
      const long gb_off = t_abs_scan * HV + i_hv;
      g_cumsum[gb_off] = cum;
      beta[gb_off] = 1.0f / (1.0f + expf(-b_val));
    }
  }
}

}  // namespace

void gdn_prefill_prep_rdna2(
    torch::Tensor mixed_qkv,        // [L, qkv_dim] fp16
    torch::Tensor a,                // [L, HV] fp16
    torch::Tensor b,                // [L, HV] fp16
    torch::Tensor A_log,            // [HV] fp32/fp16
    torch::Tensor dt_bias,          // [HV] fp32/fp16
    torch::Tensor q,                // [L, H, K] fp16 (output)
    torch::Tensor k_out,            // [L, H, K] fp16 (output)
    torch::Tensor v,                // [L, HV, V] fp16 (output)
    torch::Tensor g_cumsum,         // [L, HV] fp32 (output)
    torch::Tensor beta,             // [L, HV] fp32 (output)
    torch::Tensor cu_seqlens,       // [N+1] int32 (empty for non-varlen)
    torch::Tensor chunk_indices) {  // [NT, 2] int32 (empty for non-varlen)
  // ---- Shape / dtype validation ----
  TORCH_CHECK(mixed_qkv.dim() == 2 && mixed_qkv.stride(-1) == 1 &&
                  mixed_qkv.scalar_type() == at::kHalf,
              "mixed_qkv must be fp16 [L, qkv_dim], contiguous in last dim");
  TORCH_CHECK(a.dim() == 2 && a.stride(-1) == 1 && a.scalar_type() == at::kHalf,
              "a must be fp16 [L, HV], contiguous in last dim");
  TORCH_CHECK(b.dim() == 2 && b.stride(-1) == 1 && b.scalar_type() == at::kHalf,
              "b must be fp16 [L, HV], contiguous in last dim");
  const auto a_ty = A_log.scalar_type();
  const auto d_ty = dt_bias.scalar_type();
  TORCH_CHECK(A_log.dim() == 1 && A_log.is_contiguous() &&
                  (a_ty == at::kFloat || a_ty == at::kHalf),
              "A_log must be contiguous fp32/fp16 [HV]");
  TORCH_CHECK(dt_bias.dim() == 1 && dt_bias.is_contiguous() &&
                  (d_ty == at::kFloat || d_ty == at::kHalf),
              "dt_bias must be contiguous fp32/fp16 [HV]");
  TORCH_CHECK(q.dim() == 3 && q.stride(-1) == 1 && q.scalar_type() == at::kHalf,
              "q must be fp16 [L, H, K], contiguous in last dim");
  TORCH_CHECK(k_out.dim() == 3 && k_out.stride(-1) == 1 &&
                  k_out.scalar_type() == at::kHalf,
              "k_out must be fp16 [L, H, K], contiguous in last dim");
  TORCH_CHECK(v.dim() == 3 && v.stride(-1) == 1 && v.scalar_type() == at::kHalf,
              "v must be fp16 [L, HV, V], contiguous in last dim");
  TORCH_CHECK(g_cumsum.dim() == 2 && g_cumsum.stride(-1) == 1 &&
                  g_cumsum.scalar_type() == at::kFloat,
              "g_cumsum must be fp32 [L, HV], contiguous in last dim");
  TORCH_CHECK(beta.dim() == 2 && beta.stride(-1) == 1 &&
                  beta.scalar_type() == at::kFloat,
              "beta must be fp32 [L, HV], contiguous in last dim");

  const long L = mixed_qkv.size(0);
  const long qkv_dim = mixed_qkv.size(1);
  const long HV = a.size(1);
  const long H = q.size(1);
  const long K = q.size(2);
  const long V = v.size(2);
  TORCH_CHECK(K == 128, "gdn_prefill_prep_rdna2 requires head_k_dim == 128");
  TORCH_CHECK(V == 128, "gdn_prefill_prep_rdna2 requires head_v_dim == 128");
  TORCH_CHECK(qkv_dim == 2 * H * K + HV * V,
              "mixed_qkv last dim must equal 2*H*K + HV*V");
  TORCH_CHECK(b.size(0) == L && b.size(1) == HV, "b shape mismatch");
  TORCH_CHECK(A_log.size(0) == HV, "A_log size mismatch");
  TORCH_CHECK(dt_bias.size(0) == HV, "dt_bias size mismatch");
  TORCH_CHECK(k_out.size(0) == L && k_out.size(1) == H && k_out.size(2) == K,
              "k_out shape mismatch");
  TORCH_CHECK(v.size(0) == L && v.size(1) == HV, "v shape mismatch");
  TORCH_CHECK(g_cumsum.size(0) == L && g_cumsum.size(1) == HV,
              "g_cumsum shape mismatch");
  TORCH_CHECK(beta.size(0) == L && beta.size(1) == HV, "beta size mismatch");
  if (L == 0) return;

  const bool is_varlen = cu_seqlens.defined();
  TORCH_CHECK(is_varlen == chunk_indices.defined(),
              "cu_seqlens and chunk_indices must both be provided (varlen) "
              "or both absent");
  long NT;
  if (is_varlen) {
    TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.scalar_type() == at::kInt,
                "cu_seqlens must be int32 [N+1]");
    TORCH_CHECK(chunk_indices.dim() == 2 && chunk_indices.size(1) == 2 &&
                    chunk_indices.scalar_type() == at::kInt,
                "chunk_indices must be int32 [N_chunks, 2]");
    NT = chunk_indices.size(0);
  } else {
    NT = (L + PREP_BT - 1) / PREP_BT;
  }
  if (NT == 0) return;

  const at::cuda::OptionalCUDAGuard guard(mixed_qkv.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  // Heads on x (they vary fastest) and chunks on y, see the kernel.
  TORCH_CHECK(NT <= 65535, "gdn_prefill_prep_rdna2 requires NT <= 65535");
  dim3 grid((unsigned int)(H + HV), (unsigned int)NT);
#define PREP_LAUNCH(AT, DT, APTR, DPTR)                                        \
  gdn_prefill_prep_rdna2_kernel<false, AT, DT>                                 \
      <<<grid, PREP_THREADS, 0, stream>>>(                                     \
          reinterpret_cast<const __half*>(mixed_qkv.data_ptr()),               \
          reinterpret_cast<const __half*>(a.data_ptr()),                       \
          reinterpret_cast<const __half*>(b.data_ptr()), APTR, DPTR,           \
          reinterpret_cast<__half*>(q.data_ptr()),                             \
          reinterpret_cast<__half*>(k_out.data_ptr()),                         \
          reinterpret_cast<__half*>(v.data_ptr()), g_cumsum.data_ptr<float>(), \
          beta.data_ptr<float>(), mixed_qkv.stride(0), a.stride(0),            \
          b.stride(0), q.stride(0), k_out.stride(0), v.stride(0), L, H, HV,    \
          nullptr, nullptr, NT)
#define PREP_LAUNCH_VARLEN(AT, DT, APTR, DPTR)                                 \
  gdn_prefill_prep_rdna2_kernel<true, AT, DT>                                  \
      <<<grid, PREP_THREADS, 0, stream>>>(                                     \
          reinterpret_cast<const __half*>(mixed_qkv.data_ptr()),               \
          reinterpret_cast<const __half*>(a.data_ptr()),                       \
          reinterpret_cast<const __half*>(b.data_ptr()), APTR, DPTR,           \
          reinterpret_cast<__half*>(q.data_ptr()),                             \
          reinterpret_cast<__half*>(k_out.data_ptr()),                         \
          reinterpret_cast<__half*>(v.data_ptr()), g_cumsum.data_ptr<float>(), \
          beta.data_ptr<float>(), mixed_qkv.stride(0), a.stride(0),            \
          b.stride(0), q.stride(0), k_out.stride(0), v.stride(0), L, H, HV,    \
          cu_seqlens.data_ptr<int>(), chunk_indices.data_ptr<int>(), NT)
  if (is_varlen) {
    if (a_ty == at::kFloat && d_ty == at::kFloat) {
      PREP_LAUNCH_VARLEN(float, float, A_log.data_ptr<float>(),
                         dt_bias.data_ptr<float>());
    } else if (a_ty == at::kFloat) {
      PREP_LAUNCH_VARLEN(float, __half, A_log.data_ptr<float>(),
                         reinterpret_cast<const __half*>(dt_bias.data_ptr()));
    } else if (d_ty == at::kFloat) {
      PREP_LAUNCH_VARLEN(__half, float,
                         reinterpret_cast<const __half*>(A_log.data_ptr()),
                         dt_bias.data_ptr<float>());
    } else {
      PREP_LAUNCH_VARLEN(__half, __half,
                         reinterpret_cast<const __half*>(A_log.data_ptr()),
                         reinterpret_cast<const __half*>(dt_bias.data_ptr()));
    }
  } else {
    if (a_ty == at::kFloat && d_ty == at::kFloat) {
      PREP_LAUNCH(float, float, A_log.data_ptr<float>(),
                  dt_bias.data_ptr<float>());
    } else if (a_ty == at::kFloat) {
      PREP_LAUNCH(float, __half, A_log.data_ptr<float>(),
                  reinterpret_cast<const __half*>(dt_bias.data_ptr()));
    } else if (d_ty == at::kFloat) {
      PREP_LAUNCH(__half, float,
                  reinterpret_cast<const __half*>(A_log.data_ptr()),
                  dt_bias.data_ptr<float>());
    } else {
      PREP_LAUNCH(__half, __half,
                  reinterpret_cast<const __half*>(A_log.data_ptr()),
                  reinterpret_cast<const __half*>(dt_bias.data_ptr()));
    }
  }
#undef PREP_LAUNCH
#undef PREP_LAUNCH_VARLEN
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gdn_prefill_conv_prep_rdna2(
    torch::Tensor x, torch::Tensor conv_weight,
    c10::optional<torch::Tensor> conv_bias, torch::Tensor conv_state,
    torch::Tensor a, torch::Tensor b, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor q, torch::Tensor k_out,
    torch::Tensor v, torch::Tensor g_cumsum, torch::Tensor beta,
    torch::Tensor cu_seqlens, torch::Tensor chunk_indices,
    torch::Tensor cache_indices, c10::optional<torch::Tensor> has_initial_state,
    bool silu_activation, int64_t null_block_id, int64_t pad_slot_id) {
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.scalar_type() == at::kHalf,
              "x must be fp16 [L, qkv_dim] contiguous in last dim");
  TORCH_CHECK((x.stride(0) & 7) == 0 && (((uintptr_t)x.data_ptr()) & 15) == 0,
              "x must be 16-byte aligned with stride(0) % 8 == 0");
  TORCH_CHECK(conv_weight.dim() == 2 && conv_weight.is_contiguous() &&
                  conv_weight.scalar_type() == at::kHalf &&
                  conv_weight.size(1) == 4,
              "conv_weight must be contiguous fp16 [qkv_dim, 4]");
  TORCH_CHECK(conv_state.dim() == 3 && conv_state.scalar_type() == at::kHalf &&
                  conv_state.size(2) >= 3,
              "conv_state must be fp16 [num_lines, qkv_dim, state_len>=3]");
  TORCH_CHECK(a.dim() == 2 && a.stride(-1) == 1 && a.scalar_type() == at::kHalf,
              "a must be fp16 [L, HV]");
  TORCH_CHECK(b.dim() == 2 && b.stride(-1) == 1 && b.scalar_type() == at::kHalf,
              "b must be fp16 [L, HV]");
  const auto a_ty = A_log.scalar_type();
  const auto d_ty = dt_bias.scalar_type();
  TORCH_CHECK(A_log.dim() == 1 && A_log.is_contiguous() &&
                  (a_ty == at::kFloat || a_ty == at::kHalf),
              "A_log must be contiguous fp32/fp16 [HV]");
  TORCH_CHECK(dt_bias.dim() == 1 && dt_bias.is_contiguous() &&
                  (d_ty == at::kFloat || d_ty == at::kHalf),
              "dt_bias must be contiguous fp32/fp16 [HV]");
  TORCH_CHECK(q.dim() == 3 && q.stride(-1) == 1 && q.scalar_type() == at::kHalf,
              "q must be fp16 [L, H, 128]");
  TORCH_CHECK(k_out.dim() == 3 && k_out.stride(-1) == 1 &&
                  k_out.scalar_type() == at::kHalf,
              "k_out must be fp16 [L, H, 128]");
  TORCH_CHECK(v.dim() == 3 && v.stride(-1) == 1 && v.scalar_type() == at::kHalf,
              "v must be fp16 [L, HV, 128]");
  TORCH_CHECK(g_cumsum.dim() == 2 && g_cumsum.stride(-1) == 1 &&
                  g_cumsum.scalar_type() == at::kFloat,
              "g_cumsum must be fp32 [L, HV]");
  TORCH_CHECK(beta.dim() == 2 && beta.stride(-1) == 1 &&
                  beta.scalar_type() == at::kFloat,
              "beta must be fp32 [L, HV]");
  TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.scalar_type() == at::kInt,
              "cu_seqlens must be int32 [N+1]");
  TORCH_CHECK(chunk_indices.dim() == 2 && chunk_indices.size(1) == 2 &&
                  chunk_indices.scalar_type() == at::kInt,
              "chunk_indices must be int32 [NT, 2]");
  TORCH_CHECK(
      cache_indices.dim() == 1 && cache_indices.scalar_type() == at::kInt,
      "cache_indices must be int32 [N]");

  const long L = x.size(0);
  const long qkv_dim = x.size(1);
  const long HV = a.size(1);
  const long H = q.size(1);
  TORCH_CHECK(q.size(2) == 128 && k_out.size(2) == 128 && v.size(2) == 128,
              "gdn_prefill_conv_prep_rdna2 requires K=V=128");
  TORCH_CHECK(qkv_dim == (2 * H + HV) * 128 && conv_weight.size(0) == qkv_dim &&
                  conv_state.size(1) == qkv_dim,
              "qkv_dim shape mismatch");
  TORCH_CHECK(b.size(0) == L && b.size(1) == HV && a.size(0) == L &&
                  q.size(0) == L && k_out.size(0) == L && v.size(0) == L &&
                  g_cumsum.size(0) == L && beta.size(0) == L,
              "sequence length L mismatch");

  const long NT = chunk_indices.size(0);
  if (L == 0 || NT == 0) return;
  TORCH_CHECK(NT <= 65535, "gdn_prefill_conv_prep_rdna2 requires NT <= 65535");

  const __half* conv_b_ptr = nullptr;
  torch::Tensor conv_b_c;
  if (conv_bias.has_value() && conv_bias->defined() && conv_bias->numel() > 0) {
    TORCH_CHECK(
        conv_bias->scalar_type() == at::kHalf && conv_bias->numel() == qkv_dim,
        "conv_bias must be fp16 [qkv_dim]");
    conv_b_c = conv_bias->contiguous();
    conv_b_ptr = reinterpret_cast<const __half*>(conv_b_c.data_ptr());
  }
  const bool* has_init_ptr = nullptr;
  torch::Tensor has_init_c;
  if (has_initial_state.has_value() && has_initial_state->defined() &&
      has_initial_state->numel() > 0) {
    TORCH_CHECK(has_initial_state->scalar_type() == at::kBool,
                "has_initial_state must be bool [N]");
    has_init_c = has_initial_state->contiguous();
    has_init_ptr = has_init_c.data_ptr<bool>();
  }

  const int64_t stride_istate_seq = conv_state.stride(0);
  const int64_t stride_istate_dim = conv_state.stride(1);
  const int64_t stride_istate_tok = conv_state.stride(2);
  const bool vec_state = (stride_istate_dim == 1) &&
                         ((stride_istate_seq & 7) == 0) &&
                         ((stride_istate_tok & 7) == 0) &&
                         ((((uintptr_t)conv_state.data_ptr()) & 15) == 0);
  const bool has_null_block = (null_block_id >= 0);

  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned int)(2 * H + HV), (unsigned int)NT);

#define CONV_PREP_LAUNCH(AT, DT, APTR, DPTR)                                  \
  do {                                                                        \
    gdn_prefill_conv_prep_rdna2_kernel<AT, DT>                                \
        <<<grid, PREP_THREADS, 0, stream>>>(                                  \
            reinterpret_cast<const __half*>(x.data_ptr()),                    \
            reinterpret_cast<const __half*>(conv_weight.data_ptr()),          \
            conv_b_ptr, reinterpret_cast<__half*>(conv_state.data_ptr()),     \
            reinterpret_cast<const __half*>(a.data_ptr()),                    \
            reinterpret_cast<const __half*>(b.data_ptr()), APTR, DPTR,        \
            reinterpret_cast<__half*>(q.data_ptr()),                          \
            reinterpret_cast<__half*>(k_out.data_ptr()),                      \
            reinterpret_cast<__half*>(v.data_ptr()),                          \
            g_cumsum.data_ptr<float>(), beta.data_ptr<float>(), x.stride(0),  \
            a.stride(0), b.stride(0), q.stride(0), k_out.stride(0),           \
            v.stride(0), stride_istate_seq, stride_istate_dim,                \
            stride_istate_tok, cache_indices.stride(0),                       \
            static_cast<int>(conv_state.size(0)), H, HV,                      \
            cu_seqlens.data_ptr<int>(), chunk_indices.data_ptr<int>(),        \
            cache_indices.data_ptr<int32_t>(), has_init_ptr, silu_activation, \
            static_cast<int>(null_block_id), static_cast<int>(pad_slot_id),   \
            has_null_block, vec_state);                                       \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                                           \
  } while (0)

  if (a_ty == at::kFloat && d_ty == at::kFloat) {
    CONV_PREP_LAUNCH(float, float, A_log.data_ptr<float>(),
                     dt_bias.data_ptr<float>());
  } else if (a_ty == at::kFloat) {
    CONV_PREP_LAUNCH(float, __half, A_log.data_ptr<float>(),
                     reinterpret_cast<const __half*>(dt_bias.data_ptr()));
  } else if (d_ty == at::kFloat) {
    CONV_PREP_LAUNCH(__half, float,
                     reinterpret_cast<const __half*>(A_log.data_ptr()),
                     dt_bias.data_ptr<float>());
  } else {
    CONV_PREP_LAUNCH(__half, __half,
                     reinterpret_cast<const __half*>(A_log.data_ptr()),
                     reinterpret_cast<const __half*>(dt_bias.data_ptr()));
  }
#undef CONV_PREP_LAUNCH
}

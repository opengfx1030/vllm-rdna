// Fused hyper-connection (HC) mix for prefill (M > 8 tokens) on gfx1030.
//
// The HC mix of Qwen3.8-Flash-Next (Qwen4Exp) is, per token row m:
//
//   dai[m, :]  = xn[m, :] . W_down^T                  [HC*H] -> [R + HC + pad]
//   lora[m, k] = silu(dai[m, k] / HC)                 k < R
//   out[m, h]  = (1/HC) * sum_c sigmoid(lora[m] . W_up[c*H + h]) * xn[m, c*H +
//   h]
//
// The torch prefill path runs rocBLAS (down), a Triton silu, rocBLAS (up)
// writing the [M, HC*H] gate to memory, and a Triton gate-mix kernel reading it
// back. Two kernels here:
//
//   hc_up_mix_prefill_k  silu + up GEMM + sigmoid + gated mean in one kernel.
//       Each block owns BM tokens x BH hidden columns and computes the 4*BH
//       gate columns feeding them (rows c*H + h of W_up for the four streams),
//       so the gate exists only in registers. silu(x/HC) is applied while
//       staging dai into LDS: neither the silu output nor a contiguous lora
//       copy is materialized. Reads dai as fp16 (rocBLAS output) or fp32 (the
//       split-K accumulator below) and, for the fp32 accumulator, writes the
//       contiguous fp16 HC injection logits (columns R..R+HC of dai) the
//       caller needs, so no strided slice has to be copied afterwards.
//   gemm_tn_splitk_k     the down projection (N = 336, K = 10240) as a split-K
//       TN GEMM; its output grid is too small to fill 72 CUs without splitting
//       K. ~1.1-1.2x rocBLAS (TunableOp) at M = 512..2048, ~1.9x at M <= 128.
//       Every K slice stores its fp32 partial tile into a per-call workspace;
//       the last slice to finish a tile (arrival ticket) sums the slices in
//       ascending order and stores the final fp32 value. No atomics, no
//       zero-filled accumulator (the per-call at::zeros fill was one kernel
//       and one graph-node gap per HC mix, ~100 per decode step), and the
//       result is run-to-run deterministic.
//       The tile and the slice count depend on M: decode-sized M (<= 32) is
//       latency-bound and takes ~220 narrow blocks (BM = 32), large M one
//       block per CU.
//
// rdna_gemm_smallm runs the same kernel with an fp16 output as a dense GEMM
// for up to 32 rows (MoE router, GDN in_proj_ba, QSA projections), where
// rocBLAS needs a GSU kernel plus a reduction kernel.
//
// rdna_se_down_tile runs it as the shared expert's down projection (8 < M <=
// 32): the epilogue multiplies each row by the expert gate (SeArgs::row_scale).
//
// Both: v_dot2_f32_f16 (fp32 accumulate), wave32, a 16 (hidden/col) x TY
// (token) thread grid, LDS holding one K slab (KT = 32) in k-pair-major half2
// layout (tokens read with ds_read_b128, broadcast across the 16 column lanes),
// next slab prefetched into registers while the current one is consumed.
// Current stream, fresh outputs: CUDA-graph safe. The only persistent state is
// the arrival-ticket pool (hc_tickets below): zero between launches, one slot
// per stream, so concurrent streams and captured graphs never share tickets.
//
// Rounding matches the torch path where it stores fp16: the silu output and the
// gate (rocBLAS writes an fp16 gate) are rounded to fp16 before use.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>
#include <type_traits>

namespace {

constexpr int kHC = 4;
constexpr int kKT = 32;       // K slab (elements)
constexpr int kKP = kKT / 2;  // k-pairs per slab

__device__ __forceinline__ float sigmoid_f(float x) {
  return __builtin_amdgcn_rcpf(1.f + __expf(-x));
}

__device__ __forceinline__ half2 i8x2_to_h2(int8_t lo, int8_t hi) {
  return __floats2half2_rn(static_cast<float>(lo), static_cast<float>(hi));
}

// ---------------------------------------------------------------------------
// silu + up GEMM + sigmoid + gated mean
// ---------------------------------------------------------------------------
template <typename TA, int TY, int TM, int HH, typename TW = half>
__global__ void __launch_bounds__(TY * 16)
    hc_up_mix_prefill_k(const TA* __restrict__ dai, const int ld_dai,
                        const TW* __restrict__ w, const half* __restrict__ xn,
                        half* __restrict__ out, half* __restrict__ inj,
                        const int n_inj, const int M, const int H, const int R,
                        const half* __restrict__ w_scale = nullptr) {
  constexpr bool kI8 = std::is_same_v<TW, int8_t>;
  constexpr int kThreads = TY * 16;
  constexpr int BM = TY * TM;
  constexpr int BH = 16 * HH;
  constexpr int BN = kHC * BH;
  constexpr int SA = BM + 4;  // half2 per k-pair row; multiple of 4 (b128)
  constexpr int SB = BN + 2;  // 4*SB = 8 (mod 32): conflict-free staging
  constexpr int A_LD = BM * 4 / kThreads;  // 8-element chunks per thread
  constexpr int kWPerRow = kI8 ? 2 : 4;
  constexpr int kWElems = kI8 ? 16 : 8;
  constexpr int B_LD = (BN * kWPerRow + kThreads - 1) / kThreads;
  constexpr int A_U4 = sizeof(TA) / 2;  // uint4 per 8-element chunk
  static_assert(A_LD >= 1 && BM * 4 % kThreads == 0 && B_LD >= 1,
                "tile too small");

  __shared__ half2 As[kKP][SA];
  __shared__ half2 Bs[kKP][SB];

  const int t = threadIdx.x;
  const int tx = t % 16, ty = t / 16;
  const int h0 = blockIdx.x * BH;
  const int m0 = blockIdx.y * BM;
  const int HCH = kHC * H;

  const TA* a_src[A_LD];
  bool a_ok[A_LD];
  int a_m[A_LD], a_j[A_LD];
#pragma unroll
  for (int i = 0; i < A_LD; i++) {
    const int idx = t + kThreads * i;
    a_m[i] = idx / 4;
    a_j[i] = idx % 4;
    const int row = m0 + a_m[i];
    a_ok[i] = row < M;
    a_src[i] = dai + (size_t)(a_ok[i] ? row : 0) * ld_dai + a_j[i] * 8;
  }
  const TW* b_src[B_LD];
  bool b_in[B_LD];
  int b_n[B_LD], b_j[B_LD];
#pragma unroll
  for (int i = 0; i < B_LD; i++) {
    const int idx = t + kThreads * i;
    b_in[i] = idx < BN * kWPerRow;
    b_n[i] = idx / kWPerRow;
    b_j[i] = idx % kWPerRow;
    const int c = b_n[i] / BH, hh = b_n[i] % BH;
    b_src[i] =
        b_in[i] ? (w + (size_t)(c * H + h0 + hh) * R + b_j[i] * kWElems) : w;
  }

  uint4 ra[A_LD][A_U4], rb[B_LD];
  auto fetch = [&](int k0) {
#pragma unroll
    for (int i = 0; i < A_LD; i++)
#pragma unroll
      for (int u = 0; u < A_U4; u++)
        ra[i][u] = a_ok[i] ? reinterpret_cast<const uint4*>(a_src[i] + k0)[u]
                           : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < B_LD; i++)
      rb[i] = b_in[i] ? *reinterpret_cast<const uint4*>(b_src[i] + k0)
                      : make_uint4(0, 0, 0, 0);
  };
  auto stage = [&]() {
#pragma unroll
    for (int i = 0; i < A_LD; i++) {
#pragma unroll
      for (int q = 0; q < 4; q++) {
        float2 f;
        if constexpr (std::is_same_v<TA, half>) {
          f = __half22float2(reinterpret_cast<const half2*>(ra[i])[q]);
        } else {
          f = reinterpret_cast<const float2*>(ra[i])[q];
        }
        f.x *= (1.f / kHC);
        f.y *= (1.f / kHC);
        f.x = f.x * sigmoid_f(f.x);
        f.y = f.y * sigmoid_f(f.y);
        As[a_j[i] * 4 + q][a_m[i]] = __floats2half2_rn(f.x, f.y);
      }
    }
#pragma unroll
    for (int i = 0; i < B_LD; i++) {
      if (!b_in[i]) continue;
      if constexpr (kI8) {
        const int32_t* q = reinterpret_cast<const int32_t*>(&rb[i]);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int32_t v = q[j];
          Bs[b_j[i] * 8 + 2 * j][b_n[i]] =
              i8x2_to_h2((int8_t)(v & 0xff), (int8_t)((v >> 8) & 0xff));
          Bs[b_j[i] * 8 + 2 * j + 1][b_n[i]] = i8x2_to_h2(
              (int8_t)((v >> 16) & 0xff), (int8_t)((v >> 24) & 0xff));
        }
      } else {
        const half2* hv = reinterpret_cast<const half2*>(&rb[i]);
#pragma unroll
        for (int q = 0; q < 4; q++) Bs[b_j[i] * 4 + q][b_n[i]] = hv[q];
      }
    }
  };

  // fp32 split-K accumulator -> the contiguous fp16 injection logits (one
  // column of blocks writes them).
  if constexpr (!std::is_same_v<TA, half>) {
    if (inj != nullptr && blockIdx.x == 0) {
      for (int e = t; e < BM * n_inj; e += kThreads) {
        const int r = m0 + e / n_inj, col = e % n_inj;
        if (r < M)
          inj[(size_t)r * n_inj + col] =
              __float2half(dai[(size_t)r * ld_dai + R + col]);
      }
    }
  }

  float acc[TM][kHC][HH];
#pragma unroll
  for (int i = 0; i < TM; i++)
#pragma unroll
    for (int c = 0; c < kHC; c++)
#pragma unroll
      for (int e = 0; e < HH; e++) acc[i][c][e] = 0.f;

  fetch(0);
  for (int k0 = 0; k0 < R; k0 += kKT) {
    __syncthreads();  // previous slab fully consumed
    stage();
    __syncthreads();
    if (k0 + kKT < R) fetch(k0 + kKT);  // overlaps with the dot loop
#pragma unroll
    for (int kp = 0; kp < kKP; kp++) {
      half2 a[TM];
#pragma unroll
      for (int i = 0; i < TM; i += 4)
        *reinterpret_cast<uint4*>(&a[i]) =
            *reinterpret_cast<const uint4*>(&As[kp][ty * TM + i]);
      half2 b[kHC][HH];
#pragma unroll
      for (int c = 0; c < kHC; c++) {
        if constexpr (HH == 2) {
          *reinterpret_cast<uint2*>(&b[c][0]) =
              *reinterpret_cast<const uint2*>(&Bs[kp][c * BH + tx * 2]);
        } else {
          b[c][0] = Bs[kp][c * BH + tx];
        }
      }
#pragma unroll
      for (int i = 0; i < TM; i++)
#pragma unroll
        for (int c = 0; c < kHC; c++)
#pragma unroll
          for (int e = 0; e < HH; e++)
            acc[i][c][e] =
                __builtin_amdgcn_fdot2(a[i], b[c][e], acc[i][c][e], false);
    }
  }

  // epilogue: sigmoid(gate) * xn, mean over the HC streams
  const int h = h0 + tx * HH;
  float wsc[kHC][HH];
  if constexpr (kI8) {
#pragma unroll
    for (int c = 0; c < kHC; c++)
#pragma unroll
      for (int e = 0; e < HH; e++)
        wsc[c][e] = __half2float(w_scale[c * H + h + e]);
  }
#pragma unroll
  for (int i = 0; i < TM; i++) {
    const int row = m0 + ty * TM + i;
    if (row >= M) continue;
    const half* xr = xn + (size_t)row * HCH + h;
    float mix[HH];
#pragma unroll
    for (int e = 0; e < HH; e++) mix[e] = 0.f;
#pragma unroll
    for (int c = 0; c < kHC; c++) {
      float xv[HH];
      if constexpr (HH == 2) {
        const float2 f =
            __half22float2(*reinterpret_cast<const half2*>(xr + c * H));
        xv[0] = f.x;
        xv[1] = f.y;
      } else {
        xv[0] = __half2float(xr[c * H]);
      }
#pragma unroll
      for (int e = 0; e < HH; e++) {
        const float raw = kI8 ? (acc[i][c][e] * wsc[c][e]) : acc[i][c][e];
        const float g = __half2float(__float2half(raw));
        mix[e] += sigmoid_f(g) * xv[e];
      }
    }
    half* orow = out + (size_t)row * H + h;
    if constexpr (HH == 2) {
      *reinterpret_cast<half2*>(orow) =
          __floats2half2_rn(mix[0] * (1.f / kHC), mix[1] * (1.f / kHC));
    } else {
      orow[0] = __float2half(mix[0] * (1.f / kHC));
    }
  }
}

// ---------------------------------------------------------------------------
// split-K TN GEMM, ticketed fixed-order reduction:
//   C[m, n] = sum_k A[m, k] * B[n, k]
// grid = (N tiles, M tiles, K slices). With one slice the block stores C
// directly. With several, every slice stores its fp32 partial tile to
// ws[z][m][n]; the last slice to take a tile's ticket sums the slices in
// ascending z order into C and re-arms the ticket (tickets are zero between
// launches, see hc_tickets). C and ws need no initialization.
// ---------------------------------------------------------------------------
typedef float f4v __attribute__((ext_vector_type(4)));

// Final stores of the split-K GEMM: fp32 (HC down projection) or fp16
// (dense GEMM, rdna_gemm_smallm).
__device__ __forceinline__ void store_out(float* p, float v) { *p = v; }
__device__ __forceinline__ void store_out(half* p, float v) {
  *p = __float2half_rn(v);
}
__device__ __forceinline__ void store4(float* p, const f4v& v) {
  *reinterpret_cast<f4v*>(p) = v;
}
__device__ __forceinline__ void store4(half* p, const f4v& v) {
  const half2 lo = __floats2half2_rn(v[0], v[1]);
  const half2 hi = __floats2half2_rn(v[2], v[3]);
  uint2 u;
  u.x = *reinterpret_cast<const unsigned*>(&lo);
  u.y = *reinterpret_cast<const unsigned*>(&hi);
  *reinterpret_cast<uint2*>(p) = u;
}

// Shared-expert gate_up mode of the split-K GEMM (kSE). B is the [2I, K]
// gate_up weight: a tile (BN = 32) holds 16 gate rows and the 16 matching up
// rows, and one extra tile holds the expert-gate row (wg). The last slice to
// arrive sums the K slices and writes act = silu(gate) * up ([M, I] fp16) and
// gate = sigmoid(wg . x) ([M] fp32) instead of C.
struct SeArgs {
  const half* wg;          // [K] expert gate weights
  half* act;               // [M, I]
  float* gate;             // [M]
  int I;                   // intermediate size per rank, I % 16 == 0
  const float* row_scale;  // plain mode, one K slice: C = (A . B^T) *
                           // row_scale; null: 1
};

template <typename OutT, int TY, int TM, int NC, bool kSE = false,
          typename TW = half>
__global__ void __launch_bounds__(TY * 16)
    gemm_tn_splitk_k(const half* __restrict__ A, const int lda,
                     const TW* __restrict__ B, const int ldb,
                     OutT* __restrict__ C, float* ws, int* tickets, const int M,
                     const int N, const int K, const int k_per_split,
                     const SeArgs se,
                     const half* __restrict__ B_scale = nullptr,
                     const half* __restrict__ bias = nullptr) {
  constexpr bool kI8 = std::is_same_v<TW, int8_t>;
  constexpr int kThreads = TY * 16;
  constexpr int BM = TY * TM;
  constexpr int BN = 16 * NC;
  constexpr int SA = BM + 4;
  constexpr int SB = BN + ((2 - BN % 8) + 8) % 8;  // SB = 2 (mod 8)
  constexpr int A_LD = BM * 4 / kThreads;
  constexpr int kWPerRow = kI8 ? 2 : 4;
  constexpr int kWElems = kI8 ? 16 : 8;
  constexpr int B_LD = (BN * kWPerRow + kThreads - 1) / kThreads;
  static_assert(A_LD >= 1 && BM * 4 % kThreads == 0, "A tile");
  static_assert(!kSE || BN == 32, "shared-expert tile: 16 gate + 16 up rows");

  __shared__ half2 As[kKP][SA];
  __shared__ half2 Bs[kKP][SB];
  __shared__ int s_last;

  const int t = threadIdx.x;
  const int tx = t % 16, ty = t / 16;
  const int n0 = blockIdx.x * BN;
  const int m0 = blockIdx.y * BM;
  const int kb = blockIdx.z * k_per_split;
  const int ke = min(K, kb + k_per_split);
  const bool gate_tile = kSE && ((int)blockIdx.x >= se.I / 16);

  const half* a_src[A_LD];
  bool a_ok[A_LD];
  int a_m[A_LD], a_j[A_LD];
#pragma unroll
  for (int i = 0; i < A_LD; i++) {
    const int idx = t + kThreads * i;
    a_m[i] = idx / 4;
    a_j[i] = idx % 4;
    const int row = m0 + a_m[i];
    a_ok[i] = row < M;
    a_src[i] = A + (size_t)(a_ok[i] ? row : 0) * lda + a_j[i] * 8;
  }
  const TW* b_src[B_LD];
  bool b_ok[B_LD], b_in[B_LD];
  int b_n[B_LD], b_j[B_LD];
#pragma unroll
  for (int i = 0; i < B_LD; i++) {
    const int idx = t + kThreads * i;
    b_in[i] = idx < BN * kWPerRow;
    b_n[i] = idx / kWPerRow;
    b_j[i] = idx % kWPerRow;
    if constexpr (kSE) {
      // tile < I / 16: gate rows tn * 16 + j, then up rows I + tn * 16 + j;
      // the last tile: row 0 is the expert gate (always fp16 se.wg).
      const int tn = blockIdx.x, j = b_n[i];
      if constexpr (kI8) {
        b_ok[i] = b_in[i] && !gate_tile;
        const TW* row =
            B + (size_t)(j < 16 ? tn * 16 + j : se.I + tn * 16 + j - 16) * ldb;
        b_src[i] = (b_ok[i] ? row : B) + b_j[i] * kWElems;
      } else {
        b_ok[i] = b_in[i] && (!gate_tile || j == 0);
        const half* row =
            gate_tile
                ? se.wg
                : B + (size_t)(j < 16 ? tn * 16 + j : se.I + tn * 16 + j - 16) *
                          ldb;
        b_src[i] = (b_ok[i] ? row : B) + b_j[i] * 8;
      }
    } else {
      const int col = n0 + b_n[i];
      b_ok[i] = b_in[i] && col < N;
      b_src[i] = B + (size_t)(b_ok[i] ? col : 0) * ldb + b_j[i] * kWElems;
    }
  }

  if constexpr (kSE && kI8) {
    if (gate_tile) {
      for (int e = t; e < kKP * BN; e += kThreads)
        Bs[e / BN][e % BN] = __floats2half2_rn(0.f, 0.f);
    }
  }

  uint4 ra[A_LD], rb[B_LD];
  auto fetch = [&](int k0) {
#pragma unroll
    for (int i = 0; i < A_LD; i++)
      ra[i] = a_ok[i] ? *reinterpret_cast<const uint4*>(a_src[i] + k0)
                      : make_uint4(0, 0, 0, 0);
    if constexpr (kSE && kI8) {
      if (gate_tile) {
        rb[0] = (t < 4) ? *reinterpret_cast<const uint4*>(se.wg + k0 + t * 8)
                        : make_uint4(0, 0, 0, 0);
        return;
      }
    }
#pragma unroll
    for (int i = 0; i < B_LD; i++)
      rb[i] = b_ok[i] ? *reinterpret_cast<const uint4*>(b_src[i] + k0)
                      : make_uint4(0, 0, 0, 0);
  };
  auto stage = [&]() {
#pragma unroll
    for (int i = 0; i < A_LD; i++) {
      const half2* hv = reinterpret_cast<const half2*>(&ra[i]);
#pragma unroll
      for (int q = 0; q < 4; q++) As[a_j[i] * 4 + q][a_m[i]] = hv[q];
    }
    if constexpr (kSE && kI8) {
      if (gate_tile) {
        if (t < 4) {
          const half2* hv = reinterpret_cast<const half2*>(&rb[0]);
#pragma unroll
          for (int q = 0; q < 4; q++) Bs[t * 4 + q][0] = hv[q];
        }
        return;
      }
    }
#pragma unroll
    for (int i = 0; i < B_LD; i++) {
      if (!b_in[i]) continue;
      if constexpr (kI8) {
        const int32_t* q = reinterpret_cast<const int32_t*>(&rb[i]);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int32_t v = q[j];
          Bs[b_j[i] * 8 + 2 * j][b_n[i]] =
              i8x2_to_h2((int8_t)(v & 0xff), (int8_t)((v >> 8) & 0xff));
          Bs[b_j[i] * 8 + 2 * j + 1][b_n[i]] = i8x2_to_h2(
              (int8_t)((v >> 16) & 0xff), (int8_t)((v >> 24) & 0xff));
        }
      } else {
        const half2* hv = reinterpret_cast<const half2*>(&rb[i]);
#pragma unroll
        for (int q = 0; q < 4; q++) Bs[b_j[i] * 4 + q][b_n[i]] = hv[q];
      }
    }
  };

  float acc[TM][NC];
#pragma unroll
  for (int i = 0; i < TM; i++)
#pragma unroll
    for (int j = 0; j < NC; j++) acc[i][j] = 0.f;

  if (kb < ke) fetch(kb);
  for (int k0 = kb; k0 < ke; k0 += kKT) {
    __syncthreads();
    stage();
    __syncthreads();
    if (k0 + kKT < ke) fetch(k0 + kKT);
#pragma unroll
    for (int kp = 0; kp < kKP; kp++) {
      half2 a[TM];
#pragma unroll
      for (int i = 0; i < TM; i += 4)
        *reinterpret_cast<uint4*>(&a[i]) =
            *reinterpret_cast<const uint4*>(&As[kp][ty * TM + i]);
      half2 b[NC];
#pragma unroll
      for (int j = 0; j < NC; j++)
        b[j] = kSE ? Bs[kp][tx * NC + j] : Bs[kp][j * 16 + tx];
#pragma unroll
      for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < NC; j++)
          acc[i][j] = __builtin_amdgcn_fdot2(a[i], b[j], acc[i][j], false);
    }
  }

  if (!kSE && gridDim.z == 1) {
    // One K slice: this block owns its outputs outright.
    float wsc[NC], bv[NC];
#pragma unroll
    for (int j = 0; j < NC; j++) {
      const int col = n0 + j * 16 + tx;
      wsc[j] = (kI8 && col < N) ? __half2float(B_scale[col]) : 1.f;
      bv[j] = (bias && col < N) ? __half2float(bias[col]) : 0.f;
    }
#pragma unroll
    for (int i = 0; i < TM; i++) {
      const int row = m0 + ty * TM + i;
      if (row >= M) continue;
      const float s = se.row_scale ? se.row_scale[row] : 1.f;
#pragma unroll
      for (int j = 0; j < NC; j++) {
        const int col = n0 + j * 16 + tx;
        if (col < N) {
          float v = acc[i][j] * wsc[j] * s;
          if (bias) v += bv[j];
          store_out(C + (size_t)row * N + col, v);
        }
      }
    }
    return;
  }

  float* wz = ws + (size_t)blockIdx.z * M * N;
#pragma unroll
  for (int i = 0; i < TM; i++) {
    const int row = m0 + ty * TM + i;
    if (row >= M) continue;
#pragma unroll
    for (int j = 0; j < NC; j++) {
      const int col = n0 + (kSE ? (tx * NC + j) : (j * 16 + tx));
      if (col < N) wz[(size_t)row * N + col] = acc[i][j];
    }
  }
  // Memory ordering: each thread's partial stores precede its __threadfence()
  // (release, device scope); the fence precedes the block barrier, so thread
  // 0's ticket increment happens after every store of the block is
  // device-visible. The last block's second __threadfence() is the acquire
  // side: the other slices' partials are visible before they are read. Every
  // launched block reaches the ticket (there is no early exit), so the count
  // is exact and the last block re-arms the ticket for the next launch.
  __threadfence();
  __syncthreads();
  const int tile = blockIdx.y * gridDim.x + blockIdx.x;
  if (t == 0) s_last = atomicAdd(tickets + tile, 1) == (int)gridDim.z - 1;
  __syncthreads();
  if (!s_last) return;
  __threadfence();

  // Ascending-z sum of one f4v column group, 16 bytes per thread-step. N % 4
  // == 0 and n0 % 16 == 0, so every row segment of the tile is a whole number
  // of aligned f4v.
  const int gz = gridDim.z;
  const int rows = min(BM, M - m0);
  const size_t zs = (size_t)M * N / 4;  // slice stride in f4v
  auto slice_sum = [&](const f4v* p) {
    f4v sum = {0.f, 0.f, 0.f, 0.f};
    int z = 0;
    for (; z + 8 <= gz; z += 8) {
      f4v v[8];
#pragma unroll
      for (int u = 0; u < 8; u++)
        v[u] = __builtin_nontemporal_load(p + (size_t)(z + u) * zs);
#pragma unroll
      for (int u = 0; u < 8; u++) sum += v[u];
    }
    for (; z < gz; z++) sum += __builtin_nontemporal_load(p + (size_t)z * zs);
    return sum;
  };
  if constexpr (kSE) {
    // One thread per (row, 4 act columns); the gate tile needs one per row.
    const int tn = blockIdx.x;
    for (int e = t; e < rows * 4; e += kThreads) {
      const int r = e >> 2, q = e & 3;
      if (gate_tile && q != 0) continue;
      const f4v* pg = reinterpret_cast<const f4v*>(ws) +
                      ((size_t)(m0 + r) * N + n0) / 4 + q;
      f4v g = slice_sum(pg);
      if (gate_tile) {
        se.gate[m0 + r] = 1.f / (1.f + __expf(-g[0]));
      } else {
        f4v u = slice_sum(pg + 4);  // the up columns follow the gate's 16
        if constexpr (kI8) {
          const int col_g = tn * 16 + 4 * q;
          const int col_u = se.I + col_g;
          const float2 sg01 =
              __half22float2(*reinterpret_cast<const half2*>(B_scale + col_g));
          const float2 sg23 = __half22float2(
              *reinterpret_cast<const half2*>(B_scale + col_g + 2));
          const float2 su01 =
              __half22float2(*reinterpret_cast<const half2*>(B_scale + col_u));
          const float2 su23 = __half22float2(
              *reinterpret_cast<const half2*>(B_scale + col_u + 2));
          g[0] *= sg01.x;
          g[1] *= sg01.y;
          g[2] *= sg23.x;
          g[3] *= sg23.y;
          u[0] *= su01.x;
          u[1] *= su01.y;
          u[2] *= su23.x;
          u[3] *= su23.y;
        }
        f4v a;
#pragma unroll
        for (int k = 0; k < 4; k++) a[k] = g[k] / (1.f + __expf(-g[k])) * u[k];
        store4(se.act + (size_t)(m0 + r) * se.I + tn * 16 + 4 * q, a);
      }
    }
  } else {
    const int c4n = min(BN, N - n0) / 4;
    for (int e = t; e < rows * c4n; e += kThreads) {
      const int r = e / c4n, c4 = e - r * c4n;
      const int col0 = n0 + 4 * c4;
      f4v sum = slice_sum(reinterpret_cast<const f4v*>(ws) +
                          ((size_t)(m0 + r) * N + n0) / 4 + c4);
      if constexpr (kI8) {
        const float2 s01 =
            __half22float2(*reinterpret_cast<const half2*>(B_scale + col0));
        const float2 s23 =
            __half22float2(*reinterpret_cast<const half2*>(B_scale + col0 + 2));
        sum[0] *= s01.x;
        sum[1] *= s01.y;
        sum[2] *= s23.x;
        sum[3] *= s23.y;
      }
      if (bias) {
        const float2 b01 =
            __half22float2(*reinterpret_cast<const half2*>(bias + col0));
        const float2 b23 =
            __half22float2(*reinterpret_cast<const half2*>(bias + col0 + 2));
        sum[0] += b01.x;
        sum[1] += b01.y;
        sum[2] += b23.x;
        sum[3] += b23.y;
      }
      store4(C + (size_t)(m0 + r) * N + col0, sum);
    }
  }
  if (t == 0) tickets[tile] = 0;
}

// kernel launches live in plain template functions (hipify mangles <<<>>>
// inside macros)
template <typename TA, int TY, int TM, int HH, typename TW = half>
void launch_up_mix(cudaStream_t st, const TA* dai, int ld, const TW* w,
                   const half* xn, half* out, half* inj, int n_inj, int M,
                   int H, int R, const half* w_scale = nullptr) {
  constexpr int BM = TY * TM, BH = 16 * HH;
  const dim3 grid(H / BH, (M + BM - 1) / BM);
  hc_up_mix_prefill_k<TA, TY, TM, HH, TW><<<grid, TY * 16, 0, st>>>(
      dai, ld, w, xn, out, inj, n_inj, M, H, R, w_scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename TA, typename TW = half>
void dispatch_up_mix(cudaStream_t st, const TA* dai, int ld, const TW* w,
                     const half* xn, half* out, half* inj, int n_inj, int M,
                     int H, int R, const half* w_scale = nullptr) {
  // Tile: enough blocks to fill 72 CUs at small M, more W_up reuse at large M.
  if (M <= 32) {
    launch_up_mix<TA, 8, 4, 2, TW>(st, dai, ld, w, xn, out, inj, n_inj, M, H, R,
                                   w_scale);
  } else if (M <= 40) {
    launch_up_mix<TA, 10, 4, 2, TW>(st, dai, ld, w, xn, out, inj, n_inj, M, H,
                                    R, w_scale);
  } else if (M <= 384) {
    launch_up_mix<TA, 8, 8, 2, TW>(st, dai, ld, w, xn, out, inj, n_inj, M, H, R,
                                   w_scale);
  } else {
    launch_up_mix<TA, 16, 8, 2, TW>(st, dai, ld, w, xn, out, inj, n_inj, M, H,
                                    R, w_scale);
  }
}

// Integer env override for experiments (VLLM_RDNA_HC_DOWN_TARGET,
// VLLM_RDNA_HC_DOWN_SPLITS), read on every call so an in-process sweep can
// change it. Unset or invalid keeps `fallback`.
inline int hc_env_int(const char* name, int fallback) {
  const char* s = std::getenv(name);
  if (s == nullptr || *s == '\0') return fallback;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (end == s || *end != '\0' || v < 0 || v > 4096) return fallback;
  return (int)v;
}

constexpr int kHcTickets = 128;
constexpr int kHcSlots = 8;
constexpr int kHcCaptureSlots = 8;

// Grid and K-slice length of the split-K GEMM: split K until about
// target_blocks blocks are in flight (at most max_splits slices).
struct DownPlan {
  dim3 grid;
  int k_per_split;
};

template <int TY, int TM, int NC>
DownPlan plan_down(int M, int N, int K, int target_blocks, int max_splits,
                   int force_splits = 0) {
  constexpr int BM = TY * TM, BN = 16 * NC;
  const int mn = ((N + BN - 1) / BN) * ((M + BM - 1) / BM);
  int splits = force_splits > 0 ? force_splits : (target_blocks + mn / 2) / mn;
  if (mn > kHcTickets) splits = 1;
  splits = std::max(1, std::min(splits, max_splits));
  const int kps = ((K + splits - 1) / splits + kKT - 1) / kKT * kKT;
  return {dim3((N + BN - 1) / BN, (M + BM - 1) / BM, (K + kps - 1) / kps), kps};
}

template <typename OutT, int TY, int TM, int NC, typename TW = half>
void launch_down(cudaStream_t st, const DownPlan& p, const half* A, int lda,
                 const TW* B, int ldb, OutT* C, float* ws, int* tickets, int M,
                 int N, int K, const SeArgs& se, const half* B_scale = nullptr,
                 const half* bias = nullptr) {
  gemm_tn_splitk_k<OutT, TY, TM, NC, false, TW>
      <<<p.grid, TY * 16, 0, st>>>(A, lda, B, ldb, C, ws, tickets, M, N, K,
                                   p.k_per_split, se, B_scale, bias);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int TY, int TM, int NC, typename TW = half>
void launch_se(cudaStream_t st, const DownPlan& p, const half* x, const TW* w,
               const SeArgs& se, float* ws, int* tickets, int M, int N, int K,
               const half* B_scale = nullptr) {
  gemm_tn_splitk_k<half, TY, TM, NC, true, TW>
      <<<p.grid, TY * 16, 0, st>>>(x, K, w, K, nullptr, ws, tickets, M, N, K,
                                   p.k_per_split, se, B_scale, nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// Arrival tickets of the split-K reduction
// ---------------------------------------------------------------------------
// One int per output tile; a split-K launch has at most 96 tiles and a slot
// holds kHcTickets. A slot is zero when a launch starts: the last block of a
// tile re-arms its ticket, so it stays zero between launches and no per-call
// fill is needed. A slot is never shared by two streams (two launches in
// flight would corrupt each other's counts): the pool is allocated and zeroed
// once per device, a stream takes a slot on first use and keeps it. A stream
// that is capturing a graph can neither allocate nor enqueue the fill (it
// would be recorded into the graph), so it takes a slot from the reserved
// capture range; graphs captured on one stream share its slot, which is safe
// because at most one of them replays at a time. With no slot available (the
// pool does not exist yet while capturing, or more streams than slots) the
// call falls back to a zeroed per-call allocation: correct, one extra fill.
// Same scheme as wvSplitKrc (skinny_gemms.cu).

struct HcTicketPool {
  at::Tensor tickets;  // [(kHcSlots + kHcCaptureSlots) * kHcTickets] int32
  int next_slot = 0;
  int next_capture_slot = 0;
  std::map<cudaStream_t, int> slot_of;
  std::map<cudaStream_t, int> capture_slot_of;
};

// Zeroed tickets for a launch on `st`. `spill` keeps a per-call fallback
// allocation alive for the caller.
int* hc_tickets(const at::Device& dev, cudaStream_t st, at::Tensor& spill) {
  static std::mutex mu;
  static std::map<int, HcTicketPool> pools;
  std::lock_guard<std::mutex> lock(mu);
  HcTicketPool& P = pools[dev.index()];

  // A stream whose capture was already invalidated reports an error; treat
  // that as not capturing, since the capture is lost either way.
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  unsigned long long capture_id = 0;
  if (cudaStreamGetCaptureInfo(st, &status, &capture_id) != cudaSuccess) {
    status = cudaStreamCaptureStatusNone;
  }
  const bool capturing = status != cudaStreamCaptureStatusNone;

  const auto int_opts = at::TensorOptions().dtype(at::kInt).device(dev);
  if (!P.tickets.defined() && !capturing) {
    P.tickets = at::zeros({(int64_t)(kHcSlots + kHcCaptureSlots) * kHcTickets},
                          int_opts);
    // The fill runs on `st`; no other stream may be handed a slot before it
    // has finished.
    const cudaError_t err = cudaStreamSynchronize(st);
    TORCH_CHECK(err == cudaSuccess,
                "rdna_hc_mix_prefill: failed to zero the ticket pool: ",
                cudaGetErrorString(err));
  }
  int slot = -1;
  if (P.tickets.defined()) {
    auto& slots = capturing ? P.capture_slot_of : P.slot_of;
    int& next = capturing ? P.next_capture_slot : P.next_slot;
    const int limit = capturing ? kHcCaptureSlots : kHcSlots;
    auto it = slots.find(st);
    if (it == slots.end() && next < limit) {
      it = slots.emplace(st, (capturing ? kHcSlots : 0) + next++).first;
    }
    if (it != slots.end()) slot = it->second;
  }
  if (slot >= 0) {
    return P.tickets.data_ptr<int>() + (size_t)slot * kHcTickets;
  }
  spill = at::zeros({kHcTickets}, int_opts);
  return spill.data_ptr<int>();
}

// Split-K down GEMM into C ([M, N]): plan, workspace, tickets, launch.
template <typename OutT, int TY, int TM, int NC, typename TW = half>
void down_gemm(const at::Tensor& like, cudaStream_t st, const half* A,
               const TW* B, OutT* C, int M, int N, int K, int target,
               int max_splits, const SeArgs& se = SeArgs{},
               int force_splits = 0, const half* B_scale = nullptr,
               const half* bias = nullptr) {
  const DownPlan plan =
      plan_down<TY, TM, NC>(M, N, K, target, max_splits, force_splits);
  at::Tensor ws, spill;
  float* pws = nullptr;
  int* ptickets = nullptr;
  const int64_t splits = plan.grid.z;
  TORCH_CHECK(splits == 1 || se.row_scale == nullptr,
              "split-K GEMM: row_scale needs a single K slice");
  if (splits > 1) {
    TORCH_CHECK((int64_t)plan.grid.x * plan.grid.y <= kHcTickets,
                "split-K GEMM: too many output tiles");
    ws = at::empty({splits, M, N}, like.options().dtype(at::kFloat));
    pws = ws.mutable_data_ptr<float>();
    ptickets = hc_tickets(like.device(), st, spill);
  }
  launch_down<OutT, TY, TM, NC, TW>(st, plan, A, K, B, K, C, pws, ptickets, M,
                                    N, K, se, B_scale, bias);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Shared-expert gate_up GEMM (kSE mode): 16 gate + 16 up rows per tile plus one
// expert-gate tile. Every launch takes the ticket path, even with one K slice.
constexpr int kSeTarget = 154;  // blocks in flight (about 14 K slices at TP4)

template <int kTy, int kTm, typename TW = half>
void se_gate_up_gemm_t(const at::Tensor& like, cudaStream_t st, const half* x,
                       const TW* w, const SeArgs& se, int M, int K,
                       const half* w_scale = nullptr) {
  constexpr int kNc = 2;  // BN = 32 columns (16 gate + 16 up)
  const int N = (se.I / 16 + 1) * (16 * kNc);
  const DownPlan plan = plan_down<kTy, kTm, kNc>(M, N, K, kSeTarget, 16);
  TORCH_CHECK((int64_t)plan.grid.x * plan.grid.y <= kHcTickets,
              "rdna_se_gate_up_tile: too many output tiles");
  at::Tensor spill;
  auto ws =
      at::empty({(int64_t)plan.grid.z, M, N}, like.options().dtype(at::kFloat));
  int* tickets = hc_tickets(like.device(), st, spill);
  launch_se<kTy, kTm, kNc, TW>(st, plan, x, w, se, ws.mutable_data_ptr<float>(),
                               tickets, M, N, K, w_scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename TW = half>
void se_gate_up_gemm(const at::Tensor& like, cudaStream_t st, const half* x,
                     const TW* w, const SeArgs& se, int M, int K,
                     const half* w_scale = nullptr) {
  if (M <= 32) {
    se_gate_up_gemm_t<8, 4, TW>(like, st, x, w, se, M, K, w_scale);
  } else if (M <= 40) {
    se_gate_up_gemm_t<10, 4, TW>(like, st, x, w, se, M, K, w_scale);
  } else {
    se_gate_up_gemm_t<8, 8, TW>(like, st, x, w, se, M, K, w_scale);
  }
}

void check_up_mix_args(const at::Tensor& w_up, const at::Tensor& xn, int64_t M,
                       int64_t R, int64_t hc_count) {
  TORCH_CHECK(hc_count == kHC, "rdna_hc prefill: hc_count 4 only");
  TORCH_CHECK(w_up.dim() == 2 && w_up.scalar_type() == at::kHalf &&
                  w_up.is_contiguous() && w_up.size(1) == R && R % kKT == 0 &&
                  w_up.size(0) % (kHC * 32) == 0,
              "rdna_hc prefill: w_up must be contiguous fp16 [HC*H, R], "
              "R % 32 == 0, H % 32 == 0");
  TORCH_CHECK(xn.dim() == 2 && xn.scalar_type() == at::kHalf &&
                  xn.is_contiguous() && xn.size(0) == M &&
                  xn.size(1) == w_up.size(0),
              "rdna_hc prefill: xn must be contiguous fp16 [M, HC*H]");
}

}  // namespace

// silu + up GEMM + sigmoid + gated mean on a precomputed fp16 dai
// ([M, >= R], unit inner stride, row stride % 8 == 0, 16-byte aligned).
at::Tensor rdna_hc_up_gate_mix_prefill(const at::Tensor& dai,
                                       const at::Tensor& w_up,
                                       const at::Tensor& xn, int64_t lora_rank,
                                       int64_t hc_count) {
  const int64_t M = dai.size(0), R = lora_rank;
  check_up_mix_args(w_up, xn, M, R, hc_count);
  TORCH_CHECK(dai.dim() == 2 && dai.scalar_type() == at::kHalf &&
                  dai.stride(1) == 1 && dai.stride(0) % 8 == 0 &&
                  dai.size(1) >= R &&
                  reinterpret_cast<uintptr_t>(dai.const_data_ptr()) % 16 == 0,
              "rdna_hc_up_gate_mix_prefill: dai must be fp16 [M, >=R], unit "
              "inner stride, 16-byte aligned rows");
  const int H = (int)(w_up.size(0) / kHC);
  const at::cuda::OptionalCUDAGuard guard(dai.device());
  auto out = at::empty({M, H}, xn.options());
  if (M == 0) return out;
  dispatch_up_mix<half>(at::cuda::getCurrentCUDAStream(),
                        reinterpret_cast<const half*>(dai.const_data_ptr()),
                        (int)dai.stride(0),
                        reinterpret_cast<const half*>(w_up.const_data_ptr()),
                        reinterpret_cast<const half*>(xn.const_data_ptr()),
                        reinterpret_cast<half*>(out.mutable_data_ptr()),
                        nullptr, 0, (int)M, H, (int)R);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// Whole HC prefill mix: split-K down GEMM into an fp32 buffer, then the fused
// up/mix kernel. Returns (block_input [M, H], injection [M, min(HC, N - R)]
// fp16 contiguous: columns R.. of the down projection).
std::tuple<at::Tensor, at::Tensor> rdna_hc_mix_prefill(const at::Tensor& xn,
                                                       const at::Tensor& w_down,
                                                       const at::Tensor& w_up,
                                                       int64_t lora_rank,
                                                       int64_t hc_count) {
  const int64_t M = xn.size(0), K = xn.size(1), R = lora_rank;
  check_up_mix_args(w_up, xn, M, R, hc_count);
  TORCH_CHECK(w_down.dim() == 2 && w_down.scalar_type() == at::kHalf &&
                  w_down.is_contiguous() && w_down.size(1) == K &&
                  K % kKT == 0 && w_down.size(0) >= R &&
                  w_down.size(0) % 4 == 0,
              "rdna_hc_mix_prefill: w_down must be contiguous fp16 [N, HC*H], "
              "N >= R, N % 4 == 0");
  const int N = (int)w_down.size(0), H = (int)(w_up.size(0) / kHC);
  const at::cuda::OptionalCUDAGuard guard(xn.device());
  auto out = at::empty({M, H}, xn.options());
  // HC injection logits: columns R..R+HC of the down projection (none when
  // the weight has no injection rows).
  const int n_inj = std::min(kHC, N - (int)R);
  auto inj = at::empty({M, n_inj}, xn.options());
  if (M == 0) return {out, inj};
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const half* px = reinterpret_cast<const half*>(xn.const_data_ptr());
  const half* pwd = reinterpret_cast<const half*>(w_down.const_data_ptr());
  // The down GEMM writes every element of acc (and of its workspace slices):
  // no fill, only the ticket pool is persistent. The GEMM is latency-bound at
  // small M, so decode-sized M takes many narrow blocks (about 220 on 72 CUs);
  // large M splits K to about one block per CU.
  auto acc = at::empty({M, N}, xn.options().dtype(at::kFloat));
  float* pacc = acc.mutable_data_ptr<float>();
  const int m = (int)M, k = (int)K;
  if (m <= 32) {
    down_gemm<float, 8, 4, 3>(xn, st, px, pwd, pacc, m, N, k, 288, 32);
  } else if (m < 256) {
    down_gemm<float, 8, 8, 3>(xn, st, px, pwd, pacc, m, N, k, 144, 16);
  } else {
    // About one block per CU (target 72); VLLM_RDNA_HC_DOWN_TARGET and
    // VLLM_RDNA_HC_DOWN_SPLITS override the plan for sweeps.
    const int target = hc_env_int("VLLM_RDNA_HC_DOWN_TARGET", 72);
    const int forced = hc_env_int("VLLM_RDNA_HC_DOWN_SPLITS", 0);
    down_gemm<float, 16, 8, 7>(xn, st, px, pwd, pacc, m, N, k, target,
                               std::max(16, forced), SeArgs{}, forced);
  }
  dispatch_up_mix<float>(st, pacc, N,
                         reinterpret_cast<const half*>(w_up.const_data_ptr()),
                         px, reinterpret_cast<half*>(out.mutable_data_ptr()),
                         reinterpret_cast<half*>(inj.mutable_data_ptr()), n_inj,
                         (int)M, H, (int)R);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, inj};
}

// y = x @ w^T for up to 32 rows: fp16 in and out, fp32 accumulation, the same
// ticketed split-K GEMM as the HC down projection. Dense decode GEMMs with a
// small weight (router, in_proj_ba, QSA projections) are latency-bound: rocBLAS
// picks a GSU kernel plus a reduction kernel, this is one kernel with enough
// blocks in flight.
at::Tensor rdna_gemm_smallm(const at::Tensor& x, const at::Tensor& w) {
  TORCH_CHECK(
      x.dim() == 2 && w.dim() == 2 && x.scalar_type() == at::kHalf &&
          w.scalar_type() == at::kHalf && x.is_contiguous() &&
          w.is_contiguous() && x.size(1) == w.size(1),
      "rdna_gemm_smallm: x [M, K] and w [N, K] must be contiguous fp16");
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(M <= 32 && K % kKT == 0 && N % 4 == 0 && K >= kKT &&
                  (N + 47) / 48 <= kHcTickets &&
                  reinterpret_cast<uintptr_t>(x.const_data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.const_data_ptr()) % 16 == 0,
              "rdna_gemm_smallm: M <= 32, K % 32 == 0, N % 4 == 0, N <= ",
              kHcTickets * 48, ", 16-byte aligned operands");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto y = at::empty({M, N}, x.options());
  if (M == 0) return y;
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const half* px = reinterpret_cast<const half*>(x.const_data_ptr());
  const half* pw = reinterpret_cast<const half*>(w.const_data_ptr());
  half* py = reinterpret_cast<half*>(y.mutable_data_ptr());
  // The routed weights are a few MB: about 140 narrow blocks of a few K slabs
  // each. More slices lose on the last block's serial sum (cold-weight graph
  // replay, N = 512, M = 24: 23.0 us at a 144-block target, 24.7 us at 288).
  down_gemm<half, 8, 4, 3>(x, st, px, pw, py, (int)M, (int)N, (int)K, 144, 16);
  return y;
}

// Shared-expert gate_up for MTP verify batches (8 < M <= 32):
//   act[m, i] = silu(w[i] . x[m]) * (w[I + i] . x[m])     [M, I] fp16
//   gate[m]   = sigmoid(w_gate . x[m])                     [M] fp32
// One launch of the split-K GEMM above. rdna_se_gate_up_silu gives every output
// pair its own wave, so each wave re-reads all M activation rows from L2 and
// the kernel runs at a fraction of the weight-stream rate.
std::tuple<at::Tensor, at::Tensor> rdna_se_gate_up_tile(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& w_gate) {
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.scalar_type() == at::kHalf &&
                  w.scalar_type() == at::kHalf &&
                  w_gate.scalar_type() == at::kHalf && x.is_contiguous() &&
                  w.is_contiguous() && w_gate.is_contiguous() &&
                  x.size(1) == w.size(1) && w_gate.numel() == x.size(1),
              "rdna_se_gate_up_tile: x [M, K], w [2I, K] and w_gate [K] must "
              "be contiguous fp16");
  const int64_t M = x.size(0), K = x.size(1), I = w.size(0) / 2;
  TORCH_CHECK(
      M <= 32 && K % kKT == 0 && K >= kKT && w.size(0) % 32 == 0 &&
          I / 16 + 1 <= kHcTickets &&
          reinterpret_cast<uintptr_t>(x.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(w.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(w_gate.const_data_ptr()) % 16 == 0,
      "rdna_se_gate_up_tile: M <= 32, K % 32 == 0, I % 16 == 0, I <= ",
      (kHcTickets - 1) * 16, ", 16-byte aligned operands");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto act = at::empty({M, I}, x.options());
  auto gate = at::empty({M}, x.options().dtype(at::kFloat));
  if (M == 0) return {act, gate};
  const SeArgs se{reinterpret_cast<const half*>(w_gate.const_data_ptr()),
                  reinterpret_cast<half*>(act.mutable_data_ptr()),
                  gate.mutable_data_ptr<float>(), (int)I};
  se_gate_up_gemm(x, at::cuda::getCurrentCUDAStream(),
                  reinterpret_cast<const half*>(x.const_data_ptr()),
                  reinterpret_cast<const half*>(w.const_data_ptr()), se, (int)M,
                  (int)K);
  return {act, gate};
}

// Shared-expert down projection for MTP verify batches (8 < M <= 32):
//   out[m, h] = gate[m] * (act[m] . w[h])                      [M, H] fp16
// The same split-K GEMM with the expert-gate multiply as its epilogue.
// rdna_se_down_gated runs a wave per output row and reduces K = I (160 at TP4)
// across lanes with M accumulators per row, so the wave reductions dominate;
// here K is reduced inside each thread.
at::Tensor rdna_se_down_tile(const at::Tensor& act, const at::Tensor& w,
                             const at::Tensor& gate) {
  TORCH_CHECK(
      act.dim() == 2 && w.dim() == 2 && act.scalar_type() == at::kHalf &&
          w.scalar_type() == at::kHalf && gate.scalar_type() == at::kFloat &&
          act.is_contiguous() && w.is_contiguous() && gate.is_contiguous() &&
          act.size(1) == w.size(1) && gate.numel() == act.size(0),
      "rdna_se_down_tile: act [M, I], w [H, I] fp16 and gate [M] fp32 "
      "must be contiguous");
  const int64_t M = act.size(0), I = act.size(1), H = w.size(0);
  TORCH_CHECK(M <= 32 && I % kKT == 0 && I >= kKT && H % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(act.const_data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.const_data_ptr()) % 16 == 0,
              "rdna_se_down_tile: M <= 32, I % 32 == 0, H % 4 == 0, 16-byte "
              "aligned operands");
  const at::cuda::OptionalCUDAGuard guard(act.device());
  auto out = at::empty({M, H}, act.options());
  if (M == 0) return out;
  SeArgs se{};
  se.row_scale = gate.const_data_ptr<float>();
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const half* pa = reinterpret_cast<const half*>(act.const_data_ptr());
  const half* pw = reinterpret_cast<const half*>(w.const_data_ptr());
  half* po = reinterpret_cast<half*>(out.mutable_data_ptr());
  // One K slice and one block per 48 output columns (54 blocks at H = 2560):
  // K = 160 is five slabs, so more blocks or a ticketed split-K lose (M = 24,
  // cold-weight graph replay: 5.8 us here, 6.0-8.5 us with the other tiles and
  // slice counts tried).
  down_gemm<half, 8, 4, 3>(act, st, pa, pw, po, (int)M, (int)H, (int)I, 54, 1,
                           se);
  return out;
}

// ---------------------------------------------------------------------------
// Native W8A16 (exact fp16 activations x per-row int8 weights) tiled ops for
// multi-request decode / MTP verify batches (M = 9..64, e.g. MTP=4 c=4..8 at
// M = 20, 30, 40). Eliminates VRAM dequant + rocBLAS fallback with zero
// activation quantization loss.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Coalesced LDS-A W8A16 small-M GEMM (K % 128 == 0, M <= 40)
// ---------------------------------------------------------------------------
// Streams int8 weights directly into registers as 128-byte coalesced L2
// cacheline loads (8 consecutive lanes x 16 bytes = 128 B per row, zero Bs
// LDS, zero Bs bank conflicts) while sharing fp16 activations across all
// G * NR output columns via double-buffered, bank-conflict-free LDS (1 barrier
// per 128 K-elements; 8x fewer barriers than K=32 split-K).
__device__ __forceinline__ void unpack_i8_16_h2(const uint4 wq, half2 wh[8]) {
  const int32_t* q = reinterpret_cast<const int32_t*>(&wq);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int32_t v = q[j];
    wh[2 * j] = i8x2_to_h2((int8_t)(v & 0xff), (int8_t)((v >> 8) & 0xff));
    wh[2 * j + 1] =
        i8x2_to_h2((int8_t)((v >> 16) & 0xff), (int8_t)((v >> 24) & 0xff));
  }
}

// Coalesced double-buffered LDS-A + LDS-B(int8) W8A16 small-M GEMM
// (K % 128 == 0, M <= 40). Both A (fp16) and B (raw int8) are cooperatively
// loaded once per CTA in 128-byte coalesced cachelines into swizzled,
// bank-conflict-free double-buffered LDS (1 barrier per 128 K-elements, zero
// split-K workspace, TM <= 5 rows/wave -> low VGPRs & zero spills).
template <int TY, int TN, int TM, int NR>
__global__ void __launch_bounds__(TY * TN * 32)
    w8a16_lds_a_k(const half* __restrict__ A, const int8_t* __restrict__ B,
                  const half* __restrict__ B_scale,
                  const half* __restrict__ bias, half* __restrict__ C,
                  const int M, const int N, const int K) {
  constexpr int kWaves = TY * TN;
  constexpr int kThreads = kWaves * 32;
  constexpr int kBM = TY * TM;
  constexpr int kGroups = TN * 4;  // 8-lane groups along N
  constexpr int kBN = kGroups * NR;
  constexpr int kAU4 = kBM * 16;  // 128 fp16 elems = 16 uint4 per row
  constexpr int kBU4 = kBN * 8;   // 128 int8 elems = 8 uint4 per col
  constexpr int kALd = (kAU4 + kThreads - 1) / kThreads;
  constexpr int kBLd = (kBU4 + kThreads - 1) / kThreads;

  // Swizzled double-buffered LDS for A (slot = lane ^ (half << 2)) and
  // contiguous 8-uint4-per-row double-buffered int8 LDS for B: both
  // cooperative 8-lane ds_write_b128 and broadcast ds_read_b128 hit all 32
  // LDS banks with zero conflicts.
  __shared__ uint4 As[2][kBM][2][8];
  __shared__ uint4 Bs[2][kBN][8];

  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int wy = wave / TN;
  const int wn = wave - wy * TN;
  const int g = (wn << 2) | ((t & 31) >> 3);
  const int kl = t & 7;
  const int n0 = blockIdx.x * kBN;
  const int col0 = n0 + g;
  const int m_base = wy * TM;
  const int num_slabs = K >> 7;

  const uint4* a_src[kALd];
  bool a_in[kALd], a_ok[kALd];
  int a_row[kALd], a_half[kALd], a_slot[kALd];
#pragma unroll
  for (int i = 0; i < kALd; ++i) {
    const int idx = t + i * kThreads;
    a_in[i] = idx < kAU4;
    a_row[i] = idx >> 4;
    const int u = idx & 15;
    a_half[i] = u & 1;
    a_slot[i] = (u >> 1) ^ (a_half[i] << 2);
    a_ok[i] = a_in[i] && (a_row[i] < M);
    a_src[i] = reinterpret_cast<const uint4*>(
                   A + (size_t)(a_ok[i] ? a_row[i] : 0) * K) +
               u;
  }

  const uint4* b_src[kBLd];
  bool b_in[kBLd], b_ok[kBLd];
  int b_col[kBLd], b_lane[kBLd];
#pragma unroll
  for (int i = 0; i < kBLd; ++i) {
    const int idx = t + i * kThreads;
    b_in[i] = idx < kBU4;
    b_col[i] = idx >> 3;
    b_lane[i] = idx & 7;
    const int gc = n0 + b_col[i];
    b_ok[i] = b_in[i] && (gc < N);
    b_src[i] =
        reinterpret_cast<const uint4*>(B + (size_t)(b_ok[i] ? gc : 0) * K) +
        b_lane[i];
  }

  float acc[NR][TM];
#pragma unroll
  for (int r = 0; r < NR; ++r)
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[r][m] = 0.f;

  uint4 ra[kALd];
  uint4 rb[kBLd];
  auto fetch = [&](int slab) {
#pragma unroll
    for (int i = 0; i < kALd; ++i)
      ra[i] = a_ok[i] ? a_src[i][slab * 16] : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < kBLd; ++i)
      rb[i] = b_ok[i] ? b_src[i][slab * 8] : make_uint4(0, 0, 0, 0);
  };
  auto stage = [&](int buf) {
#pragma unroll
    for (int i = 0; i < kALd; ++i)
      if (a_in[i]) As[buf][a_row[i]][a_half[i]][a_slot[i]] = ra[i];
#pragma unroll
    for (int i = 0; i < kBLd; ++i)
      if (b_in[i]) Bs[buf][b_col[i]][b_lane[i]] = rb[i];
  };

  fetch(0);
  stage(0);
  __syncthreads();

  const int kl_hi = kl ^ 4;
  for (int s = 0; s < num_slabs; ++s) {
    const int cur = s & 1;
    const int nxt = cur ^ 1;
    const bool has_next = (s + 1 < num_slabs);
    if (has_next) fetch(s + 1);

    // Load TM rows of A once from LDS and reuse across all NR weight columns.
    uint4 xa[TM], xb[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      xa[m] = As[cur][m_base + m][0][kl];
      xb[m] = As[cur][m_base + m][1][kl_hi];
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
      const uint4 cw = Bs[cur][r * kGroups + g][kl];
      half2 wh[8];
      unpack_i8_16_h2(cw, wh);
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        const half2* h0 = reinterpret_cast<const half2*>(&xa[m]);
        const half2* h1 = reinterpret_cast<const half2*>(&xb[m]);
        float a = acc[r][m];
        a = __builtin_amdgcn_fdot2(wh[0], h0[0], a, false);
        a = __builtin_amdgcn_fdot2(wh[1], h0[1], a, false);
        a = __builtin_amdgcn_fdot2(wh[2], h0[2], a, false);
        a = __builtin_amdgcn_fdot2(wh[3], h0[3], a, false);
        a = __builtin_amdgcn_fdot2(wh[4], h1[0], a, false);
        a = __builtin_amdgcn_fdot2(wh[5], h1[1], a, false);
        a = __builtin_amdgcn_fdot2(wh[6], h1[2], a, false);
        a = __builtin_amdgcn_fdot2(wh[7], h1[3], a, false);
        acc[r][m] = a;
      }
    }

    if (has_next) {
      stage(nxt);
      __syncthreads();
    }
  }

#pragma unroll
  for (int r = 0; r < NR; ++r) {
    const int col = col0 + r * kGroups;
    if (col >= N) continue;
    const float sc = __half2float(B_scale[col]);
    const float bv = bias ? __half2float(bias[col]) : 0.f;
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      const int row = m_base + m;
      if (row >= M) break;
      float v = acc[r][m];
      v += __shfl_xor(v, 4);
      v += __shfl_xor(v, 2);
      v += __shfl_xor(v, 1);
      if (kl == 0) {
        C[(size_t)row * N + col] = __float2half_rn(v * sc + bv);
      }
    }
  }
}

template <int TY, int TN, int TM, int NR>
void launch_w8a16_lds_a(cudaStream_t st, const half* A, const int8_t* B,
                        const half* B_scale, const half* bias, half* C, int M,
                        int N, int K) {
  constexpr int kBN = TN * 4 * NR;
  const dim3 grid((N + kBN - 1) / kBN);
  w8a16_lds_a_k<TY, TN, TM, NR>
      <<<grid, TY * TN * 32, 0, st>>>(A, B, B_scale, bias, C, M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Coalesced double-buffered LDS-A + unpacked-fp16 LDS-B W8A16 small-M GEMM
// (K % 64 == 0, M = 13..40). Unpacks int8 weights once per CTA in stage()
// into bank-conflict-free half2 LDS (4 lanes x 16 B = 64 B coalesced cacheline
// loads per row), eliminating redundant TYx int8->fp16 unpacking in the dot
// loop. 1 barrier per 64 K-elements, zero split-K workspace, TM <= 5 -> zero
// spills and high occupancy.
template <int TY, int TN, int TM, int NR>
__global__ void __launch_bounds__(TY * TN * 32)
    w8a16_unpacked_b_k(const half* __restrict__ A, const int8_t* __restrict__ B,
                       const half* __restrict__ B_scale,
                       const half* __restrict__ bias, half* __restrict__ C,
                       const int M, const int N, const int K) {
  constexpr int kWaves = TY * TN;
  constexpr int kThreads = kWaves * 32;
  constexpr int kBM = TY * TM;
  constexpr int kGroups = TN * 8;  // 4-lane groups along N (8 per wave32)
  constexpr int kBN = kGroups * NR;
  constexpr int kAU4 = kBM * 8;  // 64 fp16 elems = 8 uint4 per row
  constexpr int kBU4 = kBN * 4;  // 64 int8 elems = 4 uint4 per col
  constexpr int kALd = (kAU4 + kThreads - 1) / kThreads;
  constexpr int kBLd = (kBU4 + kThreads - 1) / kThreads;

  // 4 lanes * uint4 = 16 dwords per half-row; half=0 -> banks 0..15,
  // half=1 -> banks 16..31. For Bs, XORing half with (col & 1) gives zero bank
  // conflicts on both cooperative 8-lane ds_write_b128 and 8-group
  // ds_read_b128.
  __shared__ uint4 As[2][kBM][2][4];
  __shared__ uint4 Bs[2][kBN][2][4];

  const int t = threadIdx.x;
  const int wave = t >> 5;
  const int wy = wave / TN;
  const int wn = wave - wy * TN;
  const int g = (wn << 3) | ((t & 31) >> 2);
  const int kl = t & 3;
  const int n0 = blockIdx.x * kBN;
  const int col0 = n0 + g;
  const int m_base = wy * TM;
  const int num_slabs = K >> 6;

  const uint4* a_src[kALd];
  bool a_in[kALd], a_ok[kALd];
  int a_row[kALd], a_half[kALd], a_lane[kALd];
#pragma unroll
  for (int i = 0; i < kALd; ++i) {
    const int idx = t + i * kThreads;
    a_in[i] = idx < kAU4;
    a_row[i] = idx >> 3;
    const int u = idx & 7;
    a_half[i] = u & 1;
    a_lane[i] = u >> 1;
    a_ok[i] = a_in[i] && (a_row[i] < M);
    a_src[i] = reinterpret_cast<const uint4*>(
                   A + (size_t)(a_ok[i] ? a_row[i] : 0) * K) +
               u;
  }

  const uint4* b_src[kBLd];
  bool b_in[kBLd], b_ok[kBLd];
  int b_col[kBLd], b_lane[kBLd];
#pragma unroll
  for (int i = 0; i < kBLd; ++i) {
    const int idx = t + i * kThreads;
    b_in[i] = idx < kBU4;
    b_col[i] = idx >> 2;
    b_lane[i] = idx & 3;
    const int gc = n0 + b_col[i];
    b_ok[i] = b_in[i] && (gc < N);
    b_src[i] =
        reinterpret_cast<const uint4*>(B + (size_t)(b_ok[i] ? gc : 0) * K) +
        b_lane[i];
  }

  float acc[NR][TM];
#pragma unroll
  for (int r = 0; r < NR; ++r)
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[r][m] = 0.f;

  uint4 ra[kALd];
  uint4 rb[kBLd];
  auto fetch = [&](int slab) {
#pragma unroll
    for (int i = 0; i < kALd; ++i)
      ra[i] = a_ok[i] ? a_src[i][slab * 8] : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < kBLd; ++i)
      rb[i] = b_ok[i] ? b_src[i][slab * 4] : make_uint4(0, 0, 0, 0);
  };
  auto stage = [&](int buf) {
#pragma unroll
    for (int i = 0; i < kALd; ++i)
      if (a_in[i]) As[buf][a_row[i]][a_half[i]][a_lane[i]] = ra[i];
#pragma unroll
    for (int i = 0; i < kBLd; ++i) {
      if (!b_in[i]) continue;
      half2 wh[8];
      unpack_i8_16_h2(rb[i], wh);
      // Rotate each 4-half2 quad by 1 dword when staging Bs so wh[k] and
      // As's h[k] sit in different gfx1030 VGPR banks (reg % 4), avoiding
      // 100% same-bank stalls on every v_dot2c_f32_f16.
      const half2 r0[4] = {wh[1], wh[2], wh[3], wh[0]};
      const half2 r1[4] = {wh[5], wh[6], wh[7], wh[4]};
      const int p = b_col[i] & 1;
      Bs[buf][b_col[i]][p][b_lane[i]] = *reinterpret_cast<const uint4*>(r0);
      Bs[buf][b_col[i]][p ^ 1][b_lane[i]] = *reinterpret_cast<const uint4*>(r1);
    }
  };

  fetch(0);
  stage(0);
  __syncthreads();

  for (int s = 0; s < num_slabs; ++s) {
    const int cur = s & 1;
    const int nxt = cur ^ 1;
    const bool has_next = (s + 1 < num_slabs);
    if (has_next) fetch(s + 1);

    uint4 xa[TM], xb[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      xa[m] = As[cur][m_base + m][0][kl];
      xb[m] = As[cur][m_base + m][1][kl];
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
      const int bc = r * kGroups + g;
      const int p = bc & 1;
      const uint4 ba = Bs[cur][bc][p][kl];
      const uint4 bb = Bs[cur][bc][p ^ 1][kl];
      const half2* wh0 = reinterpret_cast<const half2*>(&ba);
      const half2* wh1 = reinterpret_cast<const half2*>(&bb);
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        const half2* h0 = reinterpret_cast<const half2*>(&xa[m]);
        const half2* h1 = reinterpret_cast<const half2*>(&xb[m]);
        float a = acc[r][m];
        a = __builtin_amdgcn_fdot2(wh0[3], h0[0], a, false);
        a = __builtin_amdgcn_fdot2(wh0[0], h0[1], a, false);
        a = __builtin_amdgcn_fdot2(wh0[1], h0[2], a, false);
        a = __builtin_amdgcn_fdot2(wh0[2], h0[3], a, false);
        a = __builtin_amdgcn_fdot2(wh1[3], h1[0], a, false);
        a = __builtin_amdgcn_fdot2(wh1[0], h1[1], a, false);
        a = __builtin_amdgcn_fdot2(wh1[1], h1[2], a, false);
        a = __builtin_amdgcn_fdot2(wh1[2], h1[3], a, false);
        acc[r][m] = a;
      }
    }

    if (has_next) {
      stage(nxt);
      __syncthreads();
    }
  }

#pragma unroll
  for (int r = 0; r < NR; ++r) {
    const int col = col0 + r * kGroups;
    if (col >= N) continue;
    const float sc = __half2float(B_scale[col]);
    const float bv = bias ? __half2float(bias[col]) : 0.f;
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      const int row = m_base + m;
      if (row >= M) break;
      float v = acc[r][m];
      v += __shfl_xor(v, 2);
      v += __shfl_xor(v, 1);
      if (kl == 0) {
        C[(size_t)row * N + col] = __float2half_rn(v * sc + bv);
      }
    }
  }
}

template <int TY, int TN, int TM, int NR>
void launch_w8a16_unpacked_b(cudaStream_t st, const half* A, const int8_t* B,
                             const half* B_scale, const half* bias, half* C,
                             int M, int N, int K) {
  constexpr int kBN = TN * 8 * NR;
  const dim3 grid((N + kBN - 1) / kBN);
  w8a16_unpacked_b_k<TY, TN, TM, NR>
      <<<grid, TY * TN * 32, 0, st>>>(A, B, B_scale, bias, C, M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Dense W8A16 GEMM for up to 64 rows: y[M, N] = x[M, K] @ (w_i8 * scale)^T
// (+ bias). Uses coalesced LDS-A streaming (128 B/row weight loads, single
// barrier per 128 K-elements) for M <= 12 (K % 128 == 0) and unpacked-B
// streaming (single unpack per CTA into rotated bank-free LDS) for M <= 40
// (K % 64 == 0, N >= 1536), falling back to conflict-free split-K tiles for
// smaller N, K % 64 != 0, or 40 < M <= 64.
at::Tensor rdna_gemm_w8a16_smallm(const at::Tensor& x, const at::Tensor& w_i8,
                                  const at::Tensor& scale,
                                  const std::optional<at::Tensor>& bias) {
  TORCH_CHECK(x.dim() == 2 && w_i8.dim() == 2 && x.scalar_type() == at::kHalf &&
                  w_i8.scalar_type() == at::kChar &&
                  scale.scalar_type() == at::kHalf && x.is_contiguous() &&
                  w_i8.is_contiguous() && scale.is_contiguous() &&
                  x.size(1) == w_i8.size(1) && scale.numel() == w_i8.size(0),
              "rdna_gemm_w8a16_smallm: x fp16 [M, K], w_i8 int8 [N, K], "
              "scale fp16 [N] must be contiguous");
  const int64_t M = x.size(0), K = x.size(1), N = w_i8.size(0);
  TORCH_CHECK(M <= 64 && K % kKT == 0 && N % 4 == 0 && K >= kKT &&
                  reinterpret_cast<uintptr_t>(x.const_data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w_i8.const_data_ptr()) % 16 == 0,
              "rdna_gemm_w8a16_smallm: M <= 64, K % 32 == 0, N % 4 == 0, "
              "16-byte aligned operands");
  const half* pb = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->scalar_type() == at::kHalf && bias->is_contiguous() &&
                    bias->numel() == N,
                "rdna_gemm_w8a16_smallm: bias must be contiguous fp16 [N]");
    pb = reinterpret_cast<const half*>(bias->const_data_ptr());
  }
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto y = at::empty({M, N}, x.options());
  if (M == 0) return y;
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const half* px = reinterpret_cast<const half*>(x.const_data_ptr());
  const int8_t* pw = w_i8.const_data_ptr<int8_t>();
  const half* ps = reinterpret_cast<const half*>(scale.const_data_ptr());
  half* py = reinterpret_cast<half*>(y.mutable_data_ptr());
  const int m = (int)M, n = (int)N, k = (int)K;

  if (k % 64 == 0 && n >= 1536 && m <= 40) {
    const bool large_n = (n >= 8192);
    if (m <= 8 && k % 128 == 0) {
      // BM=8: 128B coalesced LDS-A+B(i8) hits ~473 GB/s on lm_head.
      if (large_n)
        launch_w8a16_lds_a<2, 4, 4, 4>(st, px, pw, ps, pb, py, m, n, k);
      else
        launch_w8a16_lds_a<2, 4, 4, 2>(st, px, pw, ps, pb, py, m, n, k);
    } else if (m <= 12) {
      if (k % 128 == 0) {
        if (large_n)
          launch_w8a16_lds_a<3, 4, 4, 4>(st, px, pw, ps, pb, py, m, n, k);
        else
          launch_w8a16_lds_a<3, 4, 4, 2>(st, px, pw, ps, pb, py, m, n, k);
      } else if (large_n) {
        launch_w8a16_unpacked_b<3, 2, 4, 4>(st, px, pw, ps, pb, py, m, n, k);
      } else {
        launch_w8a16_unpacked_b<3, 1, 4, 4>(st, px, pw, ps, pb, py, m, n, k);
      }
    } else if (m <= 16) {
      if (large_n)
        launch_w8a16_unpacked_b<4, 2, 4, 4>(st, px, pw, ps, pb, py, m, n, k);
      else
        launch_w8a16_unpacked_b<4, 1, 4, 4>(st, px, pw, ps, pb, py, m, n, k);
    } else if (m <= 18) {
      if (large_n)
        launch_w8a16_unpacked_b<6, 2, 3, 4>(st, px, pw, ps, pb, py, m, n, k);
      else
        launch_w8a16_unpacked_b<6, 1, 3, 4>(st, px, pw, ps, pb, py, m, n, k);
    } else if (m <= 21) {
      if (large_n)
        launch_w8a16_unpacked_b<7, 2, 3, 4>(st, px, pw, ps, pb, py, m, n, k);
      else
        launch_w8a16_unpacked_b<7, 1, 3, 4>(st, px, pw, ps, pb, py, m, n, k);
    } else if (m <= 24) {
      if (large_n)
        launch_w8a16_unpacked_b<6, 2, 4, 4>(st, px, pw, ps, pb, py, m, n, k);
      else
        launch_w8a16_unpacked_b<6, 1, 4, 4>(st, px, pw, ps, pb, py, m, n, k);
    } else if (m <= 32) {
      if (large_n)
        launch_w8a16_unpacked_b<8, 2, 4, 4>(st, px, pw, ps, pb, py, m, n, k);
      else
        launch_w8a16_unpacked_b<8, 1, 4, 4>(st, px, pw, ps, pb, py, m, n, k);
    } else {
      if (large_n)
        launch_w8a16_unpacked_b<8, 2, 5, 4>(st, px, pw, ps, pb, py, m, n, k);
      else
        launch_w8a16_unpacked_b<8, 1, 5, 4>(st, px, pw, ps, pb, py, m, n, k);
    }
    return y;
  }

  const bool use_nc4 = (N % 64 == 0);
  if (m <= 16) {
    if (use_nc4)
      down_gemm<half, 4, 4, 4, int8_t>(x, st, px, pw, py, m, n, k, 144, 16,
                                       SeArgs{}, 0, ps, pb);
    else
      down_gemm<half, 4, 4, 3, int8_t>(x, st, px, pw, py, m, n, k, 144, 16,
                                       SeArgs{}, 0, ps, pb);
  } else if (m <= 24) {
    if (use_nc4)
      down_gemm<half, 6, 4, 4, int8_t>(x, st, px, pw, py, m, n, k, 144, 16,
                                       SeArgs{}, 0, ps, pb);
    else
      down_gemm<half, 6, 4, 3, int8_t>(x, st, px, pw, py, m, n, k, 144, 16,
                                       SeArgs{}, 0, ps, pb);
  } else if (m <= 32) {
    if (use_nc4)
      down_gemm<half, 8, 4, 4, int8_t>(x, st, px, pw, py, m, n, k, 144, 16,
                                       SeArgs{}, 0, ps, pb);
    else
      down_gemm<half, 8, 4, 3, int8_t>(x, st, px, pw, py, m, n, k, 144, 16,
                                       SeArgs{}, 0, ps, pb);
  } else if (m <= 40) {
    if (use_nc4)
      down_gemm<half, 10, 4, 4, int8_t>(x, st, px, pw, py, m, n, k, 144, 16,
                                        SeArgs{}, 0, ps, pb);
    else
      down_gemm<half, 10, 4, 3, int8_t>(x, st, px, pw, py, m, n, k, 144, 16,
                                        SeArgs{}, 0, ps, pb);
  } else {
    if (use_nc4)
      down_gemm<half, 8, 8, 4, int8_t>(x, st, px, pw, py, m, n, k, 144, 16,
                                       SeArgs{}, 0, ps, pb);
    else
      down_gemm<half, 8, 8, 3, int8_t>(x, st, px, pw, py, m, n, k, 144, 16,
                                       SeArgs{}, 0, ps, pb);
  }
  return y;
}

// Whole HC W8A16 mix: split-K int8-weight down GEMM + fused int8-weight
// silu/up/sigmoid/mix kernel. Zero dequant buffers, exact fp16 activations.
std::tuple<at::Tensor, at::Tensor> rdna_hc_mix_prefill_i8(
    const at::Tensor& xn, const at::Tensor& w_down_i8, const at::Tensor& s_down,
    const at::Tensor& w_up_i8, const at::Tensor& s_up, int64_t lora_rank,
    int64_t hc_count) {
  const int64_t M = xn.size(0), K = xn.size(1), R = lora_rank;
  TORCH_CHECK(hc_count == kHC, "rdna_hc_mix_prefill_i8: hc_count 4 only");
  TORCH_CHECK(xn.dim() == 2 && xn.scalar_type() == at::kHalf &&
                  xn.is_contiguous() && K % kKT == 0 && K % (kHC * 32) == 0,
              "rdna_hc_mix_prefill_i8: xn contiguous fp16 [M, HC*H]");
  TORCH_CHECK(w_down_i8.dim() == 2 && w_down_i8.scalar_type() == at::kChar &&
                  w_down_i8.is_contiguous() && w_down_i8.size(1) == K &&
                  w_down_i8.size(0) >= R && w_down_i8.size(0) % 4 == 0 &&
                  s_down.scalar_type() == at::kHalf && s_down.is_contiguous() &&
                  s_down.numel() == w_down_i8.size(0),
              "rdna_hc_mix_prefill_i8: w_down_i8 int8 [N, HC*H] + s_down[N]");
  TORCH_CHECK(w_up_i8.dim() == 2 && w_up_i8.scalar_type() == at::kChar &&
                  w_up_i8.is_contiguous() && w_up_i8.size(0) == K &&
                  w_up_i8.size(1) == R && R % kKT == 0 &&
                  s_up.scalar_type() == at::kHalf && s_up.is_contiguous() &&
                  s_up.numel() == K,
              "rdna_hc_mix_prefill_i8: w_up_i8 int8 [HC*H, R] + s_up[HC*H]");
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(xn.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(w_down_i8.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(w_up_i8.const_data_ptr()) % 16 == 0,
      "rdna_hc_mix_prefill_i8: 16-byte aligned operands required");
  const int N = (int)w_down_i8.size(0), H = (int)(K / kHC);
  const at::cuda::OptionalCUDAGuard guard(xn.device());
  auto out = at::empty({M, H}, xn.options());
  const int n_inj = std::min(kHC, N - (int)R);
  auto inj = at::empty({M, n_inj}, xn.options());
  if (M == 0) return {out, inj};
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const half* px = reinterpret_cast<const half*>(xn.const_data_ptr());
  const int8_t* pwd = w_down_i8.const_data_ptr<int8_t>();
  const half* psd = reinterpret_cast<const half*>(s_down.const_data_ptr());
  const int8_t* pwu = w_up_i8.const_data_ptr<int8_t>();
  const half* psu = reinterpret_cast<const half*>(s_up.const_data_ptr());
  auto acc = at::empty({M, N}, xn.options().dtype(at::kFloat));
  float* pacc = acc.mutable_data_ptr<float>();
  const int m = (int)M, k = (int)K;
  if (m <= 32) {
    down_gemm<float, 8, 4, 3, int8_t>(xn, st, px, pwd, pacc, m, N, k, 288, 32,
                                      SeArgs{}, 0, psd);
  } else if (m <= 40) {
    down_gemm<float, 10, 4, 3, int8_t>(xn, st, px, pwd, pacc, m, N, k, 288, 32,
                                       SeArgs{}, 0, psd);
  } else if (m < 256) {
    down_gemm<float, 8, 8, 3, int8_t>(xn, st, px, pwd, pacc, m, N, k, 144, 16,
                                      SeArgs{}, 0, psd);
  } else {
    const int target = hc_env_int("VLLM_RDNA_HC_DOWN_TARGET", 72);
    const int forced = hc_env_int("VLLM_RDNA_HC_DOWN_SPLITS", 0);
    down_gemm<float, 16, 8, 7, int8_t>(xn, st, px, pwd, pacc, m, N, k, target,
                                       std::max(16, forced), SeArgs{}, forced,
                                       psd);
  }
  dispatch_up_mix<float, int8_t>(
      st, pacc, N, pwu, px, reinterpret_cast<half*>(out.mutable_data_ptr()),
      reinterpret_cast<half*>(inj.mutable_data_ptr()), n_inj, m, H, (int)R,
      psu);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, inj};
}

// Shared-expert gate_up W8A16 tile (1 <= M <= 64): exact fp16 activations,
// int8 gate_up weights, fp16 w_gate.
std::tuple<at::Tensor, at::Tensor> rdna_se_gate_up_tile_i8(
    const at::Tensor& x, const at::Tensor& w_i8, const at::Tensor& scale,
    const at::Tensor& w_gate) {
  TORCH_CHECK(x.dim() == 2 && w_i8.dim() == 2 && x.scalar_type() == at::kHalf &&
                  w_i8.scalar_type() == at::kChar &&
                  scale.scalar_type() == at::kHalf &&
                  w_gate.scalar_type() == at::kHalf && x.is_contiguous() &&
                  w_i8.is_contiguous() && scale.is_contiguous() &&
                  w_gate.is_contiguous() && x.size(1) == w_i8.size(1) &&
                  scale.numel() == w_i8.size(0) && w_gate.numel() == x.size(1),
              "rdna_se_gate_up_tile_i8: x fp16 [M, K], w_i8 int8 [2I, K], "
              "scale fp16 [2I], w_gate fp16 [K] must be contiguous");
  const int64_t M = x.size(0), K = x.size(1), I = w_i8.size(0) / 2;
  TORCH_CHECK(
      M <= 64 && K % kKT == 0 && K >= kKT && w_i8.size(0) % 32 == 0 &&
          I / 16 + 1 <= kHcTickets &&
          reinterpret_cast<uintptr_t>(x.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(w_i8.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(w_gate.const_data_ptr()) % 16 == 0,
      "rdna_se_gate_up_tile_i8: M <= 64, K % 32 == 0, I % 16 == 0, 16-byte "
      "aligned operands");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto act = at::empty({M, I}, x.options());
  auto gate = at::empty({M}, x.options().dtype(at::kFloat));
  if (M == 0) return {act, gate};
  const SeArgs se{reinterpret_cast<const half*>(w_gate.const_data_ptr()),
                  reinterpret_cast<half*>(act.mutable_data_ptr()),
                  gate.mutable_data_ptr<float>(), (int)I};
  se_gate_up_gemm<int8_t>(
      x, at::cuda::getCurrentCUDAStream(),
      reinterpret_cast<const half*>(x.const_data_ptr()),
      w_i8.const_data_ptr<int8_t>(), se, (int)M, (int)K,
      reinterpret_cast<const half*>(scale.const_data_ptr()));
  return {act, gate};
}

// Shared-expert down W8A16 tile (1 <= M <= 64): gate[m] * (act[m] @ (w*s)^T).
at::Tensor rdna_se_down_tile_i8(const at::Tensor& act, const at::Tensor& w_i8,
                                const at::Tensor& scale,
                                const at::Tensor& gate) {
  TORCH_CHECK(
      act.dim() == 2 && w_i8.dim() == 2 && act.scalar_type() == at::kHalf &&
          w_i8.scalar_type() == at::kChar && scale.scalar_type() == at::kHalf &&
          gate.scalar_type() == at::kFloat && act.is_contiguous() &&
          w_i8.is_contiguous() && scale.is_contiguous() &&
          gate.is_contiguous() && act.size(1) == w_i8.size(1) &&
          scale.numel() == w_i8.size(0) && gate.numel() == act.size(0),
      "rdna_se_down_tile_i8: act fp16 [M, I], w_i8 int8 [H, I], "
      "scale fp16 [H], gate fp32 [M] must be contiguous");
  const int64_t M = act.size(0), I = act.size(1), H = w_i8.size(0);
  TORCH_CHECK(M <= 64 && I % kKT == 0 && I >= kKT && H % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(act.const_data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w_i8.const_data_ptr()) % 16 == 0,
              "rdna_se_down_tile_i8: M <= 64, I % 32 == 0, H % 4 == 0, "
              "16-byte aligned operands");
  const at::cuda::OptionalCUDAGuard guard(act.device());
  auto out = at::empty({M, H}, act.options());
  if (M == 0) return out;
  SeArgs se{};
  se.row_scale = gate.const_data_ptr<float>();
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const half* pa = reinterpret_cast<const half*>(act.const_data_ptr());
  const int8_t* pw = w_i8.const_data_ptr<int8_t>();
  const half* ps = reinterpret_cast<const half*>(scale.const_data_ptr());
  half* po = reinterpret_cast<half*>(out.mutable_data_ptr());
  if (M <= 32) {
    down_gemm<half, 8, 4, 3, int8_t>(act, st, pa, pw, po, (int)M, (int)H,
                                     (int)I, 54, 1, se, 0, ps);
  } else if (M <= 40) {
    down_gemm<half, 10, 4, 3, int8_t>(act, st, pa, pw, po, (int)M, (int)H,
                                      (int)I, 54, 1, se, 0, ps);
  } else {
    down_gemm<half, 8, 8, 3, int8_t>(act, st, pa, pw, po, (int)M, (int)H,
                                     (int)I, 54, 1, se, 0, ps);
  }
  return out;
}

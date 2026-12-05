// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Native gfx1030 (RDNA2, wave32, v_dot2c_f32_f16) vision-encoder kernels for
// Qwen3-VL / Qwen4-35B-A3B ViT (HEAD_DIM 64 and 72):
//
//   qwen_vit_rope_qk_rdna2   -- in-place NeoX 2D RoPE on packed qkv [S, 3, H,
//   D] qwen_vit_attention_rdna2 -- bidirectional varlen flash attention over
//                               packed qkv [S, 3, H, D] using cu_seqlens on GPU
//
// Device code compiles for gfx1030 only; other arch passes get empty kernels
// so no other target's code object changes.

#include <cstdint>
#include <cstring>

#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#if defined(__HIPCC__) && defined(__gfx1030__)
  #define __HIP__RDNA2__
#endif

namespace vllm {
namespace qwen_vit_rdna2 {

using f16x2 = _Float16 __attribute__((ext_vector_type(2)));
using u32x2 = unsigned int __attribute__((ext_vector_type(2)));
using u32x4 = unsigned int __attribute__((ext_vector_type(4)));

constexpr int BQ = 64;
[[maybe_unused]] constexpr int BKV = 64;
constexpr int THREADS = 128;
[[maybe_unused]] constexpr int QP =
    40;  // dwords per Q row in LDS (32 for D=64, 36 for D=72)
[[maybe_unused]] constexpr int PP =
    40;  // dwords per P row in LDS (32 used, bank-conflict pad)
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ float dot2u(unsigned a, unsigned b, float c) {
#if defined(__HIP__RDNA2__)
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, a),
                                __builtin_bit_cast(f16x2, b), c, false);
#else
  return c;
#endif
}

__device__ __forceinline__ unsigned pack_h2(float a, float b) {
  const f16x2 v = {static_cast<_Float16>(a), static_cast<_Float16>(b)};
  return __builtin_bit_cast(unsigned, v);
}

// Segment index seg in [0, n_seq - 1] satisfying cu[seg] <= t < cu[seg + 1]
// for 0 <= t < cu[n_seq], handling duplicate entries (empty sequences) cleanly.
__device__ __forceinline__ int find_seg(const int* __restrict__ cu, int n_seq,
                                        int t) {
  int lo = 1, hi = n_seq;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (cu[mid] <= t)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo - 1;
}

template <typename Tcs>
__global__ void rope_qk_kernel(_Float16* __restrict__ qkv,
                               const Tcs* __restrict__ cos,
                               const Tcs* __restrict__ sin, int64_t total_pairs,
                               int H, int D) {
#if defined(__HIP__RDNA2__)
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_pairs) return;
  const int halfD = D >> 1;
  const int d = static_cast<int>(idx % halfD);
  const int64_t row = idx / halfD;
  const int h = static_cast<int>(row % H);
  const int64_t r2 = row / H;
  const int which = static_cast<int>(r2 & 1);
  const int64_t s = r2 >> 1;

  const int64_t base = (s * 3 * H + static_cast<int64_t>(which) * H + h) * D;
  const float x1 = static_cast<float>(qkv[base + d]);
  const float x2 = static_cast<float>(qkv[base + halfD + d]);
  const int64_t cs_off = s * halfD + d;
  const float c = static_cast<float>(cos[cs_off]);
  const float si = static_cast<float>(sin[cs_off]);
  qkv[base + d] = static_cast<_Float16>(x1 * c - x2 * si);
  qkv[base + halfD + d] = static_cast<_Float16>(x2 * c + x1 * si);
#else
  (void)qkv;
  (void)cos;
  (void)sin;
  (void)total_pairs;
  (void)H;
  (void)D;
#endif
}

template <int HEAD_DIM>
__global__ void __launch_bounds__(THREADS)
    attention_kernel(const _Float16* __restrict__ qkv,
                     _Float16* __restrict__ out,
                     const int* __restrict__ cu_seqlens, int n_seq, int S,
                     int H, int nq_blocks, float cs) {
#if defined(__HIP__RDNA2__)
  constexpr int KP = (HEAD_DIM == 64) ? 34 : 38;
  constexpr int VP = (HEAD_DIM == 64) ? 64 : 72;
  constexpr int kChunks = HEAD_DIM / 8;
  constexpr int kQSteps = HEAD_DIM / 4;
  constexpr int kAccPairs = (HEAD_DIM == 64) ? 4 : 5;
  constexpr int kQTotal = BQ * kChunks;
  constexpr int kVTotal = 32 * kChunks;
  constexpr int kQIters = (kQTotal + THREADS - 1) / THREADS;
  constexpr int kVIters = (kVTotal + THREADS - 1) / THREADS;

  __shared__ __attribute__((aligned(16))) unsigned sQ[BQ * QP];
  __shared__ __attribute__((aligned(16))) unsigned sV[32 * VP];
  __shared__ __attribute__((aligned(16))) union {
    unsigned sK[BKV * KP];
    unsigned sP[BQ * PP];
  } kp;

  const int tid = threadIdx.x;
  const int tx = tid & 7;
  const int ty = tid >> 3;
  const int head = blockIdx.x / nq_blocks;
  const int qb = blockIdx.x - head * nq_blocks;
  const int q0 = qb * BQ;

  const int cu_total = cu_seqlens[n_seq];
  const int total_valid = min(S, cu_total);
  if (q0 >= total_valid || total_valid <= 0) {
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = q0 + ty + 16 * i;
      if (q < S) {
        unsigned* dst = reinterpret_cast<unsigned*>(
            out + (static_cast<size_t>(q) * H + head) * HEAD_DIM + 2 * tx);
  #pragma unroll
        for (int u = 0; u < kAccPairs; ++u) {
          if (2 * tx + 16 * u < HEAD_DIM) dst[8 * u] = 0u;
        }
      }
    }
    return;
  }

  const int q_hi = min(q0 + BQ - 1, total_valid - 1);
  const int seg_lo = find_seg(cu_seqlens, n_seq, q0);
  const int seg_hi = find_seg(cu_seqlens, n_seq, q_hi);
  const int k_start = cu_seqlens[seg_lo];
  const int k_end = min(S, cu_seqlens[seg_hi + 1]);

  if (k_end <= k_start) {
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = q0 + ty + 16 * i;
      if (q < S) {
        unsigned* dst = reinterpret_cast<unsigned*>(
            out + (static_cast<size_t>(q) * H + head) * HEAD_DIM + 2 * tx);
  #pragma unroll
        for (int u = 0; u < kAccPairs; ++u) {
          if (2 * tx + 16 * u < HEAD_DIM) dst[8 * u] = 0u;
        }
      }
    }
    return;
  }

  int row_s0[4], row_s1[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int q = q0 + ty + 16 * i;
    if (q < total_valid) {
      const int seg =
          (seg_lo == seg_hi) ? seg_lo : find_seg(cu_seqlens, n_seq, q);
      row_s0[i] = cu_seqlens[seg];
      row_s1[i] = min(S, cu_seqlens[seg + 1]);
    } else {
      row_s0[i] = 0;
      row_s1[i] = 0;
    }
  }

  const size_t ld_tok = static_cast<size_t>(3) * H * HEAD_DIM;
  const _Float16* qbase = qkv + static_cast<size_t>(head) * HEAD_DIM;
  const _Float16* kbase = qbase + static_cast<size_t>(H) * HEAD_DIM;
  const _Float16* vbase = kbase + static_cast<size_t>(H) * HEAD_DIM;

  #pragma unroll
  for (int v = 0; v < kQIters; ++v) {
    const int c = tid + v * THREADS;
    if (c < kQTotal) {
      const int row = c / kChunks;
      const int cc = c - row * kChunks;
      const int src = min(q0 + row, S - 1);
      *reinterpret_cast<u32x4*>(&sQ[row * QP + cc * 4]) =
          *reinterpret_cast<const u32x4*>(qbase + src * ld_tok + cc * 8);
    }
  }

  u32x4 kr[kQIters], va[kVIters], vb[kVIters];
  auto gload = [&](int jt) {
    const int kt0 = k_start + jt * BKV;
  #pragma unroll
    for (int v = 0; v < kQIters; ++v) {
      const int c = tid + v * THREADS;
      if (c < kQTotal) {
        const int row = c / kChunks;
        const int cc = c - row * kChunks;
        const int src = min(kt0 + row, k_end - 1);
        kr[v] = *reinterpret_cast<const u32x4*>(kbase + src * ld_tok + cc * 8);
      }
    }
  #pragma unroll
    for (int v = 0; v < kVIters; ++v) {
      const int item = tid + v * THREADS;
      if (item < kVTotal) {
        const int tp = item / kChunks;
        const int cc = item - tp * kChunks;
        const int k0 = min(kt0 + 2 * tp, k_end - 1);
        const int k1 = min(kt0 + 2 * tp + 1, k_end - 1);
        va[v] = *reinterpret_cast<const u32x4*>(vbase + k0 * ld_tok + cc * 8);
        vb[v] = *reinterpret_cast<const u32x4*>(vbase + k1 * ld_tok + cc * 8);
      }
    }
  };
  auto lstore = [&]() {
  #pragma unroll
    for (int v = 0; v < kQIters; ++v) {
      const int c = tid + v * THREADS;
      if (c < kQTotal) {
        const int row = c / kChunks;
        const int cc = c - row * kChunks;
        const u32x4 x = kr[v];
        *reinterpret_cast<u32x2*>(&kp.sK[row * KP + cc * 4]) = u32x2{x.x, x.y};
        *reinterpret_cast<u32x2*>(&kp.sK[row * KP + cc * 4 + 2]) =
            u32x2{x.z, x.w};
      }
    }
  #pragma unroll
    for (int v = 0; v < kVIters; ++v) {
      const int item = tid + v * THREADS;
      if (item < kVTotal) {
        const int tp = item / kChunks;
        const int cc = item - tp * kChunks;
        const u32x4 a = va[v], b = vb[v];
        const u32x4 lo4 = {__builtin_amdgcn_perm(b.x, a.x, 0x05040100u),
                           __builtin_amdgcn_perm(b.x, a.x, 0x07060302u),
                           __builtin_amdgcn_perm(b.y, a.y, 0x05040100u),
                           __builtin_amdgcn_perm(b.y, a.y, 0x07060302u)};
        const u32x4 hi4 = {__builtin_amdgcn_perm(b.z, a.z, 0x05040100u),
                           __builtin_amdgcn_perm(b.z, a.z, 0x07060302u),
                           __builtin_amdgcn_perm(b.w, a.w, 0x05040100u),
                           __builtin_amdgcn_perm(b.w, a.w, 0x07060302u)};
        *reinterpret_cast<u32x4*>(&sV[tp * VP + cc * 8]) = lo4;
        *reinterpret_cast<u32x4*>(&sV[tp * VP + cc * 8 + 4]) = hi4;
      }
    }
  };

  float o[4][2 * kAccPairs], m[4], l[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    m[i] = -INFINITY;
    l[i] = 0.0f;
  #pragma unroll
    for (int j = 0; j < 2 * kAccPairs; ++j) o[i][j] = 0.0f;
  }

  const int ntiles = (k_end - k_start + BKV - 1) / BKV;
  gload(0);
  for (int jt = 0; jt < ntiles; ++jt) {
    __syncthreads();
    lstore();
    if (jt + 1 < ntiles) gload(jt + 1);
    __syncthreads();

    float s[4][8];
  #pragma unroll
    for (int i = 0; i < 4; ++i)
  #pragma unroll
      for (int j = 0; j < 8; ++j) s[i][j] = 0.0f;

  #pragma unroll 2
    for (int kk = 0; kk < kQSteps; ++kk) {
      u32x2 qa[4], kb[8];
  #pragma unroll
      for (int i = 0; i < 4; ++i)
        qa[i] =
            *reinterpret_cast<const u32x2*>(&sQ[(ty + 16 * i) * QP + 2 * kk]);
  #pragma unroll
      for (int j = 0; j < 8; ++j)
        kb[j] = *reinterpret_cast<const u32x2*>(
            &kp.sK[(2 * tx + 16 * (j >> 1) + (j & 1)) * KP + 2 * kk]);
  #pragma unroll
      for (int i = 0; i < 4; ++i)
  #pragma unroll
        for (int j = 0; j < 8; ++j)
          s[i][j] = dot2u(qa[i].y, kb[j].y, dot2u(qa[i].x, kb[j].x, s[i][j]));
    }

    // sK and sP share LDS in `kp`; ensure all waves finish reading sK.
    __syncthreads();

    const int kcol0 = k_start + jt * BKV + 2 * tx;
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float mx = -INFINITY;
  #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int kcol = kcol0 + 16 * (j >> 1) + (j & 1);
        const bool valid = (kcol >= row_s0[i]) && (kcol < row_s1[i]);
        s[i][j] = valid ? s[i][j] * cs : -INFINITY;
        mx = fmaxf(mx, s[i][j]);
      }
      mx = fmaxf(mx, __shfl_xor(mx, 1));
      mx = fmaxf(mx, __shfl_xor(mx, 2));
      mx = fmaxf(mx, __shfl_xor(mx, 4));
      const float m_new = fmaxf(m[i], mx);
      const float alpha =
          (m_new > -INFINITY) ? __builtin_amdgcn_exp2f(m[i] - m_new) : 0.0f;
      float rs = 0.0f;
  #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int kcol = kcol0 + 16 * (j >> 1) + (j & 1);
        const bool valid = (kcol >= row_s0[i]) && (kcol < row_s1[i]);
        s[i][j] = valid ? __builtin_amdgcn_exp2f(s[i][j] - m_new) : 0.0f;
        rs += s[i][j];
      }
      l[i] = l[i] * alpha + rs;
      m[i] = m_new;
  #pragma unroll
      for (int j = 0; j < 2 * kAccPairs; ++j) o[i][j] *= alpha;
  #pragma unroll
      for (int u = 0; u < 4; ++u)
        kp.sP[(ty + 16 * i) * PP + tx + 8 * u] =
            pack_h2(s[i][2 * u], s[i][2 * u + 1]);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

  #pragma unroll 2
    for (int t2 = 0; t2 < 16; ++t2) {
      u32x2 pa[4];
  #pragma unroll
      for (int i = 0; i < 4; ++i)
        pa[i] = *reinterpret_cast<const u32x2*>(
            &kp.sP[(ty + 16 * i) * PP + 2 * t2]);
  #pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
  #pragma unroll
        for (int u = 0; u < kAccPairs; ++u) {
          if (2 * tx + 16 * u < HEAD_DIM) {
            const u32x2 vv = *reinterpret_cast<const u32x2*>(
                &sV[(2 * t2 + tt) * VP + 2 * tx + 16 * u]);
  #pragma unroll
            for (int i = 0; i < 4; ++i) {
              const unsigned pk = tt ? pa[i].y : pa[i].x;
              o[i][2 * u] = dot2u(pk, vv.x, o[i][2 * u]);
              o[i][2 * u + 1] = dot2u(pk, vv.y, o[i][2 * u + 1]);
            }
          }
        }
      }
    }
  }

  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float lt = l[i];
    lt += __shfl_xor(lt, 1);
    lt += __shfl_xor(lt, 2);
    lt += __shfl_xor(lt, 4);
    const float inv = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
    const int q = q0 + ty + 16 * i;
    if (q < S) {
      unsigned* dst = reinterpret_cast<unsigned*>(
          out + (static_cast<size_t>(q) * H + head) * HEAD_DIM + 2 * tx);
  #pragma unroll
      for (int u = 0; u < kAccPairs; ++u) {
        if (2 * tx + 16 * u < HEAD_DIM)
          dst[8 * u] = pack_h2(o[i][2 * u] * inv, o[i][2 * u + 1] * inv);
      }
    }
  }
#else
  (void)qkv;
  (void)out;
  (void)cu_seqlens;
  (void)n_seq;
  (void)S;
  (void)H;
  (void)nq_blocks;
  (void)cs;
#endif
}

}  // namespace qwen_vit_rdna2
}  // namespace vllm

namespace {
namespace qv = vllm::qwen_vit_rdna2;

bool on_gfx1030() {
  const hipDeviceProp_t* p = at::cuda::getCurrentDeviceProperties();
  return std::strncmp(p->gcnArchName, "gfx1030", 7) == 0;
}

bool aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

unsigned blocks_for(int64_t n, int64_t per_block) {
  const int64_t b = (n + per_block - 1) / per_block;
  TORCH_CHECK(b < (int64_t{1} << 31), "qwen_vit_rdna2: grid too large");
  return static_cast<unsigned>(b);
}
}  // namespace

void qwen_vit_rope_qk_rdna2(torch::Tensor qkv, torch::Tensor cos,
                            torch::Tensor sin) {
  TORCH_CHECK(on_gfx1030(), "qwen_vit_rope_qk_rdna2: needs a gfx1030 device");
  TORCH_CHECK(qkv.is_cuda() && cos.is_cuda() && sin.is_cuda(),
              "qwen_vit_rope_qk_rdna2: tensors must be on HIP device");
  TORCH_CHECK(qkv.scalar_type() == torch::kHalf,
              "qwen_vit_rope_qk_rdna2: qkv must be fp16");
  TORCH_CHECK(qkv.dim() == 4 && qkv.is_contiguous() && qkv.size(1) == 3,
              "qwen_vit_rope_qk_rdna2: qkv must be contiguous [S, 3, H, D]");
  const int64_t S = qkv.size(0);
  const int64_t H = qkv.size(2);
  const int64_t D = qkv.size(3);
  TORCH_CHECK(D > 0 && (D % 2) == 0,
              "qwen_vit_rope_qk_rdna2: head_dim must be positive even");
  const int64_t halfD = D / 2;
  TORCH_CHECK(cos.dim() == 2 && cos.is_contiguous() && cos.size(0) == S &&
                  cos.size(1) == halfD,
              "qwen_vit_rope_qk_rdna2: cos must be contiguous [S, D/2]");
  TORCH_CHECK(sin.dim() == 2 && sin.is_contiguous() && sin.size(0) == S &&
                  sin.size(1) == halfD &&
                  sin.scalar_type() == cos.scalar_type(),
              "qwen_vit_rope_qk_rdna2: sin must match cos shape and dtype");
  if (S == 0 || H == 0) return;

  const at::cuda::OptionalCUDAGuard guard(device_of(qkv));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t total_pairs = S * 2 * H * halfD;
  if (cos.scalar_type() == torch::kHalf) {
    qv::rope_qk_kernel<__half>
        <<<blocks_for(total_pairs, 256), 256, 0, stream>>>(
            static_cast<_Float16*>(qkv.data_ptr()),
            reinterpret_cast<const __half*>(cos.data_ptr()),
            reinterpret_cast<const __half*>(sin.data_ptr()), total_pairs,
            static_cast<int>(H), static_cast<int>(D));
  } else if (cos.scalar_type() == torch::kFloat) {
    qv::rope_qk_kernel<float><<<blocks_for(total_pairs, 256), 256, 0, stream>>>(
        static_cast<_Float16*>(qkv.data_ptr()), cos.data_ptr<float>(),
        sin.data_ptr<float>(), total_pairs, static_cast<int>(H),
        static_cast<int>(D));
  } else {
    TORCH_CHECK(false,
                "qwen_vit_rope_qk_rdna2: cos/sin must be fp16 or fp32, got ",
                cos.scalar_type());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qwen_vit_attention_rdna2(torch::Tensor qkv, torch::Tensor cu_seqlens,
                              torch::Tensor out, double scale) {
  TORCH_CHECK(on_gfx1030(), "qwen_vit_attention_rdna2: needs a gfx1030 device");
  TORCH_CHECK(qkv.is_cuda() && cu_seqlens.is_cuda() && out.is_cuda(),
              "qwen_vit_attention_rdna2: tensors must be on HIP device");
  TORCH_CHECK(
      qkv.scalar_type() == torch::kHalf && out.scalar_type() == torch::kHalf &&
          cu_seqlens.scalar_type() == torch::kInt,
      "qwen_vit_attention_rdna2: qkv/out must be fp16 and cu_seqlens int32");
  TORCH_CHECK(qkv.dim() == 4 && qkv.is_contiguous() && qkv.size(1) == 3,
              "qwen_vit_attention_rdna2: qkv must be contiguous [S, 3, H, D]");
  TORCH_CHECK(out.dim() == 3 && out.is_contiguous() &&
                  out.size(0) == qkv.size(0) && out.size(1) == qkv.size(2) &&
                  out.size(2) == qkv.size(3),
              "qwen_vit_attention_rdna2: out must be contiguous [S, H, D]");
  TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.is_contiguous() &&
                  cu_seqlens.size(0) >= 2,
              "qwen_vit_attention_rdna2: cu_seqlens must be contiguous [N+1]");
  TORCH_CHECK(aligned16(qkv.data_ptr()) && aligned16(out.data_ptr()),
              "qwen_vit_attention_rdna2: qkv and out must be 16-byte aligned");

  const int64_t S = qkv.size(0);
  const int64_t H = qkv.size(2);
  const int64_t D = qkv.size(3);
  const int64_t n_seq = cu_seqlens.size(0) - 1;
  TORCH_CHECK(D == 64 || D == 72,
              "qwen_vit_attention_rdna2: unsupported head_dim ", D);
  if (S == 0 || H == 0) return;

  const int64_t nq_blocks = (S + qv::BQ - 1) / qv::BQ;
  const int64_t total_blocks = H * nq_blocks;
  TORCH_CHECK(total_blocks < (int64_t{1} << 31),
              "qwen_vit_attention_rdna2: grid too large");

  const at::cuda::OptionalCUDAGuard guard(device_of(qkv));
  auto stream = at::cuda::getCurrentCUDAStream();
  const float cs = static_cast<float>(scale) * qv::kLog2e;

  if (D == 64) {
    qv::attention_kernel<64>
        <<<static_cast<unsigned>(total_blocks), qv::THREADS, 0, stream>>>(
            static_cast<const _Float16*>(qkv.data_ptr()),
            static_cast<_Float16*>(out.data_ptr()), cu_seqlens.data_ptr<int>(),
            static_cast<int>(n_seq), static_cast<int>(S), static_cast<int>(H),
            static_cast<int>(nq_blocks), cs);
  } else {
    qv::attention_kernel<72>
        <<<static_cast<unsigned>(total_blocks), qv::THREADS, 0, stream>>>(
            static_cast<const _Float16*>(qkv.data_ptr()),
            static_cast<_Float16*>(out.data_ptr()), cu_seqlens.data_ptr<int>(),
            static_cast<int>(n_seq), static_cast<int>(S), static_cast<int>(H),
            static_cast<int>(nq_blocks), cs);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

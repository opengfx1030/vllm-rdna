# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-weight fp16 decode GEMV on gfx1030: gemv_f16_rdna2 vs rocBLAS vs variants.

Weights rotate over copies totalling > 512 MiB, so every call streams from HBM
(the 128 MiB Infinity Cache cannot hold them), as a decode step does. Variants
are compiled here with load_inline (one templated kernel):

  W   waves per block            U   16-byte loads in flight per lane
  R   output rows per wave (one x load feeds R rows)
  NT  non-temporal weight loads  ST  rows start their K walk at a staggered
                                     offset (breaks power-of-two lockstep)

Every variant is checked against gemv_f16_rdna2. Times are graph replays,
median of rounds, in microseconds; GB/s counts weight bytes only.

  HIP_VISIBLE_DEVICES=<gpu> python benchmarks/kernels/benchmark_rdna2_gemv_f16_cold.py
"""

# Closures are captured into a CUDA graph in the same loop iteration.
# ruff: noqa: B023

import argparse
import itertools
import statistics

import torch
from torch.utils.cpp_extension import load_inline

import vllm._custom_ops  # noqa: F401  (registers _rocm_C)

SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_fp16.h>

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 ld_nt(const uint4* p) {
  const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
  return make_uint4(v.x, v.y, v.z, v.w);
}

template <int W, int U, int R, int MT, bool NT, bool ST>
__global__ void __launch_bounds__(W * 32)
    gemv_k(const half* __restrict__ x, const half* __restrict__ w,
           half* __restrict__ y, int N, int K) {
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n0 = (blockIdx.x * W + wave) * R;
  if (n0 >= N) return;
  const int K8 = K / 8;
  const uint4* __restrict__ xr = reinterpret_cast<const uint4*>(x);
  float acc[R][MT];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < MT; m++) acc[r][m] = 0.f;
  // stagger: rotate the K walk by a row-dependent multiple of 32*U chunks
  const int step = 32 * U;
  const int nsteps = (K8 + step - 1) / step;
  const int rot = ST ? ((n0 / R) % nsteps) : 0;
  for (int s0 = 0; s0 < nsteps; s0++) {
    int s = s0 + rot;
    if (s >= nsteps) s -= nsteps;
    const int i = s * step + lane;
    uint4 wq[R][U];
#pragma unroll
    for (int r = 0; r < R; r++) {
      const uint4* wrow = reinterpret_cast<const uint4*>(w + (size_t)(n0 + r) * K);
#pragma unroll
      for (int u = 0; u < U; u++) {
        const int idx = i + 32 * u;
        const bool ok = idx < K8 && (n0 + r) < N;
        if (NT)
          wq[r][u] = ok ? ld_nt(wrow + idx) : make_uint4(0, 0, 0, 0);
        else
          wq[r][u] = ok ? wrow[idx] : make_uint4(0, 0, 0, 0);
      }
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int idx = i + 32 * u;
      if (idx < K8) {
#pragma unroll
        for (int m = 0; m < MT; m++) {
          const uint4 xq = xr[(size_t)m * K8 + idx];
          const half2* xh = reinterpret_cast<const half2*>(&xq);
#pragma unroll
          for (int r = 0; r < R; r++) {
            const half2* wh = reinterpret_cast<const half2*>(&wq[r][u]);
            float a = acc[r][m];
            a = __builtin_amdgcn_fdot2(wh[0], xh[0], a, false);
            a = __builtin_amdgcn_fdot2(wh[1], xh[1], a, false);
            a = __builtin_amdgcn_fdot2(wh[2], xh[2], a, false);
            a = __builtin_amdgcn_fdot2(wh[3], xh[3], a, false);
            acc[r][m] = a;
          }
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
      for (int off = 16; off >= 1; off >>= 1)
        acc[r][m] += __shfl_xor(acc[r][m], off);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < R; r++)
      if (n0 + r < N)
#pragma unroll
        for (int m = 0; m < MT; m++)
          y[(size_t)m * N + n0 + r] = __float2half(acc[r][m]);
  }
}

template <int W, int U, int R, int MT, bool NT, bool ST>
void run(const torch::Tensor& x, const torch::Tensor& w, torch::Tensor& y) {
  const int N = w.size(0), K = w.size(1);
  const int rows = W * R;
  gemv_k<W, U, R, MT, NT, ST><<<(N + rows - 1) / rows, W * 32, 0,
                                at::cuda::getCurrentCUDAStream()>>>(
      (const half*)x.data_ptr(), (const half*)w.data_ptr(), (half*)y.data_ptr(), N, K);
}

#define CASE(W, U, R, MT, NT, ST)                                          \
  if (w_ == W && u_ == U && r_ == R && mt_ == MT && nt_ == NT && st_ == ST) \
    return run<W, U, R, MT, NT, ST>(x, w, y);

void gemv(torch::Tensor x, torch::Tensor w, torch::Tensor y, int64_t w_,
          int64_t u_, int64_t r_, int64_t nt_, int64_t st_) {
  const int mt_ = x.size(0);
#define ALL(MT)                                                    \
  CASE(8, 4, 1, MT, 0, 0) CASE(8, 4, 1, MT, 1, 0) CASE(8, 4, 1, MT, 0, 1) \
  CASE(8, 4, 1, MT, 1, 1) CASE(8, 2, 1, MT, 0, 0) CASE(8, 1, 1, MT, 0, 0) \
  CASE(8, 8, 1, MT, 0, 0) CASE(4, 4, 1, MT, 0, 0) CASE(2, 4, 1, MT, 0, 0) \
  CASE(4, 2, 2, MT, 0, 0) CASE(8, 2, 2, MT, 0, 0) CASE(4, 4, 2, MT, 0, 0) \
  CASE(8, 2, 2, MT, 1, 1) CASE(4, 2, 2, MT, 1, 1) CASE(4, 2, 4, MT, 0, 0) \
  CASE(2, 2, 4, MT, 0, 0) CASE(4, 4, 1, MT, 1, 1) CASE(2, 4, 1, MT, 1, 1)
  ALL(1)
  ALL(8)
  TORCH_CHECK(false, "variant not instantiated");
}
"""

VARIANTS = [
    # (W, U, R, NT, ST)
    (8, 4, 1, 0, 0),  # = gemv_f16_rdna2 for N >= 1152
    (8, 4, 1, 1, 0),
    (8, 4, 1, 0, 1),
    (8, 4, 1, 1, 1),
    (8, 2, 1, 0, 0),
    (8, 1, 1, 0, 0),
    (8, 8, 1, 0, 0),
    (4, 4, 1, 0, 0),
    (2, 4, 1, 0, 0),
    (4, 4, 1, 1, 1),
    (2, 4, 1, 1, 1),
    (4, 2, 2, 0, 0),
    (8, 2, 2, 0, 0),
    (4, 4, 2, 0, 0),
    (8, 2, 2, 1, 1),
    (4, 2, 2, 1, 1),
    (4, 2, 4, 0, 0),
    (2, 2, 4, 0, 0),
]

SHAPES = [
    (62080, 2048),
    (3072, 2048),
    (2560, 2048),
    (2048, 2048),
    (272, 8192),
    (8192, 256),
]


def _graph_us(fns, rounds: int = 15) -> float:
    for f in fns[:3]:
        f()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in fns:
            f()
    times = []
    for _ in range(rounds):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) * 1e3 / len(fns))
    return statistics.median(times)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, nargs="+", default=[1, 8])
    p.add_argument("--pool-mib", type=int, default=768)
    p.add_argument("--compile-only", action="store_true")
    args = p.parse_args()
    ext = load_inline(
        name="gemv_cold_variants",
        cpp_sources="void gemv(torch::Tensor x, torch::Tensor w, torch::Tensor y,"
        " int64_t w_, int64_t u_, int64_t r_, int64_t nt_, int64_t st_);",
        cuda_sources=SRC,
        functions=["gemv"],
        extra_cuda_cflags=["-O3", "--offload-arch=gfx1030"],
        verbose=False,
    )
    if args.compile_only:
        print("compiled", ext.gemv)
        return
    dev = "cuda"
    torch.manual_seed(0)
    for (n, k), m in itertools.product(SHAPES, args.m):
        nbytes = n * k * 2
        copies = max(2, (args.pool_mib << 20) // nbytes + 1)
        ws = [
            torch.randn(n, k, device=dev, dtype=torch.float16) * 0.02
            for _ in range(copies)
        ]
        x = torch.randn(m, k, device=dev, dtype=torch.float16)
        y = torch.empty(m, n, device=dev, dtype=torch.float16)
        ref = torch.ops._rocm_C.gemv_f16_rdna2(x, ws[0], None)
        res = {}
        res["rdna2"] = _graph_us(
            [lambda w=w: torch.ops._rocm_C.gemv_f16_rdna2(x, w, None) for w in ws]
        )
        res["rocblas"] = _graph_us(
            [lambda w=w: torch.nn.functional.linear(x, w) for w in ws]
        )
        for v in VARIANTS:
            W, U, R, NT, ST = v
            ext.gemv(x, ws[0], y, W, U, R, NT, ST)
            torch.accelerator.synchronize()
            if not torch.allclose(y.float(), ref.float(), atol=2e-2, rtol=2e-2):
                res[str(v)] = float("nan")
                continue
            res[str(v)] = _graph_us(
                [lambda w=w, v=v: ext.gemv(x, w, y, *v) for w in ws]
            )
        best = min((t, name) for name, t in res.items() if t == t)
        print(f"\nN={n} K={k} M={m}  ({nbytes / 2**20:.1f} MiB/call, {copies} copies)")
        for name, t in sorted(res.items(), key=lambda kv: kv[1]):
            gbps = nbytes / (t * 1e-6) / 1e9 if t == t else 0
            mark = " <- best" if name == best[1] else ""
            print(f"  {name:>18} {t:9.2f} us {gbps:6.0f} GB/s{mark}")


if __name__ == "__main__":
    main()

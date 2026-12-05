# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""fp16 prefill GEMM on gfx1030: the dense HIP designs vs rocBLAS (F.linear).

For each weight shape [N, K] and batch M, times rocBLAS and every design of
rdna_hint_flex_dense_gemm_rdna2 (designs 0..11, see
csrc/rocm/rdna_hint_flex_dense_gemm_rdna2.cu), and checks whether a token's
output row depends on M or on the design: the first rows of every (M, design)
result are compared bitwise with design 0 at the largest M, and rocBLAS rows
with rocBLAS at the largest M. Weights rotate over a pool larger than the
128 MiB Infinity Cache. Times are CUDA-graph replays, median, microseconds.
Up to 32 rows the decode kernels (gemv_f16_rdna2, and rdna_gemm_smallm where
it takes the shape) are timed too.
Set the serving TunableOp environment so rocBLAS runs what serving runs.

  HIP_VISIBLE_DEVICES=<gpu> python \\
      benchmarks/kernels/benchmark_rdna2_dense_prefill_gemm.py
"""

# Closures are captured into a CUDA graph in the same loop iteration.
# ruff: noqa: B023

import argparse
import statistics

import torch

import vllm._custom_ops  # noqa: F401  (registers _rocm_C)

SHAPES = [
    (3072, 2048),
    (2560, 2048),
    (2048, 2048),
    (2048, 1024),
    (62080, 2048),
    (640, 2048),
    (256, 2048),
    (272, 8192),
    (8192, 256),
]
DESIGNS = range(12)
ROWS = 16  # rows compared for batch/design invariance


def _graph_us(fns, rounds: int = 10) -> float:
    for f in fns[:2]:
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
    p.add_argument(
        "--m",
        type=int,
        nargs="+",
        default=[9, 12, 16, 20, 24, 32, 64, 128, 160, 256, 512, 1024, 2048],
    )
    p.add_argument("--pool-mib", type=int, default=384)
    args = p.parse_args()
    dev = "cuda"
    op = torch.ops._rocm_C.rdna_hint_flex_dense_gemm_rdna2
    torch.manual_seed(0)
    mmax = max(args.m)
    for n, k in SHAPES:
        copies = max(2, min(16, (args.pool_mib << 20) // (n * k * 2) + 1))
        ws = [
            torch.randn(n, k, device=dev, dtype=torch.float16) * 0.02
            for _ in range(copies)
        ]
        xa = torch.randn(mmax, k, device=dev, dtype=torch.float16)
        base = torch.empty(mmax, n, device=dev, dtype=torch.float16)
        op(xa, ws[0], base, 0)
        lin_base = torch.mm(xa, ws[0].t())
        ref = xa[:ROWS].float() @ ws[0].float().t()
        print(f"\nN={n} K={k} ({copies} weight copies)")
        print(
            f"{'M':>5} {'rocblas':>9} "
            + " ".join(f"{'d' + str(d):>9}" for d in DESIGNS)
            + "  best  speedup  rows==d0@max  rocblas rows vs M=max"
        )
        for m in args.m:
            x = xa[:m]
            out = torch.empty(m, n, device=dev, dtype=torch.float16)
            res = {"rocblas": _graph_us([lambda w=w: torch.mm(x, w.t()) for w in ws])}
            other = {}
            if m <= 32:
                other["gemv"] = _graph_us(
                    [
                        lambda w=w: torch.ops._rocm_C.gemv_f16_rdna2(x, w, None)
                        for w in ws
                    ]
                )
                try:
                    torch.ops._rocm_C.rdna_gemm_smallm(x, ws[0])
                    other["smallm"] = _graph_us(
                        [
                            lambda w=w: torch.ops._rocm_C.rdna_gemm_smallm(x, w)
                            for w in ws
                        ]
                    )
                except RuntimeError:
                    pass
            lin = torch.mm(x, ws[0].t())
            same = []
            for d in DESIGNS:
                try:
                    op(x, ws[0], out, d)
                except RuntimeError:
                    res[d] = float("nan")
                    continue
                r = min(ROWS, m)
                err = (out[:r].float() - ref[:r]).abs().max().item()
                if err > 5e-2:
                    res[d] = float("nan")
                    same.append(f"d{d}:BAD{err:.2g}")
                    continue
                if torch.equal(out[:r], base[:r]):
                    same.append(f"d{d}")
                res[d] = _graph_us([lambda w=w, d=d: op(x, w, out, d) for w in ws])
            ok = {d: t for d, t in res.items() if d != "rocblas" and t == t}
            bd = min(ok, key=ok.get) if ok else None
            sp = res["rocblas"] / ok[bd] if bd is not None else float("nan")
            lin_same = torch.equal(lin[: min(ROWS, m)], lin_base[: min(ROWS, m)])
            print(
                f"{m:>5} {res['rocblas']:>9.1f} "
                + " ".join(f"{res.get(d, float('nan')):>9.1f}" for d in DESIGNS)
                + f"  d{bd}  {sp:6.2f}x  {','.join(same) or '-':<18}"
                f" {'same' if lin_same else 'differs'}"
                + "".join(f"  {k} {v:.1f}" for k, v in other.items())
            )


if __name__ == "__main__":
    main()

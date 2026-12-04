# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Latency of the gfx1030 unquantized MoE decode kernels (gate_up+SiLU, down).

Default geometry: Qwen4-35B-A3B at TP4/EP4 (hidden 2048, intermediate 512,
64 local of 256 experts, top-8), the expert map of EP rank 0. Routing is
uniform over the global experts, so about a quarter of the pairs are local.
Each op is captured 50 times in one CUDA graph (decode runs in graphs, so
launch overhead is not what is measured) and the replay is timed.

  HIP_VISIBLE_DEVICES=<gpu> python benchmarks/kernels/benchmark_rdna2_unquantized_moe.py
"""

import argparse
import statistics

import torch

import vllm._custom_ops  # noqa: F401  (registers _rocm_C)


def _graph_us(fn, reps: int = 50, rounds: int = 20) -> float:
    for _ in range(3):
        fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    times = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        g.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / reps)
    return statistics.median(times)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--inter", type=int, default=512)
    p.add_argument("--e-local", type=int, default=64)
    p.add_argument("--e-global", type=int, default=256)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--m", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 48])
    args = p.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    k, n = args.hidden, args.inter
    w13 = torch.randn(args.e_local, 2 * n, k, device=dev, dtype=torch.float16) * 0.05
    w2 = torch.randn(args.e_local, k, n, device=dev, dtype=torch.float16) * 0.05
    emap = torch.full((args.e_global,), -1, dtype=torch.int32, device=dev)
    emap[: args.e_local] = torch.arange(args.e_local, dtype=torch.int32, device=dev)
    ops = torch.ops._rocm_C
    print(
        f"hidden {k} inter {n} experts {args.e_local}/{args.e_global} top-{args.topk}"
    )
    print(f"{'M':>4} {'local pairs':>11} {'gate_up us':>11} {'down us':>9} {'GB/s':>7}")
    for m in args.m:
        x = torch.randn(m, k, device=dev, dtype=torch.float16) * 0.1
        ids = torch.stack(
            [torch.randperm(args.e_global, device=dev)[: args.topk] for _ in range(m)]
        ).int()
        w = torch.rand(m, args.topk, device=dev, dtype=torch.float32)
        act = torch.empty(m * args.topk, n, device=dev, dtype=torch.float16)
        slot = torch.empty(m, args.topk, k, device=dev, dtype=torch.float16)
        flat = ids.reshape(-1)

        def gate_up(x=x, flat=flat, act=act):
            ops.moe_gate_up_silu_unquantized_rdna2(
                x, w13, flat, emap, act, args.topk, n, k
            )

        def down(act=act, flat=flat, w=w, slot=slot):
            ops.moe_down_unquantized_rdna2(
                act, w2, flat, emap, w.reshape(-1), True, slot, args.topk, n, k
            )

        local = int((emap[flat.long()] >= 0).sum())
        gu, dn = _graph_us(gate_up), _graph_us(down)
        gbytes = local * 3 * n * k * 2 / 1e9
        gbps = gbytes / ((gu + dn) * 1e-6)
        print(f"{m:>4} {local:>11} {gu:>11.2f} {dn:>9.2f} {gbps:>7.0f}")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Latency of the gfx1030 unquantized MoE experts (Rdna2UnquantizedExperts.apply).

Default geometry: Qwen4-35B-A3B at TP4/EP4 (hidden 2048, intermediate 512,
64 local of 256 experts, top-8), the expert map of EP rank 0, uniform routing
(about a quarter of the pairs are local). Two paths per batch size:

  pair     the pair GEMV (one weight read per routed (token, expert) pair)
  grouped  the grouped FP16 GEMM (one weight read per active expert)

Weights rotate over sets totalling > 512 MiB so every call streams them from
HBM, as a decode step does. Each config is captured in one CUDA graph; times
are microseconds per call (median of rounds).

  HIP_VISIBLE_DEVICES=<gpu> python benchmarks/kernels/benchmark_rdna2_unquantized_moe.py
"""

# Closures are captured into a CUDA graph in the same loop iteration.
# ruff: noqa: B023

import argparse
import statistics

import torch

import vllm._custom_ops  # noqa: F401  (registers _rocm_C)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.rdna2_unquantized_moe import (
    Rdna2UnquantizedExperts,
)


def _graph_us(fns, rounds: int = 15) -> float:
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
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--inter", type=int, default=512)
    p.add_argument("--e-local", type=int, default=64)
    p.add_argument("--e-global", type=int, default=256)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--pool-mib", type=int, default=768)
    p.add_argument(
        "--m", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16, 24, 32, 48, 64]
    )
    args = p.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    k, n = args.hidden, args.inter
    cfg = FusedMoEConfig(
        num_experts=args.e_global,
        experts_per_token=args.topk,
        hidden_dim=k,
        intermediate_size=n,
        num_local_experts=args.e_local,
        num_logical_experts=args.e_global,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.float16,
        device=dev,
        routing_method=RoutingMethodType.Default,
        has_bias=False,
    )
    experts = Rdna2UnquantizedExperts(cfg, FusedMoEQuantConfig.make())
    set_bytes = args.e_local * 3 * n * k * 2
    sets = max(2, (args.pool_mib << 20) // set_bytes + 1)
    weights = [
        (
            torch.randn(args.e_local, 2 * n, k, device=dev, dtype=torch.float16) * 0.05,
            torch.randn(args.e_local, k, n, device=dev, dtype=torch.float16) * 0.05,
        )
        for _ in range(sets)
    ]
    emap = torch.full((args.e_global,), -1, dtype=torch.int32, device=dev)
    emap[: args.e_local] = torch.arange(args.e_local, dtype=torch.int32, device=dev)
    print(
        f"hidden {k} inter {n} experts {args.e_local}/{args.e_global} "
        f"top-{args.topk}, {sets} weight sets of {set_bytes / 2**20:.0f} MiB"
    )
    print(
        f"{'M':>4} {'pairs':>6} {'experts':>8} {'pair us':>9} {'grouped us':>11}"
        f" {'pair GB/s':>10} {'grp GB/s':>9}"
    )
    for m in args.m:
        x = torch.randn(m, k, device=dev, dtype=torch.float16) * 0.1
        ids = torch.stack(
            [torch.randperm(args.e_global, device=dev)[: args.topk] for _ in range(m)]
        ).int()
        tw = torch.rand(m, args.topk, device=dev, dtype=torch.float32)
        width = max(n, k)
        ws13 = torch.empty(m * args.topk * width, device=dev, dtype=torch.float16)
        ws2 = torch.empty(
            m * args.topk * max(2 * n, k), device=dev, dtype=torch.float16
        )
        out = torch.empty(m, k, device=dev, dtype=torch.float16)
        local = emap[ids.long()]
        pairs = int((local >= 0).sum())
        uniq = int(local[local >= 0].unique().numel())

        def call(w13, w2):
            experts.apply(
                output=out,
                hidden_states=x,
                w1=w13,
                w2=w2,
                topk_weights=tw,
                topk_ids=ids,
                activation=MoEActivation.SILU,
                global_num_experts=args.e_global,
                expert_map=emap,
                a1q_scale=None,
                a2_scale=None,
                workspace13=ws13,
                workspace2=ws2,
                expert_tokens_meta=None,
                apply_router_weight_on_input=False,
            )

        res = {}
        for path, thr in (("pair", 1 << 30), ("grouped", 1)):
            experts.prefill_min_tokens = thr
            res[path] = _graph_us(
                [lambda w13=w13, w2=w2: call(w13, w2) for w13, w2 in weights]
            )
        pair_gb = pairs * 3 * n * k * 2 / 1e9
        uniq_gb = uniq * 3 * n * k * 2 / 1e9
        print(
            f"{m:>4} {pairs:>6} {uniq:>8} {res['pair']:>9.1f} {res['grouped']:>11.1f}"
            f" {pair_gb / (res['pair'] * 1e-6):>10.0f}"
            f" {uniq_gb / (res['grouped'] * 1e-6):>9.0f}"
        )


if __name__ == "__main__":
    main()

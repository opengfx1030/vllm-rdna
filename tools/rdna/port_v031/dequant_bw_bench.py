#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bandwidth ceiling for the VLLM_RDNA_DENSE_INT8_ONLY prefill dequant.

The served HC per-rank pair is down 336x10240 and up 10240x320 int8, so one
pair reads 6,717,440 B of int8 and writes 13,434,880 B of fp16 (20,152,320 B
total). `--dequant-only` in hc_mix_crossover_bench.py times the two shipped
`torch.mul` launches over 24 such pairs (160 MB of int8, cold), which is what
this script prices against alternative kernels on the same box:

    mul     torch.mul(w_i8, scale[:, None], out=buf)   shipped path
    cast    buf.copy_(w_i8)                            conversion, no scale
    copy    dst.copy_(src)                             fp16 copy moving the
                                                       same total bytes
    expand  dst.view(-1, 2).copy_(src[:, None])        the 1:2 read/write mix
                                                       without the conversion
    fill    buf.fill_(0)                               the fp16 write only
    peak    dst.copy_(src) on a 128 MiB fp16 buffer    box copy peak
    dequant vllm ...rdna_dense_int8.dequant            the live dispatch

Every arm runs in its own process (`--arm`), captures a graph over 24 distinct
weight sets, and reports us per pair (the two launches of the HC pair), bytes
moved and GB/s. Run it with GPU_MAX_HW_QUEUES=4 and one HIP_VISIBLE_DEVICES.

    HIP_VISIBLE_DEVICES=0 GPU_MAX_HW_QUEUES=4 \
        python tools/rdna/port_v031/dequant_bw_bench.py --arm mul --replays 20
"""

import argparse
import functools

import torch

HC, HIDDEN, LORA, DOWN_N = 4, 2560, 320, 336
K = HC * HIDDEN
PAIR_ELEMS = DOWN_N * K + K * LORA
PAIR_BYTES = 3 * PAIR_ELEMS  # int8 read + fp16 write per pair
NSETS = max(1, -(-160_000_000 // PAIR_ELEMS))


def _pair(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_down = torch.randint(
        -127, 128, (DOWN_N, K), device="cuda", generator=g, dtype=torch.int8
    )
    w_up = torch.randint(
        -127, 128, (K, LORA), device="cuda", generator=g, dtype=torch.int8
    )
    s_down = (torch.rand(DOWN_N, device="cuda", generator=g) * 0.01).half()
    s_up = (torch.rand(K, device="cuda", generator=g) * 0.01).half()
    return (w_down, s_down), (w_up, s_up)


def _dequant_pair(down, up):
    from vllm.model_executor.layers.rdna_dense_int8 import dequant

    dequant(*down)
    dequant(*up)


def _mul_pair(down, up, bufs):
    torch.mul(down[0], down[1][:, None], out=bufs[0])
    torch.mul(up[0], up[1][:, None], out=bufs[1])


def _cast_pair(down, up, bufs):
    bufs[0].copy_(down[0])
    bufs[1].copy_(up[0])


def _copy_pair(down, up, bufs, srcs):
    bufs[0].copy_(srcs[0])
    bufs[1].copy_(srcs[1])


def _expand_pair(down, up, bufs, srcs):
    bufs[0].view(-1, 2).copy_(srcs[0].unsqueeze(1))
    bufs[1].view(-1, 2).copy_(srcs[1].unsqueeze(1))


def _fill_pair(down, up, bufs):
    bufs[0].fill_(0)
    bufs[1].fill_(0)


def timeit_cold(calls, replays):
    for f in calls[:3]:
        f()
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in calls:
            f()
    g.replay()
    torch.accelerator.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(replays):
        g.replay()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) * 1000 / (replays * len(calls))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arm",
        required=True,
        choices=["mul", "cast", "copy", "expand", "fill", "peak", "dequant"],
    )
    ap.add_argument("--replays", type=int, default=20)
    args = ap.parse_args()

    torch.cuda.init()
    print(
        f"arm={args.arm} gpu={torch.cuda.get_device_name(0)} "
        f"torch={torch.__version__} hip={torch.version.hip} sets={NSETS}"
    )

    if args.arm == "peak":
        n = 64 << 20  # 128 MiB fp16
        src = torch.empty(n, dtype=torch.float16, device="cuda")
        dst = torch.empty_like(src)
        us = timeit_cold([functools.partial(dst.copy_, src)], args.replays)
        b = 2 * n * 2
        print(f"copy 128MiB {us:.1f} us  {b} B  {b / us / 1e3:.1f} GB/s")
        return

    pairs = [_pair(1000 * i) for i in range(NSETS)]
    bufs = (
        torch.empty((DOWN_N, K), dtype=torch.float16, device="cuda"),
        torch.empty((K, LORA), dtype=torch.float16, device="cuda"),
    )
    if args.arm == "mul":
        calls = [functools.partial(_mul_pair, d, u, bufs) for d, u in pairs]
        moved = PAIR_BYTES
    elif args.arm == "cast":
        calls = [functools.partial(_cast_pair, d, u, bufs) for d, u in pairs]
        moved = PAIR_BYTES
    elif args.arm == "dequant":
        calls = [functools.partial(_dequant_pair, d, u) for d, u in pairs]
        moved = PAIR_BYTES
    elif args.arm == "fill":
        calls = [functools.partial(_fill_pair, d, u, bufs) for d, u in pairs]
        moved = PAIR_BYTES * 2 // 3  # the fp16 write only
    elif args.arm == "expand":
        # A write-only broadcast of an fp16 src: the same 1:2 read/write mix
        # as int8 -> fp16 without the conversion.
        srcs = [
            (
                torch.empty((DOWN_N * K) // 2, dtype=torch.float16, device="cuda"),
                torch.empty((K * LORA) // 2, dtype=torch.float16, device="cuda"),
            )
            for _ in pairs
        ]
        calls = [
            functools.partial(_expand_pair, d, u, bufs, s)
            for (d, u), s in zip(pairs, srcs)
        ]
        moved = PAIR_BYTES
    else:
        # One fp16 src per pair of half the total traffic; a copy reads and
        # writes equal bytes, so 2 * src bytes == the mul arm's total.
        srcs = [
            (
                torch.empty((DOWN_N, K), dtype=torch.float16, device="cuda"),
                torch.empty((K, LORA), dtype=torch.float16, device="cuda"),
            )
            for _ in pairs
        ]
        calls = [
            functools.partial(_copy_pair, d, u, bufs, s)
            for (d, u), s in zip(pairs, srcs)
        ]
        moved = PAIR_BYTES

    us = timeit_cold(calls, args.replays)
    print(
        f"{args.arm} {us:.1f} us/pair  {moved} B  {moved / us / 1e3:.1f} GB/s  "
        f"({us / 2:.1f} us per launch)"
    )


if __name__ == "__main__":
    main()

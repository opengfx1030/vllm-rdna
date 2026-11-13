# One-shot probe: how close does the production MoE W4A8 sdot4 GEMM run to the
# measured v_dot4_i32_i8 ceiling (39.19 GMAC/s)?  Same shape family the serving
# W4A8 arm takes (compressed-tensors int4, g=32, block_m=8, EP4 rank = 128
# experts).  If W4A8 sits near the dot4 ceiling, dot8 (measured 2x, 78.31
# GMAC/s) halves expert-prefill ALU time; if it sits far below, the kernel is
# LDS/global-bound and the dot swap buys nothing.  Run on a free card only.
#
#   HIP_VISIBLE_DEVICES=<free gpu> .venv/bin/python tools/rdna2/moe_dot_rate_probe.py
import os
import statistics
import torch

torch.manual_seed(0)
dev = "cuda"
from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (  # noqa: E402
    moe_align_block_size,
)

# measured ceilings, InferRDNA tools/gpu-profile 2026-08-18 (72 CU @ 2570 MHz)
CEIL = {"w4a8": 39.19, "w4a16": 20.60}  # GMAC/s


def pack(q):  # q [E,K,N] int in [0,16) -> [E,K//8,N] packed+shuffled
    E, K, N = q.shape
    p = torch.zeros(E, K // 8, N, dtype=torch.int32, device=dev)
    for i in range(8):
        p |= (q[:, i::8, :] & 0xF) << (i * 4)
    ops.gptq_shuffle(p, 4)  # vectorized over leading dim
    return p


def qzeros(E, groups, N):
    z = torch.full((groups, N), 7, dtype=torch.int32, device=dev)  # uint4b8 bias-1
    packed = z[..., 0::2] | (z[..., 1::2] << 4)
    return packed.unsqueeze(0).expand(E, -1, -1).contiguous()


def bench(run, iters=30):
    for _ in range(5):
        run()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        run()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def case(tag, E, K, N, top_k, M, bm):
    # random nibbles straight into packed dwords - values do not matter for
    # timing and the serving server holds ~95% of VRAM (no room for [E,K,N])
    w = torch.randint(
        -2**31, 2**31 - 1, (E, K // 8, N), dtype=torch.int32, device=dev
    )
    ops.gptq_shuffle(w, 4)
    groups = K // 32
    scales = (0.02 * torch.rand((E, groups, N), device=dev)).to(torch.float16)
    zeros = qzeros(E, groups, N)
    x = (torch.randn(M, K, device=dev) / 8).to(torch.float16)
    topk_ids = torch.randint(0, E, (M, top_k), dtype=torch.int32, device=dev)
    tw = torch.rand(M * top_k, device=dev)
    tw /= tw.sum(-1, keepdim=True)
    empty = tw.new_empty(0)
    si, ei, ntp = moe_align_block_size(
        topk_ids, bm, E, None, ignore_invalid_experts=True
    )
    padded_rows = int(ntp[0].item() / bm) * bm
    macs = padded_rows * K * N
    out = torch.zeros(M * top_k, N, dtype=torch.float16, device=dev)

    def call8():
        ops.moe_w4a8_gemm_rdna2(
            x, out, w, scales, zeros, empty, si, ei, ntp,
            top_k, bm, False, 0, False,
        )

    def call16():
        ops.moe_gptq_gemm_rdna2(
            x, out, w, scales, zeros, empty, si, ei, ntp,
            top_k, bm, False, 0,
        )

    for name, call in (("w4a8", call8), ("w4a16", call16)):
        t = bench(call)
        g = macs / (t * 1e6)
        print(
            f"{tag:5s} {name:6s} M={M} pad={padded_rows} t={t:7.3f} ms "
            f"{g:6.2f} GMAC/s = {100 * g / CEIL[name]:5.1f}% of {name} ceiling"
        )
    del w, scales, zeros, x, out, si, ei, ntp
    torch.cuda.empty_cache()


if __name__ == "__main__":
    props = torch.cuda.get_device_properties(0)
    print(f"device={props.gcnArchName} busy-card check: run only when idle")
    # w13 (gate_up concat): K=2560 hidden, N=2*640; w2 (down): K=640, N=2560.
    # M=2048 = MAXBAT (production W4A8 shape); M=2560 ~ padded serving rows.
    case("w13", 128, 2560, 1280, 3, 2048, 8)
    case("w2 ", 128, 640, 2560, 3, 2048, 8)
    case("w13", 128, 2560, 1280, 3, 256, 8)

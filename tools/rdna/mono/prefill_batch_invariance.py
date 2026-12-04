# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Does a token's prefill result depend on how many rows share its batch?

Runs each op once on a small batch (one prompt) and once on a large batch
whose first rows are the same tokens (several prompts packed together), then
compares those rows. Qwen4-35B-A3B TP4 shapes. Prints max |diff| and whether
the rows are bitwise equal.

  HIP_VISIBLE_DEVICES=<gpu> python tools/rdna/mono/prefill_batch_invariance.py
"""

import os

import torch

import vllm._custom_ops  # noqa: F401  (registers _rocm_C)

DEV = "cuda"
HC, HIDDEN, LORA = 4, 2048, 256


def report(name, small, big_rows):
    d = (small.float() - big_rows.float()).abs().max().item()
    eq = torch.equal(small, big_rows)
    print(f"  {name:<44} max|diff| {d:9.3e}  {'bitwise' if eq else 'DIFFERS'}")


def linear_case(pairs):
    print("F.linear (rocBLAS, fp16)")
    g = torch.Generator(device=DEV).manual_seed(0)
    for n, k in [
        (3072, 2048),
        (2560, 2048),
        (2048, 2048),
        (2048, 1024),
        (272, 8192),
        (8192, 256),
        (62080, 2048),
    ]:
        w = torch.randn(n, k, generator=g, device=DEV).half() * 0.02
        for small, big in pairs:
            x = torch.randn(big, k, generator=g, device=DEV).half()
            report(
                f"[{n},{k}] M={small} vs {big}",
                torch.nn.functional.linear(x[:small], w),
                torch.nn.functional.linear(x, w)[:small],
            )


def hc_case(pairs):
    from vllm.model_executor.layers import rdna_ops

    print("rdna_hc_mix (HC prefill)")
    g = torch.Generator(device=DEV).manual_seed(1)
    n_down = LORA + HC + 12
    w_down = torch.randn(n_down, HC * HIDDEN, generator=g, device=DEV).half() * 0.01
    w_up = torch.randn(HC * HIDDEN, LORA, generator=g, device=DEV).half() * 0.05
    for label, mode, splits in [
        ("FUSED=0", 0, None),
        ("FUSED=1", 1, None),
        ("FUSED=2", 2, None),
        ("FUSED=2 DOWN_SPLITS=1", 2, "1"),
    ]:
        old = rdna_ops._HC_PREFILL_FUSED
        rdna_ops._HC_PREFILL_FUSED = mode
        if splits:
            os.environ["VLLM_RDNA_HC_DOWN_SPLITS"] = splits
        try:
            for small, big in pairs:
                xn = torch.randn(big, HC * HIDDEN, generator=g, device=DEV).half()
                o_s, i_s = rdna_ops._rdna_hc_mix(
                    xn[:small], w_down, None, None, w_up, None, None, LORA, HC
                )
                o_b, i_b = rdna_ops._rdna_hc_mix(
                    xn, w_down, None, None, w_up, None, None, LORA, HC
                )
                report(f"{label} out M={small} vs {big}", o_s, o_b[:small])
                report(f"{label} inj M={small} vs {big}", i_s, i_b[:small])
        finally:
            rdna_ops._HC_PREFILL_FUSED = old
            os.environ.pop("VLLM_RDNA_HC_DOWN_SPLITS", None)


def ple_gate_case(pairs):
    from vllm.models.qwen4_exp.common.ops.ple import ple_gate

    print("ple_gate")
    g = torch.Generator(device=DEV).manual_seed(2)
    h = 256
    nk, nq, nc = (torch.randn(HC * h, generator=g, device=DEV).half() for _ in range(3))
    for small, big in pairs:
        key = torch.randn(big, HC * h, generator=g, device=DEV).half()
        val = torch.randn(big, h, generator=g, device=DEV).half()
        hid = torch.randn(big, HC * h, generator=g, device=DEV).half()
        gs, ns = ple_gate(
            key[:small], val[:small], hid[:small].contiguous(), nk, nq, nc, 1e-6
        )
        gb, nb = ple_gate(key, val, hid, nk, nq, nc, 1e-6)
        report(f"gated M={small} vs {big}", gs, gb[:small])
        report(f"normed M={small} vs {big}", ns, nb[:small])


def moe_case():
    """Routed experts (TP4/EP4 geometry): the pair GEMV serves batches below
    Rdna2UnquantizedExperts.prefill_min_tokens, the grouped GEMM the rest."""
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

    print("routed MoE (pair GEMV below prefill_min_tokens, grouped GEMM above)")
    k, n, e_loc, e_glob, topk = HIDDEN, 512, 64, 256, 8
    cfg = FusedMoEConfig(
        num_experts=e_glob,
        experts_per_token=topk,
        hidden_dim=k,
        intermediate_size=n,
        num_local_experts=e_loc,
        num_logical_experts=e_glob,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.float16,
        device=DEV,
        routing_method=RoutingMethodType.Default,
        has_bias=False,
    )
    experts = Rdna2UnquantizedExperts(cfg, FusedMoEQuantConfig.make())
    g = torch.Generator(device=DEV).manual_seed(3)
    w13 = torch.randn(e_loc, 2 * n, k, generator=g, device=DEV).half() * 0.05
    w2 = torch.randn(e_loc, k, n, generator=g, device=DEV).half() * 0.05
    emap = torch.full((e_glob,), -1, dtype=torch.int32, device=DEV)
    emap[:e_loc] = torch.arange(e_loc, dtype=torch.int32, device=DEV)
    big = 2048
    x = torch.randn(big, k, generator=g, device=DEV).half() * 0.1
    ids = torch.stack(
        [torch.randperm(e_glob, generator=g, device=DEV)[:topk] for _ in range(big)]
    ).int()
    tw = torch.rand(big, topk, generator=g, device=DEV)

    def run(m, thr):
        experts.prefill_min_tokens = thr
        out = torch.empty(m, k, device=DEV, dtype=torch.float16)
        experts.apply(
            output=out,
            hidden_states=x[:m],
            w1=w13,
            w2=w2,
            topk_weights=tw[:m],
            topk_ids=ids[:m],
            activation=MoEActivation.SILU,
            global_num_experts=e_glob,
            expert_map=emap,
            a1q_scale=None,
            a2_scale=None,
            workspace13=torch.empty(m * topk * max(n, k), device=DEV).half(),
            workspace2=torch.empty(m * topk * max(2 * n, k), device=DEV).half(),
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
        return out

    for small, large in [(20, 160), (300, 2048)]:
        for label, ts, tl in [
            ("threshold 64", 64, 64),
            ("threshold 288", 288, 288),
            ("pair both", 1 << 30, 1 << 30),
            ("grouped both", 1, 1),
        ]:
            report(
                f"{label} M={small} vs {large}", run(small, ts), run(large, tl)[:small]
            )
    experts.prefill_min_tokens = 64


def main() -> None:
    pairs = [(20, 160), (64, 512), (300, 2048)]
    with torch.inference_mode():
        linear_case(pairs)
        hc_case(pairs)
        moe_case()
        try:
            ple_gate_case(pairs)
        except Exception as e:  # noqa: BLE001
            print(f"  ple_gate skipped: {e}")


if __name__ == "__main__":
    main()

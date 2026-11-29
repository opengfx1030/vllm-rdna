# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU + gfx1030 GPU parity tests for HI2 (`"hi2"`, alias `"rdna_hint_flex_v4"`)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from vllm.model_executor.layers.quantization import (
    QUANTIZATION_METHODS,
    get_quantization_config,
)
from vllm.models.inkling2_loop.amd import hi2, loader
from vllm.models.inkling2_loop.amd.glue import Inkling2GlueWorkspace
from vllm.models.inkling2_loop.amd.moe import Inkling2LoopMoE
from vllm.models.inkling2_loop.configs import Inkling2LoopTextConfig


def _pack_lsb(codes: torch.Tensor, nbits: int) -> torch.Tensor:
    per = 32 // nbits
    n = codes.shape[-1]
    c = codes.to(torch.int64).reshape(*codes.shape[:-1], n // per, per)
    shifts = torch.arange(0, 32, nbits, dtype=torch.int64, device=codes.device)
    u = (c << shifts).sum(dim=-1)
    return torch.where(u >= (1 << 31), u - (1 << 32), u).to(torch.int32)


def _pack_int3_interleaved(codes: torch.Tensor) -> torch.Tensor:
    n = codes.shape[-1]
    ng = n // 32
    c = codes.to(torch.int64).reshape(*codes.shape[:-1], ng, 32)
    neg = c < 4
    mag = torch.where(neg, 3 - c, c - 4)
    w0 = _pack_lsb(mag[..., :16], 2)[..., 0]
    w1 = _pack_lsb(mag[..., 16:], 2)[..., 0]
    shifts = torch.arange(32, dtype=torch.int64, device=codes.device)
    w2_u = (neg.to(torch.int64) << shifts).sum(dim=-1)
    w2 = torch.where(w2_u >= (1 << 31), w2_u - (1 << 32), w2_u).to(torch.int32)
    return torch.stack([w0, w1, w2], dim=-1).reshape(*codes.shape[:-1], ng * 3)


def _make_synthetic_stack(
    experts: int,
    parts: int,
    rows_per_part: int,
    k: int,
    *,
    seed: int = 0,
    with_col_scale: bool = True,
    with_cb_tables: bool = True,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    nb_choices = torch.tensor([2, 3, 4], dtype=torch.uint8)
    codes_list: list[torch.Tensor] = []
    co = [0]
    nb_rows = []
    po = [0]
    total_rows = 0
    for _e in range(experts):
        for _p in range(parts):
            r_nb = nb_choices[torch.randint(0, 3, (rows_per_part,), generator=g)]
            nb_rows.append(r_nb)
            for r in range(rows_per_part):
                nb = int(r_nb[r])
                c = torch.randint(0, 1 << nb, (k,), generator=g)
                w = _pack_int3_interleaved(c) if nb == 3 else _pack_lsb(c, nb)
                codes_list.append(w)
                co.append(co[-1] + w.numel())
            total_rows += rows_per_part
            po.append(total_rows)

    out: dict[str, torch.Tensor] = {
        "codes": torch.cat(codes_list),
        "code_off": torch.tensor(co, dtype=torch.int32),
        "row_scale": (0.04 + 0.03 * torch.rand(total_rows, generator=g)).to(
            torch.float16
        ),
        "row_nbits": torch.cat(nb_rows),
        "part_off": torch.tensor(po, dtype=torch.int32),
    }
    if with_col_scale:
        out["col_scale"] = (0.8 + 0.4 * torch.rand(experts, k, generator=g)).to(
            torch.float16
        )
    if with_cb_tables:
        for nb in (2, 3, 4):
            base = hi2.codebook_fp16(nb).float().unsqueeze(0)
            # Slightly asymmetric perturbation so trained QAD tables are exercised.
            delta = 0.04 * (torch.rand(experts * parts, 1 << nb, generator=g) - 0.5)
            out[f"cb{nb}"] = (base + delta).to(torch.float16)
    return out


def _tiny_cfg(hidden: int = 256, inter: int = 192, experts: int = 4, top_k: int = 2):
    return Inkling2LoopTextConfig(
        hidden_size=hidden,
        intermediate_size=inter,
        n_routed_experts=experts,
        num_experts_per_tok=top_k,
        num_attention_heads=4,
        num_key_value_heads=2,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        num_hidden_layers=2,
        n_layers_per_attn_res_block=1,
        loop_config={"core_start": 0, "core_end": 1, "num_passes": 1, "gate_rank": 16},
    )


def _gpu_hi2_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from vllm.platforms.rocm import on_gfx10x

        if not on_gfx10x():
            return False
    except Exception:
        return False
    schemas = {str(s).split("(", 1)[0] for s in torch._C._jit_get_all_schemas()}
    return "_rocm_C::hi2_moe_gemm_rdna2" in schemas


def test_quantization_config_registered():
    from vllm.model_executor.layers.quantization.hi2 import HI2Config

    assert "hi2" in QUANTIZATION_METHODS
    assert "rdna_hint_flex_v4" in QUANTIZATION_METHODS
    cls = get_quantization_config("hi2")
    assert get_quantization_config("rdna_hint_flex_v4") is cls
    cfg = cls.from_config({"quant_method": "hi2", "format_version": "4.1"})
    assert isinstance(cfg, HI2Config)
    assert cfg.get_name() == "hi2"
    assert cfg.format_version == "4.1"
    for qm in ("hi2", "rdna_hint_flex_v4"):
        fmts = loader.hi2_expert_formats(
            {
                "quant_method": qm,
                "version": "4.1",
                "moe_layout": "stacked",
                "moe_stacks": {
                    "gate_up": ["gate_proj", "up_proj"],
                    "down": ["down_proj"],
                },
            },
            4,
        )
        assert fmts == ["hi2"] * 4


def test_hi2_slice_soa_and_tp_split_tile_cpu():
    # K = 384 (3 * 128), TP=2 gives inter = 192 (1.5 tiles -> overlap tile 128..256).
    experts, hidden, inter = 4, 256, 384
    w13 = _make_synthetic_stack(experts, 2, inter, hidden, seed=11)
    w2 = _make_synthetic_stack(experts, 1, hidden, inter, seed=12)

    w13_soa = hi2.repack_int3_soa(w13)
    w2_soa = hi2.repack_int3_soa(w2)
    w13_grp = hi2.group_rows_by_nbits(w13_soa)
    w2_grp = hi2.group_rows_by_nbits(w2_soa)
    cpu_dev = torch.device("cpu")
    assert hi2.pack_cb3_perm(w13_grp["cb3"], experts * 2, cpu_dev).shape == (
        experts * 2,
        4,
    )
    assert hi2.pack_cb3_perm(w2_grp["cb3"], experts * 1, cpu_dev).shape == (
        experts * 1,
        4,
    )

    g = torch.Generator().manual_seed(99)
    x = torch.randn(3, hidden, generator=g, dtype=torch.float16) * 0.5
    topk_ids = torch.randint(0, experts, (3, 2), generator=g, dtype=torch.int32)
    topk_w = torch.rand(3, 2, generator=g, dtype=torch.float32) + 0.1

    full_ref = hi2.reference_moe(
        x, topk_ids, topk_w, w13, w2, 4.0, 25.0, experts=experts, int3_soa=False
    )
    full_soa = hi2.reference_moe(
        x, topk_ids, topk_w, w13_soa, w2_soa, 4.0, 25.0, experts=experts, int3_soa=True
    )
    full_grp = hi2.reference_moe(
        x, topk_ids, topk_w, w13_grp, w2_grp, 4.0, 25.0, experts=experts, int3_soa=True
    )
    w13_kf = hi2.repack_kfirst(w13_grp)
    w2_kf = hi2.repack_kfirst(w2_grp)
    full_kf = hi2.reference_moe(
        x, topk_ids, topk_w, w13_kf, w2_kf, 4.0, 25.0, experts=experts, int3_soa=True
    )
    assert torch.allclose(full_ref.float(), full_soa.float(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(full_ref.float(), full_grp.float(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(full_ref.float(), full_kf.float(), atol=1e-4, rtol=1e-4)

    # TP=2 split across [0, 192) and [192, 384)
    part_sum = torch.zeros_like(full_ref, dtype=torch.float32)
    for rank, (lo, hi) in enumerate(((0, 192), (192, 384))):
        w13_r, col13, act13 = hi2.slice_stack(
            w13,
            "w13",
            parts=2,
            rows_per_part=inter,
            k=hidden,
            lo=lo,
            hi=hi,
            experts=experts,
        )
        w2_r, col2, act2 = hi2.slice_stack(
            w2,
            "w2",
            parts=1,
            rows_per_part=hidden,
            k=inter,
            lo=lo,
            hi=hi,
            experts=experts,
        )
        assert col13 == 0 and act13 == 0
        if rank == 0:
            assert (col2, act2, hi2.infer_k(w2_r)) == (0, 0, 256)
        else:
            assert (col2, act2, hi2.infer_k(w2_r)) == (128, 64, 256)
        w13_r_soa = hi2.repack_int3_soa(w13_r)
        w2_r_soa = hi2.repack_int3_soa(w2_r)
        out_r = hi2.reference_moe(
            x,
            topk_ids,
            topk_w,
            w13_r_soa,
            w2_r_soa,
            4.0,
            25.0,
            experts=experts,
            w13_col_off=col13,
            w2_col_off=col2,
            w2_act_offset=act2,
            int3_soa=True,
        )
        part_sum += out_r.float()
    assert torch.allclose(full_ref.float(), part_sum, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not _gpu_hi2_available(), reason="needs gfx1030 and built _rocm_C")
@pytest.mark.parametrize("with_opt", [True, False])
def test_gpu_kernel_parity_eager_and_serving_and_tp2(with_opt: bool):
    # Hidden=256, inter=384 (TP=2 splits inter=192 -> overlaps [0..256) and [128..384)).
    cfg = _tiny_cfg(hidden=256, inter=384, experts=8, top_k=2)
    w13 = _make_synthetic_stack(
        cfg.n_routed_experts,
        2,
        cfg.intermediate_size,
        cfg.hidden_size,
        seed=21,
        with_col_scale=with_opt,
        with_cb_tables=with_opt,
    )
    w2 = _make_synthetic_stack(
        cfg.n_routed_experts,
        1,
        cfg.hidden_size,
        cfg.intermediate_size,
        seed=22,
        with_col_scale=with_opt,
        with_cb_tables=with_opt,
    )

    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(7)
    router_w = torch.randn(cfg.n_routed_experts, cfg.hidden_size, generator=g) * 0.2
    router_bias = torch.randn(cfg.n_routed_experts, generator=g) * 0.05

    def build_moe(tp_size: int, tp_rank: int) -> Inkling2LoopMoE:
        m = Inkling2LoopMoE(
            cfg, "hi2", prefix="test.mlp", tp_size=tp_size, tp_rank=tp_rank
        )
        m.gate.weight.data.copy_(router_w)
        m.load_gate_bias(router_bias)
        for fld, t in w13.items():
            m.load_hi2_field("gate_up", fld, t)
        for fld, t in w2.items():
            m.load_hi2_field("down", fld, t)
        m.to(device)
        m.process_weights_after_loading()
        return m

    moe_tp1 = build_moe(1, 0)
    moe_r0 = build_moe(2, 0)
    moe_r1 = build_moe(2, 1)
    moe_tp1_serv = build_moe(1, 0)
    moe_tp1_serv.prepare_hip()

    ws = Inkling2GlueWorkspace(cfg, max_tokens=128, device=device, tp_size=1, hi2=True)

    # Exercises decode BM=1 (T=1,2,4), BM=2 (T=8), BM=4 (T=16), and prefill (T=32,40,64)
    for t_cnt in (1, 2, 4, 8, 16, 32, 40, 64):
        x = (torch.randn(t_cnt, cfg.hidden_size, generator=g) * 0.4).to(
            device=device, dtype=torch.float16
        )
        ref = moe_tp1.forward_reference(x)
        eag = moe_tp1(x)
        out_hip = torch.empty_like(x)
        moe_tp1_serv.forward_hip(x, ws, out_hip)
        out_hip2 = torch.empty_like(x)
        moe_tp1_serv.forward_hip(x, ws, out_hip2)

        assert torch.equal(out_hip, out_hip2), f"nondeterministic at T={t_cnt}"
        err_eag = float((eag.float() - ref.float()).abs().max())
        err_hip = float((out_hip.float() - ref.float()).abs().max())
        assert err_eag < 2e-2, f"T={t_cnt} eager max_abs_err={err_eag}"
        assert err_hip < 2e-2, f"T={t_cnt} hip max_abs_err={err_hip}"

        tp2_sum = moe_r0(x).float() + moe_r1(x).float()
        err_tp2 = float((tp2_sum - ref.float()).abs().max())
        assert err_tp2 < 2e-2, f"T={t_cnt} tp2 max_abs_err={err_tp2}"

    # Verify HIP Graph capture + replay determinism on decode (T=1) & prefill (T=32)
    for g_tokens in (1, 32):
        gx = (torch.randn(g_tokens, cfg.hidden_size, generator=g) * 0.4).to(
            device=device, dtype=torch.float16
        )
        gout = torch.empty_like(gx)
        moe_tp1_serv.forward_hip(gx, ws, gout)
        torch.accelerator.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            moe_tp1_serv.forward_hip(gx, ws, gout)
        gout.zero_()
        graph.replay()
        ref_g = moe_tp1.forward_reference(gx)
        assert torch.allclose(gout.float(), ref_g.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not _gpu_hi2_available(), reason="needs gfx1030 and built _rocm_C")
def test_gpu_real_inkling_v41_layer_parity():
    import json

    from safetensors import safe_open

    ckpt_dir = Path(
        os.environ.get(
            "HI2_TEST_CKPT",
            "/home/chenco_adm/w4a8_runs/inkling-hi2/inkling_v41/publish-Inkling-2-Mini-HI2-3.5bpw",
        )
    )
    if not ckpt_dir.exists():
        pytest.skip(f"checkpoint dir {ckpt_dir} not present")

    raw_cfg = json.loads((ckpt_dir / "config.json").read_text())
    text_cfg = Inkling2LoopTextConfig(**raw_cfg["text_config"])
    shard = ckpt_dir / "model-00001-of-00001.safetensors"
    device = torch.device("cuda:0")

    with safe_open(shard, framework="pt") as f:
        for layer_idx in (0, 23):
            moe = Inkling2LoopMoE(
                text_cfg,
                "hi2",
                prefix=f"layers.{layer_idx}.mlp",
                tp_size=1,
                tp_rank=0,
            )
            moe.gate.weight.data.copy_(
                f.get_tensor(f"model.language_model.layers.{layer_idx}.mlp.gate.weight")
            )
            moe.load_gate_bias(
                f.get_tensor(
                    f"model.language_model.layers.{layer_idx}.mlp.gate."
                    "e_score_correction_bias"
                )
            )
            for grp in ("gate_up", "down"):
                pfx = (
                    f"model.language_model.layers.{layer_idx}.mlp.experts.{grp}.hi2v4_"
                )
                for fld in hi2.STACK_FIELDS:
                    k = pfx + fld
                    if k in f.keys():  # noqa: SIM118
                        moe.load_hi2_field(grp, fld, f.get_tensor(k))
            moe.to(device)
            moe.process_weights_after_loading()
            moe.prepare_hip()
            ws = Inkling2GlueWorkspace(
                text_cfg, max_tokens=128, device=device, tp_size=1, hi2=True
            )
            for t_cnt in (1, 8, 16, 32, 64, 128):
                x = (
                    torch.randn(
                        t_cnt, text_cfg.hidden_size, device=device, dtype=torch.float16
                    )
                    * 0.25
                )
                ref = moe.forward_reference(x)
                out = torch.empty_like(x)
                moe.forward_hip(x, ws, out)
                err = float((out.float() - ref.float()).abs().max())
                assert err < 2e-2, f"layer {layer_idx} T={t_cnt} max_abs_err={err}"
            if layer_idx == 0:
                for g_tokens in (1, 32):
                    gx = (
                        torch.randn(
                            g_tokens,
                            text_cfg.hidden_size,
                            device=device,
                            dtype=torch.float16,
                        )
                        * 0.25
                    )
                    gout = torch.empty_like(gx)
                    moe.forward_hip(gx, ws, gout)
                    torch.accelerator.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        moe.forward_hip(gx, ws, gout)
                    gout.zero_()
                    graph.replay()
                    ref_g = moe.forward_reference(gx)
                    assert float((gout.float() - ref_g.float()).abs().max()) < 2e-2
            del moe, ws
            torch.accelerator.empty_cache()

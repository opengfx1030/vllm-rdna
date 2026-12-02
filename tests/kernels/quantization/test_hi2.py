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
@pytest.mark.parametrize("act_mode", ["a8", "a16"])
@pytest.mark.parametrize("with_opt", [True, False])
def test_gpu_kernel_parity_eager_and_serving_and_tp2(
    act_mode: str, with_opt: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("VLLM_RDNA2_HI2_ACT_MODE", act_mode)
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
        tol = 5e-2 if (act_mode == "a8" and with_opt) else 2e-2
        err_eag = float((eag.float() - ref.float()).abs().max())
        err_hip = float((out_hip.float() - ref.float()).abs().max())
        rel_eag = float(
            (eag.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
        )
        rel_hip = float(
            (out_hip.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
        )
        assert err_eag < tol and rel_eag < 1.5e-2, (
            f"T={t_cnt} eager max={err_eag} rel={rel_eag}"
        )
        assert err_hip < tol and rel_hip < 1.5e-2, (
            f"T={t_cnt} hip max={err_hip} rel={rel_hip}"
        )

        tp2_sum = moe_r0(x).float() + moe_r1(x).float()
        tp2_ref = (
            moe_r0.forward_reference(x).float() + moe_r1.forward_reference(x).float()
        )
        err_tp2_ref = float((tp2_sum - tp2_ref).abs().max())
        rel_tp2_ref = float((tp2_sum - tp2_ref).norm() / tp2_ref.norm().clamp(min=1e-6))
        assert err_tp2_ref < tol and rel_tp2_ref < 1.5e-2, (
            f"T={t_cnt} tp2 vs tp2_ref max={err_tp2_ref} rel={rel_tp2_ref}"
        )
        err_tp2 = float((tp2_sum - ref.float()).abs().max())
        tp2_tol = 6e-2 if act_mode == "a8" else 2e-2
        assert err_tp2 < tp2_tol, f"T={t_cnt} tp2 max_abs_err={err_tp2}"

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
        assert torch.allclose(gout.float(), ref_g.float(), atol=tol, rtol=tol)


@pytest.mark.skipif(not _gpu_hi2_available(), reason="needs gfx1030 and built _rocm_C")
@pytest.mark.parametrize("act_mode", ["a8", "a16"])
def test_gpu_real_inkling_v41_layer_parity(
    act_mode: str, monkeypatch: pytest.MonkeyPatch
):
    import json

    from safetensors import safe_open

    ckpt_env = os.environ.get("HI2_TEST_CKPT", "")
    if not ckpt_env or not Path(ckpt_env).exists():
        pytest.skip("HI2_TEST_CKPT not set or not present")
    ckpt_dir = Path(ckpt_env)

    monkeypatch.setenv("VLLM_RDNA2_HI2_ACT_MODE", act_mode)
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
                assert err < 2e-2, (
                    f"mode={act_mode} layer {layer_idx} T={t_cnt} max_abs_err={err}"
                )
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


def test_hi2_blane_i8_roundtrip_cpu():
    experts, hidden, inter = 4, 256, 384
    w13 = _make_synthetic_stack(experts, 2, inter, hidden, seed=31)
    w2 = _make_synthetic_stack(experts, 1, hidden, inter, seed=32)

    w13_soa = hi2.repack_int3_soa(hi2.group_rows_by_nbits(w13))
    w2_soa = hi2.repack_int3_soa(hi2.group_rows_by_nbits(w2))
    w13_bl = hi2.repack_kfirst_i8_blane(w13_soa)
    w2_bl = hi2.repack_kfirst_i8_blane(w2_soa)
    cpu_dev = torch.device("cpu")
    w13_bl.update(
        hi2.pack_codebooks_i8(
            w13_bl["cb2"],
            w13_bl["cb3"],
            w13_bl["cb4"],
            w13_bl["row_scale"],
            w13_bl["part_off"],
            w13_bl["width_off"],
            experts * 2,
            cpu_dev,
        )
    )
    w2_bl.update(
        hi2.pack_codebooks_i8(
            w2_bl["cb2"],
            w2_bl["cb3"],
            w2_bl["cb4"],
            w2_bl["row_scale"],
            w2_bl["part_off"],
            w2_bl["width_off"],
            experts,
            cpu_dev,
        )
    )
    po13 = w13_bl["part_off"].tolist()
    for p_idx in range(experts * 2):
        dq_a16 = hi2.dequantize_stored_rows(
            w13_soa, po13[p_idx], po13[p_idx + 1], p_idx, int3_soa=True
        ).float()
        w_i8, rs_i8 = hi2.dequantize_stored_rows_i8_blane(
            w13_bl, po13[p_idx], po13[p_idx + 1], p_idx
        )
        dq_a8 = w_i8.float() * rs_i8.unsqueeze(-1)
        rel = float((dq_a8 - dq_a16).norm() / dq_a16.norm().clamp(min=1e-6))
        assert rel < 1e-2, f"part {p_idx} blane i8 codebook rel_l2={rel}"

    g = torch.Generator().manual_seed(123)
    x = torch.randn(4, hidden, generator=g, dtype=torch.float16) * 0.4
    topk_ids = torch.randint(0, experts, (4, 2), generator=g, dtype=torch.int32)
    topk_w = torch.rand(4, 2, generator=g, dtype=torch.float32) + 0.1
    out_a16 = hi2.reference_moe(
        x, topk_ids, topk_w, w13_soa, w2_soa, 4.0, 25.0, experts=experts, int3_soa=True
    )
    out_a8 = hi2.reference_moe_a8(
        x, topk_ids, topk_w, w13_bl, w2_bl, 4.0, 25.0, experts=experts
    )
    rel_moe = float(
        (out_a8.float() - out_a16.float()).norm()
        / out_a16.float().norm().clamp(min=1e-6)
    )
    assert rel_moe < 2.5e-2, f"A8 vs A16 reference rel_l2={rel_moe}"


@pytest.mark.skipif(not _gpu_hi2_available(), reason="needs gfx1030 and built _rocm_C")
def test_gpu_a8_ops_direct_parity():
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(55)
    t_cnt, top_k, experts, hidden, inter = 16, 2, 4, 256, 192
    k_pad = 256
    act_offset = 64

    x = (torch.randn(t_cnt, hidden, generator=g) * 0.4).to(
        device=device, dtype=torch.float16
    )
    eids = torch.randint(
        0, experts, (t_cnt * top_k,), generator=g, dtype=torch.int32
    ).to(device)
    eids[3] = -1
    cs = (0.7 + 0.5 * torch.rand(experts, k_pad, generator=g)).to(
        device=device, dtype=torch.float16
    )
    inv_cs = (1.0 / cs.float()).to(torch.float16).contiguous()
    empty_cs = torch.empty(0, dtype=torch.float16, device=device)
    empty_i32 = torch.empty(0, dtype=torch.int32, device=device)

    # 1a. Transform without col_scale (src_div=1, R_out=T)
    out_i8 = torch.empty(t_cnt, hidden, dtype=torch.int8, device=device)
    out_sc = torch.empty(t_cnt, dtype=torch.float32, device=device)
    ops.hi2_moe_transform_i8_rdna2(x, 1, empty_i32, empty_cs, 0, 0, out_i8, out_sc)
    ref_rot = hi2.rot_activation_1d(x, None, col_off=0)
    ref_i8, ref_sc = hi2._quant_pertok_sym_i8(ref_rot)
    assert torch.allclose(out_sc, ref_sc, atol=1e-4, rtol=1e-4)
    assert torch.allclose(
        out_i8.float() * out_sc.unsqueeze(-1),
        ref_i8.float() * ref_sc.unsqueeze(-1),
        atol=2e-2,
        rtol=2e-2,
    )

    # 1b. SwiGLU + transform with col_scale + act_offset + negative e padding
    gu = (torch.randn(t_cnt * top_k, 2 * inter, generator=g) * 0.5).to(
        device=device, dtype=torch.float16
    )
    sw_i8 = torch.empty(t_cnt * top_k, k_pad, dtype=torch.int8, device=device)
    sw_sc = torch.empty(t_cnt * top_k, dtype=torch.float32, device=device)
    ops.hi2_moe_swiglu_transform_i8_rdna2(
        gu, eids, inv_cs, 128, act_offset, 4.0, 25.0, sw_i8, sw_sc
    )
    assert torch.equal(sw_i8[3], torch.zeros_like(sw_i8[3]))
    assert float(sw_sc[3]) == 0.0

    # 2. Direct decode BM=1,2,4,8 and prefill parity vs exact integer reference
    w13 = _make_synthetic_stack(
        experts, 2, inter, hidden, seed=57, with_col_scale=False
    )
    w13_soa = hi2.repack_int3_soa(hi2.group_rows_by_nbits(w13))
    w13_bl = {k: v.to(device) for k, v in hi2.repack_kfirst_i8_blane(w13_soa).items()}
    w13_bl.update(
        hi2.pack_codebooks_i8(
            w13_bl["cb2"],
            w13_bl["cb3"],
            w13_bl["cb4"],
            w13_bl["row_scale"],
            w13_bl["part_off"],
            w13_bl["width_off"],
            experts * 2,
            device,
        )
    )
    wo = w13_bl["width_off"]
    c3, c4, c2 = wo[:, 1], wo[:, 2] - wo[:, 1], wo[:, 3] - wo[:, 2]
    mt128 = int(((c3 + 127) // 128 + (c4 + 127) // 128 + (c2 + 127) // 128).max())
    mt64 = int(((c3 + 63) // 64 + (c4 + 63) // 64 + (c2 + 63) // 64).max())
    mt512 = int(((c3 + 511) // 512 + (c4 + 511) // 512 + (c2 + 511) // 512).max())

    # Build reference output on exact quantized (out_i8, out_sc) with src_div=top_k
    flat_e = torch.randint(
        0, experts, (t_cnt, top_k), generator=g, dtype=torch.int32
    ).to(device)
    ref_out = torch.empty(t_cnt * top_k, 2 * inter, dtype=torch.float16, device=device)
    po = w13_bl["part_off"].tolist()
    for p_idx in range(t_cnt * top_k):
        tok = p_idx // top_k
        ex = int(flat_e.reshape(-1)[p_idx])
        wg, rg = hi2.dequantize_stored_rows_i8_blane(
            w13_bl, po[2 * ex], po[2 * ex + 1], 2 * ex
        )
        wu, ru = hi2.dequantize_stored_rows_i8_blane(
            w13_bl, po[2 * ex + 1], po[2 * ex + 2], 2 * ex + 1
        )
        xi = out_i8[tok].to(torch.float64)
        xs = out_sc[tok].to(torch.float64)
        ref_out[p_idx, :inter] = (
            (wg.to(torch.float64) @ xi) * (rg.to(torch.float64) * xs)
        ).to(torch.float16)
        ref_out[p_idx, inter:] = (
            (wu.to(torch.float64) @ xi) * (ru.to(torch.float64) * xs)
        ).to(torch.float16)

    for bm in (1, 2, 4, 8):
        s_ids, e_ids, ntpp = moe_align_block_size(
            flat_e.reshape(-1, 1),
            bm,
            experts,
            pad_sorted_ids=True,
            ignore_invalid_experts=True,
        )
        got = torch.empty_like(ref_out)
        ops.hi2_moe_gemm_a8_rdna2(
            out_i8,
            out_sc,
            top_k,
            s_ids,
            e_ids,
            ntpp,
            w13_bl,
            mt128,
            mt64,
            bm,
            2,
            inter,
            hidden,
            got,
        )
        err = float((got.float() - ref_out.float()).abs().max())
        assert err <= 2e-3, f"BM={bm} A8 decode vs exact ref max_abs_err={err}"

    s_ids, e_ids, ntpp = moe_align_block_size(
        flat_e.reshape(-1, 1),
        8,
        experts,
        pad_sorted_ids=True,
        ignore_invalid_experts=True,
    )
    cta = ops.moe_prefill_cta_rdna2(e_ids, ntpp, experts, 8)
    got_pf = torch.empty_like(ref_out)
    ops.hi2_moe_prefill_a8_rdna2(
        out_i8, out_sc, top_k, s_ids, cta, w13_bl, mt512, 2, inter, hidden, got_pf
    )
    err_pf = float((got_pf.float() - ref_out.float()).abs().max())
    assert err_pf <= 2e-3, f"A8 prefill vs exact ref max_abs_err={err_pf}"


@pytest.mark.skipif(not _gpu_hi2_available(), reason="needs gfx1030 and built _rocm_C")
def test_gpu_real_inkling_v41_a8_vs_a16_parity(monkeypatch: pytest.MonkeyPatch):
    import json

    from safetensors import safe_open

    ckpt_env = os.environ.get("HI2_TEST_CKPT", "")
    if not ckpt_env or not Path(ckpt_env).exists():
        pytest.skip("HI2_TEST_CKPT not set or not present")
    ckpt_dir = Path(ckpt_env)

    raw_cfg = json.loads((ckpt_dir / "config.json").read_text())
    text_cfg = Inkling2LoopTextConfig(**raw_cfg["text_config"])
    shard = ckpt_dir / "model-00001-of-00001.safetensors"
    device = torch.device("cuda:0")

    def load_layer0(mode: str) -> Inkling2LoopMoE:
        monkeypatch.setenv("VLLM_RDNA2_HI2_ACT_MODE", mode)
        with safe_open(shard, framework="pt") as f:
            moe = Inkling2LoopMoE(
                text_cfg, "hi2", prefix="layers.0.mlp", tp_size=1, tp_rank=0
            )
            moe.gate.weight.data.copy_(
                f.get_tensor("model.language_model.layers.0.mlp.gate.weight")
            )
            moe.load_gate_bias(
                f.get_tensor(
                    "model.language_model.layers.0.mlp.gate.e_score_correction_bias"
                )
            )
            for grp in ("gate_up", "down"):
                pfx = f"model.language_model.layers.0.mlp.experts.{grp}.hi2v4_"
                for fld in hi2.STACK_FIELDS:
                    k = pfx + fld
                    if k in f.keys():  # noqa: SIM118
                        moe.load_hi2_field(grp, fld, f.get_tensor(k))
            moe.to(device)
            moe.process_weights_after_loading()
            moe.prepare_hip()
            return moe

    moe_a8 = load_layer0("a8")
    moe_a16 = load_layer0("a16")
    ws = Inkling2GlueWorkspace(
        text_cfg, max_tokens=64, device=device, tp_size=1, hi2=True
    )
    for t_cnt in (1, 8, 32, 64):
        x = (
            torch.randn(t_cnt, text_cfg.hidden_size, device=device, dtype=torch.float16)
            * 0.25
        )
        out_a8 = torch.empty_like(x)
        out_a16 = torch.empty_like(x)
        moe_a8.forward_hip(x, ws, out_a8)
        moe_a16.forward_hip(x, ws, out_a16)
        rel = float(
            (out_a8.float() - out_a16.float()).norm()
            / out_a16.float().norm().clamp(min=1e-6)
        )
        assert rel < 2.5e-2, f"real v4.1 layer 0 A8 vs A16 T={t_cnt} rel_l2={rel}"
    del moe_a8, moe_a16, ws
    torch.accelerator.empty_cache()


def test_hi2_parse_tensor_name_both_prefixes_and_clamped_swiglu():
    assert hi2.parse_tensor_name(
        "model.language_model.layers.3.mlp.experts.gate_up.hi2v4_codes"
    ) == (3, "gate_up", "codes")
    assert hi2.parse_tensor_name("model.layers.7.mlp.experts.down.hi2v4_row_scale") == (
        7,
        "down",
        "row_scale",
    )

    g = torch.tensor([[-15.0, 0.5, 25.0]], dtype=torch.float16)
    u = torch.tensor([[-20.0, 2.0, 18.0]], dtype=torch.float16)
    got = hi2.clamped_swiglu(g, u, 10.0, 10.0)
    want = (
        torch.nn.functional.silu(g.float().clamp(max=10.0))
        * u.float().clamp(-10.0, 10.0)
    ).to(torch.float16)
    assert torch.equal(got, want)
    assert torch.equal(hi2.swiglu_activation(g, u, 10.0, 10.0, act_mode=2), want)
    want_unclamped = (torch.nn.functional.silu(g.float()) * u.float()).to(torch.float16)
    assert torch.equal(
        hi2.swiglu_activation(g, u, 0.0, 0.0, act_mode=1), want_unclamped
    )


@pytest.mark.skipif(not _gpu_hi2_available(), reason="needs gfx1030 and built _rocm_C")
@pytest.mark.parametrize("act_mode", [0, 1, 2])
def test_gpu_swiglu_transform_act_modes_parity(act_mode: int):
    from vllm import _custom_ops as ops

    device = torch.device("cuda:0")
    gen = torch.Generator().manual_seed(101 + act_mode)
    p, act_len, k_pad, experts = 6, 192, 256, 3
    act_offset = 64
    gate_cap, up_cap = (4.0, 12.0) if act_mode != 2 else (10.0, 10.0)

    # Large [-20, 20] range to exercise clamping/softcapping differences.
    gu = (torch.rand(p, 2 * act_len, generator=gen) * 40.0 - 20.0).to(
        device=device, dtype=torch.float16
    )
    # Force an extreme value cleanly in row 0
    gu[0, 0] = 18.0
    gu[0, act_len] = -18.0
    eids = torch.tensor([0, 1, -1, 2, 0, 1], dtype=torch.int32, device=device)
    cs = (torch.rand(experts, k_pad, generator=gen) * 0.5 + 0.75).to(
        device=device, dtype=torch.float16
    )
    inv_cs = (1.0 / cs.float()).to(torch.float16).contiguous()

    out_f16 = torch.empty(p, k_pad, dtype=torch.float16, device=device)
    ops.hi2_moe_swiglu_transform_rdna2(
        gu, eids, inv_cs, 128, act_offset, gate_cap, up_cap, out_f16, act_mode
    )

    out_i8 = torch.empty(p, k_pad, dtype=torch.int8, device=device)
    out_sc = torch.empty(p, dtype=torch.float32, device=device)
    ops.hi2_moe_swiglu_transform_i8_rdna2(
        gu,
        eids,
        inv_cs,
        128,
        act_offset,
        gate_cap,
        up_cap,
        out_i8,
        out_sc,
        act_mode,
    )

    assert torch.equal(out_f16[2], torch.zeros_like(out_f16[2]))
    assert torch.equal(out_i8[2], torch.zeros_like(out_i8[2]))
    assert float(out_sc[2]) == 0.0

    for row in (0, 1, 3, 4, 5):
        e = int(eids[row])
        act = hi2.swiglu_activation(
            gu[row : row + 1, :act_len],
            gu[row : row + 1, act_len:],
            gate_cap,
            up_cap,
            act_mode=act_mode,
        )
        pad = act.new_zeros(1, k_pad)
        pad[:, act_offset : act_offset + act_len] = act
        ref = hi2.rot_activation_1d(pad, cs[e], col_off=128)[0]
        assert torch.allclose(out_f16[row].float(), ref.float(), atol=5e-2, rtol=5e-3)
        deq_i8 = out_i8[row].float() * out_sc[row]
        assert torch.allclose(
            deq_i8, ref.float(), atol=max(0.2, float(out_sc[row]) * 2.5), rtol=3e-2
        )


def test_hi2_config_routed_experts_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from types import SimpleNamespace

    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization import hi2_moe as hi2_moe_mod
    from vllm.model_executor.layers.quantization.hi2 import HI2Config

    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map": {'
        '"model.layers.1.mlp.experts.gate_up.hi2v4_codes": "m1.safetensors",'
        '"model.layers.1.mlp.experts.gate_up.hi2v4_code_off": "m1.safetensors",'
        '"model.layers.1.mlp.experts.gate_up.hi2v4_row_scale": "m1.safetensors",'
        '"model.layers.1.mlp.experts.gate_up.hi2v4_row_nbits": "m1.safetensors",'
        '"model.layers.1.mlp.experts.down.hi2v4_codes": "m1.safetensors",'
        '"model.layers.0.mlp.gate_proj.weight": "m0.safetensors"'
        "}}"
    )
    cfg = HI2Config.from_config({"quant_method": "hi2", "format_version": "4.1"})
    cfg.maybe_update_config(str(tmp_path))

    monkeypatch.setattr(hi2_moe_mod, "hi2_kernels_available", lambda: True)
    moe_cfg = make_dummy_moe_config(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=256,
        intermediate_size=256,
        in_dtype=torch.float16,
    )
    exp_mgr = SimpleNamespace(
        local_num_experts=4,
        num_fused_shared_experts=0,
        placement_strategy="linear",
        expert_map=None,
        expert_mask=None,
        routing_tables=None,
        map_global_to_local=lambda idx: idx,
    )
    layer1 = RoutedExperts(
        "model.layers.1.mlp.experts",
        torch.float16,
        moe_cfg,
        cfg,
        expert_map_manager=exp_mgr,
        swiglu_limit=10.0,
    )
    assert isinstance(layer1.quant_method, hi2_moe_mod.HI2MoEMethod)
    assert cfg.get_quant_method(layer1, "model.layers.0.mlp.experts") is None
    lin = LinearBase.__new__(LinearBase)
    assert isinstance(
        cfg.get_quant_method(lin, "model.layers.0.mlp.gate_proj"),
        UnquantizedLinearMethod,
    )


@pytest.mark.skipif(not _gpu_hi2_available(), reason="needs gfx1030 and built _rocm_C")
@pytest.mark.parametrize("act_mode", ["a8", "a16"])
@pytest.mark.parametrize("swiglu_limit", [None, 10.0])
def test_gpu_hi2_moe_method_routed_experts_parity_and_tp4(
    act_mode: str, swiglu_limit: float | None, monkeypatch: pytest.MonkeyPatch
):
    from types import SimpleNamespace

    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.quantization.hi2 import HI2Config
    from vllm.model_executor.layers.quantization.hi2_moe import HI2MoEMethod

    monkeypatch.setenv("VLLM_HI2_ACT", act_mode)
    experts, hidden, inter, top_k = 8, 256, 1024, 2
    w13 = _make_synthetic_stack(experts, 2, inter, hidden, seed=31)
    w2 = _make_synthetic_stack(experts, 1, hidden, inter, seed=32)

    cfg = HI2Config.from_config({"quant_method": "hi2", "format_version": "4.1"})
    device = torch.device("cuda:0")

    def build_routed(tp_size: int, tp_rank: int) -> RoutedExperts:
        moe_cfg = make_dummy_moe_config(
            num_experts=experts,
            experts_per_token=top_k,
            hidden_dim=hidden,
            intermediate_size=inter,
            in_dtype=torch.float16,
        )
        moe_cfg.moe_parallel_config.tp_size = tp_size
        moe_cfg.moe_parallel_config.tp_rank = tp_rank
        moe_cfg.intermediate_size_per_partition = inter // tp_size
        moe_cfg.swiglu_limit = swiglu_limit
        exp_mgr = SimpleNamespace(
            local_num_experts=experts,
            num_fused_shared_experts=0,
            placement_strategy="linear",
            expert_map=None,
            expert_mask=None,
            routing_tables=None,
            map_global_to_local=lambda idx: idx,
        )
        layer = RoutedExperts(
            "model.layers.1.mlp.experts",
            torch.float16,
            moe_cfg,
            cfg,
            expert_map_manager=exp_mgr,
            swiglu_limit=swiglu_limit,
        )
        assert isinstance(layer.quant_method, HI2MoEMethod)
        weight_items = [(f"gate_up.hi2v4_{fld}", t) for fld, t in w13.items()] + [
            (f"down.hi2v4_{fld}", t) for fld, t in w2.items()
        ]
        loaded = list(layer.load_weights(weight_items))
        assert "w13_weight" in loaded and "w2_weight" in loaded
        layer.to(device)
        layer.quant_method.process_weights_after_loading(layer)
        return layer

    tp1_layer = build_routed(1, 0)
    tp4_layers = [build_routed(4, r) for r in range(4)]

    g = torch.Generator(device="cpu").manual_seed(17)
    oracle_mode = 2 if swiglu_limit else 1
    cap = float(swiglu_limit or 0.0)
    if act_mode == "a16":
        w13_raw = {k: v.to(device) for k, v in hi2.canonicalize_stack(w13).items()}
        w2_raw = {k: v.to(device) for k, v in hi2.canonicalize_stack(w2).items()}

    # Exercise decode (T=2) and prefill (T=24).
    for tokens in (2, 24):
        x = (torch.randn(tokens, hidden, generator=g) * 0.6).to(
            device=device, dtype=torch.float16
        )
        logits = torch.randn(tokens, experts, generator=g)
        topk_ids = torch.topk(logits, top_k, dim=-1).indices.to(device=device)
        topk_w = torch.softmax(logits.gather(1, topk_ids.cpu()), dim=-1).to(
            device=device, dtype=torch.float32
        )

        if act_mode == "a8":
            ref = hi2.reference_moe_a8(
                x,
                topk_ids,
                topk_w,
                tp1_layer._hi2_weights["w13"],
                tp1_layer._hi2_weights["w2"],
                cap,
                cap,
                experts=experts,
                act_mode=oracle_mode,
            )
        else:
            ref = hi2.reference_moe(
                x,
                topk_ids,
                topk_w,
                w13_raw,
                w2_raw,
                cap,
                cap,
                experts=experts,
                int3_soa=False,
                act_mode=oracle_mode,
            )

        out_tp1 = tp1_layer.quant_method.apply(
            tp1_layer, x, topk_w, topk_ids, None, None
        )
        assert isinstance(out_tp1, torch.Tensor)
        tp4_parts: list[torch.Tensor] = []
        for rank_layer in tp4_layers:
            part = rank_layer.quant_method.apply(
                rank_layer, x, topk_w, topk_ids, None, None
            )
            assert isinstance(part, torch.Tensor)
            tp4_parts.append(part.float())
        out_tp4 = torch.stack(tp4_parts, dim=0).sum(dim=0)
        tol = 8e-2 if act_mode == "a8" else 3e-2
        rel1 = float(
            (out_tp1.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
        )
        rel4 = float(
            (out_tp4 - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
        )
        assert float((out_tp1.float() - ref.float()).abs().max()) < tol and rel1 < 2e-2
        assert float((out_tp4 - ref.float()).abs().max()) < tol and rel4 < 2e-2


@pytest.mark.skipif(not _gpu_hi2_available(), reason="needs gfx1030 and built _rocm_C")
@pytest.mark.parametrize("hidden", [1536, 132])
def test_gpu_hi2_reduce_vec8_and_fallback_bit_exact(hidden: int):
    from vllm import _custom_ops as ops

    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(55 + hidden)
    tokens, top_k = 5, 8
    rows = torch.randn(tokens * top_k, hidden, generator=gen).to(
        device=device, dtype=torch.float16
    )
    tw = torch.softmax(torch.randn(tokens, top_k, generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )
    out = torch.empty(tokens, hidden, dtype=torch.float16, device=device)
    ops.hi2_moe_reduce_rdna2(rows, tw, out)

    acc = torch.zeros(tokens, hidden, dtype=torch.float32, device=device)
    rows_3d = rows.view(tokens, top_k, hidden)
    for j in range(top_k):
        acc = torch.addcmul(acc, rows_3d[:, j, :].float(), tw[:, j : j + 1])
    want = acc.to(torch.float16)
    assert torch.equal(out, want)


@pytest.mark.skipif(not _gpu_hi2_available(), reason="needs gfx1030 and built _rocm_C")
def test_gpu_hi2_fused_forward_parity_and_no_leak(monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace

    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.quantization.hi2 import HI2Config
    from vllm.model_executor.layers.quantization.hi2_moe import (
        HI2MoEMethod,
        release_hi2_workspaces,
    )

    monkeypatch.setenv("VLLM_HI2_ACT", "a8")
    experts, hidden, inter, top_k = 8, 256, 256, 2
    w13 = _make_synthetic_stack(experts, 2, inter, hidden, seed=41)
    w2 = _make_synthetic_stack(experts, 1, hidden, inter, seed=42)
    # Verify all-1.0 col_scale is dropped during processing.
    w13["col_scale"] = torch.ones(experts, hidden, dtype=torch.float16)

    cfg = HI2Config.from_config({"quant_method": "hi2", "format_version": "4.1"})
    moe_cfg = make_dummy_moe_config(
        num_experts=experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=inter,
        in_dtype=torch.float16,
    )
    moe_cfg.moe_parallel_config.tp_size = 1
    moe_cfg.moe_parallel_config.tp_rank = 0
    moe_cfg.intermediate_size_per_partition = inter
    moe_cfg.swiglu_limit = 10.0
    exp_mgr = SimpleNamespace(
        local_num_experts=experts,
        num_fused_shared_experts=0,
        placement_strategy="linear",
        expert_map=None,
        expert_mask=None,
        routing_tables=None,
        map_global_to_local=lambda idx: idx,
    )
    layer = RoutedExperts(
        "model.layers.1.mlp.experts",
        torch.float16,
        moe_cfg,
        cfg,
        expert_map_manager=exp_mgr,
        swiglu_limit=10.0,
    )
    assert isinstance(layer.quant_method, HI2MoEMethod)
    weight_items = [(f"gate_up.hi2v4_{fld}", t) for fld, t in w13.items()] + [
        (f"down.hi2v4_{fld}", t) for fld, t in w2.items()
    ]
    list(layer.load_weights(weight_items))
    device = torch.device("cuda:0")
    layer.to(device)
    layer.quant_method.process_weights_after_loading(layer)
    assert layer._hi2_weights["w13"]["inv_col_scale"].numel() == 0

    g = torch.Generator(device="cpu").manual_seed(99)
    for tokens in (2, 24):
        x = (torch.randn(tokens, hidden, generator=g) * 0.5).to(
            device=device, dtype=torch.float16
        )
        logits = torch.randn(tokens, experts, generator=g)
        topk_ids = torch.topk(logits, top_k, dim=-1).indices.to(device=device)
        topk_w = torch.softmax(logits.gather(1, topk_ids.cpu()), dim=-1).to(
            device=device, dtype=torch.float32
        )
        monkeypatch.setenv("VLLM_HI2_FUSED_FORWARD", "0")
        out_unfused = layer.quant_method.apply(layer, x, topk_w, topk_ids, None, None)
        monkeypatch.setenv("VLLM_HI2_FUSED_FORWARD", "1")
        out_fused = layer.quant_method.apply(layer, x, topk_w, topk_ids, None, None)
        assert isinstance(out_unfused, torch.Tensor)
        assert isinstance(out_fused, torch.Tensor)
        assert torch.equal(out_fused, out_unfused)

    # Zero steady-state workspace growth / leak check across repeated calls.
    x_loop = (torch.randn(24, hidden, generator=g) * 0.5).to(
        device=device, dtype=torch.float16
    )
    logits = torch.randn(24, experts, generator=g)
    topk_ids = torch.topk(logits, top_k, dim=-1).indices.to(device=device)
    topk_w = torch.softmax(logits.gather(1, topk_ids.cpu()), dim=-1).to(
        device=device, dtype=torch.float32
    )
    for _ in range(3):
        warm_out = layer.quant_method.apply(layer, x_loop, topk_w, topk_ids, None, None)
        del warm_out
    torch.accelerator.synchronize()
    baseline_alloc = torch.accelerator.memory_allocated(device)
    for _ in range(50):
        out = layer.quant_method.apply(layer, x_loop, topk_w, topk_ids, None, None)
        del out
    torch.accelerator.synchronize()
    assert torch.accelerator.memory_allocated(device) == baseline_alloc
    release_hi2_workspaces()
    assert torch.accelerator.memory_allocated(device) < baseline_alloc


@pytest.mark.skipif(not _gpu_hi2_available(), reason="needs gfx1030 and built _rocm_C")
def test_gpu_moe_prefill_cta_512_experts():
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    device = torch.device("cuda:0")
    tokens, top_k, num_experts, bm = 32, 16, 512, 8
    g = torch.Generator(device="cpu").manual_seed(123)
    logits = torch.randn(tokens, num_experts, generator=g)
    topk_ids = torch.topk(logits, top_k, dim=-1).indices.to(
        device=device, dtype=torch.int32
    )
    _, expert_ids, ntpp = moe_align_block_size(
        topk_ids.reshape(tokens * top_k, 1),
        bm,
        num_experts,
        pad_sorted_ids=True,
        ignore_invalid_experts=True,
    )
    cta = ops.moe_prefill_cta_rdna2(expert_ids, ntpp, num_experts, bm)
    assert cta.ndim == 2 and cta.shape[1] == 4

    total_padded = int(ntpp.item())
    nblk = total_padded // bm
    active_exp_ids = expert_ids[:nblk].cpu()
    active_cta = cta[cta[:, 0] >= 0].cpu()
    assert active_cta.numel() > 0
    assert ((active_cta[:, 0] >= 0) & (active_cta[:, 0] < num_experts)).all()
    assert ((active_cta[:, 2] > 0) & (active_cta[:, 2] <= 32)).all()
    assert (active_cta[:, 2] % bm == 0).all()
    assert int(active_cta[:, 2].sum().item()) == total_padded

    # Verify total covered blocks per expert match expert_ids[:nblk].
    cta_exp_counts = torch.zeros(num_experts, dtype=torch.int64)
    for row in active_cta:
        cta_exp_counts[int(row[0])] += int(row[2]) // bm
    expected_counts = torch.bincount(
        active_exp_ids.to(torch.int64), minlength=num_experts
    )
    assert torch.equal(cta_exp_counts, expected_counts)

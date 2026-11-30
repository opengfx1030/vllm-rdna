# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU parity tests for pure-Python Inkling-2 HI2 TP=8 support on gfx10x.

Covers the two TP=8 shapes unlocked without C++ edits:
  * Attention + fused linear input projections with ``nh=3, nkv=1`` and odd
    ``sink`` width padded to ``stride(0) == 4`` via ``Inkling2GlueWorkspace.segment``.
  * HI2 MoE with ``intermediate_size=1152`` split across 8 ranks (``144``/rank,
    128-tile overlap-tiled to ``K=256`` on ``w2``): 8-rank sum vs single-rank
    reference in both ``a8`` (int8 ``sdot4``) and ``a16`` (fp16 ``v_dot2``) modes.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.models.inkling2_loop.amd import (
    blocks,
    glue,
    hi2,
    parallel,
)
from vllm.models.inkling2_loop.amd import (
    linear_pack as lp,
)
from vllm.models.inkling2_loop.amd.attention import attention_splits_hip
from vllm.models.inkling2_loop.amd.moe import Inkling2LoopMoE
from vllm.models.inkling2_loop.configs import Inkling2LoopTextConfig


def _rocm_kernels_ready() -> bool:
    try:
        from vllm.platforms.rocm import on_gfx10x

        if not on_gfx10x():
            return False
    except Exception:
        return False
    schemas = {str(s).split("(", 1)[0] for s in torch._C._jit_get_all_schemas()}
    return {
        "_rocm_C::inkling2_attention",
        "_rocm_C::inkling2_linear_grouped",
        "_rocm_C::hi2_moe_gemm_rdna2",
    }.issubset(schemas)


requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not _rocm_kernels_ready(),
    reason="needs a gfx10x ROCm GPU with built Inkling-2 HI2 kernels",
)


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


def _make_hi2_stack(
    experts: int,
    parts: int,
    rows_per_part: int,
    k: int,
    *,
    seed: int,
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
        "col_scale": (0.8 + 0.4 * torch.rand(experts, k, generator=g)).to(
            torch.float16
        ),
    }
    for nb in (2, 3, 4):
        base = hi2.codebook_fp16(nb).float().unsqueeze(0)
        delta = 0.04 * (torch.rand(experts * parts, 1 << nb, generator=g) - 0.5)
        out[f"cb{nb}"] = (base + delta).to(torch.float16)
    return out


def _tp8_cfg(
    *, hidden: int = 256, inter: int = 1152, experts: int = 8, top_k: int = 2
) -> Inkling2LoopTextConfig:
    return Inkling2LoopTextConfig(
        hidden_size=hidden,
        intermediate_size=inter,
        n_routed_experts=experts,
        num_experts_per_tok=top_k,
        num_attention_heads=24,
        num_key_value_heads=8,
        swa_num_attention_heads=24,
        swa_num_key_value_heads=8,
        head_dim=128,
        swa_head_dim=128,
        d_rel=16,
        num_hidden_layers=2,
        local_layer_ids=[0],
        n_layers_per_attn_res_block=1,
        loop_config={"core_start": 0, "core_end": 1, "num_passes": 1, "gate_rank": 16},
    )


def _reference_attention(
    q_raw: torch.Tensor,
    rel_raw: torch.Tensor,
    sink_raw: torch.Tensor,
    gate_raw: torch.Tensor,
    q_scale: torch.Tensor,
    rel_scale: torch.Tensor,
    rel_proj_t: torch.Tensor,
    positions: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: list[int],
    q_lens: list[int],
    *,
    window: int,
    rel_extent: int,
    log_scale: bool,
    log_alpha: float,
    log_n_floor: float,
    q_clip: float,
    rel_clip: float,
) -> torch.Tensor:
    T, nh, D = q_raw.shape[0], 3, 128
    q = blocks.l2_clip(q_raw.float().view(T, nh, D) * q_scale.float(), q_clip)
    rel = blocks.l2_clip(rel_raw.float().view(T, nh, 16) * rel_scale.float(), rel_clip)
    if log_scale:
        q = blocks.log_scale(q, positions, log_alpha, log_n_floor)
        rel = blocks.log_scale(rel, positions, log_alpha, log_n_floor)

    rel_logits = torch.einsum(
        "thd,rd->thr", rel.double(), rel_proj_t[:rel_extent].double()
    )
    sink = sink_raw.double()
    block_size = kv_cache.shape[2]
    out = torch.zeros(T, nh, D, dtype=torch.float64, device=q_raw.device)

    offset = 0
    for r, (ql, L) in enumerate(zip(q_lens, seq_lens)):
        s, e = offset, offset + ql
        offset = e
        n_blocks = (L + block_size - 1) // block_size
        pages = block_table[r, :n_blocks].long()
        kv_flat = kv_cache[pages, 0].reshape(n_blocks * block_size, 2 * D)[:L].double()
        kk = kv_flat[:, :D]
        vv = kv_flat[:, D:]

        pos_q = positions[s:e].long()[:, None]
        pos_k = torch.arange(L, device=q_raw.device)[None, :]
        dist = pos_q - pos_k
        vis = dist >= 0
        if window > 0:
            vis = vis & (dist < window)
        idx = dist.clamp(0, rel_extent - 1)
        for h in range(nh):
            sc = (q[s:e, h].double() @ kk.T) * (D**-0.5)
            bias = torch.gather(rel_logits[s:e, h], 1, idx)
            bias = bias.masked_fill((dist < 0) | (dist >= rel_extent), 0.0)
            sc = (sc + bias).masked_fill(~vis, float("-inf"))
            p = torch.softmax(torch.cat([sc, sink[s:e, h, None]], dim=-1), dim=-1)
            out[s:e, h] = p[:, :-1] @ vv

    gated = out * torch.sigmoid(gate_raw.double().view(T, nh, D))
    return gated.view(T, nh * D).to(torch.float16)


@requires_gpu
@pytest.mark.parametrize("window,log_scale", [(512, False), (0, True)])
@pytest.mark.parametrize(
    "q_lens,seq_lens", [([1], [17]), ([3], [20]), ([12, 7], [25, 19])]
)
def test_hi2_tp8_attention_linear_odd_nh_sink_stride4_gpu(
    window: int, log_scale: bool, q_lens: list[int], seq_lens: list[int]
):
    """``inkling2_linear_grouped`` + ``inkling2_attention`` at TP=8 local shape
    (``nh=3, nkv=1``) with ``Inkling2GlueWorkspace.segment('sink', 3)`` stride 4."""
    device = torch.device("cuda:0")
    cfg = _tp8_cfg()
    parallel.check_supported(
        cfg, parallel.TensorParallel(8, 0), moe_granule=parallel._MOE_GRANULE_HI2
    )
    local_cfg = Inkling2LoopTextConfig(
        hidden_size=cfg.hidden_size,
        intermediate_size=144,
        n_routed_experts=cfg.n_routed_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        num_attention_heads=3,
        num_key_value_heads=1,
        swa_num_attention_heads=3,
        swa_num_key_value_heads=1,
        head_dim=128,
        swa_head_dim=128,
        d_rel=16,
        num_hidden_layers=2,
        local_layer_ids=[0],
        n_layers_per_attn_res_block=1,
        loop_config={"core_start": 0, "core_end": 1, "num_passes": 1, "gate_rank": 16},
    )
    glue.check_kernel_shapes(local_cfg)

    T = sum(q_lens)
    R = len(q_lens)
    nh, nkv, D, d_rel, H = 3, 1, 128, 16, cfg.hidden_size
    rel_extent = 512 if window > 0 else 128
    block_size = 16

    ws = glue.Inkling2GlueWorkspace(
        cfg, max_tokens=32, device=device, tp_size=8, hi2=True
    )
    g = torch.Generator(device="cpu").manual_seed(17 + T + window)
    w_scale = H**-0.5

    def _w(rows: int) -> torch.Tensor:
        return (torch.randn(rows, H, generator=g) * w_scale).to(
            device=device, dtype=torch.float16
        )

    q_w, gate_w, rel_w, sink_w = _w(nh * D), _w(nh * D), _w(nh * d_rel), _w(nh)
    k_w, v_w = _w(nkv * D), _w(nkv * D)
    pack = lp.inkling2_linear_pack_attn_in(q_w, gate_w, rel_w, sink_w, k_w, v_w)

    segs = [ws.segment(name, n)[:T] for name, n in zip(pack.names, pack.seg_n)]
    named = dict(zip(pack.names, segs))
    assert named["sink"].shape == (T, 3)
    assert named["sink"].stride() == (4, 1)

    hq = (torch.randn(T, H, generator=g) * 0.5).to(device=device, dtype=torch.float16)
    pack([hq, hq, hq], segs)

    ref_weights = {
        "q": q_w,
        "gate": gate_w,
        "rel": rel_w,
        "sink": sink_w,
        "k": k_w,
        "v": v_w,
    }
    for name, w in ref_weights.items():
        ref_lin = F.linear(hq.float(), w.float()).to(torch.float16)
        assert torch.allclose(
            named[name].float(), ref_lin.float(), atol=2e-2, rtol=2e-2
        )

    q_scale = (0.8 + 0.4 * torch.rand(nh, D, generator=g)).to(
        device=device, dtype=torch.float32
    )
    rel_scale = (0.8 + 0.4 * torch.rand(nh, d_rel, generator=g)).to(
        device=device, dtype=torch.float32
    )
    rel_proj_t = (torch.randn(rel_extent, d_rel, generator=g) * 0.2).to(
        device=device, dtype=torch.float16
    )

    pos_list = [p for ql, L in zip(q_lens, seq_lens) for p in range(L - ql, L)]
    positions = torch.tensor(pos_list, dtype=torch.int64, device=device)
    qsl = [0]
    for ql in q_lens:
        qsl.append(qsl[-1] + ql)
    query_start_loc = torch.tensor(qsl, dtype=torch.int32, device=device)
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)

    n_blocks_per_req = [(L + block_size - 1) // block_size for L in seq_lens]
    total_pages = sum(n_blocks_per_req) + 2
    max_blocks = max(n_blocks_per_req)
    block_table = torch.zeros(R, max_blocks, dtype=torch.int32, device=device)
    perm = torch.randperm(total_pages, generator=g, dtype=torch.int32)
    cur = 0
    for r, nb in enumerate(n_blocks_per_req):
        block_table[r, :nb] = perm[cur : cur + nb].to(device)
        cur += nb

    kv_cache = (torch.randn(total_pages, nkv, block_size, 2 * D, generator=g) * 0.2).to(
        device=device, dtype=torch.float16
    )
    out = ws.attn_out(nh * D)[:T]
    out.zero_()

    max_q = max(q_lens)
    sd, st, tile_impl = attention_splits_hip(
        R,
        nkv,
        window,
        max(seq_lens),
        max_q,
        uniform_multi_q=(max_q > 1 and all(ql == max_q for ql in q_lens)),
    )
    ops.inkling2_attention(
        named["q"],
        named["rel"],
        named["sink"],
        named["gate"],
        q_scale,
        rel_scale,
        rel_proj_t,
        positions,
        kv_cache,
        block_table,
        seq_lens_t,
        query_start_loc,
        out,
        ws.attn_ws,
        window,
        rel_extent,
        log_scale,
        float(cfg.log_scaling_alpha),
        float(cfg.log_scaling_n_floor),
        float(cfg.qk_l2_clip_threshold),
        float(cfg.rel_l2_clip_threshold),
        max_q,
        sd,
        st,
        tile_impl=tile_impl,
    )
    torch.accelerator.synchronize()

    ref_out = _reference_attention(
        named["q"],
        named["rel"],
        named["sink"],
        named["gate"],
        q_scale,
        rel_scale,
        rel_proj_t,
        positions,
        kv_cache,
        block_table,
        seq_lens,
        q_lens,
        window=window,
        rel_extent=rel_extent,
        log_scale=log_scale,
        log_alpha=float(cfg.log_scaling_alpha),
        log_n_floor=float(cfg.log_scaling_n_floor),
        q_clip=float(cfg.qk_l2_clip_threshold),
        rel_clip=float(cfg.rel_l2_clip_threshold),
    )
    assert torch.isfinite(out).all()
    assert torch.allclose(out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)


@requires_gpu
@pytest.mark.parametrize("act_mode", ["a8", "a16"])
def test_hi2_tp8_moe_inter144_8rank_sum_gpu(
    act_mode: str, monkeypatch: pytest.MonkeyPatch
):
    """HI2 MoE ``inter=1152`` split across 8 ranks (``144``/rank, overlap-tiled
    to ``256`` on ``w2``): 8-rank sum matches single-rank reference on GPU."""
    monkeypatch.setenv("VLLM_RDNA2_HI2_ACT_MODE", act_mode)
    cfg = _tp8_cfg(hidden=256, inter=1152, experts=8, top_k=2)
    parallel.check_supported(
        cfg, parallel.TensorParallel(8, 0), moe_granule=parallel._MOE_GRANULE_HI2
    )

    w13 = _make_hi2_stack(
        cfg.n_routed_experts, 2, cfg.intermediate_size, cfg.hidden_size, seed=31
    )
    w2 = _make_hi2_stack(
        cfg.n_routed_experts, 1, cfg.hidden_size, cfg.intermediate_size, seed=32
    )

    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(13)
    router_w = torch.randn(cfg.n_routed_experts, cfg.hidden_size, generator=g) * 0.2
    router_bias = torch.randn(cfg.n_routed_experts, generator=g) * 0.05

    def build_moe(tp_size: int, tp_rank: int) -> Inkling2LoopMoE:
        m = Inkling2LoopMoE(
            cfg, "hi2", prefix="tp8.mlp", tp_size=tp_size, tp_rank=tp_rank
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
    ranks = [build_moe(8, r) for r in range(8)]
    for r, m in enumerate(ranks):
        assert m.intermediate_dim == 144
        assert m._hi2_k["w2"] == 256
        lo = 144 * r
        expected_col = (lo // 128) * 128
        assert m._hi2_col_off["w2"] == expected_col
        assert m._hi2_act_offset["w2"] == lo - expected_col

    ws = glue.Inkling2GlueWorkspace(
        cfg, max_tokens=64, device=device, tp_size=8, hi2=True
    )
    xs = [
        (torch.randn(t_cnt, cfg.hidden_size, generator=g) * 0.4).to(
            device=device, dtype=torch.float16
        )
        for t_cnt in (1, 3, 16, 32)
    ]
    refs = [moe_tp1.forward_reference(x).float() for x in xs]

    eager_sums = []
    for x, ref in zip(xs, refs):
        s = torch.zeros_like(ref)
        for m in ranks:
            s += m(x).float()
        eager_sums.append(s)

    for m in ranks:
        m.prepare_hip()

    hip_sums = []
    out_buf = torch.empty(32, cfg.hidden_size, device=device, dtype=torch.float16)
    for x, ref in zip(xs, refs):
        s = torch.zeros_like(ref)
        v = out_buf[: x.shape[0]]
        for m in ranks:
            m.forward_hip(x, ws, v)
            s += v.float()
        hip_sums.append(s)
    torch.accelerator.synchronize()

    tol = 1e-1 if act_mode == "a8" else 3e-2
    for x, ref, eager_sum, hip_sum in zip(xs, refs, eager_sums, hip_sums):
        t_cnt = x.shape[0]
        for label, got in (("eager", eager_sum), ("hip", hip_sum)):
            max_err = float((got - ref).abs().max())
            rel_err = float((got - ref).norm() / ref.norm().clamp(min=1e-6))
            assert max_err < tol and rel_err < 2e-2, (
                f"{act_mode} {label} T={t_cnt}: max={max_err:.4f}, rel={rel_err:.4f}"
            )

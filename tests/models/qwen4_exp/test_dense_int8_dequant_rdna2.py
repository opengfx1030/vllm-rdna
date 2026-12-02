# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The VLLM_RDNA_DENSE_INT8_ONLY prefill dequant on gfx103x.

``rdna_dense_int8.dequant`` used to run ``torch.mul`` over the int8 shadow.
``dequant_i8_f16_rdna2`` (csrc/rocm/dequant_i8_f16_rdna2.cu) replaces it for a
supported layout, and the output must stay bit-identical: int8 and fp16 promote
to fp16, whose CUDA opmath type is float, so the product is an exact 18-bit
value rounded once, and the kernel's packed fp16 multiply rounds the same
product once.

These tests prove the device path ran (not just that two tensors match), the
fallbacks, and the host wrapper's fail-closed checks.
"""

import pytest
import torch

from vllm.platforms import current_platform


def _gfx10x() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx10x

    return on_gfx10x()


pytestmark = pytest.mark.skipif(not _gfx10x(), reason="gfx103x HIP kernels")

DEQUANT_KERNEL = "dequant_i8_f16_k"
DEQUANT_SCALES = [
    0.0,
    5.9604645e-08,  # smallest fp16 subnormal
    1e-4,
    0.01,
    1.0,
    3.0,
    515.0,
    60000.0,
    -1e-4,
    -3.0,
    -515.0,
]


def _kernels(fn):
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.accelerator.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.accelerator.synchronize()
    return [
        e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
    ]


def _bits(t):
    return t.view(torch.int16)


def _assert_bit_equal(got, want, what):
    assert got.shape == want.shape and got.dtype == want.dtype == torch.float16
    bad = (_bits(got) != _bits(want)).sum().item()
    assert bad == 0, f"{what}: {bad} of {got.numel()} fp16 values differ"


def test_dequant_hip_bit_exact(monkeypatch):
    """Every int8 value against extreme fp16 scales, bit-identical to torch.mul."""
    from vllm.model_executor.layers import rdna_dense_int8 as di

    monkeypatch.setattr(di, "_DEQUANT_HIP", True)
    scales = torch.tensor(DEQUANT_SCALES, dtype=torch.float16, device="cuda")
    values = torch.arange(-128, 128, dtype=torch.int8, device="cuda")
    w = values.repeat(len(DEQUANT_SCALES), 1)
    s = scales

    names = _kernels(lambda: di.dequant(w, s))
    assert any(DEQUANT_KERNEL in name for name in names), names
    got = di.dequant(w, s)
    want = torch.mul(w, s[:, None])
    _assert_bit_equal(got, want, "scales x 256 int8")

    g = torch.Generator(device="cuda").manual_seed(11)
    for n, k in ((1, 16), (3, 16), (17, 320), (336, 10240), (10240, 320)):
        w = torch.randint(
            -128, 128, (n, k), device="cuda", generator=g, dtype=torch.int8
        )
        s = (torch.randn(n, device="cuda", generator=g) * 100).half()
        got = di.dequant(w, s)
        want = torch.mul(w, s[:, None])
        _assert_bit_equal(got, want, f"random {n}x{k}")


def test_linear_released_blocked_bit_exact(monkeypatch):
    """The lm_head block shape (block_rows < n) is bit-identical too."""
    from vllm.model_executor.layers import rdna_dense_int8 as di

    n, k, block = 141, 320, 64
    g = torch.Generator(device="cuda").manual_seed(12)
    w = torch.randint(-128, 128, (n, k), device="cuda", generator=g, dtype=torch.int8)
    s = (torch.randn(n, device="cuda", generator=g) * 0.01).half()
    x = torch.randn(4, k, device="cuda", generator=g).half()

    monkeypatch.setattr(di, "_DEQUANT_HIP", True)
    names = _kernels(lambda: di.linear_released(x, w, s, None, block_rows=block))
    di._SCRATCH.clear()
    got = di.linear_released(x, w, s, None, block_rows=block)
    assert any(DEQUANT_KERNEL in name for name in names), names

    di._SCRATCH.clear()
    monkeypatch.setattr(di, "_DEQUANT_HIP", False)
    want = di.linear_released(x, w, s, None, block_rows=block)
    _assert_bit_equal(got, want, "linear_released blocked")


@pytest.mark.parametrize(
    "case,hip",
    [
        ("supported", True),
        ("knob-off", False),
        ("non-contiguous", False),
        ("unaligned", False),
        ("op-missing", False),
        ("cpu", False),
    ],
)
def test_dequant_selects_path(case, hip, monkeypatch):
    """Assert the kernel ran, not just that the numbers happen to match."""
    from vllm.model_executor.layers import rdna_dense_int8 as di

    g = torch.Generator(device="cuda").manual_seed(13)
    w = torch.randint(
        -128, 128, (64, 320), device="cuda", generator=g, dtype=torch.int8
    )
    s = (torch.rand(64, device="cuda", generator=g) * 0.01).half()
    monkeypatch.setattr(di, "_DEQUANT_HIP", True)
    monkeypatch.setattr(di, "_dequant_hip_available", lambda: True)
    if case == "knob-off":
        monkeypatch.setattr(di, "_DEQUANT_HIP", False)
    elif case == "non-contiguous":
        w = torch.randint(
            -128, 128, (64, 640), device="cuda", generator=g, dtype=torch.int8
        )[:, ::2]
    elif case == "unaligned":
        # A non-owning view one byte into a flat buffer: contiguous, K % 16 == 0,
        # but the 16-byte int4 load would fault.
        flat = torch.randint(
            -128, 128, (64 * 320 + 1,), device="cuda", generator=g, dtype=torch.int8
        )
        w = flat[1:].view(64, 320)
    elif case == "op-missing":
        monkeypatch.setattr(di, "_dequant_hip_available", lambda: False)
    elif case == "cpu":
        w, s = w.cpu(), s.cpu()

    names = _kernels(lambda: di.dequant(w, s))
    ran = any(DEQUANT_KERNEL in name for name in names)
    assert ran == hip, names


def test_dequant_op_rejects_unaligned():
    """The host wrapper fails closed instead of issuing a faulting int4 load."""
    g = torch.Generator(device="cuda").manual_seed(14)
    flat = torch.randint(
        -128, 128, (64 * 320 + 1,), device="cuda", generator=g, dtype=torch.int8
    )
    w = flat[1:].view(64, 320)
    s = (torch.rand(64, device="cuda", generator=g) * 0.01).half()
    buf = torch.empty((64, 320), dtype=torch.float16, device="cuda")
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        torch.ops._rocm_C.dequant_i8_f16_rdna2(w, s, buf)


def test_dequant_real_checkpoint_weight(monkeypatch):
    """A served fp16 weight through make_shadow, if a checkpoint is mounted."""
    import json
    import os
    from pathlib import Path

    root = os.environ.get("DENSE_INT8_WEIGHT_DIR", "")
    if not root or not Path(root).is_dir():
        pytest.skip("DENSE_INT8_WEIGHT_DIR is not a mounted checkpoint")
    from safetensors import safe_open

    from vllm.model_executor.layers import rdna_dense_int8 as di

    index = json.loads((Path(root) / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    name = next(n for n in weight_map if n.endswith("lm_head.weight"))
    with safe_open(Path(root) / weight_map[name], framework="pt", device="cuda") as f:
        w = f.get_tensor(name)
    assert w.dtype == torch.float16 and w.dim() == 2 and w.shape[1] % 16 == 0

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    saved = (di._ENABLED, di._ONLY, di._DEQUANT_HIP)
    di._ENABLED, di._ONLY, di._DEQUANT_HIP = True, True, True
    try:
        di.make_shadow(layer)
    finally:
        di._ENABLED, di._ONLY, di._DEQUANT_HIP = saved
    monkeypatch.setattr(di, "_DEQUANT_HIP", True)
    names = _kernels(lambda: di.dequant(layer.weight_i8, layer.weight_i8_scale))
    assert any(DEQUANT_KERNEL in name for name in names), names
    got = di.dequant(layer.weight_i8, layer.weight_i8_scale)
    want = torch.mul(layer.weight_i8, layer.weight_i8_scale[:, None])
    _assert_bit_equal(got, want, f"checkpoint {name}")


def test_make_shadow_excludes_kv_b_proj_by_default(monkeypatch):
    """MLA kv_b_proj keeps fp16 `weight` intact so weight absorption still works."""
    from vllm.model_executor.layers import rdna_dense_int8 as di

    monkeypatch.setattr(di, "_ENABLED", True)
    monkeypatch.setattr(di, "_ONLY", True)

    def make_layer(prefix: str):
        layer = torch.nn.Module()
        layer.prefix = prefix
        layer.weight = torch.nn.Parameter(
            torch.randn(128, 128, device="cuda", dtype=torch.float16),
            requires_grad=False,
        )
        return layer

    monkeypatch.delenv("VLLM_RDNA_DENSE_INT8_EXCLUDE", raising=False)
    kv_b = make_layer("model.layers.0.self_attn.kv_b_proj")
    di.make_shadow(kv_b)
    assert not hasattr(kv_b, "weight_i8")
    assert kv_b.weight.numel() == 128 * 128

    q_a = make_layer("model.layers.0.self_attn.q_a_proj")
    di.make_shadow(q_a)
    assert hasattr(q_a, "weight_i8")
    assert q_a.weight.numel() == 0

    monkeypatch.setenv("VLLM_RDNA_DENSE_INT8_EXCLUDE", "")
    kv_b_allowed = make_layer("model.layers.0.self_attn.kv_b_proj")
    di.make_shadow(kv_b_allowed)
    assert hasattr(kv_b_allowed, "weight_i8")
    assert kv_b_allowed.weight.numel() == 0


def test_dequant_scratch_single_flat_buffer_no_leak(monkeypatch):
    """Single per-device scratch flat buffer prevents multi-shape VRAM leaks."""
    from vllm.model_executor.layers import rdna_dense_int8 as di

    monkeypatch.setattr(di, "_DEQUANT_HIP", True)
    di.clear_scratch()

    def run_shape(n: int, k: int) -> torch.Tensor:
        w = torch.randint(-127, 128, (n, k), dtype=torch.int8, device="cuda")
        s = torch.rand(n, dtype=torch.float16, device="cuda") + 0.1
        return di.dequant(w, s)

    big = run_shape(512, 512)
    ptr = big.data_ptr()
    alloc_after_big = torch.accelerator.memory_allocated()
    for n, k in ((128, 256), (256, 128), (64, 512)):
        buf = run_shape(n, k)
        assert buf.data_ptr() == ptr
        assert torch.accelerator.memory_allocated() == alloc_after_big

    del big, buf
    di.clear_scratch()
    assert len(di._SCRATCH) == 0
    assert torch.accelerator.memory_allocated() < alloc_after_big


def test_dequant_scratch_distinct_slots_do_not_alias(monkeypatch):
    """Concurrent live dequants on distinct slots must not overwrite each other."""
    from vllm.model_executor.layers import rdna_dense_int8 as di

    monkeypatch.setattr(di, "_DEQUANT_HIP", True)
    di.clear_scratch()
    g = torch.Generator(device="cuda").manual_seed(21)

    w0 = torch.randint(
        -127, 128, (336, 1024), dtype=torch.int8, device="cuda", generator=g
    )
    s0 = (torch.rand(336, dtype=torch.float16, device="cuda", generator=g) + 0.1) * 0.05
    w1 = torch.randint(
        -127, 128, (1024, 320), dtype=torch.int8, device="cuda", generator=g
    )
    s1 = (
        torch.rand(1024, dtype=torch.float16, device="cuda", generator=g) + 0.1
    ) * 0.05

    want0 = torch.mul(w0, s0[:, None])
    want1 = torch.mul(w1, s1[:, None])

    got0 = di.dequant(w0, s0, slot=0)
    got1 = di.dequant(w1, s1, slot=1)

    assert got0.data_ptr() != got1.data_ptr()
    _assert_bit_equal(got0, want0, "slot=0 preserved after slot=1 dequant")
    _assert_bit_equal(got1, want1, "slot=1 dequant")

    del got0, got1
    di.clear_scratch()
    assert len(di._SCRATCH) == 0


def _quant_shadow(
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize FP16 [N, K] weights to symmetric INT8 shadow, scale, colsum."""
    s = w.float().abs().amax(dim=1).clamp_min(1e-8) / 127.0
    wi = (
        torch.round(w.float() / s[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
    )
    return wi, s.to(torch.float16).contiguous(), wi.sum(dim=1, dtype=torch.int32)


def test_rdna_shared_expert_released_no_scratch_clobber():
    """Shared expert fallback must not alias w1/w2 when W8A8 is skipped."""
    import torch.nn.functional as F

    from vllm.model_executor.layers import rdna_ops

    torch.manual_seed(22)
    dev = "cuda"
    h, inter_tp = 2560, 160
    w1 = (
        torch.randn(2 * inter_tp, h, device=dev, dtype=torch.float16) * 0.05
    ).contiguous()
    w2 = (torch.randn(h, inter_tp, device=dev, dtype=torch.float16) * 0.05).contiguous()
    wg = (torch.randn(h, device=dev, dtype=torch.float16) * 0.05).contiguous()

    w1_i8, s1, c1 = _quant_shadow(w1)
    w2_i8, s2, c2 = _quant_shadow(w2)
    empty = torch.empty((0,), device=dev, dtype=torch.float16)

    for m in (48, 262):
        x = torch.randn(m, h, device=dev, dtype=torch.float16)
        ref = rdna_ops._rdna_shared_expert(x, w1, None, None, w2, None, None, wg)
        got = rdna_ops._rdna_shared_expert(
            x, empty, w1_i8, s1, empty, w2_i8, s2, wg, c1, c2
        )
        cos = F.cosine_similarity(
            got.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert cos > 0.995, f"shared expert M={m} cos={cos:.6f}"


def test_rdna_hc_mix_released_no_scratch_clobber():
    """HC fallback (M=24 < W8A8 min) must not alias w_down and w_up."""
    import torch.nn.functional as F

    from vllm.model_executor.layers import rdna_ops

    torch.manual_seed(23)
    dev = "cuda"
    h, hc_count, lora_rank, n_down = 2560, 4, 320, 336
    w_down = (
        torch.randn(n_down, h * hc_count, device=dev, dtype=torch.float16) * 0.02
    ).contiguous()
    w_up = (
        torch.randn(h * hc_count, lora_rank, device=dev, dtype=torch.float16) * 0.02
    ).contiguous()

    wd_i8, sd, cd = _quant_shadow(w_down)
    wu_i8, su, cu = _quant_shadow(w_up)
    empty = torch.empty((0,), device=dev, dtype=torch.float16)

    xn = torch.randn(24, h * hc_count, device=dev, dtype=torch.float16)
    bi_ref, inj_ref = rdna_ops._rdna_hc_mix(
        xn, w_down, None, None, w_up, None, None, lora_rank, hc_count
    )
    bi_got, inj_got = rdna_ops._rdna_hc_mix(
        xn, empty, wd_i8, sd, empty, wu_i8, su, lora_rank, hc_count, cd, cu
    )
    cos_bi = F.cosine_similarity(
        bi_got.float().flatten(), bi_ref.float().flatten(), dim=0
    ).item()
    cos_inj = F.cosine_similarity(
        inj_got.float().flatten(), inj_ref.float().flatten(), dim=0
    ).item()
    max_diff_bi = (bi_got - bi_ref).abs().max().item()
    assert cos_bi > 0.999, f"HC M=24 cos_bi={cos_bi:.6f}"
    assert cos_inj > 0.999, f"HC M=24 cos_inj={cos_inj:.6f}"
    assert max_diff_bi < 0.02, f"HC M=24 max_diff_bi={max_diff_bi:.5f}"


def test_dequant_cudagraph_capture_pointer_stable(monkeypatch):
    """Capture-time dequant never aliases or frees graph-captured pointers."""
    from vllm.model_executor.layers import rdna_dense_int8 as di

    monkeypatch.setattr(di, "_DEQUANT_HIP", True)
    di.clear_scratch()
    g = torch.Generator(device="cuda").manual_seed(24)

    w_small = torch.randint(
        -127, 128, (64, 64), dtype=torch.int8, device="cuda", generator=g
    )
    s_small = (
        torch.rand(64, dtype=torch.float16, device="cuda", generator=g) + 0.1
    ) * 0.05
    w_slot1 = torch.randint(
        -127, 128, (64, 128), dtype=torch.int8, device="cuda", generator=g
    )
    s_slot1 = (
        torch.rand(64, dtype=torch.float16, device="cuda", generator=g) + 0.1
    ) * 0.05
    w_big = torch.randint(
        -127, 128, (512, 512), dtype=torch.int8, device="cuda", generator=g
    )
    s_big = (
        torch.rand(512, dtype=torch.float16, device="cuda", generator=g) + 0.1
    ) * 0.05

    # Warm slot=0 eagerly before capture; leave slot=1 unallocated in _SCRATCH.
    di.dequant(w_small, s_small, slot=0)
    out0 = torch.empty((64, 64), dtype=torch.float16, device="cuda")
    out1 = torch.empty((64, 128), dtype=torch.float16, device="cuda")
    ref0 = torch.mul(w_small, s_small[:, None])
    ref1 = torch.mul(w_slot1, s_slot1[:, None])

    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out0.copy_(di.dequant(w_small, s_small, slot=0))
        out1.copy_(di.dequant(w_slot1, s_slot1, slot=1))
    torch.accelerator.synchronize()

    assert all(slot != 1 for _, _, slot in di._SCRATCH)

    # Eagerly grow slot=0 and allocate slot=1, then taint the new buffers.
    big0 = di.dequant(w_big, s_big, slot=0)
    big1 = di.dequant(w_big, s_big, slot=1)
    big0.fill_(7.0)
    big1.fill_(-3.0)
    del big0, big1

    out0.zero_()
    out1.zero_()
    graph.replay()
    torch.accelerator.synchronize()

    _assert_bit_equal(out0, ref0, "slot=0 graph replay after eager growth")
    _assert_bit_equal(out1, ref1, "slot=1 graph replay after eager alloc")

    del graph, out0, out1
    di.clear_scratch()


def test_dequant_scratch_distinct_streams_do_not_alias(monkeypatch):
    """Auxiliary streams must use separate scratch buffers from the main stream."""
    from vllm.model_executor.layers import rdna_dense_int8 as di

    monkeypatch.setattr(di, "_DEQUANT_HIP", True)
    di.clear_scratch()
    g = torch.Generator(device="cuda").manual_seed(25)

    w_main = torch.randint(
        -127, 128, (512, 256), dtype=torch.int8, device="cuda", generator=g
    )
    s_main = (
        torch.rand(512, dtype=torch.float16, device="cuda", generator=g) + 0.1
    ) * 0.05
    w_aux = torch.randint(
        -127, 128, (320, 256), dtype=torch.int8, device="cuda", generator=g
    )
    s_aux = (
        torch.rand(320, dtype=torch.float16, device="cuda", generator=g) + 0.1
    ) * 0.05

    want_main = torch.mul(w_main, s_main[:, None])
    want_aux = torch.mul(w_aux, s_aux[:, None])

    aux_stream = torch.cuda.Stream()
    buf_main = di.dequant(w_main, s_main)
    with torch.cuda.stream(aux_stream):
        buf_aux = di.dequant(w_aux, s_aux)
    torch.accelerator.synchronize()

    assert buf_main.data_ptr() != buf_aux.data_ptr()
    _assert_bit_equal(buf_main, want_main, "main stream scratch after aux dequant")
    _assert_bit_equal(buf_aux, want_aux, "aux stream scratch")

    del buf_main, buf_aux
    di.clear_scratch()
    assert len(di._SCRATCH) == 0


@pytest.mark.parametrize(
    ("m", "expect_tile"),
    [(5, False), (7, False), (8, True), (12, True), (16, True), (24, True)],
)
def test_rdna_dense_gemm_w8a16_tile_dispatch_cutoff(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    expect_tile: bool,
):
    """_rdna_dense_gemm dispatches M >= 8 to rdna_gemm_w8a16_smallm and
    M <= 7 to gemv_i8_rdna2 (and falls back when _W8A16_TILE_EN is False)."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers import rdna_ops

    if not hasattr(torch.ops._rocm_C, "rdna_gemm_w8a16_smallm"):
        pytest.skip("rdna_gemm_w8a16_smallm not built")

    assert rdna_ops._W8A16_DENSE_MIN == 8
    calls: list[str] = []
    orig_tile = ops.rdna_gemm_w8a16_smallm
    orig_gemv = ops.gemv_i8_rdna2

    def _wrap_tile(*args, **kwargs):
        calls.append("tile")
        return orig_tile(*args, **kwargs)

    def _wrap_gemv(*args, **kwargs):
        calls.append("gemv")
        return orig_gemv(*args, **kwargs)

    monkeypatch.setattr(ops, "rdna_gemm_w8a16_smallm", _wrap_tile)
    monkeypatch.setattr(ops, "gemv_i8_rdna2", _wrap_gemv)

    x = torch.randn((m, 256), dtype=torch.float16, device="cuda") * 0.25
    w_i8 = torch.randint(-64, 64, (128, 256), dtype=torch.int8, device="cuda")
    scale = (torch.rand(128, dtype=torch.float16, device="cuda") + 0.1) * 0.01
    dummy_w = torch.empty(0, dtype=torch.float16, device="cuda")

    out = rdna_ops._rdna_dense_gemm(x, dummy_w, w_i8, scale, None)
    assert calls == ["tile" if expect_tile else "gemv"]
    ref = torch.nn.functional.linear(x.float(), (w_i8.float() * scale.float()[:, None]))
    torch.testing.assert_close(out.float(), ref, atol=5e-2, rtol=2e-2)

    if expect_tile:
        calls.clear()
        monkeypatch.setattr(rdna_ops, "_W8A16_TILE_EN", False)
        rdna_ops._rdna_dense_gemm(x, dummy_w, w_i8, scale, None)
        assert calls == ["gemv"]

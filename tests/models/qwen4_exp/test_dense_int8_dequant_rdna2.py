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

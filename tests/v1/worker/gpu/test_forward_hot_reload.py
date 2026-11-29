# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for opt-in warm forward hot-reload."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.v1.worker.gpu.forward_hot_reload import (
    ForwardHotReloader,
    parse_bool_flag,
)


class _DummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(4, dtype=torch.float32))
        self.proj = nn.Linear(4, 4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


class _FakeCGManager:
    def __init__(self, *, needs: bool = True, fail_calls: set[int] | None = None):
        self._needs = needs
        self.graphs: dict[str, object] = {"g1": object()}
        self._graphs_captured = True
        self.released = 0
        self.fail_calls = fail_calls or set()

    def needs_capture(self) -> bool:
        return self._needs

    def release_graphs(self) -> None:
        self.released += 1
        self.graphs.clear()
        self._graphs_captured = False


class _FakeRunner:
    def __init__(
        self, cg: _FakeCGManager | None = None, *, fail_calls: set[int] | None = None
    ):
        self.cudagraph_manager = cg
        self.speculator = None
        self.capture_calls = 0
        self.fail_calls = fail_calls or set()

    def capture_model(self) -> int:
        self.capture_calls += 1
        if self.capture_calls in self.fail_calls:
            raise RuntimeError("synthetic graph capture failure")
        if self.cudagraph_manager is not None:
            self.cudagraph_manager.graphs["recaptured"] = object()
            self.cudagraph_manager._graphs_captured = True
        return 0


def _write_candidate(tmp_path: Path, name: str, source: str) -> tuple[Path, str]:
    p = tmp_path / name
    p.write_text(source, encoding="utf-8")
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    return p, digest


def test_parse_bool_flag():
    assert parse_bool_flag(True) is True
    assert parse_bool_flag("false") is False
    assert parse_bool_flag("0") is False
    assert parse_bool_flag("YES") is True
    with pytest.raises(ValueError, match="Invalid boolean flag"):
        parse_bool_flag("maybe")


def test_hot_reload_refused_when_disabled(monkeypatch, tmp_path):
    monkeypatch.setattr(envs, "VLLM_ENABLE_FORWARD_HOT_RELOAD", False)
    p, sha = _write_candidate(
        tmp_path,
        "cand.py",
        "def make_forward(orig):\n    return lambda x: orig(x) + 1\n",
    )
    reloader = ForwardHotReloader()
    model = _DummyModel()
    runner = _FakeRunner()
    with pytest.raises(RuntimeError, match="disabled"):
        reloader.hot_reload_forward(model, runner, str(p), sha, recapture_graphs=False)
    assert reloader.status()["enabled"] is False


def test_hot_reload_sha_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr(envs, "VLLM_ENABLE_FORWARD_HOT_RELOAD", True)
    p, _ = _write_candidate(
        tmp_path,
        "cand.py",
        "def make_forward(orig):\n    return lambda x: orig(x)\n",
    )
    reloader = ForwardHotReloader()
    model = _DummyModel()
    runner = _FakeRunner()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        reloader.hot_reload_forward(
            model, runner, str(p), "0" * 64, recapture_graphs=False
        )


def test_hot_reload_swap_recapture_and_restore(monkeypatch, tmp_path):
    monkeypatch.setattr(envs, "VLLM_ENABLE_FORWARD_HOT_RELOAD", True)
    p, sha = _write_candidate(
        tmp_path,
        "cand_scale.py",
        "def make_forward(orig):\n    return lambda x: orig(x) * 3.0\n",
    )
    model = _DummyModel()
    cg = _FakeCGManager(needs=True)
    runner = _FakeRunner(cg)
    reloader = ForwardHotReloader()
    x = torch.ones(4)

    assert torch.equal(model(x), torch.ones(4))
    st = reloader.hot_reload_forward(model, runner, str(p), sha, recapture_graphs=True)
    assert st["active"] is True
    assert st["swap_count"] == 1
    assert st["broken"] is False
    assert cg.released == 1
    assert runner.capture_calls == 1
    assert torch.equal(model(x), torch.full((4,), 3.0))

    st_restored = reloader.restore_forward(model, runner, recapture_graphs=True)
    assert st_restored["active"] is False
    assert cg.released == 2
    assert runner.capture_calls == 2
    assert torch.equal(model(x), torch.ones(4))


def test_hot_reload_patch_hook_and_process_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(envs, "VLLM_ENABLE_FORWARD_HOT_RELOAD", True)
    p, sha = _write_candidate(
        tmp_path,
        "cand_patch.py",
        """
import sys
import torch

def make_patch(model):
    sys.path.append('/tmp/hot_reload_extra')
    torch.set_default_dtype(torch.float16)
    orig = model.proj.forward
    model.proj.forward = lambda t: orig(t) * 0.0
    def undo():
        model.proj.forward = orig
    return None, undo
""",
    )
    model = _DummyModel()
    runner = _FakeRunner()
    reloader = ForwardHotReloader()
    x = torch.ones(1, 4)
    before = model.proj(x)
    sys_path_before = list(sys.path)
    dtype_before = torch.get_default_dtype()

    reloader.hot_reload_forward(model, runner, str(p), sha, recapture_graphs=False)
    assert torch.count_nonzero(model.proj(x)) == 0

    reloader.restore_forward(model, runner, recapture_graphs=False)
    assert sys.path == sys_path_before
    assert torch.get_default_dtype() == dtype_before
    assert torch.equal(model.proj(x), before)


def test_hot_reload_detects_parameter_storage_mutation(monkeypatch, tmp_path):
    monkeypatch.setattr(envs, "VLLM_ENABLE_FORWARD_HOT_RELOAD", True)
    p, sha = _write_candidate(
        tmp_path,
        "cand_mutate_weight.py",
        """
import torch

def make_patch(model):
    model.weight = torch.nn.Parameter(torch.zeros_like(model.weight))
    return None, lambda: None
""",
    )
    model = _DummyModel()
    runner = _FakeRunner()
    reloader = ForwardHotReloader()
    reloader.hot_reload_forward(model, runner, str(p), sha, recapture_graphs=False)
    with pytest.raises(RuntimeError, match="mutated resident parameter storage"):
        reloader.restore_forward(model, runner, recapture_graphs=False)
    assert reloader.status()["broken"] is True


def test_hot_reload_rolls_back_on_capture_failure_and_latches_broken(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(envs, "VLLM_ENABLE_FORWARD_HOT_RELOAD", True)
    p, sha = _write_candidate(
        tmp_path,
        "cand.py",
        "def make_forward(orig):\n    return lambda x: orig(x) * 2.0\n",
    )
    model = _DummyModel()
    cg = _FakeCGManager(needs=True)
    # Fail swap capture (call 1), succeed rollback capture (call 2).
    runner = _FakeRunner(cg, fail_calls={1})
    reloader = ForwardHotReloader()
    with pytest.raises(RuntimeError, match="synthetic graph capture failure"):
        reloader.hot_reload_forward(model, runner, str(p), sha, recapture_graphs=True)
    assert reloader.status()["active"] is False
    assert reloader.status()["broken"] is False
    assert runner.capture_calls == 2
    assert torch.equal(model(torch.ones(4)), torch.ones(4))

    # Fail both swap capture (call 3) and rollback capture (call 4) -> broken latch.
    runner.fail_calls = {3, 4}
    with pytest.raises(RuntimeError, match="rollback failed"):
        reloader.hot_reload_forward(model, runner, str(p), sha, recapture_graphs=True)
    assert reloader.status()["broken"] is True
    with pytest.raises(RuntimeError, match="broken"):
        reloader.hot_reload_forward(model, runner, str(p), sha, recapture_graphs=True)


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="GPU graph test")
def test_forward_hot_reload_live_gpu_graph_recapture(monkeypatch, tmp_path):
    monkeypatch.setattr(envs, "VLLM_ENABLE_FORWARD_HOT_RELOAD", True)
    dev = torch.accelerator.current_accelerator()
    model = _DummyModel().to(dev)
    buf = torch.ones(4, device=dev)
    out = torch.empty(4, device=dev)

    class _RealGraphRunner:
        def __init__(self) -> None:
            self.graphs: dict[str, torch.cuda.CUDAGraph] = {}
            self.cudagraph_manager = type(
                "_CG",
                (),
                {
                    "needs_capture": lambda _s: True,
                    "release_graphs": lambda _s: self.graphs.clear(),
                },
            )()
            self.speculator = None
            self.capture_model()

        def capture_model(self) -> int:
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
                out.copy_(model(buf))
            torch.cuda.current_stream().wait_stream(s)
            self.graphs["decode"] = g
            return 0

    p, sha = _write_candidate(
        tmp_path,
        "cand_gpu.py",
        "def make_forward(orig):\n    return lambda x: orig(x) * 5.0\n",
    )
    runner = _RealGraphRunner()
    reloader = ForwardHotReloader()
    runner.graphs["decode"].replay()
    torch.accelerator.synchronize()
    assert torch.equal(out.cpu(), torch.ones(4))

    reloader.hot_reload_forward(model, runner, str(p), sha, recapture_graphs=True)
    runner.graphs["decode"].replay()
    torch.accelerator.synchronize()
    assert torch.equal(out.cpu(), torch.full((4,), 5.0))

    reloader.restore_forward(model, runner, recapture_graphs=True)
    runner.graphs["decode"].replay()
    torch.accelerator.synchronize()
    assert torch.equal(out.cpu(), torch.ones(4))

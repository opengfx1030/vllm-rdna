# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in warm forward hot-reload for fast kernel/forward development iteration.

Keeps model weights and KV cache resident in an idle vLLM worker, swaps the
model forward callable (and/or optional layer hooks) after SHA-256 verification,
re-captures CUDA/HIP decode graphs, and restores baseline cleanly with process
and parameter-storage integrity checks.

Disabled by default; requires ``VLLM_ENABLE_FORWARD_HOT_RELOAD=1``.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib.util
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.v1.worker.workspace import unlock_workspace

logger = init_logger(__name__)

_ParameterFingerprint = tuple[
    tuple[int, ...],
    torch.dtype,
    torch.device,
    int,
    int,
]


def parse_bool_flag(value: Any, *, default: bool = True) -> bool:
    """Parse Python or string booleans from collective_rpc HTTP payloads."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("1", "true", "yes", "on"):
            return True
        if norm in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"Invalid boolean flag: {value!r}")
    if value is None:
        return default
    raise ValueError(f"Unsupported boolean flag type: {type(value).__name__}")


def _verify_file_sha256(path: Path, expected_sha256: str) -> str:
    norm_expected = expected_sha256.strip().lower()
    if len(norm_expected) != 64 or any(
        ch not in "0123456789abcdef" for ch in norm_expected
    ):
        raise ValueError("expected a 64-hex-char SHA-256 digest for forward hot-reload")
    if not path.is_file():
        raise FileNotFoundError(f"Hot-reload candidate not found: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != norm_expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {norm_expected}, got {actual}"
        )
    return actual


def _load_candidate_module(path: Path, digest: str) -> Any:
    mod_name = f"_vllm_hot_reload_{digest[:12]}_{time.monotonic_ns()}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return module


def _snapshot_param_storage(model: nn.Module) -> dict[str, _ParameterFingerprint]:
    snapshot: dict[str, _ParameterFingerprint] = {}
    for name, param in model.named_parameters():
        snapshot[name] = (
            tuple(param.shape),
            param.dtype,
            param.device,
            param.data_ptr(),
            int(param.storage_offset()),
        )
    return snapshot


@dataclass
class _CapturedProcessState:
    sys_path: list[str]
    default_dtype: torch.dtype
    deterministic_algorithms: bool | None
    matmul_allow_tf32: bool | None
    cudnn_allow_tf32: bool | None
    param_fingerprints: dict[str, _ParameterFingerprint] = field(default_factory=dict)


class ProcessStateGuard:
    """Capture and verify process globals and resident parameter storage."""

    def __init__(self) -> None:
        self._baseline: _CapturedProcessState | None = None

    def capture(self, model: nn.Module) -> None:
        det_alg: bool | None = None
        if hasattr(torch, "are_deterministic_algorithms_enabled"):
            det_alg = bool(torch.are_deterministic_algorithms_enabled())
        matmul_tf32 = (
            bool(torch.backends.cuda.matmul.allow_tf32)
            if hasattr(torch.backends, "cuda")
            and hasattr(torch.backends.cuda, "matmul")
            else None
        )
        cudnn_tf32 = (
            bool(torch.backends.cudnn.allow_tf32)
            if hasattr(torch.backends, "cudnn")
            and hasattr(torch.backends.cudnn, "allow_tf32")
            else None
        )
        self._baseline = _CapturedProcessState(
            sys_path=list(sys.path),
            default_dtype=torch.get_default_dtype(),
            deterministic_algorithms=det_alg,
            matmul_allow_tf32=matmul_tf32,
            cudnn_allow_tf32=cudnn_tf32,
            param_fingerprints=_snapshot_param_storage(model),
        )

    def restore_and_verify(self, model: nn.Module) -> None:
        if self._baseline is None:
            return
        sys.path[:] = self._baseline.sys_path
        torch.set_default_dtype(self._baseline.default_dtype)
        if self._baseline.deterministic_algorithms is not None and hasattr(
            torch, "use_deterministic_algorithms"
        ):
            torch.use_deterministic_algorithms(
                self._baseline.deterministic_algorithms, warn_only=True
            )
        if self._baseline.matmul_allow_tf32 is not None and hasattr(
            torch.backends.cuda, "matmul"
        ):
            torch.backends.cuda.matmul.allow_tf32 = self._baseline.matmul_allow_tf32
        if self._baseline.cudnn_allow_tf32 is not None and hasattr(
            torch.backends, "cudnn"
        ):
            torch.backends.cudnn.allow_tf32 = self._baseline.cudnn_allow_tf32

        current = _snapshot_param_storage(model)
        if set(current.keys()) != set(self._baseline.param_fingerprints.keys()):
            missing = set(self._baseline.param_fingerprints) - set(current)
            extra = set(current) - set(self._baseline.param_fingerprints)
            raise RuntimeError(
                "Hot-reload violated model parameter structure: "
                f"missing={sorted(missing)[:4]}, extra={sorted(extra)[:4]}"
            )
        drifted = [
            name
            for name, expected in self._baseline.param_fingerprints.items()
            if current[name] != expected
        ]
        if drifted:
            raise RuntimeError(
                "Hot-reload mutated resident parameter storage for: "
                f"{drifted[:4]} ({len(drifted)} total)"
            )


def _bind_forward_callable(model: nn.Module, fn: Callable[..., Any]) -> None:
    """Bind a replacement forward callable cleanly onto ``model``."""
    model.forward = fn


def _release_and_recapture(
    model_runner: Any, *, recapture_graphs: bool
) -> tuple[bool, float]:
    """Drop captured CUDA/HIP graphs and optionally re-capture with fresh forward."""
    if not recapture_graphs:
        return False, 0.0
    cudagraph_manager = getattr(model_runner, "cudagraph_manager", None)
    if cudagraph_manager is None or not cudagraph_manager.needs_capture():
        return False, 0.0

    t0 = time.perf_counter()
    if torch.accelerator.is_available():
        torch.accelerator.synchronize()
    cudagraph_manager.release_graphs()
    speculator = getattr(model_runner, "speculator", None)
    if speculator is not None:
        spec_cg = getattr(speculator, "cudagraph_manager", None)
        if spec_cg is not None and hasattr(spec_cg, "release_graphs"):
            spec_cg.release_graphs()
    with contextlib.suppress(Exception):
        # Runners without an initialized WorkspaceManager do not need unlocking.
        unlock_workspace()
    gc.collect()
    if torch.accelerator.is_available():
        torch.accelerator.empty_cache()

    model_runner.capture_model()
    return True, round(time.perf_counter() - t0, 3)


class ForwardHotReloader:
    """Coordinate safe opt-in forward hot-reload and rollback on a worker rank."""

    def __init__(self) -> None:
        self._guard = ProcessStateGuard()
        self._original_forward: Callable[..., Any] | None = None
        self._undo_fn: Callable[[], None] | None = None
        self._active_path: str | None = None
        self._active_sha256: str | None = None
        self._loaded_mod_name: str | None = None
        self._swap_count: int = 0
        self._broken: bool = False
        self._last_recapture_s: float = 0.0

    def _require_enabled(self) -> None:
        if not envs.VLLM_ENABLE_FORWARD_HOT_RELOAD:
            raise RuntimeError(
                "Forward hot-reload is disabled; set "
                "VLLM_ENABLE_FORWARD_HOT_RELOAD=1 to enable this dev-only path."
            )
        if self._broken:
            raise RuntimeError(
                "Forward hot-reload state is broken after a failed rollback; "
                "restart the server before evaluating further candidates."
            )

    def _revert_hooks(self, model: nn.Module) -> None:
        if self._undo_fn is not None:
            try:
                self._undo_fn()
            finally:
                self._undo_fn = None
        if self._original_forward is not None:
            model.forward = self._original_forward
        if self._loaded_mod_name is not None:
            sys.modules.pop(self._loaded_mod_name, None)
            self._loaded_mod_name = None
        self._active_path = None
        self._active_sha256 = None

    def hot_reload_forward(
        self,
        model: nn.Module,
        model_runner: Any,
        module_path: str,
        sha256: str,
        *,
        recapture_graphs: bool = True,
    ) -> dict[str, Any]:
        """Verify, load, bind, and re-capture a candidate forward module."""
        self._require_enabled()
        path = Path(module_path).expanduser().resolve()
        digest = _verify_file_sha256(path, sha256)

        if self._active_path is not None:
            self.restore_forward(model, model_runner, recapture_graphs=False)

        if self._original_forward is None:
            self._original_forward = model.forward
        self._guard.capture(model)

        module = _load_candidate_module(path, digest)
        self._loaded_mod_name = module.__name__
        try:
            new_forward: Callable[..., Any] | None = None
            undo_fn: Callable[[], None] | None = None
            if hasattr(module, "make_patch"):
                patch_res = module.make_patch(model)
                if isinstance(patch_res, tuple) and len(patch_res) == 2:
                    new_forward, undo_fn = patch_res
                else:
                    raise TypeError(
                        "make_patch(model) must return (new_forward_or_none, undo_fn)"
                    )
            elif hasattr(module, "make_forward"):
                new_forward = module.make_forward(self._original_forward)
            else:
                raise AttributeError(
                    f"{path} must define make_forward(original_forward) or "
                    "make_patch(model)"
                )

            self._undo_fn = undo_fn
            if new_forward is not None:
                if not callable(new_forward):
                    raise TypeError("Hot-reload replacement forward must be callable")
                _bind_forward_callable(model, new_forward)

            recaptured, elapsed_s = _release_and_recapture(
                model_runner, recapture_graphs=recapture_graphs
            )
            self._active_path = str(path)
            self._active_sha256 = digest
            self._swap_count += 1
            self._last_recapture_s = elapsed_s
            logger.info(
                "Hot-reloaded forward from %s (sha256=%s, recaptured=%s in %.2fs)",
                path,
                digest[:12],
                recaptured,
                elapsed_s,
            )
            return self.status()
        except Exception as swap_err:
            logger.exception(
                "Forward hot-reload failed for %s; rolling back to baseline", path
            )
            try:
                self._revert_hooks(model)
                self._guard.restore_and_verify(model)
                _release_and_recapture(model_runner, recapture_graphs=recapture_graphs)
            except Exception as rb_err:
                self._broken = True
                logger.exception("Baseline rollback after failed hot-reload failed")
                raise RuntimeError(
                    f"Hot-reload failed ({swap_err}) and rollback failed ({rb_err})"
                ) from rb_err
            raise

    def restore_forward(
        self,
        model: nn.Module,
        model_runner: Any,
        *,
        recapture_graphs: bool = True,
    ) -> dict[str, Any]:
        """Restore the baseline forward callable and re-capture baseline graphs."""
        self._require_enabled()
        had_active = (
            self._active_path is not None
            or self._undo_fn is not None
            or (
                self._original_forward is not None
                and model.forward != self._original_forward
            )
        )
        try:
            self._revert_hooks(model)
            self._guard.restore_and_verify(model)
            recaptured, elapsed_s = _release_and_recapture(
                model_runner, recapture_graphs=(recapture_graphs and had_active)
            )
            self._last_recapture_s = elapsed_s
            logger.info(
                "Restored baseline forward (had_active=%s, recaptured=%s in %.2fs)",
                had_active,
                recaptured,
                elapsed_s,
            )
            return self.status()
        except Exception as err:
            self._broken = True
            logger.exception("Forward hot-reload restore failed")
            raise RuntimeError(f"Forward hot-reload restore failed: {err}") from err

    def status(self) -> dict[str, Any]:
        return {
            "enabled": bool(envs.VLLM_ENABLE_FORWARD_HOT_RELOAD),
            "active": self._active_path is not None,
            "module_path": self._active_path,
            "sha256": self._active_sha256,
            "swap_count": self._swap_count,
            "broken": self._broken,
            "last_recapture_s": self._last_recapture_s,
        }

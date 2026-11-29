# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression test: MonoLayer setup failure must not pin traceback frames."""

import gc
import logging
import weakref

import pytest
import torch

from vllm.logger import _print_warning_once, init_logger
from vllm.models.qwen4_exp.amd.mono.rdna2.layout import MonoLayer


class _SentinelActivation:
    """Stand-in for a live activation tensor held in a caller's frame."""


class _DummyLayer(torch.nn.Module):
    pass


@pytest.mark.parametrize("method_name", ["setup", "setup_k1"])
def test_monolayer_warning_once_does_not_pin_exception_tracebacks(
    monkeypatch, caplog, method_name: str
):
    mono_logger = init_logger("vllm.models.qwen4_exp.amd.mono.rdna2.layout")
    monkeypatch.setattr(
        "vllm.logger._should_log_with_scope",
        lambda scope: True,
    )
    _print_warning_once.cache_clear()
    try:

        def _trigger_failure() -> weakref.ref[_SentinelActivation]:
            local_activation = _SentinelActivation()
            ref = weakref.ref(local_activation)
            mono = MonoLayer(_DummyLayer())

            def _fail(*args, **kwargs):
                # Keep `local_activation` referenced inside the failing frame.
                _ = local_activation
                raise ValueError("int8 HC shadows are not supported")

            setattr(mono, f"_{method_name}", _fail)
            assert getattr(mono, method_name)() is False
            return ref

        with caplog.at_level(logging.WARNING, logger=mono_logger.name):
            ref1 = _trigger_failure()
            ref2 = _trigger_failure()

        gc.collect()
        assert ref1() is None
        assert ref2() is None
        assert len(caplog.records) == 1
    finally:
        _print_warning_once.cache_clear()

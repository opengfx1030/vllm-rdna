# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the zero-remote-code Qwen4MoeProcessor wrapper."""

import os

import pytest
from PIL import Image

from vllm.transformers_utils.processors.qwen4_moe import Qwen4MoeProcessor

_LOCAL_QWEN4_MODELS = (
    "/home/chenco_adm/models/Qwen4-35B-A3B-hi2-4bpw",
    "/home/chenco_adm/models/Qwen4-35B-A3B",
)


def _find_local_qwen4_model() -> str | None:
    for path in _LOCAL_QWEN4_MODELS:
        if os.path.isdir(path) and os.path.isdir(
            os.path.join(path, "tokenizer-compat")
        ):
            return path
    return None


def test_qwen4_moe_processor_no_remote_code() -> None:
    model_path = _find_local_qwen4_model()
    if model_path is None:
        pytest.skip("Local Qwen4 checkpoint not present on this host")

    proc = Qwen4MoeProcessor.from_pretrained(model_path, trust_remote_code=False)
    assert isinstance(proc, Qwen4MoeProcessor)
    assert proc.image_token_id == 248056
    assert proc.video_token_id == 248057

    img = Image.new("RGB", (256, 256), color=(12, 128, 220))
    inputs = proc(
        text=["<|vision_start|><|image_pad|><|vision_end|>Describe this image."],
        images=[img],
        return_tensors="pt",
    )
    assert "input_ids" in inputs
    assert "pixel_values" in inputs
    assert "image_grid_thw" in inputs
    assert inputs["image_grid_thw"].tolist() == [[1, 16, 16]]
    assert inputs["pixel_values"].shape == (256, 1536)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

from transformers import AutoTokenizer
from transformers.models.qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen3_vl import Qwen3VLProcessor, Qwen3VLVideoProcessor


class Qwen4MoeProcessor(Qwen3VLProcessor):
    """Stock Qwen3VLProcessor wrapper for Qwen4-35B-A3B (qwen4_moe) checkpoints.

    Qwen/Qwen4-35B-A3B configures ``auto_map`` to custom ``processing_qwen4.py``
    and tiktoken tokenizer code even though its preprocessor/video configs use
    ``Qwen2VLImageProcessorFast`` / Qwen3-VL conventions and ships an
    HF-compatible tokenizer under ``tokenizer-compat/``. Loading the stock
    transformers classes directly avoids requiring ``trust_remote_code=True``
    while keeping vLLM's multimodal pipeline intact.
    """

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        tokenizer = kwargs.pop("tokenizer", None)
        if tokenizer is None:
            compat_dir = os.path.join(
                str(pretrained_model_name_or_path), "tokenizer-compat"
            )
            tok_path = (
                compat_dir
                if os.path.isdir(str(pretrained_model_name_or_path))
                and os.path.isdir(compat_dir)
                else pretrained_model_name_or_path
            )
            tokenizer = AutoTokenizer.from_pretrained(tok_path, **kwargs)
        return cls(
            image_processor=Qwen2VLImageProcessor.from_pretrained(
                pretrained_model_name_or_path, **kwargs
            ),
            tokenizer=tokenizer,
            video_processor=Qwen3VLVideoProcessor.from_pretrained(
                pretrained_model_name_or_path, **kwargs
            ),
        )

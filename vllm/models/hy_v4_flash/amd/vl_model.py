# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HYV4-Flash VL wrapper for RDNA2 (text/language_model_only path)."""

from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    maybe_prefix,
)

from .model import HYV4FlashForCausalLM

logger = init_logger(__name__)


class HYV4FlashVLForConditionalGeneration(nn.Module):
    language_model_architecture = "HYV4FlashForCausalLM"
    requires_raw_input_tokens = True
    supports_pp = False
    packed_modules_mapping = {
        **HYV4FlashForCausalLM.packed_modules_mapping,
        "qkv": ["q_proj", "k_proj", "v_proj"],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
            "language_model.model.model.": "language_model.model.",
            "language_model.model.lm_head": "language_model.lm_head",
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.config = vllm_config.model_config.hf_config
        text_config = vllm_config.model_config.hf_text_config
        mm_cfg = vllm_config.model_config.multimodal_config
        self.language_model_only = bool(mm_cfg is None or mm_cfg.language_model_only)
        self.language_model = HYV4FlashForCausalLM(
            vllm_config=vllm_config.with_hf_config(text_config),
            prefix=maybe_prefix(prefix, "language_model"),
        )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        self.token_lookback_depth = self.language_model.token_lookback_depth
        engram_hash = self.language_model.model.engram_hash
        if engram_hash is not None:
            engram_hash.visual_token_ids = (
                getattr(self.config, "image_token_id", -1),
                getattr(self.config, "video_token_id", -1),
            )
        for name, value in vars(self.config).items():
            if name.startswith("dfly_"):
                setattr(self.language_model.config, name, value)

    @staticmethod
    def get_model_state_cls():
        return HYV4FlashForCausalLM.get_model_state_cls()

    def get_language_model(self) -> HYV4FlashForCausalLM:
        return self.language_model

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.embed_input_ids(input_ids)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.language_model.get_expert_mapping()

    def _filter_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        for name, value in weights:
            if name.startswith(("vit.", "visual.", "vision_model.")):
                if self.language_model_only:
                    logger.warning_once(
                        "HYV4Flash vision tower is not ported to RDNA2 yet; "
                        "skipping vision weights (language-model-only mode)."
                    )
                    continue
                raise NotImplementedError(
                    "HYV4Flash vision tower is not ported to RDNA2 yet; "
                    "pass --language-model-only."
                )
            yield name, value

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        with self.language_model.weight_loading_session():
            return AutoWeightsLoader(self).load_weights(
                self._filter_weights(weights), mapper=self.hf_to_vllm_mapper
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if kwargs:
            # Reject vision tensors clearly if a multimodal request slips through.
            for k, v in kwargs.items():
                if v is not None and k in ("pixel_values", "pixel_values_videos"):
                    raise NotImplementedError(
                        "HYV4Flash RDNA2 port currently runs text/language-model-only."
                    )
        return self.language_model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds=inputs_embeds,
            lookback_token_ids=lookback_token_ids,
        )

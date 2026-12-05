# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for Qwen4 MoE (e.g. Qwen/Qwen4-35B-A3B).

The checkpoint uses the Qwen4Exp architecture under the `qwen4_moe` model
types, which Transformers does not register yet. These subclasses only rename
the model types, so `isinstance` checks against the Qwen4Exp configs hold.
"""

from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig

QWEN4_MOE_MODEL_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text"})


class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
    model_type = "qwen4_moe_text"


class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
    model_type = "qwen4_moe_vision"


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"
    sub_configs_defaults = {
        "vision_config": Qwen4MoeVisionConfig,
        "text_config": Qwen4MoeTextConfig,
    }

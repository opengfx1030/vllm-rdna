# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, get_args

from vllm.config.speculative import MTPModelTypes
from vllm.logger import init_logger
from vllm.v1.spec_decode.dynamic.adaptive import AdaptiveSpecTokens, StepCostModel
from vllm.v1.worker.gpu.spec_decode.eagle.config import EagleSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    SpeculatorConfig,
)

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

logger = init_logger(__name__)

# Calibrated to post-Phase-3 4x V620 (gfx1030, TP=4/EP=4, FULL_AND_PIECEWISE)
# decode step wall times on Qwen3.8-Flash-Next-W4A16 + W8A8 + MTP=4
# (c=1..8 at K=4,4,3,3,2,2,2,2: 22.29, 29.77, 32.91, 37.89, 37.43, 40.14,
# 43.62, 47.60 ms).
_V620_TP4_MTP_STEP_COST = StepCostModel(
    forward_ms=(
        14.64,
        15.49,
        16.34,
        17.19,
        18.04,
        19.46,
        20.88,
        22.30,
        23.72,
        25.14,
        26.52,
        27.88,
        29.22,
        30.54,
        31.84,
        33.12,
        34.36,
        35.58,
        36.78,
        37.95,
        39.10,
        40.22,
        41.32,
        42.40,
    ),
    forward_row_ms=1.04,
    base_ms=1.25,
    draft_ms=0.70,
    draft_token_ms=0.50,
    draft_request_ms=0.30,
    host_ms=0.30,
)
_DEFAULT_ADAPTIVE_MIN_TOKENS = 2
_ESTIMATOR_OPTIONS = (
    "decay",
    "prior_accept",
    "prior_weight",
    "engine_decay",
    "engine_weight",
    "stop_margin",
    "probe_interval",
    "min_steps",
    "k_tolerance",
    "min_tokens",
)


class MTPSpeculatorConfig(EagleSpeculatorConfig):
    base_method = "mtp"
    speculator_class = "vllm.v1.worker.gpu.spec_decode.mtp.speculator.MTPSpeculator"
    supported_options = EagleSpeculatorConfig.supported_options | {
        "index_share_for_mtp_iteration",
        "speculator_options",
    }
    supports_pcp = True

    @classmethod
    def matches(cls, spec: "SpeculativeConfig") -> bool:
        model_type = spec.draft_model_config.hf_config.model_type
        return model_type in get_args(MTPModelTypes)

    @classmethod
    def specialize(cls, spec: "SpeculativeConfig") -> type[SpeculatorConfig]:
        if not spec.use_multi_module_mtp():
            return cls
        # Imported lazily since it imports this module.
        from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.config import (
            MultiModuleMTPSpeculatorConfig,
        )

        return MultiModuleMTPSpeculatorConfig

    @classmethod
    def default_model(cls, spec: "SpeculativeConfig") -> str | None:
        target = spec.target_model_config
        if target is None:
            raise ValueError("target_model_config must be present for mtp")
        # Align the quantization of draft model for cases such as
        # --quantization fp8 with a bf16 checkpoint.
        if not spec.quantization:
            spec.quantization = target.quantization
        # Use the draft model from the same model. Use model_weights if set
        # (e.g. runai_streamer replaces model with a local cache dir but keeps
        # the original path in model_weights), so the draft model can load
        # weights from the same source as the target model.
        return target.model_weights or target.model

    @classmethod
    def transformers_backend_hf_overrides(
        cls, spec: "SpeculativeConfig"
    ) -> dict[str, Any] | None:
        target = spec.target_model_config
        if (
            target is None
            or not target.using_transformers_backend()
            or getattr(target.hf_text_config, "num_mtp_layers", None) is None
        ):
            return None
        if target.hf_config is not target.hf_text_config:
            raise NotImplementedError(
                "The Transformers modeling backend does not support MTP for "
                "multimodal models yet."
            )
        moe = "MoE" if target.is_moe else ""
        return {
            "architectures": [f"Transformers{moe}ForMTP"],
            "n_predict": target.hf_text_config.num_mtp_layers,
        }

    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:
        target = spec.target_model_config
        if target is not None and target.hf_config.model_type == "deepseek_v41":
            raise ValueError(
                "DeepSeek V4.1 has no classic-MTP draft: its checkpoints ship "
                "DSpark stages under mtp.* (main_proj/markov_head/confidence_head) "
                "and carry no e_proj/h_proj/enorm/hnorm/hc_head weights. Use "
                "speculative method 'dspark' instead of 'mtp'."
            )
        if (
            spec.num_speculative_tokens > 1
            and spec.draft_model_config.hf_config.model_type
            not in ("step3p5_mtp", "step5_mtp", "inkling_mtp")
        ):
            logger.warning(
                "Enabling num_speculative_tokens > 1 will run "
                "multiple times of forward on same MTP layer"
                ",which may result in lower acceptance rate"
            )

    @classmethod
    def resolve_num_speculative_tokens(cls, spec: "SpeculativeConfig") -> None:
        if (
            "ParseAuxMTPModel" in spec.draft_model_config.architectures
            and spec.num_speculative_tokens not in (None, 1)
        ):
            raise ValueError("Parse 3.5 has only one trained MTP step")
        super().resolve_num_speculative_tokens(spec)

    @classmethod
    def validate_options(cls, spec: "SpeculativeConfig") -> None:
        options = spec.speculator_options or {}
        unknown = set(options) - {"adaptive_k"}
        if unknown:
            raise ValueError(
                f"unknown MTP speculator_options {sorted(unknown)}; "
                "supported: adaptive_k"
            )
        adaptive = options.get("adaptive_k")
        if adaptive is not None and not isinstance(adaptive, dict | bool):
            raise ValueError("adaptive_k must be a bool or a dict of overrides")
        if isinstance(adaptive, dict):
            valid = set(StepCostModel.__dataclass_fields__) | set(_ESTIMATOR_OPTIONS)
            extra = set(adaptive) - valid
            if extra:
                raise ValueError(
                    f"unknown adaptive_k options {sorted(extra)}; "
                    f"supported: {sorted(valid)}"
                )
            if "min_tokens" in adaptive:
                min_tokens = adaptive["min_tokens"]
                if (
                    isinstance(min_tokens, bool)
                    or not isinstance(min_tokens, int)
                    or min_tokens < 0
                ):
                    raise ValueError("adaptive_k min_tokens must be a non-negative int")

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        cls.validate_options(spec)
        super().apply_options(spec)
        if spec.index_share_for_mtp_iteration is None:
            return
        if spec.draft_model_config is None:
            raise ValueError(
                "index_share_for_mtp_iteration is only supported with method='mtp'"
            )
        spec.draft_model_config.hf_config.index_share_for_mtp_iteration = (
            spec.index_share_for_mtp_iteration
        )

    def _adaptive_options(self) -> dict[str, Any] | None:
        adaptive = (self.spec_config.speculator_options or {}).get("adaptive_k")
        if adaptive is None or adaptive is False:
            return None
        return adaptive if isinstance(adaptive, dict) else {}

    @property
    def uses_adaptive_num_tokens(self) -> bool:
        return self._adaptive_options() is not None

    @property
    def min_adaptive_num_tokens(self) -> int:
        options = self._adaptive_options()
        if options is None:
            return 0
        return int(options.get("min_tokens", _DEFAULT_ADAPTIVE_MIN_TOKENS))

    def make_num_tokens_policy(
        self, max_tokens: Sequence[int], tensor_parallel_size: int = 1
    ) -> AdaptiveSpecTokens | None:
        options = self._adaptive_options()
        if options is None:
            return None
        cost = {k: v for k, v in options.items() if k not in _ESTIMATOR_OPTIONS}
        if "forward_ms" in cost:
            cost["forward_ms"] = tuple(cost["forward_ms"])
        estimator = {k: options[k] for k in _ESTIMATOR_OPTIONS if k in options}
        estimator.setdefault("min_tokens", _DEFAULT_ADAPTIVE_MIN_TOKENS)
        policy = AdaptiveSpecTokens(
            cost=replace(_V620_TP4_MTP_STEP_COST, **cost),
            max_tokens=max_tokens,
            **estimator,
        )
        logger.info(
            "MTP adaptive_k policy enabled (min_tokens=%d, max_tokens=%s).",
            policy.min_tokens,
            list(max_tokens[1:]),
        )
        return policy

    def hash_factors(self) -> list[Any]:
        draft = self.spec_config.draft_model_config
        index_share = (
            getattr(draft.hf_config, "index_share_for_mtp_iteration", False)
            if draft is not None
            else False
        )
        return [
            index_share,
            self.uses_adaptive_num_tokens,
            self.min_adaptive_num_tokens,
        ]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFly configuration policy for HYV4-Flash checkpoints (including HI2 FP16 RDNA2)."""

from collections.abc import Callable
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING

from transformers import PreTrainedConfig

from vllm.models.hy_v4_flash.configs import SPARSE_ATTENTION
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.hy_v4 import HYV4Config
from vllm.v1.worker.gpu.spec_decode.dfly.config import DFlySpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


def _validate_dfly_target_quantization(
    target_quant: str | None, quant_config_raw: object
) -> None:
    if target_quant == "hi2":
        return
    if isinstance(quant_config_raw, dict):
        if quant_config_raw.get("quant_method") == "compressed-tensors":
            if quant_config_raw.get(
                "kv_cache_scheme"
            ) is not None or quant_config_raw.get("transform_config"):
                raise ValueError(
                    "DFly does not support compressed-tensors kv_cache_scheme "
                    "or transforms"
                )
            return
        if quant_config_raw.get("quant_method") == "fp8":
            return
    if target_quant is None:
        return
    raise ValueError(f"Unsupported DFly target quantization {target_quant!r}")


def verify_rocm_dfly_kv_cache_dtype(cache_dtype: str | None) -> None:
    """Validate KV cache dtype supported by RDNA2 / ROCm DFly sparse MLA."""
    from vllm.platforms.rocm import on_gfx10x

    if on_gfx10x():
        if cache_dtype not in (None, "auto", "float16"):
            raise ValueError(
                "HYV4-Flash DFly on RDNA2 requires an FP16 KV cache, "
                f"got {cache_dtype!r}"
            )
    elif cache_dtype not in (None, "auto", "bfloat16"):
        raise ValueError(
            f"HYV4 DFly on ROCm requires a BF16 KV cache, got {cache_dtype!r}"
        )


class HYV4FlashDFlySpeculatorConfig(DFlySpeculatorConfig):
    """HYV4-Flash configuration and setup for checkpoint-native DFly drafting."""

    speculator_class = "vllm.models.hy_v4_flash.HYV4DFlySpeculator"
    target_model_type = "hy_v4_flash"

    @classmethod
    def target_rope_parameters(cls, target_text_config, draft_config):
        selected = []
        for field in ("target_index_layer", "target_kv_layers"):
            indices = getattr(draft_config, field)
            if field == "target_index_layer" and type(indices) is int:
                indices = [indices] * draft_config.num_hidden_layers
            if (
                not isinstance(indices, list)
                or len(indices) != draft_config.num_hidden_layers
            ):
                raise ValueError(f"DFly {field} needs one target layer per draft layer")
            for index in indices:
                if (
                    type(index) is not int
                    or not 1 <= index < target_text_config.num_hidden_layers
                ):
                    raise ValueError(
                        f"DFly {field} has an invalid target layer: {index}"
                    )
                if target_text_config.layer_types[index] != SPARSE_ATTENTION:
                    raise ValueError(
                        f"DFly target layer {index} must be sparse, not SWA"
                    )
                selected.append(target_text_config.rope_for_layer(index))
        rope = selected[0]
        if any(parameters != rope for parameters in selected[1:]):
            raise ValueError("DFly selected target layers must use identical RoPE")
        return deepcopy(rope)

    @classmethod
    def derive_draft_hf_config(
        cls, hf_config: PreTrainedConfig, *, target_config: PreTrainedConfig
    ) -> PreTrainedConfig:
        """Derive HYV4Flash's text-only DFly draft config from the target checkpoint."""
        if hf_config.model_type.startswith("dummy_"):
            return hf_config
        config = deepcopy(target_config.get_text_config())
        if config.model_type != cls.target_model_type:
            raise ValueError(f"DFly requires a {cls.target_model_type} target model")
        num_layers = getattr(target_config, "dfly_num_hidden_layers", None)
        if type(num_layers) is not int or num_layers < 1:
            raise ValueError("DFly requires a positive dfly_num_hidden_layers")
        config.target_num_hidden_layers = config.num_hidden_layers
        config.target_hidden_size = config.hidden_size
        config.dfly_intermediate_size = getattr(
            target_config, "dfly_intermediate_size", None
        )
        if config.dfly_intermediate_size is not None and (
            type(config.dfly_intermediate_size) is not int
            or config.dfly_intermediate_size < 1
        ):
            raise ValueError("DFly intermediate size must be positive")
        for name, default in (
            ("enable_ihc", False),
            ("mtp_fusion", "slot0"),
            ("target_index_topk", config.index_topk),
            ("context_local_window", None),
            ("enable_hidden_correction", True),
            ("mlp_type", "dense"),
            ("intermediate_size", config.intermediate_size),
            ("attn_post_proj_norm", None),
            ("mask_token_id", None),
            ("target_index_layer", None),
            ("target_kv_layers", None),
            ("hidden_correction_intermediate_size", config.hidden_size),
        ):
            setattr(
                config, name, deepcopy(getattr(target_config, f"dfly_{name}", default))
            )
        if (
            config.attn_post_proj_norm is not None
            and type(config.attn_post_proj_norm) is not bool
        ):
            raise ValueError("DFly attention post-projection norm must be boolean")
        if config.mlp_type != "dense" or config.enable_ihc is not False:
            raise ValueError("DFly requires dense FFNs and dfly_enable_ihc=false")
        if getattr(target_config, "dfly_attn_causal", True) is not True:
            raise ValueError("DFly requires causal MLA attention")
        if config.mtp_fusion != "slot0" or config.enable_hidden_correction is not True:
            raise ValueError("DFly requires slot0 fusion and hidden correction")
        if type(config.mask_token_id) is not int or not (
            0 <= config.mask_token_id < config.vocab_size
        ):
            raise ValueError("DFly dfly_mask_token_id is outside the vocabulary")
        if (
            type(config.target_index_topk) is not int
            or config.target_index_topk <= 0
            or (
                config.context_local_window is not None
                and (
                    type(config.context_local_window) is not int
                    or config.context_local_window < 0
                )
            )
        ):
            raise ValueError("DFly needs positive target top-k and nonnegative window")
        if (
            type(config.hidden_correction_intermediate_size) is not int
            or config.hidden_correction_intermediate_size <= 0
        ):
            raise ValueError(
                "DFly hidden correction intermediate size must be positive"
            )
        config.model_type = "hy_v4_dfly"
        config.architectures = ["HYV4DFlyModel"]
        config.num_hidden_layers = num_layers
        config.n_routed_experts = 0
        config.n_shared_experts = 0
        config.num_experts = 0
        config.num_nextn_predict_layers = 0
        config.n_predict = 0
        config.mlp_layer_types = ["dense"] * num_layers
        config.layer_types = [SPARSE_ATTENTION] * num_layers
        config.indexer_types = ["full"] * num_layers
        config.engram_layer_ids = None
        config.routed_expert_hidden_size = None
        config.rope_parameters = cls.target_rope_parameters(
            target_config.get_text_config(), config
        )
        values = config.to_dict()
        values["model_type"] = config.model_type
        # DFly draft layers in HI2 checkpoints remain unquantized FP16 linears.
        t_qcfg = getattr(target_config, "quantization_config", None) or values.get(
            "quantization_config"
        )
        if isinstance(t_qcfg, dict) and t_qcfg.get("quant_method") == "hi2":
            values.pop("quantization_config", None)
        derived = HYV4Config.from_dict(values)
        if (
            isinstance(t_qcfg, dict)
            and t_qcfg.get("quant_method") == "hi2"
            and hasattr(derived, "quantization_config")
        ):
            derived.quantization_config = None
        return derived

    @classmethod
    def verify_target_parallel_config(cls, spec: "SpeculativeConfig") -> None:
        spec.target_model_config.hf_text_config.verify_parallel_config(
            spec.target_parallel_config
        )
        for field in (
            "pipeline_parallel_size",
            "prefill_context_parallel_size",
            "decode_context_parallel_size",
        ):
            if getattr(spec.target_parallel_config, field) != 1:
                raise ValueError(f"DFly requires {field}=1")

    @classmethod
    def draft_hf_overrides(
        cls, spec: "SpeculativeConfig"
    ) -> Callable[[PreTrainedConfig], PreTrainedConfig]:
        target = spec.target_model_config
        if spec.model != target.model:
            raise ValueError("DFly weights must be in the target checkpoint")
        target_config = deepcopy(target.hf_config)
        return partial(cls.derive_draft_hf_config, target_config=target_config)

    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:
        target = spec.target_model_config
        draft = spec.draft_model_config
        draft.model_weights = target.model_weights
        config = draft.hf_config
        if config.model_type != "hy_v4_dfly":
            raise ValueError("method='dfly' requires a HYV4 DFly checkpoint")
        if target.hf_text_config.model_type != cls.target_model_type:
            raise ValueError(f"DFly requires a {cls.target_model_type} target model")

        expected_dtypes = [target.dtype]
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx10x

            if on_gfx10x() and str(target.dtype) != "torch.float16":
                raise ValueError("DFly on RDNA2 requires an FP16 target dtype")
            if not on_gfx10x() and str(target.dtype) != "torch.bfloat16":
                raise ValueError("DFly requires a BF16 target dtype")
        elif str(target.dtype) != "torch.bfloat16":
            raise ValueError("DFly requires a BF16 target dtype")
        del expected_dtypes

        _validate_dfly_target_quantization(
            target.quantization, target.model_arch_config.quantization_config
        )
        if target.quantization == "hi2":
            if draft.quantization is not None or spec.quantization is not None:
                raise ValueError(
                    "DFly draft layers on HI2 checkpoints must remain unquantized"
                )
        elif target.quantization in ("fp8", "compressed-tensors"):
            if draft.quantization != target.quantization or spec.quantization not in (
                None,
                target.quantization,
            ):
                raise ValueError("DFly must use the checkpoint's quantization")
        elif draft.quantization is not None or spec.quantization is not None:
            raise ValueError("DFly does not support quantized draft weights")

        parallel = spec.target_parallel_config
        cls.verify_target_parallel_config(spec)
        if spec.draft_tensor_parallel_size not in (None, parallel.tensor_parallel_size):
            raise ValueError("DFly draft and target must use the same TP size")
        for size in (
            config.num_attention_heads,
            config.dfly_intermediate_size,
            config.hidden_correction_intermediate_size,
        ):
            if size is not None and size % parallel.tensor_parallel_size:
                raise ValueError(
                    "DFly heads and FFN dimensions must be divisible by TP"
                )
        for field in ("vocab_size", "hidden_size", "kv_lora_rank", "qk_rope_head_dim"):
            if getattr(config, field) != getattr(target.hf_text_config, field):
                raise ValueError(f"DFly and target must have the same {field}")
        if config.target_hidden_size != target.get_hidden_size():
            raise ValueError("DFly target_hidden_size disagrees with the target")
        if config.target_index_topk != target.hf_text_config.index_topk:
            raise ValueError("DFly target_index_topk disagrees with the target")
        if config.rope_parameters != cls.target_rope_parameters(
            target.hf_text_config, config
        ):
            raise ValueError("DFly and target must use identical RoPE parameters")
        layers = target.hf_text_config.num_hidden_layers
        if config.target_num_hidden_layers not in (None, layers):
            raise ValueError("DFly target_num_hidden_layers disagrees with the target")
        indices = config.target_index_layer
        if isinstance(indices, int) and not isinstance(indices, bool):
            indices = [indices] * config.num_hidden_layers
        for name, selected in (
            ("target_index_layer", indices),
            ("target_kv_layers", config.target_kv_layers),
        ):
            if (
                not isinstance(selected, list)
                or len(selected) != config.num_hidden_layers
                or any(type(i) is not int or not 1 <= i < layers for i in selected)
            ):
                raise ValueError(
                    f"DFly {name} needs one valid target layer per draft layer"
                )
        if len(set(config.target_kv_layers)) != config.num_hidden_layers:
            raise ValueError("DFly requires distinct target KV layers")
        config.target_index_layer = indices
        super().adapt_draft_model_config(spec)

    @classmethod
    def verify_platform(cls, spec: "SpeculativeConfig") -> None:
        if not current_platform.is_rocm():
            return
        from vllm.platforms.rocm import on_gfx10x, on_gfx950

        if not (on_gfx10x() or on_gfx950()):
            raise NotImplementedError(
                "HYV4-Flash DFly on ROCm requires gfx10x or gfx950"
            )
        verify_rocm_dfly_kv_cache_dtype(spec.kv_cache_dtype)

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        cls.verify_platform(spec)
        if spec.kv_cache_dtype not in (
            None,
            "auto",
            "float16",
            "bfloat16",
            "fp8_ds_mla",
        ):
            raise ValueError(
                "DFly requires FP16, BF16, or fp8_ds_mla draft MLA KV cache"
            )
        if spec.attention_backend is not None:
            raise ValueError("DFly does not support a draft attention backend override")
        super().apply_options(spec)

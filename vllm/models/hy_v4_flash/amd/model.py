# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HYV4-Flash backbone on RDNA2 (HI2 v4.1 MoE + INT8 UVA Engram + IndexPool + SWA)."""

from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import regex as re
import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.models.hy_v4_flash.configs import HYV4FlashConfig
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from .attention import HYV4FlashAttention, HYV4FlashCaptureScratch
from .hc import HYV4FlashHCHeadLayer, HYV4FlashHCLayer, ihc_boundary, ihc_head, ihc_post
from .model_state import HYV4FlashModelState
from .moe import HYV4FlashFeedForward, HYV4FlashMoE

_HYV4_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_substr={
        ".gate.e_score_correction_bias": ".expert_bias",
        ".router.gate.": ".gate.",
    },
    orig_to_new_suffix={
        ".hc_fn": ".hc_fn.weight",
        ".hc_head_fn": ".hc_head_fn.weight",
    },
)

_HYV4_MLP_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        ".mlp.gate_proj": (".mlp.gate_up_proj", 0),
        ".mlp.up_proj": (".mlp.gate_up_proj", 1),
        ".shared_experts.gate_proj": (".shared_experts.gate_up_proj", 0),
        ".shared_experts.up_proj": (".shared_experts.gate_up_proj", 1),
    }
)

_EXPERT_WEIGHT = re.compile(
    r"(.*)\.experts\.(?:(\d+)\.)?(gate_proj|up_proj|down_proj|gate_up_proj)"
    r"(\.weight(?:_packed|_scale(?:_inv)?)?|_scale(?:_inv)?)?"
)

_HI2_STACKED_EXPERT = re.compile(
    r"^(layers\.\d+\.mlp\.experts)\.(gate_up|down|w13|w2)\.hi2v4_(\w+)$"
)


@dataclass
class IHCCarry:
    residual: torch.Tensor
    prev_x: torch.Tensor
    prev_post: torch.Tensor


def _normalize_config(config: HYV4FlashConfig) -> HYV4FlashConfig:
    config.router_scaling_factor = config.routed_scaling_factor
    config.num_experts = config.n_routed_experts
    config.expert_hidden_dim = config.moe_intermediate_size
    config.num_shared_experts = config.n_shared_experts
    config.route_norm = config.norm_topk_prob
    return config


class HYV4FlashDecoderLayer(nn.Module):
    def __init__(
        self,
        config: HYV4FlashConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
        capture_scratch: HYV4FlashCaptureScratch | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[1])
        self.enable_ihc = config.enable_ihc
        self.self_attn = HYV4FlashAttention(
            vllm_config,
            config,
            self.layer_idx,
            topk_indices_buffer,
            f"{prefix}.self_attn",
            capture_scratch=capture_scratch,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        dense = (config.mlp_layer_types or ())[self.layer_idx] == "dense"
        mlp_cls = HYV4FlashFeedForward if dense else HYV4FlashMoE
        self.mlp = mlp_cls(config, vllm_config.quant_config, f"{prefix}.mlp")
        self.block_type = "feedforward" if dense else "moe"
        self.hc_attn_layer = HYV4FlashHCLayer(
            config, self.layer_idx, prefix=f"{prefix}.hc_attn_layer"
        )
        self.hc_mlp_layer = HYV4FlashHCLayer(
            config, self.layer_idx, prefix=f"{prefix}.hc_mlp_layer"
        )
        self.engram_layer: nn.Module | None = None

    def forward_ihc_fused(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        carry: IHCCarry | None,
    ) -> IHCCarry:
        if carry is None:
            hidden_states = self.hc_attn_layer.prepare_input(hidden_states)
            res_active, attn_in, post_attn = ihc_boundary(
                hidden_states,
                None,
                None,
                self.hc_attn_layer,
                self.input_layernorm,
            )
        else:
            res_active, attn_in, post_attn = ihc_boundary(
                carry.residual,
                carry.prev_x,
                carry.prev_post,
                self.hc_attn_layer,
                self.input_layernorm,
            )
        attn_out = self.self_attn(positions=positions, hidden_states=attn_in)
        res_active, mlp_in, post_mlp = ihc_boundary(
            res_active,
            attn_out,
            post_attn,
            self.hc_mlp_layer,
            self.post_attention_layernorm,
        )
        mlp_out = self.mlp(mlp_in)
        return IHCCarry(residual=res_active, prev_x=mlp_out, prev_post=post_mlp)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.enable_ihc:
            hidden_in = self.input_layernorm(hidden_states)
            attn_out = self.self_attn(positions=positions, hidden_states=hidden_in)
            hidden_states = hidden_states + attn_out
            mlp_in = self.post_attention_layernorm(hidden_states)
            hidden_states = hidden_states + self.mlp(mlp_in)
            return hidden_states, None
        carry = self.forward_ihc_fused(positions, hidden_states, None)
        return ihc_post(carry.prev_x, carry.residual, carry.prev_post), None


class HYV4FlashModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = _normalize_config(vllm_config.model_config.hf_config)
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.device = current_platform.device_type
        self.vocab_size = config.vocab_size
        self.enable_ihc = getattr(config, "enable_ihc", True)
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=self.device,
        )
        max_cg_tokens = max(
            vllm_config.compilation_config.max_cudagraph_capture_size or 0,
            max(
                vllm_config.compilation_config.prefill_cudagraph_capture_token_sizes
                or [0]
            ),
            64,
        )
        tp_size = get_tensor_model_parallel_world_size()
        sparse_local_heads = config.num_attention_heads // tp_size
        swa_heads = config.swa_num_attention_heads or config.num_attention_heads
        swa_local_heads = swa_heads // tp_size
        swa_nope = config.swa_qk_nope_head_dim or config.qk_nope_head_dim
        swa_rope = config.swa_qk_rope_head_dim or config.qk_rope_head_dim
        swa_v = config.swa_v_head_dim or config.v_head_dim
        max_q_elems = max(
            sparse_local_heads * (config.qk_nope_head_dim + config.qk_rope_head_dim),
            swa_local_heads * (swa_nope + swa_rope),
        )
        max_out_elems = max(
            sparse_local_heads * config.v_head_dim,
            swa_local_heads * swa_v,
        )
        self._capture_scratch = HYV4FlashCaptureScratch(
            max_tokens=max_cg_tokens,
            hidden_size=config.hidden_size,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            qk_rope_head_dim=config.qk_rope_head_dim,
            max_q_elems=max_q_elems,
            max_out_elems=max_out_elems,
            dtype=vllm_config.model_config.dtype,
            device=self.device,
        )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: HYV4FlashDecoderLayer(
                config=config,
                vllm_config=vllm_config,
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
                capture_scratch=self._capture_scratch,
            ),
            prefix=f"{prefix}.layers",
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        if self.enable_ihc:
            self.hc_head = HYV4FlashHCHeadLayer(
                config,
                hidden_size=config.hidden_size,
                hc_mult=config.hc_mult,
                hc_eps=config.hc_eps,
                prefix=f"{prefix}.hc_head",
            )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"],
            config.hc_mult * config.hidden_size
            if self.enable_ihc
            else config.hidden_size,
        )
        self.loaded_parts: dict[str, set[Any]] = {}
        self._hi2_loaded_experts: set[str] = set()
        self.engram_hash = None
        self._engram_hash_scratch: torch.Tensor | None = None
        if self.config.engram_layer_ids:
            from .engram import FlashEngram, FlashNgramHashState

            self.engram_hash = FlashNgramHashState(
                self.config, dummy=vllm_config.load_config.load_format == "dummy"
            )
            self._engram_hash_scratch = torch.empty(
                (
                    len(self.config.engram_layer_ids),
                    max_cg_tokens,
                    self.engram_hash.offsets.shape[1],
                ),
                dtype=torch.int32,
                device=self.device,
            )
            for layer_id in self.config.engram_layer_ids:
                self.layers[layer_id - 1].engram_layer = FlashEngram(
                    vllm_config,
                    self.engram_hash.layout,
                    layer_id,
                    f"{prefix}.layers.{layer_id - 1}.engram_layer",
                )
        self.token_lookback_depth = (
            self.config.engram_max_ngram_size - 1 if self.engram_hash is not None else 0
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        if not hasattr(self, "_cached_expert_params_mapping"):
            self._cached_expert_params_mapping = fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=self.config.num_experts,
                num_redundant_experts=0,
            )
        return self._cached_expert_params_mapping

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del intermediate_tensors
        hidden = (
            inputs_embeds
            if inputs_embeds is not None
            else self.embed_input_ids(input_ids)
        )
        if not self.enable_ihc:
            for layer in self.layers:
                hidden, _ = layer(positions, hidden, None)
            return self.norm(hidden)

        hashes: torch.Tensor | None = None
        hash_indices: dict[int, int] = {}
        engram_ids = self.config.engram_layer_ids or ()
        if self.engram_hash is not None:
            if input_ids is None:
                raise ValueError("Flash Engram requires original input token IDs")
            if (
                self._engram_hash_scratch is not None
                and BreakableCUDAGraphCapture.is_active()
                and input_ids.numel() <= self._engram_hash_scratch.shape[1]
            ):
                hashes = self._engram_hash_scratch[:, : input_ids.numel(), :]
            else:
                hashes = input_ids.new_empty(
                    (
                        len(engram_ids),
                        input_ids.numel(),
                        self.engram_hash.offsets.shape[1],
                    ),
                    dtype=torch.int32,
                )
            self.engram_hash.prepare_hashes_with_output(
                input_ids,
                lookback_token_ids,
                self.layers[0].self_attn.mla_attn.layer_name,
                hashes,
            )
            hash_indices = {
                layer_id - 1: idx for idx, layer_id in enumerate(engram_ids)
            }

        carry: IHCCarry | None = None
        for index, layer in enumerate(self.layers):
            if index in hash_indices:
                assert hashes is not None
                if carry is not None:
                    hidden = ihc_post(carry.prev_x, carry.residual, carry.prev_post)
                    carry = None
                hidden = layer.hc_attn_layer.prepare_input(hidden)
                hidden = layer.engram_layer(hidden, hashes[hash_indices[index]])
            carry = layer.forward_ihc_fused(positions, hidden, carry)
        if carry is not None:
            hidden = ihc_post(carry.prev_x, carry.residual, carry.prev_post)
        return self.norm(ihc_head(self.hc_head, hidden))

    def _record_part(self, name: str, part: Any) -> None:
        parts = self.loaded_parts.setdefault(name, set())
        if part in parts or (None in parts) or (part is None and parts):
            raise ValueError(f"Duplicate Flash checkpoint weight or shard: {name}")
        parts.add(part)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        parameters = dict(self.named_parameters())
        expert_mapping = {
            weight_name: (param_name, expert_id, shard)
            for param_name, weight_name, expert_id, shard in self.get_expert_mapping()
        }
        loaded: set[str] = set()
        for name, value in _HYV4_WEIGHTS_MAPPER.apply(weights):
            hi2 = _HI2_STACKED_EXPERT.fullmatch(name)
            if hi2 is not None:
                experts_path, group, field = hi2.groups()
                routed = self.get_submodule(experts_path).routed_experts
                routed.quant_method.absorb_stack(routed, value, group, field)
                w13_key = f"{experts_path}.routed_experts.w13_weight"
                w2_key = f"{experts_path}.routed_experts.w2_weight"
                if group in ("gate_up", "w13"):
                    loaded.add(w13_key)
                    self._hi2_loaded_experts.add(w13_key)
                else:
                    loaded.add(w2_key)
                    self._hi2_loaded_experts.add(w2_key)
                continue

            engram = re.fullmatch(r"layers\.(\d+)\.engram_layer\.(.+)", name)
            if engram is not None:
                assert self.engram_hash is not None
                layer, leaf = engram.groups()
                if int(layer) + 1 not in (self.config.engram_layer_ids or ()):
                    raise ValueError(f"Undeclared Engram checkpoint weight: {name}")
                if leaf == "lookup_table":
                    self._record_part(name, None)
                    self.engram_hash.load_lookup(value)
                    continue
                module = self.layers[int(layer)].engram_layer
                for local_name in module.load_weights([(leaf, value)]):
                    target = f"layers.{layer}.engram_layer.{local_name}"
                    self._record_part(target, None)
                    loaded.add(target)
                continue

            expert = _EXPERT_WEIGHT.fullmatch(name)
            if expert:
                prefix, expert_id, projection, suffix = expert.groups()
                projections = (
                    ("gate_proj", "up_proj")
                    if projection == "gate_up_proj"
                    else (projection,)
                )
                suffix = (suffix or "").removeprefix(".weight")
                if expert_id is None:
                    if value.ndim != 3 or value.shape[0] != self.config.num_experts:
                        raise ValueError(
                            f"Invalid packed expert shape for {name}: {value.shape}"
                        )
                    expert_ids = list(range(self.config.num_experts))
                else:
                    expert_ids = [int(expert_id)]
                for index in expert_ids:
                    if not 0 <= index < self.config.num_experts:
                        raise ValueError(f"Expert index out of range: {name}")
                    tensor = value[index] if expert_id is None else value
                    pieces = tensor.chunk(len(projections), dim=-2)
                    for projection_item, piece in zip(projections, pieces):
                        param_name, mapped_expert, shard = expert_mapping[
                            f"experts.{index}.{projection_item}."
                        ]
                        target = f"{prefix}.{param_name}weight{suffix}"
                        if target not in parameters:
                            raise ValueError(f"Unknown Flash expert weight: {name}")
                        parameter = parameters[target]
                        success = parameter.weight_loader(
                            parameter,
                            piece,
                            target,
                            shard_id=shard,
                            expert_id=mapped_expert,
                            return_success=True,
                        )
                        if success:
                            self._record_part(target, (mapped_expert, shard))
                            loaded.add(target)
                continue

            if name not in parameters:
                raise ValueError(f"Unknown Flash checkpoint weight: {name}")
            parameter = parameters[name]
            weight_shard = getattr(value, "shard_id", None)
            self._record_part(name, weight_shard)
            loader: Any = getattr(parameter, "weight_loader", default_weight_loader)
            if weight_shard is None:
                loader(parameter, value)
            else:
                loader(parameter, value, weight_shard)
            loaded.add(name)
        return loaded

    def verify_loaded_parts(self) -> None:
        for layer_id in self.config.engram_layer_ids or ():
            prefix = f"layers.{layer_id - 1}.engram_layer."
            required = {
                prefix + "lookup_table",
                prefix + "multi_head_embedding.embedding.weight",
            }
            embedding = self.layers[layer_id - 1].engram_layer.multi_head_embedding
            if embedding.has_scale:
                required.add(prefix + "multi_head_embedding.embedding.weight_scale_inv")
            missing = required - self.loaded_parts.keys()
            if missing:
                raise ValueError(
                    f"Missing Engram checkpoint weights: {sorted(missing)}"
                )
        for name, parts in self.loaded_parts.items():
            if None in parts:
                continue
            module_name, _, leaf = name.rpartition(".")
            module = self.get_submodule(module_name)
            expected: set[Any]
            if leaf.startswith(("w13_weight", "w2_weight")):
                expert_map = module.expert_map_manager.expert_map
                local_ids = (
                    range(self.config.num_experts)
                    if expert_map is None
                    else (expert_map >= 0).nonzero().flatten().tolist()
                )
                shards = ("w1", "w3") if leaf.startswith("w13_") else ("w2",)
                expected = {(i, s) for i in local_ids for s in shards}
            else:
                expected = set(range(len(module.output_sizes)))
            if parts != expected:
                raise ValueError(f"Incomplete Flash checkpoint shards: {name}")


class HYV4FlashForCausalLM(nn.Module, SupportsPP):
    supports_lora = False
    supports_pp = False  # type: ignore[assignment]
    requires_raw_input_tokens = True
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    hf_to_vllm_mapper = _HYV4_MLP_MAPPER | WeightsMapper(
        orig_to_new_substr={".compressed_indexer.": ".indexer."},
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        if quant_config is not None:
            quant_config.packed_modules_mapping = self.packed_modules_mapping

        self.model = HYV4FlashModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.token_lookback_depth = self.model.token_lookback_depth
        self._weight_loading_depth = 0
        self._seen_weights: set[str] = set()
        self._loaded_weights: set[str] = set()
        self._load_config = vllm_config.load_config

    @staticmethod
    def get_model_state_cls():
        return HYV4FlashModelState

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        if getattr(self.config, "soft_logits_capping", False):
            soft_cap = self.config.soft_logits_capping_logits
            logits = soft_cap * torch.nn.functional.tanh(logits / soft_cap)
        return logits

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()

    @contextmanager
    def weight_loading_session(self):
        outermost = self._weight_loading_depth == 0
        if outermost:
            self.model.loaded_parts.clear()
            self.model._hi2_loaded_experts.clear()
            self._seen_weights.clear()
            self._loaded_weights.clear()
        self._weight_loading_depth += 1
        try:
            yield
            if outermost:
                required = {
                    name
                    for name, _ in self.named_parameters()
                    if name.endswith((".weight", ".w13_weight", ".w2_weight"))
                }
                missing = required - self._loaded_weights
                if missing:
                    raise ValueError(
                        f"Missing Flash checkpoint weights: {sorted(missing)}"
                    )
                DefaultModelLoader(self._load_config).track_weights_loading(
                    self, self._loaded_weights.copy(), quantized=True
                )
                self.model.verify_loaded_parts()
        finally:
            self._weight_loading_depth -= 1
            if outermost:
                self._seen_weights.clear()
                self._loaded_weights.clear()

    def _target_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        for name, value in weights:
            if name in self._seen_weights:
                raise ValueError(f"Duplicate Flash checkpoint weight: {name}")
            self._seen_weights.add(name)
            engram = re.fullmatch(
                r"model\.layers\.(\d+)\.(engram|engram_layer)\.(.+)", name
            )
            if engram is not None:
                layer_number, prefix, leaf = engram.groups()
                layer_id = int(layer_number) + (prefix == "engram_layer")
                if layer_id not in (self.config.engram_layer_ids or ()):
                    raise ValueError(f"Undeclared Engram checkpoint weight: {name}")
                name = f"model.layers.{layer_id - 1}.engram_layer.{leaf}"
            skip = False
            if name.startswith("model.layers."):
                layer = name.removeprefix("model.layers.").split(".", 1)[0]
                first = self.config.num_hidden_layers
                if layer.isdigit() and first <= int(layer) < (
                    first + self.config.num_nextn_predict_layers
                ):
                    continue
            for aux_prefix, count in (
                ("model.mtp_layers.", self.config.num_nextn_predict_layers),
                (
                    "model.dfly_layers.",
                    getattr(self.config, "dfly_num_hidden_layers", 0),
                ),
            ):
                if name.startswith(aux_prefix):
                    local = name[len(aux_prefix) :]
                    layer = local.removeprefix("layers.").split(".", 1)[0]
                    declared = count > 0 and layer.isdigit() and 0 <= int(layer) < count
                    if aux_prefix == "model.dfly_layers." and count > 0:
                        declared |= local.startswith(
                            (
                                "mtp_fusion.",
                                "hidden_correction.",
                                "final_norm.",
                                "norm.",
                                "embed_tokens.",
                                "confidence_head.",
                            )
                        )
                    if not declared:
                        raise ValueError(f"Undeclared auxiliary Flash weight: {name}")
                    skip = True
                    break
            if not skip:
                yield name, value

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        with self.weight_loading_session():
            loaded = AutoWeightsLoader(self).load_weights(
                self._target_weights(weights), mapper=self.hf_to_vllm_mapper
            )
            self._loaded_weights.update(loaded)
            return loaded

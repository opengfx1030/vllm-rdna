# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA2 Wave32 DFly draft model for HYV4-Flash (zero Triton)."""

from collections.abc import Iterable, Iterator
from copy import deepcopy
from itertools import chain
from typing import Any

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    maybe_prefix,
)
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
from vllm.models.hy_v4.nvidia.moe import HYV4FeedForward
from vllm.models.hy_v4_flash.dfly_config import (
    HYV4FlashDFlySpeculatorConfig,
    verify_rocm_dfly_kv_cache_dtype,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.hy_v4 import HYV4Config
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import set_default_torch_dtype

from .mla_backend import RDNA2FlashSparseBackend


class HYV4DFlyFusion(nn.Module):
    def __init__(
        self,
        config: HYV4Config,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        d = config.hidden_size
        self.enorm = RMSNorm(d, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(d, eps=config.rms_norm_eps)
        self.eh_proj = ReplicatedLinear(
            2 * d, d, bias=False, prefix=f"{prefix}.eh_proj", quant_config=quant_config
        )
        self.gate = nn.Parameter(torch.empty(d), requires_grad=False)

    def forward(
        self, anchors: torch.Tensor, target_hidden: torch.Tensor
    ) -> torch.Tensor:
        fused, _ = self.eh_proj(
            torch.cat((self.enorm(anchors), self.hnorm(target_hidden)), -1)
        )
        return anchors + self.gate * fused


class HYV4DFlyHiddenCorrection(nn.Module):
    def __init__(
        self,
        config: HYV4Config,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        d = config.hidden_size
        intermediate = config.hidden_correction_intermediate_size
        self.hidden_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.embed_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            2 * d,
            [intermediate, intermediate],
            bias=False,
            prefix=f"{prefix}.gate_up_proj",
            quant_config=quant_config,
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate,
            d,
            bias=False,
            prefix=f"{prefix}.down_proj",
            quant_config=quant_config,
        )

    def forward(
        self, hidden: torch.Tensor, previous_embed: torch.Tensor
    ) -> torch.Tensor:
        combined = torch.cat(
            (self.hidden_norm(hidden), self.embed_norm(previous_embed)), -1
        )
        gate_up, _ = self.gate_up_proj(combined)
        delta, _ = self.down_proj(self.act(gate_up))
        return hidden + delta


class HYV4DFlyFeedForward(HYV4FeedForward):
    """Keep module identity while waiting for the streamed FFN width."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ):
        nn.Module.__init__(self)
        self._kwargs: dict[str, Any] = dict(
            hidden_size=hidden_size,
            hidden_act=hidden_act,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=prefix,
        )
        self.register_buffer("_placement", torch.empty(0), persistent=False)

    def materialize(self, intermediate_size: int) -> None:
        with (
            torch.device(self._placement.device),
            set_default_torch_dtype(self._placement.dtype),
        ):
            mlp = HYV4FeedForward(intermediate_size=intermediate_size, **self._kwargs)
        self.gate_up_proj = mlp.gate_up_proj
        self.down_proj = mlp.down_proj
        self.act_fn = mlp.act_fn


class HYV4FlashDFlyAttention(nn.Module):
    """Sparse MLA draft attention running on `RDNA2FlashSparseBackend`."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: HYV4Config,
        layer_idx: int,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.prefix = prefix
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.num_heads = config.num_attention_heads
        self.num_local_heads = self.num_heads // get_tensor_model_parallel_world_size()
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.scaling = self.qk_head_dim**-0.5
        self.gated_mla = config.gated_mla
        self.learnable_sink = config.learnable_sink

        if self.kv_lora_rank != 512 or self.qk_rope_head_dim != 64:
            raise ValueError("DFly sparse MLA requires latent512 + rotary64 KV")
        if not self.learnable_sink or not self.gated_mla:
            raise ValueError("DFly sparse MLA requires learnable sinks and gated MLA")

        self.q_a_proj = ReplicatedLinear(
            config.hidden_size,
            self.q_lora_rank,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_a_proj",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_a_proj_with_mqa",
        )
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, config.rms_norm_eps)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.linear_gate = ColumnParallelLinear(
            config.hidden_size,
            self.num_heads * self.v_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.linear_gate",
        )
        has_post_proj_norm = bool(
            config.sandwich_norm
            and not getattr(config, "dsa_skip_attn_post_norm", False)
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=not has_post_proj_norm,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            self.qk_rope_head_dim,
            max_position=vllm_config.model_config.max_model_len,
            rope_parameters=self.config.rope_parameters,
            is_neox_style=False,
        )
        self.learnable_sink_param = make_attention_sink(
            self.num_local_heads, torch.float32
        )
        attn_cfg = vllm_config.attention_config
        if not attn_cfg.sparse_mla_force_mqa:
            attn_cfg.sparse_mla_force_mqa = True
        # No indexer: HYV4DFlyTargetReuse populates `topk_indices_buffer` externally.
        self.mla_attn = MLAAttention(
            num_heads=self.num_local_heads,
            scale=self.scaling,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            cache_config=vllm_config.cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            kv_b_proj=self.kv_b_proj,
            use_sparse=True,
            indexer=None,
            topk_indices_buffer=topk_indices_buffer,
            attn_backend=RDNA2FlashSparseBackend,
            sliding_window=None,
            sinks=self.learnable_sink_param,
        )
        self.post_proj_norm = (
            RMSNorm(config.hidden_size, config.rms_norm_eps)
            if has_post_proj_norm
            else None
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        q_c = self.q_a_layernorm(self.q_a_proj(hidden_states)[0])
        kv = self.kv_a_proj_with_mqa(hidden_states)[0]
        q = self.q_b_proj(q_c)[0].view(-1, self.num_local_heads, self.qk_head_dim)
        kv_c, k_pe = kv.split((self.kv_lora_rank, self.qk_rope_head_dim), -1)
        kv_c = self.kv_a_layernorm(kv_c)
        q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(
            positions, q[..., self.qk_nope_head_dim :], k_pe.unsqueeze(1)
        )
        out = torch.empty(
            (hidden_states.shape[0], self.num_local_heads * self.v_head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        out.copy_(self.mla_attn(q, kv_c, k_pe, output_shape=out.shape))
        gate = self.linear_gate(hidden_states)[0]
        out = ops.sigmoid_gate_mul_rdna2(out, gate)
        out = self.o_proj(out)[0]
        if self.post_proj_norm is None:
            return out
        normed = fused_allreduce_rms_norm(out, None, self.post_proj_norm)
        return normed[0] if isinstance(normed, tuple) else normed


class HYV4FlashDFlyDecoderLayer(nn.Module):
    def __init__(
        self,
        config: HYV4Config,
        vllm_config: VllmConfig,
        layer_idx: int,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.self_attn = HYV4FlashDFlyAttention(
            vllm_config=vllm_config,
            config=config,
            layer_idx=layer_idx,
            topk_indices_buffer=topk_indices_buffer,
            prefix=f"{prefix}.self_attn",
            quant_config=quant_config,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = HYV4DFlyFeedForward(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            hidden_states = hidden_states + residual
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states = hidden_states + residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class HYV4DFlyModel(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str):
        super().__init__()
        spec = vllm_config.speculative_config
        assert spec is not None
        config = deepcopy(spec.draft_model_config.hf_config)
        if config.model_type != "hy_v4_dfly":
            raise ValueError("Expected a derived hy_v4_dfly configuration")
        self.config = config
        self._vllm_config = vllm_config
        self.ffn_width: int | None = None
        self.declared_ffn_width = getattr(config, "dfly_intermediate_size", None)
        self.declared_post_proj_norm = config.attn_post_proj_norm
        dummy = vllm_config.load_config.load_format == "dummy"
        config.attn_post_proj_norm = (
            config.attn_post_proj_norm is True
            if dummy
            else config.attn_post_proj_norm is not False
        )
        quant_config = vllm_config.quant_config
        self.quant_config = quant_config
        self.query_width = spec.num_speculative_tokens + 1
        config.index_topk = round_up(
            config.target_index_topk
            + (config.context_local_window or 0)
            + self.query_width,
            128,
        )
        config.dfly_external_topk = True
        self.embed_tokens: VocabParallelEmbedding | None = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
        )
        max_rows = min(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.scheduler_config.max_num_seqs * self.query_width,
        )
        self.register_buffer(
            "topk_indices",
            torch.full(
                (config.num_hidden_layers, max_rows, config.index_topk),
                -1,
                dtype=torch.int32,
            ),
            persistent=False,
        )
        self.layers = nn.ModuleList(
            [
                HYV4FlashDFlyDecoderLayer(
                    config,
                    vllm_config,
                    layer_idx=i,
                    topk_indices_buffer=self.topk_indices[i],
                    prefix=f"{prefix}.layers.{i}",
                    quant_config=quant_config,
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mtp_fusion = HYV4DFlyFusion(
            config, f"{prefix}.mtp_fusion", quant_config=quant_config
        )
        self.hidden_correction = HYV4DFlyHiddenCorrection(
            config, f"{prefix}.hidden_correction", quant_config=quant_config
        )
        if dummy or self.declared_ffn_width is not None:
            self.materialize_ffn(config.intermediate_size)

    def materialize_ffn(self, width: int) -> None:
        if width < 1 or width % get_tensor_model_parallel_world_size():
            raise ValueError("DFly FFN width must be positive and divisible by TP")
        if self.declared_ffn_width not in (None, width):
            raise ValueError("dfly_intermediate_size disagrees with checkpoint")
        if self.ffn_width is not None:
            if self.ffn_width != width:
                raise ValueError("Inconsistent DFly FFN widths in checkpoint")
            return
        with set_current_vllm_config(self._vllm_config):
            for layer in self.layers:
                layer.mlp.materialize(width)
        self.ffn_width = width
        self.config.intermediate_size = width

    def resolve_post_proj_norm(self, seen: set[str]) -> set[str]:
        names = {
            f"layers.{i}.self_attn.post_proj_norm.weight"
            for i in range(len(self.layers))
        }
        loaded = names & seen
        if loaded and loaded != names:
            raise ValueError("Inconsistent DFly attention post-projection norms")
        if not loaded and self.declared_post_proj_norm is not True:
            for layer in self.layers:
                layer.self_attn.post_proj_norm = None
            self.config.attn_post_proj_norm = False
            return names
        self.config.attn_post_proj_norm = True
        return set()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            assert self.embed_tokens is not None, "DFly embedding is not bound"
            inputs_embeds = self.embed_tokens(input_ids)
        hidden = inputs_embeds
        residual = None
        for layer in self.layers:
            hidden, residual = layer(positions, hidden, residual)
        return self.norm(hidden + residual)


class HYV4DFlyForCausalLM(nn.Module):
    speculator_config_class = HYV4FlashDFlySpeculatorConfig
    checkpoint_prefix = "model.dfly_layers."
    fall_back_to_pt_during_load = False
    allow_patterns_overrides = ["*.safetensors"]
    has_own_lm_head = False
    draft_id_to_target_id = None
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    _weight_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".gate_proj.": (".gate_up_proj.", 0),
            ".up_proj.": (".gate_up_proj.", 1),
        }
    )
    _ignored_prefixes = ("confidence_head.",)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        if not current_platform.is_rocm():
            raise NotImplementedError(
                "HYV4-Flash DFly AMD implementation requires ROCm"
            )
        verify_rocm_dfly_kv_cache_dtype(vllm_config.cache_config.cache_dtype)
        self.weight_dtype = vllm_config.model_config.dtype
        self.model = HYV4DFlyModel(vllm_config, maybe_prefix(prefix, "model"))
        self.config = self.model.config
        self.has_own_embed_tokens = False
        self.lm_head: ParallelLMHead | None = None
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.logits_processor.use_all_gather = True

    @classmethod
    def is_unused_checkpoint_weight(cls, name: str) -> bool:
        return not name.startswith(cls.checkpoint_prefix) or name.removeprefix(
            cls.checkpoint_prefix
        ).startswith(cls._ignored_prefixes)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.model.embed_tokens is not None, "DFly embedding is not bound"
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def apply_hidden_correction(
        self, hidden: torch.Tensor, previous_ids: torch.Tensor
    ) -> torch.Tensor:
        return self.model.hidden_correction(hidden, self.embed_input_ids(previous_ids))

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            raise RuntimeError(
                "DFly requires the target LM head before computing logits"
            )
        return self.logits_processor(self.lm_head, hidden_states)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.mla_attn.layer_name for layer in self.model.layers]

    def _required_weights(self) -> dict[str, torch.dtype]:
        required: dict[str, torch.dtype] = {}
        for name, param in self.model.named_parameters():
            if ".mla_attn." in name and name.rsplit(".", 1)[-1] in (
                "q_scale",
                "k_scale",
                "v_scale",
                "q_zero_point",
                "k_zero_point",
                "v_zero_point",
            ):
                continue
            dtype = (
                param.dtype
                if param.dtype == torch.float8_e4m3fn
                or name.endswith((".weight_scale", ".weight_scale_inv"))
                else self.weight_dtype
            )
            if ".gate_up_proj." in name:
                required.update(
                    (name.replace(".gate_up_proj.", part), dtype)
                    for part in (".gate_proj.", ".up_proj.")
                )
            else:
                required[name] = dtype
        return required

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        required = self._required_weights()
        seen: set[str] = set()
        pending: list[tuple[str, torch.Tensor]] = []

        def checked_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for name, weight in weights:
                if not name.startswith(self.checkpoint_prefix):
                    continue
                name = name.removeprefix(self.checkpoint_prefix)
                if name.startswith(self._ignored_prefixes):
                    continue
                if name.split(".", 1)[0].isdigit():
                    name = f"layers.{name}"
                elif name.startswith("final_norm."):
                    name = name.replace("final_norm.", "norm.", 1)
                if name in seen:
                    raise ValueError(f"Duplicate DFly weight {name!r}")
                seen.add(name)
                layer, is_mlp, leaf = name.partition(".mlp.")
                if is_mlp:
                    index = layer.removeprefix("layers.")
                    if not index.isdigit() or not 0 <= int(index) < len(
                        self.model.layers
                    ):
                        raise ValueError(f"Unexpected DFly weight {name!r}")
                    if leaf in (
                        "gate_proj.weight",
                        "up_proj.weight",
                        "down_proj.weight",
                    ):
                        if weight.ndim != 2 or min(weight.shape) < 1:
                            raise ValueError(f"Invalid DFly FFN weight shape: {name}")
                        down = leaf == "down_proj.weight"
                        if weight.shape[0 if down else 1] != self.config.hidden_size:
                            raise ValueError(f"Invalid DFly FFN hidden size: {name}")
                        self.model.materialize_ffn(weight.shape[1 if down else 0])
                        required.update(self._required_weights())
                    elif self.model.ffn_width is None:
                        pending.append((name, weight))
                        continue
                ready = ((name, weight),)
                entries = (
                    chain(pending, ready) if self.model.ffn_width is not None else ready
                )
                for wname, wtensor in entries:
                    if wname not in required:
                        raise ValueError(
                            f"Unexpected DFly weight {wname!r}, "
                            f"shape={tuple(wtensor.shape)}"
                        )
                    allowed_sink = wname.endswith(".learnable_sink_param") and (
                        wtensor.dtype in (required[wname], torch.float32)
                    )
                    if (
                        wname.endswith(".weight_scale_inv")
                        and required[wname] == torch.float32
                        and wtensor.dtype in (torch.bfloat16, torch.float16)
                    ):
                        wtensor = wtensor.float()
                    if not allowed_sink and wtensor.dtype != required[wname]:
                        raise ValueError(
                            f"DFly weight {wname} requires {required[wname]}, "
                            f"got {wtensor.dtype}"
                        )
                    yield f"model.{wname}", wtensor
                if self.model.ffn_width is not None:
                    pending.clear()
            if self.model.ffn_width is None:
                raise ValueError("Missing required DFly FFN weights")
            optional = self.model.resolve_post_proj_norm(seen)
            missing = required.keys() - seen - {"embed_tokens.weight"} - optional
            if missing:
                raise ValueError(f"Missing required DFly weights: {sorted(missing)}")

        loaded = AutoWeightsLoader(self).load_weights(
            checked_weights(), mapper=self._weight_mapper
        )
        self.has_own_embed_tokens = "embed_tokens.weight" in seen
        if not self.has_own_embed_tokens:
            self.model.embed_tokens = None
        return loaded

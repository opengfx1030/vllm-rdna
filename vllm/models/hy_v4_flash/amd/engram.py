# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA2 Wave32 Flash Engram with pinned-host UVA lookup & INT8/FP8 dequant."""

from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.platform_utils import is_uva_available
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

logger = init_logger(__name__)
DEAD_ID = -1


class FlashEngramLayout:
    def __init__(self, config):
        self.layer_ids = tuple(config.engram_layer_ids or ())
        self.max_ngram_size = config.engram_max_ngram_size
        self.n_heads = config.engram_n_head_per_ngram
        self.head_dim = config.engram_n_embed_per_ngram // self.n_heads
        self.pad_token_id = config.engram_pad_id
        self.vocab_size = config.vocab_size
        self.seed = config.engram_seed
        self.lookup_table = None
        self.compressed_vocab_size = 0
        self.token_map: list[int] = []
        self.multipliers: np.ndarray | None = None
        if not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("engram_pad_id is outside the vocabulary")
        groups = config.engram_layer_head_vocab_sizes
        self.primes = tuple(
            groups.get(str(layer), groups.get(layer)) for layer in self.layer_ids
        )
        flat = [[p for order in group for p in order] for group in self.primes]
        self.offsets = np.array(
            [np.cumsum([0, *sizes[:-1]]) for sizes in flat], dtype=np.int64
        )
        if any(sum(sizes) > np.iinfo(np.int32).max for sizes in flat):
            raise ValueError("Engram flattened bucket offsets must fit int32")

    def load_lookup(self, value):
        if (
            value.dtype not in (torch.int32, torch.int64)
            or value.ndim != 1
            or not 0 < value.numel() <= self.vocab_size
        ):
            raise ValueError("Invalid frozen Engram token map")
        lookup = value.detach().cpu().numpy()
        if np.any(lookup < 0) or np.any(lookup > np.iinfo(np.int32).max):
            raise ValueError("Invalid frozen Engram token map")
        if self.lookup_table is not None:
            if not np.array_equal(self.lookup_table, lookup):
                raise ValueError("Engram layers must share the same token map")
            return False
        self.compressed_vocab_size = int(lookup.max()) + 1
        self.lookup_table = lookup.copy()
        self.token_map = lookup.tolist()
        self.token_map.extend(range(len(self.token_map), self.vocab_size))
        bound = max(1, (np.iinfo(np.int64).max // self.compressed_vocab_size) // 2)
        self.multipliers = np.stack(
            [
                np.random.default_rng(self.seed + 10007 * layer).integers(
                    0, bound, size=self.max_ngram_size, dtype=np.int64
                )
                * 2
                + 1
                for layer in self.layer_ids
            ]
        )
        return True


def head_range(sizes, tp, rank):
    if not 1 <= tp <= len(sizes) or not 0 <= rank < tp:
        raise ValueError("Engram requires at least one complete hash head per TP rank")
    prefix = np.cumsum([0, *sizes]).tolist()
    boundaries = [0]
    for r in range(1, tp):
        target = prefix[-1] * r / tp
        candidates = range(boundaries[-1] + 1, len(sizes) - (tp - r) + 1)
        boundaries.append(min(candidates, key=lambda i: abs(prefix[i] - target)))
    boundaries.append(len(sizes))
    return boundaries[rank], boundaries[rank + 1]


class FlashNgramHashState(nn.Module):
    def __init__(self, config, *, dummy=False):
        super().__init__()
        self.layout = FlashEngramLayout(config)
        self.lookback_depth = self.layout.max_ngram_size - 1
        self.pad_id = 0
        self.visual_token_ids: tuple[int, ...] = ()
        self._visual_ids_cache: dict[torch.device, torch.Tensor] = {}
        self.register_buffer(
            "token_map",
            torch.zeros(config.vocab_size, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "multipliers",
            torch.zeros(
                len(self.layout.layer_ids),
                self.layout.max_ngram_size,
                dtype=torch.int64,
            ),
            persistent=False,
        )
        self.register_buffer(
            "primes",
            torch.tensor(self.layout.primes, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "offsets",
            torch.tensor(self.layout.offsets, dtype=torch.int64),
            persistent=False,
        )
        if dummy:
            self.load_lookup(torch.arange(config.vocab_size, device="cpu"))

    def load_lookup(self, value):
        if self.layout.load_lookup(value):
            self.token_map.copy_(
                torch.as_tensor(
                    self.layout.token_map,
                    dtype=torch.int32,
                    device=self.token_map.device,
                )
            )
            self.multipliers.copy_(
                torch.as_tensor(self.layout.multipliers, device=self.multipliers.device)
            )
            self.pad_id = self.layout.token_map[self.layout.pad_token_id]

    def _visual_ids_tensor(self, device: torch.device) -> torch.Tensor:
        t = self._visual_ids_cache.get(device)
        if t is None or t.numel() != len(self.visual_token_ids):
            t = torch.tensor(self.visual_token_ids, dtype=torch.int64, device=device)
            self._visual_ids_cache[device] = t
        return t

    @eager_break_during_capture
    def prepare_hashes_with_output(self, input_ids, lookback, layer_name, output):
        metadata = get_forward_context().attn_metadata
        meta = metadata[layer_name] if isinstance(metadata, dict) else None
        output.copy_(self.prepare_hashes(input_ids, lookback, meta))

    def prepare_hashes(self, input_ids, lookback, metadata):
        tokens = input_ids.numel()
        if (
            metadata is None
            or tokens == 0
            or metadata.num_actual_tokens == 0
            or metadata.seq_lens.numel() == 0
        ):
            return input_ids.new_full(
                (len(self.layout.layer_ids), tokens, self.offsets.shape[1]),
                -1,
                dtype=torch.int32,
            )
        if self.layout.lookup_table is None:
            raise ValueError("Missing checkpoint Engram token map")
        if lookback is None or lookback.shape[1] != self.lookback_depth:
            raise ValueError("Flash Engram requires V2 lookback_token_ids")
        return ops.engram_hash_ids_rdna2(
            input_ids,
            self.token_map,
            metadata.query_start_loc,
            metadata.seq_lens,
            lookback,
            self.multipliers,
            self.primes.flatten(1).contiguous(),
            self.offsets,
            self._visual_ids_tensor(input_ids.device),
            int(metadata.num_actual_tokens),
            int(self.pad_id),
            int(self.layout.pad_token_id),
            DEAD_ID,
        )


class FlashEmbedding(nn.Module):
    def __init__(self, sizes, dim, dtype, cpu_offload):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.head_start, self.head_end = head_range(
            sizes, self.tp_size, get_tensor_model_parallel_rank()
        )
        self.vocab_start = sum(sizes[: self.head_start])
        self.vocab_end = sum(sizes[: self.head_end])
        self.num_embeddings = sum(sizes)
        self.n_hash_cols = len(sizes)
        self.dim = dim
        self.cpu_offload = cpu_offload
        if cpu_offload and not is_uva_available():
            raise RuntimeError("Flash Engram CPU offload requires UVA")
        rows = self.vocab_end - self.vocab_start
        storage = {"device": "cpu", "pin_memory": True} if cpu_offload else {}
        self.embedding = nn.Module()
        self.embedding.weight = nn.Parameter(
            torch.empty(
                (0,) if dtype is None else (rows, dim),
                dtype=dtype or torch.float16,
                **storage,
            ),
            requires_grad=False,
        )
        self.has_scale = dtype in (torch.int8, torch.float8_e4m3fn)
        self.embedding.register_parameter("weight_scale_inv", None)
        if self.has_scale:
            self.embedding.weight_scale_inv = nn.Parameter(
                torch.empty(rows, dtype=torch.float16, **storage), requires_grad=False
            )
        for parameter in self.embedding.parameters():
            set_weight_attrs(parameter, {"weight_loader": self._load_shard})
        self._uva_weight = None
        self._uva_scale = None
        logger.info(
            "Flash Engram TP table: %d rows x %d, dtype=%s, cpu_offload=%s",
            rows,
            dim,
            dtype,
            cpu_offload,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = set()
        for name, value in weights:
            if name not in ("embedding.weight", "embedding.weight_scale_inv"):
                raise ValueError(f"Unknown Flash Engram embedding weight: {name}")
            leaf = name.removeprefix("embedding.")
            if leaf == "weight_scale_inv" and self.embedding.weight_scale_inv is None:
                self.embedding.weight_scale_inv = nn.Parameter(
                    self.embedding.weight.new_empty(0, dtype=value.dtype),
                    requires_grad=False,
                )
                set_weight_attrs(
                    self.embedding.weight_scale_inv, {"weight_loader": self._load_shard}
                )
            self._load_shard(getattr(self.embedding, leaf), value)
            loaded.add(name)
        return loaded

    def _load_shard(self, parameter, value):
        is_weight = parameter is self.embedding.weight
        expected = (
            (self.num_embeddings, self.dim) if is_weight else (self.num_embeddings,)
        )
        dtypes = (
            (torch.int8, torch.float8_e4m3fn, torch.float16, torch.bfloat16)
            if is_weight
            else (torch.float16, torch.bfloat16, torch.float32)
        )
        if tuple(value.shape) != expected or value.dtype not in dtypes:
            raise ValueError(
                f"Invalid Engram table: {tuple(value.shape)}/{value.dtype}"
            )
        if parameter.numel() and parameter.dtype != value.dtype:
            raise ValueError("Engram table dtype changed during weight reload")
        quantized = value.dtype in (torch.int8, torch.float8_e4m3fn)
        if is_weight:
            if (
                not quantized
                and self.embedding.weight_scale_inv is not None
                and self.embedding.weight_scale_inv.numel() > 0
            ):
                raise ValueError("Unquantized Engram table must not have row scales")
        elif self.embedding.weight.numel() and not self.has_scale:
            raise ValueError("Unquantized Engram table must not have row scales")

        if parameter.numel() == 0:
            parameter.data = torch.empty(
                (self.vocab_end - self.vocab_start, *expected[1:]),
                dtype=value.dtype,
                device=parameter.device,
                pin_memory=self.cpu_offload,
            )
        default_weight_loader(parameter, value[self.vocab_start : self.vocab_end])
        if is_weight:
            self.has_scale = quantized
        if is_weight and self.has_scale and self.embedding.weight_scale_inv is None:
            self.embedding.weight_scale_inv = nn.Parameter(
                parameter.new_empty(0, dtype=torch.float16), requires_grad=False
            )
            set_weight_attrs(
                self.embedding.weight_scale_inv, {"weight_loader": self._load_shard}
            )
        self._uva_weight = None
        self._uva_scale = None

    def uva_tensors(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self._uva_weight is None:
            self._uva_weight = (
                get_accelerator_view_from_cpu_tensor(self.embedding.weight)
                if self.cpu_offload
                else self.embedding.weight
            )
        scale_param = self.embedding.weight_scale_inv
        if self.has_scale and scale_param is not None and self._uva_scale is None:
            self._uva_scale = (
                get_accelerator_view_from_cpu_tensor(scale_param)
                if self.cpu_offload
                else scale_param
            )
        return self._uva_weight, self._uva_scale


def _stack_parameters(modules, name="weight"):
    """Re-point `name` of each module at a row of one stacked tensor."""
    stacked = torch.stack([getattr(module, name).data for module in modules])
    for module, row in zip(modules, stacked):
        setattr(module, name, nn.Parameter(row, requires_grad=False))
    return stacked


class FlashEngram(nn.Module):
    def __init__(self, vllm_config, layout, layer_id, prefix):
        super().__init__()
        del prefix
        config = vllm_config.model_config.hf_text_config
        index = layout.layer_ids.index(layer_id)
        sizes = [p for order in layout.primes[index] for p in order]
        storage = vllm_config.engram_config
        if (
            storage.disk_offload
            or storage.embedding_across_dp
            or storage.dp_shared_memory is True
        ):
            raise ValueError(
                "Flash Engram requires private DP replicas with TP-local tables; "
                "DP sharing, cross-DP sharding and disk offload are unsupported"
            )
        dtype = None
        if vllm_config.load_config.load_format == "dummy":
            dtype = torch.float8_e4m3fn if config.engram_fp8_embedding else torch.int8
        self.multi_head_embedding = FlashEmbedding(
            sizes, layout.head_dim, dtype, storage.cpu_offload
        )
        self.hidden_size, self.hc_mult = config.hidden_size, config.hc_mult
        local = (
            self.multi_head_embedding.head_end - self.multi_head_embedding.head_start
        )
        self.lookup_per_head_norms = nn.ModuleList(
            [nn.RMSNorm(layout.head_dim) for _ in range(local)]
        )
        self.value_proj = nn.Linear(local * layout.head_dim, self.hidden_size)
        self.key_projs = nn.ModuleList(
            [
                nn.Linear(local * layout.head_dim, self.hidden_size)
                for _ in range(self.hc_mult)
            ]
        )
        self.norm_key = nn.ModuleList(
            [nn.RMSNorm(self.hidden_size) for _ in range(self.hc_mult)]
        )
        self.norm_query = nn.ModuleList(
            [nn.RMSNorm(self.hidden_size) for _ in range(self.hc_mult)]
        )
        self.unified_pre_gamma = nn.Parameter(torch.empty(self.hidden_size))
        self.unified_per_hc_scales = nn.ParameterList(
            [nn.Parameter(torch.empty(self.hidden_size)) for _ in range(self.hc_mult)]
        )
        projections = [*self.key_projs, self.value_proj]
        self.proj_weight = _stack_parameters(projections, "weight")
        self.proj_bias = _stack_parameters(projections, "bias")
        self.lookup_norm_weight = _stack_parameters(self.lookup_per_head_norms)
        self.key_norm_weight = _stack_parameters(self.norm_key)
        self.query_norm_weight = _stack_parameters(self.norm_query)
        self.hc_scale_weight = torch.stack(list(self.unified_per_hc_scales))
        self.unified_per_hc_scales = nn.ParameterList(
            [nn.Parameter(row) for row in self.hc_scale_weight]
        )
        self.total_width = len(sizes) * layout.head_dim
        self.start = self.multi_head_embedding.head_start * layout.head_dim
        self.stop = self.multi_head_embedding.head_end * layout.head_dim
        self.rank = get_tensor_model_parallel_rank()
        for projection in [self.value_proj, *self.key_projs]:
            set_weight_attrs(
                projection.weight, {"weight_loader": self._load_projection}
            )
            set_weight_attrs(projection.bias, {"weight_loader": self._load_bias})

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        parameters = dict(self.named_parameters())
        embedding = self.multi_head_embedding

        def local_weights():
            for name, value in weights:
                if name.startswith("lookup_per_head_norms."):
                    _, head, leaf = name.split(".", 2)
                    if not head.isdigit() or not 0 <= int(head) < embedding.n_hash_cols:
                        raise ValueError(f"Invalid Engram hash head weight: {name}")
                    if not embedding.head_start <= int(head) < embedding.head_end:
                        continue
                    local_head = int(head) - embedding.head_start
                    name = f"lookup_per_head_norms.{local_head}.{leaf}"
                if (
                    not name.startswith("multi_head_embedding.")
                    and name not in parameters
                ):
                    raise ValueError(f"Unknown Flash Engram checkpoint weight: {name}")
                yield name, value

        return AutoWeightsLoader(self).load_weights(local_weights())

    def _load_projection(self, parameter, value):
        if value.shape != (self.hidden_size, self.total_width):
            raise ValueError("Flash Engram projection weight shape mismatch")
        default_weight_loader(parameter, value[:, self.start : self.stop])

    def _load_bias(self, parameter, value):
        default_weight_loader(
            parameter, value if self.rank == 0 else torch.zeros_like(value)
        )

    def forward(self, hidden: torch.Tensor, hashes: torch.Tensor) -> torch.Tensor:
        local = self.multi_head_embedding
        uva_weight, uva_scale = local.uva_tensors()
        eps = float(torch.finfo(torch.float32).eps)
        x = ops.engram_uva_lookup_dequant_norm_rdna2(
            uva_weight,
            uva_scale,
            hashes,
            local.head_start,
            local.head_end,
            local.vocab_start,
            self.lookup_norm_weight,
            eps,
        )
        w_proj = self.proj_weight.flatten(0, 1)
        b_proj = self.proj_bias.flatten()
        if x.shape[0] <= 1024:
            proj = F.linear(x, w_proj, b_proj)
        else:
            proj = x.new_empty((x.shape[0], w_proj.shape[0]))
            for s in range(0, x.shape[0], 1024):
                e = min(s + 1024, x.shape[0])
                proj[s:e] = F.linear(x[s:e], w_proj, b_proj)
        if local.tp_size > 1:
            proj = tensor_model_parallel_all_reduce(proj)
        return ops.engram_gated_update_rdna2(
            hidden,
            proj,
            hashes,
            self.key_norm_weight,
            self.query_norm_weight,
            self.unified_pre_gamma,
            self.hc_scale_weight,
            eps,
        )

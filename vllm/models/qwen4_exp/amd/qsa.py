# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AMD ROCm QSA owner with Triton kernels."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import ClassVar, NamedTuple, cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import (
    set_default_quant_scales,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding, get_rope
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.model_executor.models.qwen3_vl import mrope_positions_factor
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    canonicalize_singleton_dim_strides,
    direct_register_custom_op,
    kv_cache_dtype_str_to_dtype,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImplBase,
    AttentionType,
    MultipleOf,
)
from vllm.v1.attention.ops import rocm_octave
from vllm.v1.attention.ops.int4_fp16_kv_layout import (
    INT4_FP16_BLOCK,
    int4_fp16_cache_view,
    int4_fp16_read_views,
    int4_fp16_record_bytes,
)
from vllm.v1.attention.ops.int8_fp16_kv_layout import (
    INT8_FP16_BLOCK,
    int8_fp16_cache_view,
    int8_fp16_read_views,
    int8_fp16_record_bytes,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    FullAttentionSpec,
    KVCacheSpec,
    KVQuantMode,
    get_kv_quant_mode,
)
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

from ..common.qsa import Qwen4ExpQSAMetadata, Qwen4ExpQSAMetadataBuilder
from ..common.qsa_indexer import QSAIndexerMetadata, qsa_kv_cache_dtype
from . import model
from .qsa_indexer import QSAIndexer
from .qsa_kvstream import QsaKvStreamLayerState, qsa_kvstream_enabled


class QsaMainKvLayout(NamedTuple):
    """How this deployment's main KV cache is stored.

    The layout is identified positively: ``kind`` states which record layout
    the cache holds, so a kernel is never handed bytes it cannot read. A
    packed cache read as fp16 produces finite, plausible, silently wrong
    numbers rather than a fault.
    """

    kind: str
    key_cache: torch.Tensor
    value_cache: torch.Tensor
    k_scale: torch.Tensor | None = None
    v_scale: torch.Tensor | None = None

    @property
    def is_int4(self) -> bool:
        return self.kind == INT4_FP16_BLOCK

    @property
    def is_int8(self) -> bool:
        return self.kind == INT8_FP16_BLOCK

    @property
    def is_packed(self) -> bool:
        return self.is_int4 or self.is_int8


def resolve_main_kv_layout(
    kv_cache: torch.Tensor,
    kv_cache_dtype: str,
    num_kv_heads: int,
    head_size: int,
) -> QsaMainKvLayout:
    """Views of the main KV cache for the layout it actually holds.

    The packed ``int4_fp16_block`` / ``int8_fp16_block`` caches are ``[blocks,
    2, slots, heads, record_bytes]``; the shared helper returns the
    payload/scale views as ``[pages, heads, slots, ...]``.
    """
    if kv_cache_dtype == INT4_FP16_BLOCK:
        cache = int4_fp16_cache_view(kv_cache, num_kv_heads, head_size)
        key, value, k_scale, v_scale = int4_fp16_read_views(cache, head_size)
        return QsaMainKvLayout(INT4_FP16_BLOCK, key, value, k_scale, v_scale)
    if kv_cache_dtype == INT8_FP16_BLOCK:
        cache = int8_fp16_cache_view(kv_cache, num_kv_heads, head_size)
        key, value, k_scale, v_scale = int8_fp16_read_views(cache, head_size)
        return QsaMainKvLayout(INT8_FP16_BLOCK, key, value, k_scale, v_scale)
    key_cache, value_cache = kv_cache.transpose(1, 2).split(head_size, dim=-1)
    return QsaMainKvLayout(
        "fp16",
        canonicalize_singleton_dim_strides(key_cache),
        canonicalize_singleton_dim_strides(value_cache),
    )


def _octave_mid_o_capacity(vllm_config: VllmConfig) -> int:
    """Query rows times splits the Octave split-KV partials hold: every split
    up to the cudagraph capture size, and one split per row of a full chunk."""
    capture = vllm_config.compilation_config.max_cudagraph_capture_size or 4
    return max(
        capture * vllm_config.attention_config.tq_max_kv_splits_for_cuda_graph,
        2 * vllm_config.scheduler_config.max_num_batched_tokens,
    )


# Exact window of the Octave QSA cache: fp16 shadow tables (entries, powers of
# two) of every stored token and of each sequence's leading positions; the
# kernels keep the last 64 and the first 4 selected positions exact.
_OCTAVE_WINDOW_ENTRIES = 16384
_OCTAVE_SINK_ENTRIES = 2048


class Qwen4ExpROCmQSAMetadataBuilder(Qwen4ExpQSAMetadataBuilder):
    """Reserve the Octave workspace for ROCm QSA."""

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # Layers run one after another, so they share one set of Octave
        # split-KV partials; reserve it before the workspace is locked.
        if kv_cache_spec.kv_quant_mode.is_octave and is_workspace_manager_initialized():
            num_heads = vllm_config.model_config.get_num_attention_heads(
                vllm_config.parallel_config
            )
            numel = (
                _octave_mid_o_capacity(vllm_config)
                * num_heads
                * (kv_cache_spec.head_size + 2)
            )
            current_workspace_manager().get_simultaneous(((numel,), torch.float32))


_OCTAVE_CACHE_DTYPES: tuple[CacheDType, ...] = (
    "octave_k3v4",
    "octave_k3v3",
    "octave_k3v3_compact",
)
_QSA_CACHE_DTYPES: tuple[CacheDType, ...] = (
    "auto",
    "bfloat16",
    "fp8",
    "fp8_e4m3",
    *_OCTAVE_CACHE_DTYPES,
)


class Qwen4ExpQSABackend(AttentionBackend):
    """FullAttentionSpec backend used by the merged QSA owner.

    With an Octave ``kv_cache_dtype`` the main K/V cache holds one packed
    Octave slot per (token, KV head) and sparse attention runs the Octave
    sparse decode kernel over the selected positions.
    """

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]
    # fp8/fp8_e4m3: uint8 storage read by the QSA Triton kernel.
    # octave_*: packed slots handled by the Octave kernels.
    # int4_fp16_block: packed records written by the RDNA native kernel.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        *_QSA_CACHE_DTYPES,
        "float16",
        INT4_FP16_BLOCK,
        INT8_FP16_BLOCK,
    ]
    # The owner writes K/V before calling the sparse attention implementation.
    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_TRITON"

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if spec.kv_quant_mode in (
            KVQuantMode.INT4_FP16_BLOCK,
            KVQuantMode.INT8_FP16_BLOCK,
        ):
            record_bytes_fn = (
                int4_fp16_record_bytes
                if spec.kv_quant_mode == KVQuantMode.INT4_FP16_BLOCK
                else int8_fp16_record_bytes
            )
            label = spec.kv_quant_mode.name.lower()
            if (
                spec.dtype != torch.uint8
                or spec.head_size not in (128, 256)
                or spec.head_size_v != spec.head_size
            ):
                raise ValueError(f"{label} requires equal K/V head sizes 128 or 256")
            content = spec.num_kv_heads * record_bytes_fn(spec.head_size)
            if spec.state_content_bytes is not None:
                if spec.num_head_slots != 2 or spec.state_content_bytes != content:
                    raise ValueError(f"incompatible {label} cache specification")
                return spec
            # K/V as two head slots, so the packed records of one side are
            # contiguous and the framework's per-layer view is
            # [blocks, 2, slots, heads*record_bytes] -- the same convention
            # the RDNA_ATTN backend publishes.
            return replace(spec, num_head_slots=2, state_content_bytes=content)
        from vllm.v1.attention.backends.rocm_octave_attn import (
            RocmOctaveAttentionBackend,
        )

        return RocmOctaveAttentionBackend.customize_spec(spec)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # QSA consumes manager pages directly and does not use FA4 paged attention.
        return [MultipleOf(16)]

    @staticmethod
    def get_impl_cls() -> type[Qwen4ExpQSAImpl]:
        return Qwen4ExpQSAImpl

    @staticmethod
    def get_builder_cls() -> type[Qwen4ExpROCmQSAMetadataBuilder]:
        return Qwen4ExpROCmQSAMetadataBuilder

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False


class Qwen4ExpQSAImpl(AttentionImplBase[Qwen4ExpQSAMetadata]):
    """Run paged sparse GQA with the QSA Triton kernel."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        kv_cache_dtype: str,
    ) -> None:
        """Initialize QSA state and preserve the optional Octave cache path."""
        if self.dcp_world_size != 1:
            raise NotImplementedError(
                "Qwen4Exp QSA does not support decode context parallelism"
            )
        if kv_cache_dtype not in (
            *_QSA_CACHE_DTYPES,
            "float16",
            INT4_FP16_BLOCK,
            INT8_FP16_BLOCK,
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires a BF16/FP16, FP8-e4m3, Octave, or "
                "packed int4_fp16_block / int8_fp16_block main KV cache"
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.octave_fmt: rocm_octave.OctaveFormat | None = None
        if self.kv_cache_dtype in _OCTAVE_CACHE_DTYPES:
            self.octave_fmt = rocm_octave.OctaveFormat.from_cache_dtype(
                self.kv_cache_dtype,
                self.head_size,
                rocm_octave.registered_rope_dim(self.head_size),
            )
            self._octave_signs: torch.Tensor | None = None
            self._octave_mid_o: torch.Tensor | None = None
            vllm_config = get_current_vllm_config()
            self._octave_splits = (
                vllm_config.attention_config.tq_max_kv_splits_for_cuda_graph
            )
            self._octave_capacity = _octave_mid_o_capacity(vllm_config)
            self._octave_positions: torch.Tensor | None = None
            device = torch.device("cuda", torch.accelerator.current_device_index())
            dtype = vllm_config.model_config.dtype
            row = (self.num_kv_heads, 2 * self.head_size)

            def table(entries: int) -> tuple[torch.Tensor, ...]:
                return (
                    torch.zeros((entries, *row), dtype=dtype, device=device),
                    torch.full((entries,), -1, dtype=torch.int32, device=device),
                    torch.zeros(entries, dtype=torch.int32, device=device),
                )

            self._wtab, self._wtags, self._wlocks = table(_OCTAVE_WINDOW_ENTRIES)
            self._stab, self._stags, self._slocks = table(_OCTAVE_SINK_ENTRIES)

    def _octave_buffers(
        self, num_q: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Sign bits and split-KV partials, from the workspace every layer
        shares (without one, a buffer allocated once, since captured graphs
        hold its address). Larger batches use fewer splits so they fit."""
        if self._octave_signs is None or self._octave_signs.device != device:
            self._octave_signs = rocm_octave.sign_bits(self.head_size).to(device)
        capacity = self._octave_capacity
        splits = max(2, min(self._octave_splits, capacity // max(num_q, 1)))
        row = self.head_size + 2
        numel = capacity * self.num_heads * row
        if is_workspace_manager_initialized():
            (buf,) = current_workspace_manager().get_simultaneous(
                ((numel,), torch.float32)
            )
        else:
            if self._octave_mid_o is None:
                self._octave_mid_o = torch.empty(
                    numel, dtype=torch.float32, device=device
                )
            buf = self._octave_mid_o
        mid_o = buf[: num_q * self.num_heads * splits * row]
        return (
            self._octave_signs,
            mid_o.view(num_q, self.num_heads, splits, row),
            splits,
        )

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Store FP16/BF16 K/V directly or use the existing Octave/int4/int8 writer."""
        if self.kv_cache_dtype == INT4_FP16_BLOCK:
            # The packed writer takes [2, pages, slots, heads, record_bytes];
            # it quantizes and packs each record.
            cache = int4_fp16_cache_view(kv_cache, self.num_kv_heads, self.head_size)
            ops.reshape_and_cache_int4_fp16_rdna2(key, value, cache, slot_mapping)
            return
        if self.kv_cache_dtype == INT8_FP16_BLOCK:
            cache = int8_fp16_cache_view(kv_cache, self.num_kv_heads, self.head_size)
            ops.reshape_and_cache_int8_fp16_rdna2(key, value, cache, slot_mapping)
            return
        if self.octave_fmt is not None:
            n = slot_mapping.shape[0]
            if n == 0:
                return
            signs, _, _ = self._octave_buffers(1, key.device)
            torch.ops._C.octave_cache_store(
                key[:n],
                value[:n],
                kv_cache,
                slot_mapping,
                signs,
                signs,
                self.octave_fmt.kernel_code,
            )
            assert self._octave_positions is not None
            torch.ops._C.octave_window_store(
                key[:n],
                value[:n],
                slot_mapping,
                self._octave_positions[:n],
                self._wtab,
                self._wtags,
                self._wlocks,
                self._stab,
                self._stags,
                self._slocks,
            )
            return
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        ops.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Qwen4ExpQSAMetadata,
        output: torch.Tensor,
        *,
        token_to_req: torch.Tensor,
    ) -> torch.Tensor:
        """Run sparse attention over the owner's indexer-selected K/V rows."""
        num_tokens = attn_metadata.num_actual_tokens
        from .ops import qsa as _qsa_ops
        from .ops import qsa_rdna2 as _qsa_rdna2

        if _qsa_ops.MONO_QSA or _qsa_rdna2.qsa_use_rdna2(query.dtype):
            # MonoKernel / HIP RDNA2 QSA writes every live row; only padding needs zeros
            if output.shape[0] > num_tokens:
                output[num_tokens:].zero_()
        else:
            output.zero_()
        if num_tokens == 0:
            return output

        topk_buffer = getattr(layer, "topk_indices_buffer", None)
        if topk_buffer is None:
            raise RuntimeError("QSA owner did not provide its top-k buffer")
        logical_indices = topk_buffer[:num_tokens]
        token_to_req = token_to_req[:num_tokens]
        if self.octave_fmt is not None:
            assert self._octave_positions is not None
            signs, mid_o, splits = self._octave_buffers(num_tokens, query.device)
            torch.ops._C.octave_decode_sparse(
                output[:num_tokens],
                query[:num_tokens],
                kv_cache,
                attn_metadata.block_table,
                token_to_req,
                logical_indices,
                mid_o,
                signs,
                signs,
                self.scale,
                splits,
                self.octave_fmt.kernel_code,
                self._octave_positions[:num_tokens],
                self._wtab,
                self._wtags,
                self._stab,
                self._stags,
            )
            return output
        layout = resolve_main_kv_layout(
            kv_cache, self.kv_cache_dtype, self.num_kv_heads, self.head_size
        )
        key_cache, value_cache = layout.key_cache, layout.value_cache
        if layout.is_packed:
            # The packed payload is uint8/int8; the query stays fp16. The
            # layout was identified above, so the kernel is handed bytes it
            # can read.
            if query.dtype != torch.float16:
                raise NotImplementedError(
                    f"Qwen4Exp QSA requires an FP16 query for {self.kv_cache_dtype}"
                )
        else:
            if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
                assert key_cache.dtype == torch.uint8, (
                    "fp8 KV cache must be uint8 storage; a config mismatch would "
                    "silently double the view's shape"
                )
                fp8_dtype = current_platform.fp8_dtype()
                key_cache = key_cache.view(fp8_dtype)
                value_cache = value_cache.view(fp8_dtype)
            if query.dtype not in (torch.bfloat16, torch.float16):
                raise NotImplementedError("Qwen4Exp QSA requires BF16/FP16 queries")
            if key_cache.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
                if layer._k_scale_float != 1.0 or layer._v_scale_float != 1.0:
                    raise NotImplementedError(
                        "Qwen4Exp QSA with an FP8 KV cache requires unit scales on "
                        "the AMD path (the NVIDIA port's host-side dequant fold is "
                        "not yet ported here). Use bf16 KV caches or unit scales."
                    )
            elif key_cache.dtype != query.dtype:
                raise NotImplementedError(
                    "Qwen4Exp QSA requires matching BF16/FP16 Q/K/V"
                )
        from .ops.qsa import qsa_sparse_paged_attention

        qsa_sparse_paged_attention(
            query[:num_tokens],
            key_cache,
            value_cache,
            logical_indices,
            attn_metadata.block_table,
            token_to_req,
            output[:num_tokens],
            int4_scales=((layout.k_scale, layout.v_scale) if layout.is_int4 else None),
            int8_scales=((layout.k_scale, layout.v_scale) if layout.is_int8 else None),
        )
        return output


class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):
    """Merged Qwen full-attention owner with a QSA indexer branch."""

    supports_dcp = False

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        if cache_config is None:
            raise ValueError("Qwen4Exp QSA requires a paged KV cache")
        if model_config.dtype not in (torch.bfloat16, torch.float16):
            raise NotImplementedError("Qwen4Exp QSA requires BF16 or FP16")
        cache_dtype = qsa_kv_cache_dtype(cache_config, prefix)
        if cache_dtype not in (
            *_QSA_CACHE_DTYPES,
            "float16",
            INT4_FP16_BLOCK,
            INT8_FP16_BLOCK,
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires a BF16/FP16, FP8-e4m3, Octave, or "
                "packed int4_fp16_block / int8_fp16_block main KV cache"
            )
        kv_cache_scheme = getattr(quant_config, "kv_cache_scheme", None)
        if kv_cache_scheme is not None and cache_dtype not in (
            INT4_FP16_BLOCK,
            INT8_FP16_BLOCK,
        ):
            raise NotImplementedError("Qwen4Exp QSA does not support KV quantization")
        # The fused HIP QSA decode reads the main KV cache, so which kernel can
        # serve this deployment follows from the cache layout. A packed cache
        # has no Triton reader, so it needs the native packed kernel;
        # the mode and the cache dtype have to agree.
        from .ops.qsa_rdna2 import (
            qsa_decode_mode,
            qsa_use_rdna2_int4,
            qsa_use_rdna2_int8,
        )

        if qsa_decode_mode() == "int4" and cache_dtype != INT4_FP16_BLOCK:
            raise NotImplementedError(
                "Qwen4Exp QSA: VLLM_RDNA_QSA_DECODE_MODE=int4 needs an "
                "int4_fp16_block KV cache"
            )
        if qsa_decode_mode() == "int8" and cache_dtype != INT8_FP16_BLOCK:
            raise NotImplementedError(
                "Qwen4Exp QSA: VLLM_RDNA_QSA_DECODE_MODE=int8 needs an "
                "int8_fp16_block KV cache"
            )
        if cache_dtype == INT4_FP16_BLOCK and not qsa_use_rdna2_int4():
            raise NotImplementedError(
                "Qwen4Exp QSA: an int4_fp16_block KV cache needs the native "
                "packed-int4 HIP QSA decode; the Triton path cannot read the "
                "packed record layout"
            )
        if cache_dtype == INT8_FP16_BLOCK and not qsa_use_rdna2_int8():
            raise NotImplementedError(
                "Qwen4Exp QSA: an int8_fp16_block KV cache needs the native "
                "packed-int8 HIP QSA decode; the Triton path cannot read the "
                "packed record layout"
            )
        parallel_config = vllm_config.parallel_config
        if (
            parallel_config.prefill_context_parallel_size > 1
            or parallel_config.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA does not support context parallelism"
            )
        if not getattr(config, "is_causal", True):
            raise NotImplementedError("Qwen4Exp QSA requires causal decoder attention")

        self.config = config
        self.hidden_size = int(config.hidden_size)
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        if self.total_num_heads % tp_size:
            raise ValueError("QSA attention heads must be divisible by TP size")
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = int(config.num_key_value_heads)
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size:
                raise ValueError("QSA KV heads must be divisible by TP size")
        elif tp_size % self.total_num_kv_heads:
            raise ValueError("TP size must be divisible by replicated QSA KV heads")
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = int(config.head_dim or self.hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        if self.dual_chunk_attention_config is not None:
            raise NotImplementedError("Qwen4Exp QSA does not support dual-chunk RoPE")
        # Qwen4Exp full-attention checkpoints always pack a sigmoid output
        # gate next to Q, even when an inherited config default says otherwise.
        self.attn_output_gate = True

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=False,
            quant_config=model.without_modelopt_fp4(quant_config),
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
            mrope_positions_factor=mrope_positions_factor(vllm_config),
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        mm_config = model_config.multimodal_config
        text_only = mm_config is None or mm_config.language_model_only
        mrope_section = getattr(self.rotary_emb, "mrope_section", None)
        supports_mrope = bool(
            type(self.rotary_emb) is MRotaryEmbedding
            and mrope_section
            and len(mrope_section) == 3
            and sum(mrope_section) == self.rotary_emb.rotary_dim // 2
            and getattr(self.rotary_emb, "mrope_interleaved", False)
        )
        supports_dtype = getattr(self.rotary_emb, "dtype", None) in (
            torch.float16,
            torch.bfloat16,
        )
        # T46: the fused qk-norm+rope+gate kernel (native HIP on gfx1030,
        # Triton elsewhere) replaces ~20 eager kernels per QSA layer and
        # handles both 1D RoPE and interleaved 2D MRoPE.
        self.use_fused_qk_norm_rope_gate = (
            self.attn_output_gate
            and getattr(self.rotary_emb, "is_neox_style", False)
            and (current_platform.is_cuda() or current_platform.is_rocm())
            and supports_dtype
            and (text_only or supports_mrope)
        )

        self.layer_name = f"{prefix}.attn"
        self.attn_type = AttentionType.DECODER
        self.kv_cache_dtype = cache_dtype
        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, model_config
        )
        if self.kv_cache_dtype not in (
            *_QSA_CACHE_DTYPES,
            "float16",
            INT4_FP16_BLOCK,
            INT8_FP16_BLOCK,
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires BF16/FP16, FP8-e4m3, Octave, or "
                "packed int4_fp16_block / int8_fp16_block cache storage"
            )
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)

        self.attn_backend = Qwen4ExpQSABackend
        self.impl: Qwen4ExpQSAImpl = Qwen4ExpQSAImpl(  # type: ignore[assignment]
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            self.kv_cache_dtype,
        )
        self.indexer = QSAIndexer(
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=self.rotary_emb,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )
        self._kvstream_enabled = qsa_kvstream_enabled(vllm_config)
        if self._kvstream_enabled and self.kv_cache_dtype not in (
            INT4_FP16_BLOCK,
            "auto",
            "float16",
        ):
            raise NotImplementedError(
                "QSA KV streaming currently supports int4_fp16_block and "
                f"float16, got {self.kv_cache_dtype!r} (int8_fp16_block "
                "streaming is planned as a follow-up)."
            )
        self.kv_stream_state: QsaKvStreamLayerState | None = None
        # The fused prepare writes model-dtype or platform-fp8 K/V; an Octave
        # cache or host-streamed QSA cache uses do_kv_cache_update instead.
        self.use_fused_qsa_prepare = (
            self.attn_output_gate
            and self.indexer.use_fused_pre_indexer
            and self.head_dim & (self.head_dim - 1) == 0
            and self.kv_cache_dtype not in _OCTAVE_CACHE_DTYPES
            and not self._kvstream_enabled
        )
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.register_buffer(
            "topk_indices_buffer",
            torch.full(
                (max_tokens, self.indexer.output_width),
                -1,
                dtype=torch.int32,
            ),
            persistent=False,
        )

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self

    def process_weights_after_loading(self) -> None:
        self._k_scale_float = self._k_scale.item()
        self._v_scale_float = self._v_scale.item()

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.attn_backend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        return FullAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=self.kv_cache_torch_dtype,
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
            host_streamed=self._kvstream_enabled,
        )

    def _run_qsa(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor | None,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        output: torch.Tensor,
        qkv: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ) -> None:
        # query/key/value are None when the fused prepare runs inside the
        # indexer launch, which then writes the gate into ``gate``.
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            output.zero_()
            if gate is not None:
                gate.zero_()
            return
        main_metadata = cast(Qwen4ExpQSAMetadata, metadata[self.layer_name])
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")

        num_tokens = main_metadata.num_actual_tokens
        indexer_metadata = cast(
            QSAIndexerMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )
        if indexer_metadata.num_actual_tokens != num_tokens:
            raise RuntimeError("QSA main and side metadata token counts disagree")
        from .ops import qsa_rdna2 as _qsa_rdna2

        use_dense_causal = (
            os.environ.get("VLLM_RDNA_QSA_DENSE_CAUSAL", "1") != "0"
            and num_tokens >= 64
            and self.head_dim == 256
            and indexer_metadata.max_seq_len <= self.indexer.token_topk
            and not getattr(self, "is_draft_layer", False)
            and self.kv_stream_state is None
            and self.impl.octave_fmt is None
            and self.kv_cache_dtype in ("auto", "float16", "fp16")
            and _qsa_rdna2.qsa_use_rdna2(hidden_states.dtype)
            and hasattr(torch.ops._rocm_C, "qsa_dense_causal_paged_attention_rdna2")
        )
        if use_dense_causal:
            # All tokens attend causally to 0..pos (<= token_topk), so top-k
            # selection is exact identity; keep_indices=empty skips mqa/expand
            # while still populating KV + compressed indexer caches.
            empty_idx = positions.new_empty((0,), dtype=torch.int32)
            _, main_outputs = self.indexer(
                hidden_states,
                positions,
                self.topk_indices_buffer[:num_tokens],
                attn=self,
                qkv=qkv,
                slot_mapping=main_metadata.slot_mapping,
                gate_out=gate,
                keep_indices=empty_idx,
            )
            if main_outputs is None:
                assert key is not None and value is not None
                self.impl.do_kv_cache_update(
                    self, key, value, self.kv_cache, main_metadata.slot_mapping
                )
            else:
                query, _ = main_outputs
                assert gate is not None
                gate[num_tokens:].zero_()
            assert query is not None
            if output.shape[0] > num_tokens:
                output[num_tokens:].zero_()
            layout = resolve_main_kv_layout(
                self.kv_cache, self.kv_cache_dtype, self.num_kv_heads, self.head_dim
            )
            torch.ops._rocm_C.qsa_dense_causal_paged_attention_rdna2(
                query[:num_tokens],
                layout.key_cache,
                layout.value_cache,
                main_metadata.block_table.to(torch.int32),
                indexer_metadata.query_start_loc.to(torch.int32),
                indexer_metadata.logical_positions[:num_tokens].to(torch.int32),
                int(main_metadata.max_query_len),
                output[:num_tokens],
            )
            return
        selected, main_outputs = self.indexer(
            hidden_states,
            positions,
            self.topk_indices_buffer[:num_tokens],
            attn=self,
            qkv=qkv,
            slot_mapping=main_metadata.slot_mapping,
            gate_out=gate,
        )
        if selected.shape != (
            num_tokens,
            self.indexer.output_width,
        ):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        stream_state = self.kv_stream_state
        if stream_state is not None:
            assert key is not None and value is not None and query is not None
            pool = stream_state.pool
            staged = not pool.use_ring_pass(num_tokens, main_metadata.max_query_len)
            output.zero_()
            if num_tokens == 0:
                return
            token_to_req = indexer_metadata.token_to_req[:num_tokens]
            from .ops.qsa import qsa_sparse_paged_attention

            if staged:
                if (
                    stream_state.layer_idx == pool.first_trunk_idx
                    or stream_state.is_draft
                ):
                    pool.begin_staged_pass(
                        stream_state, main_metadata.block_table, token_to_req
                    )
                pool.wait_stage_layer(stream_state.layer_idx)
                pool.store_kv(
                    stream_state,
                    key[:num_tokens],
                    value[:num_tokens],
                    main_metadata.slot_mapping[:num_tokens],
                    staged=True,
                )
                assert pool._stage_block_table is not None
                qsa_sparse_paged_attention(
                    query[:num_tokens],
                    pool.stage_k,
                    pool.stage_v,
                    selected,
                    pool._stage_block_table,
                    token_to_req,
                    output[:num_tokens],
                    int4_scales=(
                        (pool.stage_ks, pool.stage_vs) if pool.is_int4 else None
                    ),
                    use_rht=(pool.use_rht if pool.is_int4 else None),
                )
                pool.prefetch_next_stage_layer(stream_state)
            else:
                pool.store_kv(
                    stream_state,
                    key[:num_tokens],
                    value[:num_tokens],
                    main_metadata.slot_mapping[:num_tokens],
                    staged=False,
                )
                ring_indices = pool.resolve_ring(
                    stream_state,
                    selected,
                    main_metadata.block_table,
                    token_to_req,
                )
                qsa_sparse_paged_attention(
                    query[:num_tokens],
                    stream_state.ring_k,
                    stream_state.ring_v,
                    ring_indices,
                    pool.identity_block_table,
                    pool.zero_token_to_req[:num_tokens],
                    output[:num_tokens],
                    int4_scales=(
                        (stream_state.ring_ks, stream_state.ring_vs)
                        if pool.is_int4
                        else None
                    ),
                    use_rht=(pool.use_rht if pool.is_int4 else None),
                )
            return

        impl = self.impl
        if main_outputs is None:
            assert key is not None and value is not None
            if impl.octave_fmt is not None:
                flat = positions[0] if positions.dim() == 2 else positions
                impl._octave_positions = flat.to(torch.int32)
            impl.do_kv_cache_update(
                self,
                key,
                value,
                self.kv_cache,
                main_metadata.slot_mapping,
            )
        else:
            query, _ = main_outputs
            # The gate is applied to every row outside this op; padded rows
            # must stay finite so they keep the zero output forward gives.
            assert gate is not None
            gate[num_tokens:].zero_()
        assert query is not None
        impl.forward(
            self,
            query,
            self.kv_cache,
            main_metadata,
            output,
            token_to_req=indexer_metadata.token_to_req,
        )

    def _gate_and_o_proj(
        self,
        flat_output: torch.Tensor,
        gate: torch.Tensor | None,
    ) -> torch.Tensor:
        o_proj = self.o_proj
        if (
            gate is not None
            and hasattr(o_proj, "weight_i8")
            and getattr(o_proj, "input_is_parallel", False)
            and not getattr(o_proj, "skip_bias_add", False)
            and flat_output.dim() == 2
            and flat_output.dtype == torch.float16
            and gate.dtype == torch.float16
            and gate.shape == flat_output.shape
            and flat_output.size(-1) % 8 == 0
            and hasattr(torch.ops, "_rocm_C")
            and hasattr(torch.ops._rocm_C, "qsa_gate_mul_quant_rdna2")
            and hasattr(torch.ops._rocm_C, "qsa_gate_mul_f16_rdna2")
        ):
            from vllm.distributed import tensor_model_parallel_all_reduce
            from vllm.model_executor.layers import rdna_ops  # noqa: F401

            bias_ = None if o_proj.tp_rank > 0 else o_proj.bias
            output_parallel = torch.ops.vllm.rdna_qsa_gate_o_proj(
                flat_output,
                gate,
                o_proj.weight,
                o_proj.weight_i8,
                o_proj.weight_i8_scale,
                bias_,
                getattr(o_proj, "weight_i8_colsum", None),
                getattr(o_proj, "prefix", ""),
            )
            if o_proj.reduce_results and o_proj.tp_size > 1:
                return tensor_model_parallel_all_reduce(output_parallel)
            return output_parallel
        if gate is not None:
            flat_output = flat_output * torch.sigmoid(gate)
        output, _ = o_proj(flat_output)
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        num_tokens = hidden_states.shape[0]
        encoded_layer_name = _encode_layer_name(self.layer_name)
        if self.use_fused_qsa_prepare:
            # Norm/RoPE/gate and the K/V cache write happen inside the op.
            attn_output = qkv.new_empty(num_tokens, self.num_heads, self.head_dim)
            gate = torch.empty_like(attn_output)
            if current_platform.opaque_attention_op():
                torch.ops.vllm.qwen4_exp_qsa_prepare_with_output(
                    hidden_states,
                    positions,
                    qkv,
                    attn_output,
                    gate,
                    encoded_layer_name,
                )
            else:
                qwen4_exp_qsa_prepare_with_output(
                    hidden_states,
                    positions,
                    qkv,
                    attn_output,
                    gate,
                    encoded_layer_name,
                )
            flat_output = attn_output.view(num_tokens, -1)
            return self._gate_and_o_proj(flat_output, gate.view(num_tokens, -1))

        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        query = q.view(num_tokens, self.num_heads, self.head_dim)
        key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        attn_output = torch.empty_like(query)
        if current_platform.opaque_attention_op():
            torch.ops.vllm.qwen4_exp_qsa_with_output(
                hidden_states,
                positions,
                query,
                key,
                value,
                attn_output,
                encoded_layer_name,
            )
        else:
            qwen4_exp_qsa_with_output(
                hidden_states,
                positions,
                query,
                key,
                value,
                attn_output,
                encoded_layer_name,
            )
        flat_output = attn_output.view(num_tokens, -1)
        return self._gate_and_o_proj(flat_output, gate)

    def forward_prefill_pruned(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        keep_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Update KV + indexer caches for all tokens, attend only on keep_indices."""
        qkv, _ = self.qkv_proj(hidden_states)
        num_tokens = hidden_states.shape[0]
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return hidden_states.new_zeros((keep_indices.numel(), self.hidden_size))
        main_metadata = cast(Qwen4ExpQSAMetadata, metadata[self.layer_name])
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")
        num_actual = main_metadata.num_actual_tokens
        indexer_metadata = cast(
            QSAIndexerMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )

        gate: torch.Tensor | None = None
        query: torch.Tensor | None = None
        if self.use_fused_qsa_prepare:
            gate = qkv.new_empty(num_tokens, self.num_heads, self.head_dim)
            selected, main_outputs = self.indexer(
                hidden_states,
                positions,
                self.topk_indices_buffer[:num_actual],
                attn=self,
                qkv=qkv,
                slot_mapping=main_metadata.slot_mapping,
                gate_out=gate,
                keep_indices=keep_indices,
            )
            assert main_outputs is not None
            query, _ = main_outputs
        else:
            q, k, v, gate = self._project_qkv_gate(qkv, positions)
            query = q.view(num_tokens, self.num_heads, self.head_dim)
            key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
            value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
            selected, _ = self.indexer(
                hidden_states,
                positions,
                self.topk_indices_buffer[:num_actual],
                attn=self,
                keep_indices=keep_indices,
            )
            self.impl.do_kv_cache_update(
                self,
                key,
                value,
                self.kv_cache,
                main_metadata.slot_mapping,
            )

        k_keep = keep_indices.numel()
        if k_keep == 0:
            return hidden_states.new_empty((0, self.hidden_size))

        idx_l = keep_indices.to(torch.long)
        query_sub = query.index_select(0, idx_l)
        t2r_sub = indexer_metadata.token_to_req[:num_actual].index_select(0, idx_l)
        layout = resolve_main_kv_layout(
            self.kv_cache, self.kv_cache_dtype, self.num_kv_heads, self.head_dim
        )
        key_cache, value_cache = layout.key_cache, layout.value_cache
        if not layout.is_int4 and self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
            fp8_dtype = current_platform.fp8_dtype()
            key_cache = key_cache.view(fp8_dtype)
            value_cache = value_cache.view(fp8_dtype)

        from .ops.qsa import qsa_sparse_paged_attention

        attn_out_sub = torch.empty_like(query_sub)
        qsa_sparse_paged_attention(
            query_sub,
            key_cache,
            value_cache,
            selected,
            main_metadata.block_table,
            t2r_sub,
            attn_out_sub,
            int4_scales=((layout.k_scale, layout.v_scale) if layout.is_int4 else None),
            int8_scales=((layout.k_scale, layout.v_scale) if layout.is_int8 else None),
        )
        flat_sub = attn_out_sub.view(k_keep, -1)
        gate_sub = (
            gate.index_select(0, idx_l).view(k_keep, -1) if gate is not None else None
        )
        return self._gate_and_o_proj(flat_sub, gate_sub)


@eager_break_during_capture
def _qsa_with_output_eager(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """Run the complete QSA state/update/attend transaction."""
    layer_name = _resolve_layer_name(layer_name)
    layer = get_forward_context().no_compile_layers[layer_name]
    if not isinstance(layer, Qwen4ExpQSAAttention):
        raise TypeError(f"{layer_name} is not a Qwen4Exp QSA owner")
    layer._run_qsa(
        hidden_states,
        positions,
        query,
        key,
        value,
        output,
    )


def qwen4_exp_qsa_with_output(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """Registered op; dispatches to the decorated break point during capture."""
    _qsa_with_output_eager(
        hidden_states, positions, query, key, value, output, layer_name
    )


direct_register_custom_op(
    op_name="qwen4_exp_qsa_with_output",
    op_func=qwen4_exp_qsa_with_output,
    mutates_args=["output"],
)


def qwen4_exp_qsa_prepare_with_output(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    qkv: torch.Tensor,
    output: torch.Tensor,
    gate: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """Run the QSA transaction with the main QK-norm/RoPE/gate fused in."""
    layer_name = _resolve_layer_name(layer_name)
    layer = get_forward_context().no_compile_layers[layer_name]
    if not isinstance(layer, Qwen4ExpQSAAttention):
        raise TypeError(f"{layer_name} is not a Qwen4Exp QSA owner")
    layer._run_qsa(
        hidden_states,
        positions,
        None,
        None,
        None,
        output,
        qkv=qkv,
        gate=gate,
    )


direct_register_custom_op(
    op_name="qwen4_exp_qsa_prepare_with_output",
    op_func=qwen4_exp_qsa_prepare_with_output,
    mutates_args=["output", "gate"],
)


__all__ = [
    "QSAIndexer",
    "Qwen4ExpQSAAttention",
    "Qwen4ExpQSABackend",
    "Qwen4ExpQSAImpl",
    "qwen4_exp_qsa_prepare_with_output",
    "qwen4_exp_qsa_with_output",
]

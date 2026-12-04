# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDNA_ATTN: standalone RDNA2 attention backend for the gfx1030 family.

Independent of RocmAttentionImpl/rocm_attn.py so upstream changes to the
ROCM dispatcher cannot touch FA-RDNA2. Kernels live in
``csrc/rocm/fa_rdna2_*.cu`` and ``csrc/rocm/int8_fp16_kv_cache.cu`` and are
loaded by ``vllm/v1/attention/ops/fa_rdna2_backend.py`` via compiled ROCm
custom ops.

Selected on gfx1030 when VLLM_USE_RDNA2_FA=1 (see platforms/rocm.py).
Coverage: head_size {128, 256}, fp16 or bf16, with a non-quantized KV cache
or the opt-in int4_fp16_block / int8_fp16_block KV caches (fp16 only).
Unsupported combinations are rejected during backend selection.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar

import torch

from vllm.compilation.breakable_cudagraph import (
    eager_break_during_capture,
)
from vllm.logger import init_logger
from vllm.model_executor.layers import hippihx_v1
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops import rdna_unfused_prefill as unfused_prefill
from vllm.v1.attention.ops.chunked_prefill_paged_decode import (
    has_native_kv_cache_layout,
)
from vllm.v1.attention.ops.int4_fp16_kv_layout import (
    int4_fp16_cache_view,
    int4_fp16_read_views,
    int4_fp16_record_bytes,
    int4_kv_rht_enabled,
)
from vllm.v1.attention.ops.int8_fp16_kv_layout import (
    int8_fp16_cache_view,
    int8_fp16_read_views,
    int8_fp16_record_bytes,
)
from vllm.v1.attention.ops.paged_attn import PagedAttention
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    KVCacheSpec,
    KVQuantMode,
    get_kv_quant_mode,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.cache import CacheDType
    from vllm.platforms.interface import DeviceCapability

logger = init_logger(__name__)

_SUPPORTED_HEAD_SIZES: tuple[int, ...] = (128, 256)
# Split decode wins up to this many (query token x head) rows; above it the
# per-token CTA grid loses to a single prefill launch (measured B=16 H12/2
# 0.38x, B=8 H12/2 0.80x, vs 1.10-1.21x for B=8 H6/1).
_SPLIT_DECODE_MAX_ROWS: int = 256
_SUPPORTED_ARCH_PREFIX: str = "gfx103"
# Head sizes whose long prefill chunks may take the unfused GEMM path (opt-in,
# VLLM_FA_RDNA2_UNFUSED_PREFILL=1): measured at head_dim 256 only.
_UNFUSED_HEAD_SIZES: tuple[int, ...] = (256,)


def _on_gfx10x() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        props = torch.cuda.get_device_properties(0)
        return _SUPPORTED_ARCH_PREFIX in getattr(props, "gcnArchName", "")
    except Exception:
        return False


def is_available() -> bool:
    return (
        os.environ.get("VLLM_USE_RDNA2_FA", "1").strip().lower()
        not in ("0", "false", "no", "off")
        and _on_gfx10x()
    )


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


@dataclass(frozen=True)
class RdnaAttnConfig:
    """Typed runtime configuration parsed once per RDNA_ATTN component init."""

    gqa_mode: str = "subgroup"
    split_decode: bool = True
    verify_full_graph: bool = True
    unfused_prefill: unfused_prefill.UnfusedPrefillConfig | None = None
    int4_kv_rht: bool = True

    @classmethod
    def from_env(cls) -> RdnaAttnConfig:
        gqa_mode = (
            os.environ.get("VLLM_FA_RDNA2_GQA_MODE", "subgroup").strip().lower()
            or "subgroup"
        )
        return cls(
            gqa_mode=gqa_mode,
            split_decode=_env_flag("VLLM_FA_RDNA2_SPLIT_DECODE", True),
            verify_full_graph=_env_flag("VLLM_FA_RDNA2_VERIFY_FULL_GRAPH", True),
            unfused_prefill=unfused_prefill.config_from_env(),
            int4_kv_rht=int4_kv_rht_enabled(),
        )


def _gqa_mode() -> str:
    return RdnaAttnConfig.from_env().gqa_mode


def _split_decode_enabled() -> bool:
    return RdnaAttnConfig.from_env().split_decode


_fa_rdna2_module = None


def _get_fa_rdna2_module():
    global _fa_rdna2_module
    if _fa_rdna2_module is None:
        from vllm.v1.attention.ops import fa_rdna2_backend as _m

        _fa_rdna2_module = _m
    return _fa_rdna2_module


def _int4_fp16_cache_view(
    kv_cache: torch.Tensor, num_kv_heads: int, head_size: int
) -> torch.Tensor:
    """Alias the RDNA_ATTN packed cache as [2, pages, slots, heads, record]."""
    return int4_fp16_cache_view(kv_cache, num_kv_heads, head_size)


def _int4_fp16_read_views(
    cache: torch.Tensor, head_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return [pages, heads, slots, payload/scale] aliases, preserving strides."""
    return int4_fp16_read_views(cache, head_size)


def _reinterpret_v_to_5d(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    head_size: int,
) -> torch.Tensor:
    """Reinterpret 4D V ([nb, h, D, bs]) as 5D [nb, h, D/x, bs, x].

    reshape_and_cache writes K packed (x-innermost per (d/x, slot)) but V
    unpacked (slot-innermost per d). The 5D V view must carry the UNPACKED
    strides (..., x*bs, 1, bs), not the packed (..., x*bs, x, 1) a plain
    .view() would produce. Split D into (D/x, x) while slot is still
    innermost, then permute slot back to dim 3.
    """
    if (
        value_cache.dim() == 4
        and key_cache.dim() == 5
        and head_size in _SUPPORTED_HEAD_SIZES
    ):
        num_blocks, h_kv, head_size_d, block_sz = value_cache.shape
        x_dim = key_cache.shape[4]
        if head_size_d % x_dim == 0:
            value_cache = value_cache.view(
                num_blocks, h_kv, head_size_d // x_dim, x_dim, block_sz
            ).permute(0, 1, 2, 4, 3)
    return value_cache


@dataclass
class RdnaAttentionMetadata:
    num_actual_tokens: int
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    # Decode-first split: the leading num_decodes requests (num_decode_tokens
    # tokens, including spec-decode verify rows and short extends) run the
    # split-K decode kernel, the rest a prefill kernel over
    # prefill_query_start_loc (rebased to the first prefill token).
    prefill_query_start_loc: torch.Tensor
    max_prefill_seq_len: int
    causal: bool = True
    num_decodes: int = 0
    num_decode_tokens: int = 0
    # None for single-token decode batches.
    decode_query_start_loc: torch.Tensor | None = None
    # Per-row query and KV lengths on the host, set only when the unfused
    # prefill path is enabled and a row has at least its min_q tokens.
    host_q_lens: list[int] | None = None
    host_kv_lens: list[int] | None = None


def _set_host_row_lens(
    meta: RdnaAttentionMetadata, cm: CommonAttentionMetadata
) -> None:
    """Copy the per-row lengths of a prefill step to the host (no GPU sync).

    ``seq_lens_cpu_upper_bound`` is exact for prefill rows, the only rows the
    unfused path takes (it is optimistic for async-spec decode rows).
    """
    upper = cm.seq_lens_cpu_upper_bound
    if upper is None:
        return
    n = cm.num_reqs
    qsl = cm.query_start_loc_cpu
    meta.host_q_lens = (qsl[1 : n + 1] - qsl[:n]).tolist()
    meta.host_kv_lens = upper[:n].tolist()


class RdnaAttentionMetadataBuilder(AttentionMetadataBuilder[RdnaAttentionMetadata]):
    # MTP-verify batches are uniform (every seq drafts decode_width tokens),
    # so they can be captured and replayed in FULL graphs. The draft decode
    # metadata updates in place between speculative steps (skip the rebuild).
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_draft_decode_metadata_update = True
    _unfused_min_q: int = 0

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._config = RdnaAttnConfig.from_env()
        self._unfused_min_q = (
            self._config.unfused_prefill.min_q
            if self._config.unfused_prefill is not None
            else 0
        )
        if self._config.split_decode:
            self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> AttentionCGSupport:
        cfg = RdnaAttnConfig.from_env()
        if cfg.split_decode and cfg.verify_full_graph:
            return AttentionCGSupport.UNIFORM_BATCH
        return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> RdnaAttentionMetadata:
        cm = common_attn_metadata
        causal = cm.causal
        if isinstance(causal, torch.Tensor):
            causal = bool(causal.all())
        meta = RdnaAttentionMetadata(
            num_actual_tokens=cm.num_actual_tokens,
            max_query_len=cm.max_query_len,
            query_start_loc=cm.query_start_loc,
            max_seq_len=cm.max_seq_len,
            seq_lens=cm.seq_lens,
            block_table=cm.block_table_tensor,
            slot_mapping=cm.slot_mapping,
            causal=causal,
            prefill_query_start_loc=cm.query_start_loc,
            max_prefill_seq_len=cm.max_seq_len,
        )
        if self._unfused_min_q and cm.max_query_len >= self._unfused_min_q:
            _set_host_row_lens(meta, cm)
        if cm.max_query_len <= 1:
            meta.num_decodes = cm.num_reqs
            meta.num_decode_tokens = cm.num_actual_tokens
            return meta
        if self.reorder_batch_threshold is None or not causal:
            return meta
        nd, _, nd_tok, _ = split_decodes_and_prefills(
            cm, decode_threshold=self.reorder_batch_threshold
        )
        if nd_tok == 0:
            return meta
        meta.num_decodes = nd
        meta.num_decode_tokens = nd_tok
        meta.decode_query_start_loc = cm.query_start_loc[: nd + 1]
        if nd < cm.num_reqs:
            meta.prefill_query_start_loc = cm.query_start_loc[nd:] - nd_tok
            upper = cm.seq_lens_cpu_upper_bound
            if upper is not None and upper.shape[0] > nd:
                meta.max_prefill_seq_len = int(upper[nd:].max())
        return meta

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> RdnaAttentionMetadata:
        attn_metadata = self.build(0, common_attn_metadata)
        attn_metadata.seq_lens.fill_(1)
        common_attn_metadata.query_start_loc.zero_()
        return attn_metadata

    def update_draft_decode_metadata(self, _metadata: RdnaAttentionMetadata) -> None:
        # Draft decode steps (one query per request) advance seq_lens,
        # slot_mapping and block_table in the persistent common buffers that
        # the metadata already references, so there is nothing to refresh.
        # max_seq_len is only read by the prefill kernels, never by the
        # split-K decode path the draft steps use.
        pass


class RdnaAttentionImpl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: int | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        if head_size not in _SUPPORTED_HEAD_SIZES:
            raise NotImplementedError(
                f"RDNA_ATTN: head_size={head_size} not in {_SUPPORTED_HEAD_SIZES}"
            )
        # The FA-RDNA2 kernels have no soft-cap or ALiBi term; fail instead
        # of silently computing plain softmax attention.
        if logits_soft_cap:
            raise NotImplementedError("RDNA_ATTN: logits_soft_cap is not supported")
        if alibi_slopes is not None:
            raise NotImplementedError("RDNA_ATTN: ALiBi is not supported")
        self._is_int4_fp16 = kv_cache_dtype == "int4_fp16_block"
        self._is_int8_fp16 = kv_cache_dtype == "int8_fp16_block"
        self._is_packed_fp16 = self._is_int4_fp16 or self._is_int8_fp16
        if self._is_packed_fp16:
            if not is_available():
                raise NotImplementedError(f"{kv_cache_dtype} requires native RDNA2 FA")
            if attn_type != AttentionType.DECODER or sinks is not None:
                raise NotImplementedError(
                    f"{kv_cache_dtype} requires causal decoder attention without sinks"
                )
            if kv_sharing_target_layer_name is not None:
                raise NotImplementedError(
                    f"{kv_cache_dtype} cross-layer KV sharing is not supported"
                )
            if num_kv_heads <= 0 or num_heads % num_kv_heads:
                raise ValueError(f"{kv_cache_dtype} requires integral GQA groups")
            avail_fn = (
                _get_fa_rdna2_module().int4_fp16_kernels_available
                if self._is_int4_fp16
                else _get_fa_rdna2_module().int8_fp16_kernels_available
            )
            if not avail_fn():
                raise RuntimeError(
                    f"{kv_cache_dtype} native ops are missing; "
                    "rebuild the ROCm extension"
                )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.attn_type = attn_type
        self.kv_cache_dtype = kv_cache_dtype
        self.logits_soft_cap = logits_soft_cap
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.sinks = sinks
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self._config = RdnaAttnConfig.from_env()
        # Opt-in: long prefill chunks as rocBLAS GEMMs (VLLM_FA_RDNA2_UNFUSED_PREFILL).
        self._unfused = (
            self._config.unfused_prefill
            if head_size in _UNFUSED_HEAD_SIZES and not self._is_packed_fp16
            else None
        )
        if self._unfused is not None:
            logger.info_once(
                "RDNA_ATTN: unfused prefill attention enabled (query rows >= %d, "
                "scratch <= %d MiB, query block <= %d rows); the flash kernel "
                "keeps decode, verify, short chunks and sequences above the "
                "scratch bound",
                self._unfused.min_q,
                self._unfused.scratch_bytes >> 20,
                self._unfused.max_qblock,
            )

    def _can_run_fa_rdna2(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
    ) -> bool:
        if not is_available():
            return False
        if query.dtype not in (torch.float16, torch.bfloat16):
            return False
        if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
            return False
        if key_cache.dim() != 5 or value_cache.dim() != 5:
            return False
        if get_kv_quant_mode(self.kv_cache_dtype) != KVQuantMode.NONE:
            return False
        num_q_heads = query.shape[1] if query.dim() >= 2 else 0
        num_kv_heads = key_cache.shape[1] if key_cache.dim() >= 2 else 0
        return not (
            num_q_heads > 0 and num_kv_heads > 0 and num_q_heads % num_kv_heads != 0
        )

    def _dispatch_decode_prefill_split(
        self,
        q: torch.Tensor,
        dst: torch.Tensor,
        attn_metadata: RdnaAttentionMetadata,
        *,
        max_split_decode_rows: int | None,
        run_decode: Callable[
            [
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor,
            ],
            None,
        ],
        run_prefill: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int],
            None,
        ],
    ) -> None:
        num_tokens = attn_metadata.num_actual_tokens
        if attn_metadata.max_query_len <= 1:
            run_decode(
                q,
                attn_metadata.block_table,
                attn_metadata.seq_lens,
                attn_metadata.query_start_loc,
                dst,
            )
            return
        nd = attn_metadata.num_decodes
        nd_tok = attn_metadata.num_decode_tokens
        if nd_tok and (
            max_split_decode_rows is None
            or nd_tok * self.num_heads <= max_split_decode_rows
        ):
            run_decode(
                q[:nd_tok],
                attn_metadata.block_table[:nd],
                attn_metadata.seq_lens[:nd],
                attn_metadata.decode_query_start_loc,
                dst[:nd_tok],
            )
            if nd_tok < num_tokens:
                run_prefill(
                    q[nd_tok:],
                    attn_metadata.block_table[nd:],
                    attn_metadata.prefill_query_start_loc,
                    attn_metadata.seq_lens[nd:],
                    dst[nd_tok:],
                    nd,
                )
            return
        run_prefill(
            q,
            attn_metadata.block_table,
            attn_metadata.query_start_loc,
            attn_metadata.seq_lens,
            dst,
            0,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: RdnaAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return output.fill_(0)

        if self._is_packed_fp16:
            if output_scale is not None or output_block_scale is not None:
                raise NotImplementedError(
                    f"{self.kv_cache_dtype} fused output quantization is not supported"
                )
            return self._forward_packed_fp16(query, kv_cache, attn_metadata, output)

        key_cache, value_cache = PagedAttention.split_kv_cache(
            kv_cache.transpose(0, 1), self.num_kv_heads, self.head_size
        )
        value_cache = _reinterpret_v_to_5d(key_cache, value_cache, self.head_size)

        if not self._can_run_fa_rdna2(query, key_cache, value_cache):
            raise NotImplementedError(
                "RDNA_ATTN: outside FA-RDNA2 coverage (dtype/quant/layout); "
                "selector should have routed this layer to ROCM_ATTN."
            )

        num_actual_tokens = attn_metadata.num_actual_tokens
        max_seqlen_q = attn_metadata.max_query_len
        seqused_k = attn_metadata.seq_lens
        block_table = attn_metadata.block_table

        fa = _get_fa_rdna2_module()
        sliding_window = (
            self.sliding_window[0] + 1 if self.sliding_window[0] >= 0 else 0
        )
        paged_block_size = key_cache.shape[3]
        # The kernels index Q as a dense [N, H_q, D] tensor; models without
        # q-norm hand over a strided view into the fused qkv projection.
        q = query[:num_actual_tokens].contiguous()
        # The kernels write straight into the layer output (no copy kernel).
        out = output[:num_actual_tokens].view(
            num_actual_tokens, self.num_heads, self.head_size
        )
        dst = (
            out
            if out.is_contiguous()
            else torch.empty(out.shape, dtype=out.dtype, device=out.device)
        )

        if query.dtype == torch.bfloat16 or not attn_metadata.causal:
            # The GQA prefill kernel handles bf16 and symmetric non-causal
            # windows. Split-K decode and the other prefill kernels are fp16
            # causal paths; a single query still uses GQA prefill here.
            self._forward_prefill(
                q,
                key_cache,
                value_cache,
                block_table,
                attn_metadata.query_start_loc,
                seqused_k,
                attn_metadata.max_seq_len,
                paged_block_size,
                sliding_window,
                dst,
                causal=attn_metadata.causal,
            )
        elif (
            max_seqlen_q <= 1
            and hippihx_v1.enabled()
            and hippihx_v1.fa_fdot2_decode(
                query[:num_actual_tokens],
                key_cache,
                value_cache,
                block_table,
                seqused_k,
                out,
                block_size=paged_block_size,
                kv_splits=16,
                sliding_window=sliding_window,
                scale=self.scale,
            )
        ):
            return output
        else:

            def _run_fp16_decode(
                q_part: torch.Tensor,
                bt_part: torch.Tensor,
                seq_part: torch.Tensor,
                cu_query: torch.Tensor | None,
                target: torch.Tensor,
            ) -> None:
                # kv_splits=16: higher CU occupancy at small decoded token counts.
                fa.fa_rdna2_decode_paged(
                    q_part,
                    key_cache,
                    value_cache,
                    bt_part,
                    seq_part,
                    paged_block_size,
                    kv_splits=16,
                    sliding_window=sliding_window,
                    scale=self.scale,
                    out=target,
                    cu_query_lens=None if max_seqlen_q <= 1 else cu_query,
                )

            def _run_fp16_prefill(
                q_part: torch.Tensor,
                bt_part: torch.Tensor,
                cu_q: torch.Tensor,
                seq_part: torch.Tensor,
                target: torch.Tensor,
                first_row: int,
            ) -> None:
                max_k = (
                    attn_metadata.max_prefill_seq_len
                    if first_row > 0
                    else attn_metadata.max_seq_len
                )
                self._forward_prefill(
                    q_part,
                    key_cache,
                    value_cache,
                    bt_part,
                    cu_q,
                    seq_part,
                    max_k,
                    paged_block_size,
                    sliding_window,
                    target,
                    host_rows=self._host_rows(attn_metadata, first_row),
                )

            self._dispatch_decode_prefill_split(
                q,
                dst,
                attn_metadata,
                max_split_decode_rows=_SPLIT_DECODE_MAX_ROWS,
                run_decode=_run_fp16_decode,
                run_prefill=_run_fp16_prefill,
            )

        if dst is not out:
            out.copy_(dst)
        return output

    def _forward_int4_fp16(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        metadata: RdnaAttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        return self._forward_packed_fp16(query, kv_cache, metadata, output)

    def _forward_packed_fp16(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        metadata: RdnaAttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        if query.dtype != torch.float16 or output.dtype != torch.float16:
            raise NotImplementedError(
                f"{self.kv_cache_dtype} requires FP16 queries and output"
            )
        if not metadata.causal:
            raise NotImplementedError(
                f"{self.kv_cache_dtype} requires causal attention"
            )
        num_tokens = metadata.num_actual_tokens
        if num_tokens == 0:
            return output
        if self._is_int4_fp16:
            cache = _int4_fp16_cache_view(kv_cache, self.num_kv_heads, self.head_size)
            key, value, k_scale, v_scale = _int4_fp16_read_views(cache, self.head_size)
        else:
            cache = int8_fp16_cache_view(kv_cache, self.num_kv_heads, self.head_size)
            key, value, k_scale, v_scale = int8_fp16_read_views(cache, self.head_size)
        block_size = cache.shape[2]
        q = query[:num_tokens].contiguous()
        out = output[:num_tokens].view(num_tokens, self.num_heads, self.head_size)
        dst = (
            out
            if out.is_contiguous()
            else torch.empty(out.shape, dtype=out.dtype, device=out.device)
        )
        sliding_window = (
            self.sliding_window[0] + 1 if self.sliding_window[0] >= 0 else 0
        )
        fa = _get_fa_rdna2_module()
        attn_fn = (
            fa.fa_rdna2_paged_int4_fp16_block
            if self._is_int4_fp16
            else fa.fa_rdna2_paged_int8_fp16_block
        )
        extra_kwargs = (
            {"use_rht": self._config.int4_kv_rht} if self._is_int4_fp16 else {}
        )

        if (
            metadata.max_query_len > 1
            and metadata.num_decode_tokens
            and metadata.decode_query_start_loc is None
        ):
            raise ValueError(f"{self.kv_cache_dtype} decode query ranges are missing")

        def run(q_part, table, cu_query, seq_lens, decode, target):
            attn_fn(
                q_part,
                key,
                value,
                k_scale,
                v_scale,
                table,
                cu_query,
                seq_lens,
                block_size,
                kv_splits=16 if decode else 1,
                sliding_window=sliding_window,
                scale=self.scale,
                decode=decode,
                out=target,
                **extra_kwargs,
            )

        # Packed INT4/INT8 keep max_split_decode_rows=None (no row-count gate)
        # so split-K decode continues across all decode batches.
        self._dispatch_decode_prefill_split(
            q,
            dst,
            metadata,
            max_split_decode_rows=None,
            run_decode=lambda qp, bt, sl, cu, tgt: run(qp, bt, cu, sl, True, tgt),
            run_prefill=lambda qp, bt, cu, sl, tgt, _row: run(
                qp, bt, cu, sl, False, tgt
            ),
        )
        if dst is not out:
            out.copy_(dst)
        return output

    def _host_rows(
        self, meta: RdnaAttentionMetadata, first_row: int
    ) -> tuple[list[int], list[int]] | None:
        if (
            self._unfused is None
            or meta.host_q_lens is None
            or meta.host_kv_lens is None
        ):
            return None
        return meta.host_q_lens[first_row:], meta.host_kv_lens[first_row:]

    def _forward_prefill(
        self,
        q: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        block_table: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        seqused_k: torch.Tensor,
        max_seqlen_k: int,
        paged_block_size: int,
        sliding_window: int,
        dst: torch.Tensor,
        causal: bool = True,
        host_rows: tuple[list[int], list[int]] | None = None,
    ) -> None:
        if (
            host_rows is not None
            and self._unfused is not None
            and causal
            and sliding_window == 0
            and q.dtype == torch.float16
            and key_cache.dtype == torch.float16
            and value_cache.dtype == torch.float16
            and self._forward_prefill_unfused(
                q,
                key_cache,
                value_cache,
                block_table,
                cu_seqlens_q,
                seqused_k,
                max_seqlen_k,
                paged_block_size,
                dst,
                host_rows,
            )
        ):
            return
        self._forward_prefill_kernels(
            q,
            key_cache,
            value_cache,
            block_table,
            cu_seqlens_q,
            seqused_k,
            max_seqlen_k,
            paged_block_size,
            sliding_window,
            dst,
            causal=causal,
        )

    def _forward_prefill_unfused(
        self,
        q: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        block_table: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        seqused_k: torch.Tensor,
        max_seqlen_k: int,
        paged_block_size: int,
        dst: torch.Tensor,
        host_rows: tuple[list[int], list[int]],
    ) -> bool:
        """Long rows as GEMMs, the rest through the flash kernel.

        Returns False without touching ``dst`` when no row qualifies (or the
        host lengths do not describe this call), and after an out-of-memory
        error, which also turns the path off: the caller then runs the flash
        kernel over the whole call.
        """
        cfg = self._unfused
        assert cfg is not None
        q_lens, kv_lens = host_rows
        if len(q_lens) != seqused_k.size(0) or sum(q_lens) != q.size(0):
            return False
        group = self.num_heads // self.num_kv_heads
        plans = [
            unfused_prefill.plan_query_block(
                n,
                s,
                group,
                self.num_kv_heads,
                self.head_size,
                cfg.scratch_bytes,
                cfg.max_qblock,
            )
            if n >= cfg.min_q
            else 0
            for n, s in zip(q_lens, kv_lens)
        ]
        if not any(plans):
            return False
        try:
            tok = 0
            i = 0
            while i < len(q_lens):
                if plans[i]:
                    n = q_lens[i]
                    unfused_prefill.unfused_paged_prefill(
                        q[tok : tok + n],
                        key_cache,
                        value_cache,
                        block_table[i],
                        kv_lens[i],
                        self.scale,
                        dst[tok : tok + n],
                        plans[i],
                    )
                    tok += n
                    i += 1
                    continue
                # A run of rows that stay on the flash kernel.
                j, end = i, tok
                while j < len(q_lens) and not plans[j]:
                    end += q_lens[j]
                    j += 1
                if end > tok:
                    self._forward_prefill_kernels(
                        q[tok:end],
                        key_cache,
                        value_cache,
                        block_table[i:j],
                        cu_seqlens_q[i : j + 1] - cu_seqlens_q[i],
                        seqused_k[i:j],
                        max_seqlen_k,
                        paged_block_size,
                        0,
                        dst[tok:end],
                    )
                tok, i = end, j
        except torch.OutOfMemoryError:
            logger.warning_once(
                "RDNA_ATTN: unfused prefill ran out of memory; falling back to "
                "the flash kernel for the rest of the run (lower "
                "VLLM_FA_RDNA2_UNFUSED_PREFILL_SCRATCH_MB)"
            )
            self._unfused = None
            return False
        logger.info_once("RDNA_ATTN: unfused prefill attention is serving long chunks")
        return True

    def _forward_prefill_legacy(
        self,
        q: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        block_table: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        seqused_k: torch.Tensor,
        max_seqlen_k: int,
        paged_block_size: int,
        sliding_window: int,
        dst: torch.Tensor,
    ) -> None:
        fa = _get_fa_rdna2_module()
        num_seqs = seqused_k.size(0)
        kv_splits = min(8, (max_seqlen_k + 1023) // 1024)
        if max_seqlen_k < 4096 and self.head_size == 128:
            fa.fa_rdna2_prefill_paged_varlen_short(
                q,
                key_cache,
                value_cache,
                block_table,
                cu_seqlens_q,
                seqused_k,
                paged_block_size,
                causal=True,
                sliding_window=sliding_window,
                scale=self.scale,
                out=dst,
            )
        elif kv_splits >= 2 and num_seqs <= 4 and self.num_heads * kv_splits >= 64:
            fa.fa_rdna2_prefill_paged_varlen_splitk(
                q,
                key_cache,
                value_cache,
                block_table,
                cu_seqlens_q,
                seqused_k,
                paged_block_size,
                causal=True,
                kv_splits=kv_splits,
                sliding_window=sliding_window,
                scale=self.scale,
                out=dst,
            )
        else:
            fa.fa_rdna2_prefill_paged_varlen(
                q,
                key_cache,
                value_cache,
                block_table,
                cu_seqlens_q,
                seqused_k,
                paged_block_size,
                causal=True,
                sliding_window=sliding_window,
                scale=self.scale,
                out=dst,
            )

    def _forward_prefill_kernels(
        self,
        q: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        block_table: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        seqused_k: torch.Tensor,
        max_seqlen_k: int,
        paged_block_size: int,
        sliding_window: int,
        dst: torch.Tensor,
        causal: bool = True,
    ) -> None:
        if (
            self.num_kv_heads
            and self.num_heads % self.num_kv_heads == 0
            and (
                self._config.gqa_mode == "subgroup"
                or q.dtype == torch.bfloat16
                or not causal
            )
        ):
            _get_fa_rdna2_module().fa_rdna2_prefill_paged_varlen_gqa(
                q,
                key_cache,
                value_cache,
                block_table,
                cu_seqlens_q,
                seqused_k,
                paged_block_size,
                causal=causal,
                sliding_window=sliding_window,
                scale=self.scale,
                out=dst,
            )
            return
        self._forward_prefill_legacy(
            q,
            key_cache,
            value_cache,
            block_table,
            cu_seqlens_q,
            seqused_k,
            max_seqlen_k,
            paged_block_size,
            sliding_window,
            dst,
        )

    forward_includes_kv_cache_update: bool = False

    @eager_break_during_capture
    def do_kv_cache_update(
        self,
        layer: AttentionLayer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ):
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            return
        if self._is_int4_fp16:
            cache = _int4_fp16_cache_view(kv_cache, self.num_kv_heads, self.head_size)
            _get_fa_rdna2_module().reshape_and_cache_int4_fp16_rdna2(
                key, value, cache, slot_mapping, use_rht=self._config.int4_kv_rht
            )
            return
        if self._is_int8_fp16:
            cache = int8_fp16_cache_view(kv_cache, self.num_kv_heads, self.head_size)
            _get_fa_rdna2_module().reshape_and_cache_int8_fp16_rdna2(
                key, value, cache, slot_mapping
            )
            return
        key_cache, value_cache = PagedAttention.split_kv_cache(
            kv_cache.transpose(0, 1), self.num_kv_heads, self.head_size
        )
        block_size = value_cache.shape[3]
        if block_size in (16, 32) and has_native_kv_cache_layout(
            key_cache, value_cache
        ):
            PagedAttention.write_to_paged_cache(
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
                False,  # interleaved_v: the RDNA backend uses the plain V layout
            )
        else:
            # The native writer assumes densely packed blocks and corrupts
            # stride-padded hybrid layouts (Qwen3.5 GDN block sizes).
            # gfx1030: prefer our HIP flash writer over the Triton one (the
            # Triton flash at world_size=4 writes KV the attention misreads).
            if (
                hasattr(torch.ops, "_rocm_C")
                and hasattr(torch.ops._rocm_C, "reshape_and_cache_flash_rdna2")
                and key.dtype == torch.float16
                and value.dtype == torch.float16
                and key_cache.dim() == 5
                and value_cache.dim() == 4
            ):
                torch.ops._rocm_C.reshape_and_cache_flash_rdna2(
                    key, value, key_cache, value_cache, slot_mapping
                )
            else:
                triton_reshape_and_cache_flash(
                    key,
                    value,
                    key_cache,
                    value_cache,
                    slot_mapping,
                    self.kv_cache_dtype,
                    layer._k_scale,
                    layer._v_scale,
                )


class RdnaAttentionBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "int4_fp16_block",
        "int8_fp16_block",
    ]

    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_name() -> str:
        return "RDNA_ATTN"

    @staticmethod
    def get_impl_cls() -> type[AttentionImpl]:
        return RdnaAttentionImpl

    @staticmethod
    def get_builder_cls():
        return RdnaAttentionMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        # The FA-RDNA2 kernels take block_size as a runtime argument;
        # vectorized loads prefer % 8 == 0 but any positive size works.
        return [MultipleOf(1)]

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return list(_SUPPORTED_HEAD_SIZES)

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability) -> bool:
        return _on_gfx10x()

    @classmethod
    def validate_configuration(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        use_per_head_quant_scales: bool,
        device_capability: DeviceCapability,
        attn_type: str,
        has_sliding_window: bool = False,
        use_non_causal: bool = False,
        use_batch_invariant: bool = False,
        use_kv_connector: bool = False,
        use_pcp: bool = False,
        use_adaptive_verification: bool = False,
        use_dcp: bool = False,
        use_rswa: bool = False,
    ) -> list[str]:
        invalid_reasons = super().validate_configuration(
            head_size=head_size,
            dtype=dtype,
            kv_cache_dtype=kv_cache_dtype,
            block_size=block_size,
            use_mla=use_mla,
            has_sink=has_sink,
            use_sparse=use_sparse,
            use_mm_prefix=use_mm_prefix,
            use_per_head_quant_scales=use_per_head_quant_scales,
            device_capability=device_capability,
            attn_type=attn_type,
            has_sliding_window=has_sliding_window,
            use_non_causal=use_non_causal,
            use_batch_invariant=use_batch_invariant,
            use_kv_connector=use_kv_connector,
            use_pcp=use_pcp,
            use_adaptive_verification=use_adaptive_verification,
            use_dcp=use_dcp,
            use_rswa=use_rswa,
        )
        # The packed INT4/INT8 caches store FP16 block scales, so dequantized
        # values are FP16 by construction: a BF16 model cannot read them back
        # without changing the stored scale semantics.
        if (
            kv_cache_dtype in ("int4_fp16_block", "int8_fp16_block")
            and dtype != torch.float16
        ):
            invalid_reasons.append(f"{kv_cache_dtype} requires an FP16 model dtype")
        return invalid_reasons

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
                or spec.head_size not in _SUPPORTED_HEAD_SIZES
                or spec.head_size_v != spec.head_size
            ):
                raise ValueError(f"{label} requires equal K/V head sizes 128 or 256")
            content = spec.num_kv_heads * record_bytes_fn(spec.head_size)
            if spec.state_content_bytes is not None:
                if spec.num_head_slots != 2 or spec.state_content_bytes != content:
                    raise ValueError(f"incompatible {label} cache specification")
                return spec
            return replace(spec, num_head_slots=2, state_content_bytes=content)
        # K/V as two head groups so split_kv_cache's x-packed views are
        # view-expressible (mirrors RocmAttentionBackend; without this the
        # framework allocates interleaved K/V and the views fail).
        if spec.state_content_bytes is not None:
            return spec
        assert spec.head_size == spec.head_size_v
        return replace(
            spec,
            num_head_slots=2,
            state_content_bytes=spec.num_kv_heads
            * spec.head_size
            * get_dtype_size(spec.dtype),
        )

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # The HIP kernels and stride-aware cache writer support a padded block
        # stride. BLHNC lets hybrid models pack QSA side-caches beside each
        # attention page without changing the per-layer [B, H, N, C] view.
        return (KVCacheLayout.LHBNC, KVCacheLayout.LBHNC, KVCacheLayout.BLHNC)


if is_available():
    try:
        _get_fa_rdna2_module()
    except Exception as exc:
        logger.debug("RDNA_ATTN pre-warm skipped: %s", exc)

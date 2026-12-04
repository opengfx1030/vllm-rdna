# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend for GatedDeltaNet attention."""

import math
import os
from dataclasses import dataclass, replace
from typing import Literal

import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointBuilder,
    MambaPrefillCheckpointMetadata,
)
from vllm.platforms.rdna import on_rdna2_hip, on_rdna_family
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    max_decode_query_len,
)
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    compute_causal_conv1d_metadata,
    mamba_get_block_table_tensor,
    split_decodes_and_prefills,
)
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

# Mixed spec + prefill steps slice the two token groups when their requests are
# contiguous; VLLM_GDN_SPEC_ROW_SLICE=0 gathers them with index_select (A/B).
_SPEC_ROW_SLICE = os.environ.get("VLLM_GDN_SPEC_ROW_SLICE", "1") != "0"

# GDN kernels treat index 0 as NULL_BLOCK_ID, so arena slot 0 is unused and
# live decode rows occupy 1..num. Arenas are therefore (max_bs + 1, *shape).
GDN_ARENA_NULL_SLOT = 0

logger = init_logger(__name__)

# The layer switches that make `_rdna_strided_decode_inputs` true
# (qwen_gdn_linear_attn.py): the in-place decode was validated with all of them on.
_STRIDED_DECODE_ENVS = (
    "VLLM_RDNA_GDN_OPAQUE",
    "VLLM_GDN_DECODE_RDNA2",
    "VLLM_GDN_STRIDED_INPUTS",
)


def _gdn_decode_rdna2_loaded() -> bool:
    return hasattr(torch.ops, "_rocm_C") and hasattr(
        torch.ops._rocm_C, "gdn_decode_rdna2"
    )


def gdn_decode_inplace_enabled(vllm_config: VllmConfig) -> bool:
    """``VLLM_RDNA_GDN_DECODE_INPLACE=1``: decode-only batches run on the paged
    GDN state in place instead of through the per-layer state arenas.

    The arenas exist because the FULL-graph decode kernels once read stale or
    ephemeral block-table views (a captured graph replays the address it was
    captured with). ``build()`` now stages the slot indices in static buffers
    (as upstream's CUDA FULL graphs do), which is all the graph needs, and the
    kernels already index the paged state: ``gdn_decode_rdna2`` and the Triton
    conv update skip NULL slots (zero output row, no state access). So the
    gather/scatter copies the arenas cost per layer are dead weight.

    Only the validated envelope: the gfx10x HIP kernels, an fp16 model, the HIP
    GDN decode with strided inputs (``_rdna_strided_decode_inputs``) and the
    Triton conv update (the HIP conv update runs a NULL slot as an ordinary
    line, harmless in a private arena but a write into the paged cache's null
    block), and not LeapQuant state, whose kernels were validated against the
    arenas. Anything else keeps the arenas.
    """
    if os.environ.get("VLLM_RDNA_GDN_DECODE_INPLACE", "0") != "1":
        return False
    if not on_rdna2_hip():
        reason = "it needs the gfx10x HIP kernels (VLLM_RDNA_ALL_HIP=1)"
    elif vllm_config.model_config.dtype != torch.float16:
        reason = "it needs an fp16 model"
    elif os.environ.get("VLLM_CAUSAL_CONV1D_RDNA2_UPDATE", "1") != "0":
        reason = "it needs VLLM_CAUSAL_CONV1D_RDNA2_UPDATE=0 (Triton conv update)"
    elif any(os.environ.get(name, "1") == "0" for name in _STRIDED_DECODE_ENVS):
        reason = (
            "it needs the HIP decode with strided inputs, none of "
            + ", ".join(_STRIDED_DECODE_ENVS)
            + " may be 0"
        )
    elif not _gdn_decode_rdna2_loaded():
        reason = "the gdn_decode_rdna2 op is not built"
    elif vllm_config.cache_config.replayssm_state_dtype == "leapquant":
        reason = "it does not cover LeapQuant state"
    else:
        return True
    logger.warning_once(
        "VLLM_RDNA_GDN_DECODE_INPLACE=1 ignored, the GDN decode keeps its "
        "state arenas: %s",
        reason,
    )
    return False


def gdn_decode_arena_max_bs(vllm_config: VllmConfig, num_spec: int = 0) -> int:
    """Batch size for GDN cudagraph state arenas and static index buffers.

    Sized to the scheduler's decode batch (max_num_seqs * (num_spec + 1)). A
    decode-only batch, the only kind whose state goes through the arenas,
    never has more rows than that, whatever the capture sizes: capture sizes
    above it are mixed/prefill PIECEWISE graphs. Sizing by the largest capture
    size instead allocated (2049, *ssm_shape) fp32 per GDN layer once prefill
    sizes were captured (1.5 GiB per layer at 2048: OOM at load).
    """
    return vllm_config.scheduler_config.max_num_seqs * (num_spec + 1)


def alloc_gdn_state_arenas(
    max_bs: int,
    conv_shape: tuple[int, ...],
    ssm_shape: tuple[int, ...],
    conv_dtype: torch.dtype,
    ssm_dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Permanent conv/ssm arenas. Slot 0 is the NULL sentinel."""
    return (
        torch.zeros((max_bs + 1, *conv_shape), dtype=conv_dtype, device=device),
        torch.zeros((max_bs + 1, *ssm_shape), dtype=ssm_dtype, device=device),
    )


def gather_gdn_state_arenas(
    conv_cache: torch.Tensor,
    ssm_cache: torch.Tensor,
    conv_arena: torch.Tensor,
    ssm_arena: torch.Tensor,
    cache_slots: torch.Tensor,
    num: int,
) -> None:
    """Copy ``num`` paged slots into arena rows 1..num (synced)."""
    if num <= 0:
        return
    slots = cache_slots[:num]
    conv_arena[1 : num + 1].copy_(conv_cache[slots])
    ssm_arena[1 : num + 1].copy_(ssm_cache[slots])


def scatter_gdn_state_arenas(
    conv_cache: torch.Tensor,
    ssm_cache: torch.Tensor,
    conv_arena: torch.Tensor,
    ssm_arena: torch.Tensor,
    cache_slots: torch.Tensor,
    num: int,
) -> None:
    """Write arena rows 1..num back to the paged cache (synced)."""
    if num <= 0:
        return
    slots = cache_slots[:num].to(dtype=torch.int64)
    conv_cache.index_copy_(0, slots, conv_arena[1 : num + 1])
    ssm_cache.index_copy_(0, slots, ssm_arena[1 : num + 1])


def static_gdn_cache_slots(
    cache_slot_indices: torch.Tensor | None,
    is_static: bool,
) -> torch.Tensor:
    """Return the static slot buffer copied in ``build()`` before launch.

    Gather/scatter must not index through a fresh ``block_table[:, 0]`` view
    (that pointer changes per step and poisons a captured graph).
    """
    if cache_slot_indices is None or not is_static:
        raise RuntimeError(
            "GDN gather/scatter requires cache_slot_indices from the static "
            "buffer copied in GDNAttentionMetadataBuilder.build before "
            "graph launch"
        )
    return cache_slot_indices


def gdn_arenas_ready_for_capture(
    conv_arena: torch.Tensor | None,
    ssm_arena: torch.Tensor | None,
    capturing: bool,
) -> None:
    """Arenas must already exist when BeginCapture starts."""
    if capturing and (conv_arena is None or ssm_arena is None):
        raise RuntimeError(
            "GDN conv/ssm arenas must be allocated before CUDA graph capture"
        )


# FlashInfer's GDN prefill emits states every N tokens, N a multiple of its
# 64-token chunk, so checkpoint offsets must be multiples of 64.
FLASHINFER_GDN_CHECKPOINT_ALIGNMENT = 64


def plan_flashinfer_checkpoints(
    offsets: list[int], query_lens: list[int]
) -> tuple[int, list[int], list[int]]:
    """Lay out internal checkpoints as FlashInfer GDN prefill emits them.

    Args:
        offsets: Checkpoint offset into each checkpoint row's query, 0 for
            none. The last ``len(query_lens)`` rows are the prefill kernel's.
        query_lens: Query length of each sequence the prefill kernel runs.

    Returns:
        ``(every_n_tokens, cu_starts, rows)``: the stride shared by every
        checkpoint in the batch, cumulative per-sequence checkpoint counts,
        and the index of each checkpoint row's state among the emitted ones.

    """
    every_n_tokens = math.gcd(*offsets)
    cu_starts = [0]
    for query_len in query_lens:
        cu_starts.append(cu_starts[-1] + query_len // every_n_tokens)
    first = len(offsets) - len(query_lens)
    rows = [0] * len(offsets)
    for i, offset in enumerate(offsets[first:]):
        if offset:
            rows[first + i] = cu_starts[i] + offset // every_n_tokens - 1
    return every_n_tokens, cu_starts, rows


@dataclass
class GDNFlashInferCheckpointPlan:
    every_n_tokens: int
    num_checkpoints: int
    cu_starts: torch.Tensor
    # Per checkpoint row, its state among the ``num_checkpoints`` emitted.
    rows: torch.Tensor


class GDNAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "GDN_ATTN"

    @staticmethod
    def get_builder_cls() -> type["GDNAttentionMetadataBuilder"]:
        return GDNAttentionMetadataBuilder

    @classmethod
    def is_ssm(cls) -> bool:
        return True

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return True


@dataclass
class GDNAttentionMetadata:
    num_prefills: int
    num_prefill_tokens: int
    num_decodes: int
    num_decode_tokens: int
    num_spec_decodes: int
    num_spec_decode_tokens: int
    num_actual_tokens: int

    checkpoint: MambaPrefillCheckpointMetadata | None = None
    flashinfer_checkpoint_plan: GDNFlashInferCheckpointPlan | None = None
    has_initial_state: torch.Tensor | None = None

    spec_query_start_loc: torch.Tensor | None = None  # shape: [num_spec_decodes + 1,]
    non_spec_query_start_loc: torch.Tensor | None = (
        None  # shape: [batch - num_spec_decodes + 1,]
    )

    spec_state_indices_tensor: torch.Tensor | None = None  # shape: [batch, num_spec]
    non_spec_state_indices_tensor: torch.Tensor | None = (
        None  # shape: [batch - num_spec_decodes,]
    )
    spec_sequence_masks: torch.Tensor | None = None  # shape: [batch,]
    spec_sequence_masks_cpu: torch.Tensor | None = None  # shape: [batch,]
    spec_token_indx: torch.Tensor | None = None
    non_spec_token_indx: torch.Tensor | None = None
    # Set when the spec and the non-spec requests each form one contiguous run
    # of the batch: their tokens are then the row ranges [spec_token_start,
    # spec_token_start + num_spec_decode_tokens) and [non_spec_token_start,
    # non_spec_token_start + non-spec tokens), and layers slice them instead of
    # gathering with the index tensors. None: interleaved, or only one group.
    spec_token_start: int | None = None
    non_spec_token_start: int | None = None

    num_accepted_tokens: torch.Tensor | None = None  # shape: [batch,]
    uniform_spec_sequence_length: int | None = None  # None for ragged batches

    # Pre-computed FLA chunk metadata (avoids GPU->CPU sync in prepare_chunk_indices)
    chunk_indices: torch.Tensor | None = None
    chunk_offsets: torch.Tensor | None = None
    # Chunk-kernel inputs for prefill
    prefill_query_start_loc: torch.Tensor | None = None
    prefill_state_indices: torch.Tensor | None = None
    prefill_has_initial_state: torch.Tensor | None = None
    aiter_prefill_metadata: object | None = None

    # The following attributes are for triton implementation of causal_conv1d
    nums_dict: dict | None = None
    batch_ptr: torch.Tensor | None = None
    token_chunk_offset_ptr: torch.Tensor | None = None

    # Paged KV slot ids for gather/scatter into BS-sized state arenas.
    # When use_state_arenas is True, non_spec_state_indices_tensor holds
    # 1-based arena rows (slot 0 = NULL_BLOCK_ID) instead of cache block ids.
    # cache_slot_indices_is_static is True only when cache_slot_indices is a
    # view of cache_slot_indices_buf (blocking-copied in build(), not a
    # per-step block_table[:, 0] view).
    cache_slot_indices: torch.Tensor | None = None
    cache_slot_indices_is_static: bool = False
    use_state_arenas: bool = False


class GDNAttentionMetadataBuilder(AttentionMetadataBuilder[GDNAttentionMetadata]):
    kv_cache_spec: MambaSpec
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    @classmethod
    def get_varlen_cudagraph_max_query_len(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> int | None:
        del kv_cache_spec
        return max_decode_query_len(vllm_config)

    reorder_batch_threshold: int = 1

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.compilation_config = vllm_config.compilation_config
        self.speculative_config = vllm_config.speculative_config
        self.kv_cache_spec = kv_cache_spec
        self._adaptive_verification = bool(
            self.speculative_config
            and self.speculative_config.enable_adaptive_verification
        )
        self.checkpoint_builder = MambaPrefillCheckpointBuilder(
            vllm_config, kv_cache_spec
        )
        # Resolved lazily so decode-only metadata builds do not import the
        # Qwen GDN layer (which pulls ROCm at module import).
        self.gdn_prefill_backend: Literal[
            "triton",
            "flashinfer",
            "cutedsl",
            "rdna2",
            "aiter_flydsl",
            "sycl",
            "hip",
        ] = "triton"
        self._gdn_prefill_backend_resolved = False
        self.plan_flashinfer_checkpoints = False

        if self.speculative_config:
            assert self.speculative_config.num_speculative_tokens is not None
            self.num_spec: int = self.speculative_config.num_speculative_tokens
        else:
            self.num_spec = 0
        self.use_spec_decode: bool = self.num_spec > 0
        self._init_reorder_batch_threshold(1, self.use_spec_decode)

        mode = self.compilation_config.cudagraph_mode
        self.use_full_cuda_graph: bool = mode is not None and mode.has_full_cudagraphs()
        # RDNA: static copies + state arenas run for both FULL and PIECEWISE.
        self._rdna_state_arenas = on_rdna_family()
        self.use_static_state_buffers: bool = (
            self._rdna_state_arenas and mode is not None and bool(mode)
        )
        # VLLM_RDNA_GDN_DECODE_INPLACE=1: decode-only batches index the paged
        # state in place (slot indices staged in non_spec_state_indices_tensor
        # below), with no per-layer state arenas. Not isinstance: subclasses
        # (KDA) keep their own metadata.
        self._decode_inplace: bool = (
            self.use_static_state_buffers
            and type(self) is GDNAttentionMetadataBuilder
            and gdn_decode_inplace_enabled(vllm_config)
        )

        self.decode_cudagraph_max_bs: int = gdn_decode_arena_max_bs(
            vllm_config, self.num_spec
        )
        # update_block_table() keeps the source group's batch-level FULL graph
        # buffers, so only MRV2, which also reuses metadata at capture, may use
        # it. It does not re-stage the decode state arenas / cache-slot indices
        # that build() fills when static state buffers are on, so every group
        # builds its own metadata in that case.
        self.supports_update_block_table = (
            device.type in ("cuda", "xpu")
            and not self.use_static_state_buffers
            # Not isinstance: KDA's RecoverSSM/checkpoint metadata is per group.
            and type(self) is GDNAttentionMetadataBuilder
        )
        # Opts into MRV2's aligned-index precompute (when supports_update_block_table
        # is enabled, or transiently per ubatch under RDNA prefill DBO).
        self.mamba_aligned_state_indices: torch.Tensor | None = None

        self.spec_state_indices_tensor: torch.Tensor = torch.zeros(
            (self.decode_cudagraph_max_bs, self.num_spec + 1),
            dtype=torch.int32,
            device=device,
        )
        self.non_spec_state_indices_tensor: torch.Tensor = torch.zeros(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.int32,
            device=device,
        )
        self.cache_slot_indices_buf: torch.Tensor = torch.zeros(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.int32,
            device=device,
        )
        self.arena_state_indices: torch.Tensor = torch.zeros(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.int32,
            device=device,
        )
        self._arena_index_src: torch.Tensor = torch.arange(
            1,
            self.decode_cudagraph_max_bs + 1,
            dtype=torch.int32,
            device=device,
        )
        self.block_table_buf: torch.Tensor = torch.zeros(
            (self.decode_cudagraph_max_bs, self.num_spec + 1),
            dtype=torch.int32,
            device=device,
        )
        self.spec_sequence_masks: torch.Tensor = torch.zeros(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.bool,
            device=device,
        )
        self.spec_token_indx: torch.Tensor = torch.zeros(
            (self.decode_cudagraph_max_bs * (self.num_spec + 1),),
            dtype=torch.int32,
            device=device,
        )
        self.non_spec_token_indx: torch.Tensor = torch.zeros(
            (self.decode_cudagraph_max_bs * (self.num_spec + 1),),
            dtype=torch.int32,
            device=device,
        )
        self.spec_query_start_loc: torch.Tensor = torch.zeros(
            (self.decode_cudagraph_max_bs + 1,),
            dtype=torch.int32,
            device=device,
        )
        self.non_spec_query_start_loc: torch.Tensor = torch.zeros(
            (self.decode_cudagraph_max_bs + 1,),
            dtype=torch.int32,
            device=device,
        )
        self.num_accepted_tokens: torch.Tensor = torch.zeros(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.int32,
            device=device,
        )

    def _ensure_gdn_prefill_backend(self) -> None:
        if self._gdn_prefill_backend_resolved:
            return
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            _resolve_gdn_prefill_backend,
        )

        _, self.gdn_prefill_backend = _resolve_gdn_prefill_backend(self.vllm_config)
        self._check_chunk_metadata_override(type(self), self.gdn_prefill_backend)
        # Only Qwen GDN opts in on FlashInfer; KDA exports its own checkpoints.
        checkpoint_alignment = self.kv_cache_spec.prefill_checkpoint_alignment
        self.plan_flashinfer_checkpoints = (
            self.gdn_prefill_backend == "flashinfer"
            and checkpoint_alignment is not None
            and checkpoint_alignment % FLASHINFER_GDN_CHECKPOINT_ALIGNMENT == 0
        )
        self._gdn_prefill_backend_resolved = True

    @staticmethod
    def _check_chunk_metadata_override(
        builder_cls: type["GDNAttentionMetadataBuilder"], backend: str
    ) -> None:
        """Reject a subclass whose chunk metadata the AITER path would skip.

        AITER brings its own varlen prefill metadata and never calls
        ``_build_chunk_metadata``, so a builder that overrides it would lose
        that override without a word. No in-tree subclass can get here --
        ``_resolve_gdn_prefill_backend`` only selects this backend for models
        with 128-dim GDN key and value heads, which the KDA builders are not --
        but a future one should be told rather than quietly ignored.
        """
        if backend != "aiter_flydsl":
            return
        if (
            builder_cls._build_chunk_metadata
            is GDNAttentionMetadataBuilder._build_chunk_metadata
        ):
            return
        raise RuntimeError(
            f"{builder_cls.__name__} builds its own FLA chunk metadata, which "
            "the 'aiter_flydsl' GDN prefill backend does not use. Select a "
            "different gdn_prefill_backend for this model."
        )

    def _build_chunk_metadata(
        self,
        prefill_query_start_loc: torch.Tensor,
        prefill_query_start_loc_cpu: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._ensure_gdn_prefill_backend()
        from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

        if self.gdn_prefill_backend == "cutedsl":
            from vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl import (
                prepare_metadata_cutedsl,
            )

            assert prefill_query_start_loc is not None
            assert prefill_query_start_loc_cpu is not None
            total_tokens = int(prefill_query_start_loc_cpu[-1].item())
            return prepare_metadata_cutedsl(
                prefill_query_start_loc,
                total_tokens,
                FLA_CHUNK_SIZE,
            )

        # Only prefill batches use FLA chunk ops.
        # Pre-compute on CPU and async-copy to GPU to avoid
        # GPU→CPU sync (.tolist()) in prepare_chunk_indices.
        from vllm.third_party.flash_linear_attention.ops.index import (
            prepare_chunk_indices,
            prepare_chunk_offsets,
        )

        assert prefill_query_start_loc_cpu is not None
        return (
            async_tensor_h2d(
                prepare_chunk_indices(prefill_query_start_loc_cpu, FLA_CHUNK_SIZE),
                dtype=torch.int32,
                device=device,
            ),
            async_tensor_h2d(
                prepare_chunk_offsets(prefill_query_start_loc_cpu, FLA_CHUNK_SIZE),
                dtype=torch.int32,
                device=device,
            ),
        )

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
    ) -> GDNAttentionMetadata:
        m = common_attn_metadata

        query_start_loc = m.query_start_loc
        query_start_loc_cpu = m.query_start_loc_cpu
        nums_dict, batch_ptr, token_chunk_offset_ptr = None, None, None
        aligned_state_indices = getattr(self, "mamba_aligned_state_indices", None)
        if aligned_state_indices is not None:
            block_table_tensor = aligned_state_indices[: m.num_reqs]
        else:
            block_table_tensor = mamba_get_block_table_tensor(
                m.block_table_tensor,
                m.seq_lens,
                self.kv_cache_spec,
                self.vllm_config.cache_config.mamba_cache_mode,
            )

        uniform_spec_sequence_length = None
        spec_sequence_masks_cpu: torch.Tensor | None = None
        spec_token_start: int | None = None
        non_spec_token_start: int | None = None
        if not self.use_spec_decode or num_decode_draft_tokens_cpu is None:
            spec_sequence_masks = None
            num_spec_decodes = 0
        else:
            spec_sequence_masks_cpu = num_decode_draft_tokens_cpu >= 0
            num_spec_decodes = spec_sequence_masks_cpu.sum().item()
            # A batch whose rows all drafted nothing still has to run the
            # speculative path: that is the only path that applies each row's
            # accepted-token offset to the recurrent state.
            if num_spec_decodes == 0:
                num_spec_decodes = 0
                spec_sequence_masks = None
                spec_sequence_masks_cpu = None
            else:
                spec_sequence_masks = async_tensor_h2d(
                    spec_sequence_masks_cpu, device=query_start_loc.device
                )

        if spec_sequence_masks is None:
            # V2 already excludes prefills from full decode graphs via
            # has_prefill. Classify first chunks as prefills to mask recycled
            # state; resumed one-token chunks can still use the decode kernels.
            assert m.seq_lens_cpu_upper_bound is not None
            query_lens_cpu = query_start_loc_cpu.diff()
            no_prior_state = (query_lens_cpu > 0) & (
                m.seq_lens_cpu_upper_bound <= query_lens_cpu
            )
            # Capture batches also have seq_len == query_len, but are not
            # prefills.
            if m.is_prefilling is not None:
                no_prior_state &= m.is_prefilling
            else:
                no_prior_state = torch.zeros_like(no_prior_state)
            num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
                split_decodes_and_prefills(
                    m.replace(is_prefilling=no_prior_state),
                    decode_threshold=1,
                    treat_short_extends_as_decodes=False,
                )
            )
            # Exclude trailing padding from both prefill counts.
            if num_prefills:
                num_prefills -= int((query_lens_cpu[num_decodes:] == 0).sum())
                num_prefill_tokens = (
                    int(query_start_loc_cpu[num_decodes + num_prefills])
                    - num_decode_tokens
                )
            num_spec_decode_tokens = 0
            spec_token_indx = None
            non_spec_token_indx = None
            spec_state_indices_tensor = None
            non_spec_state_indices_tensor = block_table_tensor[:, 0]
            spec_query_start_loc = None
            non_spec_query_start_loc = query_start_loc
            non_spec_query_start_loc_cpu = query_start_loc_cpu
            num_accepted_tokens = None
        else:
            query_lens = query_start_loc[1:] - query_start_loc[:-1]
            assert spec_sequence_masks_cpu is not None
            non_spec_sequence_masks_cpu = ~spec_sequence_masks_cpu
            query_lens_cpu = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
            spec_query_lens_cpu = query_lens_cpu[spec_sequence_masks_cpu]
            if spec_query_lens_cpu.numel() > 0 and not self._adaptive_verification:
                first_spec_sequence_length = int(spec_query_lens_cpu[0])
                if first_spec_sequence_length > 0 and bool(
                    torch.all(spec_query_lens_cpu == first_spec_sequence_length)
                ):
                    uniform_spec_sequence_length = first_spec_sequence_length

            # Use CPU tensors to avoid CPU-GPU sync
            non_spec_query_lens_cpu = query_lens_cpu[non_spec_sequence_masks_cpu]
            num_decodes = (non_spec_query_lens_cpu == 1).sum().item()
            # Exclude zero-length padded sequences from prefill count.
            num_zero_len = (non_spec_query_lens_cpu == 0).sum().item()
            num_prefills = non_spec_query_lens_cpu.size(0) - num_decodes - num_zero_len
            num_decode_tokens = num_decodes
            num_prefill_tokens = (
                non_spec_query_lens_cpu.sum().item() - num_decode_tokens
            )
            num_spec_decode_tokens = (
                query_lens_cpu.sum().item() - num_prefill_tokens - num_decode_tokens
            )

            # num_decodes and num_spec_decodes are mutually exclusive.
            # Reclassify non-spec decodes as prefills when spec decodes
            # exist — the prefill kernel handles 1-token sequences with
            # initial state correctly, producing identical results.
            if num_decodes > 0 and num_spec_decodes > 0:
                num_prefills += num_decodes
                num_prefill_tokens += num_decode_tokens
                num_decodes = 0
                num_decode_tokens = 0

            if num_prefills == 0 and num_decodes == 0:
                spec_token_size = min(
                    num_spec_decodes * (self.num_spec + 1),
                    query_start_loc_cpu[-1].item(),
                )
                spec_token_indx = torch.arange(
                    spec_token_size,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                non_spec_token_indx = torch.empty(
                    0, dtype=torch.int32, device=query_start_loc.device
                )
                # Padded sequences trail the spec decodes, so slice them off
                # rather than gather with the host mask (an H2D copy + a kernel).
                spec_state_indices_tensor = block_table_tensor[
                    :num_spec_decodes, : self.num_spec + 1
                ]
                non_spec_state_indices_tensor = None
                # Padded sequences are always at the back, so the first
                # num_spec_decodes + 1 entries of query_start_loc already
                # contain the correct cumulative token counts.
                spec_query_start_loc = query_start_loc[: num_spec_decodes + 1]
                non_spec_query_start_loc = None
                non_spec_query_start_loc_cpu = None
            else:
                spec_token_masks = torch.repeat_interleave(
                    spec_sequence_masks,
                    query_lens,
                    output_size=query_start_loc_cpu[-1].item(),
                )
                index = torch.argsort(spec_token_masks, stable=True)
                num_non_spec_tokens = num_prefill_tokens + num_decode_tokens
                non_spec_token_indx = index[:num_non_spec_tokens]
                spec_token_indx = index[num_non_spec_tokens:]
                active_spec_mask = spec_sequence_masks_cpu[query_lens_cpu > 0]
                if (
                    _SPEC_ROW_SLICE
                    and (active_spec_mask[1:] != active_spec_mask[:-1]).sum().item()
                    == 1
                ):
                    spec_first = bool(active_spec_mask[0].item())
                    spec_token_start = 0 if spec_first else num_non_spec_tokens
                    non_spec_token_start = num_spec_decode_tokens if spec_first else 0

                spec_state_indices_tensor = block_table_tensor[
                    spec_sequence_masks_cpu, : self.num_spec + 1
                ]
                non_spec_state_indices_tensor = block_table_tensor[
                    non_spec_sequence_masks_cpu, 0
                ]

                spec_query_start_loc = torch.zeros(
                    num_spec_decodes + 1,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                torch.cumsum(
                    query_lens[spec_sequence_masks_cpu],
                    dim=0,
                    out=spec_query_start_loc[1:],
                )
                non_spec_query_start_loc = torch.zeros(
                    query_lens.size(0) - num_spec_decodes + 1,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                torch.cumsum(
                    query_lens[non_spec_sequence_masks_cpu],
                    dim=0,
                    out=non_spec_query_start_loc[1:],
                )
                non_spec_query_start_loc_cpu = torch.zeros(
                    query_lens_cpu.size(0) - num_spec_decodes + 1,
                    dtype=torch.int32,
                )
                torch.cumsum(
                    query_lens_cpu[non_spec_sequence_masks_cpu],
                    dim=0,
                    out=non_spec_query_start_loc_cpu[1:],
                )

            assert num_accepted_tokens is not None
            if num_prefills == 0 and num_decodes == 0:
                num_accepted_tokens = num_accepted_tokens[:num_spec_decodes]
            else:
                num_accepted_tokens = num_accepted_tokens[spec_sequence_masks_cpu]

        chunk_indices: torch.Tensor | None = None
        chunk_offsets: torch.Tensor | None = None
        prefill_query_start_loc: torch.Tensor | None = None
        prefill_state_indices: torch.Tensor | None = None
        prefill_has_initial_state: torch.Tensor | None = None
        aiter_prefill_metadata: object | None = None
        if num_prefills > 0:
            # In a mixed non-spec batch, decodes are peeled off to the recurrent
            # kernel (decode-first front slice), so build chunk metadata from the
            # rebased prefill-only cu_seqlens; otherwise use the full non-spec one.
            # _forward_core keys off the same condition, so they agree.
            if spec_sequence_masks is None and num_decodes > 0:
                assert non_spec_query_start_loc is not None
                assert non_spec_query_start_loc_cpu is not None
                assert non_spec_state_indices_tensor is not None
                prefill_query_start_loc = (
                    non_spec_query_start_loc[num_decodes:] - num_decode_tokens
                )
                prefill_query_start_loc_cpu = (
                    non_spec_query_start_loc_cpu[num_decodes:] - num_decode_tokens
                )
                prefill_state_indices = non_spec_state_indices_tensor[num_decodes:]
            else:
                prefill_query_start_loc = non_spec_query_start_loc
                prefill_query_start_loc_cpu = non_spec_query_start_loc_cpu
                prefill_state_indices = non_spec_state_indices_tensor

            # Lazily resolved (see __init__), and the aiter check below reads it.
            self._ensure_gdn_prefill_backend()
            if self.gdn_prefill_backend == "aiter_flydsl":
                # AITER carries its own reusable varlen metadata and has no use
                # for FLA's chunk indices, so it replaces them rather than
                # extending what _build_chunk_metadata returns.
                assert prefill_query_start_loc_cpu is not None
                aiter_prefill_metadata = (
                    rocm_aiter_ops.build_gdn_flydsl_prefill_metadata(
                        torch.diff(prefill_query_start_loc_cpu).tolist(),
                        cu_seqlens=prefill_query_start_loc,
                    )
                )
            elif self.gdn_prefill_backend != "flashinfer":
                # FlashInfer's chunk kernel consumes cu_seqlens directly and
                # never reads chunk_indices/chunk_offsets, so skip the FLA
                # metadata (CPU compute + H2D copies) entirely.
                chunk_indices, chunk_offsets = self._build_chunk_metadata(
                    prefill_query_start_loc,
                    prefill_query_start_loc_cpu,
                    query_start_loc.device,
                )

        if num_prefills > 0:
            context_lens_tensor = m.compute_num_computed_tokens()
            has_initial_state = context_lens_tensor > 0
            if spec_sequence_masks_cpu is not None:
                has_initial_state = has_initial_state[~spec_sequence_masks_cpu]
                assert non_spec_query_start_loc_cpu is not None
            nums_dict, batch_ptr, token_chunk_offset_ptr = (
                compute_causal_conv1d_metadata(
                    non_spec_query_start_loc_cpu,
                    device=query_start_loc.device,
                )
            )
            if spec_sequence_masks is None and num_decodes > 0:
                prefill_has_initial_state = has_initial_state[num_decodes:]
            else:
                prefill_has_initial_state = has_initial_state
        else:
            has_initial_state = None

        checkpoint: MambaPrefillCheckpointMetadata | None = None
        if num_prefills > 0:
            request_rows = list(range(m.num_reqs))
            if spec_sequence_masks_cpu is not None:
                request_rows = (~spec_sequence_masks_cpu).nonzero().flatten().tolist()
            checkpoint = self.checkpoint_builder.build(m, request_rows)

        flashinfer_checkpoint_plan: GDNFlashInferCheckpointPlan | None = None
        if checkpoint is not None and self.plan_flashinfer_checkpoints:
            assert checkpoint.offsets is not None
            assert checkpoint.query_lens is not None
            # The prefill kernel runs the trailing checkpoint rows.
            num_prefill_rows = prefill_query_start_loc_cpu.shape[0] - 1
            every_n_tokens, cu_starts, rows = plan_flashinfer_checkpoints(
                checkpoint.offsets, checkpoint.query_lens[-num_prefill_rows:]
            )
            plan = async_tensor_h2d(
                cu_starts + rows, query_start_loc.device, torch.int64
            )
            flashinfer_checkpoint_plan = GDNFlashInferCheckpointPlan(
                every_n_tokens=every_n_tokens,
                num_checkpoints=cu_starts[-1],
                cu_starts=plan[: len(cu_starts)],
                rows=plan[len(cu_starts) :],
            )

        # Function code counted on either presency non-spec decode or spec decode,
        # but not both.
        assert not (num_decodes > 0 and num_spec_decodes > 0), (
            f"num_decodes: {num_decodes}, num_spec_decodes: {num_spec_decodes}"
        )

        # Prepare per-request tensors for cudagraph. m.num_actual_tokens is
        # token-padded for FULL graph replay, but the GDN state/query/accepted
        # metadata below is indexed by request.
        batch_size = m.num_reqs
        cache_slot_indices: torch.Tensor | None = None
        cache_slot_indices_is_static = False
        use_state_arenas = False
        block_table_copied = False

        if not self._rdna_state_arenas:
            if self._stage_spec_decode(
                num_prefills, num_decodes, num_spec_decodes, num_spec_decode_tokens
            ):
                assert spec_sequence_masks is not None
                self.spec_state_indices_tensor[:num_spec_decodes].copy_(
                    spec_state_indices_tensor, non_blocking=True
                )
                spec_state_indices_tensor = self.spec_state_indices_tensor[:batch_size]
                spec_state_indices_tensor[num_spec_decodes:].fill_(NULL_BLOCK_ID)

                self.spec_sequence_masks[:num_spec_decodes].copy_(
                    spec_sequence_masks[:num_spec_decodes], non_blocking=True
                )
                spec_sequence_masks = self.spec_sequence_masks[:batch_size]
                spec_sequence_masks[num_spec_decodes:].fill_(False)

                assert non_spec_token_indx is not None and spec_token_indx is not None
                self.non_spec_token_indx[: non_spec_token_indx.size(0)].copy_(
                    non_spec_token_indx, non_blocking=True
                )
                non_spec_token_indx = self.non_spec_token_indx[
                    : non_spec_token_indx.size(0)
                ]

                self.spec_token_indx[: spec_token_indx.size(0)].copy_(
                    spec_token_indx, non_blocking=True
                )
                spec_token_indx = self.spec_token_indx[: spec_token_indx.size(0)]

                self.spec_query_start_loc[: num_spec_decodes + 1].copy_(
                    spec_query_start_loc, non_blocking=True
                )
                spec_num_query_tokens = spec_query_start_loc[-1]  # type: ignore[index]
                spec_query_start_loc = self.spec_query_start_loc[: batch_size + 1]
                spec_query_start_loc[num_spec_decodes + 1 :].fill_(
                    spec_num_query_tokens
                )

                self.num_accepted_tokens[:num_spec_decodes].copy_(
                    num_accepted_tokens, non_blocking=True
                )
                num_accepted_tokens = self.num_accepted_tokens[:batch_size]
                num_accepted_tokens[num_spec_decodes:].fill_(1)

            if self._stage_decode(num_prefills, num_decodes, num_spec_decodes):
                self.non_spec_state_indices_tensor[:num_decodes].copy_(
                    non_spec_state_indices_tensor, non_blocking=True
                )
                non_spec_state_indices_tensor = self.non_spec_state_indices_tensor[
                    :batch_size
                ]
                non_spec_state_indices_tensor[num_decodes:].fill_(NULL_BLOCK_ID)

                self.non_spec_query_start_loc[: num_decodes + 1].copy_(
                    non_spec_query_start_loc, non_blocking=True
                )
                non_spec_num_query_tokens = non_spec_query_start_loc[-1]  # type: ignore[index]
                non_spec_query_start_loc = self.non_spec_query_start_loc[
                    : batch_size + 1
                ]
                non_spec_query_start_loc[num_decodes + 1 :].fill_(
                    non_spec_num_query_tokens
                )

        if (
            self.use_static_state_buffers
            # The block-table copy only feeds the arena gather's slots.
            and not self._decode_inplace
            and num_prefills == 0
            and block_table_tensor is not None
            and block_table_tensor.numel() > 0
        ):
            n_bt = min(block_table_tensor.size(0), self.decode_cudagraph_max_bs)
            n_cols = min(block_table_tensor.size(1), self.block_table_buf.size(1))
            self.block_table_buf[:n_bt, :n_cols].copy_(
                block_table_tensor[:n_bt, :n_cols]
            )
            if n_cols < self.block_table_buf.size(1):
                self.block_table_buf[:n_bt, n_cols:].fill_(NULL_BLOCK_ID)
            if n_bt < self.block_table_buf.size(0):
                self.block_table_buf[n_bt:].fill_(NULL_BLOCK_ID)
            block_table_copied = True

        if (
            self.use_static_state_buffers
            and num_prefills == 0
            and num_decodes == 0
            and num_spec_decodes <= self.decode_cudagraph_max_bs
            and num_spec_decode_tokens <= self.decode_cudagraph_max_bs
        ):
            assert spec_sequence_masks is not None
            self.spec_state_indices_tensor[:num_spec_decodes].copy_(
                spec_state_indices_tensor
            )
            spec_state_indices_tensor = self.spec_state_indices_tensor[:batch_size]
            spec_state_indices_tensor[num_spec_decodes:].fill_(NULL_BLOCK_ID)

            self.spec_sequence_masks[:num_spec_decodes].copy_(
                spec_sequence_masks[:num_spec_decodes]
            )
            spec_sequence_masks = self.spec_sequence_masks[:batch_size]
            spec_sequence_masks[num_spec_decodes:].fill_(False)

            assert non_spec_token_indx is not None and spec_token_indx is not None
            self.non_spec_token_indx[: non_spec_token_indx.size(0)].copy_(
                non_spec_token_indx
            )
            non_spec_token_indx = self.non_spec_token_indx[
                : non_spec_token_indx.size(0)
            ]

            self.spec_token_indx[: spec_token_indx.size(0)].copy_(spec_token_indx)
            spec_token_indx = self.spec_token_indx[: spec_token_indx.size(0)]

            self.spec_query_start_loc[: num_spec_decodes + 1].copy_(
                spec_query_start_loc
            )
            spec_num_query_tokens = spec_query_start_loc[-1]  # type: ignore[index]
            spec_query_start_loc = self.spec_query_start_loc[: batch_size + 1]
            spec_query_start_loc[num_spec_decodes + 1 :].fill_(spec_num_query_tokens)

            self.num_accepted_tokens[:num_spec_decodes].copy_(num_accepted_tokens)
            num_accepted_tokens = self.num_accepted_tokens[:batch_size]
            num_accepted_tokens[num_spec_decodes:].fill_(1)

        if (
            self._decode_inplace
            and num_prefills == 0
            and num_spec_decodes == 0
            and num_decodes <= self.decode_cudagraph_max_bs
            and block_table_tensor is not None
            and block_table_tensor.numel() > 0
        ):
            # The paged slots the arena gather would have read, staged in this
            # builder's own buffer: block_table_tensor is a new tensor every
            # step in mamba align mode, and a FULL graph replays the address it
            # was captured with. Padded rows are NULL_BLOCK_ID: the decode
            # kernels write a zero row for them and touch no state.
            assert non_spec_state_indices_tensor is not None
            self.non_spec_state_indices_tensor[:num_decodes].copy_(
                non_spec_state_indices_tensor[:num_decodes]
            )
            non_spec_state_indices_tensor = self.non_spec_state_indices_tensor[
                :batch_size
            ]
            non_spec_state_indices_tensor[num_decodes:].fill_(NULL_BLOCK_ID)

            self.non_spec_query_start_loc[: num_decodes + 1].copy_(
                non_spec_query_start_loc
            )
            non_spec_num_query_tokens = non_spec_query_start_loc[-1]  # type: ignore[index]
            non_spec_query_start_loc = self.non_spec_query_start_loc[: batch_size + 1]
            non_spec_query_start_loc[num_decodes + 1 :].fill_(non_spec_num_query_tokens)

        if (
            self.use_static_state_buffers
            and num_prefills == 0
            and num_spec_decodes == 0
            and num_decodes <= self.decode_cudagraph_max_bs
            and block_table_copied
        ):
            self.cache_slot_indices_buf[:num_decodes].copy_(
                self.block_table_buf[:num_decodes, 0]
            )
            cache_slot_indices = self.cache_slot_indices_buf[:batch_size]
            cache_slot_indices[num_decodes:].fill_(NULL_BLOCK_ID)
            cache_slot_indices_is_static = True

            self.arena_state_indices[:num_decodes].copy_(
                self._arena_index_src[:num_decodes]
            )
            non_spec_state_indices_tensor = self.arena_state_indices[:batch_size]
            non_spec_state_indices_tensor[num_decodes:].fill_(NULL_BLOCK_ID)
            use_state_arenas = True

            self.non_spec_query_start_loc[: num_decodes + 1].copy_(
                non_spec_query_start_loc
            )
            non_spec_num_query_tokens = non_spec_query_start_loc[-1]  # type: ignore[index]
            non_spec_query_start_loc = self.non_spec_query_start_loc[: batch_size + 1]
            non_spec_query_start_loc[num_decodes + 1 :].fill_(non_spec_num_query_tokens)

        attn_metadata = GDNAttentionMetadata(
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_spec_decodes=num_spec_decodes,
            num_spec_decode_tokens=num_spec_decode_tokens,
            num_actual_tokens=m.num_actual_tokens,
            checkpoint=checkpoint,
            flashinfer_checkpoint_plan=flashinfer_checkpoint_plan,
            has_initial_state=has_initial_state,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            prefill_query_start_loc=prefill_query_start_loc,
            prefill_state_indices=prefill_state_indices,
            prefill_has_initial_state=prefill_has_initial_state,
            aiter_prefill_metadata=aiter_prefill_metadata,
            spec_query_start_loc=spec_query_start_loc,
            non_spec_query_start_loc=non_spec_query_start_loc,
            spec_state_indices_tensor=spec_state_indices_tensor,
            non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            spec_sequence_masks=spec_sequence_masks,
            spec_sequence_masks_cpu=spec_sequence_masks_cpu,
            spec_token_indx=spec_token_indx,
            non_spec_token_indx=non_spec_token_indx,
            spec_token_start=spec_token_start,
            non_spec_token_start=non_spec_token_start,
            num_accepted_tokens=num_accepted_tokens,
            uniform_spec_sequence_length=uniform_spec_sequence_length,
            nums_dict=nums_dict,
            batch_ptr=batch_ptr,
            token_chunk_offset_ptr=token_chunk_offset_ptr,
            cache_slot_indices=cache_slot_indices,
            cache_slot_indices_is_static=cache_slot_indices_is_static,
            use_state_arenas=use_state_arenas,
        )
        return attn_metadata

    def _stage_spec_decode(
        self,
        num_prefills: int,
        num_decodes: int,
        num_spec_decodes: int,
        num_spec_decode_tokens: int,
    ) -> bool:
        """Whether spec-decode metadata goes into the FULL cudagraph buffers."""
        return (
            self.use_full_cuda_graph
            and num_prefills == 0
            and num_decodes == 0
            and num_spec_decodes <= self.decode_cudagraph_max_bs
            and num_spec_decode_tokens <= self.decode_cudagraph_max_bs
        )

    def _stage_decode(
        self, num_prefills: int, num_decodes: int, num_spec_decodes: int
    ) -> bool:
        """Whether decode metadata goes into the FULL cudagraph buffers (or, for
        the in-place decode, this builder's own static slot buffer: update_block_table
        runs this for the KV groups after the first, whose captured graphs read
        the addresses of their own buffers)."""
        return (
            (self.use_full_cuda_graph or self._decode_inplace)
            and num_prefills == 0
            and num_spec_decodes == 0
            and num_decodes <= self.decode_cudagraph_max_bs
        )

    def update_block_table(
        self,
        metadata: GDNAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> GDNAttentionMetadata:
        """Re-gather this group's state indices. The other fields are
        batch-level and stay shared with ``metadata``."""
        m = metadata
        checkpoint = (
            m.checkpoint.regather_state_indices(blk_table)
            if m.checkpoint is not None
            else None
        )
        if self.vllm_config.cache_config.mamba_cache_mode == "align":
            assert self.mamba_aligned_state_indices is not None
            blk_table = self.mamba_aligned_state_indices
        if self._rdna_state_arenas and m.use_state_arenas:
            # RDNA FULL decode: the state indices address the per-layer arenas
            # (rows 1..num, same for every group); only the paged cache slots
            # gathered into / scattered from the arenas are per group.
            # Both land in this group's own static buffers: its captured FULL
            # graphs read those addresses.
            assert m.cache_slot_indices is not None
            assert m.non_spec_state_indices_tensor is not None
            num = m.num_decodes
            batch_size = m.cache_slot_indices.shape[0]
            self.cache_slot_indices_buf[:num].copy_(blk_table[:num, 0])
            cache_slots = self.cache_slot_indices_buf[:batch_size]
            cache_slots[num:].fill_(NULL_BLOCK_ID)
            arena_indices = self.arena_state_indices[:batch_size]
            arena_indices.copy_(m.non_spec_state_indices_tensor[:batch_size])
            return replace(
                m,
                cache_slot_indices=cache_slots,
                non_spec_state_indices_tensor=arena_indices,
            )
        masks = m.spec_sequence_masks_cpu
        spec_indices = non_spec_indices = prefill_indices = None
        if masks is None:
            non_spec_indices = blk_table[:, 0]
            if m.num_prefills > 0:
                prefill_indices = non_spec_indices[m.num_decodes :]
        elif m.num_prefills == 0:
            # Same as build(): padded sequences trail the spec decodes.
            spec_indices = blk_table[: m.num_spec_decodes, : self.num_spec + 1]
        else:
            spec_indices = blk_table[masks, : self.num_spec + 1]
            non_spec_indices = prefill_indices = blk_table[~masks, 0]

        if self._stage_spec_decode(
            m.num_prefills, m.num_decodes, m.num_spec_decodes, m.num_spec_decode_tokens
        ):
            assert m.spec_state_indices_tensor is not None
            batch_size = m.spec_state_indices_tensor.shape[0]
            self.spec_state_indices_tensor[: m.num_spec_decodes].copy_(
                spec_indices, non_blocking=True
            )
            spec_indices = self.spec_state_indices_tensor[:batch_size]
            spec_indices[m.num_spec_decodes :].fill_(NULL_BLOCK_ID)

        if self._stage_decode(m.num_prefills, m.num_decodes, m.num_spec_decodes):
            assert m.non_spec_state_indices_tensor is not None
            batch_size = m.non_spec_state_indices_tensor.shape[0]
            self.non_spec_state_indices_tensor[: m.num_decodes].copy_(
                non_spec_indices, non_blocking=True
            )
            non_spec_indices = self.non_spec_state_indices_tensor[:batch_size]
            non_spec_indices[m.num_decodes :].fill_(NULL_BLOCK_ID)

        return replace(
            m,
            spec_state_indices_tensor=spec_indices,
            non_spec_state_indices_tensor=non_spec_indices,
            prefill_state_indices=prefill_indices,
            checkpoint=checkpoint,
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ):
        """This method builds the metadata for full cudagraph capture.
        Currently, only decode is supported for full cudagraphs with Mamba.
        """
        m = common_attn_metadata

        assert (
            m.num_reqs <= self.decode_cudagraph_max_bs
            and m.num_actual_tokens <= self.decode_cudagraph_max_bs
        ), (
            f"GDN only supports decode-only full CUDAGraph capture. "
            f"Make sure batch size ({m.num_reqs}) <= "
            f"cudagraph capture sizes ({self.decode_cudagraph_max_bs}), "
            f"and number of tokens ({m.num_actual_tokens}) <= "
            f"cudagraph capture sizes ({self.decode_cudagraph_max_bs})."
        )

        num_accepted_tokens = torch.diff(m.query_start_loc)
        num_decode_draft_tokens_cpu = torch.diff(m.query_start_loc_cpu).sub_(1)
        assert num_decode_draft_tokens_cpu.shape == num_accepted_tokens.shape

        return self.build(0, m, num_accepted_tokens, num_decode_draft_tokens_cpu)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncsByType
from vllm.platforms.rdna import on_rdna2_hip
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.mamba2_attn import (
    Mamba2AttentionMetadata,
    Mamba2AttentionMetadataBuilder,
)
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionMetadataBuilder,
    ShortConvAttentionMetadataBuilder,
)
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState
from vllm.v1.worker.mamba_utils import (
    MambaSpecDecodeGPUContext,
    get_mamba_group_ids,
    get_mamba_groups,
    preprocess_mamba_align_fused_kernel,
    select_state_copy_funcs,
)
from vllm.v1.worker.replayssm_utils import initialize_replayssm_ring_trackers
from vllm.v1.worker.utils import AttentionGroup

# Read once at import: Dynamo-traced hot paths must not re-evaluate the gate.
_ON_RDNA2 = on_rdna2_hip()


def _preprocess_mamba_align_fused(
    idx_mapping: torch.Tensor,
    state_idx: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    src_col: torch.Tensor,
    src_off: torch.Tensor,
    num_reqs: int,
    mamba_block_size: int,
    collapse_acceptance: torch.Tensor | None = None,
) -> None:
    """Emit the align pre-copy columns and advance state_idx in one launch."""
    if _ON_RDNA2:
        torch.ops._rocm_C.preprocess_mamba_align_fused_rdna2(
            idx_mapping,
            state_idx,
            num_computed_tokens,
            query_start_loc,
            num_accepted_tokens,
            src_col,
            src_off,
            num_reqs,
            mamba_block_size,
            collapse_acceptance,
        )
        return

    block = 256
    grid = (triton.cdiv(num_reqs, block),)
    preprocess_mamba_align_fused_kernel[grid](
        idx_mapping,
        state_idx,
        num_computed_tokens,
        query_start_loc,
        num_accepted_tokens,
        src_col,
        src_off,
        num_reqs,
        BLOCK_SIZE=block,
        MAMBA_BLOCK_SIZE=mamba_block_size,
        collapse_acceptance_ptr=collapse_acceptance,
    )


def _update_num_accepted_tokens(
    idx_mapping: torch.Tensor,
    num_sampled: torch.Tensor | int,
    num_accepted_tokens: torch.Tensor,
    num_reqs: int,
) -> None:
    """Scatter (or fill) the per-request accepted-token counts.

    ``idx_mapping`` may contain -1 sentinels (filtered rows) under PP; both
    kernels skip them rather than requiring a host-side gather.
    """
    if not isinstance(num_sampled, int):
        if _ON_RDNA2:
            torch.ops._rocm_C.scatter_num_accepted_rdna2(
                idx_mapping, num_sampled, num_accepted_tokens, num_reqs
            )
            return
        _scatter_num_accepted_kernel[(num_reqs,)](
            idx_mapping, num_sampled, num_accepted_tokens
        )
        return

    # Fill with single value.
    value = max(num_sampled, 1)
    if _ON_RDNA2:
        torch.ops._rocm_C.fill_num_accepted_rdna2(
            idx_mapping, num_accepted_tokens, value, num_reqs
        )
        return
    _fill_num_accepted_kernel[(num_reqs,)](idx_mapping, num_accepted_tokens, value)


@dataclass
class MambaHybridAttnMetadata(ModelSpecificAttnMetadata):
    is_prefilling: torch.Tensor
    num_accepted_tokens: torch.Tensor | None = None
    num_decode_draft_tokens_cpu: torch.Tensor | None = None

    def get_extra_common_attn_kwargs(
        self, kv_cache_group_id: int, num_reqs: int
    ) -> dict[str, Any]:
        return {"is_prefilling": self.is_prefilling[:num_reqs]}

    def get_extra_attn_kwargs(
        self, attn_metadata_builder: Any, num_reqs: int
    ) -> dict[str, Any]:
        if not isinstance(
            attn_metadata_builder,
            (
                Mamba2AttentionMetadataBuilder,
                GDNAttentionMetadataBuilder,
                ShortConvAttentionMetadataBuilder,
                PleShortConvAttentionMetadataBuilder,
            ),
        ):
            return {}
        return {
            "num_accepted_tokens": None
            if self.num_accepted_tokens is None
            else self.num_accepted_tokens[:num_reqs],
            "num_decode_draft_tokens_cpu": None
            if self.num_decode_draft_tokens_cpu is None
            else self.num_decode_draft_tokens_cpu[:num_reqs],
        }


class MambaHybridModelState(DefaultModelState):
    """Model state for hybrid attention + Mamba / linear-attention models."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.cache_config = vllm_config.cache_config
        self.num_accepted_tokens_gpu = torch.ones(
            self.max_num_reqs, dtype=torch.int32, device=self.device
        )
        self._replayssm_query_start_loc: torch.Tensor | None = None
        # Pre-copy prefix-cache state (V2). The migration of each request's
        # mamba state across block boundaries runs as a fused GPU kernel reusing
        # the postprocess copy machinery, so the per-step src columns and the
        # running state_idx are kept GPU-resident.
        self._align_mode = self.cache_config.mamba_cache_mode == "align"
        self._use_flashinfer_replayssm = vllm_config.use_flashinfer_replayssm
        if self._use_flashinfer_replayssm:
            self._is_prefilling_gpu = torch.zeros(
                self.max_num_reqs, dtype=torch.bool, device=self.device
            )
        self.recoverssm = (
            RecoverSSMState() if self.cache_config.use_kda_recoverssm else None
        )
        if self._align_mode or self._use_flashinfer_replayssm:
            self._mamba_ctx: MambaSpecDecodeGPUContext | None = None
            self._mamba_group_ids: list[int] = []
            self._mamba_spec: MambaSpec | None = None
            self._mamba_state_copy_funcs: MambaStateCopyFuncsByType | None = None
        if self._align_mode:
            self._mamba_state_idx_gpu = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=self.device
            )
            self._mamba_src_col_gpu = torch.full(
                (self.max_num_reqs,), -1, dtype=torch.int32, device=self.device
            )
            self._mamba_src_off_gpu = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=self.device
            )
            # Dynamic speculation only: commit the accepted-token state when a
            # request can drop to zero drafts (schedules with K > 0 everywhere
            # never take this path).
            spec_config = vllm_config.speculative_config
            needs_zero_draft_collapse = False
            if spec_config is not None:
                adaptive = getattr(
                    spec_config.speculator_config, "uses_adaptive_num_tokens", False
                )
                has_schedule = spec_config.uses_dynamic_speculative_decoding()
                if adaptive or has_schedule:
                    if (
                        adaptive
                        and getattr(
                            spec_config.speculator_config,
                            "min_adaptive_num_tokens",
                            0,
                        )
                        == 0
                    ):
                        needs_zero_draft_collapse = True
                    elif has_schedule:
                        from vllm.v1.spec_decode.dynamic.utils import (
                            build_dynamic_sd_schedule_lookup,
                        )

                        dense_schedule = build_dynamic_sd_schedule_lookup(
                            spec_config.num_speculative_tokens_per_batch_size,
                            vllm_max_batch_size=self.max_num_reqs,
                            vllm_num_speculative_tokens=vllm_config.num_speculative_tokens,
                        )
                        needs_zero_draft_collapse = any(
                            k == 0 for k in dense_schedule[1:]
                        )
            self._mamba_collapse_acceptance_gpu = (
                torch.zeros(self.max_num_reqs, dtype=torch.bool, device=self.device)
                if needs_zero_draft_collapse
                else None
            )

    def set_kv_cache_config(self, kv_cache_config: KVCacheConfig) -> None:
        if self._align_mode:
            self._get_mamba_group_info(kv_cache_config)

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        # Must reset the speculative acceptance count in this idx which could be stale.
        self.num_accepted_tokens_gpu[req_index].fill_(1)
        if self._align_mode:
            # Seed the running state block from the resumed/prefilled position.
            # The column is in mamba blocks. cache_config.block_size is the
            # min over prefix-cacheable groups, so a drafter group with its own
            # smaller block (e.g. DFlash) pulls it below mamba_block_size.
            mamba_block_size = self.cache_config.mamba_block_size
            assert mamba_block_size is not None
            self._mamba_state_idx_gpu[req_index].fill_(
                (new_req_data.num_computed_tokens - 1) // mamba_block_size
            )

    def _get_mamba_group_info(
        self, kv_cache_config: KVCacheConfig
    ) -> tuple[list[int], MambaSpec]:
        if self._mamba_spec is None:
            mamba_groups = get_mamba_groups(kv_cache_config)
            mamba_spec = next(iter(mamba_groups))
            assert all(
                spec.block_size == mamba_spec.block_size
                and spec.num_speculative_blocks == mamba_spec.num_speculative_blocks
                and spec.mamba_cache_mode == mamba_spec.mamba_cache_mode
                for spec in mamba_groups
            ), "all mamba groups must share cache scheduling parameters"
            self._mamba_group_ids = get_mamba_group_ids(mamba_groups)
            self._mamba_spec = mamba_spec
        return self._mamba_group_ids, self._mamba_spec

    def _ensure_align_ctx(
        self,
        kv_cache_config: KVCacheConfig,
        mamba_group_ids: list[int],
        block_tables: tuple[torch.Tensor, ...],
    ) -> MambaSpecDecodeGPUContext:
        """Return the align-mode spec-decode context.

        v0.32 constructs it eagerly in ``initialize_kv_cache``, so this is a
        pure accessor; the per-step block-table rebinds stay at the call sites.
        """
        assert self._mamba_ctx is not None, "align-mode mamba ctx not initialized"
        return self._mamba_ctx

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        if self.cache_config.use_replayssm:
            initialize_replayssm_ring_trackers(
                kv_cache_config,
                self.vllm_config.compilation_config.static_forward_context,
            )
        if not (self._align_mode or self._use_flashinfer_replayssm):
            return
        mamba_group_ids, _ = self._get_mamba_group_info(kv_cache_config)
        if self._mamba_state_copy_funcs is None:
            mamba_groups = get_mamba_groups(kv_cache_config)
            mamba_types = {spec.mamba_type for spec in mamba_groups}
            copy_funcs = self.model.get_mamba_state_copy_funcs(mamba_types)
            self._mamba_state_copy_funcs = select_state_copy_funcs(
                mamba_groups, copy_funcs
            )
        # Both SD and DS conv layouts support a >0 spec-decode shift: the
        # fused pre-copy kernel (``_copy_mamba_state_block``) applies the
        # ``token_bias = num_accepted - 1`` window shift per conv layout
        # (SD: contiguous slice; DS: per-dim-row strided slice), matching
        # the V1 ``get_conv_copy_spec`` semantics.
        self._mamba_ctx = MambaSpecDecodeGPUContext.create(
            max_num_reqs=self.max_num_reqs,
            kv_cache_config=kv_cache_config,
            copy_funcs=self._mamba_state_copy_funcs,
            forward_context=self.vllm_config.compilation_config.static_forward_context,
            device=self.device,
        )
        # Under PP a step's postprocess runs after later steps re-gathered the
        # batch-ordered input tables, so state copies read the per-request-slot
        # tables. Aligned state indices are for the current batch only.
        self._mamba_ctx.initialize_from_forward_context(
            kv_cache_config,
            self.vllm_config.compilation_config.static_forward_context,
            self._mamba_state_copy_funcs,
            [block_tables.block_tables[gid].gpu for gid in mamba_group_ids],
            [block_tables.input_block_tables[gid] for gid in mamba_group_ids],
        )

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        """Prepare each request's Mamba slot before the forward.

        Copy from the worker's previous live column to its actual new column.
        ReplaySSM also migrates its shared trackers. Dummy runs skip this.
        """
        if not self._align_mode:
            return
        num_reqs = input_batch.num_reqs
        if num_reqs == 0:
            return
        mamba_group_ids, mamba_spec = self._get_mamba_group_info(kv_cache_config)
        ctx = self._ensure_align_ctx(kv_cache_config, mamba_group_ids, block_tables)
        # The copy kernels below index these SOURCE tables by req_idx. If a
        # dummy/capture run initialized the context first, it holds the
        # batch-ordered tables: re-point it before the first copy.
        ctx.bind_block_tables([block_tables[gid] for gid in mamba_group_ids])

        replayssm = ctx.replayssm
        # The state-advance + pre-copy kernels run every step; they fast-exit per
        # request unless a block boundary or multi-accept -> K=0 transition
        # needs a copy. (Skipping the launch entirely
        # would need a V1-style async-D2H of the actual num_computed, since
        # num_computed_tokens_np is an optimistic mirror under async scheduling;
        # the launch cost is ~0.3% of TPOT, so the GPU fast-exit suffices.)
        _preprocess_mamba_align_fused(
            input_batch.idx_mapping,
            self._mamba_state_idx_gpu,
            num_computed_tokens,
            input_batch.query_start_loc,
            self.num_accepted_tokens_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            num_reqs,
            mamba_spec.block_size,
            self._mamba_collapse_acceptance_gpu,
        )

        if replayssm is not None:
            replayssm.reset_new_slots(
                idx_mapping=input_batch.idx_mapping,
                src_cols=self._mamba_src_col_gpu,
                dst_cols=self._mamba_state_idx_gpu,
                num_reqs=num_reqs,
            )
        ctx.run_fused_precopy(
            num_reqs,
            self._mamba_state_idx_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            input_batch.idx_mapping,
            collapse_acceptance_gpu=self._mamba_collapse_acceptance_gpu,
        )

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
        full_seq_lens: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        from vllm.v1.worker.ubatch_utils import rdna_tp_dbo_enabled

        if not rdna_tp_dbo_enabled(self.vllm_config.parallel_config):
            assert ubatch_idx == 0, "DBO is not supported"
        assert model_specific_attn_metadata is None
        if cudagraph_mode == CUDAGraphMode.FULL:
            num_reqs = input_batch.num_reqs_after_padding
            num_tokens = input_batch.num_tokens_after_padding
        else:
            num_reqs = input_batch.num_reqs
            num_tokens = input_batch.num_tokens
        query_start_loc_cpu = torch.from_numpy(input_batch.query_start_loc_np)
        # Prefer the promised bound: a capture dummy's measured max is its even
        # split, not the length the graph must replay.
        max_query_len = input_batch.max_query_len
        if max_query_len is None:
            max_query_len = input_batch.num_scheduled_tokens.max().item()
        seq_lens_cpu_upper_bound = input_batch.seq_lens_cpu_upper_bound
        if for_capture:
            # Capture with worst-case max_seq_len so the graph is valid at any replay.
            max_seq_len = self.max_model_len
        else:
            max_seq_len = seq_lens_cpu_upper_bound[:num_reqs].max().item()

        is_prefilling_np = input_batch.is_prefilling_np
        if input_batch.prefill_runs_as_decode_np is not None:
            # A prompt tail the scheduler padded with placeholder drafts must run
            # as a spec-decode row: the prefill kernels can't roll them back.
            is_prefilling_np = is_prefilling_np & ~input_batch.prefill_runs_as_decode_np
        is_prefilling = torch.zeros(num_reqs, dtype=torch.bool, device="cpu")
        is_prefilling[: input_batch.num_reqs] = torch.from_numpy(is_prefilling_np)
        # During CUDAGraph capture, num_decode_draft_tokens_cpu and num_accepted_tokens
        # are created by attn_metadata_builder.build_for_cudagraph_capture, so we only
        # compute them during actual (non-capture) forward execution.
        num_accepted_tokens = None
        num_decode_draft_tokens_cpu = None
        if not for_capture and self.vllm_config.num_speculative_tokens > 0:
            num_accepted_tokens = self.num_accepted_tokens_gpu.new_ones(num_reqs)
            num_accepted_tokens[: input_batch.num_reqs] = self.num_accepted_tokens_gpu[
                input_batch.idx_mapping
            ]

            # GDN uses >= 0 to select spec-decode rows, so non-decode rows
            # need the -1 sentinel. Decode rows without drafts stay spec rows:
            # only that path applies the previous step's accepted offset.
            num_decode_draft_tokens_np = np.full(num_reqs, -1, dtype=np.int32)
            num_draft_tokens_per_req = input_batch.num_draft_tokens_per_req
            if num_draft_tokens_per_req is None:
                num_draft_tokens_per_req = np.zeros(input_batch.num_reqs, np.int32)
            # Test request state, not num_scheduled_tokens == draft_count+1:
            # adaptive rewrites num_scheduled_tokens to an even split, so that
            # equality rarely holds and would demote every verify row to decode.
            is_decode = (
                ~is_prefilling_np
                & (input_batch.num_scheduled_tokens > 0)
                & (
                    input_batch.num_scheduled_tokens
                    <= self.vllm_config.num_speculative_tokens + 1
                )
            )
            num_decode_draft_tokens_np[: input_batch.num_reqs] = np.where(
                is_decode, num_draft_tokens_per_req, -1
            )
            num_decode_draft_tokens_cpu = torch.from_numpy(num_decode_draft_tokens_np)

        reset_builders = []
        if self._align_mode:
            mamba_group_ids, _ = self._get_mamba_group_info(kv_cache_config)
            aligned_index_builders = []
            for group_idx, group_id in enumerate(mamba_group_ids):
                for group in attn_groups[group_id]:
                    builder = group.get_metadata_builder(ubatch_idx)
                    if hasattr(builder, "mamba_aligned_state_indices"):
                        aligned_index_builders.append((group_idx, builder))
            if aligned_index_builders:
                ctx = self._ensure_align_ctx(
                    kv_cache_config, mamba_group_ids, block_tables
                )
                # Aligned indices are per batch row: read the batch-ordered
                # gathered tables (zero rows for dummies), not the per-slot
                # source tables the copy kernels use.
                ctx.bind_batch_block_tables(
                    [block_tables[gid] for gid in mamba_group_ids]
                )
                aligned_seq_lens = (
                    full_seq_lens if full_seq_lens is not None else input_batch.seq_lens
                )
                all_group_indices = ctx.compute_aligned_state_indices(
                    aligned_seq_lens, num_reqs
                )
                if full_seq_lens is not None or ubatch_idx > 0:
                    # Both microbatches of a straddling request share the live
                    # running state column; clone so the second ubatch does not
                    # overwrite the first's reusable buffer before build runs.
                    all_group_indices = all_group_indices.clone()
                for group_idx, builder in aligned_index_builders:
                    builder.mamba_aligned_state_indices = all_group_indices[group_idx]
                    if not getattr(builder, "supports_update_block_table", True):
                        reset_builders.append(builder)

        mamba_attn_metadata = MambaHybridAttnMetadata(
            is_prefilling=is_prefilling,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
        )
        attn_metadata = build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            query_start_loc_gpu=input_batch.query_start_loc,
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=max_query_len,
            seq_lens=input_batch.seq_lens,
            max_seq_len=max_seq_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            positions=input_batch.positions,
            model_specific_attn_metadata=mamba_attn_metadata,
            for_cudagraph_capture=for_capture,
            ubatch_idx=ubatch_idx,
            rswa_prefix_lens=input_batch.prompt_lens,
        )
        for builder in reset_builders:
            builder.mamba_aligned_state_indices = None
        if self._use_flashinfer_replayssm:
            self._replayssm_query_start_loc = None
            mamba_metadata = next(
                (
                    metadata
                    for metadata in attn_metadata.values()
                    if isinstance(metadata, Mamba2AttentionMetadata)
                ),
                None,
            )
            # Autotune dummy runs and draft capture can omit Mamba metadata.
            if mamba_metadata is not None:
                self._replayssm_query_start_loc = input_batch.query_start_loc
                replayssm_prefilling = (
                    torch.arange(num_reqs, device="cpu") >= mamba_metadata.num_decodes
                )
                async_tensor_h2d(
                    replayssm_prefilling, out=self._is_prefilling_gpu[:num_reqs]
                )
        if self.recoverssm is not None:
            self.recoverssm.record_step(
                attn_metadata, attn_groups, for_capture=for_capture
            )
        return attn_metadata

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        # Chunked prefill does not sample a token, so num_sampled can be 0.
        # Mamba treats num_accepted_tokens=1 as the neutral non-spec value.
        num_reqs = idx_mapping.shape[0]
        if num_reqs:
            _update_num_accepted_tokens(
                idx_mapping,
                num_sampled,
                self.num_accepted_tokens_gpu,
                num_reqs,
            )

        if self.recoverssm is not None:
            self.recoverssm.commit_step(
                num_sampled,
                idx_mapping,
                state_indices=(self._mamba_state_idx_gpu if self._align_mode else None),
                num_accepted_tokens=self.num_accepted_tokens_gpu,
            )

        if not num_reqs:
            return

        # Save the running state at a crossed block boundary when spec-decode
        # acceptance leaves the sequence non-block-aligned. num_computed_tokens
        # already holds the post-step advanced count.
        if (
            self._align_mode
            and num_computed_tokens is not None
            and self._mamba_ctx is not None
        ):
            self._mamba_ctx.run_fused_postprocess_align(
                num_reqs,
                self.num_accepted_tokens_gpu,
                self._mamba_state_idx_gpu,
                num_computed_tokens,
                idx_mapping,
            )

        self._publish_flashinfer_replayssm(
            idx_mapping,
            num_computed_tokens,
        )

    def _publish_flashinfer_replayssm(
        self,
        idx_mapping: torch.Tensor,
        num_computed_tokens: torch.Tensor | None,
    ) -> None:
        """Commit the accepted target transition to ReplaySSM trackers."""
        num_reqs = idx_mapping.shape[0]
        if not self._use_flashinfer_replayssm:
            return

        assert num_computed_tokens is not None
        query_start_loc, self._replayssm_query_start_loc = (
            self._replayssm_query_start_loc,
            None,
        )
        assert query_start_loc is not None, (
            "ReplaySSM postprocess requires the query_start_loc from "
            "the forward that produced this acceptance"
        )
        ctx = self._mamba_ctx
        assert ctx is not None and ctx.is_initialized
        replayssm = ctx.replayssm
        assert replayssm is not None
        replayssm.postprocess(
            idx_mapping=idx_mapping,
            query_metadata=query_start_loc,
            query_metadata_is_cumulative=True,
            num_computed_tokens=num_computed_tokens,
            num_computed_is_post_step=True,
            # Prefix migration can reset the live buffer to one for the
            # next step; use its snapshot in that case. Mode none never
            # runs the migration kernel, so the acceptance buffer is exact.
            num_accepted_tokens=(
                ctx.num_accepted_tokens_snapshot
                if self._align_mode
                else self.num_accepted_tokens_gpu
            ),
            is_prefilling=self._is_prefilling_gpu[:num_reqs],
            live_cols=(self._mamba_state_idx_gpu if self._align_mode else None),
            num_reqs=num_reqs,
        )


@triton.jit
def _scatter_num_accepted_kernel(
    idx_mapping_ptr,  # [num_reqs] batch_idx -> req_state_idx (-1 to skip)
    num_sampled_ptr,  # [num_reqs]
    num_accepted_ptr,  # [max_num_reqs]
):
    row = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + row)
    if req_state_idx < 0:
        return
    num_sampled = tl.load(num_sampled_ptr + row)
    tl.store(num_accepted_ptr + req_state_idx, tl.maximum(num_sampled, 1))


@triton.jit
def _fill_num_accepted_kernel(
    idx_mapping_ptr,  # [num_reqs] batch_idx -> req_state_idx (-1 to skip)
    num_accepted_ptr,  # [max_num_reqs]
    num_sampled,
):
    row = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + row)
    if req_state_idx < 0:
        return
    tl.store(num_accepted_ptr + req_state_idx, num_sampled)

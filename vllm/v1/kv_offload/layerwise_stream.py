# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless host-tiered layerwise ping-pong KV streaming for full-attention layers.

This module offloads eligible non-draft ``FullAttentionSpec`` KV caches to
pinned host memory with a dedicated ``BlockPool`` and streams only the active
step's blocks into a small, fixed-address GPU ping-pong staging ring (``slots >= 2``)
overlapped on dedicated asynchronous copy and store streams:

* **Async H2D prefetch & double buffering**: Layer ``0`` prefetch starts before
  layer ``0`` executes; while layer ``l`` computes on staging slot ``l % slots``,
  layer ``l + 1`` streams asynchronously into slot ``(l + 1) % slots``.
* **Async D2H writeback**: Newly written or appended blocks from layer ``l`` are
  queued onto a dedicated store stream after compute completion and overlap with
  subsequent layers and host scheduling.
* **100% lossless & stock-kernel compatible**: Existing attention and KV-update
  kernels run unmodified over the remapped stage block tables and slot mappings.

Design attribution:
* **OasisKV** (Xiao et al., arXiv:2608.08097) — lookahead KV prefetching and
  compute/H2D overlap.
* **BasinKV** (Zellige AI, https://github.com/zellige-ai/basinkv) — bounded GPU
  working-set KV storage backed by host RAM while keeping attention kernels stock.
* **SGLang HiCache / HiSparse** — hierarchical host-tiered KV block pools and
  active-block staging abstractions.
* **TriForce / MagicDec** — speculative draft + exact full-KV verification
  amortization (paired with native DSpark / MTP speculative decoding).
* **vLLM V1 KV offloading** — ``KVCacheGroupSpec.host_resident``,
  ``cuda_mem_ops`` batch DMA (``hipMemcpyBatchAsync`` / ``cuMemcpyBatchAsync``),
  and ``vllm.utils.host_memory`` page registration.
"""

from __future__ import annotations

import contextlib
import ctypes
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import psutil
import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.host_memory import pin_tensor, unpin_tensor
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupRole,
    KVCacheGroupSpec,
    KVCacheLayout,
    KVCacheSpec,
    KVCacheTensor,
    UniformTypeKVCacheSpecs,
    create_kv_cache_views,
    iter_layer_specs,
)
from vllm.v1.worker.utils import allocate_kv_cache, layer_kernel_block_size

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.block_table import BlockTables

logger = init_logger(__name__)

_ENABLE_VALUES = frozenset({"1", "true", "yes", "on", "pingpong"})
_DISABLE_VALUES = frozenset({"", "0", "false", "no", "off"})
_HOST_PAGE_BYTES = 4096


@dataclass(frozen=True)
class LayerwiseKVStreamConfig:
    """Validated runtime configuration for layerwise ping-pong KV streaming."""

    enabled: bool = False
    host_gib: float = 0.0
    num_slots: int = 2
    stage_blocks: int = 0
    hot_gib: float = -1.0
    qsa_sparse: bool = True

    @classmethod
    def from_env(cls) -> LayerwiseKVStreamConfig:
        raw_mode = envs.VLLM_KV_LAYERWISE_OFFLOAD.strip().lower()
        if raw_mode in _DISABLE_VALUES:
            return cls(enabled=False)
        if raw_mode not in _ENABLE_VALUES:
            raise ValueError(
                f"Invalid VLLM_KV_LAYERWISE_OFFLOAD={raw_mode!r}; "
                "expected '0'/'off' or '1'/'pingpong'."
            )
        num_slots = int(envs.VLLM_KV_LAYERWISE_OFFLOAD_SLOTS)
        if num_slots < 2:
            raise ValueError(
                f"VLLM_KV_LAYERWISE_OFFLOAD_SLOTS must be >= 2, got {num_slots}."
            )
        host_gib = float(envs.VLLM_KV_LAYERWISE_OFFLOAD_HOST_GIB)
        if host_gib < 0.0:
            raise ValueError(
                f"VLLM_KV_LAYERWISE_OFFLOAD_HOST_GIB must be >= 0, got {host_gib}."
            )
        stage_blocks = int(envs.VLLM_KV_LAYERWISE_OFFLOAD_STAGE_BLOCKS)
        if stage_blocks < 0:
            raise ValueError(
                "VLLM_KV_LAYERWISE_OFFLOAD_STAGE_BLOCKS must be >= 0, "
                f"got {stage_blocks}."
            )
        hot_gib = float(envs.VLLM_KV_LAYERWISE_OFFLOAD_HOT_GIB)
        if hot_gib < 0.0 and hot_gib != -1.0:
            raise ValueError(
                "VLLM_KV_LAYERWISE_OFFLOAD_HOT_GIB must be -1.0 (auto) or >= 0.0, "
                f"got {hot_gib}."
            )
        qsa_sparse = bool(envs.VLLM_KV_LAYERWISE_OFFLOAD_QSA_SPARSE)
        return cls(
            enabled=True,
            host_gib=host_gib,
            num_slots=num_slots,
            stage_blocks=stage_blocks,
            hot_gib=hot_gib,
            qsa_sparse=qsa_sparse,
        )


def is_layerwise_offload_enabled(vllm_config: VllmConfig | None = None) -> bool:
    """Return True when layerwise offload is enabled and HiSparse is inactive."""
    if vllm_config is not None:
        attn_cfg = getattr(vllm_config, "attention_config", None)
        if attn_cfg is not None and attn_cfg.hisparse_config is not None:
            return False
    return LayerwiseKVStreamConfig.from_env().enabled


def has_layerwise_host_groups(groups: Sequence[KVCacheGroupSpec]) -> bool:
    return any(g.role == KVCacheGroupRole.LAYERWISE_HOST for g in groups)


def is_eligible_layerwise_group(group: KVCacheGroupSpec, num_slots: int) -> bool:
    """Whether a KV cache group benefits from lossless host ping-pong offload.

    Only non-draft ``FullAttentionSpec`` groups (exact type, excluding
    sliding-window, chunked-local, MLA/indexer compressed caches, Mamba/GDN, and
    circular buffers) with strictly more layers than ``num_slots`` are eligible.
    """
    if group.host_resident or len(group.layer_names) <= num_slots:
        return False
    return all(
        type(spec) is FullAttentionSpec and not spec.is_draft
        for spec in iter_layer_specs(group.kv_cache_spec)
    )


def _check_qsa_kvstream_mutual_exclusion(vllm_config: VllmConfig | None) -> None:
    """Reject combining LayerwiseKVStream with PR #254 QSA KV streaming."""
    if vllm_config is None:
        return
    extra = vllm_config.additional_config
    if isinstance(extra, dict):
        qsa_tokens = int(extra.get("qsa_kv_resident_tokens") or 0)
        if qsa_tokens > 0:
            raise ValueError(
                "VLLM_KV_LAYERWISE_OFFLOAD=1 cannot be combined with "
                f"additional_config['qsa_kv_resident_tokens']={qsa_tokens} "
                "(PR #254 QSA KV streaming). Enable one or the other, not both."
            )


def partition_layerwise_kv_cache_specs(
    vllm_config: VllmConfig,
    kv_cache_spec: dict[str, KVCacheSpec],
) -> tuple[dict[str, KVCacheSpec], dict[str, KVCacheSpec]]:
    """Split eligible non-draft ``FullAttentionSpec`` layers before packing.

    Partitioning before ``_get_packed_kv_cache_groups`` ensures QSA
    ``FullAttentionSpec`` layers do not get bucketed with compressed
    ``MLAAttentionSpec`` indexer layers into one mixed group.
    """
    cfg = LayerwiseKVStreamConfig.from_env()
    if (
        not cfg.enabled
        or not kv_cache_spec
        or not is_layerwise_offload_enabled(vllm_config)
    ):
        return {}, kv_cache_spec

    _check_qsa_kvstream_mutual_exclusion(vllm_config)

    offload_specs: dict[str, KVCacheSpec] = {
        name: spec
        for name, spec in kv_cache_spec.items()
        if type(spec) is FullAttentionSpec
        and not spec.is_draft
        and not getattr(spec, "host_streamed", False)
    }
    if len(offload_specs) <= cfg.num_slots:
        logger.info_once(
            "VLLM_KV_LAYERWISE_OFFLOAD=1 enabled, but only %d eligible "
            "full-attention layer(s) found (needs >%d slots); running stock "
            "GPU KV allocation.",
            len(offload_specs),
            cfg.num_slots,
        )
        return {}, kv_cache_spec

    shapes = {(s.block_size, s.page_size_bytes) for s in offload_specs.values()}
    if len(shapes) != 1:
        logger.warning_once(
            "VLLM_KV_LAYERWISE_OFFLOAD=1 skipped: eligible full-attention layers "
            "have mismatched (block_size, page_size_bytes): %s.",
            tuple(sorted(shapes)),
        )
        return {}, kv_cache_spec

    remaining_specs = {
        name: spec for name, spec in kv_cache_spec.items() if name not in offload_specs
    }
    return offload_specs, remaining_specs


def build_layerwise_host_groups(
    vllm_config: VllmConfig,
    offload_specs: dict[str, KVCacheSpec],
) -> list[KVCacheGroupSpec]:
    """Build execution-ordered ``LAYERWISE_HOST`` group(s) from partitioned specs."""
    if not offload_specs:
        return []
    ordered_names = sorted(
        offload_specs,
        key=lambda n: layer_execution_sort_key(n, vllm_config),
    )
    first_spec = offload_specs[ordered_names[0]]
    if all(offload_specs[n] == first_spec for n in ordered_names[1:]):
        group_spec: KVCacheSpec = first_spec
    else:
        ordered_map = {n: offload_specs[n] for n in ordered_names}
        uniform = UniformTypeKVCacheSpecs.from_specs(ordered_map)
        if uniform is None:
            raise ValueError(
                "LayerwiseKVStream requires uniform-type full-attention specs "
                "within the offloaded group."
            )
        group_spec = uniform
    return [
        KVCacheGroupSpec(
            layer_names=ordered_names,
            kv_cache_spec=group_spec,
            host_resident=True,
            enable_kv_transfer=False,
            role=KVCacheGroupRole.LAYERWISE_HOST,
        )
    ]


def apply_layerwise_kv_groups(
    vllm_config: VllmConfig,
    groups: list[KVCacheGroupSpec],
) -> list[KVCacheGroupSpec]:
    """Tag eligible full-attention groups as ``LAYERWISE_HOST`` when enabled."""
    cfg = LayerwiseKVStreamConfig.from_env()
    if not cfg.enabled or not groups or not is_layerwise_offload_enabled(vllm_config):
        return groups

    _check_qsa_kvstream_mutual_exclusion(vllm_config)

    updated: list[KVCacheGroupSpec] = []
    num_offloaded_layers = 0
    for group in groups:
        if is_eligible_layerwise_group(group, cfg.num_slots):
            ordered_names = sorted(
                group.layer_names,
                key=lambda n: layer_execution_sort_key(n, vllm_config),
            )
            group_spec = group.kv_cache_spec
            if isinstance(group_spec, UniformTypeKVCacheSpecs):
                group_spec = replace(
                    group_spec,
                    kv_cache_specs={
                        name: group_spec.kv_cache_specs[name] for name in ordered_names
                    },
                )
            updated.append(
                replace(
                    group,
                    layer_names=ordered_names,
                    kv_cache_spec=group_spec,
                    role=KVCacheGroupRole.LAYERWISE_HOST,
                    host_resident=True,
                    enable_kv_transfer=False,
                )
            )
            num_offloaded_layers += len(ordered_names)
        else:
            updated.append(group)

    if num_offloaded_layers == 0:
        logger.info_once(
            "VLLM_KV_LAYERWISE_OFFLOAD=1 enabled, but no eligible full-attention "
            "group has >%d layers; running stock GPU KV allocation.",
            cfg.num_slots,
        )
    return updated


def _group_specs_by_layer(group: KVCacheGroupSpec) -> list[tuple[str, KVCacheSpec]]:
    spec = group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return [(name, spec.kv_cache_specs[name]) for name in group.layer_names]
    return [(name, spec) for name in group.layer_names]


def _group_page_size_bytes(group: KVCacheGroupSpec) -> int:
    page_sizes = {spec.page_size_bytes for _, spec in _group_specs_by_layer(group)}
    if len(page_sizes) != 1:
        raise ValueError(
            "LayerwiseKVStream requires uniform per-layer page_size_bytes within "
            f"an offloaded group, got {sorted(page_sizes)}."
        )
    return page_sizes.pop()


def _compact_host_layout_for(device_layout: KVCacheLayout) -> KVCacheLayout:
    """Choose a layer-outer, block-compact layout preserving intra-block order."""
    if device_layout in (
        KVCacheLayout.LBHNC,
        KVCacheLayout.BLHNC,
        KVCacheLayout.BHLNC,
    ):
        return KVCacheLayout.LBHNC
    if device_layout == KVCacheLayout.LHBNC:
        raise ValueError(
            "LayerwiseKVStream does not support LHBNC layout because head is "
            "outside block; use BLNHC, BLHNC, LBNHC, or LBHNC."
        )
    return KVCacheLayout.LBNHC


def layer_execution_sort_key(
    layer_name: str, vllm_config: VllmConfig | None = None
) -> tuple[int, int, str]:
    """Order layer names in runtime execution order.

    Handles both monotonic decoder stacks (``layers.<idx>.self_attn.attn``)
    and Inkling-2 looped layers (``layers.<idx>.kv_p<pass>``) where the core
    visits all layers of pass ``p`` before starting pass ``p + 1``.
    """
    from vllm.model_executor.models.utils import extract_layer_index

    try:
        layer_idx = extract_layer_index(layer_name, 1)
    except (IndexError, ValueError):
        layer_idx = 0

    if ".kv_p" in layer_name:
        suffix = layer_name.rsplit(".kv_p", maxsplit=1)[1]
        try:
            pass_idx = int(suffix.split(".", maxsplit=1)[0])
        except ValueError:
            pass_idx = 0
        if vllm_config is not None:
            text_cfg = vllm_config.model_config.hf_text_config
            loop_start = getattr(text_cfg, "loop_layer_index_start", None)
            loop_end = getattr(text_cfg, "loop_layer_index_end", None)
            num_passes = getattr(text_cfg, "loop_num_passes", None)
            if (
                isinstance(loop_start, int)
                and isinstance(loop_end, int)
                and isinstance(num_passes, int)
            ):
                if layer_idx < loop_start:
                    return (0, layer_idx, layer_name)
                if layer_idx >= loop_end:
                    return (1 + num_passes, layer_idx, layer_name)
                return (1 + pass_idx, layer_idx, layer_name)
        return (pass_idx, layer_idx, layer_name)

    return (0, layer_idx, layer_name)


@dataclass(frozen=True)
class LayerwiseStagePlan:
    """Resolved GPU staging, hot cache, and host pool geometry across workers."""

    num_slots: int
    stage_num_blocks: int
    stage_bytes_per_worker: int
    host_num_blocks: int
    host_bytes_per_worker: int
    hot_num_blocks: int = 0
    hot_bytes_per_worker: int = 0

    @property
    def gpu_bytes_per_worker(self) -> int:
        return self.stage_bytes_per_worker + self.hot_bytes_per_worker


def _read_host_meminfo_bytes() -> tuple[int | None, int | None, int | None, int | None]:
    """Return ``(mem_total, mem_available, mlocked, shmem)`` from ``/proc/meminfo``.

    Adapted from PR #254 (Reed Schimmel) so ROCm pinned allocations respect
    Linux KFD's 15/16 ``MemTotal`` userptr pinning limit as well as ``MemAvailable``.
    """
    total = avail = mlocked = shmem = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                elif line.startswith("Mlocked:"):
                    mlocked = int(line.split()[1]) * 1024
                elif line.startswith("Shmem:"):
                    shmem = int(line.split()[1]) * 1024
    except OSError:
        return None, None, None, None
    return total, avail, mlocked, shmem


def compute_layerwise_stage_plan(
    vllm_config: VllmConfig,
    groups: Sequence[KVCacheGroupSpec],
    limiting_available_memory: int,
) -> LayerwiseStagePlan | None:
    """Determine GPU staging and host pool capacities for ``LAYERWISE_HOST`` groups."""
    cfg = LayerwiseKVStreamConfig.from_env()
    if not cfg.enabled:
        return None
    host_groups = [g for g in groups if g.role == KVCacheGroupRole.LAYERWISE_HOST]
    if not host_groups:
        return None

    device_layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    _compact_host_layout_for(device_layout)

    block_sizes = {g.kv_cache_spec.block_size for g in host_groups}
    if len(block_sizes) != 1:
        raise ValueError(
            "LayerwiseKVStream requires one block size across offloaded groups, "
            f"got {sorted(block_sizes)}."
        )
    block_size = block_sizes.pop()

    # Bytes per block for one staging slot across all offloaded groups (and sum
    # across all layers for host RAM sizing).
    slot_bytes_per_block = sum(_group_page_size_bytes(g) for g in host_groups)
    host_bytes_per_block = sum(
        _group_page_size_bytes(g) * len(g.layer_names) for g in host_groups
    )

    max_model_len = vllm_config.model_config.max_model_len
    max_num_seqs = max(1, vllm_config.scheduler_config.max_num_seqs)
    blocks_per_max_seq = cdiv(max_model_len, block_size)
    # Block 0 is reserved as null block; leave >= 2 slack blocks for step transitions.
    min_stage_blocks = blocks_per_max_seq + 2
    min_stage_bytes = cfg.num_slots * min_stage_blocks * slot_bytes_per_block

    if limiting_available_memory <= min_stage_bytes:
        raise ValueError(
            "LayerwiseKVStream GPU staging for max_model_len="
            f"{max_model_len} needs {min_stage_bytes / 2**30:.2f} GiB "
            f"({cfg.num_slots} slots x {min_stage_blocks} blocks) per GPU, but "
            f"only {limiting_available_memory / 2**30:.2f} GiB is available."
        )

    if cfg.stage_blocks > 0:
        if cfg.stage_blocks < min_stage_blocks:
            raise ValueError(
                f"VLLM_KV_LAYERWISE_OFFLOAD_STAGE_BLOCKS={cfg.stage_blocks} is "
                f"smaller than minimum {min_stage_blocks} required for "
                f"max_model_len={max_model_len} (block_size={block_size})."
            )
        stage_num_blocks = cfg.stage_blocks
    else:
        desired_blocks = max(
            blocks_per_max_seq + 4,
            blocks_per_max_seq * min(max_num_seqs, 2) + 4,
        )
        max_auto_bytes = max(min_stage_bytes, limiting_available_memory // 2)
        max_auto_blocks = max_auto_bytes // (cfg.num_slots * slot_bytes_per_block)
        stage_num_blocks = max(min_stage_blocks, min(desired_blocks, max_auto_blocks))

    stage_bytes_per_worker = cfg.num_slots * stage_num_blocks * slot_bytes_per_block
    if stage_bytes_per_worker >= limiting_available_memory:
        raise ValueError(
            "LayerwiseKVStream GPU staging "
            f"({stage_bytes_per_worker / 2**30:.2f} GiB) leaves no memory for "
            "resident device KV groups out of "
            f"{limiting_available_memory / 2**30:.2f} GiB."
        )

    # Size pinned host pool per local worker rank, respecting MemAvailable and
    # Linux KFD's 15/16 MemTotal pinned userptr cap (from PR #254).
    mem_total, mem_avail, mlocked, shmem = _read_host_meminfo_bytes()
    avail_ram_bytes = (
        mem_avail if mem_avail is not None else int(psutil.virtual_memory().available)
    )
    tp_size = max(1, int(vllm_config.parallel_config.tensor_parallel_size))
    pp_size = max(
        1, int(getattr(vllm_config.parallel_config, "pipeline_parallel_size", 1))
    )
    nnodes = max(1, int(getattr(vllm_config.parallel_config, "nnodes", 1)))
    local_ranks = max(1, (tp_size * pp_size) // nnodes)
    min_host_blocks = max(stage_num_blocks, blocks_per_max_seq + 4)

    kfd_per_rank_cap: int | None = None
    if mem_total is not None and current_platform.is_rocm():
        kfd_already_pinned = max(mlocked or 0, shmem or 0)
        kfd_usable = max(0, int(mem_total * 0.90) - kfd_already_pinned)
        kfd_per_rank_cap = kfd_usable // local_ranks

    if cfg.host_gib > 0.0:
        host_budget_bytes = int(cfg.host_gib * (1 << 30))
        if host_budget_bytes * local_ranks > avail_ram_bytes * 0.90:
            req_total_gib = host_budget_bytes * local_ranks / 2**30
            avail_gib = avail_ram_bytes / 2**30
            raise ValueError(
                f"LayerwiseKVStream requested {cfg.host_gib:.1f} GiB/rank x "
                f"{local_ranks} local ranks ({req_total_gib:.1f} GiB host), "
                f"exceeding 90% of available RAM ({avail_gib:.1f} GiB)."
            )
        if kfd_per_rank_cap is not None and host_budget_bytes > kfd_per_rank_cap:
            logger.warning_once(
                "LayerwiseKVStream capping requested %.1f GiB/rank to %.1f GiB/rank "
                "for Linux KFD pinned-memory headroom (%d local ranks).",
                cfg.host_gib,
                kfd_per_rank_cap / (1 << 30),
                local_ranks,
            )
            host_budget_bytes = kfd_per_rank_cap
        host_num_blocks = host_budget_bytes // host_bytes_per_block
    else:
        target_host_blocks = max(
            stage_num_blocks * 2,
            blocks_per_max_seq * min(max_num_seqs, 4) + 8,
        )
        safe_per_rank_ram = int(avail_ram_bytes * 0.50) // local_ranks
        if kfd_per_rank_cap is not None:
            safe_per_rank_ram = min(safe_per_rank_ram, kfd_per_rank_cap)
        max_safe_host_blocks = max(
            min_host_blocks, safe_per_rank_ram // host_bytes_per_block
        )
        host_num_blocks = min(target_host_blocks, max_safe_host_blocks)

    if host_num_blocks < min_host_blocks:
        raise ValueError(
            f"LayerwiseKVStream host pool holds {host_num_blocks} blocks, fewer "
            f"than minimum {min_host_blocks} (stage_num_blocks={stage_num_blocks}, "
            f"max_model_len={max_model_len}); "
            "increase VLLM_KV_LAYERWISE_OFFLOAD_HOST_GIB."
        )

    host_bytes_per_worker = host_num_blocks * host_bytes_per_block

    rem = limiting_available_memory - stage_bytes_per_worker
    device_groups = [g for g in groups if not g.host_resident]
    device_bpb = 0
    if device_groups:
        from vllm.v1.core.kv_cache_planning import _get_kv_cache_bytes_per_block

        device_bpb = _get_kv_cache_bytes_per_block(device_groups, device_layout)

    hot_num_blocks = 0
    if rem > 0 and cfg.hot_gib != 0.0:
        if cfg.hot_gib > 0.0:
            hot_budget = min(int(cfg.hot_gib * (1 << 30)), int(rem * 0.80))
            hot_num_blocks = min(host_num_blocks, hot_budget // host_bytes_per_block)
        else:
            if device_bpb > 0:
                surplus = max(0, rem - host_num_blocks * device_bpb)
                auto_budget = max(int(rem * 0.25), min(surplus, int(rem * 0.45)))
                min_resident = max(
                    int(rem * 0.50), (blocks_per_max_seq + 2) * device_bpb
                )
                auto_budget = min(auto_budget, max(0, rem - min_resident))
            else:
                auto_budget = int(rem * 0.50)
            hot_num_blocks = min(host_num_blocks, auto_budget // host_bytes_per_block)
        if hot_num_blocks < 4:
            hot_num_blocks = 0

    hot_bytes_per_worker = hot_num_blocks * host_bytes_per_block
    return LayerwiseStagePlan(
        num_slots=cfg.num_slots,
        stage_num_blocks=stage_num_blocks,
        stage_bytes_per_worker=stage_bytes_per_worker,
        host_num_blocks=host_num_blocks,
        host_bytes_per_worker=host_bytes_per_worker,
        hot_num_blocks=hot_num_blocks,
        hot_bytes_per_worker=hot_bytes_per_worker,
    )


def build_layerwise_host_kv_cache_config(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroupSpec],
    device_num_blocks: int,
    stage_plan: LayerwiseStagePlan,
) -> KVCacheConfig:
    """Build ``KVCacheConfig`` for device groups plus ``LAYERWISE_HOST`` groups."""
    from vllm.v1.core.kv_cache_planning import (
        _get_kv_cache_bytes_per_block,
        _get_layer_block_stride,
        _get_per_layer_spec,
        validate_kv_cache_layout,
    )

    device_layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    host_layout = _compact_host_layout_for(device_layout)
    device_groups = [g for g in kv_cache_groups if not g.host_resident]
    host_groups = [
        g for g in kv_cache_groups if g.role == KVCacheGroupRole.LAYERWISE_HOST
    ]

    kv_cache_tensors: list[KVCacheTensor] = []
    if device_groups:
        validate_kv_cache_layout(device_layout, device_groups)
        device_bpb = _get_kv_cache_bytes_per_block(device_groups, device_layout)
        interleaved_stride = device_bpb if device_layout.is_block_outermost else None
        device_size = device_bpb * device_num_blocks
        for group in device_groups:
            layers_by_spec: dict[KVCacheSpec, list[str]] = {}
            for layer_name in group.layer_names:
                layers_by_spec.setdefault(
                    _get_per_layer_spec(group, layer_name), []
                ).append(layer_name)
            byte_offset = 0
            for spec, layer_names in layers_by_spec.items():
                block_stride = interleaved_stride
                padded_page = _get_layer_block_stride(spec)
                if block_stride is None and padded_page != spec.page_size_bytes:
                    assert device_layout.is_block_compact
                    block_stride = padded_page
                layer_stride, block_stride, _, _, _ = _compute_group_strides(
                    spec,
                    device_num_blocks,
                    len(layer_names),
                    device_layout,
                    block_stride,
                )
                kv_cache_tensors.append(
                    KVCacheTensor(
                        size=device_size,
                        layers=layer_names,
                        layer_stride=layer_stride,
                        block_stride=block_stride,
                        offset=byte_offset,
                        host_resident=False,
                    )
                )
                byte_offset += len(layer_names) * (
                    spec.page_size_bytes
                    if device_layout.is_block_outermost
                    else layer_stride
                )
    else:
        device_num_blocks = stage_plan.host_num_blocks

    # Host tensors: contiguous per-layer blocks in execution order so layer l
    # owns [layer_offset + b * page_size, +page_size). All host groups share
    # one flat host backing buffer per worker rank.
    host_num_blocks = stage_plan.host_num_blocks
    host_total_size = 0
    host_entries: list[tuple[list[str], int, int, int]] = []
    for group in host_groups:
        ordered_layers = list(group.layer_names)
        page_size = _group_page_size_bytes(group)
        layer_stride = host_num_blocks * page_size
        host_entries.append((ordered_layers, layer_stride, page_size, host_total_size))
        host_total_size += len(ordered_layers) * layer_stride

    for layer_names, layer_stride, page_size, offset in host_entries:
        kv_cache_tensors.append(
            KVCacheTensor(
                size=host_total_size,
                layers=layer_names,
                layer_stride=layer_stride,
                block_stride=page_size,
                offset=offset,
                host_resident=True,
            )
        )

    total_offloaded_layers = sum(len(g.layer_names) for g in host_groups)
    hot_desc = (
        f"; per-layer GPU hot LRU = {stage_plan.hot_num_blocks} blocks "
        f"({stage_plan.hot_bytes_per_worker / 2**30:.2f} GiB)"
        if stage_plan.hot_num_blocks > 0
        else ""
    )
    logger.info_once(
        "LayerwiseKVStream active (%s): offloaded %d layer(s) into %.2f GiB host "
        "pool (%d blocks); GPU ping-pong stage holds %d slots x %d blocks "
        "(%.2f GiB, %.1fx full-KV GPU reduction from %d->%d layers)%s; "
        "resident GPU pool = %d blocks (host layout %s).",
        vllm_config.model_config.model,
        total_offloaded_layers,
        host_total_size / 2**30,
        host_num_blocks,
        stage_plan.num_slots,
        stage_plan.stage_num_blocks,
        stage_plan.stage_bytes_per_worker / 2**30,
        total_offloaded_layers / stage_plan.num_slots,
        total_offloaded_layers,
        stage_plan.num_slots,
        hot_desc,
        device_num_blocks,
        host_layout.name,
    )

    return KVCacheConfig(
        num_blocks=device_num_blocks,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=(
            vllm_config.cache_config.prefix_cache_retention_interval
        ),
        layerwise_host_num_blocks=stage_plan.host_num_blocks,
        layerwise_stage_num_blocks=stage_plan.stage_num_blocks,
        layerwise_num_slots=stage_plan.num_slots,
        layerwise_hot_num_blocks=stage_plan.hot_num_blocks,
    )


def _compute_group_strides(
    spec: KVCacheSpec,
    num_blocks: int,
    num_layers: int,
    layout: KVCacheLayout,
    fixed_block_stride: int | None,
) -> tuple[int, ...]:
    from vllm.v1.kv_cache_interface import compute_layout_strides

    return compute_layout_strides(
        spec,
        num_blocks,
        num_layers,
        layout,
        fixed_strides=(None, fixed_block_stride, None, None, None),
    )


def _resolve_batch_memcpy_for_device(device: torch.device):
    """Return ``(fn, load_attrs, store_attrs, attrs_idx, num_attrs, max_desc)``."""
    if device.type != "cuda":
        return None
    from vllm.v1.simple_kv_offload.cuda_mem_ops import (
        CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
        CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        _CUmemcpyAttributes,
        _resolve_batch_memcpy,
        _resolve_max_batch_descriptors,
    )

    fn, num_attrs = _resolve_batch_memcpy()
    load_attrs = _CUmemcpyAttributes(srcAccessOrder=CU_MEMCPY_SRC_ACCESS_ORDER_ANY)
    store_attrs = _CUmemcpyAttributes(srcAccessOrder=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM)
    attrs_idx = ctypes.c_size_t(0)
    max_desc = _resolve_max_batch_descriptors()
    return fn, load_attrs, store_attrs, attrs_idx, num_attrs, max_desc


def _batch_memcpy_ranges(
    *,
    src_base: int,
    dst_base: int,
    src_offs: np.ndarray,
    dst_offs: np.ndarray,
    sizes: np.ndarray,
    src_flat_bytes: torch.Tensor,
    dst_flat_bytes: torch.Tensor,
    stream: Any,
    memcpy_ctx: Any | None,
    is_h2d: bool,
) -> None:
    """Copy arbitrary ``[src_offs[i]..+sizes[i]) -> [dst_offs[i]..+sizes[i])`` async."""
    count = int(src_offs.shape[0])
    if count == 0:
        return

    if memcpy_ctx is None or (
        src_flat_bytes.device.type != "cuda" and dst_flat_bytes.device.type != "cuda"
    ):
        for so, do, sz in zip(
            src_offs.tolist(), dst_offs.tolist(), sizes.tolist(), strict=True
        ):
            dst_flat_bytes[do : do + sz].copy_(src_flat_bytes[so : so + sz])
        return

    fn, load_attrs, store_attrs, attrs_idx, num_attrs, max_desc = memcpy_ctx
    attrs = load_attrs if is_h2d else store_attrs
    src_ptrs = np.uint64(src_base) + src_offs.astype(np.uint64, copy=False)
    dst_ptrs = np.uint64(dst_base) + dst_offs.astype(np.uint64, copy=False)
    sizes_u64 = sizes.astype(np.uint64, copy=False)
    fail_idx = ctypes.c_size_t(0)
    stream_handle = stream.cuda_stream if stream is not None else 0

    step = count if max_desc <= 0 else max_desc
    for off in range(0, count, step):
        cnt = min(step, count - off)
        err = fn(
            dst_ptrs[off : off + cnt].ctypes.data,
            src_ptrs[off : off + cnt].ctypes.data,
            sizes_u64[off : off + cnt].ctypes.data,
            cnt,
            ctypes.addressof(attrs),
            ctypes.byref(attrs_idx),
            num_attrs,
            ctypes.byref(fail_idx),
            stream_handle,
        )
        if err != 0:
            raise RuntimeError(
                f"LayerwiseKVStream batch memcpy failed: err={err}, "
                f"failIdx={fail_idx.value}, count={count}, "
                f"sizes0={int(sizes_u64[0])}, is_h2d={is_h2d}, "
                f"stream={hex(stream_handle)}"
            )


def _batch_memcpy_blocks(
    *,
    src_base: int,
    dst_base: int,
    src_ids: np.ndarray,
    dst_ids: np.ndarray,
    src_blocks_view: torch.Tensor,
    dst_blocks_view: torch.Tensor,
    block_bytes: int,
    stream: Any,
    memcpy_ctx: Any | None,
    is_h2d: bool,
) -> None:
    """Copy full blocks ``src_ids[i] -> dst_ids[i]`` asynchronously on ``stream``."""
    count = int(src_ids.shape[0])
    if count == 0:
        return
    stride = np.uint64(block_bytes)
    _batch_memcpy_ranges(
        src_base=src_base,
        dst_base=dst_base,
        src_offs=src_ids.astype(np.uint64, copy=False) * stride,
        dst_offs=dst_ids.astype(np.uint64, copy=False) * stride,
        sizes=np.full(count, block_bytes, dtype=np.uint64),
        src_flat_bytes=src_blocks_view.reshape(-1),
        dst_flat_bytes=dst_blocks_view.reshape(-1),
        stream=stream,
        memcpy_ctx=memcpy_ctx,
        is_h2d=is_h2d,
    )


def _recompute_slot_mapping_on_device(
    dst_slot_mapping: torch.Tensor,
    bt_tensor: torch.Tensor,
    block_size: int,
    max_blocks_per_req: int,
    tok_to_batch: torch.Tensor,
    pos_1d: torch.Tensor,
    num_tokens: int,
) -> None:
    """Recompute token slot mappings on device from remapped block tables."""
    if num_tokens <= 0:
        return
    tb = tok_to_batch[:num_tokens]
    pos = pos_1d[:num_tokens]
    valid_tok = tb >= 0
    safe_req = tb.clamp(min=0)
    blk_idx = pos // block_size
    blk_off = pos % block_size
    in_bounds = valid_tok & (blk_idx >= 0) & (blk_idx < max_blocks_per_req)
    safe_blk = blk_idx.clamp(min=0, max=max_blocks_per_req - 1)
    target_blks = bt_tensor[safe_req, safe_blk].to(torch.int64)
    valid_slot = in_bounds & (target_blks > 0)
    slot_vals = torch.where(valid_slot, target_blks * block_size + blk_off, PAD_SLOT_ID)
    dst_slot_mapping[:num_tokens].copy_(slot_vals)


@dataclass
class _LayerPlan:
    """Resolved per-layer H2D, D2D, zeroing, mirroring, and D2H plan."""

    use_hot: bool = False
    load_src_host: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64)
    )
    load_dst_ids: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64)
    )
    d2d_src_hot: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    d2d_dst_stage: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64)
    )
    zero_ids: torch.Tensor | None = None
    mirror_dirty: list[tuple[int, int, int, int]] = field(default_factory=list)
    store_src_offs: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.uint64)
    )
    store_dst_offs: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.uint64)
    )
    store_sizes: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.uint64)
    )

    @property
    def needs_load_wait(self) -> bool:
        return (
            self.load_src_host.size > 0
            or self.d2d_src_hot.size > 0
            or self.zero_ids is not None
        )


def _check_subblock_d2h_layout(
    host_view: torch.Tensor,
    stage_view: torch.Tensor,
    compact_layout: KVCacheLayout,
    host_num_blocks: int,
    stage_num_blocks: int,
    block_size: int,
    page_size_bytes: int,
) -> bool:
    """True when tokens ``[0..block_size)`` in a block form a contiguous byte run."""
    if block_size <= 0 or page_size_bytes % block_size != 0:
        return False
    if compact_layout != KVCacheLayout.LBNHC:
        return False
    token_bytes = page_size_bytes // block_size
    return bool(
        host_view.ndim == 4
        and stage_view.ndim == 4
        and host_view.shape[0] == host_num_blocks
        and stage_view.shape[0] == stage_num_blocks
        and host_view.shape[2] == block_size
        and stage_view.shape[2] == block_size
        and host_view.stride(0) * host_view.element_size() == page_size_bytes
        and stage_view.stride(0) * stage_view.element_size() == page_size_bytes
        and host_view.stride(2) * host_view.element_size() == token_bytes
        and stage_view.stride(2) * stage_view.element_size() == token_bytes
    )


class LayerwiseKVStreamGroup:
    """Host backing, 2-slot GPU stage, and per-layer hot LRU for one group."""

    def __init__(
        self,
        *,
        group_id: int,
        block_size: int,
        page_size_bytes: int,
        num_slots: int,
        stage_num_blocks: int,
        host_num_blocks: int,
        hot_num_blocks: int,
        max_num_reqs: int,
        max_blocks_per_req: int,
        ordered_layer_names: list[str],
        host_views: list[torch.Tensor],
        stage_views: list[torch.Tensor],
        hot_views: list[torch.Tensor] | None,
        layer_objs: list[Any] | None,
        compact_layout: KVCacheLayout,
        device: torch.device,
    ) -> None:
        self.group_id = group_id
        self.block_size = block_size
        self.page_size_bytes = page_size_bytes
        self.num_slots = num_slots
        self.stage_num_blocks = stage_num_blocks
        self.host_num_blocks = host_num_blocks
        self.hot_num_blocks = hot_num_blocks
        self.max_num_reqs = max_num_reqs
        self.max_blocks_per_req = max_blocks_per_req
        self.device = device

        self.ordered_layer_names = ordered_layer_names
        self.num_layers = len(ordered_layer_names)
        self.layer_to_pos = {name: idx for idx, name in enumerate(ordered_layer_names)}
        self.layer_objs = layer_objs or [None] * self.num_layers
        self.is_qsa_sparse_group = self.num_layers > 0 and all(
            obj is not None
            and hasattr(obj, "indexer")
            and hasattr(obj, "topk_indices_buffer")
            and not getattr(obj, "use_fused_qsa_prepare", False)
            for obj in self.layer_objs
        )

        # Byte views [num_blocks, page_size_bytes] + 1D flat views for sub-block DMA.
        self.host_views = host_views
        self.stage_views = stage_views
        self.hot_views = hot_views or []
        self.host_byte_views = [
            _as_block_bytes_view(v, host_num_blocks, page_size_bytes)
            for v in host_views
        ]
        self.stage_byte_views = [
            _as_block_bytes_view(v, stage_num_blocks, page_size_bytes)
            for v in stage_views
        ]
        self.hot_byte_views = [
            _as_block_bytes_view(v, hot_num_blocks, page_size_bytes)
            for v in self.hot_views
        ]
        self.host_flat_views = [v.reshape(-1) for v in self.host_byte_views]
        self.stage_flat_views = [v.reshape(-1) for v in self.stage_byte_views]
        self.hot_flat_views = [v.reshape(-1) for v in self.hot_byte_views]
        self.host_ptrs = [v.data_ptr() for v in self.host_byte_views]
        self.stage_ptrs = [v.data_ptr() for v in self.stage_byte_views]
        self.hot_ptrs = [v.data_ptr() for v in self.hot_byte_views]

        self.token_bytes = page_size_bytes // block_size if block_size > 0 else 0
        self.can_subblock_d2h = _check_subblock_d2h_layout(
            host_views[0],
            stage_views[0],
            compact_layout,
            host_num_blocks,
            stage_num_blocks,
            block_size,
            page_size_bytes,
        )

        # Per-layer LRU state (slot 0 reserved as null block).
        self.hot_cap = max(0, hot_num_blocks - 1) if self.hot_byte_views else 0
        self.hot_maps: list[OrderedDict[int, int]] = [
            OrderedDict() for _ in range(self.num_layers)
        ]
        self.hot_free: list[list[int]] = [
            list(range(self.hot_cap, 0, -1)) for _ in range(self.num_layers)
        ]

        # CPU mirror of host block IDs owned by each request slot.
        self.host_block_tables = np.zeros(
            (max_num_reqs, max_blocks_per_req), dtype=np.int32
        )
        self.host_num_blocks_per_req = np.zeros(max_num_reqs, dtype=np.int32)

        # Pinned per-layer remapped block tables for non-blocking H2D copies.
        pin_bt = device.type == "cuda"
        self.layer_bt_cpu = torch.zeros(
            (max(1, self.num_layers), max_num_reqs, max_blocks_per_req),
            dtype=torch.int32,
            pin_memory=pin_bt,
        )
        self.layer_bt_cpu_np = self.layer_bt_cpu.numpy()

        self.step_mode = "stage"
        self.uniform_bt = True
        self.layer_plans: list[_LayerPlan] = [
            _LayerPlan() for _ in range(self.num_layers)
        ]

        # Step metadata cached for dynamic sparse QSA layer planning.
        self._sparse_num_reqs = 0
        self._sparse_max_req_blocks = 0
        self._sparse_idx_mapping_np = np.empty(0, dtype=np.int64)
        self._sparse_n_comp_blocks: list[int] = []
        self._sparse_n_req_blocks: list[int] = []
        self._sparse_first_write_block: list[int] = []
        self._sparse_dirty_ranges: dict[int, tuple[int, int]] = {}

    def restore_stage_bindings(self) -> None:
        """Reset all layer modules back to static stage views (for dummy/capture)."""
        for pos, obj in enumerate(self.layer_objs):
            if obj is not None:
                obj.kv_cache = self.stage_views[pos % self.num_slots]

    def bind_layer_cache(self, layer_pos: int, use_hot: bool) -> None:
        obj = self.layer_objs[layer_pos]
        if obj is not None:
            obj.kv_cache = (
                self.hot_views[layer_pos]
                if use_hot
                else self.stage_views[layer_pos % self.num_slots]
            )

    def on_append_block_ids(
        self,
        req_index: int,
        block_ids: list[int],
        overwrite: bool,
    ) -> None:
        start = 0 if overwrite else int(self.host_num_blocks_per_req[req_index])
        end = start + len(block_ids)
        if end > self.max_blocks_per_req:
            raise RuntimeError(
                f"Layerwise host block table overflow for req {req_index}: "
                f"{end} > {self.max_blocks_per_req}"
            )
        if overwrite:
            self.host_block_tables[req_index].fill(0)
        if block_ids:
            self.host_block_tables[req_index, start:end] = block_ids
        self.host_num_blocks_per_req[req_index] = end

    def copy_host_blocks(self, copies: Sequence[KVCacheBlockCopy]) -> None:
        """Apply partial-hit CoW copies on CPU and invalidate overwritten hot slots."""
        if not copies:
            return
        src_ids = torch.tensor([c.src_block_id for c in copies], dtype=torch.int64)
        dst_ids = torch.tensor([c.dst_block_id for c in copies], dtype=torch.int64)
        dst_list = [c.dst_block_id for c in copies]
        for l_idx, host_bytes in enumerate(self.host_byte_views):
            host_bytes[dst_ids] = host_bytes[src_ids]
            if self.hot_cap > 0:
                hot_map = self.hot_maps[l_idx]
                hot_free = self.hot_free[l_idx]
                for hid in dst_list:
                    hsid = hot_map.pop(hid, None)
                    if hsid is not None:
                        hot_free.append(hsid)

    def _to_d2h_arrays(
        self,
        id_map: dict[int, int],
        dirty_ranges: dict[int, tuple[int, int]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not dirty_ranges:
            empty = np.empty(0, dtype=np.uint64)
            return empty, empty, empty
        src_offs: list[int] = []
        dst_offs: list[int] = []
        sizes: list[int] = []
        ps = self.page_size_bytes
        for hid, (off_lo, off_hi) in dirty_ranges.items():
            sid = id_map.get(hid)
            if sid is None or sid <= 0 or off_hi <= off_lo:
                continue
            src_offs.append(sid * ps + off_lo)
            dst_offs.append(hid * ps + off_lo)
            sizes.append(off_hi - off_lo)
        return (
            np.asarray(src_offs, dtype=np.uint64),
            np.asarray(dst_offs, dtype=np.uint64),
            np.asarray(sizes, dtype=np.uint64),
        )

    def _build_dirty_ranges(
        self,
        idx_mapping_np: np.ndarray,
        num_computed_tokens_np: np.ndarray,
        seq_lens_np: np.ndarray,
        max_spec_rollback: int,
    ) -> tuple[dict[int, tuple[int, int]], int]:
        """Collect per-host-block byte ranges written during this step."""
        dirty_ranges: dict[int, tuple[int, int]] = {}
        max_req_blocks = 0
        bs = self.block_size
        ps = self.page_size_bytes
        tok_bytes = self.token_bytes
        num_reqs = len(idx_mapping_np)
        for b_idx in range(num_reqs):
            r_slot = int(idx_mapping_np[b_idx])
            seq_len = int(seq_lens_np[b_idx])
            if seq_len <= 0:
                continue
            n_comp = int(num_computed_tokens_np[b_idx])
            n_req_blocks = cdiv(seq_len, bs)
            if n_req_blocks > max_req_blocks:
                max_req_blocks = n_req_blocks
            write_lo_pos = max(0, n_comp - max_spec_rollback)
            first_write_block = write_lo_pos // bs
            row = self.host_block_tables[r_slot, :n_req_blocks]
            for j in range(first_write_block, n_req_blocks):
                hid = int(row[j])
                if hid <= 0:
                    continue
                if self.can_subblock_d2h:
                    t_lo = max(0, write_lo_pos - j * bs)
                    t_hi = min(bs, seq_len - j * bs)
                    off_lo = t_lo * tok_bytes
                    off_hi = t_hi * tok_bytes
                else:
                    off_lo = 0
                    off_hi = ps
                if off_hi <= off_lo:
                    continue
                prev = dirty_ranges.get(hid)
                if prev is None:
                    dirty_ranges[hid] = (off_lo, off_hi)
                else:
                    dirty_ranges[hid] = (min(prev[0], off_lo), max(prev[1], off_hi))
        return dirty_ranges, max_req_blocks

    def _resolve_hot_slots_for_layer(
        self,
        layer_pos: int,
        needed_hids: list[int],
        load_set: set[int],
        fresh_set: set[int],
        dirty_ranges: dict[int, tuple[int, int]],
    ) -> tuple[dict[int, int], _LayerPlan]:
        """Resolve all ``needed_hids`` into ``hot_views[layer_pos]`` via LRU."""
        hot_map = self.hot_maps[layer_pos]
        hot_free = self.hot_free[layer_pos]
        protected = set(needed_hids)
        hid_to_hsid: dict[int, int] = {}
        load_host: list[int] = []
        load_hot: list[int] = []
        zero_hsids: list[int] = []

        for hid in needed_hids:
            hsid = hot_map.get(hid)
            if hsid is not None:
                hot_map.move_to_end(hid)
                if hid in fresh_set:
                    zero_hsids.append(hsid)
            else:
                if hot_free:
                    hsid = hot_free.pop()
                else:
                    evict_hid = next((k for k in hot_map if k not in protected), None)
                    assert evict_hid is not None, (
                        f"Hot LRU overflow: needed={len(needed_hids)} > "
                        f"cap={self.hot_cap}"
                    )
                    hsid = hot_map.pop(evict_hid)
                hot_map[hid] = hsid
                if hid in load_set:
                    load_host.append(hid)
                    load_hot.append(hsid)
                elif hid in fresh_set:
                    zero_hsids.append(hsid)
            hid_to_hsid[hid] = hsid

        src_offs, dst_offs, sizes = self._to_d2h_arrays(hid_to_hsid, dirty_ranges)
        zero_t = (
            async_tensor_h2d(
                np.asarray(zero_hsids, dtype=np.int64),
                device=self.device,
                dtype=torch.int64,
            )
            if zero_hsids
            else None
        )
        return hid_to_hsid, _LayerPlan(
            use_hot=True,
            load_src_host=np.asarray(load_host, dtype=np.int64),
            load_dst_ids=np.asarray(load_hot, dtype=np.int64),
            zero_ids=zero_t,
            store_src_offs=src_offs,
            store_dst_offs=dst_offs,
            store_sizes=sizes,
        )

    def _plan_stage_for_layer(
        self,
        layer_pos: int,
        hid_to_stage: dict[int, int],
        load_hids: list[int],
        fresh_stage_t: torch.Tensor | None,
        dirty_ranges: dict[int, tuple[int, int]],
        store_src_offs: np.ndarray,
        store_dst_offs: np.ndarray,
        store_sizes: np.ndarray,
    ) -> _LayerPlan:
        """Build 2-slot overflow stage plan using GPU hot hits via D2D + cold H2D."""
        hot_map = self.hot_maps[layer_pos] if self.hot_cap > 0 else None
        h2d_host: list[int] = []
        h2d_stage: list[int] = []
        d2d_hot: list[int] = []
        d2d_stage: list[int] = []

        for hid in load_hids:
            sid = hid_to_stage[hid]
            hsid = hot_map.get(hid) if hot_map is not None else None
            if hsid is not None:
                assert hot_map is not None
                hot_map.move_to_end(hid)
                d2d_hot.append(hsid)
                d2d_stage.append(sid)
            else:
                h2d_host.append(hid)
                h2d_stage.append(sid)

        mirror_dirty: list[tuple[int, int, int, int]] = []
        if hot_map is not None and dirty_ranges:
            for hid, (off_lo, off_hi) in dirty_ranges.items():
                hsid = hot_map.get(hid)
                if hsid is not None and off_hi > off_lo:
                    hot_map.move_to_end(hid)
                    mirror_dirty.append((hsid, hid_to_stage[hid], off_lo, off_hi))

        return _LayerPlan(
            use_hot=False,
            load_src_host=np.asarray(h2d_host, dtype=np.int64),
            load_dst_ids=np.asarray(h2d_stage, dtype=np.int64),
            d2d_src_hot=np.asarray(d2d_hot, dtype=np.int64),
            d2d_dst_stage=np.asarray(d2d_stage, dtype=np.int64),
            zero_ids=fresh_stage_t,
            mirror_dirty=mirror_dirty,
            store_src_offs=store_src_offs,
            store_dst_offs=store_dst_offs,
            store_sizes=store_sizes,
        )

    def plan_dense_step(
        self,
        idx_mapping_np: np.ndarray,
        num_computed_tokens_np: np.ndarray,
        seq_lens_np: np.ndarray,
        max_spec_rollback: int = 0,
    ) -> torch.Tensor:
        """Plan hot or stage execution across all layers; return block table 0."""
        num_reqs = len(idx_mapping_np)
        bs = self.block_size

        active_order: list[int] = []
        active_seen: set[int] = set()
        load_order: list[int] = []
        load_set: set[int] = set()
        fresh_set: set[int] = set()
        req_slices: list[tuple[int, int, np.ndarray]] = []

        for b_idx in range(num_reqs):
            r_slot = int(idx_mapping_np[b_idx])
            seq_len = int(seq_lens_np[b_idx])
            if seq_len <= 0:
                continue
            n_comp = int(num_computed_tokens_np[b_idx])
            n_req_blocks = cdiv(seq_len, bs)
            n_comp_blocks = cdiv(n_comp, bs)
            first_write_block = max(0, n_comp - max_spec_rollback) // bs
            row = self.host_block_tables[r_slot, :n_req_blocks]
            req_slices.append((b_idx, n_req_blocks, row))
            for j in range(n_req_blocks):
                hid = int(row[j])
                if hid <= 0:
                    continue
                if hid not in active_seen:
                    active_seen.add(hid)
                    active_order.append(hid)
                if j < n_comp_blocks and hid not in load_set:
                    load_set.add(hid)
                    load_order.append(hid)
                if j >= first_write_block and hid not in load_set:
                    fresh_set.add(hid)

        dirty_ranges, max_req_blocks = self._build_dirty_ranges(
            idx_mapping_np, num_computed_tokens_np, seq_lens_np, max_spec_rollback
        )

        if self.hot_cap > 0 and len(active_order) <= self.hot_cap:
            self.step_mode = "hot"
            for l_pos in range(self.num_layers):
                hid_to_hsid, plan = self._resolve_hot_slots_for_layer(
                    l_pos, active_order, load_set, fresh_set, dirty_ranges
                )
                self.layer_plans[l_pos] = plan
                bt_out = self.layer_bt_cpu_np[l_pos, :num_reqs]
                bt_out.fill(0)
                for b_idx, _, row in req_slices:
                    for j, hid_raw in enumerate(row.tolist()):
                        if hid_raw > 0:
                            bt_out[b_idx, j] = hid_to_hsid[hid_raw]
            self.uniform_bt = self.num_layers <= 1 or all(
                np.array_equal(
                    self.layer_bt_cpu_np[0, :num_reqs, :max_req_blocks],
                    self.layer_bt_cpu_np[l_pos, :num_reqs, :max_req_blocks],
                )
                for l_pos in range(1, self.num_layers)
            )
            return self.layer_bt_cpu[0, :num_reqs]

        self.step_mode = "stage"
        self.uniform_bt = True
        hid_to_stage: dict[int, int] = {}
        bt_out = self.layer_bt_cpu_np[0, :num_reqs]
        bt_out.fill(0)
        for hid in active_order:
            sid = len(hid_to_stage) + 1
            if sid >= self.stage_num_blocks:
                raise RuntimeError(
                    f"LayerwiseKVStream stage overflow: batch needs >={sid} "
                    f"blocks, stage_num_blocks={self.stage_num_blocks}. "
                    "Increase VLLM_KV_LAYERWISE_OFFLOAD_STAGE_BLOCKS or "
                    "reduce concurrency / max_model_len."
                )
            hid_to_stage[hid] = sid
        for b_idx, _, row in req_slices:
            for j, hid_raw in enumerate(row.tolist()):
                if hid_raw > 0:
                    bt_out[b_idx, j] = hid_to_stage[hid_raw]

        fresh_stage_ids = [hid_to_stage[hid] for hid in fresh_set]
        fresh_stage_t = (
            async_tensor_h2d(
                np.asarray(fresh_stage_ids, dtype=np.int64),
                device=self.device,
                dtype=torch.int64,
            )
            if fresh_stage_ids
            else None
        )
        store_src_offs, store_dst_offs, store_sizes = self._to_d2h_arrays(
            hid_to_stage, dirty_ranges
        )
        for l_pos in range(self.num_layers):
            self.layer_plans[l_pos] = self._plan_stage_for_layer(
                l_pos,
                hid_to_stage,
                load_order,
                fresh_stage_t,
                dirty_ranges,
                store_src_offs,
                store_dst_offs,
                store_sizes,
            )
        return self.layer_bt_cpu[0, :num_reqs]

    def plan_sparse_qsa_step(
        self,
        idx_mapping_np: np.ndarray,
        num_computed_tokens_np: np.ndarray,
        seq_lens_np: np.ndarray,
        max_spec_rollback: int = 0,
    ) -> None:
        """Cache step metadata for per-layer QSA top-k block demand resolution."""
        self.step_mode = "sparse_qsa"
        self.uniform_bt = False
        num_reqs = len(idx_mapping_np)
        bs = self.block_size
        self._sparse_num_reqs = num_reqs
        self._sparse_idx_mapping_np = np.asarray(idx_mapping_np, dtype=np.int64)
        n_comp_list: list[int] = []
        n_req_list: list[int] = []
        first_w_list: list[int] = []
        max_blks = 0
        for b_idx in range(num_reqs):
            seq_len = int(seq_lens_np[b_idx])
            n_comp = int(num_computed_tokens_np[b_idx])
            n_req_blks = cdiv(seq_len, bs) if seq_len > 0 else 0
            n_comp_blks = cdiv(n_comp, bs) if n_comp > 0 else 0
            first_w = max(0, n_comp - max_spec_rollback) // bs
            n_req_list.append(n_req_blks)
            n_comp_list.append(n_comp_blks)
            first_w_list.append(first_w)
            if n_req_blks > max_blks:
                max_blks = n_req_blks
        self._sparse_n_req_blocks = n_req_list
        self._sparse_n_comp_blocks = n_comp_list
        self._sparse_first_write_block = first_w_list
        self._sparse_max_req_blocks = max_blks
        self._sparse_dirty_ranges, _ = self._build_dirty_ranges(
            idx_mapping_np, num_computed_tokens_np, seq_lens_np, max_spec_rollback
        )

    def resolve_sparse_qsa_layer(
        self,
        layer_pos: int,
        mask_np: np.ndarray,
    ) -> tuple[_LayerPlan, torch.Tensor]:
        """Resolve only top-k selected + dirty blocks for QSA layer ``layer_pos``."""
        num_reqs = self._sparse_num_reqs
        max_blk = self._sparse_max_req_blocks
        needed_order: list[int] = []
        needed_seen: set[int] = set()
        load_order: list[int] = []
        load_set: set[int] = set()
        fresh_set: set[int] = set()
        selected_pairs: list[tuple[int, int, int]] = []

        for b_idx in range(num_reqs):
            n_req_b = self._sparse_n_req_blocks[b_idx]
            if n_req_b <= 0:
                continue
            first_w = self._sparse_first_write_block[b_idx]
            n_comp_b = self._sparse_n_comp_blocks[b_idx]
            r_slot = int(self._sparse_idx_mapping_np[b_idx])
            row = self.host_block_tables[r_slot, :n_req_b]
            if first_w < n_req_b and max_blk > 0:
                mask_np[b_idx, first_w:n_req_b] = True
            col_idxs = np.flatnonzero(mask_np[b_idx, :n_req_b])
            for j_raw in col_idxs.tolist():
                hid = int(row[j_raw])
                if hid <= 0:
                    continue
                selected_pairs.append((b_idx, j_raw, hid))
                if hid not in needed_seen:
                    needed_seen.add(hid)
                    needed_order.append(hid)
                if j_raw < n_comp_b and hid not in load_set:
                    load_set.add(hid)
                    load_order.append(hid)
                if j_raw >= first_w and hid not in load_set:
                    fresh_set.add(hid)

        bt_out = self.layer_bt_cpu_np[layer_pos, :num_reqs]
        bt_out.fill(0)

        if self.hot_cap > 0 and len(needed_order) <= self.hot_cap:
            hid_to_hsid, plan = self._resolve_hot_slots_for_layer(
                layer_pos,
                needed_order,
                load_set,
                fresh_set,
                self._sparse_dirty_ranges,
            )
            for b_idx, j_col, hid in selected_pairs:
                bt_out[b_idx, j_col] = hid_to_hsid[hid]
            self.layer_plans[layer_pos] = plan
            return plan, self.layer_bt_cpu[layer_pos, :num_reqs]

        hid_to_stage: dict[int, int] = {}
        for hid in needed_order:
            sid = len(hid_to_stage) + 1
            if sid >= self.stage_num_blocks:
                raise RuntimeError(
                    f"LayerwiseKVStream stage overflow: QSA layer needs >={sid} "
                    f"blocks, stage_num_blocks={self.stage_num_blocks}."
                )
            hid_to_stage[hid] = sid
        for b_idx, j_col, hid in selected_pairs:
            bt_out[b_idx, j_col] = hid_to_stage[hid]
        fresh_ids = [hid_to_stage[hid] for hid in fresh_set]
        fresh_t = (
            async_tensor_h2d(
                np.asarray(fresh_ids, dtype=np.int64),
                device=self.device,
                dtype=torch.int64,
            )
            if fresh_ids
            else None
        )
        store_src_offs, store_dst_offs, store_sizes = self._to_d2h_arrays(
            hid_to_stage, self._sparse_dirty_ranges
        )
        plan = self._plan_stage_for_layer(
            layer_pos,
            hid_to_stage,
            load_order,
            fresh_t,
            self._sparse_dirty_ranges,
            store_src_offs,
            store_dst_offs,
            store_sizes,
        )
        self.layer_plans[layer_pos] = plan
        return plan, self.layer_bt_cpu[layer_pos, :num_reqs]

    def plan_step(
        self,
        idx_mapping_np: np.ndarray,
        num_computed_tokens_np: np.ndarray,
        seq_lens_np: np.ndarray,
        max_spec_rollback: int = 0,
    ) -> torch.Tensor:
        """Backward-compatible wrapper returning step block table 0."""
        return self.plan_dense_step(
            idx_mapping_np=idx_mapping_np,
            num_computed_tokens_np=num_computed_tokens_np,
            seq_lens_np=seq_lens_np,
            max_spec_rollback=max_spec_rollback,
        )


class LayerwiseKVStreamer:
    """Orchestrates host-backed ping-pong + hot-LRU KV streaming across groups."""

    def __init__(
        self,
        *,
        groups: dict[int, LayerwiseKVStreamGroup],
        host_backing: torch.Tensor,
        pinned_tensors: list[torch.Tensor],
        stage_backing: torch.Tensor,
        hot_backing: torch.Tensor | None,
        device: torch.device,
        num_slots: int,
        qsa_sparse_enabled: bool = True,
    ) -> None:
        self.groups = groups
        self.host_backing = host_backing
        self.pinned_tensors = pinned_tensors
        self.stage_backing = stage_backing
        self.hot_backing = hot_backing
        self.device = device
        self.num_slots = num_slots
        self._qsa_sparse_enabled = qsa_sparse_enabled
        self._has_hot_cache = any(g.hot_cap > 0 for g in groups.values())

        self.layer_to_group: dict[str, LayerwiseKVStreamGroup] = {}
        for g in groups.values():
            for name in g.ordered_layer_names:
                self.layer_to_group[name] = g

        self._is_cuda = device.type == "cuda"
        self._memcpy_ctx = _resolve_batch_memcpy_for_device(device)
        if self._is_cuda:
            low_pri, _ = torch.cuda.Stream.priority_range()
            self.load_stream: torch.cuda.Stream | None = torch.cuda.Stream(
                device=device, priority=low_pri
            )
            self.store_stream: torch.cuda.Stream | None = torch.cuda.Stream(
                device=device, priority=low_pri
            )
            self._load_done = [
                torch.Event(enable_timing=False) for _ in range(num_slots)
            ]
            self._compute_done = [
                torch.Event(enable_timing=False) for _ in range(num_slots)
            ]
            self._store_done = [
                torch.Event(enable_timing=False) for _ in range(num_slots)
            ]
            self._layer_load_done = {
                name: torch.Event(enable_timing=False) for name in self.layer_to_group
            }
        else:
            self.load_stream = None
            self.store_stream = None
            self._load_done = []
            self._compute_done = []
            self._store_done = []
            self._layer_load_done = {}

        self._step_active = False
        self._slot_computed_this_step = [False] * num_slots
        self._slot_stored_this_step = [False] * num_slots
        self._pending_store_wait = False
        self._layers_seen_this_step = 0

        # Active step tensors for dynamic per-layer BT / slot updates.
        self._step_num_reqs = 0
        self._step_num_reqs_padded = 0
        self._step_num_tokens_padded = 0
        self._step_actual_tokens = 0
        self._step_tok_to_batch: torch.Tensor | None = None
        self._step_pos_1d: torch.Tensor | None = None
        self._step_block_tables: BlockTables | None = None

    def handles_group(self, group_id: int) -> bool:
        return group_id in self.groups

    def is_sparse_qsa_step(self, layer_name: str) -> bool:
        """True when ``layer_name`` uses QSA sparse top-k on-demand fetching."""
        if not self._step_active:
            return False
        group = self.layer_to_group.get(layer_name)
        return group is not None and group.step_mode == "sparse_qsa"

    def on_append_block_ids(
        self,
        group_id: int,
        req_index: int,
        block_ids: list[int],
        overwrite: bool,
    ) -> None:
        group = self.groups.get(group_id)
        if group is not None:
            group.on_append_block_ids(req_index, block_ids, overwrite)

    def copy_host_blocks(self, copies: Sequence[KVCacheBlockCopy] | None) -> None:
        if not copies:
            return
        self.wait_for_stores()
        for group in self.groups.values():
            group.copy_host_blocks(copies)

    def wait_for_stores(self) -> None:
        """Ensure all asynchronous D2H writebacks into host memory have landed."""
        if not self._pending_store_wait:
            return
        if self._is_cuda and self.store_stream is not None:
            self.store_stream.synchronize()
        self._pending_store_wait = False

    def prepare_step(
        self,
        *,
        dummy_run: bool,
        num_reqs: int,
        idx_mapping_np: np.ndarray | None,
        num_computed_tokens_np: np.ndarray | None,
        seq_lens_np: np.ndarray | None,
        query_start_loc_np: np.ndarray | None,
        positions: torch.Tensor | None,
        num_tokens_padded: int,
        block_tables: BlockTables,
        num_reqs_padded: int,
        max_spec_rollback: int = 0,
    ) -> None:
        """Build transfer plan, remap block tables & slots on device, prefetch L0."""
        if self._is_cuda and self._pending_store_wait:
            if self.load_stream is not None and self.store_stream is not None:
                self.load_stream.wait_stream(self.store_stream)
            if self.store_stream is not None and self._has_hot_cache:
                torch.cuda.current_stream(self.device).wait_stream(self.store_stream)
            self._pending_store_wait = False
        self._slot_computed_this_step = [False] * self.num_slots
        self._slot_stored_this_step = [False] * self.num_slots
        self._layers_seen_this_step = 0

        if (
            dummy_run
            or num_reqs <= 0
            or idx_mapping_np is None
            or num_computed_tokens_np is None
            or seq_lens_np is None
            or query_start_loc_np is None
            or positions is None
        ):
            self._step_active = False
            self._step_tok_to_batch = None
            self._step_pos_1d = None
            self._step_block_tables = None
            for gid, group in self.groups.items():
                group.step_mode = "stage"
                group.restore_stage_bindings()
                block_tables.input_block_tables[gid][:num_reqs_padded].zero_()
                block_tables.slot_mappings[gid][:num_tokens_padded].fill_(PAD_SLOT_ID)
            return

        qsl = query_start_loc_np[: num_reqs + 1]
        actual_tokens = int(qsl[num_reqs])
        tok_to_batch_np = np.full(num_tokens_padded, -1, dtype=np.int64)
        if actual_tokens > 0:
            q_counts = qsl[1:] - qsl[:-1]
            tok_to_batch_np[:actual_tokens] = np.repeat(
                np.arange(num_reqs, dtype=np.int64), q_counts
            )
        tok_to_batch = async_tensor_h2d(
            tok_to_batch_np, device=self.device, dtype=torch.int64
        )
        pos_1d = positions[0] if positions.ndim == 2 else positions
        pos_1d = pos_1d[:num_tokens_padded].to(torch.int64)

        self._step_num_reqs = num_reqs
        self._step_num_reqs_padded = num_reqs_padded
        self._step_num_tokens_padded = num_tokens_padded
        self._step_actual_tokens = actual_tokens
        self._step_tok_to_batch = tok_to_batch
        self._step_pos_1d = pos_1d
        self._step_block_tables = block_tables

        for gid, group in self.groups.items():
            est_active_blocks = sum(
                cdiv(int(seq_lens_np[b]), group.block_size)
                for b in range(num_reqs)
                if int(seq_lens_np[b]) > 0
            )
            if (
                group.is_qsa_sparse_group
                and actual_tokens <= 32
                and self._qsa_sparse_enabled
                and group.hot_cap > 0
                and est_active_blocks > group.hot_cap
            ):
                group.plan_sparse_qsa_step(
                    idx_mapping_np=idx_mapping_np,
                    num_computed_tokens_np=num_computed_tokens_np,
                    seq_lens_np=seq_lens_np,
                    max_spec_rollback=max_spec_rollback,
                )
                if num_reqs_padded > num_reqs:
                    block_tables.input_block_tables[gid][
                        num_reqs:num_reqs_padded
                    ].zero_()
                continue

            bt_cpu = group.plan_dense_step(
                idx_mapping_np=idx_mapping_np,
                num_computed_tokens_np=num_computed_tokens_np,
                seq_lens_np=seq_lens_np,
                max_spec_rollback=max_spec_rollback,
            )
            if group.uniform_bt:
                dst_bt = block_tables.input_block_tables[gid]
                dst_bt[:num_reqs, : group.max_blocks_per_req].copy_(
                    bt_cpu, non_blocking=self._is_cuda
                )
                if num_reqs_padded > num_reqs:
                    dst_bt[num_reqs:num_reqs_padded].zero_()
                _recompute_slot_mapping_on_device(
                    block_tables.slot_mappings[gid],
                    dst_bt,
                    group.block_size,
                    group.max_blocks_per_req,
                    tok_to_batch,
                    pos_1d,
                    num_tokens_padded,
                )

        if self._is_cuda and self.load_stream is not None:
            self.load_stream.wait_stream(torch.cuda.current_stream(self.device))

        self._step_active = True
        for group in self.groups.values():
            if group.num_layers > 0 and group.step_mode != "sparse_qsa":
                self._launch_layer_load(group, 0)

    def _copy_d2d_to_stage(
        self,
        group: LayerwiseKVStreamGroup,
        layer_pos: int,
        slot: int,
        plan: _LayerPlan,
    ) -> None:
        if plan.d2d_src_hot.size == 0:
            return
        _batch_memcpy_blocks(
            src_base=group.hot_ptrs[layer_pos],
            dst_base=group.stage_ptrs[slot],
            src_ids=plan.d2d_src_hot,
            dst_ids=plan.d2d_dst_stage,
            src_blocks_view=group.hot_byte_views[layer_pos],
            dst_blocks_view=group.stage_byte_views[slot],
            block_bytes=group.page_size_bytes,
            stream=self.load_stream,
            memcpy_ctx=self._memcpy_ctx,
            is_h2d=False,
        )

    def _execute_layer_load(
        self, group: LayerwiseKVStreamGroup, layer_pos: int, plan: _LayerPlan
    ) -> None:
        slot = layer_pos % self.num_slots
        if plan.use_hot:
            dst_view = group.hot_byte_views[layer_pos]
            dst_flat = group.hot_flat_views[layer_pos]
            dst_ptr = group.hot_ptrs[layer_pos]
        else:
            dst_view = group.stage_byte_views[slot]
            dst_flat = group.stage_flat_views[slot]
            dst_ptr = group.stage_ptrs[slot]

        if plan.load_src_host.size > 0:
            stride = np.uint64(group.page_size_bytes)
            _batch_memcpy_ranges(
                src_base=group.host_ptrs[layer_pos],
                dst_base=dst_ptr,
                src_offs=plan.load_src_host.astype(np.uint64, copy=False) * stride,
                dst_offs=plan.load_dst_ids.astype(np.uint64, copy=False) * stride,
                sizes=np.full(
                    plan.load_src_host.shape[0], group.page_size_bytes, dtype=np.uint64
                ),
                src_flat_bytes=group.host_flat_views[layer_pos],
                dst_flat_bytes=dst_flat,
                stream=self.load_stream,
                memcpy_ctx=self._memcpy_ctx,
                is_h2d=True,
            )
        if not plan.use_hot and plan.d2d_src_hot.size > 0:
            self._copy_d2d_to_stage(group, layer_pos, slot, plan)
        if plan.zero_ids is not None:
            dst_view.index_fill_(0, plan.zero_ids, 0)

    def _launch_layer_load(self, group: LayerwiseKVStreamGroup, layer_pos: int) -> None:
        plan = group.layer_plans[layer_pos]
        if not plan.needs_load_wait:
            return
        slot = layer_pos % self.num_slots
        if self._is_cuda and self.load_stream is not None:
            if not plan.use_hot:
                if self._slot_computed_this_step[slot]:
                    self.load_stream.wait_event(self._compute_done[slot])
                if self._slot_stored_this_step[slot]:
                    self.load_stream.wait_event(self._store_done[slot])
            with torch.cuda.stream(self.load_stream):
                self._execute_layer_load(group, layer_pos, plan)
            if plan.use_hot:
                self._layer_load_done[group.ordered_layer_names[layer_pos]].record(
                    self.load_stream
                )
            else:
                self._load_done[slot].record(self.load_stream)
        else:
            self._execute_layer_load(group, layer_pos, plan)

    def _apply_layer_block_table_and_slots(
        self, group: LayerwiseKVStreamGroup, layer_pos: int, bt_cpu: torch.Tensor
    ) -> None:
        assert self._step_block_tables is not None
        assert self._step_tok_to_batch is not None
        assert self._step_pos_1d is not None
        gid = group.group_id
        dst_bt = self._step_block_tables.input_block_tables[gid]
        dst_bt[: self._step_num_reqs, : group.max_blocks_per_req].copy_(
            bt_cpu, non_blocking=self._is_cuda
        )
        if self._step_num_reqs_padded > self._step_num_reqs:
            dst_bt[self._step_num_reqs : self._step_num_reqs_padded].zero_()
        _recompute_slot_mapping_on_device(
            self._step_block_tables.slot_mappings[gid],
            dst_bt,
            group.block_size,
            group.max_blocks_per_req,
            self._step_tok_to_batch,
            self._step_pos_1d,
            self._step_num_tokens_padded,
        )

    def before_layer(self, layer_name: str) -> None:
        """Bind hot/stage KV view, wait for load if needed, and prefetch l + 1."""
        if not self._step_active:
            return
        group = self.layer_to_group.get(layer_name)
        if group is None:
            return
        layer_pos = group.layer_to_pos[layer_name]
        plan = group.layer_plans[layer_pos]
        slot = layer_pos % self.num_slots

        group.bind_layer_cache(layer_pos, plan.use_hot)
        if not group.uniform_bt:
            self._apply_layer_block_table_and_slots(
                group, layer_pos, group.layer_bt_cpu[layer_pos, : self._step_num_reqs]
            )

        if self._layers_seen_this_step != layer_pos:
            self._launch_layer_load(group, layer_pos)

        if plan.needs_load_wait and self._is_cuda and self.load_stream is not None:
            cur_stream = torch.cuda.current_stream(self.device)
            ev = (
                self._layer_load_done[layer_name]
                if plan.use_hot
                else self._load_done[slot]
            )
            cur_stream.wait_event(ev)

        if layer_pos + 1 < group.num_layers:
            self._launch_layer_load(group, layer_pos + 1)

    def prepare_sparse_qsa_layer(
        self,
        layer_name: str,
        selected: torch.Tensor,
        token_to_req: torch.Tensor,
        main_metadata: Any,
    ) -> None:
        """Fetch only top-k selected + active write blocks for one QSA layer."""
        if not self._step_active:
            return
        group = self.layer_to_group.get(layer_name)
        if group is None or group.step_mode != "sparse_qsa":
            return
        layer_pos = group.layer_to_pos[layer_name]
        num_reqs = group._sparse_num_reqs
        max_blk = group._sparse_max_req_blocks

        if max_blk > 0 and num_reqs > 0:
            sentinel = num_reqs * max_blk
            mask_flat = torch.zeros(
                sentinel + 1, dtype=torch.bool, device=selected.device
            )
            if selected.numel() > 0:
                tr = token_to_req[: selected.shape[0]].to(torch.int64)[:, None]
                valid = (selected >= 0) & (tr >= 0) & (tr < num_reqs)
                blk = torch.where(
                    valid, selected.to(torch.int64) // group.block_size, 0
                ).clamp(0, max_blk - 1)
                req_m = torch.where(valid, tr, 0).clamp(0, num_reqs - 1)
                lin = torch.where(valid, req_m * max_blk + blk, sentinel).reshape(-1)
                mask_flat.index_fill_(0, lin, True)
            mask_np = mask_flat[:sentinel].view(num_reqs, max_blk).cpu().numpy()
        else:
            mask_np = np.zeros((max(1, num_reqs), 1), dtype=bool)

        plan, bt_cpu = group.resolve_sparse_qsa_layer(layer_pos, mask_np)
        group.bind_layer_cache(layer_pos, plan.use_hot)

        if self._step_block_tables is not None:
            self._apply_layer_block_table_and_slots(group, layer_pos, bt_cpu)
        gid = group.group_id
        bt_ptr = (
            self._step_block_tables.input_block_tables[gid].data_ptr()
            if self._step_block_tables is not None
            else None
        )
        if main_metadata is not None and main_metadata.block_table.data_ptr() != bt_ptr:
            dst_bt = main_metadata.block_table
            n_cols = min(dst_bt.shape[1], group.max_blocks_per_req)
            dst_bt[:num_reqs, :n_cols].copy_(
                bt_cpu[:, :n_cols], non_blocking=self._is_cuda
            )
            if self._step_tok_to_batch is not None and self._step_pos_1d is not None:
                n_sm = min(
                    main_metadata.slot_mapping.shape[0], self._step_num_tokens_padded
                )
                _recompute_slot_mapping_on_device(
                    main_metadata.slot_mapping,
                    dst_bt,
                    group.block_size,
                    n_cols,
                    self._step_tok_to_batch,
                    self._step_pos_1d,
                    n_sm,
                )

        if plan.needs_load_wait:
            if self._is_cuda and self.load_stream is not None:
                self.load_stream.wait_stream(torch.cuda.current_stream(self.device))
            self._launch_layer_load(group, layer_pos)
            if self._is_cuda and self.load_stream is not None:
                cur_stream = torch.cuda.current_stream(self.device)
                ev = (
                    self._layer_load_done[layer_name]
                    if plan.use_hot
                    else self._load_done[layer_pos % self.num_slots]
                )
                cur_stream.wait_event(ev)

    def after_layer(self, layer_name: str) -> None:
        """Mirror overflow dirty slices to hot cache and queue async sub-block D2H."""
        if not self._step_active:
            return
        group = self.layer_to_group.get(layer_name)
        if group is None:
            return
        layer_pos = group.layer_to_pos[layer_name]
        plan = group.layer_plans[layer_pos]
        slot = layer_pos % self.num_slots
        self._layers_seen_this_step = layer_pos + 1

        if plan.mirror_dirty and not plan.use_hot:
            src_v = group.stage_byte_views[slot]
            dst_v = group.hot_byte_views[layer_pos]
            for hsid, sid, off_lo, off_hi in plan.mirror_dirty:
                dst_v[hsid, off_lo:off_hi].copy_(src_v[sid, off_lo:off_hi])

        if plan.use_hot:
            src_flat = group.hot_flat_views[layer_pos]
            src_base = group.hot_ptrs[layer_pos]
        else:
            src_flat = group.stage_flat_views[slot]
            src_base = group.stage_ptrs[slot]

        if self._is_cuda and self.store_stream is not None:
            cur_stream = torch.cuda.current_stream(self.device)
            self._compute_done[slot].record(cur_stream)
            if not plan.use_hot:
                self._slot_computed_this_step[slot] = True
            if plan.store_src_offs.size > 0:
                self.store_stream.wait_event(self._compute_done[slot])
                with torch.cuda.stream(self.store_stream):
                    _batch_memcpy_ranges(
                        src_base=src_base,
                        dst_base=group.host_ptrs[layer_pos],
                        src_offs=plan.store_src_offs,
                        dst_offs=plan.store_dst_offs,
                        sizes=plan.store_sizes,
                        src_flat_bytes=src_flat,
                        dst_flat_bytes=group.host_flat_views[layer_pos],
                        stream=self.store_stream,
                        memcpy_ctx=self._memcpy_ctx,
                        is_h2d=False,
                    )
                if not plan.use_hot:
                    self._store_done[slot].record(self.store_stream)
                    self._slot_stored_this_step[slot] = True
                self._pending_store_wait = True
        elif plan.store_src_offs.size > 0:
            _batch_memcpy_ranges(
                src_base=src_base,
                dst_base=group.host_ptrs[layer_pos],
                src_offs=plan.store_src_offs,
                dst_offs=plan.store_dst_offs,
                sizes=plan.store_sizes,
                src_flat_bytes=src_flat,
                dst_flat_bytes=group.host_flat_views[layer_pos],
                stream=None,
                memcpy_ctx=None,
                is_h2d=False,
            )

    def finish_step(self) -> None:
        """Mark the current forward step inactive (stores remain async)."""
        self._step_active = False

    def shutdown(self) -> None:
        """Synchronize pending copies and unregister pinned host backing."""
        self.finish_step()
        try:
            self.wait_for_stores()
        except Exception:
            logger.debug("Ignoring store sync error during shutdown", exc_info=True)
        for tensor in self.pinned_tensors:
            try:
                unpin_tensor(tensor)
            except Exception:
                logger.debug("Ignoring unpin error during shutdown", exc_info=True)
        self.pinned_tensors.clear()


def _as_block_bytes_view(
    tensor: torch.Tensor, num_blocks: int, page_size_bytes: int
) -> torch.Tensor:
    storage = tensor.untyped_storage()
    byte_off = tensor.storage_offset() * tensor.element_size()
    flat = torch.empty(0, dtype=torch.int8, device=tensor.device).set_(storage)
    span = num_blocks * page_size_bytes
    assert flat.numel() >= byte_off + span, (
        f"Layer cache view requires {byte_off + span} bytes, got {flat.numel()}."
    )
    return flat[byte_off : byte_off + span].view(num_blocks, page_size_bytes)


def _allocate_pinned_host_backing(
    total_bytes: int, pin: bool
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    if total_bytes <= 0:
        return torch.empty(0, dtype=torch.int8, device="cpu"), []
    if not pin:
        return torch.zeros(total_bytes, dtype=torch.int8, device="cpu"), []
    padded = round_up(total_bytes, _HOST_PAGE_BYTES)
    raw = torch.zeros(padded + _HOST_PAGE_BYTES, dtype=torch.int8, device="cpu")
    aligned_off = (-raw.data_ptr()) % _HOST_PAGE_BYTES
    registered = raw[aligned_off : aligned_off + padded]
    pin_tensor(registered)
    return registered[:total_bytes], [registered]


def allocate_layerwise_kv_caches(
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
    device: torch.device,
    kernel_block_sizes: list[int],
    forward_context: dict[str, Any],
    block_tables: BlockTables,
    allocate: Callable[[int], torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], LayerwiseKVStreamer]:
    """Allocate resident device caches, pinned host KV, 2-slot stage, and hot LRU."""
    assert kv_cache_config.layerwise_host_num_blocks is not None
    assert kv_cache_config.layerwise_stage_num_blocks is not None

    device_layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    compact_layout = _compact_host_layout_for(device_layout)
    num_slots = kv_cache_config.layerwise_num_slots
    stage_num_blocks = kv_cache_config.layerwise_stage_num_blocks
    host_num_blocks = kv_cache_config.layerwise_host_num_blocks
    hot_num_blocks = kv_cache_config.layerwise_hot_num_blocks

    # 1. Allocate normal resident device KV caches (GDN, SWA, Indexer, Conv, Draft).
    device_config = KVCacheConfig(
        num_blocks=kv_cache_config.num_blocks,
        kv_cache_tensors=[
            t for t in kv_cache_config.kv_cache_tensors if not t.host_resident
        ],
        kv_cache_groups=kv_cache_config.kv_cache_groups,
        prefix_cache_retention_interval=(
            kv_cache_config.prefix_cache_retention_interval
        ),
    )
    kv_caches = allocate_kv_cache(
        device_config,
        device,
        device_layout,
        kernel_block_sizes,
        allocate=allocate,
    )

    # 2. Allocate single pinned host buffer for all LAYERWISE_HOST tensors.
    host_tensors = [t for t in kv_cache_config.kv_cache_tensors if t.host_resident]
    host_total_size = max((t.size for t in host_tensors), default=0)
    pin_host = device.type == "cuda"
    host_backing, pinned_tensors = _allocate_pinned_host_backing(
        host_total_size, pin=pin_host
    )

    host_groups_by_id = [
        (gid, g)
        for gid, g in enumerate(kv_cache_config.kv_cache_groups)
        if g.role == KVCacheGroupRole.LAYERWISE_HOST
    ]
    total_stage_bytes = sum(
        num_slots * stage_num_blocks * _group_page_size_bytes(g)
        for _, g in host_groups_by_id
    )
    total_hot_bytes = (
        sum(
            len(g.layer_names) * hot_num_blocks * _group_page_size_bytes(g)
            for _, g in host_groups_by_id
        )
        if hot_num_blocks > 0
        else 0
    )

    try:
        # Staging and hot caches sit outside ExtensibleKVCache device_config.
        stage_backing = torch.zeros(total_stage_bytes, dtype=torch.int8, device=device)
        hot_backing = (
            torch.zeros(total_hot_bytes, dtype=torch.int8, device=device)
            if total_hot_bytes > 0
            else None
        )

        streamer_groups: dict[int, LayerwiseKVStreamGroup] = {}
        stage_offset = 0
        hot_offset = 0
        tensor_by_first_layer = {t.layers[0]: t for t in host_tensors}

        for gid, group in host_groups_by_id:
            ordered_names = list(group.layer_names)
            host_tensor = tensor_by_first_layer[ordered_names[0]]
            group_spec = group.kv_cache_spec
            first_spec = (
                group_spec.first_spec
                if isinstance(group_spec, UniformTypeKVCacheSpecs)
                else group_spec
            )
            kbs = layer_kernel_block_size(gid, kernel_block_sizes)
            host_views = create_kv_cache_views(
                host_backing,
                first_spec,
                host_num_blocks,
                compact_layout,
                host_tensor,
                kernel_block_size=kbs,
            )

            page_size = _group_page_size_bytes(group)
            stage_layer_stride = stage_num_blocks * page_size
            stage_tensor_spec = KVCacheTensor(
                size=total_stage_bytes,
                layers=[f"__stage_{gid}_{s}" for s in range(num_slots)],
                layer_stride=stage_layer_stride,
                block_stride=page_size,
                offset=stage_offset,
                host_resident=False,
            )
            stage_offset += num_slots * stage_layer_stride
            stage_views = create_kv_cache_views(
                stage_backing,
                first_spec,
                stage_num_blocks,
                compact_layout,
                stage_tensor_spec,
                kernel_block_size=kbs,
            )

            hot_views: list[torch.Tensor] | None = None
            if hot_backing is not None and hot_num_blocks > 0:
                hot_layer_stride = hot_num_blocks * page_size
                hot_tensor_spec = KVCacheTensor(
                    size=total_hot_bytes,
                    layers=ordered_names,
                    layer_stride=hot_layer_stride,
                    block_stride=page_size,
                    offset=hot_offset,
                    host_resident=False,
                )
                hot_offset += len(ordered_names) * hot_layer_stride
                hot_views = create_kv_cache_views(
                    hot_backing,
                    first_spec,
                    hot_num_blocks,
                    compact_layout,
                    hot_tensor_spec,
                    kernel_block_size=kbs,
                )

            for pos, layer_name in enumerate(ordered_names):
                kv_caches[layer_name] = stage_views[pos % num_slots]

            layer_objs = [forward_context.get(name) for name in ordered_names]
            max_blocks_per_req = block_tables.block_tables[gid].gpu.shape[1]
            streamer_groups[gid] = LayerwiseKVStreamGroup(
                group_id=gid,
                block_size=first_spec.block_size,
                page_size_bytes=page_size,
                num_slots=num_slots,
                stage_num_blocks=stage_num_blocks,
                host_num_blocks=host_num_blocks,
                hot_num_blocks=hot_num_blocks,
                max_num_reqs=block_tables.max_num_reqs,
                max_blocks_per_req=max_blocks_per_req,
                ordered_layer_names=ordered_names,
                host_views=host_views,
                stage_views=stage_views,
                hot_views=hot_views,
                layer_objs=layer_objs,
                compact_layout=compact_layout,
                device=device,
            )

        qsa_sparse_enabled = bool(envs.VLLM_KV_LAYERWISE_OFFLOAD_QSA_SPARSE)
        streamer = LayerwiseKVStreamer(
            groups=streamer_groups,
            host_backing=host_backing,
            pinned_tensors=pinned_tensors,
            stage_backing=stage_backing,
            hot_backing=hot_backing,
            device=device,
            num_slots=num_slots,
            qsa_sparse_enabled=qsa_sparse_enabled,
        )

        for gid, group in host_groups_by_id:
            for layer_name in group.layer_names:
                layer = forward_context.get(layer_name)
                if layer is not None:
                    layer._layerwise_streamer = streamer
                    layer._layerwise_layer_name = layer_name
                    streamer.layer_to_group[layer_name] = streamer_groups[gid]

        block_tables.set_layerwise_streamer(streamer)
        num_offloaded_layers = sum(len(g.layer_names) for _, g in host_groups_by_id)
        block_size_first = (
            streamer_groups[host_groups_by_id[0][0]].block_size
            if host_groups_by_id
            else 0
        )
        hot_log = (
            f", hot={hot_num_blocks} blocks/layer "
            f"({hot_num_blocks * block_size_first} tok, "
            f"{total_hot_bytes / (1 << 20):.1f} MiB VRAM)"
            if hot_num_blocks > 0
            else ""
        )
        logger.info_once(
            "LayerwiseKVStream initialized: %d layers, slots=%d, stage=%d blocks "
            "(%d tok, %.1f MiB VRAM)%s, host=%d blocks "
            "(%d tok, %.2f GiB pinned RAM)",
            num_offloaded_layers,
            num_slots,
            stage_num_blocks,
            stage_num_blocks * block_size_first,
            total_stage_bytes / (1 << 20),
            hot_log,
            host_num_blocks,
            host_num_blocks * block_size_first,
            host_total_size / (1 << 30),
        )
        return kv_caches, streamer
    except Exception:
        for tensor in pinned_tensors:
            with contextlib.suppress(Exception):
                unpin_tensor(tensor)
        raise

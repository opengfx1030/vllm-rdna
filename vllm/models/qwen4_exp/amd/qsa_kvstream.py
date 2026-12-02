# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-authoritative QSA KV streaming manager for AMD RDNA2 (gfx1030).

Implements Radiance's ``kv-resident`` two-view streaming architecture over
vLLM's hybrid KV cache:

* Full QSA main K/V history lives in pinned, device-mapped host RAM
  (``hipHostMallocMapped``), laid out in ``BLNHC`` order so 4-token QSA
  sub-blocks (``[n_subblocks, 4, 2, heads, record_bytes]``) and logical HMA
  pages (``[num_hma_blocks, page_size, 2, heads * record_bytes]``) are
  zero-copy views of identical bytes.
* One shared VRAM allocation of ``max(ring_bytes, stage_bytes)`` backs both:
  - **Ring view (decode / MTP verify):** ``[num_layers, n_slots, ...]``,
    resolved on-GPU via parallel-CLOCK + multi-CU miss copy (100% HIP-graph
    recordable, zero host sync).
  - **Compacted 1-layer stage view (prefill / mixed):** all QSA layers alias
    offset 0; only the active step's HMA blocks are compacted from the host
    mirror into the stage one layer ahead on a side HIP stream.
"""

from __future__ import annotations

import array
import os
import socket
import uuid
import weakref
from dataclasses import dataclass

import torch

from vllm import _custom_ops as ops
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.platforms.rocm import on_gfx10x
from vllm.v1.attention.ops.int4_fp16_kv_layout import (
    INT4_FP16_BLOCK,
    int4_fp16_cache_view,
    int4_fp16_read_views,
    int4_fp16_record_bytes,
    int4_kv_rht_enabled,
)

logger = init_logger(__name__)

# Radiance §3.9 minimum ring floor (32,768 tokens = 8,192 4-token sub-blocks).
_MIN_RING_TOKENS = 32768
_SUBBLOCK_TOKENS = 4
_QSA_TOPK_BLOCKS = 513  # 512 compressed blocks + 1 partial causal tail block


def _pow2_ceil(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _round_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


@dataclass(frozen=True)
class QsaKvStreamConfig:
    """Resolved QSA KV streaming settings from ``--additional-config``."""

    resident_tokens: int = 0
    stage_max_tokens: int = 0
    host_headroom_bytes: int = 8 * (1 << 30)
    max_host_bytes_per_rank: int | None = None
    share_replicated_host: bool = True

    @property
    def enabled(self) -> bool:
        return self.resident_tokens > 0


def get_qsa_kvstream_config(vllm_config: VllmConfig) -> QsaKvStreamConfig:
    """Parse opt-in QSA KV streaming settings from VllmConfig.

    Configured via ``--additional-config`` (preferred per RDNA fork rules):
      - ``qsa_kv_resident_tokens``: int > 0 enables streaming (raised to floor).
      - ``qsa_kv_stage_max_tokens``: optional cap for 1-layer prefill stage
        (default: ``max_model_len``).
      - ``qsa_kv_host_headroom_gb``: host MemAvailable safety margin in GiB
        (default: 8.0).
      - ``qsa_kv_max_host_gb_per_rank``: optional cap on host mirror GiB/rank.

    Falls back to ``VLLM_RDNA_QSA_KV_RESIDENT_TOKENS`` only if unset in
    ``additional_config``.
    """
    raw_extra = vllm_config.additional_config
    extra = raw_extra if isinstance(raw_extra, dict) else {}
    raw_tokens = extra.get("qsa_kv_resident_tokens")
    if raw_tokens is None:
        env_val = os.environ.get("VLLM_RDNA_QSA_KV_RESIDENT_TOKENS", "0").strip()
        raw_tokens = int(env_val) if env_val else 0
    else:
        raw_tokens = int(raw_tokens)

    if raw_tokens <= 0:
        return QsaKvStreamConfig()

    if not on_gfx10x() or not hasattr(
        torch.ops._rocm_C, "qsa_kv_resolve_indices_rdna2"
    ):
        logger.warning_once(
            "qsa_kv_resident_tokens=%d ignored: requires gfx10x with "
            "qsa_kvstream_rdna2 HIP ops compiled in.",
            raw_tokens,
        )
        return QsaKvStreamConfig()

    max_num_seqs = int(vllm_config.scheduler_config.max_num_seqs)
    num_spec = 0
    if vllm_config.speculative_config is not None:
        num_spec = int(vllm_config.speculative_config.num_speculative_tokens or 0)

    # Correctness floor: one decode/verify step's full selection union.
    correctness_floor = (
        max_num_seqs * (1 + num_spec) * _QSA_TOPK_BLOCKS * _SUBBLOCK_TOKENS
    )
    floor_tokens = max(_MIN_RING_TOKENS, correctness_floor)
    resident_tokens = _round_up(max(raw_tokens, floor_tokens), _SUBBLOCK_TOKENS)
    if resident_tokens != raw_tokens:
        logger.info_once(
            "QSA KV streaming: raised qsa_kv_resident_tokens %d -> %d "
            "(floor=%d for max_num_seqs=%d, num_spec=%d)",
            raw_tokens,
            resident_tokens,
            floor_tokens,
            max_num_seqs,
            num_spec,
        )

    max_model_len = int(vllm_config.model_config.max_model_len)
    default_stage = max(max_model_len, 1048576)
    stage_max_tokens = int(extra.get("qsa_kv_stage_max_tokens", default_stage))
    stage_max_tokens = max(stage_max_tokens, max_model_len)

    headroom_gb = float(extra.get("qsa_kv_host_headroom_gb", 8.0))
    max_host_gb = extra.get("qsa_kv_max_host_gb_per_rank")
    max_host_bytes = (
        int(float(max_host_gb) * (1 << 30)) if max_host_gb is not None else None
    )

    share_replicated_host = bool(extra.get("qsa_kv_share_replicated_host", True))

    return QsaKvStreamConfig(
        resident_tokens=resident_tokens,
        stage_max_tokens=stage_max_tokens,
        host_headroom_bytes=max(0, int(headroom_gb * (1 << 30))),
        max_host_bytes_per_rank=max_host_bytes,
        share_replicated_host=share_replicated_host,
    )


def _kv_replica_factor(vllm_config: VllmConfig) -> int:
    """Number of TP ranks holding identical KV heads on this node.

    For example, Qwen3.8-Flash-Next has 2 KV heads: at TP=4, ranks (0, 1) and
    ranks (2, 3) hold identical KV caches, so sharing one memfd-backed mapped
    host mirror per replica pair halves host RAM usage.
    """
    if not hasattr(os, "memfd_create") or not hasattr(
        torch.ops._rocm_C, "map_fd_host_kv_rdna2"
    ):
        return 1
    tp_size = int(getattr(vllm_config.parallel_config, "tensor_parallel_size", 1))
    nnodes = int(getattr(vllm_config.parallel_config, "nnodes", 1))
    if tp_size <= 1 or nnodes > 1:
        return 1
    get_kv_heads = getattr(vllm_config.model_config, "get_total_num_kv_heads", None)
    if get_kv_heads is None:
        return 1
    total_kv_heads = int(get_kv_heads())
    if (
        total_kv_heads <= 0
        or tp_size <= total_kv_heads
        or tp_size % total_kv_heads != 0
    ):
        return 1
    return tp_size // total_kv_heads


def _alloc_shared_memfd_host_backing(
    host_total_bytes: int,
    per_rank_headroom: int,
    replica_factor: int,
) -> torch.Tensor:
    """Allocate one zero-copy memfd host mirror per replicated KV TP group."""
    from vllm.distributed import get_tp_group

    tp_group = get_tp_group()
    tp_rank = int(tp_group.rank_in_group)
    replica_group_id = tp_rank // replica_factor
    is_leader = (tp_rank % replica_factor) == 0

    token = tp_group.broadcast_object(uuid.uuid4().hex if tp_rank == 0 else None, src=0)
    sock_addr = f"\0vllm_qsa_kvstream_{token}_{replica_group_id}"

    srv: socket.socket | None = None
    fd = -1
    try:
        if is_leader:
            fd = os.memfd_create(
                f"vllm_qsa_kvstream_g{replica_group_id}", os.MFD_CLOEXEC
            )
            os.ftruncate(fd, host_total_bytes)
            backing = ops.map_fd_host_kv_rdna2(
                fd, host_total_bytes, per_rank_headroom, True
            )
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(sock_addr)
            srv.listen(replica_factor)

        tp_group.barrier()

        if is_leader:
            assert srv is not None
            fds = array.array("i", [fd])
            for _ in range(replica_factor - 1):
                conn, _ = srv.accept()
                try:
                    conn.sendmsg(
                        [b"K"],
                        [(socket.SOL_SOCKET, socket.SCM_RIGHTS, fds)],
                    )
                finally:
                    conn.close()
        else:
            cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                cli.connect(sock_addr)
                _, ancdata, _, _ = cli.recvmsg(
                    1, socket.CMSG_SPACE(array.array("i").itemsize)
                )
            finally:
                cli.close()
            for cmsg_level, cmsg_type, cmsg_data in ancdata:
                if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                    arr = array.array("i")
                    arr.frombytes(
                        cmsg_data[: len(cmsg_data) - (len(cmsg_data) % arr.itemsize)]
                    )
                    fd = arr[0]
                    break
            if fd < 0:
                raise RuntimeError(
                    "QSA KV streaming failed to receive shared memfd from leader"
                )
            backing = ops.map_fd_host_kv_rdna2(fd, host_total_bytes, 0, False)

        tp_group.barrier()
        return backing
    finally:
        if srv is not None:
            srv.close()
        if fd >= 0:
            os.close(fd)


def qsa_kvstream_enabled(vllm_config: VllmConfig) -> bool:
    return get_qsa_kvstream_config(vllm_config).enabled


class QsaKvStreamLayerState:
    """Per-QSA-layer host mirror, VRAM ring stripe, and residency maps."""

    def __init__(
        self,
        pool: QsaKvStreamPool,
        layer_idx: int,
        layer_name: str,
        host_mirror: torch.Tensor,
        ring_view: torch.Tensor,
        *,
        is_draft: bool = False,
    ) -> None:
        self.pool = pool
        self.layer_idx = layer_idx
        self.layer_name = layer_name
        self.host_mirror = host_mirror
        self.host_hma_view = host_mirror.view(
            pool.num_hma_blocks,
            pool.subblocks_per_page,
            _SUBBLOCK_TOKENS,
            2,
            pool.num_kv_heads,
            -1,
        )
        self.ring_view = ring_view
        self.is_draft = is_draft

        device = pool.device
        n_sub = pool.n_host_subblocks
        n_slots = pool.n_ring_slots

        self.res = torch.full((n_sub,), -1, dtype=torch.int32, device=device)
        self.slot_block = torch.full((n_slots,), -1, dtype=torch.int32, device=device)
        self.slot_state = torch.zeros((n_slots, 2), dtype=torch.int32, device=device)
        self.ctl = torch.zeros((16,), dtype=torch.int32, device=device)

        # Precomputed read views for qsa_sparse_paged_attention_*_rdna2 over ring
        if pool.is_int4:
            cache = int4_fp16_cache_view(
                ring_view.view(
                    n_slots, _SUBBLOCK_TOKENS, 2, pool.num_kv_heads * pool.record_bytes
                ).transpose(1, 2),
                pool.num_kv_heads,
                pool.head_dim,
            )
            self.ring_k, self.ring_v, self.ring_ks, self.ring_vs = int4_fp16_read_views(
                cache, pool.head_dim
            )
        else:
            # FP16 BLNHC: [n_slots, 4, 2, heads, head_dim] -> [n_slots, 4, h, d]
            self.ring_k = ring_view[:, :, 0]
            self.ring_v = ring_view[:, :, 1]
            self.ring_ks = None
            self.ring_vs = None

    def reset_maps(self) -> None:
        """Invalidate all ring entries (called on transition into staged prefill)."""
        self.res.fill_(-1)
        self.slot_block.fill_(-1)
        self.slot_state.zero_()


class QsaKvStreamPool:
    """Shared per-rank VRAM ring/stage pool and host mirrors for all QSA layers."""

    def __init__(
        self,
        *,
        layer_names: list[str],
        num_hma_blocks: int,
        page_size: int,
        num_kv_heads: int,
        head_dim: int,
        kv_cache_dtype: str,
        config: QsaKvStreamConfig,
        max_decode_tokens: int,
        max_num_spec_tokens: int,
        topk_width: int,
        device: torch.device,
        replica_factor: int = 1,
    ) -> None:
        if page_size <= 0 or page_size % _SUBBLOCK_TOKENS != 0:
            raise ValueError(
                f"QSA KV streaming requires page_size divisible by 4, got {page_size}"
            )
        self.is_int4 = kv_cache_dtype == INT4_FP16_BLOCK
        self.use_rht = int4_kv_rht_enabled() if self.is_int4 else False
        if not self.is_int4 and kv_cache_dtype not in ("auto", "float16"):
            raise NotImplementedError(
                "QSA KV streaming currently supports int4_fp16_block and "
                f"float16, got {kv_cache_dtype!r} (int8_fp16_block streaming "
                "is planned as a follow-up)."
            )

        self.device = device
        self.config = config
        self.layer_names = list(layer_names)
        self.num_layers = len(layer_names)
        self.num_hma_blocks = int(num_hma_blocks)
        self.page_size = int(page_size)
        self.subblocks_per_page = self.page_size // _SUBBLOCK_TOKENS
        self.n_host_subblocks = self.num_hma_blocks * self.subblocks_per_page
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.kv_cache_dtype = kv_cache_dtype
        self.max_decode_tokens = max(1, int(max_decode_tokens))
        self.max_decode_query_len = 1 + max(0, int(max_num_spec_tokens))
        self.topk_width = int(topk_width)

        if self.is_int4:
            self.record_bytes = int4_fp16_record_bytes(self.head_dim)
            self.subblock_bytes = (
                _SUBBLOCK_TOKENS * 2 * self.num_kv_heads * self.record_bytes
            )
        else:
            self.record_bytes = self.head_dim * 2
            self.subblock_bytes = (
                _SUBBLOCK_TOKENS * 2 * self.num_kv_heads * self.record_bytes
            )
        self.hma_block_bytes = self.subblocks_per_page * self.subblock_bytes

        # Ring depth in 4-token sub-blocks (capped to host sub-blocks).
        self.n_ring_slots = min(
            config.resident_tokens // _SUBBLOCK_TOKENS,
            self.n_host_subblocks,
        )
        ring_layer_bytes = self.n_ring_slots * self.subblock_bytes
        ring_total_bytes = self.num_layers * ring_layer_bytes

        # Compacted 1-layer prefill stage capacity (in HMA blocks).
        stage_hma_cap = min(
            self.num_hma_blocks,
            (config.stage_max_tokens + self.page_size - 1) // self.page_size + 2,
        )
        self.stage_hma_capacity = max(stage_hma_cap, 2)
        stage_total_bytes = self.stage_hma_capacity * self.hma_block_bytes

        # Single shared VRAM allocation = max(ring, 1-layer stage).
        pool_bytes = max(ring_total_bytes, stage_total_bytes)
        self._vram_backing = torch.zeros(pool_bytes, dtype=torch.uint8, device=device)

        # Stage view at offset 0 of the shared VRAM allocation.
        stage_raw = self._vram_backing[:stage_total_bytes]
        if self.is_int4:
            self.stage_sub_view = stage_raw.view(
                self.stage_hma_capacity * self.subblocks_per_page,
                _SUBBLOCK_TOKENS,
                2,
                self.num_kv_heads,
                self.record_bytes,
            )
            self.stage_hma_view = stage_raw.view(
                self.stage_hma_capacity,
                self.page_size,
                2,
                self.num_kv_heads * self.record_bytes,
            )
            stage_cache_v = int4_fp16_cache_view(
                self.stage_hma_view.transpose(1, 2),
                self.num_kv_heads,
                self.head_dim,
            )
            (
                self.stage_k,
                self.stage_v,
                self.stage_ks,
                self.stage_vs,
            ) = int4_fp16_read_views(stage_cache_v, self.head_dim)
        else:
            self.stage_sub_view = stage_raw.view(torch.float16).view(
                self.stage_hma_capacity * self.subblocks_per_page,
                _SUBBLOCK_TOKENS,
                2,
                self.num_kv_heads,
                self.head_dim,
            )
            self.stage_hma_view = stage_raw.view(torch.float16).view(
                self.stage_hma_capacity,
                self.page_size,
                2,
                self.num_kv_heads,
                self.head_dim,
            )
            self.stage_k = self.stage_hma_view[:, :, 0]
            self.stage_v = self.stage_hma_view[:, :, 1]
            self.stage_ks = None
            self.stage_vs = None

        # Allocate one contiguous mapped host mirror for all QSA layers.
        host_layer_bytes = self.n_host_subblocks * self.subblock_bytes
        host_total_bytes = self.num_layers * host_layer_bytes
        if (
            config.max_host_bytes_per_rank is not None
            and host_total_bytes > config.max_host_bytes_per_rank
        ):
            raise RuntimeError(
                f"QSA KV streaming host mirror needs "
                f"{host_total_bytes / (1 << 30):.2f} GiB/rank, exceeding "
                f"qsa_kv_max_host_gb_per_rank="
                f"{config.max_host_bytes_per_rank / (1 << 30):.2f} GiB"
            )
        # Per-rank runtime MemAvailable guard leaves half of planned headroom
        # (capped at 4 GiB) so the last rank allocating concurrently does not
        # trip on minor KFD/PyTorch page-table overhead after planning.
        per_rank_headroom = min(config.host_headroom_bytes // 2, 4 << 30)
        self.replica_factor = max(1, int(replica_factor))
        if self.replica_factor > 1 and config.share_replicated_host:
            self._host_backing = _alloc_shared_memfd_host_backing(
                host_total_bytes, per_rank_headroom, self.replica_factor
            )
        else:
            self.replica_factor = 1
            self._host_backing = ops.alloc_mapped_host_kv_rdna2(
                host_total_bytes, per_rank_headroom
            )

        # Shared fixed-address scratch and helper tensors (HIP-graph safe).
        self.miss_block = torch.empty(
            (_pow2_ceil(self.n_ring_slots),), dtype=torch.int32, device=device
        )
        self.miss_slot = torch.empty(
            (self.n_ring_slots,), dtype=torch.int32, device=device
        )
        self.identity_block_table = (
            torch.arange(self.n_ring_slots, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .contiguous()
        )
        self.zero_token_to_req = torch.zeros(
            (self.max_decode_tokens,), dtype=torch.int32, device=device
        )
        self.ring_indices_buf = torch.empty(
            (self.max_decode_tokens, self.topk_width), dtype=torch.int32, device=device
        )

        # Side stream & events for overlapped 1-layer prefill staging.
        self._stage_stream = torch.cuda.Stream(device=device)
        self._ev_copy_done = [torch.cuda.Event() for _ in range(self.num_layers)]
        self._ev_attn_done = [torch.cuda.Event() for _ in range(self.num_layers)]
        self._hma_to_stage = torch.full(
            (self.num_hma_blocks,), -1, dtype=torch.int32, device=device
        )
        self._active_hma_blocks = torch.empty(
            (self.stage_hma_capacity,), dtype=torch.int32, device=device
        )
        self._stage_num_active: int = 0
        self._stage_block_table: torch.Tensor | None = None
        self._stage_pass_active: bool = False

        # Per-layer states (distinguish trunk vs MTP draft layers so trunk's
        # last layer never speculatively prefetches an MTP layer that may not
        # execute on an intermediate chunked-prefill step).
        self.layers: list[QsaKvStreamLayerState] = []
        self.layer_by_name: dict[str, QsaKvStreamLayerState] = {}
        self.first_trunk_idx: int | None = None
        self.last_trunk_idx: int = -1
        for idx, name in enumerate(self.layer_names):
            is_draft = ".mtp." in name or name.startswith("mtp.")
            if not is_draft:
                if self.first_trunk_idx is None:
                    self.first_trunk_idx = idx
                self.last_trunk_idx = idx
            h_slice = self._host_backing[
                idx * host_layer_bytes : (idx + 1) * host_layer_bytes
            ]
            r_slice = self._vram_backing[
                idx * ring_layer_bytes : (idx + 1) * ring_layer_bytes
            ]
            if self.is_int4:
                h_view = h_slice.view(
                    self.n_host_subblocks,
                    _SUBBLOCK_TOKENS,
                    2,
                    self.num_kv_heads,
                    self.record_bytes,
                )
                r_view = r_slice.view(
                    self.n_ring_slots,
                    _SUBBLOCK_TOKENS,
                    2,
                    self.num_kv_heads,
                    self.record_bytes,
                )
            else:
                h_view = h_slice.view(torch.float16).view(
                    self.n_host_subblocks,
                    _SUBBLOCK_TOKENS,
                    2,
                    self.num_kv_heads,
                    self.head_dim,
                )
                r_view = r_slice.view(torch.float16).view(
                    self.n_ring_slots,
                    _SUBBLOCK_TOKENS,
                    2,
                    self.num_kv_heads,
                    self.head_dim,
                )
            st = QsaKvStreamLayerState(
                self, idx, name, h_view, r_view, is_draft=is_draft
            )
            self.layers.append(st)
            self.layer_by_name[name] = st

        logger.info(
            "QSA KV streaming initialized: %d layers, %s, page_size=%d, "
            "host_mirror=%.2f GiB%s (%d HMA blocks / %d tokens), "
            "vram_pool=%.1f MiB (ring=%d tok %.1f MiB, stage=%d blks %.1f MiB)",
            self.num_layers,
            self.kv_cache_dtype,
            self.page_size,
            host_total_bytes / (1 << 30),
            f" (shared x{self.replica_factor})" if self.replica_factor > 1 else "",
            self.num_hma_blocks,
            self.num_hma_blocks * self.page_size,
            pool_bytes / (1 << 20),
            self.n_ring_slots * _SUBBLOCK_TOKENS,
            ring_total_bytes / (1 << 20),
            self.stage_hma_capacity,
            stage_total_bytes / (1 << 20),
        )

    def reset_all_rings(self) -> None:
        """Invalidate all layers' ring residency maps (e.g. after block copy)."""
        for st in self.layers:
            st.reset_maps()

    def use_ring_pass(self, num_tokens: int, max_query_len: int) -> bool:
        """Select ring (decode/verify) vs compacted 1-layer stage (prefill/mixed)."""
        return (
            num_tokens <= self.max_decode_tokens
            and max_query_len <= self.max_decode_query_len
        )

    def begin_staged_pass(
        self,
        layer_st: QsaKvStreamLayerState,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
    ) -> None:
        """Prepare compacted stage mapping for a prefill/mixed pass and launch copy.

        Must be called at the first trunk layer (or on a draft layer's own
        staged pass, never during HIP graph capture). Invalidates all layers'
        ring residency maps because the aliased stage overwrites the shared
        VRAM buffer.
        """
        # 1. Reset all ring residency maps so the next decode replay refills cleanly.
        for st in self.layers:
            st.reset_maps()

        # 2. Gather unique valid HMA block IDs referenced by active requests.
        #    (Idle prefix-cached conversations are excluded.)
        active_reqs = torch.unique(token_to_req)
        active_reqs = active_reqs[
            (active_reqs >= 0) & (active_reqs < block_table.size(0))
        ]
        if active_reqs.numel() == 0:
            self._stage_num_active = 0
            self._stage_block_table = block_table
            self._stage_pass_active = True
            cur_stream = torch.cuda.current_stream(self.device)
            self._ev_copy_done[layer_st.layer_idx].record(cur_stream)
            return

        sub_bt = block_table.index_select(0, active_reqs)
        valid_mask = (sub_bt >= 0) & (sub_bt < self.num_hma_blocks)
        unique_blks = torch.unique(sub_bt[valid_mask], sorted=True).to(torch.int32)
        num_active = int(unique_blks.numel())
        if num_active > self.stage_hma_capacity:
            raise RuntimeError(
                f"QSA KV streaming prefill step references {num_active} active HMA "
                f"blocks ({num_active * self.page_size} tokens), exceeding stage "
                f"capacity {self.stage_hma_capacity} blocks "
                f"({self.stage_hma_capacity * self.page_size} tokens). "
                "Raise qsa_kv_stage_max_tokens in --additional-config."
            )

        self._stage_num_active = num_active
        self._hma_to_stage.fill_(-1)
        if num_active > 0:
            self._active_hma_blocks[:num_active].copy_(unique_blks)
            stage_ids = torch.arange(num_active, dtype=torch.int32, device=self.device)
            self._hma_to_stage.scatter_(0, unique_blks.to(torch.int64), stage_ids)

        # Remap block_table [num_reqs, table_width] into stage [0..num_active-1].
        clamped = block_table.clamp(0, self.num_hma_blocks - 1).to(torch.int64)
        remapped = self._hma_to_stage[clamped]
        self._stage_block_table = torch.where(
            (block_table >= 0) & (block_table < self.num_hma_blocks),
            remapped,
            torch.full_like(remapped, -1),
        )
        self._stage_pass_active = True

        # 3. Kick off this layer's compacted copy on the side stream.
        idx = layer_st.layer_idx
        cur_stream = torch.cuda.current_stream(self.device)
        self._ev_attn_done[idx].record(cur_stream)
        with torch.cuda.stream(self._stage_stream):
            self._stage_stream.wait_event(self._ev_attn_done[idx])
            if num_active > 0:
                ops.qsa_kv_stage_copy_rdna2(
                    layer_st.host_mirror,
                    self.stage_hma_view,
                    self._active_hma_blocks,
                    num_active,
                    self.hma_block_bytes,
                )
            self._ev_copy_done[idx].record(self._stage_stream)

    def wait_stage_layer(self, layer_idx: int) -> None:
        """Block compute stream until layer ``layer_idx`` stage copy has landed."""
        cur_stream = torch.cuda.current_stream(self.device)
        cur_stream.wait_event(self._ev_copy_done[layer_idx])

    def prefetch_next_stage_layer(self, layer_st: QsaKvStreamLayerState) -> None:
        """After layer attention finishes, prefetch next layer in the same pass group.

        Trunk layers prefetch the next trunk layer; the last trunk layer does
        NOT speculatively prefetch MTP draft layers (which may not execute on
        an intermediate chunked-prefill step), guaranteeing ``_stage_stream``
        is idle before any subsequent FULL cudagraph decode replay.
        """
        idx = layer_st.layer_idx
        if layer_st.is_draft or idx >= self.last_trunk_idx:
            self._stage_pass_active = False
            return
        next_idx = idx + 1
        while next_idx <= self.last_trunk_idx and self.layers[next_idx].is_draft:
            next_idx += 1
        if next_idx > self.last_trunk_idx:
            self._stage_pass_active = False
            return
        cur_stream = torch.cuda.current_stream(self.device)
        self._ev_attn_done[idx].record(cur_stream)
        with torch.cuda.stream(self._stage_stream):
            self._stage_stream.wait_event(self._ev_attn_done[idx])
            if self._stage_num_active > 0:
                ops.qsa_kv_stage_copy_rdna2(
                    self.layers[next_idx].host_mirror,
                    self.stage_hma_view,
                    self._active_hma_blocks,
                    self._stage_num_active,
                    self.hma_block_bytes,
                )
            self._ev_copy_done[next_idx].record(self._stage_stream)

    def store_kv(
        self,
        layer_st: QsaKvStreamLayerState,
        key: torch.Tensor,
        value: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        staged: bool,
    ) -> None:
        """Write K/V to host mirror always, and to ring (mode=0) or stage (mode=1)."""
        vram_dst = self.stage_sub_view if staged else layer_st.ring_view
        map_tbl = self._hma_to_stage if staged else layer_st.res
        mode = 1 if staged else 0
        if self.is_int4:
            ops.qsa_kv_store_streamed_int4_rdna2(
                key,
                value,
                layer_st.host_mirror,
                vram_dst,
                slot_mapping,
                map_tbl,
                self.page_size,
                mode,
                self.use_rht,
            )
        else:
            ops.qsa_kv_store_streamed_fp16_rdna2(
                key,
                value,
                layer_st.host_mirror,
                vram_dst,
                slot_mapping,
                map_tbl,
                self.page_size,
                mode,
            )

    def resolve_ring(
        self,
        layer_st: QsaKvStreamLayerState,
        logical_indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
    ) -> torch.Tensor:
        """Resolve ``logical_indices`` through ring, filling misses from host mirror."""
        num_tokens = logical_indices.size(0)
        out_indices = self.ring_indices_buf[:num_tokens, : logical_indices.size(1)]
        ops.qsa_kv_resolve_indices_rdna2(
            logical_indices,
            block_table,
            token_to_req,
            layer_st.res,
            layer_st.slot_block,
            layer_st.slot_state,
            layer_st.ctl,
            layer_st.host_mirror,
            layer_st.ring_view,
            self.miss_block,
            self.miss_slot,
            out_indices,
            self.page_size,
        )
        return out_indices


def _read_host_meminfo_bytes() -> tuple[int | None, int | None, int | None, int | None]:
    """Return ``(mem_total, mem_available, mlocked, shmem)`` from /proc/meminfo."""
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


def estimate_qsa_kvstream_budget(
    vllm_config: VllmConfig,
    num_qsa_layers: int,
    page_size: int,
    hma_block_bytes: int,
) -> tuple[int, int]:
    """Return ``(fixed_vram_bytes, max_host_hma_blocks)`` for QSA KV streaming.

    ``fixed_vram_bytes`` reserves the shared ``max(ring, stage)`` pool plus
    residency map overhead out of ``available_memory`` before sizing HMA blocks.
    ``max_host_hma_blocks`` caps ``num_blocks`` to what fits in pinned host RAM
    for this worker rank.
    """
    cfg = get_qsa_kvstream_config(vllm_config)
    sub_per_page = page_size // _SUBBLOCK_TOKENS
    subblock_bytes = hma_block_bytes // sub_per_page
    ring_slots = cfg.resident_tokens // _SUBBLOCK_TOKENS
    ring_bytes = num_qsa_layers * ring_slots * subblock_bytes
    stage_blks = max((cfg.stage_max_tokens + page_size - 1) // page_size + 2, 2)
    stage_bytes = stage_blks * hma_block_bytes
    # Conservative fixed VRAM reserve: max(ring, stage) + per-layer slot maps +
    # scratch + ~32 MiB reserve for `res` arrays (covers up to 16M tokens).
    slot_map_bytes = num_qsa_layers * ring_slots * 12 + _pow2_ceil(ring_slots) * 8
    fixed_vram = max(ring_bytes, stage_bytes) + slot_map_bytes + (32 << 20)

    host_per_block_all_layers = num_qsa_layers * hma_block_bytes
    if cfg.max_host_bytes_per_rank is not None:
        host_budget = cfg.max_host_bytes_per_rank
    else:
        total, avail, mlocked, shmem = _read_host_meminfo_bytes()
        if avail is None:
            return fixed_vram, (1 << 30)
        local_ranks = max(
            1,
            int(vllm_config.parallel_config.tensor_parallel_size)
            * int(vllm_config.parallel_config.pipeline_parallel_size),
        )
        replica_factor = (
            _kv_replica_factor(vllm_config) if cfg.share_replicated_host else 1
        )
        unique_mirrors = max(1, (local_ranks + replica_factor - 1) // replica_factor)
        usable = max(0, avail - cfg.host_headroom_bytes - (2 << 30))
        host_budget = usable // unique_mirrors
        if replica_factor > 1 and total is not None:
            # Linux KFD counts each process's hipHostRegister userptr mapping
            # separately against its 15/16 MemTotal system-memory limit even
            # when physical pages are shared via memfd. Ordinary worker RSS and
            # page cache do not count against KFD; only pinned/shmem tables
            # (e.g. PLE=int4 in RAM) do.
            kfd_already_pinned = max(mlocked or 0, shmem or 0)
            kfd_usable = max(0, int(total * 0.90) - kfd_already_pinned)
            host_budget = min(host_budget, kfd_usable // local_ranks)

    max_host_blocks = max(1, host_budget // max(1, host_per_block_all_layers))
    return fixed_vram, max_host_blocks


_ACTIVE_POOLS: weakref.WeakSet[QsaKvStreamPool] = weakref.WeakSet()


def invalidate_qsa_kvstream_rings_for_copy() -> None:
    """Invalidate all active QSA ring residency maps after block CoW copies."""
    for pool in list(_ACTIVE_POOLS):
        pool.reset_all_rings()


def init_qsa_kvstream_caches(
    vllm_config: VllmConfig,
    kv_cache_config,
    forward_context: dict,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Allocate QsaKvStreamPool for all ``host_streamed`` QSA layers and bind state."""
    from vllm.v1.kv_cache_interface import AttentionSpec, iter_layer_specs

    streamed_layers: list[str] = []
    first_spec: AttentionSpec | None = None
    for group in kv_cache_config.kv_cache_groups:
        specs = list(iter_layer_specs(group.kv_cache_spec))
        if len(specs) == 1:
            spec = specs[0]
            if isinstance(spec, AttentionSpec) and spec.host_streamed:
                streamed_layers.extend(group.layer_names)
                if first_spec is None:
                    first_spec = spec
        else:
            for name, spec in zip(group.layer_names, specs):
                if isinstance(spec, AttentionSpec) and spec.host_streamed:
                    streamed_layers.append(name)
                    if first_spec is None:
                        first_spec = spec

    if not streamed_layers or first_spec is None:
        return {}

    cfg = get_qsa_kvstream_config(vllm_config)
    first_layer = forward_context[streamed_layers[0]]
    num_spec = 0
    if vllm_config.speculative_config is not None:
        num_spec = int(vllm_config.speculative_config.num_speculative_tokens or 0)
    max_decode_tokens = max(
        int(vllm_config.scheduler_config.max_num_seqs) * (1 + num_spec),
        int(vllm_config.compilation_config.max_cudagraph_capture_size or 0),
        1,
    )
    topk_width = int(first_layer.indexer.output_width)
    replica_factor = _kv_replica_factor(vllm_config) if cfg.share_replicated_host else 1
    pool = QsaKvStreamPool(
        layer_names=streamed_layers,
        num_hma_blocks=kv_cache_config.num_blocks,
        page_size=first_spec.block_size,
        num_kv_heads=first_layer.num_kv_heads,
        head_dim=first_layer.head_dim,
        kv_cache_dtype=first_layer.kv_cache_dtype,
        config=cfg,
        max_decode_tokens=max_decode_tokens,
        max_num_spec_tokens=num_spec,
        topk_width=topk_width,
        device=device,
        replica_factor=replica_factor,
    )
    _ACTIVE_POOLS.add(pool)
    kv_caches: dict[str, torch.Tensor] = {}
    for name in streamed_layers:
        layer_st = pool.layer_by_name[name]
        layer_mod = forward_context[name]
        layer_mod.kv_stream_state = layer_st
        # Bind the authoritative mapped host mirror view (dim 0 == num_hma_blocks)
        # so block-level helpers such as copy_kv_cache_blocks_inplace operate on
        # the full logical block space.
        kv_caches[name] = layer_st.host_hma_view
    return kv_caches

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-ordered all-reduce through host memory for gfx10x TP without P2P.

Opt-in via VLLM_RDNA_HOST_AR=1 (default off). rdna_ar (VLLM_RDNA_AR) pushes
into the peers' VRAM, so it needs GPU P2P and only covers messages up to its
one-shot gate; without P2P every all-reduce goes to RCCL. On 4x V620 with P2P
off, RCCL's ring is slow for decode-sized messages and its result depends on
the message size. This backend instead exchanges the partials through one
POSIX shared-memory segment that every rank registers as mapped pinned memory
(csrc/rocm/rdna_host_allreduce.cu):

- The whole exchange runs on the GPU (4 small kernels per call, no host copies
  or host waits), with the call counter in device memory, so it works inside
  CUDA/HIP graphs.
- The sum is ((x0 + x1) + x2) + ... in rank order, rounded to the value dtype
  after every add. Every rank gets the same bits, and the result does not
  depend on timing or message size. It is not bit-equal to RCCL.
- fp32, bf16 and fp16; messages up to VLLM_RDNA_HOST_AR_SLOT_MB (default 32)
  whose size is a multiple of 16 bytes. Anything else, and every message
  rdna_ar takes, keeps its existing path.

A wait for a peer is bounded by VLLM_RDNA_HOST_AR_TIMEOUT_S (default 600, past
the engine's execute timeout). A timeout sets a device error flag and the call
returns wrong values instead of hanging; rdna_host_ar_check(), called once per
engine step, reads the flag one step later (no host sync) and fails the step.
The segment needs 2 * world * slot bytes of RAM per group (256 MiB for TP4 at
32 MiB) and is removed when the engine exits.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import uuid

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

logger = init_logger(__name__)

_HEADER = 4096
_MAX_WORLD = 8
_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
# wall_clock64 runs at 100 MHz on gfx10.
_TICKS_PER_S = 100_000_000

_live: list[RdnaHostAllReduce] = []


def rdna_host_ar_check() -> None:
    """Per-step error check of every live instance (no-op when none)."""
    for inst in _live:
        inst.check()


def segment_bytes(world: int, slot_bytes: int) -> int:
    return _HEADER + 2 * world * slot_bytes


def eligible(inp: torch.Tensor, slot_bytes: int) -> bool:
    nbytes = inp.numel() * inp.element_size()
    return (
        inp.is_cuda
        and inp.dtype in _DTYPES
        and inp.is_contiguous()
        and 0 < nbytes <= slot_bytes
        and nbytes % 16 == 0
    )


class RdnaHostAllReduce:
    def __init__(self, group: ProcessGroup, device: torch.device) -> None:
        from vllm import _custom_ops  # noqa: F401  (loads _rocm_C)

        self.disabled = True
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        if not 2 <= self.world_size <= _MAX_WORLD:
            return
        self.slot_bytes = int(os.getenv("VLLM_RDNA_HOST_AR_SLOT_MB", "32")) << 20
        timeout_s = float(os.getenv("VLLM_RDNA_HOST_AR_TIMEOUT_S", "600"))
        self.budget = int(timeout_s * _TICKS_PER_S)
        self.blocks = int(os.getenv("VLLM_RDNA_HOST_AR_BLOCKS", "72"))
        self.device = device

        # Rank 0 of the group creates the segment and shares its name.
        name = [f"/dev/shm/vllm-rdna-host-ar-{uuid.uuid4().hex}"]
        src = dist.get_process_group_ranks(group)[0]
        dist.broadcast_object_list(name, src=src, group=group)
        self.path = name[0]
        size = segment_bytes(self.world_size, self.slot_bytes)
        if self.rank == 0:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            os.ftruncate(fd, size)
            os.close(fd)
        dist.barrier(group=group)
        fd = os.open(self.path, os.O_RDWR)
        try:
            self._mm = mmap.mmap(fd, size)
        finally:
            os.close(fd)
        dist.barrier(group=group)
        if self.rank == 0:
            os.unlink(self.path)  # the mappings keep the pages alive

        self._addr = ctypes.addressof(ctypes.c_char.from_buffer(self._mm))
        with torch.cuda.device(device):
            self.seg = torch.ops._rocm_C.rdna_host_ar_register(self._addr, size)
            self.seq = torch.zeros(1, dtype=torch.int64, device=device)
            self.err = torch.zeros(1, dtype=torch.int32, device=device)
        self._err_host = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.disabled = False
        _live.append(self)
        if self.rank == 0:
            logger.info(
                "rdna_host_ar: enabled for a group of %d (slot %d MiB)",
                self.world_size,
                self.slot_bytes >> 20,
            )

    def should_use(self, inp: torch.Tensor) -> bool:
        return not self.disabled and eligible(inp, self.slot_bytes)

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        return torch.ops._rocm_C.rdna_host_ar_all_reduce(
            inp,
            self.seg,
            self.slot_bytes,
            self.rank,
            self.world_size,
            self.seq,
            self.err,
            self.budget,
            self.blocks,
        )

    def check(self) -> None:
        """Fail the step if a wait timed out (seen one step late, no sync)."""
        if self.disabled or torch.cuda.is_current_stream_capturing():
            return
        code = int(self._err_host[0])
        if code:
            self.disabled = True
            raise RuntimeError(
                f"rdna_host_ar: rank {self.rank} timed out waiting for a peer "
                f"({'slot free' if code == 1 else 'peer partials'}); the "
                "outputs of that step are wrong. Unset VLLM_RDNA_HOST_AR to use "
                "RCCL."
            )
        self._err_host.copy_(self.err, non_blocking=True)

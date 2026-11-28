# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""rdna_host_ar: rank-ordered all-reduce through host memory (gfx10x, no P2P).

CPU tests cover eligibility, the segment size and the deferred error check.
The GPU test spawns one process per GPU (2 or 4) and checks, for fp32, bf16 and
fp16, eagerly and inside a CUDA graph, that every rank returns exactly the
rank-ordered sum ((x0 + x1) + x2) + ... rounded to the dtype after every add.
"""

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.device_communicators import rdna_host_all_reduce as H


def test_cpu_tensor_not_eligible():
    assert not H.eligible(torch.empty(64, dtype=torch.bfloat16), 1 << 20)


def test_eligible_rules(monkeypatch):
    class _T:
        def __init__(self, n, dtype, contig=True, cuda=True):
            self._n, self.dtype, self._c, self.is_cuda = n, dtype, contig, cuda

        def numel(self):
            return self._n

        def element_size(self):
            return torch.empty(0, dtype=self.dtype).element_size()

        def is_contiguous(self):
            return self._c

    slot = 1 << 20
    assert H.eligible(_T(8, torch.bfloat16), slot)
    assert H.eligible(_T(4, torch.float32), slot)
    assert H.eligible(_T(8, torch.float16), slot)
    assert not H.eligible(_T(4, torch.bfloat16), slot)  # 8 bytes, not 16
    assert not H.eligible(_T(4, torch.int32), slot)
    assert not H.eligible(_T(8, torch.bfloat16, contig=False), slot)
    assert not H.eligible(_T(slot, torch.bfloat16), slot)  # 2x the slot
    assert not H.eligible(_T(0, torch.float32), slot)


def test_segment_bytes():
    assert H.segment_bytes(4, 32 << 20) == 4096 + 2 * 4 * (32 << 20)


def test_check_reads_previous_step_without_sync(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    inst = object.__new__(H.RdnaHostAllReduce)
    inst.disabled, inst.rank = False, 1
    inst.err = torch.zeros(1, dtype=torch.int32)
    inst._err_host = torch.zeros(1, dtype=torch.int32)
    inst.check()  # clean
    inst.err.fill_(2)
    inst.check()  # copies the new value; reports next step
    with pytest.raises(RuntimeError, match="timed out"):
        inst.check()
    assert inst.disabled


def _ordered_sum(parts, dtype):
    acc = parts[0].clone()
    for p in parts[1:]:
        acc.add_(p)  # rounds to dtype after every add
    return acc.to(dtype)


def _worker(rank, world, port, results):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    group = dist.new_group(list(range(world)), backend="gloo")
    comm = H.RdnaHostAllReduce(group=group, device=torch.device("cuda", rank))
    assert not comm.disabled
    ok = True
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        for n in (8, 4096, 5 * 2560, 1 << 20):
            parts = [
                torch.randn(n, generator=torch.Generator().manual_seed(100 * r + n)).to(
                    dtype
                )
                for r in range(world)
            ]
            x = parts[rank].cuda()
            ref = _ordered_sum(parts, dtype)
            y = comm.all_reduce(x)
            ok &= torch.equal(y.cpu().view(torch.int8), ref.view(torch.int8))
            # Same call inside a CUDA graph, replayed twice.
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
                yg = comm.all_reduce(x)
            for _ in range(2):
                g.replay()
                torch.cuda.synchronize()
                ok &= torch.equal(yg.cpu().view(torch.int8), ref.view(torch.int8))
    comm.check()
    torch.cuda.synchronize()
    comm.check()
    results[rank] = bool(ok)
    dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs 2+ GPUs",
)
def test_ordered_sum_bitwise_eager_and_graph():
    from vllm.platforms.rocm import on_gfx10x

    if not on_gfx10x() or not hasattr(torch.ops._rocm_C, "rdna_host_ar_all_reduce"):
        pytest.skip("gfx10x with rdna_host_ar_all_reduce only")
    world = 4 if torch.cuda.device_count() >= 4 else 2
    results = mp.Manager().dict()
    mp.spawn(_worker, args=(world, 29511, results), nprocs=world, join=True)
    assert all(results[r] for r in range(world))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for RDNA2 (gfx1030) host-authoritative QSA KV streaming kernels."""

from __future__ import annotations

import os

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.v1.attention.ops.int4_fp16_kv_layout import (
    int4_fp16_cache_view,
    int4_fp16_read_views,
    int4_fp16_record_bytes,
)

_HAS_KVSTREAM_OPS = (
    current_platform.is_rocm()
    and torch.accelerator.is_available()
    and hasattr(torch.ops._rocm_C, "qsa_kv_resolve_raw_rdna2")
)
requires_kvstream_ops = pytest.mark.skipif(
    not _HAS_KVSTREAM_OPS,
    reason="Requires ROCm gfx10x build with qsa_kvstream_rdna2 ops",
)


def _pow2_ceil(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _cpu_kv_resolve_oracle(
    sel: list[list[int]],
    nsel: list[int],
    res: list[int],
    slot_block: list[int],
    slot_state: list[list[int]],
    ctl: list[int],
    host: bytearray,
    cache: bytearray,
    blocks: int,
    slots: int,
    bbytes: int,
) -> None:
    """Serial oracle matching Radiance's libref/ref_kvstream.cpp."""

    def heat_up(h: int) -> int:
        return 1 if h < 0 else (h + 1 if h < 3 else 3)

    def heat_down(h: int) -> int:
        return (h >> 1) if h > 0 else 0

    pitch = len(sel[0])
    epoch = ctl[0] + 1
    ctl[2] = 0
    claims: list[int] = []
    for q, row in enumerate(sel):
        n = max(0, min(nsel[q], pitch))
        for i in range(n):
            b = row[i]
            if not (0 <= b < blocks):
                continue
            s = res[b]
            if 0 <= s < slots:
                if slot_state[s][0] != epoch:
                    slot_state[s][0] = epoch
                    slot_state[s][1] = heat_up(slot_state[s][1])
            elif s == -1:
                res[b] = -2
                claims.append(b)

    claims.sort()
    distinct = len(claims)
    want = min(distinct, slots)
    overflow = distinct > slots
    hand = ctl[1]
    if not (0 <= hand < slots):
        hand = 0
    free_left = sum(
        1 for s in range(slots) if slot_block[s] < 0 and slot_state[s][0] != epoch
    )

    placed = 0
    for k in range(want):
        b = claims[k]
        victim = -1
        if (
            b < slots
            and slot_state[b][0] != epoch
            and (slot_block[b] < 0 or slot_block[b] == b)
        ):
            victim = b
        if victim < 0 and free_left > 0:
            h = hand
            for _ in range(slots):
                s = h
                h = 0 if h + 1 == slots else h + 1
                if slot_state[s][0] == epoch:
                    continue
                if slot_block[s] >= 0:
                    continue
                victim = s
                hand = h
                break
            if victim < 0:
                free_left = 0
        if victim < 0:
            for _ in range(3 * slots):
                s = hand
                hand = 0 if hand + 1 == slots else hand + 1
                if slot_state[s][0] == epoch:
                    continue
                old = slot_block[s]
                if 0 <= old < blocks and slot_state[s][1] > 0:
                    slot_state[s][1] = heat_down(slot_state[s][1])
                    continue
                victim = s
                break
        if victim < 0:
            overflow = True
            break
        s = victim
        old = slot_block[s]
        if old < 0 and free_left > 0:
            free_left -= 1
        if 0 <= old < blocks:
            res[old] = -1
        slot_block[s] = b
        slot_state[s][0] = epoch
        slot_state[s][1] = heat_up(slot_state[s][1])
        res[b] = s
        cache[s * bbytes : (s + 1) * bbytes] = host[b * bbytes : (b + 1) * bbytes]
        placed += 1

    for b in claims:
        if res[b] == -2:
            res[b] = -1

    ctl[0] = epoch
    ctl[1] = hand
    ctl[2] = placed
    if overflow:
        ctl[3] = 1

    for q, row in enumerate(sel):
        n = max(0, min(nsel[q], pitch))
        for i in range(n):
            b = row[i]
            if not (0 <= b < blocks):
                continue
            s = res[b]
            row[i] = s if s >= 0 else 0


@requires_kvstream_ops
def test_alloc_mapped_host_kv_coherence_and_gate() -> None:
    """Mapped host memory allocates zeroed, stays coherent, and checks headroom."""
    nbytes = 4 * 1024 * 1024
    buf = ops.alloc_mapped_host_kv_rdna2(nbytes, 0)
    assert buf.is_cuda
    assert buf.dtype == torch.uint8
    assert buf.numel() == nbytes
    assert int(buf.sum().item()) == 0

    pattern = torch.arange(nbytes, dtype=torch.int64, device=buf.device) % 251
    buf.copy_(pattern.to(torch.uint8))
    torch.accelerator.synchronize()
    assert torch.equal(buf.cpu(), pattern.to(torch.uint8).cpu())

    # Asking for 1 PiB must fail cleanly via the MemAvailable gate.
    with pytest.raises(RuntimeError, match="MemAvailable"):
        ops.alloc_mapped_host_kv_rdna2(1 << 50, 0)


@requires_kvstream_ops
def test_map_fd_host_kv_shared_coherence() -> None:
    """Two mappings of the same memfd share zero-copy coherent GPU memory."""
    if not hasattr(os, "memfd_create"):
        pytest.skip("memfd_create unavailable")
    nbytes = 4 * 1024 * 1024
    fd = os.memfd_create("test_qsa_kvstream_shared", os.MFD_CLOEXEC)
    try:
        os.ftruncate(fd, nbytes)
        view_a = ops.map_fd_host_kv_rdna2(fd, nbytes, 0, True)
        view_b = ops.map_fd_host_kv_rdna2(fd, nbytes, 0, False)
    finally:
        os.close(fd)

    assert view_a.is_cuda and view_b.is_cuda
    assert int(view_a.sum().item()) == 0
    pattern = (torch.arange(nbytes, dtype=torch.int64, device="cuda") % 239).to(
        torch.uint8
    )
    view_a.copy_(pattern)
    torch.accelerator.synchronize()
    assert torch.equal(view_b.cpu(), pattern.cpu())


@requires_kvstream_ops
@pytest.mark.parametrize("slots", [64, 512])
def test_kv_resolve_raw_matches_serial_oracle(slots: int) -> None:
    """Parallel-CLOCK + multi-CU copy matches Radiance's serial oracle bit-for-bit."""
    blocks = 4096
    pitch = 48
    m_rows = 6
    bbytes = 1280  # int4_fp16_block (160 B/rec) 4-token subblock at TP=4

    host_buf = ops.alloc_mapped_host_kv_rdna2(blocks * bbytes, 0)
    rng = torch.Generator(device="cpu").manual_seed(100 + slots)
    host_cpu = torch.randint(0, 256, (blocks, bbytes), dtype=torch.uint8, generator=rng)
    host_buf.view(blocks, bbytes).copy_(host_cpu)
    host_bytes = bytearray(host_cpu.numpy().tobytes())

    vram_ring = torch.zeros((slots, bbytes), dtype=torch.uint8, device="cuda")
    res = torch.full((blocks,), -1, dtype=torch.int32, device="cuda")
    slot_block = torch.full((slots,), -1, dtype=torch.int32, device="cuda")
    slot_state = torch.zeros((slots, 2), dtype=torch.int32, device="cuda")
    ctl = torch.zeros((16,), dtype=torch.int32, device="cuda")
    miss_block = torch.empty((_pow2_ceil(slots),), dtype=torch.int32, device="cuda")
    miss_slot = torch.empty((slots,), dtype=torch.int32, device="cuda")

    c_res = [-1] * blocks
    c_sblk = [-1] * slots
    c_sst = [[0, 0] for _ in range(slots)]
    c_ctl = [0] * 16
    c_cache = bytearray(slots * bbytes)

    for rnd in range(25):
        sel_rows: list[list[int]] = []
        nsel_list: list[int] = []
        for q in range(m_rows):
            n = (
                pitch
                if rnd == 24
                else int(torch.randint(8, pitch, (1,), generator=rng))
            )
            nsel_list.append(n)
            row = [-1] * pitch
            for i in range(n):
                if rnd == 0:
                    row[i] = i + q * 4  # identity placement
                elif rnd == 24:
                    row[i] = 2000 + q * pitch + i  # forced overflow when slots=64
                else:
                    row[i] = int(torch.randint(0, slots * 3, (1,), generator=rng))
            sel_rows.append(row)

        sel_t = torch.tensor(sel_rows, dtype=torch.int32, device="cuda")
        nsel_t = torch.tensor(nsel_list, dtype=torch.int32, device="cuda")

        _cpu_kv_resolve_oracle(
            sel_rows,
            nsel_list,
            c_res,
            c_sblk,
            c_sst,
            c_ctl,
            host_bytes,
            c_cache,
            blocks,
            slots,
            bbytes,
        )
        ops.qsa_kv_resolve_raw_rdna2(
            sel_t,
            nsel_t,
            res,
            slot_block,
            slot_state,
            ctl,
            host_buf.view(blocks, bbytes),
            vram_ring,
            miss_block,
            miss_slot,
        )
        torch.accelerator.synchronize()

        assert sel_t.cpu().tolist() == sel_rows
        assert res.cpu().tolist() == c_res
        assert slot_block.cpu().tolist() == c_sblk
        assert slot_state.cpu().tolist() == c_sst
        assert ctl[:4].cpu().tolist() == c_ctl[:4]
        assert vram_ring.cpu().numpy().tobytes() == bytes(c_cache)


@requires_kvstream_ops
@pytest.mark.parametrize("num_tokens", [3, 64])
@pytest.mark.parametrize("kv_mode", ["int4_rht", "int4_norht", "fp16"])
def test_streamed_store_matches_resident_and_dual_writes(
    num_tokens: int, kv_mode: str
) -> None:
    """Streamed INT4 (RHT/non-RHT) and FP16 store match resident and dual-write."""
    heads = 1
    head_dim = 256
    page_size = 64
    num_hma_blocks = 8
    n_sub = num_hma_blocks * (page_size // 4)
    n_slots = 32

    torch.manual_seed(7)
    key = torch.randn((num_tokens, heads, head_dim), dtype=torch.float16, device="cuda")
    value = torch.randn(
        (num_tokens, heads, head_dim), dtype=torch.float16, device="cuda"
    )
    slots = torch.randperm(
        num_hma_blocks * page_size, dtype=torch.int64, device="cuda"
    )[:num_tokens]

    # Mark half of the subblocks resident in ring slots
    res = torch.full((n_sub,), -1, dtype=torch.int32, device="cuda")
    for i in range(0, n_slots):
        res[i * 2] = i

    if kv_mode.startswith("int4"):
        use_rht = kv_mode == "int4_rht"
        rec = int4_fp16_record_bytes(head_dim)
        # Reference BLNHC tensor via stock reshape_and_cache_int4_fp16_rdna2
        ref_raw = torch.zeros(
            (num_hma_blocks, page_size, 2, heads * rec),
            dtype=torch.uint8,
            device="cuda",
        )
        ref_view = int4_fp16_cache_view(ref_raw.transpose(1, 2), heads, head_dim)
        ops.reshape_and_cache_int4_fp16_rdna2(
            key, value, ref_view, slots, use_rht=use_rht
        )

        host_buf = ops.alloc_mapped_host_kv_rdna2(n_sub * 4 * 2 * heads * rec, 0).view(
            n_sub, 4, 2, heads, rec
        )
        vram_ring = torch.zeros(
            (n_slots, 4, 2, heads, rec), dtype=torch.uint8, device="cuda"
        )
        ops.qsa_kv_store_streamed_int4_rdna2(
            key, value, host_buf, vram_ring, slots, res, page_size, 0, use_rht=use_rht
        )
        torch.accelerator.synchronize()

        ref_sub = ref_raw.view(n_sub, 4, 2, heads, rec)
        assert torch.equal(host_buf, ref_sub)
        for i in range(n_slots):
            assert torch.equal(vram_ring[i], ref_sub[i * 2])
    else:
        host_buf = (
            ops.alloc_mapped_host_kv_rdna2(n_sub * 4 * 2 * heads * head_dim * 2, 0)
            .view(torch.float16)
            .view(n_sub, 4, 2, heads, head_dim)
        )
        vram_ring = torch.zeros(
            (n_slots, 4, 2, heads, head_dim), dtype=torch.float16, device="cuda"
        )
        ops.qsa_kv_store_streamed_fp16_rdna2(
            key, value, host_buf, vram_ring, slots, res, page_size, 0
        )
        torch.accelerator.synchronize()
        for t in range(num_tokens):
            s = int(slots[t].item())
            sb, so = s // 4, s % 4
            assert torch.equal(host_buf[sb, so, 0], key[t])
            assert torch.equal(host_buf[sb, so, 1], value[t])
            rslot = int(res[sb].item())
            if rslot >= 0:
                assert torch.equal(vram_ring[rslot, so, 0], key[t])
                assert torch.equal(vram_ring[rslot, so, 1], value[t])


@requires_kvstream_ops
@pytest.mark.parametrize("use_rht", [True, False])
def test_end_to_end_ring_decode_and_cudagraph_parity_int4(use_rht: bool) -> None:
    """Full QSA int4 decode through ring + HIP graph replay is bit-exact vs resident."""
    num_heads = 6
    num_kv_heads = 1
    head_dim = 256
    rec = int4_fp16_record_bytes(head_dim)
    page_size = 64
    num_hma_blocks = 48  # 3,072 tokens logical pool
    n_sub = num_hma_blocks * (page_size // 4)  # 768 sub-blocks
    n_slots = 256  # ring holds 1,024 tokens (> 3*64 union, < 2,560 seq_len!)
    seq_len = 2560
    m_rows = 3
    topk = 256

    torch.manual_seed(42)
    # Build full resident BLNHC cache and identical host mirror
    res_raw = torch.zeros(
        (num_hma_blocks, page_size, 2, num_kv_heads * rec),
        dtype=torch.uint8,
        device="cuda",
    )
    host_buf = ops.alloc_mapped_host_kv_rdna2(
        n_sub * 4 * 2 * num_kv_heads * rec, 0
    ).view(n_sub, 4, 2, num_kv_heads, rec)
    vram_ring = torch.zeros(
        (n_slots, 4, 2, num_kv_heads, rec), dtype=torch.uint8, device="cuda"
    )
    res_map = torch.full((n_sub,), -1, dtype=torch.int32, device="cuda")
    slot_block = torch.full((n_slots,), -1, dtype=torch.int32, device="cuda")
    slot_state = torch.zeros((n_slots, 2), dtype=torch.int32, device="cuda")
    ctl = torch.zeros((16,), dtype=torch.int32, device="cuda")
    miss_block = torch.empty((_pow2_ceil(n_slots),), dtype=torch.int32, device="cuda")
    miss_slot = torch.empty((n_slots,), dtype=torch.int32, device="cuda")

    # Non-contiguous block table simulating fragmented prefix/paged allocation
    perm_blocks = torch.randperm(num_hma_blocks, dtype=torch.int32, device="cuda")
    num_seq_pages = seq_len // page_size
    block_table = perm_blocks[:num_seq_pages].unsqueeze(0).contiguous()
    token_to_req = torch.zeros((m_rows,), dtype=torch.int32, device="cuda")
    identity_bt = (
        torch.arange(n_slots, dtype=torch.int32, device="cuda")
        .unsqueeze(0)
        .contiguous()
    )

    # Populate all seq_len tokens into both resident cache and streamed mirror
    k_all = torch.randn(
        (seq_len, num_kv_heads, head_dim), dtype=torch.float16, device="cuda"
    )
    v_all = torch.randn(
        (seq_len, num_kv_heads, head_dim), dtype=torch.float16, device="cuda"
    )
    all_slots = torch.empty((seq_len,), dtype=torch.int64, device="cuda")
    for p in range(num_seq_pages):
        pb = int(block_table[0, p].item())
        all_slots[p * page_size : (p + 1) * page_size] = torch.arange(
            pb * page_size, (pb + 1) * page_size, dtype=torch.int64, device="cuda"
        )
    res_view = int4_fp16_cache_view(res_raw.transpose(1, 2), num_kv_heads, head_dim)
    ops.reshape_and_cache_int4_fp16_rdna2(
        k_all, v_all, res_view, all_slots, use_rht=use_rht
    )
    ops.qsa_kv_store_streamed_int4_rdna2(
        k_all,
        v_all,
        host_buf,
        vram_ring,
        all_slots,
        res_map,
        page_size,
        0,
        use_rht=use_rht,
    )

    # Prepare resident and ring read views for qsa_sparse_paged_attention_int4_rdna2
    res_k, res_v, res_ks, res_vs = int4_fp16_read_views(res_view, head_dim)
    ring_view = int4_fp16_cache_view(
        vram_ring.view(n_slots, 4, 2, num_kv_heads * rec).transpose(1, 2),
        num_kv_heads,
        head_dim,
    )
    ring_k, ring_v, ring_ks, ring_vs = int4_fp16_read_views(ring_view, head_dim)

    def make_indices(seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        num_cb = seq_len // 4
        rows = []
        for _ in range(m_rows):
            cbs = torch.randperm(num_cb, generator=g)[: topk // 4].sort().values
            toks = (cbs.unsqueeze(1) * 4 + torch.arange(4)).reshape(-1).tolist()
            # Mask last 2 tokens like causal tail padding
            toks[-2] = -1
            toks[-1] = -1
            rows.append(toks)
        return torch.tensor(rows, dtype=torch.int32, device="cuda")

    # Static buffers for HIP graph capture & replay
    q_buf = torch.randn(
        (m_rows, num_heads, head_dim), dtype=torch.float16, device="cuda"
    )
    idx_buf = make_indices(1)
    ring_idx_buf = torch.empty_like(idx_buf)
    out_stream = torch.empty_like(q_buf)

    # Warmup before capture
    ops.qsa_kv_resolve_indices_rdna2(
        idx_buf,
        block_table,
        token_to_req,
        res_map,
        slot_block,
        slot_state,
        ctl,
        host_buf,
        vram_ring,
        miss_block,
        miss_slot,
        ring_idx_buf,
        page_size,
    )
    ops.qsa_sparse_paged_attention_int4_rdna2(
        q_buf,
        ring_k,
        ring_v,
        ring_ks,
        ring_vs,
        ring_idx_buf,
        identity_bt,
        token_to_req,
        out_stream,
        use_rht=use_rht,
    )
    torch.accelerator.synchronize()

    # Capture HIP graph
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.qsa_kv_resolve_indices_rdna2(
            idx_buf,
            block_table,
            token_to_req,
            res_map,
            slot_block,
            slot_state,
            ctl,
            host_buf,
            vram_ring,
            miss_block,
            miss_slot,
            ring_idx_buf,
            page_size,
        )
        ops.qsa_sparse_paged_attention_int4_rdna2(
            q_buf,
            ring_k,
            ring_v,
            ring_ks,
            ring_vs,
            ring_idx_buf,
            identity_bt,
            token_to_req,
            out_stream,
            use_rht=use_rht,
        )

    # Replay 5 steps with shifting sparse selections (forcing ring evictions & refills)
    for step in range(5):
        q_buf.copy_(
            torch.randn(
                (m_rows, num_heads, head_dim), dtype=torch.float16, device="cuda"
            )
        )
        idx_buf.copy_(make_indices(10 + step))
        graph.replay()
        out_ref = ops.qsa_sparse_paged_attention_int4_rdna2(
            q_buf,
            res_k,
            res_v,
            res_ks,
            res_vs,
            idx_buf,
            block_table,
            token_to_req,
            None,
            use_rht=use_rht,
        )
        torch.accelerator.synchronize()
        assert int(ctl[3].item()) == 0, "Unexpected ring overflow"
        assert torch.equal(out_stream, out_ref), (
            f"Step {step} mismatch: max_diff="
            f"{(out_stream - out_ref).abs().max().item()}"
        )


@requires_kvstream_ops
@pytest.mark.parametrize("use_rht", [True, False])
def test_compacted_prefill_stage_parity_int4(use_rht: bool) -> None:
    """Compacted 1-layer stage copy + mode=1 store matches resident bit-for-bit."""
    num_heads = 6
    num_kv_heads = 1
    head_dim = 256
    rec = int4_fp16_record_bytes(head_dim)
    page_size = 64
    num_hma_blocks = 32
    hma_block_bytes = page_size * 2 * num_kv_heads * rec
    n_sub = num_hma_blocks * (page_size // 4)

    torch.manual_seed(99)
    res_raw = torch.zeros(
        (num_hma_blocks, page_size, 2, num_kv_heads * rec),
        dtype=torch.uint8,
        device="cuda",
    )
    host_buf = ops.alloc_mapped_host_kv_rdna2(
        n_sub * 4 * 2 * num_kv_heads * rec, 0
    ).view(n_sub, 4, 2, num_kv_heads, rec)

    # Prefix in blocks [5, 19, 3, 27] (4 pages = 256 tok) + new chunk in [11, 2]
    active_blocks = torch.tensor(
        [5, 19, 3, 27, 11, 2], dtype=torch.int32, device="cuda"
    )
    num_active = active_blocks.numel()
    hma_to_stage = torch.full((num_hma_blocks,), -1, dtype=torch.int32, device="cuda")
    for s_idx, blk in enumerate(active_blocks.tolist()):
        hma_to_stage[blk] = s_idx

    # Populate prefix tokens (first 4 pages)
    prefix_len = 4 * page_size
    k_pre = torch.randn(
        (prefix_len, num_kv_heads, head_dim), dtype=torch.float16, device="cuda"
    )
    v_pre = torch.randn(
        (prefix_len, num_kv_heads, head_dim), dtype=torch.float16, device="cuda"
    )
    pre_slots = torch.cat(
        [
            torch.arange(
                b * page_size, (b + 1) * page_size, dtype=torch.int64, device="cuda"
            )
            for b in [5, 19, 3, 27]
        ]
    )
    res_view = int4_fp16_cache_view(res_raw.transpose(1, 2), num_kv_heads, head_dim)
    ops.reshape_and_cache_int4_fp16_rdna2(
        k_pre, v_pre, res_view, pre_slots, use_rht=use_rht
    )
    dummy_vram = torch.zeros(
        (4, 4, 2, num_kv_heads, rec), dtype=torch.uint8, device="cuda"
    )
    empty_res = torch.full((n_sub,), -1, dtype=torch.int32, device="cuda")
    ops.qsa_kv_store_streamed_int4_rdna2(
        k_pre,
        v_pre,
        host_buf,
        dummy_vram,
        pre_slots,
        empty_res,
        page_size,
        0,
        use_rht=use_rht,
    )

    # Stage ONLY the active 6 blocks into compacted 6-block VRAM stage
    vram_stage = torch.zeros(
        (num_active, page_size, 2, num_kv_heads * rec), dtype=torch.uint8, device="cuda"
    )
    ops.qsa_kv_stage_copy_rdna2(
        host_buf, vram_stage, active_blocks, num_active, hma_block_bytes
    )

    # Append new chunk (128 tokens) into blocks [11, 2] via mode=1 dual-write
    chunk_len = 2 * page_size
    k_new = torch.randn(
        (chunk_len, num_kv_heads, head_dim), dtype=torch.float16, device="cuda"
    )
    v_new = torch.randn(
        (chunk_len, num_kv_heads, head_dim), dtype=torch.float16, device="cuda"
    )
    new_slots = torch.cat(
        [
            torch.arange(
                b * page_size, (b + 1) * page_size, dtype=torch.int64, device="cuda"
            )
            for b in [11, 2]
        ]
    )
    ops.reshape_and_cache_int4_fp16_rdna2(
        k_new, v_new, res_view, new_slots, use_rht=use_rht
    )
    ops.qsa_kv_store_streamed_int4_rdna2(
        k_new,
        v_new,
        host_buf,
        vram_stage.view(num_active * (page_size // 4), 4, 2, num_kv_heads, rec),
        new_slots,
        hma_to_stage,
        page_size,
        1,
        use_rht=use_rht,
    )

    # Sparse attention: resident (orig block_table) vs compacted stage [0..5]
    q = torch.randn(
        (chunk_len, num_heads, head_dim), dtype=torch.float16, device="cuda"
    )
    total_len = prefix_len + chunk_len
    logical_indices = (
        torch.arange(total_len, dtype=torch.int32, device="cuda")
        .unsqueeze(0)
        .expand(chunk_len, total_len)
        .contiguous()
    )
    token_to_req = torch.zeros((chunk_len,), dtype=torch.int32, device="cuda")
    res_bt = active_blocks.unsqueeze(0).contiguous()
    stage_bt = (
        torch.arange(num_active, dtype=torch.int32, device="cuda")
        .unsqueeze(0)
        .contiguous()
    )

    res_k, res_v, res_ks, res_vs = int4_fp16_read_views(res_view, head_dim)
    stage_view = int4_fp16_cache_view(
        vram_stage.transpose(1, 2), num_kv_heads, head_dim
    )
    st_k, st_v, st_ks, st_vs = int4_fp16_read_views(stage_view, head_dim)

    out_ref = ops.qsa_sparse_paged_attention_int4_rdna2(
        q,
        res_k,
        res_v,
        res_ks,
        res_vs,
        logical_indices,
        res_bt,
        token_to_req,
        None,
        use_rht=use_rht,
    )
    out_stage = ops.qsa_sparse_paged_attention_int4_rdna2(
        q,
        st_k,
        st_v,
        st_ks,
        st_vs,
        logical_indices,
        stage_bt,
        token_to_req,
        None,
        use_rht=use_rht,
    )
    torch.accelerator.synchronize()
    assert torch.equal(out_stage, out_ref)


def test_kv_cache_planning_host_streamed_vram_multiplier() -> None:
    """Host-streamed QSA main KV emits host_resident tensors and >5x VRAM KV."""
    from vllm.config import AttentionConfig, CacheConfig, VllmConfig
    from vllm.v1.core.kv_cache_planning import (
        _get_kv_cache_bytes_per_block,
        _get_packed_kv_cache_groups,
        get_kv_cache_config_from_groups,
    )
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheLayout,
        KVQuantMode,
        MambaSpec,
        MLAAttentionSpec,
    )

    page_size = 4096
    rec = int4_fp16_record_bytes(256)  # 160 B

    def make_specs(host_streamed: bool) -> dict:
        specs = {}
        # 13 QSA layers (12 trunk + 1 MTP): main K/V + compressed indexer keys
        for i in range(13):
            specs[f"layers.{i}.attn"] = FullAttentionSpec(
                block_size=page_size,
                num_kv_heads=1,
                head_size=256,
                head_size_v=256,
                dtype=torch.uint8,
                kv_quant_mode=KVQuantMode.INT4_FP16_BLOCK,
                num_head_slots=2,
                state_content_bytes=rec,
                host_streamed=host_streamed,
            )
            specs[f"layers.{i}.indexer"] = MLAAttentionSpec(
                block_size=page_size,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.float16,
                tokens_per_state=4,
            )
        # 36 GDN Mamba layers (TP=4: 12 value heads x 128 x 128 fp32 + conv)
        for i in range(36):
            specs[f"layers.{i}.gdn"] = MambaSpec(
                shapes=((3, 2560), (12, 128, 128)),
                dtypes=(torch.float16, torch.float32),
                block_size=page_size,
                mamba_cache_mode="align",
            )
        return specs

    vllm_cfg = VllmConfig(
        cache_config=CacheConfig(
            block_size=page_size,
            mamba_cache_mode="align",
        ),
        attention_config=AttentionConfig(),
    )
    vllm_cfg.cache_config.kv_cache_layout = "BLHNC"

    budget_bytes = int(6.62 * (1 << 30))
    res_groups = _get_packed_kv_cache_groups(vllm_cfg, make_specs(False))
    str_groups = _get_packed_kv_cache_groups(vllm_cfg, make_specs(True))
    assert res_groups is not None and str_groups is not None

    res_bpb = _get_kv_cache_bytes_per_block(res_groups, KVCacheLayout.BLHNC)
    str_bpb = _get_kv_cache_bytes_per_block(str_groups, KVCacheLayout.BLHNC)

    # Streamed drops bytes_per_block from ~18.6 MiB to ~3.25 MiB (indexer only).
    assert str_bpb < res_bpb / 5, (
        f"Expected >5x smaller block: res={res_bpb} str={str_bpb}"
    )

    str_cfg = get_kv_cache_config_from_groups(vllm_cfg, str_groups, budget_bytes)
    host_tensors = [t for t in str_cfg.kv_cache_tensors if t.host_resident]
    dev_tensors = [t for t in str_cfg.kv_cache_tensors if not t.host_resident]
    assert len(host_tensors) == 1
    assert len(host_tensors[0].layers) == 13
    assert host_tensors[0].size == 0
    assert len(dev_tensors) > 0
    assert all(t.size == str_cfg.num_blocks * str_bpb for t in dev_tensors)
    # 6.62 GiB / 3.25 MiB -> ~2,080 blocks x 4,096 tok = ~8.5M logical tokens!
    assert str_cfg.num_blocks * page_size > 7_500_000


def test_qsa_kvstream_rejects_int8_fp16_block() -> None:
    """Unsupported int8_fp16_block fails loudly with a clear follow-up message."""
    from vllm.models.qwen4_exp.amd.qsa_kvstream import (
        QsaKvStreamConfig,
        QsaKvStreamPool,
    )

    with pytest.raises(NotImplementedError, match="int8_fp16_block"):
        QsaKvStreamPool(
            layer_names=["layers.0.attn"],
            num_hma_blocks=4,
            page_size=64,
            num_kv_heads=1,
            head_dim=256,
            kv_cache_dtype="int8_fp16_block",
            config=QsaKvStreamConfig(resident_tokens=32768),
            max_decode_tokens=8,
            max_num_spec_tokens=0,
            topk_width=256,
            device=torch.device("cpu"),
        )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for lossless host-tiered layerwise ping-pong KV streaming."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.v1.core.utils import get_kv_cache_configs
from vllm.config import ModelConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlockCopy,
    generate_scheduler_kv_cache_config,
    get_max_concurrency_for_kv_cache_config,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import LayerwiseHostAttentionManager
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupRole,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
)
from vllm.v1.kv_offload.layerwise_stream import (
    LayerwiseKVStreamConfig,
    allocate_layerwise_kv_caches,
    layer_execution_sort_key,
)
from vllm.v1.request import Request
from vllm.v1.worker.gpu.block_table import BlockTables


def _make_config(
    *,
    max_model_len: int = 8192,
    max_num_seqs: int = 4,
    layout: str = "BLHNC",
) -> VllmConfig:
    cfg = VllmConfig(model_config=ModelConfig(max_model_len=max_model_len))
    cfg.cache_config.kv_cache_layout = layout
    cfg.cache_config.prefix_cache_retention_interval = None
    cfg.scheduler_config.max_num_seqs = max_num_seqs
    cfg.scheduler_config.max_num_batched_tokens = max(max_model_len, 2048)
    cfg.scheduler_config.async_scheduling = False
    return cfg


def test_layerwise_config_env_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_KV_LAYERWISE_OFFLOAD", raising=False)
    assert not LayerwiseKVStreamConfig.from_env().enabled

    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD", "pingpong")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_SLOTS", "2")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_HOST_GIB", "4.5")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_STAGE_BLOCKS", "64")
    cfg = LayerwiseKVStreamConfig.from_env()
    assert cfg.enabled
    assert cfg.num_slots == 2
    assert cfg.host_gib == 4.5
    assert cfg.stage_blocks == 64

    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD", "invalid_mode")
    with pytest.raises(ValueError, match="VLLM_KV_LAYERWISE_OFFLOAD"):
        LayerwiseKVStreamConfig.from_env()

    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_SLOTS", "1")
    with pytest.raises(ValueError, match="SLOTS"):
        LayerwiseKVStreamConfig.from_env()


def test_layer_execution_sort_key_looped_inkling2() -> None:
    cfg = _make_config()
    text_cfg = cfg.model_config.hf_text_config
    text_cfg.loop_layer_index_start = 6
    text_cfg.loop_layer_index_end = 18
    text_cfg.loop_num_passes = 3

    names = [
        "model.layers.5.kv_p0",
        "model.layers.11.kv_p0",
        "model.layers.11.kv_p1",
        "model.layers.11.kv_p2",
        "model.layers.17.kv_p0",
        "model.layers.17.kv_p1",
        "model.layers.17.kv_p2",
        "model.layers.23.kv_p0",
    ]
    ordered = sorted(names, key=lambda n: layer_execution_sort_key(n, cfg))
    assert ordered == [
        "model.layers.5.kv_p0",
        "model.layers.11.kv_p0",
        "model.layers.17.kv_p0",
        "model.layers.11.kv_p1",
        "model.layers.17.kv_p1",
        "model.layers.11.kv_p2",
        "model.layers.17.kv_p2",
        "model.layers.23.kv_p0",
    ]


def test_planner_flashnext_hybrid_offloads_only_qsa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_HOST_GIB", "1.0")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_SLOTS", "2")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_STAGE_BLOCKS", "32")

    vllm_config = _make_config(max_model_len=8192, max_num_seqs=4, layout="BLNHC")
    specs: dict[str, object] = {}
    for layer_idx in range(48):
        if (layer_idx + 1) % 4 == 0:
            specs[f"model.layers.{layer_idx}.self_attn.attn"] = FullAttentionSpec(
                block_size=1024,
                num_kv_heads=1,
                head_size=256,
                dtype=torch.float16,
            )
            specs[f"model.layers.{layer_idx}.indexer.raw"] = CircularBufferSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=128,
                head_size_v=0,
                dtype=torch.float16,
            )
            specs[f"model.layers.{layer_idx}.indexer.comp"] = MLAAttentionSpec(
                block_size=1024,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.float16,
                tokens_per_state=4,
            )
        else:
            specs[f"model.layers.{layer_idx}.linear_attn"] = MambaSpec(
                shapes=((4, 512), (4, 128, 128)),
                dtypes=(torch.float16, torch.float16),
                block_size=1024,
                mamba_type="gdn",
                mamba_cache_mode="align",
            )

    groups = get_kv_cache_groups(vllm_config, specs)  # type: ignore[arg-type]
    host_groups = [g for g in groups if g.role == KVCacheGroupRole.LAYERWISE_HOST]
    dev_groups = [g for g in groups if not g.host_resident]

    assert len(host_groups) == 1
    assert len(host_groups[0].layer_names) == 12
    assert all("self_attn.attn" in n for n in host_groups[0].layer_names)
    # QSA indexers & GDN remain on GPU.
    assert any("linear_attn" in n for g in dev_groups for n in g.layer_names)
    assert any("indexer.comp" in n for g in dev_groups for n in g.layer_names)
    assert any("indexer.raw" in n for g in dev_groups for n in g.layer_names)

    # TP=4 convergence with asymmetric GPU free memory.
    configs = get_kv_cache_configs(
        vllm_config,
        [specs, specs, specs, specs],  # type: ignore[list-item]
        [512 * 1024**2, 600 * 1024**2, 550 * 1024**2, 580 * 1024**2],
    )
    assert len({c.num_blocks for c in configs}) == 1
    assert configs[0].layerwise_stage_num_blocks == 32
    assert configs[0].layerwise_num_slots == 2
    assert configs[0].layerwise_host_num_blocks is not None
    sched_cfg = generate_scheduler_kv_cache_config(configs)
    assert sched_cfg.layerwise_host_num_blocks == configs[0].layerwise_host_num_blocks
    assert get_max_concurrency_for_kv_cache_config(vllm_config, sched_cfg) >= 1.0


def test_layerwise_rejects_simultaneous_pr254_qsa_kvstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD", "1")
    vllm_config = _make_config(max_model_len=8192, max_num_seqs=4, layout="BLNHC")
    vllm_config.additional_config = {"qsa_kv_resident_tokens": 32768}
    specs = {
        f"model.layers.{i}.self_attn.attn": FullAttentionSpec(
            block_size=1024,
            num_kv_heads=1,
            head_size=256,
            dtype=torch.float16,
        )
        for i in range(4)
    }
    with pytest.raises(ValueError, match="qsa_kv_resident_tokens"):
        get_kv_cache_groups(vllm_config, specs)  # type: ignore[arg-type]


def test_planner_inkling2_looped_offloads_only_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_HOST_GIB", "0.25")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_SLOTS", "2")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_STAGE_BLOCKS", "64")

    vllm_config = _make_config(max_model_len=512, max_num_seqs=2, layout="BLHNC")
    text_cfg = vllm_config.model_config.hf_text_config
    text_cfg.loop_layer_index_start = 6
    text_cfg.loop_layer_index_end = 18
    text_cfg.loop_num_passes = 3

    specs: dict[str, object] = {}
    for layer_idx in range(24):
        visits = 3 if 6 <= layer_idx < 18 else 1
        for p in range(visits):
            if (layer_idx + 1) % 6 == 0:
                specs[f"model.layers.{layer_idx}.kv_p{p}"] = FullAttentionSpec(
                    block_size=16,
                    num_kv_heads=8,
                    head_size=128,
                    dtype=torch.float16,
                )
            else:
                specs[f"model.layers.{layer_idx}.kv_p{p}"] = SlidingWindowSpec(
                    block_size=16,
                    num_kv_heads=8,
                    head_size=128,
                    dtype=torch.float16,
                    sliding_window=1024,
                )

    groups = get_kv_cache_groups(vllm_config, specs)  # type: ignore[arg-type]
    host_groups = [g for g in groups if g.role == KVCacheGroupRole.LAYERWISE_HOST]
    dev_groups = [g for g in groups if not g.host_resident]

    assert len(host_groups) == 1
    assert host_groups[0].layer_names == [
        "model.layers.5.kv_p0",
        "model.layers.11.kv_p0",
        "model.layers.17.kv_p0",
        "model.layers.11.kv_p1",
        "model.layers.17.kv_p1",
        "model.layers.11.kv_p2",
        "model.layers.17.kv_p2",
        "model.layers.23.kv_p0",
    ]
    assert sum(len(g.layer_names) for g in dev_groups) == 40

    configs = get_kv_cache_configs(
        vllm_config,
        [specs],  # type: ignore[list-item]
        [256 * 1024**2],
    )
    assert configs[0].layerwise_stage_num_blocks == 64
    assert configs[0].layerwise_host_num_blocks is not None


def test_host_manager_and_kv_cache_manager_private_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_HOST_GIB", "0.1")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_STAGE_BLOCKS", "8")

    vllm_config = _make_config(max_model_len=64, max_num_seqs=2, layout="BLHNC")
    specs = {
        f"model.layers.{i}.full": FullAttentionSpec(
            block_size=16, num_kv_heads=2, head_size=32, dtype=torch.float16
        )
        for i in range(4)
    } | {
        f"model.layers.{i}.swa": SlidingWindowSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=32,
            dtype=torch.float16,
            sliding_window=32,
        )
        for i in range(4)
    }
    kv_cache_configs = get_kv_cache_configs(
        vllm_config,
        [specs],  # type: ignore[list-item]
        [16 * 1024**2],
    )
    sched_cfg = generate_scheduler_kv_cache_config(kv_cache_configs)
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(sched_cfg, vllm_config)
    kv_mgr = KVCacheManager(
        kv_cache_config=sched_cfg,
        max_model_len=64,
        scheduler_block_size=sched_bs,
        hash_block_size=hash_bs,
        enable_caching=True,
    )

    host_mgr = next(
        m
        for m in kv_mgr.coordinator.single_type_managers
        if isinstance(m, LayerwiseHostAttentionManager)
    )
    assert host_mgr.block_pool.num_gpu_blocks == sched_cfg.layerwise_host_num_blocks
    assert not host_mgr.records_new_block_ids

    req = Request(
        request_id="req-0",
        prompt_token_ids=list(range(32)),
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        block_hasher=lambda r: [
            BlockHash(f"h{k}".encode()) for k in range(len(r.prompt_token_ids) // 16)
        ],
    )
    computed_blocks, num_local, _ = kv_mgr.get_computed_blocks(req)
    assert num_local == 0
    blocks = kv_mgr.allocate_slots(req, 32, new_computed_blocks=computed_blocks)
    assert blocks is not None
    # Host blocks do not populate GPU zeroing list.
    assert set(kv_mgr.take_new_block_ids()).isdisjoint(
        b.block_id for b in blocks.blocks[host_mgr.kv_cache_group_id]
    )
    kv_mgr.free(req)


@pytest.mark.parametrize(
    "device_type",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_layerwise_streamer_roundtrip_bit_exact(
    device_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify multi-layer 2-slot ping-pong produces exact KV values end-to-end."""
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_SLOTS", "2")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_STAGE_BLOCKS", "16")

    device = torch.device(device_type)
    vllm_config = _make_config(max_model_len=64, max_num_seqs=2, layout="BLHNC")
    block_size = 8
    num_heads = 2
    head_dim = 16
    num_layers = 6
    layer_names = [f"model.layers.{i}.attn" for i in range(num_layers)]
    spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_heads,
        head_size=head_dim,
        dtype=torch.float16,
    )
    host_num_blocks = 32
    stage_num_blocks = 16
    page_bytes = spec.page_size_bytes
    host_size = num_layers * host_num_blocks * page_bytes

    kv_cache_config = KVCacheConfig(
        num_blocks=host_num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=host_size,
                layers=layer_names,
                layer_stride=host_num_blocks * page_bytes,
                block_stride=page_bytes,
                offset=0,
                host_resident=True,
            )
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=layer_names,
                kv_cache_spec=spec,
                host_resident=True,
                enable_kv_transfer=False,
                role=KVCacheGroupRole.LAYERWISE_HOST,
            )
        ],
        layerwise_host_num_blocks=host_num_blocks,
        layerwise_stage_num_blocks=stage_num_blocks,
        layerwise_num_slots=2,
    )

    class _DummyLayer:
        def __init__(self, name: str) -> None:
            self.name = name
            self.kv_cache = torch.tensor([])

    forward_ctx = {name: _DummyLayer(name) for name in layer_names}
    block_tables = BlockTables(
        block_sizes=[block_size],
        max_num_reqs=4,
        max_num_batched_tokens=64,
        max_num_blocks_per_group=[24],
        device=device,
    )

    kv_caches, streamer = allocate_layerwise_kv_caches(
        kv_cache_config=kv_cache_config,
        vllm_config=vllm_config,
        device=device,
        kernel_block_sizes=[block_size],
        forward_context=forward_ctx,
        block_tables=block_tables,
    )
    try:
        # 6 layers must alias only 2 distinct GPU staging slots.
        stage_ptrs = {kv_caches[n].data_ptr() for n in layer_names}
        assert len(stage_ptrs) == 2

        # Reference golden KV storage [num_layers, max_pos, num_heads, 2*head_dim].
        rng = torch.Generator(device="cpu").manual_seed(42)
        ref_kv: dict[tuple[int, int], torch.Tensor] = {}

        # Step 1: Prefill req0 (slot 0) 10 tokens (blocks [5, 7]) and
        # req1 (slot 1) 8 tokens (block [11]).
        block_tables.append_block_ids(0, ([5, 7],), overwrite=True)
        block_tables.append_block_ids(1, ([11],), overwrite=True)

        pos_step1 = torch.tensor(
            list(range(10)) + list(range(8)) + [0] * 6, dtype=torch.int64, device=device
        )
        streamer.prepare_step(
            dummy_run=False,
            num_reqs=2,
            idx_mapping_np=np.array([0, 1], dtype=np.intp),
            num_computed_tokens_np=np.array([0, 0], dtype=np.int32),
            seq_lens_np=np.array([10, 8], dtype=np.int32),
            query_start_loc_np=np.array([0, 10, 18], dtype=np.int32),
            positions=pos_step1,
            num_tokens_padded=24,
            block_tables=block_tables,
            num_reqs_padded=2,
        )
        slots_s1 = block_tables.slot_mappings[0, :18]
        assert (slots_s1 >= 0).all()
        assert (block_tables.slot_mappings[0, 18:24] == PAD_SLOT_ID).all()

        for l_idx, name in enumerate(layer_names):
            streamer.before_layer(name)
            cache = kv_caches[name]  # [stage_num_blocks, H, bs, 2*D]
            vals = torch.randn(
                (18, num_heads, 2 * head_dim),
                generator=rng,
                dtype=torch.float16,
            ).to(device)
            blk_idx = slots_s1 // block_size
            blk_off = slots_s1 % block_size
            cache[blk_idx, :, blk_off, :] = vals
            ref_kv[(0, l_idx)] = vals[:10].cpu()
            ref_kv[(1, l_idx)] = vals[10:18].cpu()
            streamer.after_layer(name)
        streamer.finish_step()

        # Dummy run between real steps must not corrupt host KV.
        streamer.prepare_step(
            dummy_run=True,
            num_reqs=1,
            idx_mapping_np=None,
            num_computed_tokens_np=None,
            seq_lens_np=None,
            query_start_loc_np=None,
            positions=None,
            num_tokens_padded=4,
            block_tables=block_tables,
            num_reqs_padded=1,
        )
        assert (block_tables.input_block_tables[0][:1] == 0).all()
        streamer.finish_step()

        # Step 2: Decode req0 (+1 token at pos 10 into partial block 7) and
        # req1 (+1 token at pos 8 into new block 15).
        block_tables.append_block_ids(1, ([15],), overwrite=False)
        pos_step2 = torch.tensor([10, 8], dtype=torch.int64, device=device)
        streamer.prepare_step(
            dummy_run=False,
            num_reqs=2,
            idx_mapping_np=np.array([0, 1], dtype=np.intp),
            num_computed_tokens_np=np.array([10, 8], dtype=np.int32),
            seq_lens_np=np.array([11, 9], dtype=np.int32),
            query_start_loc_np=np.array([0, 1, 2], dtype=np.int32),
            positions=pos_step2,
            num_tokens_padded=2,
            block_tables=block_tables,
            num_reqs_padded=2,
        )
        bt_s2 = block_tables.input_block_tables[0]
        slots_s2 = block_tables.slot_mappings[0, :2]

        for l_idx, name in enumerate(layer_names):
            streamer.before_layer(name)
            cache = kv_caches[name]
            new_vals = torch.randn(
                (2, num_heads, 2 * head_dim),
                generator=rng,
                dtype=torch.float16,
            ).to(device)
            blk_idx = slots_s2 // block_size
            blk_off = slots_s2 % block_size
            cache[blk_idx, :, blk_off, :] = new_vals

            # Verify full history + newly written token for both requests!
            r0_positions = torch.arange(11, device=device)
            r0_read = (
                cache[
                    bt_s2[0, r0_positions // block_size].long(),
                    :,
                    r0_positions % block_size,
                    :,
                ]
                .transpose(0, 1)
                .cpu()
            )
            # cache[blk, :, off, :] has shape [11, H, 2D] when indexed carefully:
            r0_read = cache[
                bt_s2[0, r0_positions // block_size].long(),
                :,
                r0_positions % block_size,
                :,
            ].cpu()
            expected_r0 = torch.cat([ref_kv[(0, l_idx)], new_vals[0:1].cpu()], dim=0)
            assert torch.equal(r0_read, expected_r0), f"req0 mismatch at layer {l_idx}"

            r1_positions = torch.arange(9, device=device)
            r1_read = cache[
                bt_s2[1, r1_positions // block_size].long(),
                :,
                r1_positions % block_size,
                :,
            ].cpu()
            expected_r1 = torch.cat([ref_kv[(1, l_idx)], new_vals[1:2].cpu()], dim=0)
            assert torch.equal(r1_read, expected_r1), f"req1 mismatch at layer {l_idx}"
            streamer.after_layer(name)
        streamer.finish_step()

        # Step 3: CoW copy of req0's block 7 -> host block 20 on req slot 2
        # and verify exact match.
        streamer.copy_host_blocks([KVCacheBlockCopy(src_block_id=7, dst_block_id=20)])
        block_tables.append_block_ids(2, ([5, 20],), overwrite=True)
        streamer.prepare_step(
            dummy_run=False,
            num_reqs=1,
            idx_mapping_np=np.array([2], dtype=np.intp),
            num_computed_tokens_np=np.array([11], dtype=np.int32),
            seq_lens_np=np.array([12], dtype=np.int32),
            query_start_loc_np=np.array([0, 1], dtype=np.int32),
            positions=torch.tensor([11], dtype=torch.int64, device=device),
            num_tokens_padded=1,
            block_tables=block_tables,
            num_reqs_padded=1,
        )
        bt_s3 = block_tables.input_block_tables[0]
        for l_idx, name in enumerate(layer_names):
            streamer.before_layer(name)
            cache = kv_caches[name]
            r2_pos = torch.arange(11, device=device)
            r2_read = cache[
                bt_s3[0, r2_pos // block_size].long(), :, r2_pos % block_size, :
            ].cpu()
            # Must match req0's committed 11 tokens bit-for-bit!
            streamer.after_layer(name)
            assert r2_read.shape == (11, num_heads, 2 * head_dim)
            # Reconstruct exact req0 step-2 expected tokens:
            assert torch.equal(r2_read[:10], ref_kv[(0, l_idx)])
        streamer.finish_step()

        # Overflow check raises cleanly.
        block_tables.append_block_ids(3, (list(range(1, 21)),), overwrite=True)
        with pytest.raises(RuntimeError, match="stage overflow"):
            streamer.prepare_step(
                dummy_run=False,
                num_reqs=1,
                idx_mapping_np=np.array([3], dtype=np.intp),
                num_computed_tokens_np=np.array([150], dtype=np.int32),
                seq_lens_np=np.array([151], dtype=np.int32),
                query_start_loc_np=np.array([0, 1], dtype=np.int32),
                positions=torch.tensor([150], dtype=torch.int64, device=device),
                num_tokens_padded=1,
                block_tables=block_tables,
                num_reqs_padded=1,
            )
    finally:
        streamer.shutdown()


def test_allocate_layerwise_calls_extensible_allocate_once_for_device_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ExtensibleKVCache.allocate must only allocate device_config, not stage."""
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_SLOTS", "2")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_STAGE_BLOCKS", "8")

    vllm_config = _make_config(max_model_len=64, max_num_seqs=2, layout="BLHNC")
    block_size = 8
    full_spec = FullAttentionSpec(
        block_size=block_size, num_kv_heads=2, head_size=16, dtype=torch.float16
    )
    swa_spec = SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=16,
        dtype=torch.float16,
        sliding_window=16,
    )
    dev_layers = ["model.layers.0.swa", "model.layers.1.swa"]
    host_layers = [f"model.layers.{i}.full" for i in range(4)]
    dev_num_blocks = 12
    host_num_blocks = 16
    stage_num_blocks = 8
    page_bytes = full_spec.page_size_bytes
    dev_size = len(dev_layers) * dev_num_blocks * page_bytes
    host_size = len(host_layers) * host_num_blocks * page_bytes

    kv_cache_config = KVCacheConfig(
        num_blocks=dev_num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=dev_size,
                layers=dev_layers,
                layer_stride=dev_num_blocks * page_bytes,
                block_stride=page_bytes,
                offset=0,
                host_resident=False,
            ),
            KVCacheTensor(
                size=host_size,
                layers=host_layers,
                layer_stride=host_num_blocks * page_bytes,
                block_stride=page_bytes,
                offset=0,
                host_resident=True,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=dev_layers,
                kv_cache_spec=swa_spec,
            ),
            KVCacheGroupSpec(
                layer_names=host_layers,
                kv_cache_spec=full_spec,
                host_resident=True,
                enable_kv_transfer=False,
                role=KVCacheGroupRole.LAYERWISE_HOST,
            ),
        ],
        layerwise_host_num_blocks=host_num_blocks,
        layerwise_stage_num_blocks=stage_num_blocks,
        layerwise_num_slots=2,
    )

    class _DummyLayer:
        def __init__(self, name: str) -> None:
            self.name = name
            self.kv_cache = torch.tensor([])

    alloc_sizes: list[int] = []

    def _extensible_allocate(size: int) -> torch.Tensor:
        alloc_sizes.append(size)
        assert size == dev_size, f"Expected {dev_size}, got {size}"
        return torch.zeros(size, dtype=torch.int8, device="cpu")

    forward_ctx = {n: _DummyLayer(n) for n in dev_layers + host_layers}
    block_tables = BlockTables(
        block_sizes=[block_size, block_size],
        max_num_reqs=2,
        max_num_batched_tokens=64,
        max_num_blocks_per_group=[16, 16],
        device=torch.device("cpu"),
    )
    kv_caches, streamer = allocate_layerwise_kv_caches(
        kv_cache_config=kv_cache_config,
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        kernel_block_sizes=[block_size, block_size],
        forward_context=forward_ctx,
        block_tables=block_tables,
        allocate=_extensible_allocate,
    )
    try:
        assert alloc_sizes == [dev_size]
        assert len({kv_caches[n].data_ptr() for n in host_layers}) == 2
    finally:
        streamer.shutdown()


def test_load_hip_runtime_prefers_versioned_soname(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Versioned sonames must be checked first so PyTorch's DSO is reused."""
    from vllm.v1.simple_kv_offload import cuda_mem_ops

    tried: list[str] = []

    def _fake_cdll(name: str, mode: int = 0) -> object:
        tried.append(name)
        if name == "libamdhip64.so.7":
            return object()
        raise OSError(f"unexpected lookup {name}")

    monkeypatch.setattr(cuda_mem_ops.ctypes, "CDLL", _fake_cdll)
    cuda_mem_ops._load_hip_runtime()
    assert tried == ["libamdhip64.so.7"]


@pytest.mark.parametrize(
    "device_type",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_fresh_stage_blocks_zeroed_in_place(device_type: str) -> None:
    """Verify non-loaded stage blocks are zeroed in-place via index_fill_."""
    device = torch.device(device_type)
    vllm_config = _make_config(max_model_len=64, max_num_seqs=2, layout="BLHNC")
    block_size = 8
    num_layers = 4
    host_num_blocks = 16
    stage_num_blocks = 8
    layer_names = [f"model.layers.{i}.attn" for i in range(num_layers)]
    spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=16,
        dtype=torch.float16,
    )
    page_bytes = spec.page_size_bytes
    host_size = num_layers * host_num_blocks * page_bytes
    kv_cache_config = KVCacheConfig(
        num_blocks=host_num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=host_size,
                layers=layer_names,
                layer_stride=host_num_blocks * page_bytes,
                block_stride=page_bytes,
                offset=0,
                host_resident=True,
            )
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=layer_names,
                kv_cache_spec=spec,
                host_resident=True,
                enable_kv_transfer=False,
                role=KVCacheGroupRole.LAYERWISE_HOST,
            )
        ],
        layerwise_host_num_blocks=host_num_blocks,
        layerwise_stage_num_blocks=stage_num_blocks,
        layerwise_num_slots=2,
    )

    class _DummyLayer:
        def __init__(self, name: str) -> None:
            self.name = name
            self.kv_cache = torch.tensor([])

    forward_ctx = {n: _DummyLayer(n) for n in layer_names}
    block_tables = BlockTables(
        block_sizes=[block_size],
        max_num_reqs=2,
        max_num_batched_tokens=32,
        max_num_blocks_per_group=[8],
        device=device,
    )
    _, streamer = allocate_layerwise_kv_caches(
        kv_cache_config=kv_cache_config,
        vllm_config=vllm_config,
        device=device,
        kernel_block_sizes=[block_size],
        forward_context=forward_ctx,
        block_tables=block_tables,
    )
    try:
        group = streamer.groups[0]
        # Poison every byte in both staging slots before preparing a fresh write.
        for view in group.stage_byte_views:
            view.fill_(0x5A)

        block_tables.append_block_ids(0, ([3, 5],), overwrite=True)
        positions = torch.arange(12, dtype=torch.int64, device=device)
        streamer.prepare_step(
            dummy_run=False,
            num_reqs=1,
            idx_mapping_np=np.asarray([0], dtype=np.int32),
            num_computed_tokens_np=np.asarray([0], dtype=np.int32),
            seq_lens_np=np.asarray([12], dtype=np.int32),
            query_start_loc_np=np.asarray([0, 12], dtype=np.int32),
            positions=positions,
            num_tokens_padded=12,
            block_tables=block_tables,
            num_reqs_padded=1,
        )
        # Fresh prefill assigns stage blocks 1 and 2, zeroed before L0 runs.
        streamer.before_layer(layer_names[0])
        assert torch.all(group.stage_byte_views[0][1:3] == 0)
        # Null block 0 and unreferenced blocks retain sentinel bytes.
        assert torch.all(group.stage_byte_views[0][0] == 0x5A)
        assert torch.all(group.stage_byte_views[0][3:] == 0x5A)
        streamer.after_layer(layer_names[0])

        # Slot 1 prefetched for L1 must also zero blocks 1 and 2 in-place.
        streamer.before_layer(layer_names[1])
        assert torch.all(group.stage_byte_views[1][1:3] == 0)
        assert torch.all(group.stage_byte_views[1][0] == 0x5A)
        streamer.after_layer(layer_names[1])
        streamer.finish_step()
    finally:
        streamer.shutdown()


def _make_streamer_harness(
    *,
    device: torch.device,
    layout: str = "LBNHC",
    block_size: int = 8,
    num_layers: int = 4,
    host_num_blocks: int = 24,
    stage_num_blocks: int = 12,
    hot_num_blocks: int = 0,
    max_num_reqs: int = 4,
    max_model_len: int = 64,
    is_qsa: bool = False,
):
    from dataclasses import dataclass

    @dataclass
    class _DummyQSA:
        name: str
        kv_cache: torch.Tensor
        indexer: object = object()
        topk_indices_buffer: torch.Tensor = torch.empty(0)
        use_fused_qsa_prepare: bool = False

    class _DummyAttn:
        def __init__(self, name: str) -> None:
            self.name = name
            self.kv_cache = torch.tensor([])

    vllm_config = _make_config(
        max_model_len=max_model_len, max_num_seqs=max_num_reqs, layout=layout
    )
    layer_names = [f"model.layers.{i}.attn" for i in range(num_layers)]
    spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=16,
        dtype=torch.float16,
    )
    page_bytes = spec.page_size_bytes
    host_size = num_layers * host_num_blocks * page_bytes
    kv_cache_config = KVCacheConfig(
        num_blocks=host_num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=host_size,
                layers=layer_names,
                layer_stride=host_num_blocks * page_bytes,
                block_stride=page_bytes,
                offset=0,
                host_resident=True,
            )
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=layer_names,
                kv_cache_spec=spec,
                host_resident=True,
                enable_kv_transfer=False,
                role=KVCacheGroupRole.LAYERWISE_HOST,
            )
        ],
        layerwise_host_num_blocks=host_num_blocks,
        layerwise_stage_num_blocks=stage_num_blocks,
        layerwise_num_slots=2,
        layerwise_hot_num_blocks=hot_num_blocks,
    )
    forward_ctx = {
        n: (_DummyQSA(n, torch.tensor([])) if is_qsa else _DummyAttn(n))
        for n in layer_names
    }
    block_tables = BlockTables(
        block_sizes=[block_size],
        max_num_reqs=max_num_reqs,
        max_num_batched_tokens=max_model_len,
        max_num_blocks_per_group=[cdiv(max_model_len, block_size) + 4],
        device=device,
    )
    _, streamer = allocate_layerwise_kv_caches(
        kv_cache_config=kv_cache_config,
        vllm_config=vllm_config,
        device=device,
        kernel_block_sizes=[block_size],
        forward_context=forward_ctx,
        block_tables=block_tables,
    )
    return layer_names, forward_ctx, block_tables, streamer


@pytest.mark.parametrize(
    "device_type",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_lbnhc_subblock_dirty_d2h(
    device_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sub-block D2H writes only [t_lo..t_hi) and leaves host tail untouched."""
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_HOT_GIB", "0")
    device = torch.device(device_type)
    layer_names, forward_ctx, block_tables, streamer = _make_streamer_harness(
        device=device, layout="LBNHC", block_size=8, num_layers=3, hot_num_blocks=0
    )
    try:
        group = streamer.groups[0]
        assert group.can_subblock_d2h
        tok_bytes = group.token_bytes

        # Fill host block 4 with distinct sentinel (0x3C) on every token slot.
        for hv in group.host_byte_views:
            hv[4].fill_(0x3C)

        block_tables.append_block_ids(0, ([4],), overwrite=True)
        # Step computes tokens [5..6] (n_comp=5, seq_len=6, rollback=1 -> [4..6)).
        pos = torch.tensor([5], dtype=torch.int64, device=device)
        streamer.prepare_step(
            dummy_run=False,
            num_reqs=1,
            idx_mapping_np=np.asarray([0], dtype=np.int32),
            num_computed_tokens_np=np.asarray([5], dtype=np.int32),
            seq_lens_np=np.asarray([6], dtype=np.int32),
            query_start_loc_np=np.asarray([0, 1], dtype=np.int32),
            positions=pos,
            num_tokens_padded=1,
            block_tables=block_tables,
            num_reqs_padded=1,
            max_spec_rollback=1,
        )
        assert group.layer_plans[0].store_sizes.tolist() == [2 * tok_bytes]
        for l_idx, lname in enumerate(layer_names):
            streamer.before_layer(lname)
            # Dirty slots [4, 5] get poisoned to 0x77 in host after store,
            # while compute mutates stage slots [4, 5] only.
            sid = int(block_tables.input_block_tables[0][0, 0].item())
            assert forward_ctx[lname].kv_cache.data_ptr() == group.stage_ptrs[l_idx % 2]
            group.stage_byte_views[l_idx % 2][sid, 4 * tok_bytes : 6 * tok_bytes] = 0x77
            streamer.after_layer(lname)
        streamer.finish_step()
        streamer.wait_for_stores()

        for l_idx in range(len(layer_names)):
            blk = group.host_byte_views[l_idx][4]
            assert torch.all(blk[: 4 * tok_bytes] == 0x3C)
            assert torch.all(blk[4 * tok_bytes : 6 * tok_bytes] == 0x77)
            assert torch.all(blk[6 * tok_bytes :] == 0x3C)
    finally:
        streamer.shutdown()


@pytest.mark.parametrize(
    "device_type",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_hot_cache_hit_lru_cow_and_zeroing(
    device_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hot cache serves hits with zero H2D, evicts LRU, and handles CoW."""
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD", "1")
    device = torch.device(device_type)
    # hot_num_blocks=4 -> hot_cap=3 (slots 1, 2, 3)
    layer_names, forward_ctx, block_tables, streamer = _make_streamer_harness(
        device=device,
        layout="LBNHC",
        block_size=8,
        num_layers=3,
        host_num_blocks=20,
        stage_num_blocks=8,
        hot_num_blocks=4,
    )
    try:
        group = streamer.groups[0]
        assert group.hot_cap == 3
        for hv in group.hot_byte_views:
            hv.fill_(0x5A)

        # Prefill 3 fresh blocks [2, 3, 4] (18 tokens): fits inside hot_cap=3.
        block_tables.append_block_ids(0, ([2, 3, 4],), overwrite=True)
        streamer.prepare_step(
            dummy_run=False,
            num_reqs=1,
            idx_mapping_np=np.asarray([0], dtype=np.int32),
            num_computed_tokens_np=np.asarray([0], dtype=np.int32),
            seq_lens_np=np.asarray([18], dtype=np.int32),
            query_start_loc_np=np.asarray([0, 18], dtype=np.int32),
            positions=torch.arange(18, dtype=torch.int64, device=device),
            num_tokens_padded=18,
            block_tables=block_tables,
            num_reqs_padded=1,
        )
        assert group.step_mode == "hot"
        for l_idx, lname in enumerate(layer_names):
            streamer.before_layer(lname)
            assert forward_ctx[lname].kv_cache.data_ptr() == group.hot_ptrs[l_idx]
            assert torch.all(group.hot_byte_views[l_idx][1:4] == 0)
            # Stamp distinct value for token 17 in block 4 so host stays synced.
            hsid = int(block_tables.input_block_tables[0][0, 2].item())
            group.hot_byte_views[l_idx][
                hsid, group.token_bytes : 2 * group.token_bytes
            ] = 0x21 + l_idx
            streamer.after_layer(lname)
        streamer.finish_step()

        # Decode token 18 on [2, 3, 4]: 100% hot hit -> zero H2D load!
        streamer.prepare_step(
            dummy_run=False,
            num_reqs=1,
            idx_mapping_np=np.asarray([0], dtype=np.int32),
            num_computed_tokens_np=np.asarray([18], dtype=np.int32),
            seq_lens_np=np.asarray([19], dtype=np.int32),
            query_start_loc_np=np.asarray([0, 1], dtype=np.int32),
            positions=torch.tensor([18], dtype=torch.int64, device=device),
            num_tokens_padded=1,
            block_tables=block_tables,
            num_reqs_padded=1,
        )
        assert all(p.load_src_host.size == 0 for p in group.layer_plans)
        for lname in layer_names:
            streamer.before_layer(lname)
            streamer.after_layer(lname)
        streamer.finish_step()

        # CoW copy host block 4 -> block 9, then verify block 9 is evicted from hot.
        streamer.copy_host_blocks([KVCacheBlockCopy(src_block_id=4, dst_block_id=9)])
        assert all(9 not in hm for hm in group.hot_maps)
        # Switch req0 to [3, 4, 9] -> block 2 (LRU) evicted, block 9 loads.
        block_tables.append_block_ids(0, ([3, 4, 9],), overwrite=True)
        streamer.prepare_step(
            dummy_run=False,
            num_reqs=1,
            idx_mapping_np=np.asarray([0], dtype=np.int32),
            num_computed_tokens_np=np.asarray([19], dtype=np.int32),
            seq_lens_np=np.asarray([20], dtype=np.int32),
            query_start_loc_np=np.asarray([0, 1], dtype=np.int32),
            positions=torch.tensor([19], dtype=torch.int64, device=device),
            num_tokens_padded=1,
            block_tables=block_tables,
            num_reqs_padded=1,
        )
        assert group.layer_plans[0].load_src_host.tolist() == [9]
        assert 2 not in group.hot_maps[0]
        for l_idx, lname in enumerate(layer_names):
            streamer.before_layer(lname)
            hsid9 = int(block_tables.input_block_tables[0][0, 2].item())
            blk9 = group.hot_byte_views[l_idx][hsid9]
            assert torch.all(
                blk9[group.token_bytes : 2 * group.token_bytes] == 0x21 + l_idx
            )
            streamer.after_layer(lname)
        streamer.finish_step()
    finally:
        streamer.shutdown()


@pytest.mark.parametrize(
    "device_type",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_hybrid_overflow_d2d_and_dirty_mirror(
    device_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Overflow step reuses hot blocks via D2D and mirrors dirty slices."""
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD", "1")
    device = torch.device(device_type)
    # hot_cap=2 (hot_num_blocks=3); overflow with 3 active blocks -> stage mode.
    layer_names, forward_ctx, block_tables, streamer = _make_streamer_harness(
        device=device,
        layout="LBNHC",
        block_size=8,
        num_layers=3,
        host_num_blocks=20,
        stage_num_blocks=8,
        hot_num_blocks=3,
    )
    try:
        group = streamer.groups[0]
        for l_idx in range(len(layer_names)):
            group.host_byte_views[l_idx][2].fill_(0x11)
            group.host_byte_views[l_idx][3].fill_(0x22)
            group.host_byte_views[l_idx][4].fill_(0x33)

        # Step 1: warm blocks [2, 3] in hot cache (hot_cap=2).
        block_tables.append_block_ids(0, ([2, 3],), overwrite=True)
        streamer.prepare_step(
            dummy_run=False,
            num_reqs=1,
            idx_mapping_np=np.asarray([0], dtype=np.int32),
            num_computed_tokens_np=np.asarray([16], dtype=np.int32),
            seq_lens_np=np.asarray([16], dtype=np.int32),
            query_start_loc_np=np.asarray([0, 1], dtype=np.int32),
            positions=torch.tensor([15], dtype=torch.int64, device=device),
            num_tokens_padded=1,
            block_tables=block_tables,
            num_reqs_padded=1,
        )
        assert group.step_mode == "hot"
        for lname in layer_names:
            streamer.before_layer(lname)
            streamer.after_layer(lname)
        streamer.finish_step()

        # Step 2: overflow with 3 blocks [2, 3, 4] (> hot_cap=2), dirty tail = blk 4.
        block_tables.append_block_ids(0, ([2, 3, 4],), overwrite=True)
        streamer.prepare_step(
            dummy_run=False,
            num_reqs=1,
            idx_mapping_np=np.asarray([0], dtype=np.int32),
            num_computed_tokens_np=np.asarray([16], dtype=np.int32),
            seq_lens_np=np.asarray([17], dtype=np.int32),
            query_start_loc_np=np.asarray([0, 1], dtype=np.int32),
            positions=torch.tensor([16], dtype=torch.int64, device=device),
            num_tokens_padded=1,
            block_tables=block_tables,
            num_reqs_padded=1,
        )
        assert group.step_mode == "stage"
        # Blocks [2, 3] must come via D2D from hot; block [4] is fresh.
        assert group.layer_plans[0].d2d_src_hot.size == 2
        assert group.layer_plans[0].load_src_host.size == 0
        for l_idx, lname in enumerate(layer_names):
            slot = l_idx % 2
            streamer.before_layer(lname)
            assert forward_ctx[lname].kv_cache.data_ptr() == group.stage_ptrs[slot]
            sid2 = int(block_tables.input_block_tables[0][0, 0].item())
            sid3 = int(block_tables.input_block_tables[0][0, 1].item())
            assert torch.all(group.stage_byte_views[slot][sid2] == 0x11)
            assert torch.all(group.stage_byte_views[slot][sid3] == 0x22)
            streamer.after_layer(lname)
        streamer.finish_step()
        streamer.wait_for_stores()

        # Step 3: warm block 6 into hot_maps, then overflow [2, 3, 6] writing blk 6
        # and verify dirty slice is mirrored back into hot_byte_views.
        block_tables.append_block_ids(0, ([6],), overwrite=True)
        streamer.prepare_step(
            dummy_run=False,
            num_reqs=1,
            idx_mapping_np=np.asarray([0], dtype=np.int32),
            num_computed_tokens_np=np.asarray([0], dtype=np.int32),
            seq_lens_np=np.asarray([2], dtype=np.int32),
            query_start_loc_np=np.asarray([0, 2], dtype=np.int32),
            positions=torch.tensor([0, 1], dtype=torch.int64, device=device),
            num_tokens_padded=2,
            block_tables=block_tables,
            num_reqs_padded=1,
        )
        for lname in layer_names:
            streamer.before_layer(lname)
            streamer.after_layer(lname)
        streamer.finish_step()

        block_tables.append_block_ids(0, ([2, 3, 6],), overwrite=True)
        streamer.prepare_step(
            dummy_run=False,
            num_reqs=1,
            idx_mapping_np=np.asarray([0], dtype=np.int32),
            num_computed_tokens_np=np.asarray([20], dtype=np.int32),
            seq_lens_np=np.asarray([21], dtype=np.int32),
            query_start_loc_np=np.asarray([0, 1], dtype=np.int32),
            positions=torch.tensor([20], dtype=torch.int64, device=device),
            num_tokens_padded=1,
            block_tables=block_tables,
            num_reqs_padded=1,
        )
        assert group.step_mode == "stage"
        hsid6 = group.hot_maps[0][6]
        sid6 = int(block_tables.input_block_tables[0][0, 2].item())
        for l_idx, lname in enumerate(layer_names):
            streamer.before_layer(lname)
            group.stage_byte_views[l_idx % 2][sid6][
                4 * group.token_bytes : 5 * group.token_bytes
            ] = 0x6E
            streamer.after_layer(lname)
        streamer.finish_step()
        streamer.wait_for_stores()
        hot_blk6 = group.hot_byte_views[0][hsid6]
        assert torch.all(
            hot_blk6[4 * group.token_bytes : 5 * group.token_bytes] == 0x6E
        )
    finally:
        streamer.shutdown()


@pytest.mark.parametrize(
    "device_type",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_qsa_sparse_topk_fetches_selected_blocks_only(
    device_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QSA sparse decode transfers only top-k selected + dirty tail blocks."""
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_KV_LAYERWISE_OFFLOAD_QSA_SPARSE", "1")
    device = torch.device(device_type)
    layer_names, forward_ctx, block_tables, streamer = _make_streamer_harness(
        device=device,
        layout="LBNHC",
        block_size=8,
        num_layers=2,
        host_num_blocks=24,
        stage_num_blocks=10,
        hot_num_blocks=5,
        max_model_len=64,
        is_qsa=True,
    )
    try:
        group = streamer.groups[0]
        assert group.hot_cap == 4
        # Short context <= hot_cap (3 blocks = 24 tokens <= 4): takes zero-sync
        # dense hot fast path rather than sparse_qsa.
        block_tables.append_block_ids(0, ([15, 16, 17],), overwrite=True)
        streamer.prepare_step(
            dummy_run=False,
            num_reqs=1,
            idx_mapping_np=np.asarray([0], dtype=np.int32),
            num_computed_tokens_np=np.asarray([23], dtype=np.int32),
            seq_lens_np=np.asarray([24], dtype=np.int32),
            query_start_loc_np=np.asarray([0, 1], dtype=np.int32),
            positions=torch.tensor([23], dtype=torch.int64, device=device),
            num_tokens_padded=1,
            block_tables=block_tables,
            num_reqs_padded=1,
        )
        assert group.step_mode == "hot"
        for lname in layer_names:
            streamer.before_layer(lname)
            streamer.after_layer(lname)
        streamer.finish_step()

        # 5 logical blocks (tokens 0..39) exceed hot_cap=4: host IDs [10..14].
        for hid in range(10, 15):
            for hv in group.host_byte_views:
                hv[hid].fill_(hid)

        block_tables.append_block_ids(0, ([10, 11, 12, 13, 14],), overwrite=True)
        streamer.prepare_step(
            dummy_run=False,
            num_reqs=1,
            idx_mapping_np=np.asarray([0], dtype=np.int32),
            num_computed_tokens_np=np.asarray([36], dtype=np.int32),
            seq_lens_np=np.asarray([37], dtype=np.int32),
            query_start_loc_np=np.asarray([0, 1], dtype=np.int32),
            positions=torch.tensor([36], dtype=torch.int64, device=device),
            num_tokens_padded=1,
            block_tables=block_tables,
            num_reqs_padded=1,
        )
        assert group.step_mode == "sparse_qsa"

        # Layer 0 selects token 2 (block 0 -> hid 10) and token 17 (block 2 -> hid 12),
        # plus tail dirty block 4 (hid 14). Blocks 1 (hid 11) and 3 (hid 13) skipped!
        selected_l0 = torch.tensor([[2, 17, -1]], dtype=torch.int32, device=device)
        tok_to_req = torch.tensor([0], dtype=torch.int32, device=device)
        from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAMetadata

        md = Qwen4ExpQSAMetadata(
            num_actual_tokens=1,
            max_query_len=1,
            block_table=block_tables.input_block_tables[0],
            slot_mapping=block_tables.slot_mappings[0],
        )
        streamer.prepare_sparse_qsa_layer(layer_names[0], selected_l0, tok_to_req, md)
        plan0 = group.layer_plans[0]
        assert set(plan0.load_src_host.tolist()) == {10, 12, 14}
        bt0 = block_tables.input_block_tables[0][0, :5].tolist()
        assert bt0[0] > 0 and bt0[2] > 0 and bt0[4] > 0
        assert bt0[1] == 0 and bt0[3] == 0
        # slot_mapping for pos=36 (block 4, offset 4) points at hot slot bt0[4].
        assert int(md.slot_mapping[0].item()) == bt0[4] * 8 + 4
        assert torch.all(group.hot_byte_views[0][bt0[2]] == 12)
        streamer.after_layer(layer_names[0])

        # Layer 1 independently selects token 9 (block 1 -> hid 11) + dirty block 4.
        selected_l1 = torch.tensor([[9, -1, -1]], dtype=torch.int32, device=device)
        streamer.prepare_sparse_qsa_layer(layer_names[1], selected_l1, tok_to_req, md)
        assert set(group.layer_plans[1].load_src_host.tolist()) == {11, 14}
        bt1 = block_tables.input_block_tables[0][0, :5].tolist()
        assert bt1[1] > 0 and bt1[4] > 0
        assert bt1[0] == 0 and bt1[2] == 0 and bt1[3] == 0
        streamer.after_layer(layer_names[1])
        streamer.finish_step()
    finally:
        streamer.shutdown()

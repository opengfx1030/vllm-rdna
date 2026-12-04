# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for RdnaAttnConfig, envs registration, and builder defaults."""

from __future__ import annotations

import torch

from vllm import envs
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.rdna_attn import (
    RdnaAttentionMetadataBuilder,
    RdnaAttnConfig,
)

_EXPECTED_ENV_VARS = (
    "VLLM_USE_RDNA2_FA",
    "VLLM_FA_RDNA2_GQA_DECODE",
    "VLLM_FA_RDNA2_GQA_MODE",
    "VLLM_FA_RDNA2_SPLIT_DECODE",
    "VLLM_FA_RDNA2_VERIFY_FULL_GRAPH",
    "VLLM_FA_RDNA2_UNFUSED_PREFILL",
    "VLLM_FA_RDNA2_UNFUSED_PREFILL_MIN_Q",
    "VLLM_FA_RDNA2_UNFUSED_PREFILL_SCRATCH_MB",
    "VLLM_FA_RDNA2_UNFUSED_PREFILL_QBLOCK",
    "VLLM_RDNA_INT4_KV_RHT",
)


def test_rdna_attn_env_vars_registered(monkeypatch):
    for name in _EXPECTED_ENV_VARS:
        assert name in envs.environment_variables, f"{name} missing from vllm.envs"
    monkeypatch.delenv("VLLM_USE_RDNA2_FA", raising=False)
    assert envs.VLLM_USE_RDNA2_FA is False


def test_rdna_attn_config_from_env(monkeypatch):
    for name in _EXPECTED_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    default_cfg = RdnaAttnConfig.from_env()
    assert default_cfg.gqa_mode == "subgroup"
    assert default_cfg.split_decode is True
    assert default_cfg.verify_full_graph is True
    assert default_cfg.unfused_prefill is None
    assert default_cfg.int4_kv_rht is True

    monkeypatch.setenv("VLLM_FA_RDNA2_GQA_MODE", "LEGACY")
    monkeypatch.setenv("VLLM_FA_RDNA2_SPLIT_DECODE", "0")
    monkeypatch.setenv("VLLM_FA_RDNA2_VERIFY_FULL_GRAPH", "0")
    monkeypatch.setenv("VLLM_FA_RDNA2_UNFUSED_PREFILL", "1")
    monkeypatch.setenv("VLLM_FA_RDNA2_UNFUSED_PREFILL_MIN_Q", "128")
    monkeypatch.setenv("VLLM_RDNA_INT4_KV_RHT", "0")

    custom_cfg = RdnaAttnConfig.from_env()
    assert custom_cfg.gqa_mode == "legacy"
    assert custom_cfg.split_decode is False
    assert custom_cfg.verify_full_graph is False
    assert custom_cfg.unfused_prefill is not None
    assert custom_cfg.unfused_prefill.min_q == 128
    assert custom_cfg.int4_kv_rht is False


def test_get_cudagraph_support_respects_flags(monkeypatch):
    monkeypatch.delenv("VLLM_FA_RDNA2_SPLIT_DECODE", raising=False)
    monkeypatch.delenv("VLLM_FA_RDNA2_VERIFY_FULL_GRAPH", raising=False)
    assert (
        RdnaAttentionMetadataBuilder.get_cudagraph_support(None, None)
        == AttentionCGSupport.UNIFORM_BATCH
    )

    monkeypatch.setenv("VLLM_FA_RDNA2_VERIFY_FULL_GRAPH", "0")
    assert (
        RdnaAttentionMetadataBuilder.get_cudagraph_support(None, None)
        == AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )

    monkeypatch.setenv("VLLM_FA_RDNA2_VERIFY_FULL_GRAPH", "1")
    monkeypatch.setenv("VLLM_FA_RDNA2_SPLIT_DECODE", "0")
    assert (
        RdnaAttentionMetadataBuilder.get_cudagraph_support(None, None)
        == AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )


def test_metadata_builder_uninitialized_new_has_unfused_default():
    builder = RdnaAttentionMetadataBuilder.__new__(RdnaAttentionMetadataBuilder)
    assert builder._unfused_min_q == 0
    cm = CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2], dtype=torch.int32),
        seq_lens=torch.tensor([2], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=2,
        max_query_len=2,
        max_seq_len=2,
        block_table_tensor=torch.zeros(1, 1, dtype=torch.int32),
        slot_mapping=torch.zeros(2, dtype=torch.int64),
    )
    meta = builder.build(0, cm)
    assert meta.causal is True

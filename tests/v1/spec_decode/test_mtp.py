# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest import mock

import pytest
import torch
import torch.nn as nn
from transformers import AutoConfig, PreTrainedConfig

from vllm.config import (
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.load import LoadConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.model_loader import get_model
from vllm.models.deepseek_v4.common.spec_decode import needs_mtp_hidden_buffer
from vllm.platforms import current_platform

DEVICE_TYPE = current_platform.device_type


def test_glm_mtp_defers_lm_head(default_vllm_config):
    from vllm.model_executor.models import deepseek_mtp
    from vllm.models.glm5next.common import mtp

    config = mock.MagicMock(
        hidden_size=16,
        rms_norm_eps=1e-5,
        index_topk=8,
        index_kpool=4,
    )
    vllm_config = mock.MagicMock()
    vllm_config.speculative_config.draft_model_config.hf_text_config = config
    vllm_config.scheduler_config.max_num_batched_tokens = 4

    with (
        mock.patch.object(mtp, "Glm5NextDecoderLayer", return_value=nn.Identity()),
        mock.patch.object(deepseek_mtp, "ParallelLMHead") as parallel_lm_head,
        mock.patch.object(mtp.current_platform, "device_type", "cpu"),
    ):
        layer = mtp.Glm5NextMultiTokenPredictorLayer(vllm_config, "model.layers.1")

    parallel_lm_head.assert_not_called()
    assert layer.shared_head.head is None


def _tiny_glm_mtp_config(model: str) -> PreTrainedConfig:
    config = AutoConfig.from_pretrained(model)
    shrink = dict(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=2,
        vocab_size=512,
    )
    moe = dict(
        moe_intermediate_size=128,
        first_k_dense_replace=0,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
    )
    if model == "zai-org/GLM-OCR":
        config.text_config.update({**shrink, "num_key_value_heads": 1})
    elif model == "zai-org/GLM-4.5-Air":
        config.update({**shrink, **moe, "num_key_value_heads": 1, "head_dim": 128})
    else:
        config.update({**shrink, **moe, "num_key_value_heads": 2})
    return config


@pytest.mark.parametrize(
    "model", ["zai-org/GLM-4.5-Air", "zai-org/GLM-4.7-Flash", "zai-org/GLM-OCR"]
)
def test_glm_mtp_feeds_back_final_normed_hidden(
    dist_init, workspace_init, tmp_path, model
):
    """GLM MTP feeds the final-normed hidden into the next draft step (as
    DeepSeek and GLM-5 Next do) while keeping the logits input unchanged."""
    _tiny_glm_mtp_config(model).save_pretrained(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path), tokenizer_mode="skip", max_model_len=256, dtype="bfloat16"
    )
    speculative_config = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=1,
        target_model_config=model_config,
        target_parallel_config=ParallelConfig(),
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        speculative_config=speculative_config,
        load_config=LoadConfig(load_format="dummy"),
    )
    with set_current_vllm_config(vllm_config):
        drafter = get_model(
            vllm_config=vllm_config, model_config=speculative_config.draft_model_config
        )
    (layer,) = drafter.model.layers.values()
    block_outputs = []
    layer.mtp_block.register_forward_hook(
        lambda module, args, out: block_outputs.append(out[0] + out[1])
    )

    num_tokens = 6
    positions = torch.arange(1, num_tokens + 1, device=DEVICE_TYPE)
    if model_config.uses_mrope:
        positions = positions.expand(3, num_tokens).contiguous()
    with set_current_vllm_config(vllm_config), set_forward_context(None, vllm_config):
        out = drafter(
            input_ids=torch.randint(0, 512, (num_tokens,), device=DEVICE_TYPE),
            positions=positions,
            hidden_states=torch.randn(
                num_tokens, 256, device=DEVICE_TYPE, dtype=torch.bfloat16
            ),
        )
    # Proposers use a single returned tensor for both logits and feedback.
    logits_hidden, feedback_hidden = out if isinstance(out, tuple) else (out, out)

    (pre_norm,) = block_outputs
    final_normed = layer.shared_head.norm(pre_norm)
    torch.testing.assert_close(feedback_hidden, final_normed)
    # compute_logits used to apply shared_head to the pre-norm sum itself.
    torch.testing.assert_close(logits_hidden, final_normed)


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        (None, False),
        ("ngram", False),
        ("mtp", True),
        ("eagle3", True),
        ("draft_model", True),
        ("dspark", False),
    ],
)
def test_deepseek_v4_mtp_hidden_buffer_skips_dspark(method, expected):
    """Only drafters that read DeepSeek V4's pre-hc_head residual get the
    buffer; DSpark drafts from the target's aux hidden states."""
    spec_config = None
    if method is not None:
        spec_config = SpeculativeConfig.__new__(SpeculativeConfig)
        object.__setattr__(spec_config, "method", method)
    assert needs_mtp_hidden_buffer(spec_config) is expected


@pytest.mark.parametrize(
    ("num_reqs", "num_tokens", "cg_mode", "expect_pruned"),
    [
        (1, 5, "NONE", True),
        (2, 10, "NONE", True),
        (4, 16, "NONE", True),
        (8, 24, "NONE", True),
        (6, 18, "PIECEWISE", True),
        (4, 4, "NONE", False),
        (8, 8, "PIECEWISE", False),
    ],
)
def test_target_dependent_ar_prefill_prune_below_32_tokens(
    monkeypatch,
    default_vllm_config,
    num_reqs: int,
    num_tokens: int,
    cg_mode: str,
    expect_pruned: bool,
) -> None:
    """_MTP_PREFILL_PRUNE triggers whenever num_tokens > num_reqs, including
    FULL CUDA graph capture (which invokes _prefill with CUDAGraphMode.NONE)
    and small decode batches M <= 32."""
    from types import SimpleNamespace

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import (
        speculator as td_spec_mod,
    )

    monkeypatch.setattr(td_spec_mod, "_MTP_PREFILL_PRUNE", True)

    hidden_size = 8
    hc_hidden_size = 16
    pruned_calls: list[tuple[int, int]] = []
    unpruned_calls: list[int] = []

    class _StubDraftModel:
        def supports_prefill_prune(self) -> bool:
            return True

        def forward_prefill_pruned(
            self, *, input_ids, positions, hidden_states, keep_indices, inputs_embeds
        ):
            pruned_calls.append((int(input_ids.shape[0]), int(keep_indices.numel())))
            k = int(keep_indices.numel())
            return (
                torch.ones((k, hidden_size), dtype=torch.float16),
                torch.full((k, hc_hidden_size), 2.0, dtype=torch.float16),
            )

    class _StubSpec(td_spec_mod.TargetDependentARSpeculator):
        def load_draft_model(self):
            return None

    spec = _StubSpec.__new__(_StubSpec)
    spec.vllm_config = default_vllm_config
    spec.pcp_manager = None
    spec.supports_mm_inputs = False
    spec.inputs_embeds = None
    spec.model = _StubDraftModel()
    spec.last_token_indices = torch.arange(num_reqs, dtype=torch.int32)
    spec.idx_mapping = torch.arange(num_reqs, dtype=torch.int32)
    spec.input_buffers = SimpleNamespace(
        input_ids=torch.zeros(num_tokens, dtype=torch.int32),
        positions=torch.arange(num_tokens, dtype=torch.int64),
    )
    spec.hidden_states = torch.zeros((num_tokens, hc_hidden_size), dtype=torch.float16)
    spec.draft_tokens = torch.zeros((num_reqs, 4), dtype=torch.int32)
    spec.sample_src_positions = torch.zeros(num_reqs, dtype=torch.int64)
    spec.temperature = torch.zeros(num_reqs)
    spec.seeds = torch.zeros(num_reqs, dtype=torch.int64)
    spec.current_draft_step = torch.zeros(1, dtype=torch.int32)
    spec.draft_logits = None
    spec.sample_draft = lambda sample_h, *args: torch.full(
        (sample_h.shape[0],), 7, dtype=torch.int32
    )

    def _stub_run_model(n_tok, *args, **kwargs):
        unpruned_calls.append(int(n_tok))
        return (
            torch.ones((n_tok, hidden_size), dtype=torch.float16),
            torch.full((n_tok, hc_hidden_size), 2.0, dtype=torch.float16),
        )

    spec._run_model = _stub_run_model

    spec._prefill(
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        attn_metadata={"dummy": object()},
        slot_mappings=None,
        num_tokens_across_dp=None,
        cudagraph_runtime_mode=CUDAGraphMode[cg_mode],
    )

    if expect_pruned:
        assert pruned_calls == [(num_tokens, num_reqs)]
        assert unpruned_calls == []
    else:
        assert pruned_calls == []
        assert unpruned_calls == [num_tokens]
    assert torch.all(spec.draft_tokens[:, 0] == 7)


def test_draft_speculator_idx_mapping_is_int32_on_rdna2(
    monkeypatch, default_vllm_config
) -> None:
    """DraftModelSpeculator allocates persistent int32 idx_mapping on RDNA2 so
    fused multi-step decode graphs avoid per-step int64->int32 casts."""
    from types import SimpleNamespace

    from vllm.v1.worker.gpu.spec_decode import speculator as spec_mod

    monkeypatch.setattr(spec_mod, "on_rdna2_hip", lambda: True)
    monkeypatch.setattr(spec_mod, "_target_feeds_hc_residual", lambda _: False)

    class _StubDraftSpec(spec_mod.DraftModelSpeculator):
        def init_cudagraph_manager(self, cudagraph_mode):
            pass

        def capture(self):
            pass

        def propose(self, *args, **kwargs):
            return torch.empty(0)

        def load_draft_model(self):
            return None

    draft_cfg = SimpleNamespace(
        max_model_len=128,
        get_hidden_size=lambda: 64,
        get_vocab_size=lambda: 128,
        hf_config=SimpleNamespace(),
    )
    cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="mtp",
            num_speculative_tokens=4,
            draft_model_config=draft_cfg,
            draft_decode_context_parallel_size=None,
            use_local_argmax_reduction=True,
            enable_adaptive_verification=False,
            draft_sample_method="greedy",
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            data_parallel_rank=0,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=8,
            max_num_batched_tokens=64,
        ),
        model_config=SimpleNamespace(
            dtype=torch.float16,
            use_fp64_gumbel=False,
            max_model_len=128,
        ),
        watermark_config=None,
    )
    spec = _StubDraftSpec(cfg, torch.device("cpu"))
    assert spec.idx_mapping.dtype == torch.int32


def test_target_dependent_ar_aliases_mtp_hidden_buffer_zero_copy(
    monkeypatch,
) -> None:
    """load_model aliases target_model.get_mtp_target_hidden_states() so
    propose() skips the redundant [M, hc_count*H] copy."""
    from types import SimpleNamespace

    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import (
        speculator as td_spec_mod,
    )

    class _StubSpec(td_spec_mod.TargetDependentARSpeculator):
        def load_draft_model(self):
            return None

    spec = _StubSpec.__new__(_StubSpec)
    spec.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(use_ubatching=False)
    )
    spec.pcp_manager = None
    spec.supports_mm_inputs = False
    spec.hidden_states = torch.zeros((16, 32), dtype=torch.float16)

    target_buf = torch.arange(16 * 32, dtype=torch.float16).view(16, 32)
    target_model = SimpleNamespace(get_mtp_target_hidden_states=lambda: target_buf)

    monkeypatch.setattr(
        td_spec_mod.AutoRegressiveSpeculator, "load_model", lambda self, m: None
    )
    spec.load_model(target_model)
    assert spec.hidden_states is target_buf
    assert spec.hidden_states.data_ptr() == target_buf.data_ptr()
    # A slice of target_buf shares data_ptr and requires no copy.
    view = target_buf[:4]
    assert view.data_ptr() == spec.hidden_states.data_ptr()
    assert view.is_contiguous()


def test_qwen4_exp_mtp_uses_replicated_fc_projections() -> None:
    """Qwen4ExpMultiTokenPredictor uses ReplicatedLinear for fc_embedding and
    fc_hidden instead of ColumnParallelLinear(gather_output=True)."""
    import inspect

    from vllm.models.qwen4_exp.amd import mtp as amd_mtp

    src = inspect.getsource(amd_mtp.Qwen4ExpMultiTokenPredictor)
    assert "self.fc_embedding = ReplicatedLinear(" in src
    assert "self.fc_hidden = ReplicatedLinear(" in src
    assert "ColumnParallelLinear" not in src


def test_mtp_speculator_index_share_lifecycle(monkeypatch) -> None:
    """index_share_for_mtp_iteration compacts step-0 QSA top-k indices on
    on_prefill_end and toggles skip_topk around multi-step draft decode."""
    from types import SimpleNamespace

    from vllm.models.qwen4_exp.amd import mtp as amd_mtp
    from vllm.v1.worker.gpu.spec_decode.mtp import speculator as mtp_spec_mod

    indexer = SimpleNamespace(skip_topk=False)
    topk_buf = torch.full((12, 4), -1, dtype=torch.int32)
    topk_buf[3] = torch.tensor([10, 11, 12, -1], dtype=torch.int32)
    topk_buf[7] = torch.tensor([20, 21, -1, -1], dtype=torch.int32)
    attn = SimpleNamespace(indexer=indexer, topk_indices_buffer=topk_buf)

    predictor = amd_mtp.Qwen4ExpMultiTokenPredictor.__new__(
        amd_mtp.Qwen4ExpMultiTokenPredictor
    )
    predictor._iter_qsa_attentions = lambda: iter([attn])
    draft_model = SimpleNamespace(model=predictor)

    monkeypatch.setattr(
        mtp_spec_mod, "load_eagle_model", lambda target, cfg: draft_model
    )

    spec = mtp_spec_mod.MTPSpeculator.__new__(mtp_spec_mod.MTPSpeculator)
    spec.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(index_share_for_mtp_iteration=True)
            )
        ),
    )
    spec.num_speculative_steps = 4
    spec.last_token_indices = torch.tensor([3, 7, 0, 0], dtype=torch.int64)
    spec.model = spec.load_draft_model(nn.Identity(), set())
    assert spec.share_mtp_topk_indices is True

    indexer.skip_topk = True
    spec.on_prefill_begin(2)
    assert indexer.skip_topk is False

    spec.on_prefill_end(2)
    assert topk_buf[0].tolist() == [10, 11, 12, -1]
    assert topk_buf[1].tolist() == [20, 21, -1, -1]

    spec.on_multi_step_decode_begin(2)
    assert indexer.skip_topk is True

    spec.on_multi_step_decode_end(2)
    assert indexer.skip_topk is False

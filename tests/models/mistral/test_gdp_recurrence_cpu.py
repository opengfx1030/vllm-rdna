# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU golden for the Mistral-5 GDP (Gated DeltaProduct) recurrence.

The pinned step body, per (sequence, value head) on the state ``h`` ``[V, K]``,
is the one the kernels implement, in
``vllm/third_party/flash_linear_attention/ops/fused_recurrent.py:123-150`` and
``csrc/rocm/gdn_decode_rdna2.cu:118-166``:

    h <- exp(g) * h               # the decay, applied first
    r <- v - h @ k_hat            # residual against the post-decay state
    h <- h + outer(beta * r, k_hat)
    o <- h @ (scale * q_hat)      # readout with the post-update state

``q_hat`` and ``k_hat`` are the kernels' l2 norms, ``x / sqrt(sum(x^2) + 1e-6)``,
and ``scale = head_k_dim ** -0.5``. A GDP token is ``num_householder`` = 3 such
steps: step 0 carries the token's log decay (the native model's -inf decay
logit after softplus), the others g = 0; q reads the state only on the last
step, and the output is taken only from the last step.

Test A drives that step body over two arrangements of the same fixtures: a
direct per-token loop, and through the real ``_expand_householder_updates``
helper whose step-major stream is what ``gated_delta_net_prefill`` and
``gated_delta_net_decode`` feed the kernels (``nvidia/gdp.py``). Both
arrangements pass through the same step function, so ``torch.equal`` holds by
construction and the test checks the expansion and stream arrangement, never
the op formulation. Test B pins the fp32 adapted run against the fp64
reference on per-token outputs and per-Householder-step state checkpoints,
then checks the gating laws the kernels hard-code. Test C checks the Nano
config algebra through the real config objects.

All fixtures are seeded with ``torch.manual_seed(0)``, run on CPU with no
engine, and take a fixed 8-token sweep over 3 sequences with exactly one
non-zero initial state slot.
"""

from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F
from test_mistral5 import _mistral5_nano_params

from vllm.config import CacheConfig
from vllm.model_executor.layers.mamba.mamba_utils import (
    get_conv_state_layout,
    is_conv_state_dim_first,
)
from vllm.models.mistral.mistral5.nvidia.gdp import (
    MistralGDPAttention,
    _expand_householder_updates,
    _householder_step_offsets,
    compute_log_decay,
)
from vllm.models.mistral.mistral5.nvidia.gdp_decode_prep import MAX_NUM_LOGITS
from vllm.transformers_utils.configs.mistral import adapt_config_dict

NUM_HOUSEHOLDER = 3
GDN_L2NORM_EPS = 1e-6
# rtol = atol of the fp32-versus-fp64 comparison: about 14x the worst-case
# drift measured on this build (7.3e-7, the Nano per-step states), while a
# decay placed on the wrong Householder step moves the states by O(1).
GDP_FP32_TOL = 1e-5

# (value heads, key dim, value dim): a tiny debug geometry and the real Nano
# GDP geometry. H == HV on both, as in the model.
GDP_GOLDEN_SHAPES = {"tiny": (2, 8, 8), "nano": (24, 128, 64)}


class _GdpFixture(NamedTuple):
    """The inputs of one sweep, laid out as the adapters produce them: q `[T,
    HV, K]`, k `[T, HV, S, K]`, v `[T, HV, S, V]`, g `[T, HV]`, beta `[T, HV,
    S]`, initial_state `[N, HV, V, K]` and cu_seqlens `[N + 1]` int32."""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    g: torch.Tensor
    beta: torch.Tensor
    initial_state: torch.Tensor
    cu_seqlens: torch.Tensor
    scale: float


def _reference_fixture(heads: int, key_dim: int, value_dim: int) -> _GdpFixture:
    """An fp64 sweep: random queries, keys and values, update strengths in
    [0, 1), log decays in [-2, 0), and a non-zero state in pool slot 0."""
    torch.manual_seed(0)
    num_tokens, num_sequences = 8, 3
    initial_state = torch.zeros(
        num_sequences, heads, value_dim, key_dim, dtype=torch.float64
    )
    initial_state[0] = torch.randn(heads, value_dim, key_dim, dtype=torch.float64)
    return _GdpFixture(
        q=torch.randn(num_tokens, heads, key_dim, dtype=torch.float64),
        k=torch.randn(num_tokens, heads, NUM_HOUSEHOLDER, key_dim, dtype=torch.float64),
        v=torch.randn(
            num_tokens, heads, NUM_HOUSEHOLDER, value_dim, dtype=torch.float64
        ),
        g=-torch.rand(num_tokens, heads, dtype=torch.float64) * 2.0,
        beta=torch.rand(num_tokens, heads, NUM_HOUSEHOLDER, dtype=torch.float64),
        initial_state=initial_state,
        cu_seqlens=torch.tensor([0, 2, 5, 8], dtype=torch.int32),
        scale=key_dim**-0.5,
    )


def _fp32_fixture(heads: int, key_dim: int, value_dim: int) -> _GdpFixture:
    """An fp32 sweep whose gates use the model's formulations: beta is the
    sigmoid of fp16 logits widened to fp32, and the decay is `compute_log_decay`
    of fp32 logits, as the kernels receive them."""
    torch.manual_seed(0)
    num_tokens, num_sequences = 8, 3
    beta_logits = torch.randn(num_tokens, heads, NUM_HOUSEHOLDER, dtype=torch.float16)
    a_log = torch.randn(heads) * 0.5
    dt_bias = torch.randn(heads)
    initial_state = torch.zeros(
        num_sequences, heads, value_dim, key_dim, dtype=torch.float32
    )
    initial_state[0] = torch.randn(heads, value_dim, key_dim)
    return _GdpFixture(
        q=torch.randn(num_tokens, heads, key_dim),
        k=torch.randn(num_tokens, heads, NUM_HOUSEHOLDER, key_dim),
        v=torch.randn(num_tokens, heads, NUM_HOUSEHOLDER, value_dim),
        g=compute_log_decay(a_log, torch.randn(num_tokens, heads) * 2.0, dt_bias, None),
        beta=torch.sigmoid(beta_logits).float(),
        initial_state=initial_state,
        cu_seqlens=torch.tensor([0, 2, 5, 8], dtype=torch.int32),
        scale=key_dim**-0.5,
    )


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    """`use_qk_l2norm_in_kernel` semantics: x / sqrt(sum(x^2) + eps)."""
    return x / torch.sqrt(torch.sum(x * x) + GDN_L2NORM_EPS)


def _gated_delta_step(
    h: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One gated delta rule step on the `[V, K]` state `h` of one (sequence,
    value head), in `h`'s dtype and the kernels' op order: the l2 norms of q
    and k, the decay, the residual against the post-decay state scaled by
    beta, the rank-1 write, the readout with the scaled query."""
    q_hat = _l2norm(q) * scale
    k_hat = _l2norm(k)
    h = h * torch.exp(g)
    r = v - h @ k_hat
    h = h + torch.outer(beta * r, k_hat)
    o = h @ q_hat
    return h, o


def _gated_delta_token_loop(fixture: _GdpFixture) -> tuple[torch.Tensor, torch.Tensor]:
    """Arrangement (i): the reference recurrence, one token at a time. Returns
    the outputs `[T, HV, V]` taken from each token's last step, and the states
    after each of its Householder steps, `[T, S, HV, V, K]`."""
    q, k, v, g, beta, initial_state, cu_seqlens, scale = fixture
    num_tokens, hv_heads, _, key_dim = k.shape
    value_dim = v.shape[-1]
    outputs = torch.empty(num_tokens, hv_heads, value_dim, dtype=v.dtype)
    states = torch.empty(
        num_tokens,
        NUM_HOUSEHOLDER,
        hv_heads,
        value_dim,
        key_dim,
        dtype=initial_state.dtype,
    )
    state = initial_state.clone()
    zero_q = torch.zeros_like(q[0, 0])
    bounds = cu_seqlens.tolist()
    for sequence in range(len(bounds) - 1):
        for token in range(bounds[sequence], bounds[sequence + 1]):
            for step in range(NUM_HOUSEHOLDER):
                for head in range(hv_heads):
                    state[sequence, head], output = _gated_delta_step(
                        state[sequence, head],
                        zero_q if step + 1 < NUM_HOUSEHOLDER else q[token, head],
                        k[token, head, step],
                        v[token, head, step],
                        g[token, head] if step == 0 else g.new_zeros(()),
                        beta[token, head, step],
                        scale,
                    )
                    states[token, step, head] = state[sequence, head]
                    if step + 1 == NUM_HOUSEHOLDER:
                        outputs[token, head] = output
    return outputs, states


def _gated_delta_expanded_stream(
    fixture: _GdpFixture,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor]:
    """Arrangement (ii): upstream's real `_expand_householder_updates` over the
    fixture, then the same step body over the expanded stream row by row, as
    the vendored recurrent kernel walks it. Returns the per-step outputs `[1,
    T*S, HV, V]`, the states after every step viewed `[T, S, HV, V, K]`, the
    expansion's five tensors, and the step offsets."""
    q, k, v, g, beta, initial_state, cu_seqlens, scale = fixture
    expanded = _expand_householder_updates(q, k, v, g, beta)
    expanded_q, expanded_k, expanded_v, expanded_g, expanded_beta = expanded
    offsets = _householder_step_offsets(cu_seqlens, NUM_HOUSEHOLDER)
    num_tokens, hv_heads = g.shape
    value_dim = v.shape[-1]
    key_dim = k.shape[-1]
    outputs = torch.empty(
        1,
        num_tokens * NUM_HOUSEHOLDER,
        hv_heads,
        value_dim,
        dtype=expanded_q.dtype,
    )
    states = torch.empty(
        num_tokens * NUM_HOUSEHOLDER,
        hv_heads,
        value_dim,
        key_dim,
        dtype=initial_state.dtype,
    )
    state = initial_state.clone()
    bounds = offsets.tolist()
    for sequence in range(len(bounds) - 1):
        for index in range(bounds[sequence], bounds[sequence + 1]):
            for head in range(hv_heads):
                state[sequence, head], output = _gated_delta_step(
                    state[sequence, head],
                    expanded_q[0, index, head],
                    expanded_k[0, index, head],
                    expanded_v[0, index, head],
                    expanded_g[0, index, head],
                    expanded_beta[0, index, head],
                    scale,
                )
                states[index, head] = state[sequence, head]
                outputs[0, index, head] = output
    token_states = states.view(
        num_tokens, NUM_HOUSEHOLDER, hv_heads, value_dim, key_dim
    )
    return outputs, token_states, expanded, offsets


@pytest.mark.parametrize("case", ["tiny", "nano"])
def test_reference_arrangements_match_bitwise(case: str) -> None:
    """Test A: the per-token reference recurrence and the stream driven by the
    real Householder expansion produce bit-identical outputs and per-step
    states, so the expanded S=3 stream the kernels consume is the reference
    recurrence, step placement included."""
    heads, key_dim, value_dim = GDP_GOLDEN_SHAPES[case]
    fixture = _reference_fixture(heads, key_dim, value_dim)
    outputs, states = _gated_delta_token_loop(fixture)
    stream_outputs, stream_states, _, _ = _gated_delta_expanded_stream(fixture)
    # The stream's last-step rows are the tokens' outputs, exactly the
    # `[:, -1]` slices `gated_delta_net_prefill`/`decode` take.
    assert torch.equal(
        outputs, stream_outputs[0].unflatten(0, (-1, NUM_HOUSEHOLDER))[:, -1]
    )
    assert torch.equal(states, stream_states)
    # Steps 0 and 1 read a zero query, so their outputs are exactly zero.
    intermediate = stream_outputs[0].unflatten(0, (-1, NUM_HOUSEHOLDER))[:, :-1]
    assert bool((intermediate == 0).all())


@pytest.mark.parametrize("case", ["tiny", "nano"])
def test_householder_expansion_layout_contracts(case: str) -> None:
    """Test B, structural: the expansion's exact layout contracts. Only step 0
    carries the token's decay, only the last step reads the state with q, the
    heads-major projections unpack to step-major rows losslessly, and the
    varlen boundaries scale by the number of steps."""
    heads, key_dim, value_dim = GDP_GOLDEN_SHAPES[case]
    fixture = _reference_fixture(heads, key_dim, value_dim)
    q, k, v, g, beta, _, cu_seqlens, _ = fixture
    num_tokens = q.shape[0]
    expanded_q, expanded_k, expanded_v, expanded_g, expanded_beta = (
        _expand_householder_updates(q, k, v, g, beta)
    )
    assert expanded_q.shape == (1, num_tokens * NUM_HOUSEHOLDER, heads, key_dim)
    assert expanded_g.shape == (1, num_tokens * NUM_HOUSEHOLDER, heads)
    assert bool(
        (
            expanded_q[0].view(num_tokens, NUM_HOUSEHOLDER, heads, key_dim)[:, :-1] == 0
        ).all()
    )
    assert bool(
        (expanded_g[0].view(num_tokens, NUM_HOUSEHOLDER, heads)[:, 1:] == 0).all()
    )
    assert torch.equal(
        expanded_k[0].view(num_tokens, NUM_HOUSEHOLDER, heads, key_dim).transpose(1, 2),
        k,
    )
    assert torch.equal(
        expanded_v[0]
        .view(num_tokens, NUM_HOUSEHOLDER, heads, value_dim)
        .transpose(1, 2),
        v,
    )
    assert torch.equal(
        expanded_beta[0].view(num_tokens, NUM_HOUSEHOLDER, heads).transpose(1, 2),
        beta,
    )
    assert torch.equal(
        _householder_step_offsets(cu_seqlens, NUM_HOUSEHOLDER),
        cu_seqlens * NUM_HOUSEHOLDER,
    )


@pytest.mark.parametrize("case", ["tiny", "nano"])
def test_fp32_adapted_matches_fp64_reference(case: str) -> None:
    """Test B, numeric: the fp32 adapted stream, with beta from the kernels'
    fp16 sigmoid and the decay from `compute_log_decay`, tracks the fp64
    reference on the per-token outputs and on every per-Householder-step state
    checkpoint, at a tolerance a misplaced decay cannot hide behind."""
    heads, key_dim, value_dim = GDP_GOLDEN_SHAPES[case]
    fp32 = _fp32_fixture(heads, key_dim, value_dim)
    stream_outputs, stream_states, _, _ = _gated_delta_expanded_stream(fp32)
    fp64 = fp32._replace(
        q=fp32.q.double(),
        k=fp32.k.double(),
        v=fp32.v.double(),
        g=fp32.g.double(),
        beta=fp32.beta.double(),
        initial_state=fp32.initial_state.double(),
    )
    outputs64, states64 = _gated_delta_token_loop(fp64)
    final32 = stream_outputs[0].unflatten(0, (-1, NUM_HOUSEHOLDER))[:, -1]
    assert torch.allclose(
        final32.double(), outputs64, rtol=GDP_FP32_TOL, atol=GDP_FP32_TOL
    )
    assert torch.allclose(
        stream_states.double(), states64, rtol=GDP_FP32_TOL, atol=GDP_FP32_TOL
    )


def test_gating_laws() -> None:
    """Test B, laws: `compute_log_decay` implements the kernels' hard-coded
    formula exactly, the -1e4 zero-decay trick is exact in fp32, and the fp16
    beta sigmoid the kernels widen is the fp32 sigmoid rounded to fp16."""
    torch.manual_seed(0)
    a_log = torch.randn(24) * 0.5
    dt_bias = torch.randn(24)
    # Large magnitudes on both sides: the linear branch above softplus's
    # threshold and the zero-decay underflow.
    decay_logits = torch.cat(
        [
            torch.randn(4096, 24) * 30,
            torch.randn(64, 24) * 8 + 40.0,
            torch.full((64, 24), -1e4),
        ]
    )
    log_decay = compute_log_decay(a_log, decay_logits, dt_bias, None)
    assert torch.equal(
        log_decay, -torch.exp(a_log) * F.softplus(decay_logits + dt_bias)
    )
    # Softplus underflows to exactly 0.0 by about -104 in fp32, so the
    # (b)-option decode's steps >= 1, launched with a = -1e4, decay by
    # exp(-0.0) == 1 exactly, without any kernel change.
    assert F.softplus(torch.tensor(-1e4)).item() == 0.0
    g_zero = compute_log_decay(a_log, torch.full((24,), -1e4), dt_bias, None)
    assert torch.equal(g_zero, torch.zeros_like(g_zero))
    assert torch.equal(torch.exp(g_zero), torch.ones_like(g_zero))
    beta_logits = torch.randn(4096, 24, dtype=torch.float16)
    assert torch.equal(
        torch.sigmoid(beta_logits),
        torch.sigmoid(beta_logits.float()).to(torch.float16),
    )


def test_nano_config_state_algebra(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test C: the Nano fixture's GDP state algebra through the real config
    objects: the per-rank state shapes at TP 2 in the default SD layout and
    with the DS layout forced, the cache dtypes, and the fused decode prep's
    logit budget."""
    config = adapt_config_dict(_mistral5_nano_params(with_vision=False), defaults={})
    assert config.linear_attention_type == "gdp"
    assert config.linear_num_key_heads == 24
    assert config.linear_key_head_dim == 128
    assert config.linear_num_value_heads == 24
    assert config.linear_value_head_dim == 64
    assert config.linear_conv_kernel_dim == 4
    assert config.linear_num_householder == NUM_HOUSEHOLDER
    assert config.linear_decay_lower_bound is None

    # The cache is process-global and other tests may have left it dirty:
    # recompute the default from a clean environment first.
    monkeypatch.delenv("VLLM_SSM_CONV_STATE_LAYOUT", raising=False)
    get_conv_state_layout.cache_clear()
    conv_shape, recurrent_shape = MistralGDPAttention.state_shape(
        config, tp_size=2, num_spec=0
    )
    assert recurrent_shape == (12, 64, 128)
    # Default SD layout: [state_len, dim] per block, with state_len
    # conv_kernel_size - 1 = 3 at num_spec 0, and
    # key_dim + 3 * (key_dim + value_dim) = 16896, 8448 per rank.
    tp1 = MistralGDPAttention.state_shape(config, tp_size=1, num_spec=0)
    assert tp1 == ((3, 16896), (24, 64, 128))
    assert is_conv_state_dim_first() is False
    assert conv_shape == (3, 8448)

    # The convolution state rides the model dtype; the recurrent state is fp32.
    assert config.dtype == torch.bfloat16
    assert MistralGDPAttention.state_dtype(config.dtype, CacheConfig()) == (
        torch.bfloat16,
        torch.float32,
    )

    # get_conv_state_layout is lru_cached and reads the env per call: force DS
    # with the env knob AND clear the cache, or the next reads keep whatever
    # was cached first. monkeypatch restores the env; the cache is cleared
    # again so later tests see the layout their environment asks for.
    with monkeypatch.context() as monkey:
        monkey.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "DS")
        get_conv_state_layout.cache_clear()
        ds_conv_shape, _ = MistralGDPAttention.state_shape(
            config, tp_size=2, num_spec=0
        )
        assert ds_conv_shape == (8448, 3)
    get_conv_state_layout.cache_clear()

    assert MAX_NUM_LOGITS == 128
    local_v_heads = config.linear_num_value_heads // 2
    assert local_v_heads * (1 + NUM_HOUSEHOLDER) == 48
    assert local_v_heads * (1 + NUM_HOUSEHOLDER) <= MAX_NUM_LOGITS

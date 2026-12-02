# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode-stall bound (SchedulerConfig.decode_stall_budget_ms)."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.core.sched.mixed_step import MixedStepController
from vllm.v1.outputs import ModelRunnerOutput


def _output(req_ids, sampled):
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _trained(
    budget_s=0.25, share=0.2, a=0.070, b=0.000423, max_tokens=2048, max_overhead=0.0
):
    c = MixedStepController(budget_s, share, max_tokens, max_overhead=max_overhead)
    for p in (128, 512, 1024, 2048):
        for _ in range(4):
            c.observe(p, 6, a + b * p)
    c._debt_s = 0.0
    return c


def test_cap_fits_budget():
    c = _trained()
    cap = c.prefill_cap()
    # (0.25 - 0.07) / 0.000423 = 425 -> 384 at 64-token granularity
    assert cap == 384
    assert 0.070 + 0.000423 * cap <= 0.25


def test_cap_tiles_recurrent_block():
    c = _trained(budget_s=0.29)
    # Raw cap 520: 1024 splits into two 512-token chunks, no short remainder.
    assert c.prefill_cap(block_size=1024) == 512
    c = _trained(budget_s=0.25)
    # Raw cap 425: three chunks per block -> 384 (384 + 384 + 256).
    assert c.prefill_cap(block_size=1024) == 384


def test_slow_model_gets_small_cap():
    # 27B-like: ~1 ms per prompt token.
    c = _trained(a=0.040, b=0.001)
    assert c.prefill_cap() == 192


def test_untrained_cap_is_conservative():
    c = MixedStepController(0.25, 0.2, 2048, initial_cap=256)
    assert c.prefill_cap() == 256


def test_efficiency_floor():
    # Large fixed step cost: the 250 ms budget alone would give 384 tokens;
    # the floor keeps the per-step cost within 25 % of the per-token work.
    c = _trained(max_overhead=0.25)
    # floor 0.070 / (0.25 * 0.000423) = 662 -> 704 (rounded up), and a whole
    # 1024-token recurrent block when chunks must tile it.
    assert c.prefill_cap() == 704
    assert c.prefill_cap(block_size=1024) == 1024
    # Small fixed cost (27B-like): the budget decides.
    c = _trained(a=0.040, b=0.001, max_overhead=0.25)
    assert c.prefill_cap() == 192


def test_decode_share_debt():
    c = _trained(share=0.2)
    assert not c.defer_prefill()
    c.observe(384, 6, 0.24)  # owes 0.25 * 0.24 = 60 ms of decode
    steps = 0
    while c.defer_prefill():
        c.observe(0, 6, 0.034)
        steps += 1
    assert steps == 2
    # Prefill-only steps (no decoders) owe nothing.
    c.observe(2048, 0, 0.94)
    assert not c.defer_prefill()


def test_single_bucket_can_shrink_below_initial_cap():
    # Flash-Next at the 512 initial cap: ~325 ms mixed steps vs a 250 ms
    # budget. The cap must shrink so a second bucket (and a fit) can exist.
    c = MixedStepController(0.25, 0.0, 2048, initial_cap=512)
    for _ in range(4):
        c.observe(512, 6, 0.325)
    assert c.prefill_cap() < 512
    assert c.prefill_cap(block_size=1024) <= 384


def test_prefill_only_steps_do_not_fit():
    # Flash-Next: prompt-logprob / deep-context prefill-only steps are slow
    # for their token count; fitting them pinned the cap at the full budget.
    c = _trained()
    cap = c.prefill_cap()
    for _ in range(8):
        c.observe(256, 0, 0.80)
        c.observe(2048, 0, 0.90)
    assert c.prefill_cap() == cap


def test_fit_all_steps_uses_prefill_only_steps():
    c = MixedStepController(0.25, 0.0, 2048, fit_all_steps=True)
    for p in (512, 1024):
        for _ in range(4):
            c.observe(p, 0, 0.05 + 0.0002 * p)
    assert c._fit() is not None


def test_fit_mode_default_dense_vs_moe(monkeypatch):
    monkeypatch.delenv("VLLM_DECODE_STALL_FIT_ALL", raising=False)
    assert MixedStepController.fit_all_steps_default(is_moe=False)
    assert not MixedStepController.fit_all_steps_default(is_moe=True)
    monkeypatch.setenv("VLLM_DECODE_STALL_FIT_ALL", "0")
    assert not MixedStepController.fit_all_steps_default(is_moe=False)
    monkeypatch.setenv("VLLM_DECODE_STALL_FIT_ALL", "1")
    assert MixedStepController.fit_all_steps_default(is_moe=True)


def test_outlier_step_is_ignored():
    c = _trained()
    cap = c.prefill_cap()
    c.observe(512, 6, 25.0)  # One cold sample against four warm observations.
    c.observe(512, 6, 40.0)  # above the 30 s sanity bound: dropped
    assert abs(c.prefill_cap() - cap) <= 64


def test_controller_recovers_after_cold_fit_selects_smallest_chunk():
    c = MixedStepController(
        0.45, 0.0, 2048, granularity=64, initial_cap=512, max_overhead=1.0
    )
    c.observe(512, 8, 2.6)
    c.observe(128, 8, 0.14)
    assert c.prefill_cap(block_size=512) == 64

    for _ in range(96):
        cap = c.prefill_cap(block_size=512)
        c.observe(cap, 8, 0.11 + 0.00015 * cap)

    cap = c.prefill_cap(block_size=512)
    assert cap >= 512
    assert 0.11 + 0.00015 * cap <= 0.45
    assert not c.defer_prefill()


def test_controller_refits_cost_with_nonnegative_intercept():
    c = MixedStepController(0.45, 0.0, 1024, granularity=64, max_overhead=0.0)
    for tokens, duration in ((128, 0.1), (256, 1.0)):
        for _ in range(4):
            c.observe(tokens, 8, duration)

    # Constrained least squares: refit the slope through the origin, rather
    # than keeping a slope fitted against an impossible negative fixed cost.
    slope = (128 * 0.1 + 256 * 1.0) / (128**2 + 256**2)
    cap = c.prefill_cap()
    assert slope * cap <= 0.45
    assert slope * (cap + 64) > 0.45


def test_controller_tracks_sustained_cost_change():
    c = _trained(budget_s=0.25, share=0.0, max_overhead=0.0)
    for _ in range(96):
        cap = c.prefill_cap()
        c.observe(cap, 8, 0.03 + 0.0001 * cap)

    cap = c.prefill_cap()
    assert cap >= 1024
    assert 0.03 + 0.0001 * cap <= 0.25


@pytest.fixture(autouse=True)
def _long_model_len(monkeypatch):
    # opt-125m derives max_model_len=2048; these tests need long prompts.
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")


def _scheduler_with_bound(max_num_batched_tokens=2048):
    scheduler = create_scheduler(
        max_num_seqs=8,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=32768,
        enable_chunked_prefill=True,
    )
    scheduler._mixed_step = _trained(max_tokens=max_num_batched_tokens)
    return scheduler


def test_prefill_chunk_bounded_while_decoding():
    scheduler = _scheduler_with_bound()
    decs = create_requests(
        num_requests=2, num_tokens=8, req_ids=["dec0", "dec1"], max_tokens=64
    )
    for r in decs:
        scheduler.add_request(r)
    out = scheduler.schedule()
    scheduler.update_from_output(out, _output(["dec0", "dec1"], [[0], [0]]))

    (long_req,) = create_requests(
        num_requests=1, num_tokens=8000, req_ids=["long"], max_tokens=4
    )
    scheduler.add_request(long_req)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens["dec0"] == 1
    assert out.num_scheduled_tokens["dec1"] == 1
    # Bounded to the controller's cap, not the 2048-token budget.
    assert out.num_scheduled_tokens["long"] == 384


def test_prefill_deferred_while_decode_share_owed():
    scheduler = _scheduler_with_bound()
    (dec,) = create_requests(num_requests=1, num_tokens=8, req_ids=["dec0"])
    scheduler.add_request(dec)
    out = scheduler.schedule()
    scheduler.update_from_output(out, _output(["dec0"], [[0]]))
    (long_req,) = create_requests(num_requests=1, num_tokens=8000, req_ids=["long"])
    scheduler.add_request(long_req)
    scheduler._mixed_step._debt_s = 1.0  # decode time owed
    out = scheduler.schedule()
    assert "long" not in out.num_scheduled_tokens
    assert out.num_scheduled_tokens["dec0"] == 1


def test_lone_prefill_keeps_full_budget():
    scheduler = _scheduler_with_bound()
    (long_req,) = create_requests(num_requests=1, num_tokens=8000, req_ids=["long"])
    scheduler.add_request(long_req)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens["long"] == 2048


def test_arrivals_admitted_next_to_running_prefill():
    scheduler = _scheduler_with_bound()
    (long_req,) = create_requests(num_requests=1, num_tokens=16000, req_ids=["long"])
    scheduler.add_request(long_req)
    out = scheduler.schedule()
    assert scheduler.should_drain_before_next_schedule(out)
    scheduler.update_from_output(out, _output(["long"], [[]]))
    arrivals = create_requests(
        num_requests=3, num_tokens=128, req_ids=["a0", "a1", "a2"]
    )
    for r in arrivals:
        scheduler.add_request(r)
    out = scheduler.schedule()
    # Short arrivals are all admitted immediately in a compact step: the long
    # running prefill yields so newcomers don't ride a 2048-token eager step.
    for rid in ("a0", "a1", "a2"):
        assert out.num_scheduled_tokens[rid] == 128
    assert out.num_scheduled_tokens.get("long", 0) == 0


def test_long_arrivals_keep_full_budget_next_to_running_prefill():
    scheduler = _scheduler_with_bound()
    (long0,) = create_requests(num_requests=1, num_tokens=16000, req_ids=["long0"])
    scheduler.add_request(long0)
    out = scheduler.schedule()
    scheduler.update_from_output(out, _output(["long0"], [[]]))
    (long1,) = create_requests(num_requests=1, num_tokens=4096, req_ids=["long1"])
    scheduler.add_request(long1)
    out = scheduler.schedule()
    # Long-prompt arrivals share the full 2048-token budget via _waiting_reserve.
    assert out.num_scheduled_tokens["long0"] == 1024
    assert out.num_scheduled_tokens["long1"] == 1024


def test_should_drain_before_next_schedule_prefill_only():
    scheduler = _scheduler_with_bound()
    (dec,) = create_requests(num_requests=1, num_tokens=8, req_ids=["dec0"])
    scheduler.add_request(dec)
    out_init = scheduler.schedule()
    # Small 8-token prefill (<= initial_cap) does not drain.
    assert not scheduler.should_drain_before_next_schedule(out_init)
    scheduler.update_from_output(out_init, _output(["dec0"], [[0]]))

    # Pure decode keeps full async pipelining.
    out_dec = scheduler.schedule()
    assert not scheduler.should_drain_before_next_schedule(out_dec)
    scheduler.update_from_output(out_dec, _output(["dec0"], [[1]]))

    # Mixed step (with decoders) keeps full async pipelining.
    (long_req,) = create_requests(num_requests=1, num_tokens=8000, req_ids=["long"])
    scheduler.add_request(long_req)
    out_mix = scheduler.schedule()
    assert out_mix.num_scheduled_tokens["long"] == 384
    assert not scheduler.should_drain_before_next_schedule(out_mix)


def test_off_by_default_in_config():
    # Off upstream; only the ROCm platform turns it on, and only on RDNA.
    from vllm.config import SchedulerConfig

    cfg = SchedulerConfig.default_factory()
    assert cfg.decode_stall_budget_ms is None
    assert cfg.decode_stall_max_overhead is None
    assert cfg.decode_stall_fit_all is None


def test_default_max_overhead_honors_budget_on_fast_moe(monkeypatch):
    monkeypatch.delenv("VLLM_DECODE_STALL_MAX_OVERHEAD", raising=False)
    # Fast MoE slope (Batches A-H): ~0.22 ms/tok with ~70 ms fixed cost.
    # Default max_overhead=0.0 must honor the 200 ms budget instead of pinning
    # back to a full 1024-token block.
    c = MixedStepController(0.20, 0.0, 2048)
    for p in (256, 512, 1024):
        for _ in range(4):
            c.observe(p, 6, 0.070 + 0.00022 * p)
    cap = c.prefill_cap(block_size=1024)
    assert cap == 512
    assert 0.070 + 0.00022 * cap <= 0.20

    # Explicit efficiency floor still overrides when requested.
    c_floor = MixedStepController(0.20, 0.0, 2048, max_overhead=0.25)
    for p in (256, 512, 1024):
        for _ in range(4):
            c_floor.observe(p, 6, 0.070 + 0.00022 * p)
    assert c_floor.prefill_cap(block_size=1024) == 1024


def test_initial_cap_256_escapes_single_bucket_dead_zone():
    # With block_size=1024, _tile(cap, 1024, up=False) maps [256..341] -> 256.
    # Observing 165 ms at 256 against a 200 ms budget must probe upward so a
    # 2-point fit (a, slope) can form and discover 384 tokens.
    c = MixedStepController(0.20, 0.0, 2048, initial_cap=256, max_overhead=0.0)
    assert c.prefill_cap(block_size=1024) == 256
    c.observe(256, 6, 0.165)
    probe = c.prefill_cap(block_size=1024)
    assert probe == 384
    c.observe(probe, 6, 0.188)
    assert c._fit() is not None
    assert c.prefill_cap(block_size=1024) == 384


def test_async_inflight_prevents_back_to_back_mixed_steps():
    # Simulate batch_queue_size=2 pipelining: S(k+1) is scheduled before S(k)
    # finishes and reports its elapsed duration.
    c = _trained(budget_s=0.20, share=0.33, a=0.070, b=0.00022, max_overhead=0.0)
    c._decode_s = 0.050
    scheduled: list[tuple[int, float]] = []
    inflight: list[tuple[int, float, float]] = []

    for _ in range(12):
        if c.defer_prefill():
            prefill = 0
            actual = 0.050
        else:
            prefill = c.prefill_cap(block_size=1024)
            actual = 0.070 + 0.00022 * prefill
        delta = c.on_schedule(prefill, 6)
        scheduled.append((prefill, delta))
        inflight.append((prefill, actual, delta))
        if len(inflight) == 2:
            done_p, done_t, done_d = inflight.pop(0)
            c.observe(done_p, 6, done_t, done_d)

    while inflight:
        done_p, done_t, done_d = inflight.pop(0)
        c.observe(done_p, 6, done_t, done_d)

    # No two consecutive steps may both carry prefill while decode share is owed.
    for (p0, _), (p1, _) in zip(scheduled, scheduled[1:]):
        assert not (p0 > 0 and p1 > 0), f"back-to-back mixed steps: {scheduled}"
    assert abs(c._inflight_debt_s) < 1e-9


def test_async_scheduler_pipeline_interleaves_mixed_and_decode():
    scheduler = create_scheduler(
        max_num_seqs=8,
        max_num_batched_tokens=2048,
        max_model_len=32768,
        enable_chunked_prefill=True,
        async_scheduling=True,
    )
    scheduler._mixed_step = _trained(
        budget_s=0.25, share=0.25, a=0.070, b=0.000423, max_overhead=0.0
    )
    scheduler._mixed_step._decode_s = 0.035

    (dec,) = create_requests(
        num_requests=1, num_tokens=8, req_ids=["dec0"], max_tokens=64
    )
    scheduler.add_request(dec)
    out0 = scheduler.schedule()
    scheduler.record_step_time(out0, 0.035)
    scheduler.update_from_output(out0, _output(["dec0"], [[0]]))

    (long_req,) = create_requests(
        num_requests=1, num_tokens=8000, req_ids=["long"], max_tokens=4
    )
    scheduler.add_request(long_req)

    # Step 1 schedules mixed (in-flight, record_step_time not yet called).
    out1 = scheduler.schedule()
    assert out1.num_scheduled_tokens["long"] == 384
    # Step 2 is scheduled immediately while Step 1 is still in flight; it must
    # see provisional debt and defer prefill rather than stacking a 2nd mixed.
    out2 = scheduler.schedule()
    assert "long" not in out2.num_scheduled_tokens
    assert "dec0" in out2.num_scheduled_tokens

    # Completing Step 1 reconciles actual vs provisional debt cleanly.
    scheduler.record_step_time(out1, 0.24)
    scheduler.record_step_time(out2, 0.035)
    assert scheduler._mixed_step._inflight_debt_s == 0.0


def test_overlapping_waiting_prefills_keep_decode_share():
    # A 2nd waiting prompt must not set prefill_capacity_bound and disable
    # MixedStepController.defer_prefill().
    scheduler = _scheduler_with_bound()
    scheduler._mixed_step = _trained(
        budget_s=0.25, share=0.25, a=0.070, b=0.000423, max_overhead=0.0
    )
    scheduler._mixed_step._decode_s = 0.035

    (dec,) = create_requests(
        num_requests=1, num_tokens=8, req_ids=["dec0"], max_tokens=64
    )
    scheduler.add_request(dec)
    out = scheduler.schedule()
    scheduler.record_step_time(out, 0.035)
    scheduler.update_from_output(out, _output(["dec0"], [[0]]))

    long1, long2 = create_requests(
        num_requests=2, num_tokens=8000, req_ids=["long1", "long2"], max_tokens=4
    )
    scheduler.add_request(long1)
    scheduler.add_request(long2)

    # Step 1: long1 consumes all 384 prefill_token_budget, leaving long2 waiting.
    out1 = scheduler.schedule()
    assert out1.num_scheduled_tokens["long1"] == 384
    assert "long2" not in out1.num_scheduled_tokens
    assert scheduler.prefill_capacity_bound
    scheduler.record_step_time(out1, 0.24)
    scheduler.update_from_output(out1, _output(["dec0", "long1"], [[1], []]))

    # Step 2: even though prefill_capacity_bound is True, decode_time_share must
    # still defer prefills so decoders get their promised pure-decode step.
    out2 = scheduler.schedule()
    assert "long1" not in out2.num_scheduled_tokens
    assert "long2" not in out2.num_scheduled_tokens
    assert out2.num_scheduled_tokens["dec0"] == 1


def test_sub_granularity_and_prefix_hit_do_not_accrue_debt():
    c = _trained(share=0.3)
    c._debt_s = 0.0
    # 1-token prefix hit or sub-granularity tail must not accrue debt.
    d1 = c.on_schedule(1, 6)
    assert d1 == 0.0
    c.observe(1, 6, 0.04, d1)
    assert c._debt_s == 0.0
    assert not c.defer_prefill()

    # Scheduler-level check: a request with num_computed_tokens == num_tokens - 1
    # (full prefix-cache hit) is classified as decode (0 prefill tokens).
    scheduler = create_scheduler(
        max_num_seqs=8,
        max_num_batched_tokens=2048,
        max_model_len=32768,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
    )
    scheduler._mixed_step = _trained(share=0.3)
    scheduler._mixed_step._debt_s = 0.0
    (dec,) = create_requests(
        num_requests=1, num_tokens=8, req_ids=["dec0"], max_tokens=64
    )
    scheduler.add_request(dec)
    out = scheduler.schedule()
    scheduler.record_step_time(out, 0.035)
    scheduler.update_from_output(out, _output(["dec0"], [[0]]))

    # Seed prefix cache with an identical prompt so the second gets a full hit.
    hit_req, cached_req = create_requests(
        num_requests=2,
        num_tokens=17,
        req_ids=["seed", "cached"],
        max_tokens=4,
        same_prompt=True,
    )
    scheduler.add_request(hit_req)
    out = scheduler.schedule()
    scheduler.record_step_time(out, 0.04)
    scheduler.update_from_output(out, _output(["dec0", "seed"], [[1], [2]]))

    scheduler._mixed_step._debt_s = 0.0
    scheduler.add_request(cached_req)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens["cached"] == 1
    counts = scheduler._mixed_step_counts[id(out)]
    assert counts[0] == 0  # 0 prefill tokens counted for 1-token full prefix hit
    scheduler.record_step_time(out, 0.035)
    assert scheduler._mixed_step._debt_s == 0.0


def test_cold_warmup_spikes_do_not_poison_decode_ewma_or_inflight():
    c = _trained(share=0.25)
    c._decode_s = 0.035
    c._debt_s = 0.10

    # A 1.5 s cold warmup decode step pays down debt without poisoning _decode_s.
    c.observe(0, 6, 1.5)
    assert c._decode_s == pytest.approx(0.035)
    assert c._debt_s <= 0.0
    assert not c.defer_prefill()
    # A subsequent idle decode step clears carried overpayment back to 0.
    c.observe(0, 6, 0.035)
    assert c._debt_s == 0.0

    # A >10 s compile spike is dropped cleanly while reconciling inflight debt.
    delta = c.on_schedule(384, 6)
    assert delta > 0.0
    c.observe(384, 6, 15.0, delta)
    assert c._inflight_debt_s == 0.0
    assert c._debt_s == 0.0


def test_decode_share_bresenham_avoids_overpayment_bias():
    # MTP=4 decode (~93 ms) vs 512-tok mixed (~194 ms) at decode_share=0.20:
    # each mixed step owes 48.5 ms (> 0.5 * 93 ms). Carrying overpayment avoids
    # snapping to 1:1 alternation (32.4% share) and converges near 20%.
    c = _trained(budget_s=0.22, share=0.20, a=0.093, b=0.000197, max_overhead=0.0)
    c._decode_s = 0.093
    c._debt_s = 0.0
    decode_time = 0.0
    total_time = 0.0
    inflight: list[tuple[int, float, float]] = []

    for _ in range(80):
        if c.defer_prefill():
            p, t = 0, 0.093
        else:
            p, t = 512, 0.194
        d = c.on_schedule(p, 6)
        inflight.append((p, t, d))
        if len(inflight) == 2:
            dp, dt, dd = inflight.pop(0)
            c.observe(dp, 6, dt, dd)
            total_time += dt
            if dp == 0:
                decode_time += dt
    while inflight:
        dp, dt, dd = inflight.pop(0)
        c.observe(dp, 6, dt, dd)
        total_time += dt
        if dp == 0:
            decode_time += dt

    achieved = decode_time / total_time
    assert 0.18 <= achieved <= 0.22, f"expected ~0.20 share, got {achieved:.3f}"


def test_priority_policy_not_overridden_by_mixed_step():
    scheduler = create_scheduler(
        max_num_seqs=8,
        max_num_batched_tokens=2048,
        max_model_len=32768,
        enable_chunked_prefill=True,
        scheduling_policy="priority",
    )
    scheduler._mixed_step = _trained(max_tokens=2048)

    (high_prefill,) = create_requests(
        num_requests=1, num_tokens=4000, req_ids=["hi"], max_tokens=4
    )
    high_prefill.priority = 0
    (low_dec,) = create_requests(
        num_requests=1, num_tokens=8, req_ids=["lo"], max_tokens=64
    )
    low_dec.priority = 10
    scheduler.add_request(high_prefill)
    out = scheduler.schedule()
    scheduler.update_from_output(out, _output(["hi"], [[]]))
    scheduler.add_request(low_dec)
    out = scheduler.schedule()
    scheduler.update_from_output(out, _output(["hi", "lo"], [[], [0]]))

    # With priority scheduling, high-priority prefill stays ahead of low-priority
    # decoder in self.running.
    assert [r.request_id for r in scheduler.running] == ["hi", "lo"]
    scheduler.schedule()
    assert [r.request_id for r in scheduler.running] == ["hi", "lo"]


def test_compile_factors_ignore_decode_stall_knobs(monkeypatch):
    import vllm.envs as envs
    from vllm.config import SchedulerConfig

    base = SchedulerConfig.default_factory().compile_factors()
    changed = SchedulerConfig.default_factory(
        decode_stall_budget_ms=200.0,
        decode_time_share=0.25,
        decode_stall_max_overhead=0.5,
        decode_stall_fit_all=True,
        cache_aware_admission_window=4,
        cache_aware_admission_threshold=0.2,
    ).compile_factors()
    assert base == changed

    monkeypatch.delenv("VLLM_RDNA_DECODE_STALL_MS", raising=False)
    monkeypatch.delenv("VLLM_RDNA_DECODE_SHARE", raising=False)
    monkeypatch.delenv("VLLM_DECODE_STALL_MAX_OVERHEAD", raising=False)
    monkeypatch.delenv("VLLM_DECODE_STALL_FIT_ALL", raising=False)
    monkeypatch.delenv("VLLM_RDNA2_W4A8_MOE_MIN_TOKENS", raising=False)
    monkeypatch.delenv("VLLM_RDNA_MTP_MOE_QUANT", raising=False)
    assert envs.VLLM_RDNA2_W4A8_MOE_MIN_TOKENS == 384
    assert envs.VLLM_RDNA_MTP_MOE_QUANT == "w4a16"
    env_base = envs.compile_factors()

    monkeypatch.setenv("VLLM_RDNA_DECODE_STALL_MS", "200")
    monkeypatch.setenv("VLLM_RDNA_DECODE_SHARE", "0.25")
    monkeypatch.setenv("VLLM_DECODE_STALL_MAX_OVERHEAD", "0.5")
    monkeypatch.setenv("VLLM_DECODE_STALL_FIT_ALL", "1")
    monkeypatch.setenv("VLLM_RDNA2_W4A8_MOE_MIN_TOKENS", "256")
    monkeypatch.setenv("VLLM_RDNA_MTP_MOE_QUANT", "none")
    assert envs.compile_factors() == env_base


def test_rocm_platform_runtime_env_fallbacks_decoupled(monkeypatch):
    import vllm.platforms.rdna as rdna
    from vllm.config import SchedulerConfig, VllmConfig
    from vllm.platforms.rocm import RocmPlatform

    monkeypatch.setattr(rdna, "on_rdna_family", lambda: True)
    monkeypatch.setenv("VLLM_RDNA_DECODE_STALL_MS", "220")
    monkeypatch.setenv("VLLM_RDNA_DECODE_SHARE", "0.2")
    monkeypatch.setenv("VLLM_DECODE_STALL_MAX_OVERHEAD", "0.5")
    monkeypatch.setenv("VLLM_DECODE_STALL_FIT_ALL", "1")
    monkeypatch.setattr(
        "vllm.platforms.rocm._maybe_default_dsv4_mxfp4_indexer", lambda _: None
    )

    # Verify dynamic runtime evaluation (even with explicit budget_ms, share
    # env fallback is no longer skipped).
    sc1 = SchedulerConfig.default_factory(decode_stall_budget_ms=180.0)
    cfg1 = VllmConfig(scheduler_config=sc1)
    RocmPlatform.check_and_update_config(cfg1)
    assert sc1.decode_stall_budget_ms == 180.0
    assert sc1.decode_time_share == pytest.approx(0.2)
    assert sc1.decode_stall_max_overhead == pytest.approx(0.5)
    assert sc1.decode_stall_fit_all is True

    sc2 = SchedulerConfig.default_factory()
    cfg2 = VllmConfig(scheduler_config=sc2)
    RocmPlatform.check_and_update_config(cfg2)
    assert sc2.decode_stall_budget_ms == pytest.approx(220.0)
    assert sc2.decode_time_share == pytest.approx(0.2)


def test_serve_rdna_forwards_native_decode_stall_flags(tmp_path):
    repo = Path(__file__).resolve().parents[3]
    launcher = repo / "tools/rdna/serve_rdna.sh"
    fake_venv = tmp_path / "venv"
    (fake_venv / "bin").mkdir(parents=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("VLLM_RDNA_DECODE_", "VLLM_DECODE_STALL_", "DECODE_"))
    }
    env.update(
        {
            "PRINT": "1",
            "MODEL": str(tmp_path),
            "VENV": str(fake_venv),
            "TUNABLEOP": "0",
        }
    )
    res = subprocess.run(
        [
            "bash",
            str(launcher),
            "RECIPE=flashnext-w8a8-mtp4",
            "DECODE_STALL_MS=200",
            "DECODE_SHARE=0.2",
            "DECODE_STALL_MAX_OVERHEAD=0.5",
            "DECODE_STALL_FIT_ALL=0",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = res.stdout
    assert "'--decode-stall-budget-ms' '200'" in out
    assert "'--decode-time-share' '0.2'" in out
    assert "'--decode-stall-max-overhead' '0.5'" in out
    assert "'--no-decode-stall-fit-all'" in out
    assert "export VLLM_RDNA_DECODE_STALL_MS=" not in out
    assert "export VLLM_RDNA_DECODE_SHARE=" not in out


def test_stall_probe_reverse_and_min_len_gates():
    repo = Path(__file__).resolve().parents[3]
    probe_path = repo / "tools/rdna/port_v031/stall_probe.py"
    spec = importlib.util.spec_from_file_location("stall_probe", probe_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["stall_probe"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("stall_probe", None)

    args = mod.parse_args(
        [
            "--base-url",
            "http://127.0.0.1:8000",
            "--model",
            "m",
            "--out",
            "/tmp/out",
            "--max-stall-ms",
            "250",
            "--max-reverse-stall-ms",
            "2000",
            "--min-decode-tokens-during-prefill",
            "100",
            "--min-decode-tokens-min-len",
            "16384",
        ]
    )
    agg = {
        "windows": {
            "inject:4096": {
                "max_gap_ms": {"median": 200.0, "max": 210.0},
                "stalled_s_max": {"median": 0.0, "max": 0.0},
                "decode_tokens_min": {"median": 25.0, "min": 20.0},
                "slowdown": {"median": 1.3, "max": 1.3},
                "starved": {"median": 0.0, "max": 0.0},
            },
            "inject:16384": {
                "max_gap_ms": {"median": 210.0, "max": 220.0},
                "stalled_s_max": {"median": 0.0, "max": 0.0},
                "decode_tokens_min": {"median": 120.0, "min": 110.0},
                "slowdown": {"median": 1.35, "max": 1.4},
                "starved": {"median": 0.0, "max": 0.0},
            },
            "periodic:4096#0": {
                "max_gap_ms": {"median": 205.0, "max": 215.0},
                "stalled_s_max": {"median": 0.0, "max": 0.0},
                "decode_tokens_min": {"median": 30.0, "min": 25.0},
                "slowdown": {"median": 2.0, "max": 2.1},
                "starved": {"median": 0.0, "max": 0.0},
            },
            "periodic:16384#0": {
                "max_gap_ms": {"median": 210.0, "max": 220.0},
                "stalled_s_max": {"median": 0.0, "max": 0.0},
                "decode_tokens_min": {"median": 115.0, "min": 105.0},
                "slowdown": {"median": 2.0, "max": 2.1},
                "starved": {"median": 0.0, "max": 0.0},
            },
            "reverse:16384": {
                "max_gap_ms": {"median": 1200.0, "max": 1300.0},
                "stalled_s_max": {"median": 1.2, "max": 1.3},
                "decode_tokens_min": {"median": 40.0, "min": 30.0},
                "slowdown": {"median": 1.1, "max": 1.1},
                "starved": {"median": 0.0, "max": 0.0},
            },
        }
    }
    checks = mod.evaluate_gates(agg, args)
    assert all(c["ok"] for c in checks)
    # 4096 windows (including periodic:4096#0) must not be checked against the
    # 16k min_decode_tokens gate.
    min_tok_windows = [
        c["window"] for c in checks if c["gate"] == "min_decode_tokens_during_prefill"
    ]
    assert min_tok_windows == ["inject:16384", "periodic:16384#0"]
    # Reverse window must be checked against max_reverse_stall_ms (2000), not
    # max_stall_ms (250).
    rev_gates = [c["gate"] for c in checks if c["window"] == "reverse:16384"]
    assert rev_gates == ["max_reverse_stall_ms"]


def test_concurrency_adaptive_budget_tracks_decode_latency():
    # Flash-Next-like curve: ~95 ms fixed + 0.16 ms/tok.
    c = _trained(budget_s=0.22, share=0.20, a=0.095, b=0.00016, max_overhead=0.0)
    # Before observing pure decode, full budget_s applies (512 tok on 1024 block).
    assert c.prefill_cap(block_size=1024) == 512

    # Low concurrency (c=1, ~23 ms decode): effective budget tightens to ~138 ms
    # and selects a smaller chunk automatically.
    c.observe(0, 1, 0.023)
    assert c._effective_budget_s() == pytest.approx(6.0 * 0.023)
    cap_c1 = c.prefill_cap(block_size=1024)
    assert cap_c1 <= 256

    # High concurrency (c=8, ~93 ms decode): effective budget returns to 220 ms.
    for _ in range(16):
        c.observe(0, 8, 0.093)
    assert c._effective_budget_s() == pytest.approx(0.22)
    assert c.prefill_cap(block_size=1024) == 512

    # Dropping back to c=1 tightens the cap again without manual re-tuning.
    for _ in range(16):
        c.observe(0, 1, 0.023)
    assert c.prefill_cap(block_size=1024) <= 256


def test_no_unmeasured_cliff_extrapolation():
    # Shallow 2-point fit at (256, 384) would extrapolate past 1024, but the
    # controller must step up at most one tile rung (512) past max_obs_x.
    c = MixedStepController(0.22, 0.0, 2048, granularity=64, initial_cap=256)
    for _ in range(4):
        c.observe(256, 6, 0.120)
        c.observe(384, 6, 0.130)
    assert c.prefill_cap(block_size=1024) == 512
    # Once 512 is observed near the budget, it stays at 512 rather than leaping.
    for _ in range(4):
        c.observe(512, 6, 0.195)
    assert c.prefill_cap(block_size=1024) == 512


def test_qwen_gdn_full_forward_preserves_output_buffer_in_piecewise_mode(monkeypatch):
    # Regression for PIECEWISE M > 64 corruption: splitting ops run outside
    # torch.cuda.graph (is_current_stream_capturing() == False), yet the
    # downstream captured graph still reads `output.data_ptr()`.
    import torch

    from vllm.config import CUDAGraphMode
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    class _DummyLayer:
        def _forward_method(self, hidden_states):
            return hidden_states * 2.0

        def _full_forward(self, hidden_states, output):
            res = self._forward_method(hidden_states)
            output[: res.shape[0]].copy_(res)

    class _DummyCtx:
        def __init__(self, mode):
            self.cudagraph_runtime_mode = mode
            self.no_compile_layers = {"layer0": _DummyLayer()}

    x = torch.arange(192 * 4, dtype=torch.float16).reshape(192, 4)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # PIECEWISE mode: MUST write into `output` and return `output` itself.
    out_pw = torch.zeros_like(x)
    monkeypatch.setattr(
        gdn, "get_forward_context", lambda: _DummyCtx(CUDAGraphMode.PIECEWISE)
    )
    ret_pw = gdn.qwen_gdn_full_forward(x, out_pw, "layer0")
    assert ret_pw is out_pw
    assert ret_pw.data_ptr() == out_pw.data_ptr()
    assert torch.equal(out_pw, x * 2.0)

    # Eager (NONE) mode with M > 64: may skip the copy and return directly.
    out_eager = torch.zeros_like(x)
    monkeypatch.setattr(
        gdn, "get_forward_context", lambda: _DummyCtx(CUDAGraphMode.NONE)
    )
    ret_eager = gdn.qwen_gdn_full_forward(x, out_eager, "layer0")
    assert ret_eager is not out_eager
    assert torch.equal(ret_eager, x * 2.0)

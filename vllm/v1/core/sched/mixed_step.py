# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bound the prefill work of steps that also carry decodes.

A step that carries prefill tokens runs the prefill path for every request in
the batch, so each request that is already decoding waits for the whole step.
With a 2048-token budget that step is ~0.3–0.5 s on a 4x V620 Flash-Next and
~2 s on a 27B dense model, against a ~23–97 ms decode step: decoders freeze
for the whole prefill (docs/rdna2/mixed-batch-stall-probe.md).

This controller does two things while at least one request is decoding:

* **Chunk bound.** It caps the total prefill tokens of a step so that the
  step's predicted duration stays within ``budget_s``. The prediction is a
  line ``t = a + b * prefill_tokens`` fitted to the measured durations of
  earlier prefill-carrying steps, so the cap adapts to the model and the
  hardware (the 27B gets ~192 tokens, Flash-Next ~256–512) instead of being a
  fixed token count.
* **Decode share.** After each prefill-carrying step with decoders, it owes
  the decoders ``share / (1 - share)`` of that step's duration in pure decode
  steps, and defers prefills until that debt is paid. Provisional in-flight
  accounting (``on_schedule`` / ``observe``) keeps async pipelined scheduling
  (``batch_queue_size >= 2``) from scheduling back-to-back mixed steps before
  the first step completes.

Without decoders nothing changes: a lone prefill keeps the full budget.
"""

from __future__ import annotations

import math
import os
import statistics
from collections import deque


class MixedStepController:
    _MAX_OBSERVED_STEP_S = 10.0
    _MAX_DECODE_STEP_S = 1.0
    _SINGLE_BUCKET_PROBE_HEADROOM = 0.92
    # Cap mixed-step stall relative to live pure-decode step duration once
    # pure-decode latency has been measured, so low-concurrency interactive
    # streams (fast ~23 ms decode) automatically choose tighter chunks while
    # high-concurrency batches (~70-95 ms decode) use the full budget_s.
    _MAX_DECODE_STALL_MULT = 6.0

    def __init__(
        self,
        budget_s: float,
        decode_share: float,
        max_prefill_tokens: int,
        granularity: int = 64,
        initial_cap: int = 256,
        max_overhead: float | None = None,
        fit_all_steps: bool = False,
        max_decode_stall_mult: float | None = None,
    ) -> None:
        self.budget_s = budget_s
        self.share_ratio = (
            decode_share / (1.0 - decode_share) if 0.0 < decode_share < 1.0 else 0.0
        )
        self.max_prefill_tokens = max_prefill_tokens
        self.granularity = max(1, granularity)
        self.initial_cap = initial_cap
        if max_overhead is None:
            raw = os.environ.get("VLLM_DECODE_STALL_MAX_OVERHEAD", "").strip()
            max_overhead = float(raw) if raw else 0.0
        self.max_overhead = max_overhead
        self.max_decode_stall_mult = (
            self._MAX_DECODE_STALL_MULT
            if max_decode_stall_mult is None
            else max_decode_stall_mult
        )
        # Bound history across buckets as well as within each bucket. Otherwise
        # a cold bucket that the policy stops selecting can bias the fit forever.
        # Per-bucket medians still limit the influence of isolated slow steps.
        self._history: deque[tuple[int, float]] = deque(maxlen=64)
        self._decode_s = 0.035
        self._decode_observed = False
        self._debt_s = 0.0
        self._inflight_debt_s = 0.0
        # Which steps feed the fit; see fit_all_steps_default().
        self._fit_all_steps = fit_all_steps

    def _effective_budget_s(self) -> float:
        """Live stall budget adapted to the current concurrency's decode step."""
        if self._decode_observed and self.max_decode_stall_mult > 0.0:
            return min(self.budget_s, self.max_decode_stall_mult * self._decode_s)
        return self.budget_s

    # ------------------------------------------------------------ observation
    def predict_step_s(self, num_prefill_tokens: int) -> float:
        """Predict duration of a prefill-carrying step for in-flight debt."""
        fit = self._fit()
        if fit is not None:
            a, slope = fit
            return max(a + slope * num_prefill_tokens, self._decode_s)
        pts = self._points()
        if pts:
            x, y, _ = max(pts, key=lambda p: p[0])
            return max(y * (num_prefill_tokens / max(x, 1.0)), self._decode_s)
        return self._effective_budget_s()

    def on_schedule(self, num_prefill_tokens: int, num_decode_reqs: int) -> float:
        """Record provisional debt/credit for a scheduled in-flight step.

        Returns the provisional delta to pass back to ``observe()`` (or
        ``cancel_inflight()``) when the step completes.
        """
        if self.share_ratio <= 0.0 or num_decode_reqs <= 0:
            return 0.0
        if num_prefill_tokens <= 0:
            eff = self._debt_s + self._inflight_debt_s
            if eff <= 0.0:
                return 0.0
            floor = -0.5 * self._decode_s
            delta = max(floor - eff, -self._decode_s)
        elif num_prefill_tokens < self.granularity:
            return 0.0
        else:
            pred_s = self.predict_step_s(num_prefill_tokens)
            max_debt = 4.0 * self.budget_s
            eff = max(0.0, self._debt_s + self._inflight_debt_s)
            delta = min(self.share_ratio * pred_s, max(0.0, max_debt - eff))
        self._inflight_debt_s += delta
        return delta

    def cancel_inflight(self, provisional_delta: float) -> None:
        if provisional_delta:
            self._inflight_debt_s -= provisional_delta
            if abs(self._inflight_debt_s) < 1e-12:
                self._inflight_debt_s = 0.0

    def reset_inflight(self) -> None:
        self._inflight_debt_s = 0.0

    def observe(
        self,
        num_prefill_tokens: int,
        num_decode_reqs: int,
        elapsed_s: float,
        provisional_delta: float = 0.0,
    ) -> None:
        if provisional_delta:
            self.cancel_inflight(provisional_delta)
        if elapsed_s <= 0.0 or elapsed_s > self._MAX_OBSERVED_STEP_S:
            return
        if num_prefill_tokens <= 0:
            if num_decode_reqs > 0:
                if elapsed_s <= self._MAX_DECODE_STEP_S:
                    if not self._decode_observed:
                        self._decode_s = elapsed_s
                        self._decode_observed = True
                    else:
                        self._decode_s += 0.25 * (elapsed_s - self._decode_s)
                if self._debt_s > 0.0:
                    # Carry up to half a decode step of overpayment so coarse
                    # step durations (e.g. MTP4 decode steps) average out to
                    # the requested decode_time_share instead of snapping 1:1.
                    self._debt_s = max(-0.5 * self._decode_s, self._debt_s - elapsed_s)
                else:
                    # Idle pure-decode steps clear carried overpayment so the
                    # next arriving prefill starts fresh at zero debt.
                    self._debt_s = 0.0
            return
        if num_prefill_tokens < self.granularity:
            return
        if num_decode_reqs > 0 and self.share_ratio > 0.0:
            self._debt_s = min(
                self._debt_s + self.share_ratio * elapsed_s, 4.0 * self.budget_s
            )
        if num_decode_reqs == 0 and not self._fit_all_steps:
            # Mixed-steps-only fit (MoE default): prefill-only steps (deep-
            # context chunks of a long prompt, prompt-logprob steps,
            # prefix-cache tails) dragged Flash-Next's fitted fixed cost to
            # 330-800 ms, above the budget, which pinned the cap at 2048.
            return
        # Include the smallest selectable chunk: ignoring it leaves no feedback
        # when a cold fit selects that chunk, so the controller cannot recover.
        b = round(num_prefill_tokens / self.granularity)
        self._history.append((b, elapsed_s))

    @staticmethod
    def fit_all_steps_default(is_moe: bool) -> bool:
        """Whether every prefill-carrying step feeds the fit.

        Dense models fit all prefill-carrying steps: with mixed steps only,
        the 27B AWQ fit drifted up on deep-context mixed chunks and its 16k
        injection max decode gap went 394 -> 776 ms. MoE models (Flash-Next)
        fit mixed steps only: their prefill-only steps carry a large fixed
        cost that otherwise pins the cap at whole blocks (505 -> 341 ms with
        mixed-only). ``VLLM_DECODE_STALL_FIT_ALL=1/0`` forces either mode.
        """
        env = os.environ.get("VLLM_DECODE_STALL_FIT_ALL", "").strip().lower()
        if env in ("0", "false"):
            return False
        if env in ("1", "true"):
            return True
        return not is_moe

    # ---------------------------------------------------------------- policy
    def _points(self) -> list[tuple[float, float, int]]:
        buckets: dict[int, deque[float]] = {}
        for b, elapsed_s in self._history:
            samples = buckets.get(b)
            if samples is None:
                samples = buckets[b] = deque(maxlen=8)
            samples.append(elapsed_s)
        return [
            (b * self.granularity, statistics.median(v), len(v))
            for b, v in buckets.items()
        ]

    def _fit(self) -> tuple[float, float] | None:
        pts = self._points()
        if len(pts) < 2:
            return None
        sw = sum(n for _, _, n in pts)
        mx = sum(n * x for x, _, n in pts) / sw
        my = sum(n * y for _, y, n in pts) / sw
        sxx = sum(n * (x - mx) ** 2 for x, _, n in pts)
        if sxx <= 0.0:
            return None
        slope = sum(n * (x - mx) * (y - my) for x, y, n in pts) / sxx
        if slope <= 0.0:
            return None
        intercept = my - slope * mx
        if intercept < 0.0:
            # Constrained least squares at a=0 needs a new slope. Clamping
            # only the intercept overpredicts cost and underschedules work.
            slope = sum(n * x * y for x, y, n in pts) / sum(
                n * x * x for x, _, n in pts
            )
            intercept = 0.0
        return intercept, slope

    def prefill_cap(self, block_size: int | None = None) -> int:
        """Max prefill tokens for a step that carries decodes."""
        eff_budget_s = self._effective_budget_s()
        pts = self._points()
        fit = self._fit()
        floor = 0
        if fit is None:
            if not pts:
                cap = self._tile(self.initial_cap, block_size, up=False)
                return min(cap, self.max_prefill_tokens)
            # Single bucket (or non-positive slope): assume time scales
            # proportionally with tokens. This may shrink below initial_cap so
            # slow models observe a smaller bucket, or step up one rung when
            # headroom remains below budget and tiling lands back on the only
            # observed bucket (e.g. 256 on block_size=1024).
            x, y, _ = max(pts, key=lambda p: p[0])
            raw = int(eff_budget_s / max(y, 1e-6) * x)
            cap = self._tile(raw, block_size, up=False)
            if (
                cap == int(x)
                and y < self._SINGLE_BUCKET_PROBE_HEADROOM * eff_budget_s
                and int(x) < self.max_prefill_tokens
            ):
                cap = self._tile(int(x) + self.granularity, block_size, up=True)
            elif cap > int(x):
                next_rung = self._tile(int(x) + self.granularity, block_size, up=True)
                cap = min(cap, next_rung)
            return min(cap, self.max_prefill_tokens)
        a, slope = fit
        raw = int((eff_budget_s - a) / slope) if eff_budget_s > a else 0
        # Optional efficiency floor: keep per-step fixed cost `a` within
        # `max_overhead` of per-token work (`b * cap`) when explicitly enabled.
        if self.max_overhead > 0.0:
            floor = int(a / (self.max_overhead * slope))
        cap = self._tile(raw, block_size, up=False)
        if floor > cap:
            cap = self._tile(floor, block_size, up=True)
        # Never extrapolate past the largest observed bucket by more than one
        # tile rung at a time, so noisy fits cannot leap straight into an
        # unmeasured eager/regime cliff (e.g. 512 -> 1024).
        max_obs_x = int(max(x for x, _, _ in pts))
        if cap > max_obs_x:
            next_rung = self._tile(max_obs_x + self.granularity, block_size, up=True)
            cap = min(cap, next_rung)
        return min(cap, self.max_prefill_tokens)

    def _tile(self, tokens: int, block_size: int | None, up: bool) -> int:
        g = self.granularity
        q = (tokens + g - 1) // g * g if up else tokens // g * g
        cap = max(g, min(q, self.max_prefill_tokens))
        if not block_size or g >= block_size:
            return cap
        if cap >= block_size:
            # Whole blocks, rounded down even for the efficiency floor: one
            # block per step already amortizes the per-step cost.
            return cap // block_size * block_size
        # Chunks stop at recurrent-state block boundaries. Split the block into
        # n near-equal chunks so no short remainder step is left before the
        # boundary (e.g. 1024 at cap 509 -> 384, 384, 256 rather than 506, 506,
        # 12).
        n = math.ceil(block_size / cap) if not up else max(1, block_size // cap)
        tile = math.ceil(block_size / n / g) * g
        if not up and tile > cap:
            tile -= g
        return max(g, tile)

    def defer_prefill(self) -> bool:
        """Whether this step should be decode-only (decode share owed)."""
        return (self._debt_s + self._inflight_debt_s) > 0.5 * self._decode_s

    def stats(self) -> str:
        fit = self._fit()
        f = f"a={fit[0] * 1e3:.0f}ms b={fit[1] * 1e3:.3f}ms/tok" if fit else "nofit"
        eff = max(0.0, self._debt_s + self._inflight_debt_s)
        eb = self._effective_budget_s()
        return (
            f"{f} dec={self._decode_s * 1e3:.1f}ms "
            f"eff={eb * 1e3:.0f}ms debt={eff * 1e3:.0f}ms"
        )

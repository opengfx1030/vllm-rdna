# Mixed-batch stall probe

`tools/rdna/port_v031/stall_probe.py` catches, measures and reproduces the
mixed prefill/decode stalls seen on the 0.28 fork. While one request
prefills a long prompt, the requests already decoding freeze, and sometimes
the reverse happens. It is a measuring tool only. It changes nothing in the
scheduler or the kernels. Use it to A/B fix rounds.

Earlier work on the same symptom: `prefill-cadence-2026-09-28.md`,
`prefill-decode-interference-2026-09-27.md` and
`mixed-batch-and-prefill-investigation-2026-10-05.md` in the parent repo.
One of those runs was one decoder plus one 16k injection (9 decoder tokens
during a 9.6 s prefill, ITL p50 1.5 s). Another was 7 decoders plus one 16k
prompt, which proved that mixed steps happen (`Running: 8, Waiting: 0`).
The driver scripts from that work are not in this tree. This probe generalizes
their inject scenario. It runs N decoders, several lengths, periodic and
reverse cases and repeats,
uses token-exact prompts, adds gates and attributes each window to scheduler
steps. Fork knobs that move it (all still on v0.31):

- `--decode-stall-budget-ms` (`DECODE_STALL_MS=`): adaptive per-step prefill
  chunk cap while decoders are active (`vllm/v1/core/sched/mixed_step.py`).
- `--decode-time-share` (`DECODE_SHARE=`): minimum wall-time fraction reserved
  for pure-decode steps while prefills run alongside decoders (with async
  in-flight provisional debt and bounded Bresenham carry).
- `--decode-stall-max-overhead` (`DECODE_STALL_MAX_OVERHEAD=`): optional
  efficiency floor (default `0.0` = disabled so the latency budget is strictly
  honored).
- `--decode-stall-fit-all` / `--no-decode-stall-fit-all` (`DECODE_STALL_FIT_ALL=`):
  whether prefill-only steps feed the linear step-time fit (default auto: all
  steps on dense models, mixed steps only on MoE).
- `--prefill-schedule-interval` (`PREFILL_INTERVAL=`): base `EngineCore`
  cadence (avoid combining with `--decode-time-share > 0`).
- `--long-prefill-token-threshold` (`LPTH=`): static per-step chunk cap. The
  scheduler skips the cap when only one request is present. Upstream's
  adaptive LPT (`--long-prefill-token-threshold-adaptive`, off by default)
  floors it at `max_num_batched_tokens / num_requests`.

## Why `vllm bench serve` misses this

`--request-rate inf --max-concurrency N` submits every prompt at once. The
engine then runs prefill steps first and decode steps after, almost never in
the same step. A mixed step only happens when a long prompt arrives while
other requests are already decoding. The probe builds exactly that case, at
fixed times.

## What it does

The probe drives a live server through streaming `/v1/completions` (stdlib
only, no tokenizer needed locally). Prompts are token-id lists of an exact
length, built from a fixed corpus that the server's `/tokenize` encodes once.
Each request gets its own 16-token header derived from `--seed`, `--salt`,
the scenario, the repeat and the stream, so prefix caching never hides
prefill work. Token counts come from `continuous_usage_stats`, which stays
exact with MTP's multi-token chunks. Timestamps use `time.monotonic()`.

Scenarios (`--scenarios`, run in this order, each `--repeats` times):

| scenario | what happens | what it exposes |
| --- | --- | --- |
| `solo` | every prefill length alone | reference TTFT per length |
| `inject` | N decoders reach steady decode (every one has `--warmup-tokens`), then a `--baseline-s` window, then each `--prefill-lens` prompt is injected one at a time. After each one the probe waits for its first token plus `--recover-s`. | decoder freeze during a one-shot long prefill |
| `periodic` | N steady decoders. One `--periodic-len` prompt every `--period-s`, `--period-count` times; the prompts may overlap. | repeated or overlapping prefills, recovery between them |
| `reverse` | one `--reverse-len` prompt first, then N decoders `--reverse-delay-s` later | new decoders blocked behind a running prefill (their TTFT), and the prefill slowed by them |

Injection times are fixed offsets from the steady-state moment, so the runs
can be compared.

## Metrics (per injection window = prefill submit to its first token)

- **gaps p50/p90/p99/max**: decoder inter-token gaps that overlap the window,
  pooled over decoders, next to the baseline window's gaps.
- **max gap**: the longest stall.
- **stalled s**: per decoder, the sum of gaps longer than the threshold
  (`--stall-factor` × baseline ITL p50, at least `--stall-min-ms`). The
  report gives the worst decoder.
- **frz**: frozen fraction of the window, i.e. stalled time clipped to the
  window divided by its length (worst decoder). 1.0 means the decoder
  produced nothing during the whole prefill.
- **dec tok**, **min/dec**: decode tokens produced while the prefill was in
  flight, in total and for the worst decoder.
- **retain**: decode rate in the window divided by the baseline decode rate.
- **jain**, **starv**: fairness. Jain index of per-decoder tokens in the
  window (1 means even), and the number of decoders that got zero tokens.
- **TTFT s**, **x solo**: the injected request's TTFT, and that TTFT divided
  by its solo TTFT (prefill slowdown).
- `reverse` also reports the decoders' TTFT (`decoder_ttft_s` in the JSON)
  against the TTFT they get without a running prefill
  (`decoder_ttft_ref_s`), and `decoders_served_during_prefill`. Its gap
  metrics count the wait for the first token.
- `periodic:busy`: the same metrics over the whole span from the first
  submit to the last first token.

The summary prints median±sd across repeats. `stall_probe.json` holds every
window, the per-decoder numbers and spreads (mean/sd/min/max/median).

### Server-side corroboration (optional, read-only)

Start the server with upstream's `--enable-logging-iteration-details` and
pass its log with `--server-log`. The flag only adds log lines. Each window
is then annotated with the scheduler steps that ran in it: mixed,
prefill-only and decode-only steps, prompt tokens per step, max and mean step
time, and `steps w/o all decoders` (steps that left some decoders out, e.g.
because the batch was full or the cadence deferred them). Log stamps have
1 s resolution, so the attribution is ±1 s.

## Running

Against a running server:

```bash
python tools/rdna/port_v031/stall_probe.py --base-url http://127.0.0.1:18271 \
    --model flash-next --out ~/w4a8_runs/port-v031/f-stall-x \
    --decoders 6 --prefill-lens 4096,16384 --reverse-len 16384 --repeats 3 \
    --server-log ~/w4a8_runs/port-v031/serve-x/serve.log --timeline
```

Keep `decoders + overlapping injections <= --max-num-seqs`; the recipes use
`SEQS=8`, so 6 decoders leave room for two overlapping periodic prompts.
Otherwise the injected request queues instead of mixing. Keep
`--decoder-max-tokens` (default 8192) above what a scenario consumes; the
summary warns when a decoder finished early.

Inside a validation run (boots the recipe, runs the greedy probes, then the
stall probe; `CELLS=none` skips the bench cells):

```bash
STALL_PROBE=1 CELLS=none STALL_ARGS="--decoders 6 --max-stall-ms 1500" \
RECIPE=flashnext-mtp0 MODEL=... GPUS=6,7,8,9 TAG=x \
    bash tools/rdna/port_v031/serve_validate.sh [PREFILL_INTERVAL=4 LPTH=256 ...]
```

`STALL_PROBE=1` also adds `--enable-logging-iteration-details` to the server
(`STALL_ITER_LOG=0` turns that off). A trailing `EXTRA_ARGS=...` override
replaces it.

Knob A/B, one boot per arm, one shared compile cache:

```bash
RECIPE=flashnext-mtp0 MODEL=... GPUS=6,7,8,9 TAG=fn-stall \
ARMS="base PREFILL_INTERVAL=4 LPTH=256 PREFILL_INTERVAL=4,LPTH=256" \
LOCK=~/w4a8_runs/port-v031/GPU69_LOCK STALL_ARGS="--decoders 6" \
    bash tools/rdna/port_v031/stall_ab.sh
```

The combined report goes to `~/w4a8_runs/port-v031/stall-ab-$TAG.txt`.

### Determinism

- `--salt` defaults to a new value per invocation, so a second run against
  the same server never hits the first run's prefix cache. Pin it
  (`--salt 1`) on a freshly booted server, or with prefix caching off, for
  bitwise-identical prompts across invocations.
- Greedy decoding (`temperature 0`) and `ignore_eos`. Output text is not
  compared, only timing.
- Variance: read the ±sd column. On the V620 box, 3 repeats were enough to
  separate the arms below.

### Gates (regression use)

Gates are off unless set. `--gate-stat median` (the default) compares the
median across repeats; `worst` compares the worst repeat. Exit code: 0 pass
or no gates, 1 a gate failed, 2 request errors or no steady state.

| flag | checks | windows |
| --- | --- | --- |
| `--max-stall-ms` | max decoder gap | inject, periodic (+ reverse with `--gate-reverse`) |
| `--max-reverse-stall-ms` | max decoder first-token wait in reverse | reverse (independent of `--max-stall-ms` / `--gate-reverse`) |
| `--max-stalled-s` | worst decoder's stalled time | inject, periodic (+ reverse with `--gate-reverse`) |
| `--min-decode-tokens-during-prefill` | min tokens per decoder during a prefill | inject, periodic slots (filtered by `--min-decode-tokens-min-len`) |
| `--min-decode-tokens-min-len` | minimum prompt length (tokens) for `--min-decode-tokens-during-prefill` (0 = all) | inject, periodic slots |
| `--max-ttft-slowdown` | injected TTFT / solo TTFT | inject, periodic slots |
| `--max-starved` | decoders with zero tokens during a prefill | same |

## Reading the output

- `frz` near 1.0 with `dec tok` near 0: decoders froze for the whole
  prefill. That is the stall.
- A max gap of about one step of `MAXBAT` prompt tokens: mixed steps are
  slow, and every decoder in the step waits for the chunk. `LPTH` bounds it.
- High p99 but low p50: the cadence works, but the release steps still carry
  a full chunk.
- `x solo` well above 1: the prefill is the one being starved, e.g. by a
  cadence that defers it.
- `reverse` decoder TTFT far above its reference: arriving decoders wait
  behind the running prefill.
- In the server table, mixed steps with a large `max step ms` explain a long
  max gap. Steps without all decoders mean decoders were left out of steps.

## Baseline measurements (2026-10-09)

Setup: `par1-cs25`, 4× V620 TP=4 on HIP 6-9, FULL_AND_PIECEWISE, V2 runner,
prefix caching on, `SEQS=8`, `MAXBAT=2048`. v0.31 is the `vllm-rdna-0.31.0-d`
tree (port tip as of 2026-10-08) with venv `venv-7.14.0_0.31.0-d`; 0.28 is
`vllm-rdna-0.28.0` with the PLE int4 sidecar. Driver: `stall_ab.sh` with
`STALL_ARGS="--decoders 6 --prefill-lens 4096,16384 --periodic-len 4096
--period-s 6 --period-count 4 --reverse-len 16384 --repeats 3 --baseline-s 8
--recover-s 5"`. Raw results are in
`~/w4a8_runs/port-v031/serve-f-{fn,27b,fn028}-<arm>/stall/` and
`stall-ab-f-*.txt` on the box.

The tables give medians over 3 repeats; the sd column of the summaries is
≤ 2 % except where noted. Baseline decoder ITL p50 is 33.7-35.0 ms in every
arm. "x solo" is the injected request's TTFT divided by its solo TTFT.

### Flash-Next MTP0 (`flashnext-mtp0`), 16k injection into 6 decoders

| arm | max gap ms | gap p50 ms | frozen | dec tok (min/dec) | dec rate vs base | TTFT s (x solo) | reverse: decoders blocked s (tok) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.31 default | 515 | 508 | 0.99 | 114 (19) | 0.08 | 8.25 (1.11) | 7.13 (0) |
| v0.31 `PREFILL_INTERVAL=4` | 517 | 34 | 0.82 | 419 (69) | 0.24 | 9.97 (1.35) | 7.18 (0) |
| v0.31 `LPTH=256` | 252 | 247 | 0.99 | 404 (67) | 0.14 | 15.95 (2.13) | 2.69 (236) |
| v0.31 interval 4 + LPTH 256 | 247 | 34 | 0.70 | 1560 (260) | 0.40 | 22.21 (3.01) | 2.66 (921) |
| 0.28 default | 547 | 522 | 0.99 | 112 (18) | 0.08 | 8.53 (1.10) | 7.00 (10) |
| 0.28 interval 4 + LPTH 256 | 287 | 35 | 0.72 | 1531 (255) | 0.37 | 24.19 (1.57) | 0.96 (1357) |
| v0.31 default, rerun (drift) | 505 | 497 | 0.98 | 119 (19) | 0.08 | 8.10 (1.10) | (server died) |

4k injection, in the order of the first five rows: max gap 504 / 511 / 246 /
241 / 524 ms; decode tokens during the prefill 40 / 126 / 117 / 402 / 34;
x solo 1.14 / 1.40 / 2.16 / 3.04 / 1.09. The rerun of the v0.31 default arm
two hours later reproduces the first run within 2-4 % (505 vs 515 ms, 119 vs
114 tokens) before rdna_ar wedged in its periodic scenario. On 0.28 the
combination costs less prefill time (x solo 1.57 vs 3.01): 0.28's solo TTFT
under `LPTH=256` is already 15.4 s, against 7.4 s on v0.31, because the cap
also applies to the solo prefill there. On v0.31 upstream skips the cap for
a sole request, so x solo grows instead. The periodic 4k slots match the 4k inject row in every
arm (for example default: 510-513 ms max gap, 40-48 tokens).

### Qwen3.8-27B AWQ (`27b-awq`), 16k injection into 6 decoders

| arm | max gap ms | gap p50 ms | frozen | dec tok (min/dec) | dec rate vs base | TTFT s (x solo) | reverse: decoders blocked s (tok) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.31 default | 2672 | 1978 | 0.99 | 70 (11) | 0.02 | 18.38 (1.03) | 17.84 (0) |
| v0.31 interval 4 + LPTH 256 | 396 | 36 | 0.75 | 1548 (258) | 0.33 | 27.54 (1.51) | 3.80 (1129) |

4k injection: default max gap 1972 ms, 32 tokens, x solo 1.06; combo 296 ms,
387 tokens, x solo 1.61.

### What the probe shows

- **The stall reproduces in every run and does not come from the port.**
  With default settings, every decoder is frozen for 95-99 % of each
  prefill. Flash-Next decoders get one token per ~510 ms mixed step against
  a 34 ms baseline, about 0.08x their normal rate. The 27B gets one token per
  2.0-2.7 s step (0.02x). 0.28 behaves the same as v0.31 (Flash-Next
  524-547 ms, 0.08x).
- **Reverse direction.** Decoders that arrive during a 16k prefill get
  nothing until the prefill ends: 7.1 s on Flash-Next and 17.8 s on the 27B.
  The running prefill takes the whole 2048-token budget and new requests
  cannot be admitted. The cadence knob cannot help here, because no decoder
  is running yet. `LPTH` does help (2.7 s / 3.8 s).
- **Step composition** (server log, Flash-Next v0.31). A pure decode step
  takes 33 ms. A mixed step with 1024 prompt tokens takes ~475 ms (4k
  prompt: ~400 ms), one with 256 prompt tokens ~240 ms, and a prefill-only
  step with 2048 tokens ~900 ms. **Any step that carries prefill pays about
  200 ms on top of decode, whatever the chunk size.** That floor sets the
  stall length once chunks are small. In mixed steps the prefill chunk is
  1024 tokens, not 2048: the 2048 budget minus the decode tokens is rounded
  down to the 1024-token mamba block (`mamba-align`). Solo prefill runs
  2048-token chunks.
- **Knob sensitivity.** The probe separates the knobs cleanly:
    - `PREFILL_INTERVAL=4` gives decoders pure-decode steps between
    prefill-carrying steps. Gap p50 drops to the baseline, decode tokens
    rise 3.7x and prefill TTFT rises 1.35x, but the max gap stays at
    ~515 ms (the release steps).
    - `LPTH=256` halves the max gap and fixes the reverse case, but prefill
    takes 2.1x as long and gap p50 stays at the ~240 ms floor.
    - The combination gives the most decode service: 0.40x the baseline rate,
    13.7x the tokens, max gap 247 ms. Prefill takes 3x as long (Flash-Next)
    or 1.5x (27B).
- **Rare outlier caught in passing.** In the Flash-Next `PREFILL_INTERVAL=4`
  arm, one mixed step (1024 prompt + 6 decode tokens) took 20.6 s in one
  repeat. There is no fault and no log line. KV usage crossed 14 → 15.7 % at
  that moment. It shows as max gap 511±11603 ms (the median is unaffected).
  Not followed up here.
- **Noise.** The rdna_ar one-shot all-reduce wedged in 3 of 8 Flash-Next
  runs on HIP 6-9 (`peer rank N's flag never arrived`): twice on the first
  request, once mid-run at collective #200598. It never wedged in the 27B
  runs or on 0.28. A wedged arm reports `verdict: ERROR` (exit 2) and the
  probe stops early. `stall_ab.sh` now clears the wedge marker between arms, because
  the marker otherwise silently forces RCCL on every later arm sharing the
  cache.

### Suggested gates for fix rounds

Use the Flash-Next MTP0 recipe, `--decoders 6 --prefill-lens 4096,16384
--repeats 3`, and `--gate-stat median`:

| gate | default today | target for a fix | rationale |
| --- | ---: | ---: | --- |
| `--max-stall-ms` | 515 (27B 2672) | 300 | below one 1024-token mixed step; the LPTH arm already reaches 250 |
| `--min-decode-tokens-during-prefill` (per decoder, 16k) | 19 (27B 11) | 100 | ~0.4x baseline service over a ~8 s prefill; the combo reaches 260 |
| `--max-starved` | 0 | 0 | any decoder at zero tokens during a prefill is a regression |
| `--max-ttft-slowdown` | 1.11 | 1.5 | keeps a fix from just starving the prefill (the combo is at 3.0 on Flash-Next) |
| `--gate-reverse --max-stall-ms` | 7130 | 3000 | blocked arrivals; LPTH reaches 2.7 s |

None of today's arms passes all of them; that is the point. A fix has to
cut the ~200 ms floor of a prefill-carrying step, or overlap prefill with
decode, rather than only trade decode ITL against TTFT.

## Decode-stall cap (scheduler, `vllm/v1/core/sched/mixed_step.py`)

While at least one request is decoding (or finishing its final prompt token),
the cap bounds the prefill tokens of a step so that its predicted duration stays
within a budget. The prediction is a line `t = a + b * prefill_tokens` fitted to
measured steps. Optionally, `--decode-time-share` also reserves a share of wall
time for pure decode steps. A lone prefill (no decoders or finishing prompts)
keeps the full budget.

| CLI flag | Launcher key | Legacy RDNA env | Default | Meaning |
| --- | --- | --- | --- | --- |
| `--decode-stall-budget-ms` | `DECODE_STALL_MS` | `VLLM_RDNA_DECODE_STALL_MS` | `0` (off) | step-duration budget in ms; `250` in `27b-exl3`, opt-in `220` on Flash-Next |
| `--decode-time-share` | `DECODE_SHARE` | `VLLM_RDNA_DECODE_SHARE` | `0` | minimum fraction of wall time owed to pure decode steps after mixed steps |
| `--decode-stall-max-overhead` | `DECODE_STALL_MAX_OVERHEAD` | `VLLM_DECODE_STALL_MAX_OVERHEAD` | `0.0` (off) | optional efficiency floor `a / (max_overhead * slope)`; `0` strictly honors the latency budget |
| `--decode-stall-fit-all` / `--no-decode-stall-fit-all` | `DECODE_STALL_FIT_ALL` | `VLLM_DECODE_STALL_FIT_ALL` | auto | which steps feed the fit: unset = all prefill steps on dense models, mixed steps only on MoE |

All four knobs are excluded from `SchedulerConfig.compile_factors()` and
`envs.compile_factors()`, so toggling them reuses warm `torch.compile` caches.
Legacy env fallbacks are evaluated dynamically in `RocmPlatform.check_and_update_config()`
(gated on `on_rdna_family()`); `serve_rdna.sh` forwards them as native CLI flags
and unsets the legacy env vars so launcher overrides (e.g. `DECODE_SHARE=0`)
never collide with recipe exports.

Key controller behaviors:

- **Async in-flight provisional debt (`on_schedule` / `observe` / `cancel_inflight`).**
  With `async_scheduling=True` (`batch_queue_size=2`), step `t+1` is scheduled
  before step `t` reports `record_step_time()`. Provisional debt prevents
  back-to-back mixed steps while a mixed step is already in flight, and
  reconciles cleanly against actual measured wall time when `observe()` runs.
- **Bounded Bresenham overpayment carry.** When a single coarse decode step
  (e.g. ~93 ms at `MTP=4` with 6 decoders) overpays small debt, up to
  `-0.5 * _decode_s` carries into the next mixed step (and clears on idle
  decode steps), so the achieved pure-decode fraction matches `--decode-time-share`
  linearly instead of snapping to 1:1 alternation.
- **Single-bucket cold start and probe.** Initial cap starts conservatively at
  `256` tokens. With only one observed bucket, the cap shrinks proportionally
  for slow models or probes one tile rung upward when `y < 0.92 * budget_s` so
  a fast model escapes a single-bucket dead zone (e.g. `256 -> 512` on
  `block_size=1024`).
- **Warmup and outlier filtering.** Observations `> 10 s` are rejected (after
  reconciling provisional debt), cold decode steps `> 1 s` do not poison the
  decode-step EWMA, and sub-granularity / 1-token prefix-hit steps do not accrue
  prefill debt.
- **Work-conserving deferral and anti-starvation.** `defer_prefill()` is
  decoupled from `prefill_capacity_bound` so a second waiting prompt never
  disables `--decode-time-share`. Under FCFS policy, running requests sort
  decoders first, then nearly finished prompts (`<= 128` tokens remaining), then
  long prefills (without overriding explicit `priority` scheduling). Waiting
  admission reserves tokens for newly arrived requests next to a running long
  prefill, and 1-token-left running prompts trigger the mixed-step cap so
  `reverse` arrivals finish cleanly.
- **Fit mode (`MixedStepController.fit_all_steps_default`).**
    - **MoE (Flash-Next): mixed steps only.** Prefill-only steps (deep-context
    chunks, prompt-logprob steps) carry high fixed cost that would push the fit
    above budget.
    - **Dense (27B): all prefill-carrying steps.** Mixed-only drifted up on
    deep-context mixed chunks (16k inject max gap 775–793 ms vs 394 ms with
    all-steps fit).
    - The fit keeps the last 64 eligible observations, reduced to per-bucket
    medians over the last 8 samples per bucket, including the smallest
    selectable chunk so cold fits recover; negative intercepts refit through
    the origin.

### Where it is on

**Dense 27B at TP=4 (`27b-exl3`): on, budget 250 ms.** Off in `full` (27B at TP=2): steps are ~2x slower there, and the cap cut 16k/1k c=8 aggregate output 22.7 -> 19.6 tok/s (TTFT 135 -> 200 s). 16k injection
into 6 decoders, TP=4 F&P (measured on v0.31, 2026-10-10):

| Metric | off | cap 250 ms |
| --- | ---: | ---: |
| Longest decode gap during a 16k prefill | 2672 ms | **394 ms** |
| Decode tokens per decoder during that prefill | 11 | 81 |
| Decoders blocked in the reverse case | 17.8 s | 4.8 s |
| 1k/512 c=8 TTFT | 3.88 s | 2.68 s |
| 16k/1k c=8 aggregate output | 41.2 tok/s | 37.5 tok/s (−9 %) |
| c=1 cells | — | unchanged |

`27b-awq` now runs with the cap off. Once the prefill budget is derived from
the mamba state block, the cap only chunks the prefill below that boundary.
Measured 2026-10-25 on the INT4 KV + fp16 SSM state tree (4x V620 TP=4 F&P,
HIP 6-9, one boot, raw PASS), the cap cost 12-19 % TTFT at c=8 (1k FP16 KV
1.96 -> 1.62 s, 16k INT4 KV 39.53 -> 34.89 s) for 0-2.5 % output, with the
c=1 cells within noise. The bound it buys is the decode gap during a long
prefill: on the INT4 KV cache the worst-request mean ITL at 16k c=8 grows
415 -> 503 ms with the cap off.

**Flash-Next (`flashnext-mtp0`, `flashnext-mtp2`): opt-in.** The trade-off is
worse than on the dense model. Flash-Next mixed steps are GPU-bound, at about
95 ms + 0.40 ms per token, so shorter stalls need smaller chunks, and smaller
chunks cost prefill and c=8 throughput. MTP0 measurements (16k injection into
6 decoders, fused HC prefill on, capture sizes up to 1032 via `CG_SIZES`):

| Arm | Longest gap | Decode tok (worst decoder) | Prefill TTFT × solo | Reverse blocked | Mixed chunk | 16k/1k c=8 agg. output | 16k/1k c=8 TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 505 ms | 115 (19) | 1.13 | 6.8 s | 1024 | 85.1 tok/s | 15.9 s |
| budget 280 ms, floor 0.6, old fit | 528 ms | 111 (18) | 1.18 | 3.1 s | 1024 | — | — |
| budget 250 ms, floor 1.0, old fit | 516 ms | 115 (19) | 1.16 | 3.0 s | 1024 | — | — |
| budget 250 ms, floor 1.0, mixed-step fit | **341 ms** | **215 (35)** | 1.52 | 3.1 s | 512 | 74.1 tok/s (−13 %) | 19.2 s |

All other cells moved by about 3 % or less. All correctness gates passed in
every arm.

### Flash-Next W8A8 MTP4 (`flashnext-w8a8-mtp4`, 2026-12-01, 4× V620)

With the W8A8 prefill kernels, native HIP replacements for all runtime Triton
kernels (`gather_initial_states`, `scatter_states`, `mamba_align_block_table`,
`causal_conv1d_fwd/update`, `ple_ngram_ids/gate/conv`,
`fused_qk_rmsnorm_rope_gate`, `mono_qsa_mqa`, `spec_resample` with
`skip_masked_vocab_blocks`), `VLLM_RDNA2_W4A8_MOE_MIN_TOKENS=128`, fixed
`PIECEWISE` mixed-step CUDA graphs (`CG_SIZES='[5,10,20,40,192,256,320,448,576]'`),
and concurrency-adaptive `MixedStepController` (`_effective_budget_s` scales
from live pure-decode step duration `_decode_s` up to `budget_s`, plus 1-rung
upward cliff guard):

1. **Root cause of previous PIECEWISE `M > 64` corruption (fixed):**
   - `qwen_gdn_full_forward` (a splitting op) bypassed copying into its
     graph-pool `output` tensor whenever
     `not torch.cuda.is_current_stream_capturing() and hidden_states.shape[0] > 64`.
     Because splitting ops execute outside `torch.cuda.graph`,
     `is_current_stream_capturing()` is `False` during both piecewise capture
     and replay, causing downstream captured subgraphs
     (`hc_combine_norm_quant_4x2560_kernel`) to read a freed eager address.
     Gating both that bypass and `core_attn_out`'s `skip_zero` on
     `forward_context.cudagraph_runtime_mode == CUDAGraphMode.NONE` fixes all
     `M > 64` PIECEWISE buckets cleanly.
   - `gemm_w8a8_i8_rdna2` and `_get_hc_quant_scratch` also switched from
     process-global scratch maps to per-call `torch::empty` allocations under
     capture so graph replays never alias eager scratch buffers.

2. **Measured PIECEWISE mixed-step curve (4× V620, zero runtime Triton kernels,
   `VLLM_RDNA_AR_MAX_KB=256`, `VLLM_RDNA2_W4A8_MOE_MIN_TOKENS=128`):**
   - `PW-64` (`60` tok): `96.7 ms` (`forward@cpu 46.0 ms`)
   - `PW-128` (`120` tok): `106.7 ms` (`forward@cpu 40.7 ms`)
   - `PW-192` (`180` tok): `119.3 ms` (`forward@cpu 40.7 ms`)
   - `PW-256` (`240` tok): `127.0 ms` (`forward@cpu 43.3 ms`; `-16.8 ms` vs W4A16, `-29.1 ms` vs prior eager)
   - `PW-384` (`363` tok): `145.9 ms` (`forward@cpu 46.3 ms`; `-25 ms` vs eager)
   - `PW-512` (`487` tok): `160.3 ms` (`forward@cpu 46.3 ms` vs eager `89–100 ms` CPU)
   - `EAGER` (`1012` tok): `245.9 ms` (`forward@cpu 99.1 ms`)
   - Capturing `[5,10,20,40,192,256,320,448,576]` takes `~6 s` and `1.30 GiB` shared pool.

3. **Concurrency-adaptive validation on a single unmodified `flashnext-w8a8-mtp4`
   server (`DECODE_STALL_MS=220 DECODE_SHARE=0.20`, `PLE=int4-disk`, 4× V620):**
   - **Zero runtime hand-written Triton kernels** verified via clean
     `TRITON_CACHE_DIR` audit across full serving (`non_inductor_runtime=[]`;
     only startup TorchInductor graphs + vision warmup `_fused_mm_input_norm_kernel`).
   - **All 5 correctness probes passed** with `0` GPU / dmesg faults: greedy
     `3/3`, PPL `4.86`, prefix cache `1.85×` (`53.1%` hit), concurrency `0`
     failing / `48`, after-load `3/3`.
   - **Automatic per-concurrency adaptation (same server, no tuning):**

| Workload | Live `dec` / `eff` / `cap` | During-prefill gap `p50` / `p95` / `max` | Prefill rate / TTFT |
| --- | --- | ---: | ---: |
| `c=1` + `4.2k` prefill | `24.6 ms` / `148 ms` / `192` | `25.6` / **`139.8`** / **`146.0 ms`** | `955 tok/s` (`4.39 s`) |
| `c=1` + `14.4k` prefill | `24.6 ms` / `148 ms` / `192` | `25.3` / **`140.4`** / **`161.9 ms`** | `1,570 tok/s` (`9.20 s`) |
| `c=2` + `14.4k` prefill | `38.2 ms` / `220 ms` / `512` | `39.0` / **`199.2`** / **`203.8 ms`** | `1,924 tok/s` (`7.50 s`) |
| `c=6` `inject:4096` (2 rep) | `96.4 ms` / `220 ms` / `512` | `174` / `219` / **`219 ms`** (`0.00 s` stall) | `2.31 s` (`2.14×` solo) |
| `c=6` `inject:16384` (2 rep) | `96.4 ms` / `220 ms` / `512` | `210` / `224` / **`224 ms`** (`0.00 s` stall, `jain 0.96`) | `8.83 s` (`2.10×` solo) |
| `c=6` `periodic:busy` (2 rep) | `96.0 ms` / `220 ms` / `512` | `97` / `220` / **`221 ms`** (`retain 0.89`, `jain 0.99`) | `2.31–2.39 s` |
| `c=6` `reverse:16384` (2 rep) | `96.4 ms` / `220 ms` / `512` | `211` / `1659` / **`1659 ms`** (`min/dec 40`, `jain 0.99`) | `6.33 s` (`1.50×` solo) |

- Bulk cells (0-eviction cells): `1k/512 c=1` TTFT `0.32 s`, decode `111.6 tok/s`,
     ITL `23.8 ms`; `16k/1k c=1` TTFT `4.33 s`, prefill `3,784 tok/s`, decode
     `111.0 tok/s`, ITL `24.2 ms`; `16k/1k c=8` prefill agg `2,401 tok/s`,
     decode `19.1 tok/s/req` (`101.5` agg), TTFT `23.74 s`, ITL med `104.6 ms`.

Prior eager-mixed A/B sweep (`DECODE_STALL_MS=0` vs `220` at `DECODE_SHARE=0..0.35`,
6 decoders, 3 repeats, `--temperature 0`, `RESET_PREFIX_CACHE=1`):

| Arm (`flashnext-w8a8-mtp4`, eager mixed) | `inject:16k` max / p50 ms | `inject:16k` min/dec (retain) | `inject:16k` TTFT s (× solo) | `reverse:16k` maxgap ms (min/dec) | `1k/512` c=8 agg out / TTFT / ITL mean | `16k/1k` c=8 dec/req (agg out) / TTFT / ITL mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DECODE_STALL_MS=0` (base) | 316 / 304 | 37 (0.34) | 5.14 (1.26) | 3186 (1) | 205.2 / 0.85 s / 104.2 ms | 17.6 (100.7) / 17.61 s / 133.5 ms |
| `DECODE_STALL_MS=220 DECODE_SHARE=0` | **214** / 200 | 76 (0.54) | 6.69 (1.64) | **1576** (20) | 179.6 / 1.08 s / 102.9 ms | 19.4 (**107.9**) / 20.27 s / 138.9 ms |
| `DECODE_STALL_MS=220 DECODE_SHARE=0.20` | **209** / 194 | **115** (0.63) | 8.19 (2.01) | **1605** (39) | 194.3 / 1.12 s / 104.1 ms | **21.3** (104.9) / 25.14 s / **130.3 ms** |

`flashnext-w8a8-mtp4` enables `DECODE_STALL_MS=220`, `DECODE_SHARE=0.20`, and
`CG_SIZES='[5,10,20,40,192,256,320,448,576]'` by default (pass
`DECODE_STALL_MS=0` to disable stall control):

```bash
bash tools/rdna/serve_rdna.sh RECIPE=flashnext-w8a8-mtp4 MODEL=/path/to/checkpoint
```

Run `tools/rdna/port_v031/ladder_warmup.py` (called by `serve_validate.sh`;
`WARMUP=0` skips it) before benchmarking so cold decode-ladder spikes do not
land inside the first measured cell.

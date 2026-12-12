# RDNA tuning guide: fork knobs, modes, TunableOp

What the fork adds on top of upstream vLLM for RDNA2 (gfx1030, primary) and
RDNA3 (gfx11, secondary), and what to turn on or off when tuning a serve.
Defaults below are the code defaults. A recipe may override them, so
`PRINT=1 bash tools/rdna/serve_rdna.sh RECIPE=<name>` shows what a launch
actually sets. The human walkthrough of the launcher and every recipe is
[`docs/rdna/serving.md`](../rdna/serving.md).

## Ground rules

- **Start from a recipe** (`tools/rdna/recipes/*.env`). Change one knob at a
  time with `KEY=value` on the launcher command line. Precedence:
  recipe < caller environment < trailing `KEY=value`.
- **Prefer CLI/config flags over env vars.** Config flags propagate to the
  engine-core and worker processes. Env-only knobs need checking: confirm in
  the serve log that the path took effect (each RDNA path logs when it engages).
- **Production is `FULL_AND_PIECEWISE` cudagraphs at full prefill and decode
  speed.** Eager (`EAGER=1`) must stay correct but is not a tuning target.
- **A/B before keeping a change**: run `tools/rdna/port_v031/serve_validate.sh`
  on both arms. Report prefill tok/s, decode tok/s per request, TTFT and ITL
  for 1k/512 and 16k/1k at c=1 and c=8. Greedy probe, perplexity, prefix and
  concurrency gates must pass on both arms.
- **RDNA3**: most HIP kernels are gated on `on_gfx10x()` and fall back to the
  upstream/Triton path on gfx11. Nothing here is validated on RDNA3 yet, and
  the shipped TunableOp rows are for one gfx1030 rocBLAS build only.

## Fork CLI / config parameters

| Flag | Default | What it does |
| --- | --- | --- |
| `--decode-stall-budget-ms` | None (RDNA: `VLLM_RDNA_DECODE_STALL_MS`) | Concurrency-adaptive decode-stall cap: bounds prefill tokens in steps that carry decodes, scaling the effective budget from live pure-decode step duration up to the ceiling (`6 × _decode_s`, capped at `budget_s`) with 1-rung upward cliff protection. 0 disables. Launcher key: `DECODE_STALL_MS`. |
| `--decode-time-share` | 0.0 (RDNA: `VLLM_RDNA_DECODE_SHARE`) | With the cap, minimum share of wall time kept for pure-decode steps while a prefill runs. Uses async in-flight provisional debt and bounded Bresenham carry so coarse decode steps hit the requested share under `async_scheduling`. Launcher key: `DECODE_SHARE`. |
| `--decode-stall-max-overhead` | 0.0 (RDNA: `VLLM_DECODE_STALL_MAX_OVERHEAD`) | Optional efficiency floor (`a / (max_overhead * slope)`) for the decode-stall cap. `0.0` disables the floor so `--decode-stall-budget-ms` is strictly honored. Launcher key: `DECODE_STALL_MAX_OVERHEAD`. |
| `--decode-stall-fit-all` / `--no-decode-stall-fit-all` | auto (RDNA: `VLLM_DECODE_STALL_FIT_ALL`) | Which prefill-carrying steps feed the step-duration fit: unset = all prefill steps on dense models, mixed steps only on MoE. Launcher key: `DECODE_STALL_FIT_ALL=1\|0`. |
| `--prefill-schedule-interval N` | 1 (off) | Admit prefills only every Nth step, so decoders get pure-decode steps (and MTP drafts). Upstream only applied this to data-parallel; the fork applies it to a single engine too. Avoid combining with `--decode-time-share > 0` (double throttling). |
| `--linear-backend rdna2\|rdna_hybrid` | auto | Force the W4A16 linear kernel: `rdna2` = HIP decode+prefill; `rdna_hybrid` = skinny HIP + Triton (gfx10 dequant + rocBLAS at M ≥ 256). |
| `--attention-backend RDNA_ATTN` | auto | FA-RDNA2 attention (gfx10x). The launcher's `ATTN=fa` sets it. |
| `--speculative-config '{"method":"mtp","num_speculative_tokens":2,"use_local_argmax_reduction":true}'` | — | MTP=2. `use_local_argmax_reduction` avoids the drafter's vocab all-gather (required on TP=4). |
| `--monokernel` | off | Qwen4Exp (Flash-Next) decode on the RDNA2 MonoKernel: K1 (HC preamble, <= 24 rows), K2 (FFN block, <= 8 rows), fused GDN core, QSA decode, all on. `VLLM_ROCM_MONO_DECODE=1` is an alias (read in the API server). Knobs: `--additional-config '{"rocm_mono_decode":{"k2_max_rows":8,"gdn":true,...}}'`, only read with the flag. The workers run at `GPU_MAX_HW_QUEUES=4`: the engine raises a lower launcher value (`hw_queues`; 0 keeps the launcher value). Runs next to `VLLM_RDNA2_W4A8_SDOT4=1` (same packed MoE weights; the W4A8 GEMM only runs from 512 tokens, decode stays W4A16); the expert cache refuses W4A8. Measured next to the W4A8 prefill on TP4 `flashnext-mtp2` (2026-11-05): prefill and quality match production within noise, ITL p50 is 0.6–3.2 % below the shipped recipe, but 1–6 % above production at the same 4 queues ([mono-w4a8-2026-11-05.md](mono-w4a8-2026-11-05.md)). Unsupported deployments refuse at startup (`--monokernel <reason>.`). See `vllm/models/qwen4_exp/amd/mono/rdna2/README.md`. The mono fused QSA sparse decode wins over the generic HIP QSA kernel (both HIP); its fused store and norm+RoPE are Triton, so the store stands down while `VLLM_RDNA_QSA_HIP=1` (the three HIP `qsa_store_cache_rows` run instead) and a provably zero-Triton run omits `--monokernel`. |
| `--additional-config '{"qsa_kv_resident_tokens": 32768}'` | 0 (off; env fallback `VLLM_RDNA_QSA_KV_RESIDENT_TOKENS`) | Host-authoritative QSA main K/V streaming for RDNA2 (`gfx1030`, `int4_fp16_block` with Wave32 RHT and `float16`; `int8_fp16_block` streaming is planned as a follow-up; `FULL_AND_PIECEWISE` cudagraph compatible). Keeps full QSA K/V in pinned device-mapped host RAM (shared zero-copy via `memfd` across replicated KV TP ranks) with a fixed VRAM `max(ring, 1-layer stage)` pool (~322 MiB/rank for RHT `int4_fp16_block`) and `block_size=4096` unpadded Mamba packing, expanding KV cache capacity 2.4–4×+ (e.g. 1.36M → 3.30M tokens with `PLE=int4` in RAM, 6.6M+ with `PLE=int4-disk`). Optional keys: `qsa_kv_stage_max_tokens`, `qsa_kv_host_headroom_gb` (default 8.0), `qsa_kv_max_host_gb_per_rank`, `qsa_kv_share_replicated_host` (default `true`). Requires `HSA_FORCE_FINE_GRAIN_PCIE=1` and `HSA_ENABLE_SDMA=0`. |

## Launcher knobs (`tools/rdna/serve_rdna.sh`)

| Knob | Values | Effect |
| --- | --- | --- |
| `MTP` | 0, 2, 3, 4 | Speculative tokens. Legacy capture ladder becomes `(MTP+1)×{1,2,4,8}` unless `CG_DECODE_REQ_SIZES`/`CG_PREFILL_SIZES` split capture is set. Keep powers of two (`CG_SIZES` overrides) when using the legacy ladder; 9/15/18/21 GPU-fault the 16k cell. |
| `MTP_DYNAMIC_MODE` | static, adaptive | Dynamic MTP draft-depth mode (`static` default in launcher; `adaptive` default in `flashnext-w8a8-mtp4`). `static` forwards `MTP_DYNAMIC_SCHEDULE` when set; `adaptive` enables acceptance-driven `AdaptiveSpecTokens` (`min_tokens=2`, calibrated to 4× V620 TP=4 Flash-Next step walls) over `[[1, SEQS, MTP]]`. |
| `MTP_DYNAMIC_SCHEDULE` | JSON ranges | Batch-size schedule forwarded as `num_speculative_tokens_per_batch_size` when `MTP_DYNAMIC_MODE=static` (e.g. `[[1,2,4],[3,4,3],[5,8,2]]` in `flashnext-w8a8-mtp4` for instant `MTP_DYNAMIC_MODE=static` rollback). |
| `MTP_ADAPTIVE_OPTIONS` | JSON object | Optional overrides merged into `speculator_options.adaptive_k` when `MTP_DYNAMIC_MODE=adaptive` (any `StepCostModel` or `AdaptiveSpecTokens` field, e.g. `{"min_tokens":2}`). |
| `SPEC_CONFIG` | JSON | Replace the MTP speculative config while retaining its capture ladder. `flashnext-dflash2` sets `MTP=3` for four verification rows and supplies the DFlash2 config here. |
| `ATTN` | fa, triton, none | FA-RDNA2 (`RDNA_ATTN` + GQA decode) / Triton AMD FA / leave to vLLM. |
| `CG_DECODE_REQ_SIZES`, `CG_PREFILL_SIZES` | JSON arrays | Split CUDA graph capture lists forwarded as `decode_cudagraph_capture_request_sizes` (dense per-request FULL decode/verify/draft graphs, e.g. `[1,2,3,4,5,6,7,8]`) and `prefill_cudagraph_capture_token_sizes` (PIECEWISE mixed/prefill buckets, e.g. `[4,8,12,16,24,32,192,256,320,448,576,1056]`), replacing shared `CG_SIZES`. |
| `CG_MODE`, `COMPILE_MODE`, `CG_EXTRA`, `EAGER` | | Cudagraph mode, compile mode, extra compilation JSON, eager fallback. |
| `PLE` | bf16, int4, int4-disk | Flash-Next PLE table, see [PLE modes](#ple-table-flash-next). Needs `PLE_QUANT_DIR` for int4*. |
| `W4A8` | 0, 1 | → `VLLM_RDNA2_W4A8_SDOT4`. |
| `DFLASH_TOKENS` | 3, 2 | Flash-Next DFlash2 draft depth, set in the caller environment: 3 favors 1k/512 c=8; 2 favors 16k/1k c=8 and selects the 24-row verification capture ladder. |
| `RDNA_AR` | 0, 1 | → `VLLM_RDNA_AR` when the recipe leaves it unset (the flashnext/27B recipes set it to 1; override with `VLLM_RDNA_AR=0`). |
| `P2P` | 1, 0 | `0` = no PCIe peer-to-peer: `VLLM_RDNA_AR=0` (overrides the recipe) + `NCCL_P2P_DISABLE=1` (RCCL over host shared memory). For hosts where P2P is broken, and to bisect wrong output. Slower decode. |
| `TUNABLEOP`, `TUNABLEOP_PROFILE` | 1 / name | TunableOp lookup on/off, force a named profile. |
| `TUNABLEOP_ROOT` | directory | Optional alternate profile registry and rank files for a serving A/B; defaults to the fork's `tunableop/`. The same rocBLAS hash validation applies. |
| `TUNED_CONFIG` | 0, 1 | Use `tuned-moe/` MoE configs (`VLLM_TUNED_CONFIG_FOLDER`). |
| `SEQS`, `MAXBAT`, `MAXLEN`, `KV`, `GMEM`, `BLOCK_SIZE`, `LPTH`, `PREFILL_INTERVAL` | | `--max-num-seqs`, `--max-num-batched-tokens`, `--max-model-len`, `--kv-cache-memory-bytes`, `--gpu-memory-utilization`, `--block-size`, `--long-prefill-token-threshold`, `--prefill-schedule-interval`. `KV=auto` (needs `GMEM`) drops `--kv-cache-memory-bytes` so vLLM sizes the cache after profiling. An empty `MAXBAT` is derived from the KV and SSM dtypes (2048 for an FP16 KV cache, 4096 for a packed KV cache with an FP16 SSM state, 6144 with the model's own FP32 state): a prefill chunk ends on a mamba state block boundary, so the budget must cover two blocks or a long prompt drains at half rate at concurrency. The other recipes pin `MAXBAT=2048`, which is right for their FP16 KV cache; a recipe that switches to a packed KV cache has to let the launcher derive the budget instead. |
| `DECODE_STALL_MS`, `DECODE_SHARE`, `DECODE_STALL_MAX_OVERHEAD`, `DECODE_STALL_FIT_ALL` | | Forwarded as `--decode-stall-budget-ms`, `--decode-time-share`, `--decode-stall-max-overhead`, `--decode-stall-fit-all` / `--no-decode-stall-fit-all`. Accept legacy `VLLM_RDNA_DECODE_*` / `VLLM_DECODE_STALL_*` fallbacks and unset them after forwarding so overrides like `DECODE_SHARE=0` are never shadowed. Excluded from compile-cache hashing. |
| `PP`, `PP_PARTITION` | | `--pipeline-parallel-size`; layers per stage → `VLLM_PP_LAYER_PARTITION`. See [Pipeline parallel](#pipeline-parallel-3-or-4-cards). |
| `ALLOC_CONF` | true, false, auto | `expandable_segments`. `auto` turns it off with the PLE sidecar. |
| `FEATURES` | tokens | `prefix-caching mamba-align expert-parallel language-model-only skip-mm-profiling vision-cap trust-remote-code reasoning auto-tool prompt-tokens-details`. |
| `HIP_VISIBLE_DEVICES` / `GPUIDS` | | GPUs. Keep a TP group on one PCIe switch. |

## Modes by subsystem

### Flash-Next with DFlash2

`flashnext-dflash2` serves the Flash-Next AWQ-W4A16 **target** with
`incoai/Qwen3.8-Flash-Next-DFlash2` as an external draft model. The draft is
not a standalone language model. The recipe defaults to three draft tokens
and accepts `DFLASH_TOKENS=2` for the faster long-context c=8 configuration.
It uses the V2 runner, TP4/EP4, text-only inputs, and `--monokernel`. Flash-Next's QSA
attention uses the native HIP sparse decode and indexer paths under MonoKernel;
the BF16 non-causal DFlash2 draft uses FA-RDNA2's GQA prefill kernel with a
symmetric 2048-token sliding window. Its single-token steps also use that
kernel because the split-K decode path remains FP16 and causal. The target
also uses HIP GDN prefill and RDNA2 W4A16 MoE. FA-RDNA2 accepts block-major
`BLHNC` pages through its stride-aware HIP kernels and cache writer. The
target's QSA attention does not call FA-RDNA2.
The target remains FP16 on RDNA2; the draft stays BF16 because its residuals
overflow in FP16 and produce NaN candidates. BF16 draft normalization uses
PyTorch's RMSNorm since the RDNA AOT RMSNorm kernel accepts FP16 only.
On 4× V620 with the AWQ target, the 2026-10-20 graph validation passed.
The initial exact-hash rocBLAS profile added 58 BF16 DFlash2 draft GEMM rows;
the four strided-batched BF16 shapes remain on rocBLAS defaults. The final
tuned run passed greedy, perplexity, prefix, and concurrency probes, with no
GPU faults. It measured 65.91/223.81 output tok/s at 1k/512 c=1/c=8 and
49.00/46.38 at 16k/1k c=1/c=8. Repeated 1k c=8 tests improved from
153.92–168.96 untuned to 223.81–229.95 tuned. The 16k c=8 runs ranged
37.98–49.23 untuned and 39.54–46.38 tuned, so a long-context gain is not
established. These figures used the earlier Triton draft route. A controlled
same-GPU comparison on the new FA-RDNA2 route (32 requests per c=8 cell,
temperature 0, HIP 6–9) measured:

| Draft attention | 1k in / 256 out c=8 | 16k in / 512 out c=8 |
| --- | ---: | ---: |
| Triton | 182.94 tok/s | 31.24 tok/s |
| FA-RDNA2, two-head BF16 tile | 170.41 tok/s | 36.42 tok/s |
| FA-RDNA2, four-head BF16 tile (recipe) | 178.19 tok/s | 33.31 tok/s |

The c=8 benchmark summaries also report per-request and aggregate rates,
mean time to first token (TTFT), and median/mean inter-token latency (ITL):

| Draft attention | Input → output | Prefill tok/s/req (agg estimate) | Decode tok/s/req (agg output) | Mean TTFT | ITL median / mean |
| --- | --- | ---: | ---: | ---: | ---: |
| Triton | 1,024 → 256 | 945.1 (2164.0) | 26.79 (182.94) | 1.08 s | 64.7 / 89.2 ms |
| FA-RDNA2 four-head (recipe) | 1,024 → 256 | 864.0 (2131.6) | 25.80 (178.19) | 1.19 s | 68.7 / 92.9 ms |
| Triton | 16,384 → 512 | 591.3 (1449.3) | 5.05 (31.24) | 27.71 s | 552.8 / 423.6 ms |
| FA-RDNA2 four-head (recipe) | 16,384 → 512 | 512.2 (1313.7) | 5.72 (33.31) | 31.99 s | 554.8 / 418.6 ms |

Each cell completed 32 requests. Per-request prefill is mean input tokens
divided by mean TTFT; aggregate prefill estimates one eight-request wave from
its p99 TTFT. Per-request decode is the inverse of mean time per output token;
aggregate decode is measured output throughput over the full run. The two
prefill figures are estimates based on end-to-end latency, not isolated GPU
prefill timings.

These 256/512-output cells are draft-attention diagnostics, not the standard
1k/512 and 16k/1k workload used by the merged Flash-Next PRs. Their
speculative acceptance rates for the four-head tile were 46.85% and 46.65%;
all 64 benchmark requests completed without failure. Greedy, perplexity
(4.80), prefix, concurrency, and after-load probes passed, with no GPU faults.

The three-token FA-RDNA2 recipe also completed the standard c=1 cells on
HIP 6–9 (eight requests per cell, temperature 0):

| Input → output | Prefill tok/s/req (agg estimate) | Decode tok/s/req (agg output) | Mean TTFT | ITL median / mean |
| --- | ---: | ---: | ---: | ---: |
| 1,024 → 512 | 2208.9 (2133.5) | 71.59 (67.35) | 0.464 s | 32.5 / 32.6 ms |
| 16,384 → 1,024 | 2056.2 (2045.5) | 73.66 (46.85) | 7.97 s | 34.3 / 34.3 ms |

The standard-length, same-GPU c=8 comparison (32 requests per cell,
temperature 0, HIP 6–9) is:

| Speculative path | Input → output | Prefill tok/s/req (agg estimate) | Decode tok/s/req (agg output) | Mean TTFT | ITL median / mean |
| --- | --- | ---: | ---: | ---: | ---: |
| DFlash2, Triton | 1,024 → 512 | 965.7 (2114.3) | 32.30 (227.55) | 1.06 s | 65.4 / 78.5 ms |
| DFlash2, FA-RDNA2 four-head | 1,024 → 512 | 940.2 (2130.8) | 31.33 (222.47) | 1.09 s | 69.1 / 82.2 ms |
| DFlash2, FA-RDNA2 three tokens, interval 4 | 1,024 → 512 | 833.3 (2097.9) | 30.47 (220.24) | 1.23 s | 69.5 / 81.9 ms |
| DFlash2, FA-RDNA2 two draft tokens | 1,024 → 512 | 915.9 (2086.0) | 23.88 (163.91) | 1.12 s | 82.3 / 92.4 ms |
| Native MTP2, current branch (BF16 PLE) | 1,024 → 512 | 1045.3 (2206.8) | 32.86 (226.63) | 0.98 s | 53.7 / 63.3 ms |
| Native MTP2, merged PR #94 (INT4 PLE) | 1,024 → 512 | 1003.2 (2254.8) | 32.54 (228.01) | 1.02 s | 55.9 / 65.7 ms |
| DFlash2, Triton | 16,384 → 1,024 | 424.4 (933.1) | 6.17 (39.31) | 38.61 s | 551.0 / 394.3 ms |
| DFlash2, FA-RDNA2 four-head | 16,384 → 1,024 | 369.7 (760.0) | 5.46 (34.98) | 44.32 s | 553.2 / 404.2 ms |
| DFlash2, FA-RDNA2 three tokens, interval 4 | 16,384 → 1,024 | 624.4 (1525.8) | 11.84 (70.24) | 26.24 s | 71.5 / 202.0 ms |
| DFlash2, FA-RDNA2 two draft tokens | 16,384 → 1,024 | 895.8 (1963.5) | 12.10 (78.29) | 18.29 s | 85.4 / 179.3 ms |
| DFlash2, FA-RDNA2 two tokens, interval 4 | 16,384 → 1,024 | 778.4 (1914.9) | 12.41 (75.44) | 21.05 s | 85.1 / 173.5 ms |
| Native MTP2, current branch (BF16 PLE) | 16,384 → 1,024 | 952.3 (2059.5) | 14.79 (92.27) | 17.20 s | 55.7 / 156.7 ms |
| Native MTP2, merged PR #94 (INT4 PLE) | 16,384 → 1,024 | 1459.6 (3585.4) | 14.35 (96.63) | 11.23 s | 58.3 / 160.5 ms |

To isolate the drafter choice, a subsequent same-recipe A/B used
`flashnext-dflash2` for both arms, switching only the speculative config
between native MTP2 and BF16 DFlash2. Both used two draft tokens, the 24-row
capture ladder at c=8, the same AWQ target snapshot, BF16 PLE, MonoKernel,
FA-RDNA2 selection, TP4/EP4 on HIP 6–9, temperature 0, seed 12345, and
`--ignore-eos`. Each arm ran c=1 (eight requests) then c=8 (32 requests) at
1k/512 and 16k/1k. The dry-run commands and actual API arguments matched
after accounting for the speculative config and port:

| Drafter | Workload | Prefill tok/s/req (agg estimate) | Decode tok/s/req (agg output) | Mean TTFT | ITL median / mean |
| --- | --- | ---: | ---: | ---: | ---: |
| Native MTP2 | 1,024 → 512, c=1 | 2221.2 (2176.3) | 81.74 (76.27) | 0.46 s | 23.8 / 23.9 ms |
| DFlash2, two tokens | 1,024 → 512, c=1 | 2091.2 (1953.3) | 43.59 (41.92) | 0.49 s | 49.6 / 49.6 ms |
| Native MTP2 | 1,024 → 512, c=8 | 1012.4 (2193.3) | 32.30 (233.38) | 1.01 s | 53.9 / 64.2 ms |
| DFlash2, two tokens | 1,024 → 512, c=8 | 885.9 (2096.6) | 23.62 (172.25) | 1.16 s | 82.0 / 92.6 ms |
| Native MTP2 | 16,384 → 1,024, c=1 | 2111.3 (2095.1) | 96.45 (55.75) | 7.76 s | 24.3 / 24.3 ms |
| DFlash2, two tokens | 16,384 → 1,024, c=1 | 1999.2 (1986.3) | 41.50 (31.18) | 8.20 s | 51.1 / 51.1 ms |
| Native MTP2 | 16,384 → 1,024, c=8 | 1558.7 (5363.9) | 15.31 (102.59) | 10.51 s | 55.7 / 142.7 ms |
| DFlash2, two tokens | 16,384 → 1,024, c=8 | 1706.1 (7356.6) | 12.53 (87.32) | 9.60 s | 85.7 / 168.3 ms |

All paired benchmark requests completed. DFlash2's aggregate output was
45.0%, 26.2%, 44.1%, and 14.9% below native MTP2 in table order. The long
c=8 cells followed long c=1 cells with prefix caching enabled; native and
DFlash2 reported 13.6% and 15.5% cache hit rates by the end, respectively.
Their large aggregate prefill estimates and TTFT differences include cache
effects and do not establish a prefill-kernel advantage. The earlier cold c=8
runs likewise showed about a 15% long-context output gap between two-token
DFlash2 (78.29 tok/s) and native MTP2 (92.27 tok/s).

Native MTP2 passed its paired concurrency probe. The paired DFlash2 probe and
an isolated recheck each flagged one divergence after the same completed
haiku and generated `<|endoftext|>` while forcing continuation with
`ignore_eos=True`. Saved solo/concurrent tokens match through the end-of-text
token; a separate normal-EOS probe was not run. Greedy, perplexity, prefix,
and after-load probes passed, and no V620 compute fault was recorded. The
native arm's dmesg delta contained corrected PCIe AER on a separate W7800
at startup, not an amdgpu compute fault on HIP 6–9.

Merged PR #94 used the same target, TP4, four V620s on HIP 6–9, 32 requests
per c=8 cell, and these standard lengths. It used INT4 PLE; the current-branch
runs used BF16 PLE. Native MTP2 speculative acceptance at 16k was 65.3% on
this branch versus 66.0% in PR #94. The current branch retains earlier native
MTP2 decode speed; the DFlash2 long-context gap is specific to its
drafting/verification path. The native control's 16k mean TTFT was 17.20 s
versus PR #94's 11.23 s, but their medians were 8.70 and 9.00 s. The mean
difference comes from the slow tail (p99 63.64 versus 36.56 s), so the
prefill-rate estimates in the table do not establish a prefill-kernel
regression; they include queueing and the slow tail.

All standard-length c=8 benchmark requests completed, with no V620 compute
faults recorded during the runs. Triton and an earlier two-token FA-RDNA2 run
passed their concurrency probes; the later strict paired two-token run had the
post-end-of-text failures described above. The first three-token FA-RDNA2
probe had two strong output divergences despite passing greedy, perplexity,
prefix, and after-load checks. After a server reboot, its repeat probe passed
with zero strong failures across 48 checks. A fixed eight-prompt FA-RDNA2/Triton
comparison found no systematic high-margin wrong-token pattern; first
candidate differences were in both backends' top-five lists. The cause of the
server reboot remains unknown. At 16k/1k, the three-token FA-RDNA2 draft
accepted about 40.3% of speculative tokens versus about 47.7% for Triton.
Reducing to two draft tokens raised FA-RDNA2 acceptance to about 58.6% and
kept accepted output per target verification step nearly unchanged (2.17
versus 2.21 tokens). It also reduced the c=8 verification batch from 32 to 24
rows, restoring MonoKernel K1, and lifted aggregate output from 34.98 to
78.29 tok/s. At 1k/512, two tokens fell from 222.47 to 163.91 tok/s, so the
better depth depends on the workload. These are single runs and the 16k cell
has shown variance; repeat before treating small FA-RDNA2/Triton differences
as stable. An instrumented c=8 phase run with eight 16k/1k requests recorded
286 mixed 1024-token prefill/decode steps averaging 551.5 ms, versus 418
pure decode steps averaging 51.6 ms. Mixed target forward consumed about
517.7 ms per step;
draft work consumed 30.9 ms and the inter-step gap 1.5 ms. These groups
account for most of the run's 193.2-second wall time. Its absolute throughput
is not directly comparable to the 32-request matrix.

`PREFILL_INTERVAL=4` raised the three-token 16k/1k c=8 aggregate output from
34.98 to 70.24 tok/s and reduced mean TTFT from 44.32 to 26.24 s. It did
not improve 1k/512 c=8 (222.47 versus 220.24 tok/s) or the two-token 16k
configuration (78.29 versus 75.44 tok/s, with TTFT rising 18.29 to 21.05 s).
The recommended settings are therefore the recipe defaults for short
contexts, and `DFLASH_TOKENS=2` for the measured long-context workload.

Profiling the two-token path with `VLLM_RDNA_PHASE_TIMING=50` separates its
context preparation from draft graph replay. At 1k/512, steady c=1 steps
averaged 48.24 ms: target forward 18.94 ms and drafting 28.36 ms, including
2.79 ms context processing and 25.53 ms replay (200 sampled steps). At c=8,
250 pure-decode steps averaged 77.36 ms: target forward 43.78 ms and
drafting 31.94 ms, including 29.08 ms replay. Input preparation and metadata
were small. At 16k/1k c=8, pure-decode steps averaged 80.81 ms, while 69 mixed
prefill/decode steps averaged 547.02 ms, including 492.10 ms target forward
and 53.27 ms drafting. These bounded profiling cells used one c=8 wave,
not the 32-request throughput matrix above.

A separate eager diagnostic used finer GPU-event markers. The BF16 draft
LM-head GEMM consumed 9.98 ms at c=1 and 9.69 ms at c=8; local top-k took
0.07/0.09 ms, candidate gather 0.19/0.21 ms, and the selector 0.43/0.42 ms.
The five draft layers took about 15.01/18.03 ms, including 5.73/5.96 ms in
MLP blocks and 1.69/4.09 ms in attention. Thus the full-vocabulary BF16 head
is the largest individual draft stage; top-k and candidate communication
are small. The eager model is not a production throughput baseline. Its
model/head/selector/context totals agree approximately with the graph-mode
draft span. GPU-event spans can include stream idle time; the torch-profiler
traces on this runtime contained CPU events only.

The observed head shapes are BF16 `M=2/16, N=62080, K=2560` at c=1/c=8.
Those keys and the two-token query widths `M=3/6/12/24` were absent from the
initial 58 BF16 rows, which cover the three-token capture widths. Missing
rows used the rocBLAS heuristic. An isolated exact-shape comparison on HIP 6
(five warmups, 30 repetitions, same library hash) confirmed the head gap:
current lookup took 8.670/8.772 ms for M=2/16, the heuristic 8.680/8.772 ms,
and fresh scratch lookup 1.636/1.716 ms. The tuner selected
`Gemm_Rocblas_-456` for both. This identifies about 7 ms per draft step of
potential savings, subsequently tested in the serving A/B below.
The canonical profile was unchanged by this diagnostic. A subsequent offline
campaign tuned 36 missing spec2 keys independently on all four GPUs and
added them to the existing `tunableop/rocm7.14-rocblas5.5/` rank files. The
profile now has 1860 rows/rank (1766 FP16 + 94 BF16), with every previous row
preserved. All 144 isolated measurements improved by at least 2.354x
(median 3.417x); 36/36 lookup hits were verified on each GPU. See the
[measurement evidence](../../bench_results/2026-10-20_dflash2-spec2-tunableop/README.md).
A full same-boot serving A/B then completed all four standard cells with
eight c=1 or 32 c=8 requests per cell. Tuned aggregate output was 64.62 /
208.78 tok/s at 1k/512 c=1/c=8 and 43.35 / 85.60 at 16k/1k, versus 40.99 /
173.83 and 33.66 / 77.28 for the old profile: gains of 57.7%, 20.1%, 28.8%
and 10.8%. Median ITL fell 37.2%, 22.6%, 36.1% and 21.0%. Greedy, PPL
(4.81 old / 4.87 new), prefix, normal-EOS and after-load probes passed;
all eight cache resets passed and no GPU faults were recorded. The linked
evidence includes per-request/aggregate prefill and decode, TTFT, ITL,
acceptance and provenance. These are one paired run per cell. An earlier
interrupted pre-reboot run is excluded from this comparison.
Variable auxiliary-FC/mixed-prefill context widths are outside these 36
keys. A subsequent same-boot short-context depth control with this profile
measured 69.78/213.38 aggregate output tok/s at depth three, versus
64.62/208.78 at depth two (c=1/c=8). Depth two had lower median ITL
31.2/63.4 ms versus 32.7/69.6 ms, and c=8 TTFT 1.06 versus 1.16 s.
Depth three remains the short-context throughput default; depth two is an
option for lower streaming latency and the explicitly selected long-context setting.
The 40 depth-three requests and all probes passed (PPL 4.79, normal-EOS
0 failures/48 checks, no recorded GPU faults). These are single paired runs.

The fresh native MTP2 control used the same boot, source, expanded profile,
target, GPUs, two draft tokens and captures [3,6,12,24]. With a verified cache
reset before each cell, native aggregate output was 90.98/236.85 tok/s at
1k/512 c=1/c=8 and 57.15/91.92 at 16k/1k. Tuned DFlash2 was 29.0%, 11.9%,
24.1% and 6.9% slower, respectively. Native median ITL was 23.9/54.3/24.4/55.4 ms
versus DFlash2's 31.2/63.4/32.7/67.3 ms. All native 80 benchmark requests,
four cache resets and probes passed (PPL 4.79, normal-EOS 0 failures/48,
no recorded GPU faults). Native versus DFlash2 had no matching-prefix
premature stops; near-tie token/stopping differences remain. Native added
client `--save-detailed`; server arguments matched except drafter and port.
The linked evidence contains all four cells' full metrics and retained
request data. These single paired runs establish an improvement from tuning,
while native MTP2 remains faster than this external drafter.

Download the draft into the Hugging Face cache before serving (the launcher
defaults to offline mode), then launch with the target checkpoint as `MODEL`:

```bash
hf download incoai/Qwen3.8-Flash-Next-DFlash2
MODEL=/path/to/Qwen3.8-Flash-Next-AWQ-W4A16 \
VENV=/path/to/rocm-venv HIP_VISIBLE_DEVICES=6,7,8,9 \
  bash tools/rdna/serve_rdna.sh RECIPE=flashnext-dflash2
```

For the measured 16k/1k c=8 profile, set `DFLASH_TOKENS=2` in the caller
environment before invoking the same recipe. The recipe then also selects the
24-row verification capture ladder:

```bash
MODEL=/path/to/Qwen3.8-Flash-Next-AWQ-W4A16 \
VENV=/path/to/rocm-venv HIP_VISIBLE_DEVICES=6,7,8,9 DFLASH_TOKENS=2 \
  bash tools/rdna/serve_rdna.sh RECIPE=flashnext-dflash2
```

For a draft stored outside the default cache, override `SPEC_CONFIG` with a
JSON object whose `model` is its directory. Use
`"attention_backend":"TRITON_ATTN"` in that object for a draft-attention
comparison. Set `EXTRA_ARGS=` to compare without MonoKernel and use
`flashnext-mtp2` for a native MTP baseline. The checkpoint's
five target layer IDs select the completed zero-based layer outputs, averaged
over the HyperConnection streams to the model's native hidden width.

### Dynamic MTP graph capture

Target verification and draft prefill consume scheduled verification tokens;
subsequent autoregressive draft steps consume one token per request. Applying
the target schedule to those steps can generate negative capture widths and
fail `InputBatch.make_dummy` during graph-memory profiling.

With eight sequences, MTP=4 and schedule
`[[1,1,4],[2,2,2],[3,4,1],[5,256,0]]`, steady verification token totals
are 5, 6, 6, 8, 5, 6, 7, 8. A dense 1–8 ladder covers those shapes, but
does not cover large prefill or mixed batches. Bound uniform FULL captures
independently of a larger PIECEWISE ladder; keep mixed/varlen fallbacks.

**Capture coverage is not reliability certification.** Dynamic MTP also needs
accepted-state handoff and matching zero-draft PLE metadata at capture/replay.
The bounded-only image faulted under concurrency; do not omit those fixes.
For the tested TP8/eight-sequence schedule, the best concurrent ladder was
1–8 plus 64, 128, 256, 512, 1024, 1032 and 2048 rows (2.28–2.38 GiB/rank).
The 1–8-only alternative saves ~1 GiB/rank but loses concurrent decode speed.
All three passed correctness gates; 54 benchmark cells informed selection.
Revalidate prefix reuse, churn and repetition; this is not long-soak certification.
QSA ring alignment requirements remain independent of graph sizes.

### Attention

| Env | Default | Notes |
| --- | --- | --- |
| `VLLM_USE_RDNA2_FA` | 0 | 1 pins `RDNA_ATTN` (FA-RDNA2) on gfx10x when no backend is set. |
| `VLLM_FA_RDNA2_GQA_DECODE` | 0 (launcher `ATTN=fa`: 1) | GQA-grouped decode kernel for head_dim 256 and group sizes 2 to 8, used once rows × KV heads ≥ 4 (a TP4 27B rank: four decode, verify or mixed-batch rows). Bit-identical to the per-head kernel; 1.4x to 2.6x faster attention forward at four or more rows. Flash-Next's QSA layers never reach it. [Validation](fa-gqa-decode-validation-2026-11-11.md). |
| `VLLM_FA_RDNA2_GQA_MODE` | subgroup | GQA prefill mode. `subgroup` was measured faster than varlen/splitk. |
| `VLLM_FA_RDNA2_SPLIT_DECODE` | 1 | Split-K decode for MTP-verify and mixed batches (gated to ≤ 256 query×head rows). |
| `VLLM_FA_RDNA2_VERIFY_FULL_GRAPH` | 1 | Capture MTP-verify steps as FULL graphs (`UNIFORM_BATCH`). |
| `VLLM_FA_RDNA2_UNFUSED_PREFILL` | 0 (`27b-hi2-tp2*` recipes: 1) | 1 runs prefill chunks of head_dim 256 with fp16 KV as two rocBLAS GEMMs and an in-place softmax per query block instead of the flash kernel: 3.1x to 4.5x faster at kernel level on the 27B TP2 shape (3.4 to 3.6 vs 11 to 15 TFLOP/s), fp16 scores (2 to 3x the kernel's error). Opt-in; on in the `27b-hi2-tp2*` recipes (HI2 27B TP2: TTFT 16k/1k c=1 30.5 to 24.6 s, 32k/2k c=1 75.8 to 53.2 s, scoreboard arm `attn`); measured on that model only. [Doc](hi2-attn-prefill-2026-11-14.md). |
| `VLLM_FA_RDNA2_UNFUSED_PREFILL_MIN_Q` | 64 | Shortest query run that takes the GEMM path. |
| `VLLM_FA_RDNA2_UNFUSED_PREFILL_SCRATCH_MB` | 768 | Scratch bound per call (gathered K and V plus one score tile); a sequence that does not fit uses the flash kernel. |
| `VLLM_FA_RDNA2_UNFUSED_PREFILL_QBLOCK` | 512 | Most query rows per GEMM block. |
| `VLLM_RDNA_HIP_PREFILL_GEMM` | 0 (`qwen4-35b-mtp*`: 1) | gfx1030, fp16: every unquantized GEMM above 32 rows (and the LM head above its GEMV rows) runs `rdna_hint_flex_dense_gemm_rdna2` (no split-K) instead of rocBLAS, so a token's row is bit-equal at any batch size. Shapes the kernel cannot take (K not a multiple of 64, misaligned or over 2^30 elements) stay on rocBLAS. Qwen4-35B-A3B TP4: 16k/1k c=8 158.6 to 164.0 tok/s, TTFT 12.0 to 11.2 s, 1k c=8 297 to 305. Decode and MTP verify batches (up to 32 rows) keep the decode kernels: on them the dense kernel cost MTP=2 c=8 12 to 15 % ITL. With the flag, `rdna_gemm_smallm` is tried before a raised `VLLM_RDNA_GEMV_F16_MAX_M`. Read once at import. |
| `VLLM_RDNA_LM_HEAD_GEMV_MAX_M` | 8 (`27b-hi2-tp2*` recipes: 32) | Rows up to which the dense `gemv_f16_rdna2` kernel (it serves 1 to 32) takes the LM head on gfx10x; every other dense GEMM keeps 8 (or `VLLM_RDNA_GEMV_F16_MAX_M`; when set, this cap also holds below it). For an LM head with no TunableOp row (HI2 27B at TP=2) the rocBLAS fallback for 9 to 32 rows (MTP verify) was 10.4 ms at 12 rows; MTP=2 c=4 82.0 to 86.2 tok/s. 8 is the previous behaviour. |
| `VLLM_FARDNA2_ENABLE_SPEC_GATE`, `VLLM_FARDNA2_SPEC_VERIFY_Q_LEN` | 0, 3 | Legacy gate that rejects verify batches. Leave off. |
| `VLLM_USE_RDNA2_MLA` | 0 | HIP sparse-MLA decode (DeepSeek-V4) instead of Triton. |

### Linear GEMMs (W4A16 / W4A8 / dense fp16)

| Env | Default | Notes |
| --- | --- | --- |
| `VLLM_RDNA2_W4A8_SDOT4` | 0 | **Opt-in** (the `27b-awq` and `flashnext-mtp2` recipes set it to 1). int8-activation prefill GEMMs; decode stays W4A16. Dense from M ≥ 33 (27B AWQ: prefill +24–34 %, PPL 4.90 vs 4.94); MoE from 512 tokens (Flash-Next: prefill +14–17 %, PPL 4.84 vs 4.86). `tools/rdna/bench_moe_w4a8.py` A/Bs the MoE kernel. Re-measured on the 27B AWQ tree (2026-10-25, one boot, one knob changed, raw PASS): the fitted prefill cost falls from 0.94–1.15 to 0.70–0.93 ms/token, 16k c=1 prefill 860 → 1075 tok/s (TTFT 19.1 → 15.2 s), 16k c=8 aggregate output 42.5 → 52.3 tok/s (TTFT 48.8 → 34.4 s), paired PPL 4.94 → 4.91, greedy 3/3 on both sides. Flash-Next MTP2 serve A/B (2026-11-03, TP4, one boot per arm, pipelined QSA on both sides): solo TTFT 4k/16k 1.74/6.95 → 1.53/6.04 s, 16k c8 aggregate prefill 2,147 → 2,496 tok/s, decode ITL unchanged (c1 24.5, c6 44.5, c8 47.7 ms), PPL 4.83 → 4.86, probes 3/3, prefix PASS, concurrency PASS (35/48 greedy identical, 10 near-tie, 3 soft, 0 failing). The committed-default combination (SHIP = QSA + W4A8 + the harvested rows) reproduced 1.54/6.12 s at 4k/16k, PPL 4.81, probes 3/3, prefix PASS and concurrency PASS, and the decode-only ABBA against A0 read c1 24.5/24.9 vs 24.7/25.1 ms and c6 44.1/44.9 vs 46.0/46.6 ms — no decode cost. Flash-Next quality with noise floors ([w4a8-quality-2026-11-04.md](w4a8-quality-2026-11-04.md), `4a3db777ae`, two boots per side): W4A8 adds +0.0019 / +0.0028 nats/token of KL (docs / mix windows, 2048 tokens) and +0.3 pt of top-1 disagreement over the boot-to-boot floor, with no PPL or task-accuracy change (786 items, -0.3 pt [-1.3, +0.8]). The Flash-Next PPL pairs above come from the 261-token serve probe, which never reaches the 512-token MoE gate, so they compare W4A16 with W4A16 (six boots read 4.82–4.87). `--monokernel` accepts it: load only sets a flag on the same packed weights, K2 (<= 8 rows) and the modules (9–24 rows) stay W4A16 and the W4A8 GEMM runs from 512 tokens; the mono expert cache refuses it. |
| `VLLM_RDNA2_W4A16_RUNTIME_DISPATCH` | 0 | Choose decode/prefill kernel per call at run time (custom op) instead of at trace time. |
| `VLLM_RDNA_DENSE_INT8`, `_ONLY`, `_MIN_ROWS` | 0, 0, 64 | int8 weight-only shadow copies of dense fp16 projections for decode. Off in all recipes. In ONLY mode the prefill dequant it runs is `VLLM_RDNA_DENSE_INT8_DEQUANT_HIP` (next row). |
| `VLLM_RDNA_DENSE_INT8_DEQUANT_HIP` | 1 | gfx1030 HIP kernel `dequant_i8_f16_rdna2` (`csrc/rocm/dequant_i8_f16_rdna2.cu`) for the ONLY-mode prefill dequant, bit-identical to the `torch.mul` it replaces (int8 and fp16 promote to fp16, whose CUDA opmath type is float; the kernel's fp16 multiply rounds the exact 18-bit product once, the same value). It reads 16 int8 per thread and writes two 16-byte fp16 stores. `0` restores `torch.mul` for the rollback A/B; a non-contiguous weight, a scale that is not contiguous fp16, `K % 16 != 0`, a `weight_i8` whose `data_ptr` is not 16-byte aligned (the 16-byte load), a CPU tensor, a device outside gfx103x or a build without the op also keep `torch.mul`. One V620, cold-weight graph replay at the served per-rank pair (down 336×10240, up 10240×320, 24 int8 sets, 20 replays, `GPU_MAX_HW_QUEUES=4`): the two `dequant` launches are 98.8 µs per pair with `torch.mul` and 27.8 µs with the kernel (3.55×); five alternating processes of `dequant_bw_bench.py` read 99.4 → 30.1 µs, ranges 99.3–99.5 and 29.8–30.3. The harness prints logical GB/s (20,152,320 B of reads and writes over the pair time), not DRAM bandwidth: 725 GB/s is above the V620's 512 GB/s peak because the 12.8 MiB fp16 output is one persistent scratch per shape, so 20 replays keep it in the 128 MB Infinity Cache and the stores do not all reach DRAM. The pair time stands (both arms write that same buffer, and a 256-set run over 1.72 GB of int8 weights, past the cache, still reads 28.0 µs against 98.9); the honest reference is the harness's 1:2 read/write broadcast copy at 33.2 µs for the same logical traffic, which the kernel beats by 1.19×. A pure fp16 copy of the same bytes is 49.1 µs and the int8→fp16 cast alone 76.6 µs. Code object: 20 VGPR, 25 SGPR, 0 LDS, 0 spills, 0 scratch. `python tools/rdna/port_v031/dequant_bw_bench.py --arm dequant --replays 20` (or `hc_mix_crossover_bench.py --dequant-only --m 24`); 2026-11-28. |
| `VLLM_RDNA_DECODE_I8_MAX`, `VLLM_RDNA_HC_I8_MAX` | 32, 16 | Max batch rows (`M`) routed to native int8 HIP decode kernels (`gemv_i8_rdna2`, `rdna_se_*` up to 32; `rdna_gemv_act`/`rdna_hc_up_gate_mix` up to 16) when `VLLM_RDNA_DENSE_INT8=1`. Eliminates `dequant + rocBLAS FP16` fallback at `c=4..8` (`M=12, 24`); set `8` for A/B rollback. |
| `VLLM_RDNA_DENSE_W8A8_PREFILL`, `_MIN_ROWS` | 0, 64 | **Opt-in** native gfx1030 W8A8 `v_dot4c_i32_i8` prefill GEMM (`csrc/rocm/gemm_w8a8_i8_rdna2.cu`) consuming `VLLM_RDNA_DENSE_INT8=1` weights directly for `M >= 64` and `K % 64 == 0` instead of dequantizing to fp16 + rocBLAS (2.0–2.78× faster per GEMM, up to 65.7 TF/s). |
| `VLLM_RDNA_HC_W8A8_DOWN`, `VLLM_RDNA_HC_W8A8_UP` | 0, 0 | **Opt-in** native gfx1030 W8A8 `v_dot4c_i32_i8` hyper-connection prefill down (`gemm_w8a8_i8_rdna2` `D7_I8`) and fused silu+up+sigmoid+mix (`rdna_hc_up_gate_mix_prefill_i8`, 2.04× faster) consuming `weight_i8` shadows directly. With dense W8A8 + HC down on (`flashnext-w8a8-mtp2`), HC-up alone is worth +5.86 % / +6.31 % cold prefill at 4k/16k (16k TTFT -275 ms) for KL `0.03142 -> 0.05736` and top-1 `89.98 -> 86.98 %` against the exact path (PPL `8.2129 -> 8.2158`); `_UP=0` is the higher-fidelity setting. Dense W8A8 + exact HC-up beats dense-off + asym HC-up at 16k on both axes (`3547.8` vs `3226.3` tok/s, KL `0.03142` vs `0.05322`), so enable dense first, then asym HC-up. |
| `VLLM_RDNA_W8A8_ASYM`, `VLLM_RDNA_HC_W8A8_UP_ASYM` | 1, follows the first | Per-token int8 activation scale over the row `[min, max]` with a zero point (added back through the int8 weight column sum) instead of the symmetric `absmax / 127` rule. A one-sided activation — the HC silu output in particular — stops wasting half the int8 codes: per-GEMM relL2 −16 % (dense, HC down) and −52 % (HC up) on captured prefill inputs. Only the prefill activation quantizer and its epilogue change; weights, decode, and the W8A8 GEMM tiling are untouched. `0` restores the old symmetric rule. |
| `VLLM_RDNA_W8A8_ROT` | `full` | Orthogonal rotation of the HC-up prefill input and of its int8 weight shadow (`full`/`65`: sign-flipped `D*H64` + cross-block Householder across all `R/64` blocks; `64`: plain 64-wide Hadamard; `0`: off). The weight rotation is precomputed at load into a second int8 copy (+3.2 MB/layer; decode and every fallback keep the unrotated one), and the activation rotation runs inside `hc_silu_quant_k` (28 VGPR, 0 spills, GEMM time at parity). On 4x V620 with `lm_head` exempt: zero-calib `full` reads KL **0.03730** / top-1 **89.61 %** (PPL 8.1885 vs 8.1918 exact); with `VLLM_RDNA_W8A8_SHIFT`, KL **0.03486** / top-1 **90.17 %** at 3,561 tok/s 8k prefill, KV cache unchanged, decode bit-identical. |
| `VLLM_RDNA_W8A8_EXCLUDE` | `lm_head` | Comma-separated module-prefix substrings kept on the exact fp16 prefill path (`dequant + rocBLAS`) instead of W8A8 sdot4 (`0` or `none` disables). Evaluated inside the opaque custom ops so toggling it does not invalidate piecewise compile caches. Default `lm_head` removes direct logit-layer quantization on `prompt_logprobs` (KL `0.03579 -> 0.03428`, top-1 `89.32 -> 89.98 %`) with 0 % normal serving prefill cost. |
| `VLLM_RDNA_W8A8_SHIFT` | unset | Directory with the per-channel activation means `z_rank<r>.pt` of the W8A8 prefill inputs. `z` centres every activation row before int8 quantization (`x' = x - z`) and the exact term `z W^T` is folded into the layer bias, so only the quantizer changes: KL `0.03730 -> 0.03486`, top-1 `89.61 -> 90.17 %` (with `ROT=full` + `lm_head` exempt), no measurable prefill cost, decode unchanged. Capture once per checkpoint with `VLLM_RDNA_W8A8_CALIB=capture:<dir>` (12000 tokens, one boot; `VLLM_RDNA_W8A8_CALIB_TOKENS` sets the budget), then serve with this. Unset keeps the uncentred quantizer. |
| `RDNA_HINT_FLEX_GEMV` | unset = `v1` (`27b-hi2-tp2*` recipes: `auto`) | HI2 (`rdna_hint_flex`) decode GEMV at 2 to 48 rows. `auto` = v2 from M = 2 (v1 at M = 1), `v2` = v2 at every M (batch-invariant, about 3% slower at c=1); `auto` is not batch-invariant (an fp16 ulp in a logit between M = 1 and M >= 2). HI2 27B TP2 c=8: 92.5 to 117.8 tok/s. Read once per process; the values are exact and case-sensitive, anything else is v1. [Doc](rdna-hint-flex-weights.md). |
| `RDNA_HINT_FLEX_FUSE_SILU` | 0 (`27b-hi2-tp2*` recipes: 1) | Folds the SiluAndMul of an MLP into the activation transform of the HI2 `down_proj` (one launch less per MLP; HI2 kernels in F16 mode, MLPs without an expert gate). Bit-identical to the unfused path (unit tests). Empty or `0` is off; **any other value, `false` included, is on.** [Doc](rdna-hint-flex-weights.md). |
| `RDNA_HINT_FLEX_PREFILL_GEMM` | unset = rocBLAS (`27b-hi2-tp2*` recipes: `hip`) | `hip` runs the dequantized prefill GEMM of HI2 layers above M = 48 on the dense HIP kernel where its dispatch table beats rocBLAS (microbenchmark 1.09 to 1.12x over tuned rocBLAS at M = 2048; scoreboard arm `final2-a2` against `final-a2`: 16k/1k c=8 x1.15, 1k/512 c=8 x1.07, TTFT 16k/1k c=1 21.81 to 20.45 s); `hip-notail` pads a short tail to a whole tile row instead of running it apart; `rocblas`, `off`, `0` or empty keep rocBLAS, any other value raises at model build. [Doc](hi2-prefill-gemm2-2026-11-15.md), [guide](hi2-27b-tp2-serving.md). |
| `VLLM_DISABLED_KERNELS` | — | Upstream registry: e.g. `RDNA2W4A16LinearKernel` to fall back to Triton/Exllama. |

### MoE

| Env | Default | Notes |
| --- | --- | --- |
| `VLLM_RDNA2_MOE_FP32_ACCUM` | 0 | 0 = packed-fp16 CAS epilogue (faster). 1 = fp32 scratch: lower rounding error, but the fp32 adds are still made in arrival order, so 1 is **not** deterministic. On Flash-Next TP4, identical sequential requests differ about as much with 1 as with 0 (within-boot KL 0.008–0.020 nats/token, [w4a8-quality-2026-11-04.md](w4a8-quality-2026-11-04.md#nondeterminism-of-identical-requests)). Use `VLLM_RDNA2_MOE_DETERMINISTIC` for reproducible output. |
| `VLLM_RDNA2_MOE_DETERMINISTIC` | 0 | 1 = run-to-run deterministic routed MoE in `_rdna2_fused_moe` (compressed-tensors RDNA2 method). W4A8 steps store one row per (token, expert) and add them with `moe_sum` in fixed order; W4A16 steps accumulate in Q32 fixed point. W4A8 needs `VLLM_RDNA_W4A8_KBLOCK=-1`, otherwise those steps fall back to W4A16. It also makes the radix top-k behind QSA (`top_k_per_row_decode`/`_prefill`, used above 2048 tokens of context) keep the lowest columns among exactly tied scores at the cut instead of the first threads to reach an atomic (`csrc/sampler_deterministic.cu`). The launcher reads the variable once, at its first launch, so set it before the process starts; the gfx950 device-length-aware kernels are not covered. Kernel cost of the top-k part, knob on against off: 3–24 % faster on QSA-like scores; on tie-heavy rows at 1–24 rows up to +37 % (worst call +20 µs). The knob-off kernels are byte-identical to the unmodified ones. On `flashnext-mtp2` TP4 (2026-11-04, one boot per arm), 32/32 repeated prompt-logprob requests are bit-identical (0/32 without it). Cost: ITL +0.8 % at 16k c1 and +0.4–1.3 % at 1k c8; prefill and TTFT unchanged within noise (that run predates the top-k part). The routed-MoE epilogue was the only run-dependent op of the prefill step; see [determinism-2026-11-04.md](determinism-2026-11-04.md). |
| `VLLM_RDNA2_MOE_BSM_LARGE`, `_BSM_MIN_TOKENS` | 8, 512 | Prefill tile width (rows) and the token count where it kicks in. 0 keeps the decode tile. |
| `VLLM_RDNA2_MOE_TILE8_MIN_TOKENS` | 4096 | Live compressed-tensors MoE path (Qwen4-Exp geometry: hidden 2560, intermediate 640, 128/512 experts, top-10, fp16): token count from which the 8-row tile replaces the 4-row one. A 2048-token prefill chunk never reaches 4096, so MAXBAT 2048 serves tile 4. The 2026-10-23 HIP 2-5 A/B at 1024 measured c1 prefill +4 % and TTFT -4 %, c8 neutral (`bench_results/2026-10-22-mtp-mono-efficiency/micro-wna16/tile-threshold-hip25-2026-10-23`). Log line `tile8 prefill active` confirms it. A 2026-11-03 TP4 Flash-Next MTP2 arm with 1024 (the W4A8 v2 recipe) was a clear loss: c1 2,090 vs 2,440 tok/s/req, 16k c8 2,228 vs 2,507; 4096 stands. |
| `VLLM_RDNA2_W4A8_MOE_MIN_TOKENS` | 384 | Minimum token count for `_rdna2_fused_moe` to dispatch to the W4A8 `sdot4` MoE GEMM when `VLLM_RDNA2_W4A8_SDOT4=1` (registered in `vllm/envs.py`, excluded from compile-cache hashing). On V620 Flash-Next (`grp=128`, 48 layers, `fused_silu_mul=True`), `M <= 320` is tied within `±1–2%` and stays on exact W4A16, while W4A8 jumps `+16%` at `M=448`, `+19%` at `M=512`, and `+25%` at `M=1024`. |
| `VLLM_RDNA_MTP_MOE_QUANT` | `w4a16` | Load-time quantization of unquantized FP16 MTP MoE experts on RDNA2 (registered in `vllm/envs.py`, excluded from compile-cache hashing). `w4a16` packs symmetric `uint4b8` (`group_size=32`) for `moe_gptq_gemm_rdna2`, cutting MTP MoE VRAM `1.17 -> 0.34 GiB/rank` and accelerating MTP MoE 2.0–3.1× with zero acceptance loss; `none` keeps FP16 experts. |
| `VLLM_ROCM_MOE_SKINNY`, `_MAX_M` | 1, 8 | Wave-per-row skinny GEMV for **Triton WNA16** MoE weights only (max 16). Not used by the shuffled RDNA2 MoE path. |
| `VLLM_RDNA_MOE_RESIDENT`, `_SKINNY` | 0 | Keep RDNA2 W4A16 MoE weights in the native shuffled layout. Disables W4A8 MoE. |
| `VLLM_RDNA_MOE_PLACEMENT` | unset | Opt-in static expert-to-rank placement for expert parallelism: a `<placement.json>` written by `tools/rdna/prof/moe_placement.py --out` from a `VLLM_RDNA_MOE_HIST_DIR` capture. Only `expert_map` changes, so the weight loader puts each global expert in its new local slot and neither the checkpoint nor any kernel changes; a layer missing from the file, or a rank whose list is not exactly `num_experts / ep_size` long, keeps the linear placement. Score the file first (`moe_placement.py` prints the held-out imbalance fraction) — a file that is worse than linear on its own capture is not worth booting. Measured 2026-11-03 on 4x V620 TP4 Flash-Next MTP2 (linear vs static placement, same tree, W4A8 v2 recipe): prefill within noise — 2,435 vs 2,407 tok/s/req at c1, 2,524 vs 2,512 at c6, 2,507 vs 2,500 at 16k c8; TTFT 14.57 vs 15.10 s (inside the 0.7 s spread of the two identical-config control boots), decode ITL within 0.6 ms. So the shipped default stays linear; the option remains for captures where the imbalance fraction is clearly worse than 1. The capture covered 48 decoder layers; the MTP layer (`mtp.layers.48`) stays linear by design. |
| `VLLM_RDNA_FUSED_SE` | 1 | Fused shared-expert path (Qwen2/3-MoE family). |
| `VLLM_RDNA_SE_DECODE_MAX` | 32 | Largest token count the fused shared-expert kernels take (fp16 weights; int8 shadows stay at 8). MTP2 verify batches are 18-24 tokens: 9 kernels per call became 2 (gate computed in-kernel). 0 = off (A/B). |
| `VLLM_RDNA_SE_TILE_MIN` | 9 | From this token count up (fp16 weights, within `VLLM_RDNA_SE_DECODE_MAX`) the shared-expert gate_up runs as one ticketed split-K tile GEMM with the silu*mul in its epilogue and the expert gate in an extra tile (`rdna_se_gate_up_tile`) instead of `se_gate_up_silu_k`, whose one-wave-per-output-pair blocks each re-read all M activation rows (161 waves at TP4; 46 us at M=24). Cold-weight graph replay of the whole shared expert (gate_up + down), us per call at M = 9, 12, 16, 18, 24, 32: 25.4, 33.5, 37.2, 42.4, 50.1, 67.8 -> 18.6, 19.1, 19.9, 21.8, 22.7, 31.6; the gate_up kernel alone at M=24 45.6-50.1 -> 9.7 us. rocprofv3 of a TP4 `flashnext-mtp2` decode step (6 decoders + a 16k prefill, 49 calls per step): the gate_up kernel 2.26 -> 0.60 ms. Below 9 rows the wave kernel stays faster (4.6-5.9 vs ~9.6 us). 0 keeps the wave kernel for every M (A/B). |

### Hybrid models (GDN, conv1d, Qwen4Exp hyper-connection, QSA, PLE conv)

| Env | Default | Notes |
| --- | --- | --- |
| `VLLM_GDN_DECODE_RDNA2` | 1 | HIP GDN decode. |
| `VLLM_GDN_HIP_PREFILL` | 1 | HIP GDN prefill chain (prep/solve-WY/delta-h/o). On by default since the 2026-10-15 kernel rewrites; faster than Triton at every served shape. |
| `VLLM_RDNA_GDN_OPAQUE` | 1 | Whole GDN layer as one opaque op. 0 keeps the projections in the compiled graph. |
| `VLLM_GDN_STRIDED_INPUTS` | 1 | RDNA2 GDN spec-verify reads q/k/v, a/b and z in place at their token strides (views into the conv output and the projections) and writes `core_attn_out` directly: drops the cat + 3 copies, two `a`/`b` copies, the z copy and the output copy per layer. 0 restores the copies (A/B). Needs `VLLM_GDN_DECODE_RDNA2=1` and the opaque layer. |
| `VLLM_RDNA_GDN_DECODE_INPLACE` | 0 (`27b-hi2-tp2*` recipes: 1) | gfx10x fp16 GDN decode of a pure non-speculative batch runs on the paged conv/ssm state in place: no per-layer state arenas (the gather before and the scatter after every decode, 9 launches per layer; ~0.65 GiB per rank at HI2 TP=2 not allocated), no `core_attn_out` zero fill, no `b`/`a`/`z` copies. 13 (c=1) or 16 (c>=2) launches per GDN layer become 3. Only with the HIP GDN decode and strided inputs on, an fp16 model and no LeapQuant state (either conv update: both skip the null block); otherwise it logs one warning and keeps the arenas. Bit-exact against the arena path on the unit harness (`docs/rdna2/hi2-gdn-glue-2026-11-15.md`). HI2 27B TP2 (scoreboard arm `gdnglue`): 1k/512 c=1 33.0 to 37.1 tok/s, `Model loading took` 7.46 to 6.79 GiB. |
| `VLLM_CAUSAL_CONV1D_RDNA2_FWD`, `_UPDATE` | 1 | HIP causal conv1d (32-token Z-chunked prefill + spec update). Enabled (`1`) in `flashnext-mtp2` / `flashnext-w8a8-mtp2/4`; `0` in `27b-hi2-tp2*` (for `VLLM_RDNA_GDN_DECODE_INPLACE=1`) and `27b-awq`. |
| `VLLM_CAUSAL_CONV1D_RDNA2_SPEC_STATE` | 0 | Let HIP causal conv1d run on an MTP-sized conv state (`width - 1 + num_spec`), reading/writing only the first `width - 1` columns. Enabled (`1`) in `flashnext-mtp2` / `flashnext-w8a8-mtp2/4`. |
| `VLLM_RDNA_FUSED_HC` | 1 | Fused hyper-connection decode (Flash-Next). |
| `VLLM_RDNA_HC_PREFILL_FUSED` | 2 | HC prefill: 0 torch+Triton, 1 fused mix kernel, 2 split-K HIP down + fused kernel. |
| `VLLM_RDNA_HC_PAD_M` | 64 | Pad HC row counts to the 64-step grid that has TunableOp rows. 0 disables (and loses ~60 ms per 512-token mixed step). |
| `VLLM_RDNA_HC_DOWN_TARGET`, `_SPLITS` | 72, 0 | HC prefill down GEMM (M >= 256): `_TARGET` is the block count the split-K plan aims for (blocks = 3 x ceil(M / 128) x K slices); `_SPLITS` > 0 forces the K slice count. At M = 2048 the default plan gives 96 blocks on 72 CUs. Read on every call (sweeps in one process); unset keeps the shipped plan. |
| `VLLM_RDNA_HC_PREFILL_HIP` | 1 | HIP hyper-connection prefill. On by default (end-to-end verified). |
| `VLLM_RDNA_SMALLM_GEMM_MAX_BYTES` | 0 (`flashnext-mtp2`: 4194304) | gfx10x decode GEMMs of 9-32 rows whose weight is at most this many bytes (MoE router, GDN `in_proj_ba`, QSA projections) run as one ticketed split-K kernel (`rdna_gemm_smallm`, the HC down-projection kernel with an fp16 output) instead of rocBLAS's GSU kernel plus reduction kernel. 0 keeps rocBLAS. Cold-weight graph replay at M=24: router 512x2560 32.6 -> 23.0 us, `in_proj_ba` 24x2560 14.3 -> 6.6 us, 640x2560 38.5 -> 27.3 us, 320x2560 31.0 -> 11.7 us. End to end (TP4 `flashnext-mtp2`, together with the HC down-tile retune): ITL p50 at 1k/512 c=8 51.8 -> 50.6 ms, 16k/1024 c=8 53.8 -> 51.7 ms, c=6 47.9 -> 47.0 ms, c=1 23.8 -> 23.7 ms; prefill tok/s and TTFT unchanged. Off elsewhere until each recipe has an end-to-end cell. |
| `VLLM_RDNA_GEMMA_NORM_HIP` | 1 | The RDNA `GemmaRMSNorm` opaque op runs one HIP kernel (`gemma_rms_norm`) on fp16 input, contiguous or a row-strided view: the scale `(1 + w)` is rounded to fp16 inside the kernel, replacing the fp16->fp32 cast, the add, the fp32->fp16 cast and the `_C.rms_norm` launch (4 kernels per call; 28 calls per Flash-Next decode step: 24 QSA indexer q/k norms of N = 128 and 4 MTP head norms). Same fp32 math and single rounding as `_C.rms_norm`; only the order of the sum of squares differs (0.000-0.004 % of the elements flip one fp16 ulp on N = 128..10240). A paired per-token logprob run (kernel on vs off, 4534 prompt tokens) gives dNLL -0.002 +- 0.002. rocprofv3 of a TP4 `flashnext-mtp2` decode step: 1823 -> 1739 kernels (28 calls x 3 prep kernels). End to end with `VLLM_RDNA_SE_TILE_MIN` (1k/512 and 16k/1024 cells): ITL p50 c=8 50.6 -> 48.2 ms, c=6 47.0 -> 45.0 ms, c=1 23.7 -> 23.5 ms, 16k c=8 51.7 -> 49.4 ms; prefill tok/s and TTFT unchanged. Views whose leading dims do not merge into one row stride (a `[T, heads, D]` slice) and non-fp16 inputs keep the eager path. 0 restores it (A/B). |
| `VLLM_RDNA_MOE_ROUTE_HIP` | 1 | `_rdna2_fused_moe` batches of at most 1024 routed entries (tokens x top-k; fp16 activations, int32 ids, at most 1024 experts, no routed accumulator) run `rdna_moe_route_zero`: one launch builds the expert-sorted token ids, the per-block expert ids and the padded count, and zeroes the two fp16 atomic accumulators (gate_up scratch and layer output). It replaces `moe_align_block_size` (align kernel plus count-and-sort kernel) and the two `zero_()` fills: 4 launches -> 1 per layer, 144 fewer per Flash-Next decode step. Block 0 routes; inside an expert the tokens keep their flat index (the old kernel's order was atomic arrival), the other blocks zero. The per-layer decode scratch is sized from the MoE config (largest cudagraph capture size x top-k, at most 1024 rows; 240 rows for `flashnext-mtp2`, was 128), so captured graphs take no scratch from the allocator; an eager step above it allocates per call. Cold-weight graph replay of 48 chained layers, us per layer old chain -> one op at M = 1 / 3 / 6 / 12 / 24 / 32: 13.1 -> 3.7, 13.1 -> 3.9, 13.1 -> 4.0, 13.4 -> 4.5, 13.4 -> 5.1, 13.4 -> 6.2. rocprofv3 of M = 24 decode steps (TP4 `flashnext-mtp2`, 6 decoders, one rank): 1739 -> 1595 kernels, profiled step period median 49.6 -> 47.7 ms (the shared-expert tile alone: 49.0). End to end, this knob together with `VLLM_RDNA_SE_DOWN_TILE` and `VLLM_GDN_SPEC_ROW_SLICE` at 0 against 1 in one tree (`GPU_MAX_HW_QUEUES=4`): ITL p50 c=1 23.4 -> 23.0 ms, c=8 48.3 -> 47.6, 16k c=8 49.7 -> 48.9; prefill tok/s within 1 %. 0 restores the old chain (A/B). |
| `VLLM_RDNA_EPLB_STATS_DIR` | unset = off | Lean expert-parallel load counters (phase 0 of [`eplb-lean-design-2026-11-16.md`](eplb-lean-design-2026-11-16.md)). Non-empty turns them on and names the output directory; every rank writes `eplb_stats-rank<R>-pid<P>.npz` (`eplb-stats/1`, read by `python -m tools.rdna.eplb.summary`). Per MoE layer and per rank of the placement in force: distinct experts touched per step (`T`, what decode time follows) and routed pairs (`P`, what prefill follows), per-expert totals, a ring of the newest per-call records with an id hash that must agree across ranks. One extra CTA of the routing launch (`rdna_moe_route_zero_stats`) counts while CTA 0 routes, so no extra launch on the fused path; calls above 1024 routed entries, the deterministic accumulator path and the resident skinny kernel take one extra small launch (`rdna_eplb_stats`). Cumulative device counters, drained off the hot path every `VLLM_RDNA_EPLB_STATS_INTERVAL_S` seconds (30). Options: `VLLM_RDNA_EPLB_STATS_RING` (records, 262144 = 32 MiB per rank, 0 = none), `VLLM_RDNA_EPLB_STATS_HIST` (prefill histograms kept per layer, 0), `VLLM_RDNA_EPLB_STATS_EVERY` (count every N-th call, a power of two, 1), `VLLM_RDNA_EPLB_STATS_DECODE_MAX` (largest decode call in rows, 192), `VLLM_RDNA_EPLB_STATS_KERNEL` (`auto`/`hip`/`torch`; `torch` is the reference formulation, about 60 tiny kernels per call, not for serving). The Flash-Next `--monokernel` K2 stands down while on (its top-k is not observable); the expert-offload cache path is not counted. Off = the only cost is one `is not None` test per MoE call. |
| `VLLM_RDNA_EPLB` | 0 | **No speedup measured, soak still owed (two server runs: no fault, no eviction, no added stall; counters cost about +0.9 % ITL at c=1).** Online expert rebalancing for the expert-parallel RDNA2 W4A16 / W4A8 MoE ([`eplb-online-2026-11-17.md`](eplb-online-2026-11-17.md)). 1 switches the load counters on (no snapshot files unless `VLLM_RDNA_EPLB_STATS_DIR` is set) and lets rank 0 plan swaps of experts between ranks in a helper process; a swap moves in 64 KiB chunks, one all-reduce per step, and commits in place at a step boundary after a checksum vote. Every collective is scheduled by the step counter; in the multi-rank simulation a rank-local failure switches the balancer off on all ranks at the same step and keeps the placement. Sub-knobs: `VLLM_RDNA_EPLB_MAILBOX_STEPS` (256), `_CHUNK_KB` (64), `_CHUNK_EVERY` (1), `_DECISION_STEPS` (4096), `_MAX_SWAPS` (32), `_OBJECTIVE` (`touch`), `_CHAOS` (0; N random swaps per decision, qualification only). Needs expert parallelism over the TP group and one pipeline stage; the mono K2 kernel stands down while it is on. |
| `VLLM_RDNA_SE_DOWN_TILE` | 1 | With the shared-expert tile path (`VLLM_RDNA_SE_TILE_MIN`) the down projection of 9-32 rows runs `rdna_se_down_tile` instead of `se_down_gated_k` (one wave per output row, K = I = 160 reduced across lanes with M accumulators per row, so the wave reductions dominate): the `rdna_gemm_smallm` split-K GEMM (16 x 8 threads of 4 rows x 3 columns, one K slice, 54 blocks at H = 2560) with the expert-gate multiply as its epilogue (`SeArgs::row_scale`). fp16 weights with `I % 32 == 0`, `H % 4 == 0` only (int8 shared experts keep the wave kernel). Cold-weight graph replay of 48 chained layers, us per layer wave -> tile at M = 9 / 12 / 18 / 24 / 32: 7.9 -> 5.7, 8.6 -> 5.7, 11.7 -> 5.8, 13.1 -> 5.8, 23.5 -> 5.8. Narrower tiles (one or two columns per thread, 80-160 blocks) and K splits of up to 16 slices measured 6.0-8.5 us at M = 24. rocprofv3 of a TP4 `flashnext-mtp2` decode step: `se_down_gated_k` 15.5 us median x 48 -> `gemm_tn_splitk_k` 5.4-5.8 us in the same slot, launch count unchanged. 0 restores the wave kernel (A/B). |
| `VLLM_GDN_SPEC_ROW_SLICE` | 1 | Mixed GDN steps (speculative decodes plus a prefill chunk in one batch) take the two request groups as row ranges instead of gathering them. The metadata builder records `spec_token_start` / `non_spec_token_start` when the spec and the non-spec requests each form one contiguous run of the batch (the model runner orders decodes ahead of prefills; a non-spec decode between spec decodes breaks the run), and `_forward_core` slices views for the conv input and the a/b gates and merges the outputs with slice assignments. That removes 6 `index_select` and 2 `index_copy_` launches per GDN layer. rocprofv3 of TP4 `flashnext-mtp2` mixed steps (16k injector over 6 decoders, median of 5-6 steps on one rank): 3141 -> 2997 kernels; the 288 gather and scatter kernels cost 2.27 ms, the 144 copy kernels that appear 0.88 ms, so -1.4 ms of ~474 ms of kernel time per mixed step, below the step-to-step spread (the eager attribution run of the baseline tree counted 360 index launches in a mixed step whose glue kernels of all families summed to 12.3 ms of ~490 ms on one rank). Interleaved batches and single-group batches keep the index path. 0 keeps it always (A/B). |
| `VLLM_RDNA_PLE_CONV_HIP` | 0 | Opt-in HIP PLE dilated short-conv; not end-to-end verified. |
| `VLLM_RDNA_QSA_HIP` | 1 | HIP QSA path. On by default: faster than Triton at all nine served shapes. |
| `VLLM_RDNA_QSA_BLOCK_N`, `_SPLITS` | 32, auto | HIP QSA sparse attention: key tile (16, 32, or 64 for head_dim <= 128; head_dim 256 clamps to 32) and split-K count (auto: 1 split above 512 row x kv-head programs). Read on every call. 32 stays the shipped tile; 16 halves the staged K/V LDS tile (39 -> ~22 KB at head_dim 256). |
| `VLLM_RDNA_QSA_PIPE` | 1 | Software-pipelined HIP QSA kernel: the next K/V tile is loaded while the current one is multiplied, the softmax update stays in registers. Same math and per-split fp16 roundings as the legacy kernel (identical mean abs error at equal split counts against an fp64 reference). With it on, the split count comes from a cost model (`waves x (3.5 + 2.0 x tiles per split) + 8 us`, 72 resident slots, a larger split has to win by 3 %, at least `ceil(tiles / 64)` splits) instead of the legacy ladder, which over-splits the faster kernel at decode row counts. Micro-bench, one V620, graph of 20 launches, ctx 16384, topk 2048, 6 heads / 1 kv head: 3 rows 32.1 -> 15.1 us, 24 rows 155-165 -> 62.7-63.8 us, 2048 rows 9.07-9.16 -> 4.65-4.69 ms per call. Default on since 2026-11-03 (serve A/B, 4x V620, TP4 Flash-Next MTP2, hwq 2, one boot per arm, same tree): solo TTFT 4k 1.86 -> 1.74 s, 16k 7.48 -> 6.95 s; 1k/512 prefill 2033 -> 2119 tok/s/req at c=1, 994 -> 1071 at c=6, 808 -> 825 at c=8; 16k/1k c=8 888 -> 1005 tok/s/req (aggregate 2033 -> 2147) and TTFT 18.5 -> 16.3 s; decode ITL 22.9/43.5/47.4 -> 22.7/42.8/45.9 ms (16k c8 48.1 -> 46.8). PPL 4.82 -> 4.83, probes 3/3, prefix cache PASS, 0 faults. Greedy agreement under churn: 34/48 identical, 13 near-tie, 1 flip inside a degenerate special-token loop where the churned run's own top-2 gap is 0.20 nats (the churn-vs-solo logit shift there is 0.5-0.7 nats with the legacy kernel too). `VLLM_RDNA_QSA_PIPE=0` restores the legacy kernel. Decode-only ABBA on 2026-11-03 (`A0 / SHIP / SHIP / A0`, c1 + c6, one boot per arm): c1 24.7/25.1 -> 24.5/24.9 ms and c6 46.0/46.6 -> 44.1/44.9 ms, so no decode-ITL cost; the earlier 22.7 ms c1 reading was box drift. Read on every call. |
| `VLLM_RDNA_GDN_DH_PIPE` | 1 | Latency-hiding variants of the HIP GDN prefill `delta_h` kernel (promoted to default `1` on gfx1030; `0` restores the unpipelined kernel). 1 = 32-wide V tile (bit-exact against 0, `862 → 493 µs × 36 = −13.28 ms/2048-tok chunk` on 4× V620), 2 = 64-wide, 3 and 4 = pair-interleaved k tile. Stages k/w/u/v_new in 16-byte pieces with next-chunk loads in flight, DPP k-reduction, and 16-byte LDS-staged `v_new` stores; unaligned inputs fall back to 0. Read on every call. `tests/kernels/quantization/test_gdn_prefill_delta_h_rdna2.py` holds the bitwise test. |
| `VLLM_RDNA_W4A8_KBLOCK`, `VLLM_RDNA2_W4A8_BLOCK_M` | 8, -1 | **On in `flashnext-mtp2`.** v2 of the W4A8 MoE GEMM (`moe_w4a8_gemm_kernel_v2`, the 3.2 ms/layer kernel behind W4A8 prefill at 2048 tokens). `KBLOCK` unset or 0 keeps the shipped kernel; a positive value selects v2 with that many K positions per block (whole weight groups; 256 is the shipped blocking), -1 puts the whole K range in one block, capped so the A window fits 32 KiB of LDS. v2 stores the A window interleaved `[chunk][row]` in LDS (120 VGPRs at tile 8 with scalar `readfirstlane` `a_sum`/`a_scale` loads, 0 spills), writes the output with plain stores when a block owns it (one K block and no top-k reduce: the w13 GEMM at tile 8 with `KBLOCK=-1`), and otherwise issues a row group's CAS loops together. `VLLM_RDNA2_W4A8_BLOCK_M` forces the MoE tile rows (4, 8 or 16) for W4A8 calls. `VLLM_RDNA_W4A8_NTILE` (v2 only) sizes the block's N range (128-1,024, multiple of 128; unset auto-selects 640 on plain-store `N=1280` for an exact `2 × 640` W1 split and 1,024 otherwise, avoiding tail-wave waste on W1 without slowing batched-CAS W2). |
| `VLLM_RDNA_W4A8_FUSED_SILU` | 1 | Fuses `silu_and_mul` + group-32 int8 activation quantization strictly over active local EP rows (`moe_w4a8_silu_quant_active_kernel`) for W4A8 MoE W2 prefill on gfx10x (`csrc/rocm/moe_w4a8_rdna2.cu`). Skips ~75 % unmapped rows under EP=4 and eliminates the intermediate fp16 activation round-trip (`150.6 → 47.5 µs`, 3.17×, bit-exact `maxdiff=0.0`, 56 VGPR, 0 spills). `0` restores the unfused `silu_and_mul` + full-row quantizer. |
| `VLLM_RDNA_HC_COMBINE_QUANT` | 1 | Fuses HyperConnection prefill `combine + RMSNorm + W8A8 int8 activation quant` (`hc_combine_norm_quant_rdna2`) and feeds `gemm_w8a8_i8_prequant_act_rdna2` directly (eliminating 95 quant launches + 3.84 GB/chunk fp16 reads; `maxdiff=0.0`, ~98.8 % GDDR6 BW). Also fuses the contiguous `inj_out` copy inside `hc_silu_quant_k`. `0` restores separate combine+norm and GEMM quantize launches. |
| `VLLM_RDNA_QSA_DENSE_CAUSAL` | 1 | Uses `qsa_dense_causal_paged_attention_rdna2` (`BQ=4, BN=16`, `v_dot2`, 126 VGPR, 29.7 KiB LDS, 0 spills) for QSA prefill steps where `max_seq_len <= topk` (exact dense causal attention on chunk 0 / ≤ 2k prompts; `3.68 → 1.54 ms`, 2.39×, `maxdiff=6.1e-5`). `0` restores the sparse kernel for ≤ 2k prefill. |
| `VLLM_RDNA_QSA_MQA_PREFILL` | 1 | Uses 2D register-tiled `mqa_prefill_k` (`BM=64, BN=64`, 128 VGPR, 0 spills, 2 WGs/CU) in `paged_mqa_logits_decode_rdna2` for prefill batches (`rows >= 64`, `D=128`, `H=4`, fp16; `3.07×` at 16k, `maxdiff=2.6e-8`). `0` restores the 1D decode indexer kernel for prefill. |
| `VLLM_RDNA_MTP_PREFILL_PRUNE` | 1 | Prunes dead MTP Layer 0 prefill rows on gfx10x (`num_mtp_layers=1`): updates KV/indexer caches for all tokens while running MTP QSA/MLP only on the final token per sequence needed for draft head prediction (0 rows on intermediate chunks, 1 row/req on final chunk; bit-exact). `0` runs MTP Layer 0 on all prefill tokens. |
| `VLLM_RDNA_ALL_HIP` | 1 | Umbrella for the RDNA2 HIP kernel set: worker/sampler, top-k/top-p masking, QSA metadata, MTP conv1d + GDN spec-verify, unquantized MoE, vision pos-embed. Default on since 2026-10-16; set 0 to fall back to the pre-port Triton kernels. With it set the Triton audit shows zero launches and decode is ~99 vs ~89 tok/s (V620, TP4, MTP-2). Independent of the per-op flags above. |
| `VLLM_RDNA_MROPE_BLOCK` | auto | HIP M-RoPE block size. `auto` = one block per token, striding the rotary index across the block; `1` restores the one-thread-per-token launch, which at decode (3 tokens) runs 3 threads and makes the kernel ~50x slower (494 vs 10 us, gfx1030). |

### All-reduce (TP over PCIe)

| Env | Default | Notes |
| --- | --- | --- |
| `VLLM_RDNA_AR` | 0 (recipes 1) | RDNA one-shot push all-reduce for small messages, RCCL above. Check the log for `rdna_ar: … active` and no `rdna_ar: disabled`. |
| `VLLM_RDNA_AR_MAX_KB`, `_ONESHOT_KB` | 64, 64 | One-shot size gate; RCCL above. The effective gate is the smaller of the two, so set both (two-shot was removed). Isolated 4-rank sweep: one-shot beats RCCL up to about 384 KB (92 KB 2.0x, 256 KB 1.3x, 512 KB 0.84x). `flashnext-mtp2` sets 256 (MTP2 verify batches are 77-123 KB; 1k/512 c=8 agg 224/225 vs 217/207 tok/s ABBA). The other recipes stay at 64 until measured. |
| `VLLM_RDNA_AR_ALGO` | auto | Ignored: two-shot was removed, so `twoshot` only logs one warning and the one-shot gate applies. |
| `VLLM_RDNA_AR_BLOCKS`, `_PACE` | auto, 0 | Block cap and pacing. |
| `VLLM_RDNA_AR_WAIT_MS` | 600000 | How long the one-shot waits for a peer that has not reached the collective (host stall, JIT, GPU queues evicted by the driver) before a sticky abort fails the step with `rdna_ar wedged`. The default is past the engine's 300 s execute timeout, so a late rank is waited out and a dead one ends the engine through that timeout. A peer that announced but whose write never landed aborts after 10 s whatever this is, and only that case writes the `rdna_ar_wedged` marker (RCCL on later boots). Waits still in progress are logged from 10 s on, every 30 s, naming the rank the others wait for, and each rank logs evictions of its own GPU queues of 1 s or more (KFD `evicted_ms`). Was 120000 before 2026-11-04; see `docs/rdna2/rdna-ar-wedge-2026-11-04.md`. |
| `VLLM_RDNA_AR_VEC` | 1 | `0` = scalar all-reduce finisher and the pre-2026-11-02 launch widths (16/32 blocks above 8 KB). The default sums the staged slices with 16-byte loads and launches 4/6/32 blocks at <= 8/<= 32/> 32 KB; results are bit-equal either way. A/B and rollback knob; see `docs/rdna2/allreduce-vector-finisher-2026-11-02.md`. |
| `VLLM_FORCE_CUSTOM_ALL_REDUCE` | 0 | Stock custom AR past the XGMI gates. **Keep 0**: it has crashed the host (PCI SERR). |
| `NCCL_P2P_LEVEL=pxb`, `NCCL_PROTO=Simple`, `RCCL_P2P_NET_DISABLE=1`, `RCCL_P2P_BATCH_ENABLE=1`, `RCCL_MSCCL_ENABLE=0` | | RCCL settings for RDNA PCIe. LL/LL128 can deadlock. |
| `GPU_MAX_HW_QUEUES` | launcher 2; five Flash-Next recipes 4 | Launch-environment HIP queue count (`rdna_launcher_common.sh` defaults to 2). `flashnext`, `flashnext-exl3`, `flashnext-mtp0`, `flashnext-dflash2` and, since 2026-11-06, `flashnext-mtp2` override to 4. `flashnext-mtp2` ran at 2 after an ABBA of 2026-11-02 (16k/1k c=8 TTFT mean 20.0 → 17.7 s, decode −3 to −6 %); a 2026-11-05 unpaired run at 4 (tree `5b8d1e5570`) showed ITL p50 −7.1 / −5.5 / −3.9 % at c=1 / 6 / 8 and asked for a new ABBA. That ABBA (2026-11-06, [hwq-abba-2026-11-06.md](hwq-abba-2026-11-06.md); TP4 on HIP 6-9, one fresh boot per arm, order 2 / 4 / 4 / 2, tree `c6b1ff354e`, greedy, identical seeds, 20/20 cells with 0 ms KFD eviction) gave ITL median −6.6 / −4.5 / −4.2 % at 1k c=1 / 6 / 8 and −6.9 / −4.7 % at 16k c=1 / 8, each beyond the 2-vs-2 / 4-vs-4 spread; TTFT and the prefill aggregate stayed within spread; probes, PPL (4.81-4.86) and the concurrency probe passed in all four boots; no `Runlist is getting oversubscribed` dmesg line; 5 KFD compute queues per worker at 4 (3 at 2). `--monokernel` raises the workers to 4 as well (persistent kernel; at 2, queue sharing skews TP ranks). Not a client setting. |

### Scheduler

| Env | Default | Notes |
| --- | --- | --- |
| `VLLM_RDNA_DECODE_STALL_MS` | 0 | Legacy RDNA fallback for `--decode-stall-budget-ms` (prefer CLI flag or launcher `DECODE_STALL_MS`). Evaluated at config-check time on RDNA, excluded from compile-cache hashing. Dense TP=4 `27b-exl3`: 250 (max decode gap during 16k prefill 2672 → 320 ms, −8 % c=8 output). `flashnext-w8a8-mtp4` defaults to `DECODE_STALL_MS=285`, `DECODE_SHARE=0.20`, and `CG_PREFILL_SIZES` up to `1056` (unlocking `ctx=1024` at `c=8` while keeping `c=1..6` interactive); off at TP=2 and in `27b-awq`. |
| `VLLM_RDNA_DECODE_SHARE` | 0 | Legacy RDNA fallback for `--decode-time-share` (prefer CLI flag or launcher `DECODE_SHARE`). Evaluated independently of `VLLM_RDNA_DECODE_STALL_MS`. |
| `VLLM_DECODE_STALL_MAX_OVERHEAD` | 0.0 | Legacy RDNA fallback for `--decode-stall-max-overhead` (prefer CLI flag or launcher `DECODE_STALL_MAX_OVERHEAD`). `0.0` disables the efficiency floor so the latency budget is strictly honored; positive values floor the chunk at `a / (max_overhead * slope)`. |
| `VLLM_DECODE_STALL_FIT_ALL` | auto | Legacy RDNA fallback for `--decode-stall-fit-all` / `--no-decode-stall-fit-all` (prefer CLI flag or launcher `DECODE_STALL_FIT_ALL`). Fit step cost on all prefill steps (dense default) or mixed steps only (MoE default). |

### Pipeline parallel (3 or 4 cards)

Flash-Next has nothing that divides by 3 (heads, experts, `moe_intermediate`),
so three cards means PP=3 at TP=1. Recipes `flashnext-pp3` (MTP0) and
`flashnext-pp3-mtp2` follow
[alanoo81/flashnext-v620-pp3](https://github.com/alanoo81/flashnext-v620-pp3):
text-only, 262K, KV sized from free memory, int4 PLE.

- **Step budget vs the Mamba block.** With prefix caching in `align` mode the
  block is 2048 tokens and prefill chunks are whole blocks. When decode tokens
  share the step, `MAXBAT` must exceed the block by the decode tokens of a full
  batch, or admission stalls (16K c=4 at MTP2: 3 running + 1 waiting at 2048,
  4 running at 2112). PP3 MTP2: `MAXBAT=2112` (2048 + 4 seqs × 3). TP2×PP2
  MTP2 at 8 seqs: `MAXBAT=4096`. Sub-block chunks are not an option (they
  poison the prefix cache, upstream #43559).
- **Decode cadence.** Each request decodes every `pp_size` steps, so per-request
  decode at c>1 drops; MTP pays off up to ~4 streams, MTP0 above.
- **Memory.** Vision does not fit next to stage 0's layers (text-only), dense
  INT8 must be `ONLY` mode. The W4A16 MTP drafter checkpoint
  (`tools/rdna/quant_mtp_experts.py`) is required for MTP K2; compatible
  attention HyperConnections can use opt-in MTP K1 without it. Under PP the
  drafter shares the last stage's target embedding and `lm_head` (CPU
  placeholders until shared). On 30 GB V620s a full 262K request at MTP2
  needs `GMEM=0.975`
  (0.95 caps the length at ~188K); 32 GB cards fit it at 0.95.
- **Partition.** 16,16,16 for MTP0; 17,17,14 for MTP2 (the drafter sits on the
  last stage). PLE layers must stay on stage 0.

Measured on 3× / 4× V620 (int4 PLE, F&P, `--temperature 0`, 2026-10-13):

| Config | Cell | Prefill tok/s/req (agg) | Decode tok/s/req (agg out) | TTFT | ITL med |
| --- | --- | --- | --- | --- | --- |
| PP3 MTP0 (`flashnext-pp3`, KV 398K tok) | 1k/512 c=1 | 842 (835) | 38.4 (35.2) | 1.22 s | 26.1 ms |
| | 1k/512 c=8 | 204 (1078) | 9.0 (66.3) | 5.01 s | 106 ms |
| | 16k/1k c=1 | 1848 (1811) | 38.0 (28.6) | 8.87 s | 26.4 ms |
| | 16k/1k c=8 | 771 (1589) | 7.7 (53.3) | 21.3 s | 63.4 ms |
| PP3 MTP2 (`flashnext-pp3-mtp2`, KV 268K tok) | 1k/512 c=1 | 845 (842) | 57.7 (50.8) | 1.21 s | 36.3 ms |
| | 1k/512 c=4 | 535 (847) | 12.4 (46.1) | 1.92 s | 120 ms |
| | 16k/1k c=1 | 1866 (1839) | 70.9 (44.1) | 8.78 s | 37.0 ms |
| | 16k/1k c=4 | 1071 (3088) | 10.1 (34.7) | 15.3 s | 122 ms |
| TP2×PP2 MTP2 (`flashnext-mtp2 TP=2 PP=2 MAXBAT=4096`) | 1k/512 c=1 | 1496 (1453) | 52.6 (49.2) | 0.68 s | 37.8 ms |
| | 1k/512 c=8 | 565 (1309) | 13.7 (100.5) | 1.81 s | 141 ms |
| | 16k/1k c=1 | 2199 (2189) | 54.8 (39.2) | 7.45 s | 38.1 ms |
| | 16k/1k c=8 | 1055 (2399) | 8.6 (59.8) | 15.5 s | 132 ms |

On four cards TP=4 MTP2 decodes faster (16k c=1 76–87 tok/s, 16k c=8 ITL
~62 ms) while TP2×PP2 has higher aggregate prefill at 16k c=8 (2399 vs
1050–1350 tok/s). PP2's concurrency gate shows the known prompt-1 near-tie
flip. Raw runs: infrastructure `bench_results/2026-10-13_pp3-mtp2/` and
`2026-10-13_bundle-final-ab/` (TP4).

### PLE table (Flash-Next)

| Mode | Env | Host RAM peak | Notes |
| --- | --- | ---: | --- |
| `PLE=bf16` | (none) | ~160 GB | Upstream pinned BF16 table. |
| `PLE=int4` | `VLLM_PLE_QUANT_DIR=<ples_int4>` | ~90 GB | INT4 table in pinned RAM, dequantized in the lookup. |
| `PLE=int4-disk` | + `VLLM_PLE_CPU_OFFLOAD=1` | ~45 GB | CPU sidecar serves mmapped shards (page cache). Set `VLLM_PLE_OFFLOAD_READY_TIMEOUT=3600` (default 600 s) and `expandable_segments:False`. |

All three are validated with MTP0/MTP2 under agentic load at speed parity.
Tables come from `primitive-ai/Qwen3.8-Flash-Next-PLE-quant` (only `ples_int4`
is wired). `PLE_OFFLOAD_DOORBELL` (1) and `PLE_OFFLOAD_PREFAULT` (1) are
sidecar internals; leave them on.

### EXL3

`VLLM_EXL3_FOLDED_CACHE=<dir>` caches folded fp16 weights across loads.
`VLLM_EXL3_MEMORY_MODE` (`full`|`packed`), `VLLM_EXL3_M_MAX` (64),
`VLLM_EXL3_FUSED_PROJECT` (1), `VLLM_EXL3_PREFILL_DECODE` (1),
`VLLM_EXL3_GEMM_V3` (1), `VLLM_EXL3_V3_BLOCK_K` (0) and `VLLM_EXL3_HADAMARD`
(`both`) select kernel variants. `VLLM_EXL3_DEQUANT_ALL=1` forces the fp16
path (correctness A/B only).

### Other

- `VLLM_USE_BREAKABLE_CUDAGRAPH`: unset means the engine decides
  (`VllmConfig._maybe_enable_breakable_cudagraph`); an explicit `0` or `1`
  always wins. On RDNA it turns the feature on for the architectures
  `DeepseekV41ForCausalLM`, `HYV4ForCausalLM` / `HYV4MTPModel`,
  `Qwen3_5ForCausalLM` / `Qwen3_5MoeForCausalLM` (their GDN prefill chain
  stays eager) and `Inkling2LoopForConditionalGeneration`, and for
  `--monokernel` with an expert cache (`rocm_mono_decode.expert_cache_slots`).
  Whether a Qwen3.8 checkpoint is covered depends on the architecture string in
  its `config.json`; the recipes `dsv4-flash` and `full` set `=1` themselves.
  See `default_breakable_cudagraph_architectures` in `vllm/config/vllm.py`.
- `VLLM_HIPPIHX`, `_LIB`, `_CODE_OBJECT`: route ops through a prebuilt hippihx
  V1 library when its plan is ready.
- `VLLM_NO_PARTIAL_HASH=1`: disable partial-block prefix hits (debugging).
- `VLLM_RDNA_GEMMA_RESIDUAL_DIRECT` (0; `27b-hi2-tp2*` recipes: 1): a `GemmaRMSNorm` with a
  residual (gfx10x, fp16, 2-D) reads a cached fp16 scale and runs the in-place fused
  add-norm: 6 launches become 1 per call, 128 calls per step on the HI2 27B (about -1.95 ms
  at c=1, 33.0 to 35.3 tok/s). Global for every `GemmaRMSNorm` in the process and guarded
  only for Qwen3.5 / Qwen3.8 (`qwen3_next`, `qwen3_5`, MTP drafters): do not set it for
  gemma, gemma2, gemma3, rnj1 or interns2_mobius.
  [Doc](hi2-residual-direct-2026-11-15.md).

### Diagnostics (off by default; slow, do not bench with them)

NaN tracing: `VLLM_{LAYER,MOE,HC,GDN,PLE}_NAN_DEBUG`, `VLLM_RDNA2_MOE_DEBUG_NAN`.
Kernel launch logs: `VLLM_RDNA2_W4A8_DEBUG`, `VLLM_RDNA2_W4A8_MOE_DEBUG`,
`VLLM_RDNA2_PREFILL_DEBUG`, `VLLM_QSA_RDNA2_DEBUG`, `VLLM_CONV1D_DEBUG`,
`VLLM_EXL3_DEBUG`, `VLLM_EXL3_HADAMARD_DBG`, `VLLM_PAGED_MQA_DEBUG_OOB`.
Cache/scheduler traces: `VLLM_DEBUG_PREFIX_HIT`, `VLLM_TRACE_PREFIX_CACHE`.
MoE routing capture: `VLLM_RDNA_MOE_HIST_DIR=<dir>` (+ `VLLM_RDNA_MOE_HIST_MIN_TOKENS`,
default 512) makes rank 0 write per-layer expert counts of every prefill-sized MoE
call to `<dir>/moe_routing_hist.jsonl` (one device sync per call: capture runs
only). `tools/rdna/prof/moe_placement.py` scores static expert-to-rank placements
on it.
Timing: `VLLM_RDNA_PHASE_TIMING=<every N steps>` (+ `VLLM_RDNA_OP_TIMING=1|2`),
`VLLM_RDNA_SYNC_DEBUG`. PLE sidecar:
`PLE_OFFLOAD_DEBUG_{HOPS,TRACE,DELAY_MS}`, `PLE_OFFLOAD_FUSED_CHECK`.
GPU profiling: the launchers set `ROCPROFILER_REGISTER_ENABLED=0`, so the HIP/HSA
runtimes never register with rocprofiler (no tool init, no queue interception)
while serving. Set `ROCPROFILER_REGISTER_ENABLED=1` for torch-profiler or
rocprofv3 GPU traces.

## TunableOp

gfx1030 GEMMs run on rocBLAS (hipBLASLt is off: `TORCH_BLAS_PREFER_HIPBLASLT=0`,
`PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED=0`). TunableOp replaces rocBLAS's heuristic
pick with a measured solver per exact GEMM shape `(op, M, N, K)`. Tuned rows
run ~15 % faster than the heuristic, and much faster on skinny shapes.

**What ships**: `tunableop/<profile>/tunableop_results{0..3}.csv` (one file per
rank) plus `tunableop/profiles.json`. Solver IDs only mean something to the
rocBLAS build that produced them, so one folder per build:
`rocm7.14-rocblas5.5` is the canonical serving profile and covers Flash-Next
MTP0/2 (including mixed-step and padded HC shapes), the DFlash2 BF16 draft,
27B AWQ (W4A8 0/1), 27B EXL3, Qwen3.6-35B-A3B GPTQ and DeepSeek-V4-Flash.
Keep every row for a build in that one folder; do not start parallel row sets.

**How it is consumed**: the launcher sources `tools/rdna2_028/tunableop_env.sh`,
which hashes the loaded `librocblas.so.5`. It then picks the profile whose
`lib_sha256[:12]` matches and sets `PYTORCH_TUNABLEOP_ENABLED=1`, `TUNING=0`
(lookup only) and `PYTORCH_TUNABLEOP_FILENAME` at those rows.
`TUNABLEOP_PROFILE=<name>` forces a profile and fails the launch on a hash
mismatch. If no profile matches, it falls back to
`$HOME/.cache/tunableop/tunableop_results.csv`. Look for
`TunableOp profile … auto-selected` in the log. **Never** point rows at `/tmp`
or the run CWD.

`TUNABLEOP_PREFER=<name>` is the soft form: it applies only when that profile is
registered for the loaded library's hash, else the launcher warns and
auto-selects. Recipes `27b-hi2-tp2` and `27b-hi2-tp2-mtp2` set it to the opt-in derived profile
`rocm7.14-rocblas5.5-hi2-27b-tp2` (the canonical rows plus the 27B HI2 TP=2 prefill
rows, `docs/rdna2/hi2-27b-tunableop-2026-11-15.md`); `TUNABLEOP_PREFER=` (empty)
gives the canonical rows. The helper also logs the rows per rank file
(`TunableOp rows per rank ...`).

A shape without a row silently runs the heuristic. Shapes change when you
change `MAXBAT`, `BLOCK_SIZE` (chunk alignment), MTP, TP or the model. The
HC pad (`VLLM_RDNA_HC_PAD_M`) exists to keep mixed steps on tuned rows.

**Generating rows** (service stopped, GPUs exclusive, everything under a
persistent work dir):

1. **Census.** Serve the target workloads with
   `PYTORCH_TUNABLEOP_UNTUNED_FILENAME=<work>/untuned%d.csv` (lookup still on)
   to record shapes that have no row. Not `_RECORD_UNTUNED_*`; see
   `tools/rdna2_028/probe_record_untuned.py`.
2. **Tune.** `PHASE=tune tools/rdna2_028/tunableop_rows_pipeline.sh` (driver
   `tune_prod_shapes.py --mode tune`) tunes each shape on every rank into
   `<WORK>/scratch/`. It also adds the M ≤ 8 decode shapes of every (N, K)
   seen.
3. **Measure + curate.** `PHASE=measure` times each shape three ways (heuristic,
   current rows, new rows). `curate_tunableop_rows.py` keeps the fastest per
   shape, drops rows slower than the heuristic, and omits `Default` rows.
4. **Merge and prove.** Merge into `tunableop/<profile>/`, update
   `rows_per_rank` in `profiles.json`, and run `verify_tunableop_lookup.py
   --rows <file>` to show each shipped row is actually hit. Then rerun the
   serve A/B: tuning can change reduction order, so check correctness gates
   as well as speed.

For a new rocBLAS build (or gfx11), make a new profile folder with its own
`lib_sha256` and run the full census → tune → curate → merge campaign.
`tunableop/README.md` has the per-profile provenance details.

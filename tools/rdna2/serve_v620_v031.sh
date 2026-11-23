#!/usr/bin/env bash
# V620 production serve on the v0.31 tree (upstream/rdna_extras), 4x gfx1030, TP4/EP4.
#
# This is the pre-v0.31 tools/rdna2/serve_v620_stable.sh adapted to the new launcher
# (tools/rdna/serve_rdna.sh + tools/rdna/recipes/*.env). The recipe supplies the
# validated operating point; only the model identity, PLE mode, port and the API
# surface are overridden here.
#
#   bash tools/rdna2/serve_v620_v031.sh            # foreground
#   bash tools/rdna2/serve_v620_v031.sh --dry-run  # PRINT=1, print plan only
#
# Deltas vs the old stable launcher (deliberate, follow the upstream recipe):
#   MTP=3 probabilistic -> MTP=2 greedy + use_local_argmax_reduction
#     (use_local_argmax_reduction is required on TP=4; the launcher's MTP path
#      emits it. Override MTP=<n> to change; probabilistic needs EXTRA_ARGS.)
#   auto KV (gmem 0.93 -> 8.55 GiB) -> explicit KV from the recipe (3.75 GiB)
#   --kernel-config {"moe_backend":"triton"} dropped: the v0.31 default is "auto",
#     which selects the RDNA2 W4A16 MoE oracle.
#
# Rollback: tag pre-v031-sync-20261011 (branch backup/rdna_extras-pre-v031-20261011).
set -euo pipefail

repo=/home/wsantos/work/vllm-rdna

# --- host runtime (unchanged from the pre-v0.31 launcher) ---
export ROCM_SDK_ROOT=/opt/rocm/core-10.0
export LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# Patched ROCr build: required on this host (ROCm 10 libs + PM4 wait workarounds).
# The 7.14-era ROCr in ~/work/rocr-fix/rocm-systems must NOT be preloaded.
export LD_PRELOAD=/home/wsantos/work/rocr-fix/rocr-10/build/rocr/lib/libhsa-runtime64.so.1
export HSA_PM4_WAIT_RETRY_MS=5000 HSA_PM4_WAIT_MAX_RETRIES=1000000
# HSA_ENABLE_SDMA / HSA_ENABLE_PEER_SDMA: both left at the recipe's defaults (SDMA=0,
# PEER_SDMA unset). TESTED 2026-10-11 on the AEL-fixed ROCr -- 3 arms (SDMA=0; SDMA=1;
# SDMA=1+PEER_SDMA=1), fresh restart each, 5x dp_bench + 3x zero-cache prefill-only per arm:
#   zero-cache prefill   med 1784 / 1778 / 1786 t/s     all within +-0.5%
#   dp_bench prefill     med 17131 / 16977 / 17024 t/s  all within +-0.5%
#   dp_bench decode      med 113.3 / 113.4 / 113.3 t/s  equal
#   idle CPU, dmesg faults, KV cache, greedy "391"      equal
# SDMA=1 IS engaged (4 KFD type=1 queues; =0 has none) and makes D2H 3.5x faster
# (8.0 -> 28.0 GB/s, i.e. the PCIe 4.0 x16 limit) -- but D2H is not a bottleneck for this
# workload, and H2D/D2D/P2P bandwidth is unchanged. So: no serving benefit.
# HSA_ENABLE_PEER_SDMA=1 is a NO-OP: enable_peer_sdma() is only ever compared against
# SDMA_DISABLE, and this box is PCIe-only (hive_id=0) so use_p2p_engines can never be true.
# Queue layout and H2D/D2H/D2D/P2P bandwidth are byte-identical with or without it.
# Kept at the frozen 0. See notebook page vllm-rdna-sdma-engine.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export FORWARDED_ALLOW_IPS=127.0.0.1,10.0.0.15
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 VLLM_ENGINE_READY_TIMEOUT_S=3600

# Warm Triton cache is safe to reuse (keyed by kernel source+options). The
# inductor/compile caches get a fresh root: they are not keyed by vllm source,
# so a tree switch must not reuse pre-v0.31 compiled artifacts.
export TRITON_CACHE_DIR=$repo/.cache/triton
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$repo/.cache/vllm-v031}
export TORCHINDUCTOR_CACHE_DIR=$repo/.cache/inductor-v031
export TORCH_EXTENSIONS_DIR=$repo/.cache/extensions

# Forward-path knobs REQUIRED for correct output on this AutoRound (INC) checkpoint.
# Measured 2026-10-11: with the v0.31 recipe defaults (all 0) the model emits
# repetition loops and PPL 40.45 ("17*23" -> "43"); with these set, PPL 4.84 and
# correct answers. See .pi/migration/ROLLBACK-PRE-V031.md / notebook page
# vllm-rdna-upstream-v031-migration. Exported before the launcher runs, so they
# win over the recipe values.
# VLLM_RDNA_DENSE_INT8_ONLY is read with os.getenv() by rdna_dense_int8.only_mode(),
# NOT through vllm/envs.py -- so vLLM logs a cosmetic "Unknown vLLM environment
# variable" warning but ONLY is ACTIVE: make_shadow() replaces the fp16 dense weight
# with a 0-element placeholder, so the int8 shadow is the only resident copy.
# Scope (module docstring): GDN/QSA projections, router, shared expert,
# hyper-connections, lm_head + embeddings. It does NOT touch the routed experts.
# Env-overridable so an A/B can flip them without editing this file (defaults unchanged):
#   VLLM_RDNA_DENSE_INT8=0 VLLM_RDNA_DENSE_INT8_ONLY=0 bash tools/rdna2/serve_v620_stable.sh
export VLLM_RDNA_DENSE_INT8=${VLLM_RDNA_DENSE_INT8:-1}
export VLLM_RDNA_DENSE_INT8_ONLY=${VLLM_RDNA_DENSE_INT8_ONLY:-1}
# VLLM_RDNA_DENSE_GEMV is removed upstream (gfx1030 FP16 decode uses gemv_f16_rdna2
# unconditionally); setting it is now a hard error in validate_environ.
export VLLM_RDNA_MOE_RESIDENT=${VLLM_RDNA_MOE_RESIDENT:-1}
export VLLM_RDNA_MOE_RESIDENT_SKINNY=${VLLM_RDNA_MOE_RESIDENT_SKINNY:-1}
# Adaptive prefill scheduling (v0.31 only; the pre-v0.31 tree did not ship it).
# Live-tunes (long_prefill_token_threshold, prefill_schedule_interval) from the static
# baseline (lpt=0, ivl=1): it only intervenes when a decoder's own rate falls below
# VLLM_RDNA_DYN_FLOOR_TPS (5 t/s default), holding a chunk cap and/or a cadence
# interval up to VLLM_RDNA_DYN_IVL_MAX (8). Read at controller construction -> needs a
# restart; anything other than "1" leaves the static path. Watch for "[dyn-prefill] LEARN"
# lines (every ~15 s) to see what it decided.
export VLLM_RDNA_DYNAMIC_PREFILL=${VLLM_RDNA_DYNAMIC_PREFILL:-1}
# Fine interval ratchet. MEASURED 2026-10-11: no effect on this box. It only claws
# back IVL_STEP (0.5) per dwell window while the shape branch re-raises the interval
# to the ceiling, so it walks 8.0->7.5->7.0->6.5 and gets reset to 8.0 each time.
# A/B (same harness, fresh restart each arm, 4 rounds x 2 concurrent ~22.8k-token
# prompts + a decoder in flight) was statistically identical: first-token
# mean/p50/max 7.46/2.11/26.60 s (off) vs 7.48/2.14/26.59 s (on); cold prefill
# 4.09/4.06 vs 4.10/4.09 s; prefill 2960 vs 2958 t/s. Kept only as a record; the
# lever that actually sets the prefill stretch is VLLM_RDNA_DYN_IVL_MAX (ceiling).
export VLLM_RDNA_DYN_IVL_FINE=1
# Bound the cadence stretch instead: at the default ceiling of 8 a prefill is
# admitted only every 8th step (in-chunk waits to 52 s were observed), so a ceiling
# of 2 caps the worst case at 2x at a hopefully small floor cost. Uncomment to try:
# export VLLM_RDNA_DYN_IVL_MAX=2

DEFAULT_EXTRA_ARGS='--served-model-name active qwen3.8-flash-next qwen38-flash-next --tool-call-parser qwen3_xml --chat-template /home/wsantos/work/froggeric_chat_template-v22.5.jinja --default-chat-template-kwargs {"enable_thinking":true,"reasoning_effort":"medium","preserve_thinking":true} --override-generation-config {"temperature":1.0,"top_p":0.95,"top_k":20,"max_new_tokens":65536} --disable-access-log-for-endpoints /metrics'
args=(
  RECIPE=flashnext-mtp2
  VENV="$repo/.venv"
  MODEL="${MODEL:-$repo/models/qwen38-flash-next}"
  PLE="${PLE:-int4-disk}"
  PLE_QUANT_DIR="${PLE_QUANT_DIR:-/home/wsantos/work/vllm-rdna2-qwen/models/qwen38-flash-next-ple/ples_int4}"
  PORT="${PORT:-8000}"
  HOST=0.0.0.0
  SERVED_NAME="${SERVED_NAME:-active}"
  # 2.00x concurrency at 262144 tokens/request. Bytes/token ~15,084, so this is
  # ~530k tokens; the measured free VRAM (6.38 GiB/GPU after capture) leaves
  # ~3.4 GiB slack. Recipe default is 4026531840 (1.02x).
  KV="${KV:-8000000000}"
  # recipe FEATURES + the pre-v0.31 agentic surface (tool choice, reasoning, usage details)
  # mamba-align dropped: v0.34 says --mamba-cache-mode is deprecated and has no effect
  # (Mamba prefix caching follows --enable-prefix-caching).
  FEATURES="expert-parallel prefix-caching vision-cap auto-tool reasoning prompt-tokens-details"
  LIMIT_MM_PER_PROMPT='{"image":255,"video":32}'
  MM_PROCESSOR_KWARGS='{"max_pixels":1638400}'
  # EXTRA_ARGS is whitespace-split, so no spaces inside the JSON values.
  EXTRA_ARGS="${EXTRA_ARGS:-$DEFAULT_EXTRA_ARGS}"
)

if [[ ${1:-} == --dry-run ]]; then
  exec bash "$repo/tools/rdna/serve_rdna.sh" PRINT=1 "${args[@]}"
fi
exec bash "$repo/tools/rdna/serve_rdna.sh" "${args[@]}"

#!/usr/bin/env bash
# Frozen deployment env for the V620 serving stack on this box
# (4x Radeon PRO V620, gfx1030, host ROCm 10.0, TP4/EP4 + MTP2).
#
#   bash tools/rdna2/serve_v620_stable.sh            # foreground
#   bash tools/rdna2/serve_v620_stable.sh --dry-run  # print the resolved command only
#   setsid nohup bash tools/rdna2/serve_v620_stable.sh >/tmp/vllm-prod.log 2>&1 &   # long-lived
#
# Launch it DETACHED (setsid) for anything longer than a few minutes. A server hosted inside an
# agent/CI background task is SIGTERMed when that task expires (2026-11-04: pi's bg_run capped at
# ~59 min; vLLM then shut down gracefully, with SIGKILL for straggler workers). The SIGTERM path is
# also the one to avoid: when this server is wedged at PLE registration it IGNORES SIGINT and has to
# be killed per-pid (kill -KILL <api_server> <workers...>), and a group SIGTERM once preceded a
# machine hang (2026-11-01 17:24).
#
# MODEL: Qwen3.8-Flash-Next-Uncensored-W4A16 (compressed-tensors W4A16, group_size 32).
# Switched from the AutoRound W4A16 model on 2026-10-12; see notebook page
# vllm-rdna-uncensored-w4a16 for the A/B evidence and vllm-rdna-ct-packquant-moe for why the
# group-32 compressed-tensors MoE path works here.
#
# This is a thin wrapper over tools/rdna2/serve_v620_v031.sh. The previous self-contained
# version (backed up as serve_v620_stable.sh.pre-uncensored.bak) duplicated ~190 lines of
# host-runtime setup and had gone stale: it still passed
#   --speculative-config '{"method":"mtp","num_speculative_tokens":3,"draft_sample_method":"probabilistic"}'
# but `draft_sample_method` no longer exists in vllm/ (v0.31 replaced probabilistic MTP-3 draft
# sampling with greedy MTP-2 + --use_local_argmax_reduction), and it passed --kernel-config and
# auto-KV, both of which the v0.31 recipe deliberately dropped. Keeping ONE copy of the runtime
# block in serve_v620_v031.sh is what stops that drift recurring.
#
# KV CACHE: KV=auto + GMEM=0.95, pinned at the export below; the 0.93 numbers that follow are the
# sizing history that established the ceiling. 0.98 (529k tok / 2.02x) is the largest value that BOOTS, but it does
# not survive serving: 2026-10-18 12:13 a ~106k-token prefill drove free VRAM to 0 and a 124 MiB
# allocation failed ("memory allocation failed with OOM on device N ... free: 0"), which wedged the PLE
# offload worker; 600 s later connector.py's hard deadline killed the server ("PLE offload worker did not
# complete launch 4485 within 600 s"). The KV pool was NOT the problem -- the transient peak during a
# long prefill is. Measured min free VRAM during a cold 258,331-token prefill: 0.10 GiB/card at 0.95
# (2.62 free at boot), i.e. that peak is ~2.5 GiB and grows with the longest prompt in the batch.
# v0.34 RE-MEASURED (the GMEM sweep that used to sit here was v0.33-era). The KV pool costs
# ~15.5 KB/token in BOTH trees (298 blocks x 1024 = 305k slots, 277,070 usable). What changed
# is the reserve: v0.34 commits 4.02 GiB of blocks and holds 1.34 GiB back for transient
# activations (torch may reserve 25.28 GiB), so it no longer OOMs on a long prefill; v0.33
# committed 6.28 GiB of blocks with no transient reserve, which is why the old box showed
# 31.4 GiB/card and "0.98 OOMs under load". Net effect: fewer KV tokens (433k -> 277k) in
# exchange for a prefill-safe budget. "Available KV cache memory" is the budget/pool ceiling,
# not the committed blocks -- read the "N KV cache blocks (X GiB)" line for the real pool.
#   GMEM 0.95  -> budget 7.19 GiB, 277,070 tok, 4.02 GiB committed
#   GMEM 0.984 -> budget 8.27 GiB, ~4.05 GiB committed (hard ceiling: startup free 31.41/31.98)
# The pool is extensible and the tiering connector absorbs the spill, so util is NOT the
# capacity lever: at 0.95 four unique 70k contexts (280k tok) and four unique 90k contexts
# (360k tok) both ran with vllm:num_preemptions_total = 0 (the tiering connector spills the
# overflow to the fs tier), 0.984 measured identically on the 280k cell (TTFT 59.30 vs
# 59.45 s), and VRAM stayed flat at 27.7 GiB/card through the 360k-token run -- the ~3.7 GiB
# headroom is the transient reserve, not capacity the engine will spend on KV. Prefill is the real cost:
# ~2.5k tok/s means 240k live tokens = ~99 s TTFT, 360k = ~146 s.
# 8 agents x 30k unique contexts: 0 preemptions, 79.8 ms/step (~49 tok/s/agent steady state).
# So keep 0.95; raise --kv-offloading-size (host tier) or prefill throughput for more agents.
# KV SIZE: pinned to the pre-v0.34 capacity on purpose (KV=6743000000 -> 433,797 tok, measured
# 2026-11-23). v0.34's profiled path reserves 1.34 GiB for transients and commits only 4.02 GiB of
# blocks (277,070 tok), which is a real capacity regression for multi-agent work; pinning takes it
# back. Costs: profiling is skipped, so nothing validates the reserve at boot -- the margin is the
# ~2.7 GiB left between the 29.3 GiB/card this uses and the 31.98 GiB card. Validated here: a
# 120k-token prefill (2280 tok/s), 4 unique 90k contexts (360k live tokens, 0 preemptions, 56 ms
# step), decode 27.57/27.46 ms and 8k prefill 2434 tok/s -- i.e. parity with the profiled arm while
# holding 157k more tokens. Untested: concurrent long prefills (2 x 120k) at this pin.
# Alternatives measured and rejected: --kv-cache-dtype fp8 doubles capacity (498,587 tok) but costs
# 40% of prefill (1527 vs ~2500 tok/s), which is the wrong trade when TTFT is the multi-agent cost.
# A larger pinned value is untested; never size KV from sysfs mem_info_vram_used either.
# The remaining gap to the old 2.26-2.31x is the checkpoint: uncensored-w4a16 loads 20.66 GiB/rank vs
# 18.8 for qwen38-flash-next. This recipe also restored --enable-ep-weight-filter (verified live:
# "EP weight filter: ep_size=4, ep_rank=0, loading 128/512 experts"), which the pinned-KV version
# had dropped; it cuts load I/O, not steady-state VRAM.
#
# ROLLBACK to the previous production model is:
#   bash tools/rdna2/serve_v620_v031.sh
set -euo pipefail
repo=/home/wsantos/work/vllm-rdna

export MODEL=$repo/models/qwen38-flash-next-uncensored-w4a16
# Static expert placement, defaulted to the committed copy so a boot never depends on a
# path outside the repo. Byte-identical to the capture that produced the MTP4 baseline.
# Set it empty to disable (the EP weight filter then applies the linear placement).
export VLLM_RDNA_MOE_PLACEMENT=${VLLM_RDNA_MOE_PLACEMENT-$repo/tools/rdna2/placement/placement-coding-humaneval.json}
# MoE expert token-block: tile8 (BLOCK_SIZE_M=8) for prefill chunks >= 4096 tokens. v0.33 removed
# VLLM_RDNA_MOE_TILE8_MIN and hardcodes that gate
# (quantization/compressed_tensors/.../compressed_tensors_moe_wna16_rdna2.py:333-345), so at MAXBAT
# 2048 tile8 NEVER fires and the flag is gone -- raising MAXBAT past 4096 is the only lever left.
# The A/B behind the old 512 gate, kept as the evidence for trying it:
#   prefill tok/s +4.7% (1k c8), +4.8% (2k c8), +6.5% (8k c1), +3.5% (8k c8),
#   +3.9% (16k c1), +2.7% (16k c8); TTFT -1.4..-6.1%. Decode unchanged.
# Kernel level: 1.07x at 512 tokens, 1.16x at 2048/4096; outputs bit-identical
# to tile4 and deterministic.
# SPECULATIVE DECODING: MTP-2 with PROBABILISTIC draft sampling (2026-11-04).
# serve_rdna.sh replaces the MTP-derived --speculative-config when SPEC_CONFIG is set
# (tools/rdna/serve_rdna.sh:321); capture sizes still come from MTP=2 (3/6/12/24), so the
# cudagraph shapes are identical either way.
# Why: greedy drafting emits argmax(draft), but this server samples at T=1.0/top_p .95/top_k 20
# (see --override-generation-config below), so the target usually draws something else and the
# draft dies. Measured on 8 real code prompts (451-1633 tok), 512 out, c=8, 3 reps, medians:
#                      acceptance   acc len   agg tok/s   per-req
#   greedy+localargmax   69.3 %     1.39/2     141.1      20.4
#   probabilistic        82.8 %     1.66/2     170.9      22.3     (+21 % agg)
#   T=0 both             78.7 / 79.1 % -> tie (greedy drafting is already aligned with a greedy target)
# Cost: probabilistic CANNOT use use_local_argmax_reduction (ValueError; the ratio test needs the full
# 248,320-token draft logits, so O(vocab) crosses PCIe instead of O(2*tp)). Net +21 % anyway; KV pool
# unchanged (491,640 tok). NOT yet verified distribution-exact on this fork -- the box is
# bit-nondeterministic, so the check needs tools/rdna/port_v031/topk_kl.py windows|collect|compare.
# Set SPEC_CONFIG= (empty) to fall back to the launcher's greedy + local-argmax config.
# Draft/spec config. Measured 2026-11-18 on this box (4x V620, TP4+EP4, 192-token cells, 2 reps):
#   MTP2 greedy : code 3.00 tok/step, 21.2 ms/step, 141 tok/s | prose 2.5-2.7, 21.5 ms, 114-128 tok/s
#   MTP4 greedy : code 4.92 tok/step, 28.2 ms/step, 175 tok/s | prose 3.56, 29-33 ms, 106-121 tok/s
# MTP4 buys ~+23 % on code and is a wash on prose, at the cost of 21 -> 28 ms per decode step
# (worse single-stream latency). Revert with:
#   SPEC_CONFIG='{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic"}'
export SPEC_CONFIG=${SPEC_CONFIG-'{"method":"mtp","num_speculative_tokens":4}'}
export PORT=${PORT:-8000}
# `active` stays canonical so existing clients are unaffected; the qwen* aliases are kept for
# drop-in compatibility even though they now name a different finetune.
export SERVED_NAME=active
# INERT on this checkpoint -- these only wire into the auto_gptq/AutoRound path, which requires
# group_size 128 (this checkpoint is group_size 32). Leaving them at 1 would silently disable
# W4A8 MoE for no benefit. DENSE_INT8 stays ON (it only shadows unquantized fp16 layers, which
# this checkpoint keeps -- only `mlp.experts` is quantized).
export VLLM_RDNA_MOE_RESIDENT=0
export VLLM_RDNA_MOE_RESIDENT_SKINNY=0
# TunableOp: pin the qualified profile for the build this box loads, rather than
# relying on auto-selection. This is a frozen deployment env, so a silent drift to a
# different row set (or to the legacy rocblas-<sha>/ fallback) must not happen; the
# shared helper validates lib_sha256 against the loaded library and refuses to start
# on a mismatch. Solver IDs are build-specific -- if ROCm/rocBLAS is updated, the
# launch fails loudly and the profile must be re-qualified
# (tunableop_rows_pipeline.sh -> curate_tunableop_rows.py -> verify_lookup_hit.sh).
# To fall back to auto-selection by library sha: TUNABLEOP_PROFILE= bash ...
export TUNABLEOP_PROFILE=${TUNABLEOP_PROFILE-rocm10-rocblas5.6}
# 6.743e9 B = the old tree's 6.28 GiB pool = 433,797 tok at ~15.55 KB/token.
export KV=${KV:-6743000000}
# MAX KV POOL with the ORIGINAL MAXBAT=2048 (2026-10-18, user request). Measured matrix on this
# checkpoint (KV = util*31.98 - non_kv; +0.01 util = +0.32 GiB = ~22.8k tokens; "min free" = lowest
# per-card free VRAM seen during one cold prefill of that length):
#   GMEM  MAXBAT  pool          free   @106k prefill        @258k prefill        prefill tok/s
#   0.93  2048    414,821 1.58x 3.20   -                    0.75 clean           ~1450
#   0.94  2048    ~439k   1.67x ~2.88  ~0.6 (est)           ~0.4 (est)           ~1500
#   0.95  2048    460,912 1.76x 2.56   0.27 clean           0.02 clean           1608 / 1375
#   0.96  2048    ~500k   1.91x ~2.24  <0 (transient 2.29)   OOM                  -
#   0.968  512    520,447 1.99x 1.84   1.09 clean           0.01 + 4 OOM         1276 / 1117
#   0.968 1024    512,765 1.96x 2.07   0.01 + 4 OOM         0.73 clean           1408 / 1266
#   0.98  2048    529,089 2.02x 1.66   OOM -> PLE wedge -> server dead
#   0.99  any     refuses to boot (startup free 31.49 GiB < 0.99*31.98)
# So without touching MAXBAT the ceiling is GMEM=0.95 (0.96 needs a 2.24 GiB transient where a 106k
# prompt demonstrably uses 2.29 GiB). MAXBAT is the lever that buys pool: at the same 0.968, a 512-token
# chunk yields 520-540k instead of 512,765 and turns a 106k prefill from "0.01 GiB + 4 allocation
# failures" into "1.09 GiB clean", at the cost of ~10-20% prefill throughput (1276 vs 1608 tok/s).
# Whatever the setting: an OOM here ("memory allocation failed ... free: 0" on all 4 ranks, then a
# wedged PLE worker and the hard 600 s deadline in connector.py:729) is what has killed this server
# twice. Drop GMEM first, then raise MAXBAT back to 2048, if long prompts appear.
export GMEM=${GMEM:-0.95}
export MAXBAT=${MAXBAT:-2048}
# --monokernel (the Qwen4Exp RDNA2 MonoKernel) is deliberately NOT set here. Measured 2026-10-21 on
# this checkpoint: it passes its own gates and installs on all four ranks (k1 <=24 rows, k2 <=8 rows,
# gdn <=64 rows, qsa HIP sparse decode), but its profile-run allocations cost ~4.2 GiB/rank -- KV
# available 6.61 -> 2.44 GiB at GMEM 0.95 -- so 262144 no longer fits (KV needed 3.68 GiB). That is
# not the kernel workspaces (k2 ws 4.89 MiB); the consumer is inside the mono profile run and is
# still unexplained. The nearest boot is GMEM=0.984 + MAXLEN=245760: 0.984 is the hard ceiling on
# this box (startup free is 31.49-31.52 of 31.98 GiB, so 0.99 refuses to boot) and it leaves ~0.16
# GiB of slack. Add the flag only with a smaller MAXLEN and an A/B, never on top of 0.95/2048.
#
# Phase-timer diagnostic. Production has been running it at 10 (it logs one PHASE line per 10 steps
# and dominates the log volume); docs/rdna2/tuning.md lists it under "do not bench with them". It
# stays an env var, so the launcher reproduces the running server unless you disable it explicitly
# with VLLM_RDNA_PHASE_TIMING= (an empty value turns the timer off).
export VLLM_RDNA_PHASE_TIMING=${VLLM_RDNA_PHASE_TIMING-10}
# KV OFFLOAD TIERS: 8 GiB RAM staging primary + a filesystem secondary tier.
#   The RAM primary is /dev/shm, i.e. tmpfs, i.e. UNEVICTABLE RAM: the kernel cannot reclaim it and
#   it counts against every other process. 24 GiB here (2026-10-18 18:28) filled the box: Shmem 30
#   GiB, MemFree 0.5 GiB, the full 15 GiB swap was consumed, and swap-in ran at 1-15 MB/s with 120k
#   context switches/s -- every app on the host lagged. This box has 62 GiB RAM and needs ~20 GiB of
#   page cache for the model + int4-disk PLE tables, so the primary must stay SMALL; the fs tier
#   carries the depth (a restore from it is 3.5 s vs 1.7 s from RAM, both vs 143 s re-prefill).
#   Hard ceiling if you ever raise it anyway: /dev/shm is 50% of RAM (~31 GiB), so >~28 GiB trips
#   "Insufficient space in /dev/shm" unless it is enlarged (sudo mount -o remount,size=40G /dev/shm,
#   lost on reboot -- a remount can only be reverted after the server releases its mapping).
#   Chunk count in the boot log confirms the size: 296 chunks at 16 GiB, 444 at 24, 593 at 32 -->
#   ~18.5 chunks/GiB, so 8 GiB is ~148 chunks (4 GiB measured 74, 24 GiB measured 444).
#   The plain CPU-offload path (no fs tier) uses private per-rank host tensors instead of tmpfs: the
#   memory cost is the same, but it is swappable rather than pinned.
#   --kv-transfer-config switches the spec to TieringOffloadingSpec; --kv-offloading-size still
#   supplies cpu_bytes_to_use (vllm.py merges it into kv_connector_extra_config), so the size has
#   exactly one source of truth. EXTRA_ARGS is whitespace-split, so the JSON must have no spaces.
# What it buys (measured 2026-10-18, /tmp/offload_evict.py): a 207k-token prefix evicted from GPU by
# another agent's prefill is restored instead of re-prefilled -- 1.7 s from the RAM tier, 3.5 s /
# 58.7k tok/s from the fs tier, vs 143 s (1.4k tok/s) with no offload. That is the fix for the
# intermittent "prefix cache 0%" turns: eviction stops costing a full re-prefill.
# COST, and the reason root_dir needs attention: the fs tier has NO capacity limit and NO eviction
# (no unlink/cap anywhere in kv_offload/tiering/fs/manager.py) -- block files accumulate until they
# are deleted. blocks_per_file is 1 and one block file is 55 MiB, so budget ~57-98 KB per cached
# token summed over the 4 ranks = roughly 6-10 GiB per 100k-token agent context (measured: one
# 207k+246k pair wrote 25 GiB; a single 4,539-token prompt wrote 8 files / 443 MB). `du -sh` the
# root_dir is the ground truth -- check it before assuming. Clean with:
#   rm -rf /home/wsantos/work/vllm-rdna/.cache/kvfs
# (the whole tree is regenerateable KV data; the per-model subdir is named
#  <root_dir>/<model path with '/'->'_'>_<sha256[:12]>/_r<rank>/... and its config.json records the
#  settings it was written with). The fs tier's page cache is clean and reclaimable, which is why it
#  is safe where the tmpfs primary is not.
#  ROTATION: nothing in vLLM caps or evicts the fs tier, so tools/rdna2/kvfs-rotate.sh enforces a size
#  cap (oldest block files first; deleting is safe because batch_lookup is a real faccessat per query
#  and a raced load is just a miss). Installed as a crontab entry running every 10 min with a 64 GiB
#  cap, logging to /tmp/kvfs-rotate.log:
#    */10 * * * * <repo>/tools/rdna2/kvfs-rotate.sh <repo>/.cache/kvfs 64 >> /tmp/kvfs-rotate.log 2>&1
#  Pass --dry-run as the 3rd arg to see what it would delete.
#  OPTIONAL PRESSURE GATE: adding
#  "backpressure":{"backpressure_cls":"HostAvailableBackpressureDetector",
#  "policy_cls":"StoreOnlyUnderPressurePolicy","min_available_gib":24} to the fs tier config keeps the
#  disk idle until /proc/meminfo MemAvailable drops below that many GiB (drops are counted in
#  kv_offload_tiering_backpressure_stores_dropped_total). Tried 2026-11-13; the shipped default below
#  is the plain write-always cascade.
#
# ZMQ KV CACHE EVENTS -- ENABLED (vmon, KV-aware routers). vLLM publishes BlockStored/BlockRemoved on
# tcp://127.0.0.1:5557, topic "kv"; the RAM/fs tiers also emit for the blocks they store via
# "enable_kv_events":true in the secondary tier (fs/manager.py:143 warns if it is set without the
# global config). The publisher is pure Python (distributed/kv_events.py:ZmqEventPublisher) and needs
# only pyzmq; no C++ extension. Consumer:
#   vmon watch 127.0.0.1:8000 --zmq-port 5557     (https://github.com/vllm-project/vmon)
# The endpoint must contain '*' to BIND: ZmqEventPublisher._is_bind_endpoint() treats a bare
# tcp://127.0.0.1:5557 as a CONNECT target (silently no listener -- the first attempt did exactly
# that). tcp://*:5557 therefore publishes on every interface, and a BlockStored event carries the
# block's token_ids, so this socket leaks prompt fragments to anyone who can reach it. That is the same
# exposure as the API on 0.0.0.0:8000, but restrict it if you care:  sudo ufw allow from <host> to any
# port 5557 proto tcp  (or keep it closed and run vmon on this box).
# Drop the fs tier by deleting secondary_tiers, and drop offloading entirely by removing both flags.
# Full HIP kernel set: the umbrella for the gfx1030 HIP ports (docs/rdna2/tuning.md). It is already
# the built-in default, pinned here because the default flipped to on only on 2026-10-16 and decode
# is ~99 vs ~89 tok/s with it (V620, TP4, MTP-2). VLLM_RDNA_ALL_HIP=0 falls back to the pre-port
# Triton kernels; the per-op gates below it stay independent.
export VLLM_RDNA_ALL_HIP=1
export EXTRA_ARGS=${EXTRA_ARGS:-'--enable-ep-weight-filter --kv-offloading-size 16 --kv-transfer-config {"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"TieringOffloadingSpec","secondary_tiers":[{"type":"fs","root_dir":"/home/wsantos/work/vllm-rdna/.cache/kvfs","n_read_threads":8,"n_write_threads":8,"enable_kv_events":true,"backpressure":{"backpressure_cls":"HostAvailableBackpressureDetector","policy_cls":"StoreOnlyUnderPressurePolicy","min_available_gib":16}}]}} --served-model-name active qwen3.8-flash-next qwen38-flash-next uncensored uncensored-w4a16 --tool-call-parser qwen3_xml --chat-template /home/wsantos/work/froggeric_chat_template-v22.5.jinja --default-chat-template-kwargs {"enable_thinking":true,"reasoning_effort":"medium","preserve_thinking":true} --override-generation-config {"temperature":1.0,"top_p":0.95,"top_k":20,"max_new_tokens":65536} --disable-access-log-for-endpoints /metrics --kv-events-config {"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","topic":"kv"}'}

# The tiering offload region (/dev/shm/vllm_offload_*.mmap) is unlinked only once every worker has
# mapped it (kv_offload/cpu/shared_offload_region.py:79-81), so a SIGTERM'd or crashed run leaves the
# full-size file behind -- and tmpfs pages are unreclaimable RAM. One leaked 24 GiB region starved
# this box (Shmem 30 GiB, 15/15 GiB swap, swap-in 15 MB/s, every app lagging). Drop stale regions,
# but only when this port has no server, so a second live instance is never touched.
# The same leak class covers the PLE offload pages (/dev/shm/psm_*), the per-boot
# /tmp/vllm_ple_offload_* store, the /tmp/vllm_dist_* shm-store files and the zmq ipc endpoints
# (/tmp/<uuid>): a killed or failed boot leaves them behind (2026-11-01: 4 orphan psm pages =
# 1.0 GiB of unevictable tmpfs, 84 dead sockets). A psm page is live iff a process maps it; that
# grep costs ~1 s per file.
# Guard: "port free" is not enough because a server that crashed seconds ago leaves artifacts that are
# too young for an age filter -- on 2026-11-04 a restart 3 min after an unclean SIGTERM'd boot wedged
# Worker_TP3 at PLE registration, and the leftovers were 3 min old. So scan /proc for a live api_server
# instead of filtering by age (this box serves one instance; -mmin was only ever belt-and-braces).
vllm_running() {
    local c
    for c in /proc/[0-9]*/cmdline; do
        c=$(tr '\0' ' ' < "$c" 2>/dev/null) || continue
        case "$c" in *"vllm.entrypoints.openai.api_server"*) return 0 ;; esac
    done
    return 1
}
if ! vllm_running && ! ss -ltn 2>/dev/null | grep -q ":${PORT:-8000} "; then
    rm -f /dev/shm/vllm_offload_*.mmap
    for f in /dev/shm/psm_*; do
        [ -e "$f" ] || continue
        grep -qF "$f" /proc/*/maps 2>/dev/null || rm -f "$f"
    done
    find /tmp -maxdepth 1 -type s -name '*-*-*-*-*' -delete 2>/dev/null
    find /tmp -maxdepth 1 \( -name 'vllm_ple_offload_*' -o -name 'vllm_dist_*' \) \
        -exec rm -rf {} + 2>/dev/null
fi

# GPU-idle preflight. A server started 4 s after the previous one's kill -INT (2026-11-01 20:44:32;
# new boot 20:44:36) wedged Worker_TP2 mid weight-load for 12 min: amdgpu logged
# "svm_range_deferred_list_work hogged CPU" while the old process tore down its SVM ranges, TP0/1/3
# finished and registered PLE, TP2 never did, and the main process sat on the PLE ready deadline
# (VLLM_PLE_OFFLOAD_READY_TIMEOUT, so an hour before it gives up). The previous server's GPU memory
# outlives its listener, so a free port is not enough of a check.
vram_mib() {
    local m=0 v
    for f in /sys/class/drm/card*/device/mem_info_vram_used; do
        [ -r "$f" ] || continue
        v=$(( $(<"$f") / 1048576 ))
        if [ "$v" -gt "$m" ]; then m=$v; fi
    done
    echo "$m"
}
if [ "$(vram_mib)" -gt "${GPU_IDLE_MIB:-2048}" ]; then
    echo "serve_v620_stable.sh: waiting for the GPUs to go idle ($(vram_mib) MiB still in use)" >&2
    for _ in $(seq 90); do
        sleep 2
        if [ "$(vram_mib)" -le "${GPU_IDLE_MIB:-2048}" ]; then break; fi
    done
    if [ "$(vram_mib)" -gt 2048 ]; then
        echo "serve_v620_stable.sh: $(vram_mib) MiB still in use -- stop the old server first:" >&2
        printf '%s\n' "  kill -INT \$(ss -ltnp | sed -n 's/.*:${PORT:-8000} .*pid=\([0-9]*\).*/\1/p')" >&2
        exit 1
    fi
fi

# Opt-in extra server flags, e.g. EXTRA_ARGS_APPEND=--no-enable-prefix-caching
# for a benchmark that must not read back the previous case's cached blocks.
# Refuse the two offload flags here: this wrapper owns them, and argparse takes the LAST value, so an
# appended --kv-offloading-size silently replaced the wrapper's primary size with 16 GiB (18:43) and
# starved the host until amdgpu logged "SVM mapping failed, exceeds resident system memory limit" and
# in-flight streams died without a finish_reason. Change the value above instead.
case " ${EXTRA_ARGS_APPEND:-} " in
    *" --kv-offloading-size "*|*" --kv-transfer-config "*)
        echo "serve_v620_stable.sh: EXTRA_ARGS_APPEND must not set --kv-offloading-size or" >&2
        echo "  --kv-transfer-config; the wrapper owns them (argparse keeps the last value)." >&2
        exit 1 ;;
esac
[ -n "${EXTRA_ARGS_APPEND:-}" ] && export EXTRA_ARGS="$EXTRA_ARGS $EXTRA_ARGS_APPEND"
exec bash "$repo/tools/rdna2/serve_v620_v031.sh" "$@"

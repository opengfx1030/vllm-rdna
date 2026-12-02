#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Shared launcher harness for the gfx1030 serve scripts.
#
# Source it, set your knobs, then call the helpers. Nothing here bakes in a
# host-specific path: the tree is derived from this file's location, the venv
# comes from $VENV (or an activated $VIRTUAL_ENV), and the checkpoint comes
# from $MODEL.
#
#   source "$(dirname "${BASH_SOURCE[0]}")/rdna_launcher_common.sh"
#   MODEL=/path/to/ckpt VENV=/path/to/venv
#   rdna_init                 # tree, venv, ROCm SDK, shared vLLM env, caches
#   rdna_tunableop            # honours TUNABLEOP=0/1, TUNABLEOP_PROFILE/PREFER/ROOT
#   rdna_select_attention fa  # fa | triton  (sets $attention_backend)
#   rdna_mtp_args 2           # sets $spec_args and $capture_sizes
#   rdna_default_cache_root   # per GPU set + port VLLM_CACHE_ROOT unless you set one
#   rdna_kill_stale           # scoped to $VLLM_CACHE_ROOT
#
# Env knobs (all optional unless noted):
#   VLLM_TREE   repo root        (default: two levels above tools/rdna/)
#   VENV        python venv      (default: active $VIRTUAL_ENV; else error)
#   MODEL       checkpoint path  (launchers that serve a model: required)
#   HIP_VISIBLE_DEVICES / GPUIDS (default: 0,1,2,3)
#   ROCM_SDK_ROOT                (default: /opt/rocm/core-7.14)
#   TUNABLEOP=0|1                (default: 1)
#   TUNABLEOP_PROFILE=<name>     explicit TunableOp profile (validated)
#   TUNABLEOP_PREFER=<name>      soft choice (a recipe's rows on top of the canonical
#                                profile): used when registered for this rocBLAS build,
#                                else auto-select; never fails a launch
#   VLLM_CACHE_ROOT              (default: <tree>/cache/vllm-<HIP_VISIBLE_DEVICES, commas -> _>-<PORT>,
#                                set by rdna_default_cache_root once the device list is final, so two
#                                servers of one tree on different cards or ports never share a root;
#                                an explicit value is used as given and rdna_kill_stale then stops
#                                every server carrying that exact root)
#   TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR /
#   TORCH_EXTENSIONS_DIR         (default: <tree>/cache/*)
#   RDNA_PROC_ROOT               (default: /proc; the process table rdna_kill_stale scans, for tests)
#   RUN_CWD                      (default: <tree>/cache/run; never /tmp)

_RDNA_COMMON_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

rdna_die() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

rdna_require() {
    local name=$1 hint=${2:-}
    if [[ -z ${!name:-} ]]; then
        printf 'ERROR: %s is not set.%s\n' "$name" "${hint:+ $hint}" >&2
        exit 1
    fi
}

rdna_require_model() {
    rdna_require MODEL "Pass MODEL=/path/to/checkpoint (the launcher has no baked-in default)."
}

rdna_init() {
    source_dir=${VLLM_TREE:-$(cd "$_RDNA_COMMON_DIR/../.." && pwd)}
    export source_dir VLLM_TREE=$source_dir

    runtime=${VENV:-${VIRTUAL_ENV:-}}
    # Literal $VIRTUAL_ENV in the message.
    # shellcheck disable=SC2016
    [[ -n $runtime ]] || rdna_die 'set VENV=/path/to/python-venv (or activate one so $VIRTUAL_ENV is set).'
    # RDNA_DRY_RUN lets serve_rdna.sh PRINT the plan for a fork user before the
    # venv exists; it never skips a check on a real launch.
    if [[ ${RDNA_DRY_RUN:-0} != 1 ]]; then
        [[ -x $runtime/bin/python ]] || rdna_die "VENV=$runtime has no bin/python."
    fi
    VENV=$runtime
    export VENV

    ROCM_SDK_ROOT=${ROCM_SDK_ROOT:-/opt/rocm/core-7.14}
    ROCM_SDK_LIB="$VENV/lib/python3.12/site-packages/_rocm_sdk_libraries/lib"
    ROCM_SDK="$VENV/lib/python3.12/site-packages/_rocm_sdk_core/lib"
    export ROCM_SDK_ROOT ROCM_SDK_LIB ROCM_SDK
    export LD_LIBRARY_PATH="$ROCM_SDK_LIB:$ROCM_SDK:$ROCM_SDK/host-math/lib:$ROCM_SDK/rocm_sysdeps/lib:$ROCM_SDK/core/lib:$VENV/lib/python3.12/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export ROCM_HOME=${ROCM_HOME:-$ROCM_SDK_ROOT} ROCM_PATH=${ROCM_PATH:-$ROCM_SDK_ROOT}
    export HIP_PATH=${HIP_PATH:-$ROCM_SDK_ROOT} HIP_ROOT_DIR=${HIP_ROOT_DIR:-$ROCM_SDK_ROOT}
    [[ -d $ROCM_SDK_ROOT/include ]] && export CPATH="$ROCM_SDK_ROOT/include${CPATH:+:$CPATH}"
    [[ -d $ROCM_SDK_ROOT/lib ]] && export LIBRARY_PATH="$ROCM_SDK_ROOT/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    [[ -d $ROCM_SDK_ROOT/bin ]] && export PATH="$ROCM_SDK_ROOT/bin:$PATH"

    export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
    export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
    export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-${GPUIDS:-0,1,2,3}}
    export VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD:-spawn}
    export GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-2}
    # Serving never attaches a GPU profiler: keep the HIP/HSA runtimes from
    # registering with rocprofiler (no tool init, no queue interception).
    # Profiling runs set ROCPROFILER_REGISTER_ENABLED=1.
    export ROCPROFILER_REGISTER_ENABLED=${ROCPROFILER_REGISTER_ENABLED:-0}
    export VLLM_ROCM_USE_AITER=${VLLM_ROCM_USE_AITER:-0}
    export VLLM_ROCM_USE_AITER_MOE=${VLLM_ROCM_USE_AITER_MOE:-0}
    export TORCH_BLAS_PREFER_HIPBLASLT=${TORCH_BLAS_PREFER_HIPBLASLT:-0}
    export VLLM_BATCH_INVARIANT=${VLLM_BATCH_INVARIANT:-0}

    export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$source_dir/cache/triton}
    export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$source_dir/cache/inductor}
    export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$source_dir/cache/extensions}
}

# rdna_resolve_pci_buses BUS...  ->  comma-separated HIP indices, in the order given.
# A HIP index is enumeration order and moves when cards, risers or switches change
# (a reference box re-enumerated on 2026-11-05); a PCI bus does not. BUS is the hex bus number
# ("ce", "0a") or "domain:bus". Needs $VENV (torch) and the ROCm libraries from
# rdna_init. Exits non-zero (message on stderr) when a bus has no GPU or is repeated.
rdna_resolve_pci_buses() {
    env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \
        "$VENV/bin/python" -c '
import sys
import torch
torch.cuda.init()
want = [a.lower().split(":")[-1] for a in sys.argv[1:]]
have = {}
for i in range(torch.cuda.device_count()):
    have.setdefault("%02x" % torch.cuda.get_device_properties(i).pci_bus_id, i)
missing = [b for b in want if b not in have]
if missing:
    sys.exit("no GPU on PCI bus %s (present: %s)" % (",".join(missing), " ".join(sorted(have))))
if len(set(want)) != len(want):
    sys.exit("a PCI bus is listed twice: %s" % " ".join(want))
print(",".join(str(have[b]) for b in want))
' "$@"
}

rdna_tunableop() {
    # shellcheck source=tools/rdna2_028/tunableop_env.sh
    source "$source_dir/tools/rdna2_028/tunableop_env.sh"
    if [[ ${TUNABLEOP:-1} == 1 ]]; then
        # One TunableOp rank file per worker device ordinal (TP * PP workers on this host).
        TUNABLEOP_RANKS=$((${TP:-1} * ${PP:-1})) configure_tunableop \
            "$ROCM_SDK_LIB/librocblas.so.5" "${TUNABLEOP_ROOT:-$source_dir/tunableop}" || return 1
    else
        export PYTORCH_TUNABLEOP_ENABLED=0 PYTORCH_TUNABLEOP_TUNING=0
        export PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED=0
    fi
}

rdna_select_attention() {
    local mode=${1:-fa}
    if [[ $mode == fa ]]; then
        export VLLM_USE_RDNA2_FA=1
        attention_backend=RDNA_ATTN
        export VLLM_FA_RDNA2_GQA_DECODE=${VLLM_FA_RDNA2_GQA_DECODE:-1}
        unset FLASH_ATTENTION_TRITON_AMD_ENABLE || true
    else
        export VLLM_USE_RDNA2_FA=0
        attention_backend=TRITON_ATTN
        export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
    fi
    export attention_backend
}

# Sets spec_args and capture_sizes for the sourcing launcher.
# shellcheck disable=SC2034
rdna_mtp_args() {
    local mtp=${1:-0} decode_width sizes mult spec_extra dyn_mode idx_share adaptive_schedule adaptive_opts
    if [[ $mtp == 0 ]]; then
        spec_args=()
        capture_sizes=${CG_SIZES:-'[1,2,4,8]'}
    else
        spec_extra=""
        dyn_mode=${MTP_DYNAMIC_MODE:-static}
        case $dyn_mode in
            static)
                if [[ -n ${MTP_DYNAMIC_SCHEDULE:-} ]]; then
                    spec_extra+=",\"num_speculative_tokens_per_batch_size\":$MTP_DYNAMIC_SCHEDULE"
                fi
                ;;
            adaptive)
                adaptive_schedule=${MTP_ADAPTIVE_SCHEDULE:-"[[1,${SEQS:-8},$mtp]]"}
                adaptive_opts=${MTP_ADAPTIVE_OPTIONS:-"{}"}
                spec_extra+=",\"num_speculative_tokens_per_batch_size\":$adaptive_schedule"
                spec_extra+=",\"speculator_options\":{\"adaptive_k\":$adaptive_opts}"
                ;;
            *)
                rdna_die "MTP_DYNAMIC_MODE must be 'static' or 'adaptive' (got '$dyn_mode')."
                ;;
        esac
        idx_share=${MTP_INDEX_SHARE:-${VLLM_RDNA_MTP_INDEX_SHARE:-0}}
        case $idx_share in
            0) ;;
            1) spec_extra+=",\"index_share_for_mtp_iteration\":true" ;;
            *)
                rdna_die "VLLM_RDNA_MTP_INDEX_SHARE must be 0 or 1 (got '$idx_share')."
                ;;
        esac
        spec_args=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$mtp,\"use_local_argmax_reduction\":true$spec_extra}")
        decode_width=$((mtp + 1))
        sizes=""
        for mult in 1 2 4 8; do
            sizes="$sizes$((decode_width * mult)),"
        done
        capture_sizes=${CG_SIZES:-"[${sizes%,}]"}
    fi
}

# Default VLLM_CACHE_ROOT, unique per device list and port. Call it after
# HIP_VISIBLE_DEVICES is final (PCI_BUSES resolved) and PORT is set. rdna_kill_stale
# only stops servers carrying this exact root, so a second boot of the same tree on
# other cards (or another port) leaves the first one alone, while a relaunch on the
# same cards and port still replaces its stale predecessor. An explicit
# VLLM_CACHE_ROOT is never touched.
rdna_default_cache_root() {
    if [[ -z ${VLLM_CACHE_ROOT:-} ]]; then
        local tag=${HIP_VISIBLE_DEVICES//,/_}
        tag=${tag//[^A-Za-z0-9_.-]/_}
        VLLM_CACHE_ROOT=$source_dir/cache/vllm-${tag}-${PORT:-18094}
    fi
    export VLLM_CACHE_ROOT
}

rdna_run_cwd() {
    local dir=${RUN_CWD:-$source_dir/cache/run}
    mkdir -p "$dir"
    cd "$dir"
}

rdna_kill_stale() {
    local _sig _p _sent _proc=${RDNA_PROC_ROOT:-/proc}
    for _sig in TERM KILL; do
        _sent=0
        for _p in $(pgrep -f "entrypoints.cli.main serve|entrypoints.openai.api_server|VLLM::Worker|VLLM::EngineCore|PleOffloadWorker" 2>/dev/null); do
            [ -r "$_proc/$_p/environ" ] || continue
            if tr '\0' '\n' < "$_proc/$_p/environ" 2>/dev/null | grep -q "^VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT}$"; then
                if kill -"$_sig" "$_p" 2>/dev/null; then
                    _sent=1
                fi
            fi
        done
        if [[ $_sent == 1 ]]; then
            if [[ $_sig == TERM ]]; then
                sleep 8
            else
                sleep 3
            fi
        fi
    done
}

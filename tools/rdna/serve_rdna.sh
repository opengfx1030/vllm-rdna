#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Single entry point for serving the RDNA (gfx1030/gfx1100) fork.
#
#   bash tools/rdna/serve_rdna.sh RECIPE=<name> [KEY=value ...]
#   PRINT=1 bash tools/rdna/serve_rdna.sh RECIPE=<name> [KEY=value ...]
#
# A recipe (tools/rdna/recipes/<name>.env) holds ONLY that config's deltas as
# shell KEY=value lines. This script owns the shared machinery: tree/venv/ROCm
# and LD_LIBRARY_PATH resolution (tools/rdna/rdna_launcher_common.sh), TunableOp
# profile selection, GPU selection, per-arm cache root, stale-process teardown,
# the shared vLLM environment block, MTP/capture-ladder logic, ports, and the
# vLLM argument assembly.
#
# Precedence (lowest to highest):
#   recipe defaults < caller environment < trailing KEY=value arguments
#
# PRINT=1 (alias --dry-run) assembles the environment, the TunableOp profile
# that would be selected, and the exact command, then exits without launching.
#
# Nothing in this file or the recipes bakes in a host, user, or IP.
set -euo pipefail

RDSE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RDSE_RECIPES=$RDSE_DIR/recipes

# shellcheck source=tools/rdna/rdna_launcher_common.sh
source "$RDSE_DIR/rdna_launcher_common.sh"

rdse_usage() {
    cat >&2 <<'EOF'
usage: serve_rdna.sh RECIPE=<name> [KEY=value ...]
       PRINT=1 serve_rdna.sh RECIPE=<name> [KEY=value ...]

  RECIPE=<name>   recipe under tools/rdna/recipes/<name>.env (required)
  KEY=value       overrides a recipe default (highest precedence)
  PRINT=1         assemble + print env/command/TunableOp profile, do not launch
                  (alias: --dry-run, -n)
  --help          show this help
EOF
}

rdse_print=0
if [[ ${PRINT:-0} == 1 || ${DRY_RUN:-0} == 1 ]]; then
    rdse_print=1
fi
rdse_recipe=""
declare -a rdse_overrides=()
for arg in "$@"; do
    case $arg in
        PRINT=1 | --dry-run | -n) rdse_print=1 ;;
        RECIPE=*) rdse_recipe=${arg#RECIPE=} ;;
        -h | --help) rdse_usage; exit 0 ;;
        -*) rdse_usage; rdna_die "unknown option '$arg'." ;;
        *=*) rdse_overrides+=("$arg") ;;
        *) rdse_usage; rdna_die "unexpected argument '$arg'." ;;
    esac
done

if [[ -z $rdse_recipe ]]; then
    rdse_usage
    rdna_die 'RECIPE=<name> is required.'
fi
if [[ $rdse_recipe == */* || $rdse_recipe == .* || $rdse_recipe == *..* ]]; then
    rdna_die "RECIPE must be a bare name under tools/rdna/recipes/ (got '$rdse_recipe')."
fi
recipe_file=$RDSE_RECIPES/$rdse_recipe.env
if [[ ! -r $recipe_file ]]; then
    printf 'ERROR: unknown recipe "%s".\n' "$rdse_recipe" >&2
    printf 'Available recipes:\n' >&2
    for f in "$RDSE_RECIPES"/*.env; do
        [[ -e $f ]] || continue
        printf '  - %s\n' "$(basename "$f" .env)" >&2
    done
    exit 2
fi

# KEY=value arguments are already in effect while the recipe is sourced (it can
# build a value from one, e.g. a path inside SPEC_CONFIG) and win again after it.
if ((${#rdse_overrides[@]})); then
    for _ov in "${rdse_overrides[@]}"; do
        _key=${_ov%%=*}
        [[ $_key =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || rdna_die "bad override '$_ov' (expected KEY=value)."
        printf -v "$_key" '%s' "${_ov#*=}"
    done
fi

# Caller-set variables win over recipe defaults, so snapshot every key the
# recipe touches (values only, setness included) and re-apply after sourcing.
# A recipe may build on another one with `source "$RDSE_RECIPES/<name>.env"`;
# the keys of those files (and of the ones they build on) are snapshotted too.
rdse_key_files=("$recipe_file")
for ((_i = 0; _i < ${#rdse_key_files[@]} && _i < 8; _i++)); do
    while IFS= read -r _base; do
        rdse_key_files+=("$RDSE_RECIPES/$_base.env")
    done < <(sed -nE 's/^[[:space:]]*source[[:space:]]+"[$]RDSE_RECIPES\/([A-Za-z0-9_-]+)\.env".*/\1/p' "${rdse_key_files[_i]}")
done
declare -A rdse_saved=()
declare -a rdse_keys=()
while IFS= read -r _key; do
    [[ -n $_key ]] || continue
    rdse_keys+=("$_key")
    if [[ -v $_key ]]; then
        rdse_saved[$_key]=${!_key}
    fi
done < <(grep -ohE '^[[:space:]]*[A-Za-z_][A-Za-z0-9_]*=' "${rdse_key_files[@]}" | tr -d ' =')

# shellcheck disable=SC1090
source "$recipe_file"

if ((${#rdse_saved[@]})); then
    for _key in "${!rdse_saved[@]}"; do
        printf -v "$_key" '%s' "${rdse_saved[$_key]}"
    done
fi
if ((${#rdse_overrides[@]})); then
    for _ov in "${rdse_overrides[@]}"; do
        _key=${_ov%%=*}
        [[ $_key =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || rdna_die "bad override '$_ov' (expected KEY=value)."
        printf -v "$_key" '%s' "${_ov#*=}"
        rdse_keys+=("$_key")
    done
fi

# Export only environment knobs; recipe config keys (PORT, TP, MTP, ...) stay
# shell variables so the child environment matches the per-model launchers.
if ((${#rdse_keys[@]})); then
    for _key in "${rdse_keys[@]}"; do
        case $_key in
            VLLM_* | NCCL_* | RCCL_* | HSA_* | TORCH_* | PYTORCH_* | OMP_* | PYTHON* | \
                TOKENIZERS_* | FLASH_* | HIP_* | ROCM_* | RDNA_* | GPU_* | TRITON_* | HF_* | TRANSFORMERS_*)
                if [[ -v $_key ]]; then export "${_key?}"; fi
                ;;
        esac
    done
fi

MODEL=${MODEL:-${MODEL_PATH:-}}
SERVED_NAME=${SERVED_NAME:-}
SEQS=${SEQS:-${MAX_NUM_SEQS:-8}}
MAXBAT=${MAXBAT:-${MAX_BATCHED_TOKENS:-}}
if [[ -z $MAXBAT ]]; then
    # The hybrid mamba/attention page alignment raises the attention block
    # size until the attention page covers the mamba state page: 1024 tokens
    # for an FP16 KV cache, 2048 for a packed KV cache with an FP16 SSM
    # state, 3072 for a packed KV cache with the model's own FP32 SSM state.
    # A prefill chunk ends on a mamba state block boundary, so the per-step
    # token budget must cover two blocks for two requests to be prefilled per
    # step. At one block per step a long prompt at concurrency drains at half
    # the rate (gfx1030, 27B AWQ, 16k x c=8: 42.2 -> 37.4 tok/s and 50.7 ->
    # 103.3 s TTFT at block 2048, per-token prefill cost unchanged). Two
    # blocks per step restores parity, so scale the budget with the block.
    case ${EXTRA_ARGS:-} in
        *int4_fp16_block*)
            if [[ ${EXTRA_ARGS:-} == *"--mamba-ssm-cache-dtype float16"* ]]; then
                MAXBAT=4096   # block 2048
            else
                MAXBAT=6144   # block 3072
            fi
            ;;
        *) MAXBAT=2048 ;;  # block 1024
    esac
fi
MAXLEN=${MAXLEN:-${MAX_MODEL_LEN:-}}
MIN_MAXLEN=${MIN_MAXLEN:-}
KV=${KV:-${KVCAP:-${KV_CACHE_MEMORY:-}}}
GMEM=${GMEM:-${GPU_MEM:-}}
HOST=${HOST-127.0.0.1}
PORT=${PORT:-18094}
TP=${TP:-4}
PP=${PP:-1}                      # pipeline-parallel stages (3x V620: PP=3 TP=1)
PP_PARTITION=${PP_PARTITION:-}  # layers per stage, e.g. 16,16,16 -> VLLM_PP_LAYER_PARTITION
BLOCK_SIZE=${BLOCK_SIZE:-}
# --replayssm-state-dtype: auto (the model's own GDN state) or leapquant
# (lossy INT8 GDN state, docs/rdna2/leapquant-gdn-2026-11-13.md).
REPLAYSSM_STATE_DTYPE=${REPLAYSSM_STATE_DTYPE:-}
[[ ${VLLM_RDNA_GDN_LEAPQUANT:-} != 1 ]] || rdna_die "VLLM_RDNA_GDN_LEAPQUANT=1 was replaced by REPLAYSSM_STATE_DTYPE=leapquant (--replayssm-state-dtype leapquant). Unset it: the engine ignores it and would serve FP32 state."
LPTH=${LPTH:-}
PREFILL_INTERVAL=${PREFILL_INTERVAL:-}
DECODE_STALL_MS=${DECODE_STALL_MS:-${VLLM_RDNA_DECODE_STALL_MS:-}}
DECODE_SHARE=${DECODE_SHARE:-${VLLM_RDNA_DECODE_SHARE:-}}
DECODE_STALL_MAX_OVERHEAD=${DECODE_STALL_MAX_OVERHEAD:-${VLLM_DECODE_STALL_MAX_OVERHEAD:-}}
DECODE_STALL_FIT_ALL=${DECODE_STALL_FIT_ALL:-${VLLM_DECODE_STALL_FIT_ALL:-}}
# Forwarded below as native vLLM CLI flags; unset the legacy env vars so a
# launcher override (e.g. DECODE_SHARE=0) is never shadowed by a recipe export.
unset VLLM_RDNA_DECODE_STALL_MS VLLM_RDNA_DECODE_SHARE \
    VLLM_DECODE_STALL_MAX_OVERHEAD VLLM_DECODE_STALL_FIT_ALL
DIST_TIMEOUT=${DIST_TIMEOUT:-}
SERVE_ENTRY=${SERVE_ENTRY:-cli}
COMPILE_MODE=${COMPILE_MODE:-}
CG_MODE=${CG_MODE:-FULL_AND_PIECEWISE}
CG_CAPTURE_SIZES=${CG_CAPTURE_SIZES:-1}
CG_PREFILL_SIZES=${CG_PREFILL_SIZES:-}
CG_DECODE_REQ_SIZES=${CG_DECODE_REQ_SIZES:-}
CG_EXTRA=${CG_EXTRA:-}
COMPILATION_CONFIG=${COMPILATION_CONFIG:-}
EAGER=${EAGER:-0}
ALLOC_CONF=${ALLOC_CONF:-}
TUNED_CONFIG=${TUNED_CONFIG:-0}
# PCI_BUSES="ce d3 d8 db 0a 0f 14 17": hex PCI bus numbers of the GPUs to serve on, in rank
# order (TP rank 0 / pipeline stage 0 first), resolved to HIP_VISIBLE_DEVICES at launch by
# torch's device properties. A HIP index is enumeration order and moves when cards, risers or
# switches change; a bus does not, and a missing bus (or a count different from TP*PP)
# refuses the launch instead of putting a TP group on the wrong cards. An explicit
# HIP_VISIBLE_DEVICES / GPUIDS from the caller or the recipe wins.
PCI_BUSES=${PCI_BUSES:-}
# PLE n-gram table (Qwen4Exp / Flash-Next): bf16 = upstream pinned BF16 table
# (~95 GB host RAM); int4 = INT4 table from PLE_QUANT_DIR in pinned RAM (~30 GB);
# int4-disk = same INT4 table memory-mapped from disk, served by the CPU sidecar
# (page cache only). PLE_QUANT_DIR is a ples_int4 directory from
# primitive-ai/Qwen3.8-Flash-Next-PLE-quant. exl3 = the exllamav3 table shipped
# with an EXL3 checkpoint (ngram_embedding.safetensors), served by the sidecar.
PLE_QUANT_DIR=${PLE_QUANT_DIR:-${VLLM_PLE_QUANT_DIR:-}}
if [[ -z ${PLE:-} ]]; then
    # Default follows the raw env vars when set the old way.
    if [[ -n $PLE_QUANT_DIR && ${VLLM_PLE_CPU_OFFLOAD:-0} == 1 ]]; then
        PLE=int4-disk
    elif [[ -n $PLE_QUANT_DIR ]]; then
        PLE=int4
    else
        PLE=bf16
    fi
fi
ATTN=${ATTN:-fa}
FEATURES=${FEATURES:-}
REQUIRED_VARS=${REQUIRED_VARS:-}
ENABLE_PREFIX_CACHING=${ENABLE_PREFIX_CACHING:-1}
LIMIT_MM_PER_PROMPT=${LIMIT_MM_PER_PROMPT:-'{"image":1}'}
MM_PROCESSOR_KWARGS=${MM_PROCESSOR_KWARGS:-'{"max_pixels":1605632}'}

rdna_require_model
if [[ -n $REQUIRED_VARS ]]; then
    for _rv in $REQUIRED_VARS; do
        rdna_require "$_rv"
    done
fi
[[ -n $KV ]] || rdna_die "no KV budget set; add KV=<bytes> (or KV=auto with GMEM=) to recipe '$rdse_recipe'."
[[ $KV != auto || -n $GMEM ]] || rdna_die "KV=auto sizes the cache from free memory; set GMEM=<fraction> too."
if [[ -n $MIN_MAXLEN && -n $MAXLEN ]] && ((MAXLEN < MIN_MAXLEN)); then
    rdna_die "MAXLEN=$MAXLEN is below the $MIN_MAXLEN floor required by recipe '$rdse_recipe'."
fi

# An explicit device list (caller or recipe) wins over PCI_BUSES; rdna_init() would otherwise
# fill in its 0,1,2,3 default, so look before it runs.
rdse_hip_explicit=0
if [[ -n ${HIP_VISIBLE_DEVICES:-} || -n ${GPUIDS:-} ]]; then
    rdse_hip_explicit=1
fi
if ((rdse_print)); then
    # Read by rdna_init() in rdna_launcher_common.sh (RDNA_DRY_RUN).
    export RDNA_DRY_RUN=1
fi
rdna_init

rdse_gpu_line=""
if [[ -n $PCI_BUSES && $rdse_hip_explicit == 0 ]]; then
    read -r -a rdse_buses <<<"${PCI_BUSES//,/ }"
    ((${#rdse_buses[@]} == TP * PP)) ||
        rdna_die "PCI_BUSES lists ${#rdse_buses[@]} GPUs but TP*PP is $((TP * PP))."
    if [[ -x $VENV/bin/python ]] && rdse_hip=$(rdna_resolve_pci_buses "${rdse_buses[@]}"); then
        export HIP_VISIBLE_DEVICES=$rdse_hip
        rdse_gpu_line="PCI_BUSES='${rdse_buses[*]}' -> HIP_VISIBLE_DEVICES=$rdse_hip"
    elif ((rdse_print)); then
        rdse_gpu_line="PCI_BUSES='${rdse_buses[*]}' (not resolvable on this host; resolved at launch)"
    else
        rdna_die "PCI_BUSES='${rdse_buses[*]}' did not resolve to GPUs (see above)."
    fi
elif [[ -n $PCI_BUSES ]]; then
    rdse_gpu_line="HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-$GPUIDS} (PCI_BUSES='$PCI_BUSES' ignored: an explicit device list wins)"
fi

# VLLM_CACHE_ROOT defaults per device list and port, so the stale-server kill below
# cannot reach a sibling server of this tree on other cards. An explicit one is kept.
rdna_default_cache_root

ple_engram_disk=0
case $PLE in
    bf16)
        unset VLLM_PLE_QUANT_DIR VLLM_PLE_CPU_OFFLOAD
        PLE_QUANT_DIR=
        ;;
    int4 | int4-disk)
        [[ -n $PLE_QUANT_DIR ]] || rdna_die "PLE=$PLE needs PLE_QUANT_DIR=/path/to/ples_int4."
        [[ -f $PLE_QUANT_DIR/META.json ]] || rdna_die "PLE_QUANT_DIR=$PLE_QUANT_DIR has no META.json."
        export VLLM_PLE_QUANT_DIR=$PLE_QUANT_DIR
        if [[ $PLE == int4-disk ]]; then
            export VLLM_PLE_CPU_OFFLOAD=1
            export VLLM_PLE_OFFLOAD_READY_TIMEOUT=${VLLM_PLE_OFFLOAD_READY_TIMEOUT:-3600}
        else
            unset VLLM_PLE_CPU_OFFLOAD
        fi
        ;;
    exl3 | hi2-disk)
        # exllamav3 / hi2v5 checkpoints ship the table as ngram_embedding
        # safetensors; the CPU sidecar mmaps and decodes it (no PLE_QUANT_DIR).
        unset VLLM_PLE_QUANT_DIR
        PLE_QUANT_DIR=
        export VLLM_PLE_CPU_OFFLOAD=1
        export VLLM_PLE_OFFLOAD_READY_TIMEOUT=${VLLM_PLE_OFFLOAD_READY_TIMEOUT:-3600}
        ;;
    engram-disk)
        unset VLLM_PLE_QUANT_DIR VLLM_PLE_CPU_OFFLOAD
        PLE_QUANT_DIR=
        ple_engram_disk=1
        ;;
    *) rdna_die "PLE must be bf16, int4, int4-disk, exl3, hi2-disk or engram-disk (got '$PLE')." ;;
esac

if [[ $TUNED_CONFIG == 1 ]]; then
    export VLLM_TUNED_CONFIG_FOLDER=${VLLM_TUNED_CONFIG_FOLDER:-$source_dir/tuned-moe}
fi
if [[ -v W4A8 ]]; then
    export VLLM_RDNA2_W4A8_SDOT4=${VLLM_RDNA2_W4A8_SDOT4:-$W4A8}
fi
if [[ -v RDNA_AR ]]; then
    export VLLM_RDNA_AR=${VLLM_RDNA_AR:-$RDNA_AR}
fi
if [[ -v LOOPCD_ALPHA ]]; then
    export VLLM_INKLING2_LOOPCD_ALPHA=${VLLM_INKLING2_LOOPCD_ALPHA:-$LOOPCD_ALPHA}
fi
if [[ -v LOOPCD_MODE ]]; then
    export VLLM_INKLING2_LOOPCD_MODE=${VLLM_INKLING2_LOOPCD_MODE:-$LOOPCD_MODE}
fi
if [[ -v LOOPCD_ADAPTIVE ]]; then
    export VLLM_INKLING2_LOOPCD_ADAPTIVE=${VLLM_INKLING2_LOOPCD_ADAPTIVE:-$LOOPCD_ADAPTIVE}
fi
if [[ -v LOOPCD_BETA ]]; then
    export VLLM_INKLING2_LOOPCD_BETA=${VLLM_INKLING2_LOOPCD_BETA:-$LOOPCD_BETA}
fi
if [[ -v LOOPCD_BLEND_BLOCKS ]]; then
    export VLLM_INKLING2_LOOPCD_BLEND_BLOCKS=${VLLM_INKLING2_LOOPCD_BLEND_BLOCKS:-$LOOPCD_BLEND_BLOCKS}
fi
if [[ -v LOOPCD_WEAK_PASS ]]; then
    export VLLM_INKLING2_LOOPCD_WEAK_PASS=${VLLM_INKLING2_LOOPCD_WEAK_PASS:-$LOOPCD_WEAK_PASS}
fi
# P2P=0: no PCIe peer-to-peer at all, for hosts where P2P is broken or
# unsupported (and to bisect wrong output): the RDNA one-shot all-reduce is
# off (overrides the recipe) and RCCL goes through host shared memory.
P2P=${P2P:-1}
case $P2P in
    1) ;;
    0) export VLLM_RDNA_AR=0 NCCL_P2P_DISABLE=1 ;;
    *) rdna_die "P2P must be 1 or 0 (got '$P2P')." ;;
esac

case $ALLOC_CONF in
    false) export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False} ;;
    true) export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True} ;;
    auto)
        if [[ ${VLLM_PLE_CPU_OFFLOAD:-0} == 1 ]]; then
            export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}
        else
            export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
        fi
        ;;
    "") ;;
    *) rdna_die "ALLOC_CONF must be false, true or auto (got '$ALLOC_CONF')." ;;
esac

rdse_profile_line=""
rdse_tunableop_report() {
    if [[ ${TUNABLEOP:-1} != 1 ]]; then
        rdse_profile_line="disabled (TUNABLEOP=0)"
        return
    fi
    # shellcheck source=tools/rdna2_028/tunableop_env.sh
    source "$source_dir/tools/rdna2_028/tunableop_env.sh"
    local lib=$ROCM_SDK_LIB/librocblas.so.5 requested=${TUNABLEOP_PROFILE:-}
    local rows_root=${TUNABLEOP_ROOT:-$source_dir/tunableop}
    if [[ -n $requested ]]; then
        if _tunableop_profiles "$rows_root/profiles.json" |
            awk -F'\t' -v n="$requested" '$1 == n { found = 1 } END { exit !found }'; then
            rdse_profile_line="$requested (requested; validated against the loaded library at launch)"
        else
            rdse_profile_line="$requested (NOT registered — a launch would refuse to start)"
        fi
        return
    fi
    if [[ -f $lib ]] && command -v sha256sum >/dev/null 2>&1; then
        local sha picked mode name
        sha=$(sha256sum -- "$lib")
        sha=${sha:0:12}
        picked=$(_tunableop_pick "$rows_root/profiles.json" "$sha" "" "${TUNABLEOP_PREFER:-}")
        IFS=$'\t' read -r mode name _ <<< "$picked"
        if [[ $mode == preferred ]]; then
            rdse_profile_line="$name (preferred via TUNABLEOP_PREFER for librocblas.so.5 $sha)"
        elif [[ -n $name ]]; then
            rdse_profile_line="$name (auto-selected for librocblas.so.5 $sha)"
            if [[ -n ${TUNABLEOP_PREFER:-} ]]; then
                rdse_profile_line+="; preferred ${TUNABLEOP_PREFER} is not registered for this build"
            fi
        else
            rdse_profile_line="no profile matches librocblas.so.5 $sha; per-user fallback row set"
        fi
    else
        rdse_profile_line="librocblas.so.5 not found at $lib — auto-selection runs at launch"
    fi
}

if ((rdse_print)); then
    rdse_tunableop_report
else
    rdna_tunableop || exit 1
fi

attention_backend=""
case $ATTN in
    fa | triton) rdna_select_attention "$ATTN" ;;
    none | off) : ;;
    *) rdna_die "ATTN must be fa, triton or none (got '$ATTN')." ;;
esac

rdna_mtp_args "${MTP:-0}"
if [[ -n ${SPEC_CONFIG:-} ]]; then
    spec_args=(--speculative-config "$SPEC_CONFIG")
fi

if [[ $EAGER == 1 ]]; then
    comp_config=""
elif [[ -n $COMPILATION_CONFIG ]]; then
    comp_config=$COMPILATION_CONFIG
else
    comp_config="{"
    [[ -n $COMPILE_MODE ]] && comp_config+="\"mode\":$COMPILE_MODE,"
    comp_config+="\"cudagraph_mode\":\"$CG_MODE\""
    if [[ -n $CG_PREFILL_SIZES || -n $CG_DECODE_REQ_SIZES ]]; then
        [[ -n $CG_PREFILL_SIZES ]] && comp_config+=",\"prefill_cudagraph_capture_token_sizes\":$CG_PREFILL_SIZES"
        [[ -n $CG_DECODE_REQ_SIZES ]] && comp_config+=",\"decode_cudagraph_capture_request_sizes\":$CG_DECODE_REQ_SIZES"
    elif [[ $CG_CAPTURE_SIZES == 1 ]]; then
        # capture_sizes is set by rdna_mtp_args() in rdna_launcher_common.sh.
        # shellcheck disable=SC2154
        comp_config+=",\"cudagraph_capture_sizes\":$capture_sizes"
    fi
    comp_config+="$CG_EXTRA}"
fi

case $SERVE_ENTRY in
    cli) cmd=("$VENV/bin/python" -m vllm.entrypoints.cli.main serve) ;;
    api) cmd=("$VENV/bin/python" -m vllm.entrypoints.openai.api_server) ;;
    *) rdna_die "SERVE_ENTRY must be 'cli' or 'api' (got '$SERVE_ENTRY')." ;;
esac
RUST_FRONTEND=${RUST_FRONTEND:-0}
if [[ $RUST_FRONTEND == 1 ]]; then
    [[ $SERVE_ENTRY == cli ]] || rdna_die "RUST_FRONTEND=1 requires SERVE_ENTRY=cli (got '$SERVE_ENTRY')."
    export VLLM_USE_RUST_FRONTEND=1
    export VLLM_RUST_FRONTEND_PATH=${VLLM_RUST_FRONTEND_PATH:-$source_dir/vllm/vllm-rs}
fi

cmd+=(--model "$MODEL")
[[ -n $SERVED_NAME ]] && cmd+=(--served-model-name "$SERVED_NAME")
[[ -n $HOST ]] && cmd+=(--host "$HOST")
cmd+=(--port "$PORT")
[[ -n $attention_backend ]] && cmd+=(--attention-backend "$attention_backend")
cmd+=(--tensor-parallel-size "$TP" --dtype float16)
(( PP > 1 )) && cmd+=(--pipeline-parallel-size "$PP")
[[ -n $PP_PARTITION ]] && export VLLM_PP_LAYER_PARTITION=$PP_PARTITION
[[ -n $BLOCK_SIZE ]] && cmd+=(--block-size "$BLOCK_SIZE")
[[ -n $REPLAYSSM_STATE_DTYPE ]] && cmd+=(--replayssm-state-dtype "$REPLAYSSM_STATE_DTYPE")
[[ -n $MAXLEN ]] && cmd+=(--max-model-len "$MAXLEN")
cmd+=(--max-num-seqs "$SEQS" --max-num-batched-tokens "$MAXBAT")
[[ -n $LPTH ]] && cmd+=(--long-prefill-token-threshold "$LPTH")
[[ -n $PREFILL_INTERVAL ]] && cmd+=(--prefill-schedule-interval "$PREFILL_INTERVAL")
[[ -n $DECODE_STALL_MS ]] && cmd+=(--decode-stall-budget-ms "$DECODE_STALL_MS")
[[ -n $DECODE_SHARE ]] && cmd+=(--decode-time-share "$DECODE_SHARE")
[[ -n $DECODE_STALL_MAX_OVERHEAD ]] && cmd+=(--decode-stall-max-overhead "$DECODE_STALL_MAX_OVERHEAD")
case ${DECODE_STALL_FIT_ALL,,} in
    1 | true) cmd+=(--decode-stall-fit-all) ;;
    0 | false) cmd+=(--no-decode-stall-fit-all) ;;
    "") ;;
    *) rdna_die "DECODE_STALL_FIT_ALL must be 1, 0, true, false, or empty (got '$DECODE_STALL_FIT_ALL')." ;;
esac
[[ -n $DIST_TIMEOUT ]] && cmd+=(--distributed-timeout-seconds "$DIST_TIMEOUT")
[[ -n $GMEM ]] && cmd+=(--gpu-memory-utilization "$GMEM")
# KV=auto: let vLLM size the cache from --gpu-memory-utilization after profiling.
[[ $KV != auto ]] && cmd+=(--kv-cache-memory-bytes "$KV")
if [[ $EAGER == 1 ]]; then
    cmd+=(--enforce-eager)
elif [[ -n $comp_config ]]; then
    cmd+=(--compilation-config "$comp_config")
fi
((${#spec_args[@]})) && cmd+=("${spec_args[@]}")

for feat in $FEATURES; do
    case $feat in
        trust-remote-code) cmd+=(--trust-remote-code) ;;
        prefix-caching)
            # vLLM enables prefix caching by default, so off must be explicit.
            if [[ $ENABLE_PREFIX_CACHING != 0 ]]; then
                cmd+=(--enable-prefix-caching)
            else
                cmd+=(--no-enable-prefix-caching)
            fi
            ;;
        prompt-tokens-details) cmd+=(--enable-prompt-tokens-details) ;;
        auto-tool) cmd+=(--enable-auto-tool-choice --tool-call-parser qwen3_coder) ;;
        reasoning) cmd+=(--reasoning-parser qwen3) ;;
        # explicit parser per lane: reasoning:mistral → --reasoning-parser mistral
        reasoning:*) cmd+=(--reasoning-parser "${feat#reasoning:}") ;;
        expert-parallel) cmd+=(--enable-expert-parallel) ;;
        language-model-only) cmd+=(--language-model-only) ;;
        skip-mm-profiling) cmd+=(--skip-mm-profiling) ;;
        mamba-align) cmd+=(--mamba-cache-mode align) ;;
        vision-cap)
            cmd+=(--limit-mm-per-prompt "$LIMIT_MM_PER_PROMPT" --mm-processor-kwargs "$MM_PROCESSOR_KWARGS")
            ;;
        *) rdna_die "unknown FEATURES token '$feat' in recipe '$rdse_recipe'." ;;
    esac
done

if ((ple_engram_disk)); then
    cmd+=(--engram-config '{"disk_offload":true}')
fi

if [[ -n ${EXTRA_ARGS:-} ]]; then
    read -r -a rdse_extra <<<"$EXTRA_ARGS"
    cmd+=("${rdse_extra[@]}")
fi

rdse_quote() {
    local s=$1
    s=${s//\'/\'\\\'\'}
    printf "'%s'" "$s"
}

RDSE_ENV_KEYS=(
    LD_LIBRARY_PATH ROCM_HOME ROCM_PATH HIP_PATH HIP_ROOT_DIR
    PYTHONPATH HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    HIP_VISIBLE_DEVICES VLLM_WORKER_MULTIPROC_METHOD GPU_MAX_HW_QUEUES ROCPROFILER_REGISTER_ENABLED
    VLLM_ROCM_USE_AITER VLLM_ROCM_USE_AITER_MOE VLLM_ROCM_MONO_DECODE
    VLLM_RAISE_ON_LOGIT_NANS VLLM_SERVER_DEV_MODE
    TORCH_BLAS_PREFER_HIPBLASLT VLLM_BATCH_INVARIANT
    VLLM_CACHE_ROOT TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR
    PYTORCH_TUNABLEOP_ENABLED PYTORCH_TUNABLEOP_TUNING
    PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED PYTORCH_TUNABLEOP_FILENAME
    PYTORCH_TUNABLEOP_RECORD_UNTUNED PYTORCH_TUNABLEOP_UNTUNED_FILENAME
    VLLM_USE_RDNA2_FA VLLM_USE_RDNA2_MLA VLLM_FA_RDNA2_GQA_DECODE VLLM_FA_RDNA2_GQA_MODE
    FLASH_ATTENTION_TRITON_AMD_ENABLE
    VLLM_USE_AOT_COMPILE VLLM_DISABLE_COMPILE_CACHE
    RDNA_DFLASH2_DRAFT_BF16
    VLLM_USE_BREAKABLE_CUDAGRAPH VLLM_RDNA_FUSED_HC VLLM_RDNA_HC_PREFILL_FUSED
    VLLM_GDN_HIP_PREFILL VLLM_RDNA_GDN_DH_PIPE VLLM_RDNA_FUSED_SE
    VLLM_RDNA_HC_COMBINE_QUANT VLLM_RDNA_QSA_DENSE_CAUSAL VLLM_RDNA_MTP_PREFILL_PRUNE
    VLLM_RDNA_MTP_MOE_QUANT
    VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD
    VLLM_RDNA_GDN_LEAPQUANT_PACK
    VLLM_RDNA_DENSE_INT8 VLLM_RDNA_DENSE_INT8_ONLY VLLM_RDNA_DENSE_INT8_EXCLUDE
    VLLM_HI2_ACT VLLM_RDNA2_HI2_ACT_MODE VLLM_HI2_PREFILL_MIN_TOKENS
    VLLM_RDNA_DENSE_W8A8_PREFILL VLLM_RDNA_DENSE_W8A8_MIN_ROWS VLLM_RDNA_DECODE_I8_MAX
    VLLM_RDNA_HC_W8A8_DOWN VLLM_RDNA_HC_W8A8_UP VLLM_RDNA_HC_I8_MAX
    VLLM_RDNA_W8A8_ASYM VLLM_RDNA_HC_W8A8_UP_ASYM
    VLLM_RDNA_W8A8_ROT VLLM_RDNA_W8A8_EXCLUDE
    VLLM_RDNA_W8A8_SHIFT VLLM_RDNA_W8A8_CALIB VLLM_RDNA_W8A8_CALIB_TOKENS
    VLLM_RDNA2_W4A8_SDOT4 VLLM_RDNA2_W4A8_DEBUG VLLM_RDNA2_W4A8_MIN_ROWS
    VLLM_RDNA2_W4A8_MOE_MIN_TOKENS VLLM_RDNA2_W4A8_SKIP_LONG_K_MAX_N
    VLLM_RDNA2_W4A8_BLOCK_M VLLM_RDNA_W4A8_KBLOCK
    VLLM_RDNA2_W4A16_RUNTIME_DISPATCH VLLM_RDNA2_AWQ_W8A8
    VLLM_RDNA_SMALLM_GEMM_MAX_BYTES
    VLLM_FORCE_CUSTOM_ALL_REDUCE VLLM_RDNA_AR VLLM_RDNA_AR_MAX_KB
    VLLM_RDNA_AR_ONESHOT_KB VLLM_RDNA_AR_TWOSHOT_KB VLLM_RDNA_AR_BLOCKS VLLM_RDNA_AR_PACE
    VLLM_USE_RUST_FRONTEND VLLM_RUST_FRONTEND_PATH
    VLLM_CAUSAL_CONV1D_RDNA2_FWD VLLM_CAUSAL_CONV1D_RDNA2_UPDATE
    VLLM_CAUSAL_CONV1D_RDNA2_SPEC_STATE
    VLLM_RDNA2_MOE_TILE8_MIN_TOKENS VLLM_RDNA_QSA_BLOCK_N VLLM_RDNA_QSA_SPLITS
    VLLM_RDNA_QSA_KV_RESIDENT_TOKENS
    VLLM_RDNA_HC_DOWN_TARGET VLLM_RDNA_HC_DOWN_SPLITS
    VLLM_RDNA_MOE_HIST_DIR VLLM_RDNA_MOE_HIST_MIN_TOKENS
    VLLM_EXPERT_STATS_DIR VLLM_EXPERT_STATS_INTERVAL_S VLLM_EXPERT_STATS_PAIRS
    VLLM_EXPERT_STATS_PAIRS_EVERY VLLM_EXPERT_STATS_DECODE_MAX_TOKENS
    VLLM_RDNA_EPLB_STATS_DIR VLLM_RDNA_EPLB_STATS_RING VLLM_RDNA_EPLB_STATS_HIST
    VLLM_RDNA_EPLB_STATS_EVERY VLLM_RDNA_EPLB_STATS_INTERVAL_S
    VLLM_RDNA_EPLB_STATS_DECODE_MAX VLLM_RDNA_EPLB_STATS_KERNEL
    VLLM_ENABLE_STARTUP_PLAN VLLM_TUNED_CONFIG_FOLDER
    VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS VLLM_KV_CACHE_MARGIN_FLOOR_MIB
    VLLM_PLE_CPU_OFFLOAD VLLM_PLE_OFFLOAD_READY_TIMEOUT VLLM_PLE_QUANT_DIR
    VLLM_INKLING2_MOE_OFFLOAD_SLOTS VLLM_INKLING2_MOE_OFFLOAD_COPY
    VLLM_INKLING2_MOE_OFFLOAD_POLICY VLLM_INKLING2_MOE_OFFLOAD_DECAY
    VLLM_INKLING2_MOE_OFFLOAD_PREFETCH VLLM_INKLING2_MOE_OFFLOAD_PREFETCH_TOPK
    VLLM_INKLING2_MOE_OFFLOAD_PREFETCH_MAX
    VLLM_MISTRAL5_LAYER_DEBUG
    VLLM_EXL3_DEBUG
    VLLM_RDNA_HINT_FLEX_COMPUTE_MODE RDNA_HINT_FLEX_GEMV RDNA_HINT_FLEX_GEMV_SPLIT
    RDNA_HINT_FLEX_FUSE_SILU RDNA_HINT_FLEX_PREFILL RDNA_HINT_FLEX_PREFILL_GEMM
    RDNA_HINT_FLEX_MOE_GROUPED_MIN
    VLLM_FA_RDNA2_UNFUSED_PREFILL VLLM_RDNA_GEMMA_RESIDUAL_DIRECT VLLM_RDNA_GDN_DECODE_INPLACE
    VLLM_RDNA_LM_HEAD_GEMV_MAX_M
    VLLM_INKLING2_LOOPCD_ALPHA VLLM_INKLING2_LOOPCD_MODE VLLM_INKLING2_LOOPCD_ADAPTIVE
    VLLM_INKLING2_LOOPCD_BETA VLLM_INKLING2_LOOPCD_BLEND_BLOCKS VLLM_INKLING2_LOOPCD_WEAK_PASS
    NCCL_P2P_LEVEL NCCL_P2P_DISABLE RCCL_P2P_NET_DISABLE RCCL_P2P_BATCH_ENABLE NCCL_PROTO
    RCCL_MSCCL_ENABLE
    HSA_FORCE_FINE_GRAIN_PCIE HSA_ENABLE_SDMA OMP_NUM_THREADS
    TOKENIZERS_PARALLELISM PYTHONFAULTHANDLER PYTORCH_CUDA_ALLOC_CONF
)

rdse_print_plan() {
    printf '# recipe:    %s (%s)\n' "$rdse_recipe" "$recipe_file"
    printf '# tunableop: %s\n' "$rdse_profile_line"
    printf '# entry:     %s\n' "$SERVE_ENTRY"
    printf '# ple:       %s%s\n' "$PLE" "${PLE_QUANT_DIR:+ ($PLE_QUANT_DIR)}"
    printf '# p2p:       %s\n' "$([[ $P2P == 0 ]] && echo 'off (no rdna_ar, RCCL over SHM)' || echo on)"
    printf '# gpus:      %s\n' "${rdse_gpu_line:-HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-}}"
    printf '\n# --- environment ---\n'
    for _key in "${RDSE_ENV_KEYS[@]}"; do
        if [[ -v $_key ]]; then
            printf 'export %s=%s\n' "$_key" "$(rdse_quote "${!_key}")"
        fi
    done
    printf '\n# --- command ---\n'
    local -a quoted=()
    for _a in "${cmd[@]}"; do
        quoted+=("$(rdse_quote "$_a")")
    done
    printf '%s\n' "${quoted[*]}"
}

if ((rdse_print)); then
    rdse_print_plan
    exit 0
fi

rdna_kill_stale
rdna_run_cwd
# VLLM_TREE is the caller's tree marker: rdna_init above has already resolved
# it into $source_dir / PYTHONPATH, so the engine never reads it -- drop it
# before the engine inherits it, so the env screener stops flagging it.
unset VLLM_TREE
# LAUNCH_WRAPPER prefixes only the server process (e.g. a rocprofv3 command
# line ending in "--"); wrapping this script instead breaks rocprofv3, whose
# tool cannot re-initialise across this exec.
# shellcheck disable=SC2086 # deliberately word-split
exec ${LAUNCH_WRAPPER:-} "${cmd[@]}"

#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# V620 W8A8 prefill profile for Qwen3.8-Flash-Next-W4A16 on 4x Radeon PRO V620
# (gfx1030, TP4/EP4). Serves the same frozen deployment as
# tools/rdna2/serve_v620_stable.sh with the opt-in INT8 W8A8 prefill paths on.
#
#   bash tools/rdna2/serve_v620_w8a8.sh            # foreground
#   bash tools/rdna2/serve_v620_w8a8.sh --dry-run  # resolved command only (idle GPUs)
#   setsid nohup bash tools/rdna2/serve_v620_w8a8.sh >/tmp/vllm-prod.log 2>&1 &
#
# Thin wrapper, like serve_v620_stable.sh: the runtime block, model/KV/PLE
# settings and the vLLM argv stay in serve_v620_stable.sh ->
# serve_v620_v031.sh, so this file only selects the quantizer profile. Override
# any key inline, e.g.
#   VLLM_RDNA_HC_W8A8_UP=0 bash tools/rdna2/serve_v620_w8a8.sh
#   VLLM_RDNA_W8A8_ASYM=0  bash tools/rdna2/serve_v620_w8a8.sh   # bit-exact rollback
#
# Measured 2026-11-28 on this box (4x V620, TP4/EP4, MTP2; PR #230):
#   quality vs the exact fp16 prefill (16 x 2048 doc tokens): KL 0.05686 vs
#   0.09834 nats/token, top-1 86.88% vs 83.08%, PPL 8.2021 vs 8.1918.
#   cold c=1 prefill 3788.7 tok/s at 4k and 3757.2 at 16k; 1k->256 c=1 decode
#   150.9 tok/s. The asymmetric quantizer costs no measurable speed (+0.13% /
#   +0.21% over absmax).
#   HC-up alone is worth +5.86% / +6.31% prefill at 4k/16k (16k TTFT -275 ms);
#   VLLM_RDNA_HC_W8A8_UP=0 is the higher-fidelity arm (KL 0.03142, top-1
#   89.98%) with dense W8A8 and HC down still enabled.
set -euo pipefail

# INT8 weight shadows of the dense fp16 projections and the native W8A8 sdot4
# prefill GEMMs. All opt-in in code (default 0), as in serve_v620_stable.sh.
export VLLM_RDNA_DENSE_INT8=${VLLM_RDNA_DENSE_INT8:-1}
export VLLM_RDNA_DENSE_INT8_ONLY=${VLLM_RDNA_DENSE_INT8_ONLY:-1}
export VLLM_RDNA_DENSE_W8A8_PREFILL=${VLLM_RDNA_DENSE_W8A8_PREFILL:-1}
export VLLM_RDNA_HC_W8A8_DOWN=${VLLM_RDNA_HC_W8A8_DOWN:-1}
export VLLM_RDNA_HC_W8A8_UP=${VLLM_RDNA_HC_W8A8_UP:-1}
# Asymmetric per-token int8 activation scale; 0 restores the pre-#230 absmax
# rule bit-exactly.
export VLLM_RDNA_W8A8_ASYM=${VLLM_RDNA_W8A8_ASYM:-1}
# Decode row caps of the merged #227 kernels (stable pins them too).
export VLLM_RDNA_DECODE_I8_MAX=${VLLM_RDNA_DECODE_I8_MAX:-32}
export VLLM_RDNA_HC_I8_MAX=${VLLM_RDNA_HC_I8_MAX:-16}

exec bash "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/serve_v620_stable.sh" "$@"

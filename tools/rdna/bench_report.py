# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Report TGR / TTFT / PREFILL / TOT from a vLLM bench result directory.

Every gfx1030 benchmark must report prompt processing, token generation and
TTFT — never TG alone. vLLM's "Total token throughput" mixes prompt and
output tokens and is not a substitute for either.

Column semantics (v2, receipts-1 review 2026-12-22):
- TGR    = output_throughput (total output / wall time), agg and per-req at
           the concurrency cap (per-req is honest only when every request
           decodes for the whole window — the arm shapes guarantee it).
- TTFT   = mean and median time-to-first-token: the per-request first-token
           wait, queueing included.
- PREFILL= total input / mean TTFT: the queue-drain prefill rate. Equals the
           per-request prefill rate at c=1 (sequential); at c>1 it includes
           queueing, so the honest per-request prefill number is TTFT itself
           plus the c=1 arm. The pre-c1 label "PP" (same formula) was
           mislabeled as a prefill rate at c>1 — warmup-16k proves ~771 tok/s
           per-req eager prefill while "PP=1675" was the queue-drain rate.
- TOT    = vLLM's total token throughput (prefill+decode mixed), for
           cross-checking only.
- in/out = server-reported token totals; guards against tokenizer/dataset
           drift between lanes.

Usage:
    python tools/rdna/bench_report.py <result-dir> [<result-dir> ...]
"""

import glob
import json
import os
import sys


def main(dirs: list[str]) -> int:
    for d in dirs:
        files = glob.glob(os.path.join(d, "*.json"))
        if not files:
            print(f"{d}: no result json")
            continue
        # Newest by mtime, not name: result dirs accumulate across sessions and
        # a lexical sort silently reports an older run's numbers.
        newest = max(files, key=os.path.getmtime)
        with open(newest) as fh:
            r = json.load(fh)
        total_input = r.get("total_input_tokens") or 0
        total_output = r.get("total_output_tokens") or 0
        ttft_ms = r.get("mean_ttft_ms") or 0.0
        med_ms = r.get("median_ttft_ms") or ttft_ms
        tg = r.get("output_throughput") or 0.0
        tt = r.get("total_token_throughput") or 0.0
        concurrency = r.get("max_concurrency") or 1
        # Queue-drain prefill rate; see docstring for why this is not "PP".
        pp = total_input / (ttft_ms / 1000.0) if ttft_ms else 0.0
        print(
            f"{os.path.basename(d):28s} "
            f"TGR={tg:7.2f} agg {tg / concurrency:6.2f}/req | "
            f"TTFT={ttft_ms / 1000:6.2f}s (med {med_ms / 1000:5.2f}s) | "
            f"PREFILL={pp:7.0f} tok/s agg | TOT={tt:6.1f} | "
            f"in={total_input} out={total_output}"
        )
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1:]))

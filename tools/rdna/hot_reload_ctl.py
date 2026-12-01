#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CLI helper for opt-in warm forward hot-reload over /collective_rpc.

Requires a server launched with ``VLLM_SERVER_DEV_MODE=1`` and
``VLLM_ENABLE_FORWARD_HOT_RELOAD=1`` (idle engine before swap/restore).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _post_rpc(
    base_url: str,
    method: str,
    *,
    args: list[str] | None = None,
    kwargs: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> Any:
    url = base_url.rstrip("/") + "/collective_rpc"
    payload = json.dumps(
        {
            "method": method,
            "args": args or [],
            "kwargs": kwargs or {},
            "timeout": timeout,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout + 10.0) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {"results": []}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"POST {url} -> HTTP {exc.code}: {body}") from exc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_status = sub.add_parser("status", help="Query warm forward hot-reload status")
    p_status.add_argument("url", help="Server base URL (e.g. http://127.0.0.1:18782)")

    p_swap = sub.add_parser("swap", help="SHA-verified warm swap + graph re-capture")
    p_swap.add_argument("url", help="Server base URL")
    p_swap.add_argument("module", help="Path to candidate Python module")
    p_swap.add_argument(
        "--no-recapture",
        action="store_true",
        help="Skip CUDA/HIP graph release and re-capture",
    )
    p_swap.add_argument("--timeout", type=float, default=120.0)

    p_rest = sub.add_parser("restore", help="Restore baseline forward + re-capture")
    p_rest.add_argument("url", help="Server base URL")
    p_rest.add_argument(
        "--no-recapture",
        action="store_true",
        help="Skip CUDA/HIP graph release and re-capture",
    )
    p_rest.add_argument("--timeout", type=float, default=120.0)

    args = ap.parse_args(argv)
    if args.cmd == "status":
        res = _post_rpc(args.url, "forward_hot_reload_status")
    elif args.cmd == "swap":
        mod_path = Path(args.module).expanduser().resolve()
        if not mod_path.is_file():
            print(f"error: candidate module not found: {mod_path}", file=sys.stderr)
            return 2
        sha = hashlib.sha256(mod_path.read_bytes()).hexdigest()
        res = _post_rpc(
            args.url,
            "hot_reload_forward",
            args=[str(mod_path), sha],
            kwargs={"recapture_graphs": "false" if args.no_recapture else "true"},
            timeout=args.timeout,
        )
    else:
        res = _post_rpc(
            args.url,
            "restore_forward",
            kwargs={"recapture_graphs": "false" if args.no_recapture else "true"},
            timeout=args.timeout,
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

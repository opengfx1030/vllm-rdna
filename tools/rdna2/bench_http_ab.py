#!/usr/bin/env python3
"""Plain-HTTP serving bench: identical client for both arms of an A/B, no vllm import.

Kept out of the vllm package on purpose: after a source update the tree's compiled
extensions may not match, and importing vllm would taint the measurement.
Rank arms on ``agg_out_tok_s`` (wall) or on the server's
``vllm:inter_token_latency_seconds`` delta (tools/rdna2/itl_cells.py), not on
``itl_ms_client_arrival``: it timestamps stream reads, which quantize to TCP
segments, so tokens arriving in one segment share a timestamp. Two identical
flag sets measured 4.0 vs 20.0 ms on the same cell (2026-11-18).
  bench_http_ab.py --prompt-tokens 1024 --max-tokens 512 --concurrency 1 --requests 4
"""
import argparse
import json
import http.client
import statistics
import threading
import time
import urllib.parse


class Client:
    def __init__(self, base, model, timeout=1800):
        u = urllib.parse.urlparse(base.rstrip("/"))
        self.host, self.port = u.hostname, u.port or 80
        self.prefix = u.path[:-3] if u.path.endswith("/v1") else u.path
        self.model, self.timeout = model, timeout

    def _post(self, path, body):
        c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        c.request("POST", self.prefix + path, json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
        c.close()
        if r.status != 200:
            raise RuntimeError("%s -> %d %s" % (path, r.status, data[:200]))
        return json.loads(data)

    def tokens(self, text):
        return self._post("/tokenize", {"model": self.model, "prompt": text,
                                           "add_special_tokens": False}).get("count")

    def stream(self, prompt, max_tokens):
        """Return (ttft, itl_list, n_out) for one request."""
        body = json.dumps({"model": self.model, "prompt": prompt, "max_tokens": max_tokens,
                           "temperature": 0.0, "ignore_eos": True, "stream": True,
                           "stream_options": {"include_usage": True}})
        c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        c.request("POST", self.prefix + "/v1/completions", body, {"Content-Type": "application/json"})
        r = c.getresponse()
        t0 = time.time()
        ttft = None
        stamps = []
        ntok_out = None
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ch = json.loads(payload)
            except ValueError:
                continue
            if ch.get("usage"):
                ntok_out = ch["usage"].get("completion_tokens")
            for choice in ch.get("choices") or []:
                if choice.get("text"):
                    if ttft is None:
                        ttft = time.time() - t0
                    stamps.append(time.time())
        c.close()
        itl = [b - a for a, b in zip(stamps, stamps[1:])]
        # Token-exact decode: usage.completion_tokens spans the same interval as the stream.
        if ntok_out and len(stamps) > 1:
            span = stamps[-1] - stamps[0]
            return (ttft, [span / (ntok_out - 1)] * (ntok_out - 1), ntok_out)
        return (ttft if ttft is not None else float("nan"), itl, len(stamps))


def build_prompt(client, target, seed="The quick brown fox jumps over the lazy dog. "):
    n = max(1, target // 10)
    text = seed * n
    got = client.tokens(text)
    while got and got > target * 1.06:
        n = int(n * target / got)
        text = seed * max(1, n)
        got = client.tokens(text)
    return text, got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="active")
    ap.add_argument("--prompt-tokens", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--requests", type=int, default=4)
    a = ap.parse_args()

    cl = Client(a.base, a.model)
    prompt, ntok = build_prompt(cl, a.prompt_tokens)
    out = [None] * a.requests

    def run(i):
        try:
            out[i] = cl.stream(prompt, a.max_tokens)
        except Exception as e:                                   # noqa: BLE001 - report, do not abort the arm
            out[i] = e

    t0 = time.time()
    for start in range(0, a.requests, a.concurrency):
        batch = list(range(start, min(start + a.concurrency, a.requests)))
        ts = [threading.Thread(target=run, args=(i,)) for i in batch]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    wall = time.time() - t0

    ok = [o for o in out if isinstance(o, tuple)]
    errs = [o for o in out if not isinstance(o, tuple)]
    if not ok:
        print(json.dumps({"error": str(errs[:1])}))
        return
    ttfts = [o[0] for o in ok]
    itls = [x for o in ok for x in o[1]]
    n_out = sum(o[2] for o in ok)
    dec = [o[2] / (sum(o[1]) or 1) for o in ok if o[1]]
    print(json.dumps({
        "prompt_tokens": ntok, "max_tokens": a.max_tokens,
        "concurrency": a.concurrency, "requests": a.requests, "errors": len(errs),
        "prefill_tok_s": round(ntok / statistics.mean(ttfts)),
        "decode_tok_s_per_req": round(statistics.mean(dec), 2),
        "ttft_s": round(statistics.mean(ttfts), 3),
        "itl_ms_client_arrival": round(1000 * statistics.mean(itls), 2) if itls else None,
        "agg_out_tok_s": round(n_out / wall, 2), "wall_s": round(wall, 1),
    }))


if __name__ == "__main__":
    main()

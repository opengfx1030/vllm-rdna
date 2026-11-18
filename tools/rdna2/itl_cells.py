#!/usr/bin/env python3
"""Decode A/B cells: server-side step ITL + client-side token counts.

vllm:inter_token_latency_seconds records one sample per decode step per
request on the engine-core clock (v1/metrics/stats.py:552-556), so it is
immune to TCP-segment quantization in the client but is a *step* time: the
per-token cost needs the acceptance (tokens/step) from the client.

Cells are prefix-warmed (one 2-token request) so the measured requests are
pure decode with no prefill chunk to interleave.
"""
import argparse
import http.client
import json
import sys
import threading
import time

M = 'vllm:inter_token_latency_seconds'
SENTS = [
    "The repository keeps its build recipes beside the tuning tables. ",
    "A scheduler that admits work early pays for it later in latency. ",
    "Three cards finish the same matmul at different times. ",
    "When the cache is full the oldest blocks are evicted first. ",
    "Measurements drift unless the same binary serves both arms. ",
    "A histogram removes the client from the measurement path. ",
    "Speculative drafts are accepted in runs of one to three tokens. ",
    "Every experiment needs a control boot to bound the noise floor. ",
]


def metrics(port):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request("GET", "/metrics")
    txt = c.getresponse().read().decode()
    c.close()
    buckets, cnt, sm = [], 0.0, 0.0
    for line in txt.splitlines():
        if not line.startswith(M):
            continue
        series, _, val = line.rpartition(" ")
        v = float(val)
        if series.startswith(M + '_bucket{'):
            buckets.append((float(series.split('le="')[1].split('"')[0]), v))
        elif series.startswith(M + '_count'):
            cnt = v
        elif series.startswith(M + '_sum'):
            sm = v
    return {"b": buckets, "n": cnt, "s": sm}


def delta(a, b):
    n = b["n"] - a["n"]
    s = b["s"] - a["s"]
    first = {le: c for le, c in a["b"]}
    out = {"steps": int(n), "itl_ms": round(1000 * s / n, 2) if n else None}
    for q, key in ((0.5, "itl_p50"), (0.99, "itl_p99")):
        target = q * n
        for le, c in b["b"]:
            if c - first.get(le, 0.0) >= target:
                out[key] = round(1000 * le, 1)
                break
        out.setdefault(key, None)
    return out


def stream(port, body):
    """Return output-token count for one streamed request."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    c.request("POST", "/v1/completions", json.dumps(body),
              {"Content-Type": "application/json"})
    r = c.getresponse()
    n = 0
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        p = line[5:].strip()
        if p == "[DONE]":
            break
        try:
            ch = json.loads(p)
        except ValueError:
            continue
        if ch.get("usage"):
            n = ch["usage"].get("completion_tokens") or n
        else:
            n += sum(1 for ch2 in (ch.get("choices") or []) if ch2.get("text"))
    c.close()
    return n


def prompt_for(n_tokens, port):
    """Build a ~n_tokens prompt; the server's tokenize route is /tokenize (no /v1)."""
    text = "".join(SENTS[i % len(SENTS)] for i in range(max(1, n_tokens // 11)))
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    c.request("POST", "/tokenize", json.dumps(
        {"model": "active", "prompt": text, "add_special_tokens": False}),
        {"Content-Type": "application/json"})
    got = json.loads(c.getresponse().read()).get("count")
    c.close()
    return text, got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--out", default="itl_cells_results.jsonl")
    a = ap.parse_args()

    cells = [("1k/c1", 1024, 256, 1, 3), ("1k/c4", 1024, 256, 4, 3),
             ("1k/c8", 1024, 256, 8, 2), ("16k/c4", 16384, 256, 4, 2)]
    rows = []
    for name, ptok, mtok, conc, reps in cells:
        prompt, ntok = prompt_for(ptok, a.port)
        stream(a.port, {"model": "active", "prompt": prompt, "max_tokens": 2,
                        "temperature": 0.0, "ignore_eos": True})
        for rep in range(reps):
            before = metrics(a.port)
            tot = [0] * conc
            t0 = time.time()

            def run(i):
                tot[i] = stream(a.port, {"model": "active", "prompt": prompt,
                                         "max_tokens": mtok, "temperature": 0.0,
                                         "ignore_eos": True})

            ts = [threading.Thread(target=run, args=(i,)) for i in range(conc)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            wall = time.time() - t0
            d = delta(before, metrics(a.port))
            outs = sum(tot)
            acc = round(outs / d["steps"], 2) if d["steps"] else None
            d.update({"arm": a.arm, "cell": name, "rep": rep,
                      "prompt_tokens": ntok, "conc": conc, "out_tokens": outs,
                      "accept": acc, "wall_s": round(wall, 2),
                      "tok_s_per_req": round(1000 / d["itl_ms"] * acc, 2)
                      if d["itl_ms"] and acc else None,
                      "agg_tok_s": round(outs / wall, 1) if wall else None})
            rows.append(d)
            print(json.dumps(d), flush=True)

    probes = [("The capital of France is", "Paris"), ("17 * 23 =", "391"),
              ("def add(a, b):\n    return", "a + b")]
    texts, ok = [], 0
    for p, want in probes:
        c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=300)
        c.request("POST", "/v1/completions", json.dumps({
            "model": "active", "prompt": p, "max_tokens": 40,
            "temperature": 0.0, "stop": ["\n\n"]}), {"Content-Type": "application/json"})
        t = json.loads(c.getresponse().read())["choices"][0]["text"]
        c.close()
        texts.append(t[:50])
        ok += want.lower() in t.lower()
    coh = {"arm": a.arm, "cell": "coherence", "probes_ok": f"{ok}/{len(probes)}",
           "texts": texts}
    print(json.dumps(coh), flush=True)
    rows.append(coh)
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    sys.exit(main())

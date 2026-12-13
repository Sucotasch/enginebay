"""Benchmark any OpenAI-compatible server with our standard protocol.

    python scripts/bench_http.py --url http://127.0.0.1:8111 --ctx 131072 --tokens 250 --runs 2

Same shape as the llama.cpp benches: a short prompt, a cold deep prompt at a quarter of the
context, then N runs of a fixed generation. Tokens are counted from `usage`, never from chunks.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine_diag as diag  # noqa: E402

FILLER = ("The harbour office keeps a ledger of arrivals, departures and repairs. ")
PROMPTS = [
    "Write a Python function that merges two sorted lists efficiently, with tests.",
    "Explain how a merge sort works, then write a short story about a lighthouse.",
]


def post(url: str, payload: dict, timeout: float = 3600) -> dict:
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--tokens", type=int, default=250)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    snap = diag.vram_snapshot()
    print(f"  {a.label or a.url} | ctx {a.ctx} | free VRAM {snap.get('free_mb')} MB", flush=True)

    body = f"[r {time.time():.6f}] " + FILLER * 300
    t = time.time()
    r = post(a.url, {"messages": [{"role": "user", "content": body}],
                     "max_tokens": 4, "temperature": 0.0})
    pt = (r.get("usage") or {}).get("prompt_tokens", 0) or 1
    pp_small = pt / (time.time() - t)

    deep = int(a.ctx * 0.25)
    body = f"[d {time.time():.6f}] " + FILLER * max(1, int(deep * 3.2 // 60))
    t = time.time()
    r = post(a.url, {"messages": [{"role": "user", "content": body}],
                     "max_tokens": 4, "temperature": 0.0})
    dt = time.time() - t
    dpt = (r.get("usage") or {}).get("prompt_tokens", 0) or 1
    pp_deep = dpt / dt
    print(f"  prefill {pt} tok = {pp_small:.0f} t/s | {dpt} tok = {pp_deep:.0f} t/s ({dt:.1f}s)",
          flush=True)

    tgs = []
    for pr in PROMPTS[:a.runs]:
        t = time.time()
        r = post(a.url, {"messages": [{"role": "user", "content": pr}],
                         "max_tokens": a.tokens, "temperature": 0.7})
        ct = (r.get("usage") or {}).get("completion_tokens", 0) or 1
        tps = ct / (time.time() - t)
        tgs.append(round(tps, 2))
        print(f"  run: {ct} tok = {tps:.2f} t/s", flush=True)

    snap2 = diag.vram_snapshot()
    print(f"  decode MEDIAN {statistics.mean(tgs):.2f} {tgs} | free VRAM after {snap2.get('free_mb')} MB",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

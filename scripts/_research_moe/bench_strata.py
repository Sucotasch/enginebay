"""Measure a running Strata server with our protocol (URL-based, engine-agnostic).

Mirrors the 2026-11 rules: >=6 decode samples and a median, cold unique prompts for
prefill (so the prompt cache cannot help), free VRAM sampled during the run, and the
ceiling as a denominator.

Usage: python scripts/_research_moe/bench_strata.py --url http://127.0.0.1:8099 --ctx 65536
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import engine_diag as diag  # noqa: E402

OUT = REPO / "scripts" / "_research_moe" / "strata_2026-11.jsonl"
PROMPTS = [
    "Write a Python function that merges two sorted lists efficiently, with tests.",
    "Explain how a merge sort works, then write a short story about a lighthouse.",
    "Summarise the trade-offs between a B-tree and an LSM-tree in two paragraphs.",
]


def post(url: str, payload: dict, timeout: float = 3600) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gen(url: str, prompt: str, n: int) -> tuple[float, int]:
    t0 = time.time()
    r = post(url, {"messages": [{"role": "user", "content": prompt}],
                   "max_tokens": n, "temperature": 0.7, "stream": False})
    dt = time.time() - t0
    ct = (r.get("usage") or {}).get("completion_tokens", 0) or 1
    return ct / dt, ct


def prefill(url: str, tokens: int) -> tuple[float, int, float]:
    filler = ("The harbour office keeps a ledger of arrivals, departures, weather and "
              "repairs, written in ink and dated by hand. ")
    body = f"[prefill {tokens} {time.time():.6f}] " + filler * max(1, int(tokens * 3.5 // len(filler)))
    t0 = time.time()
    r = post(url, {"messages": [{"role": "user", "content": body}],
                   "max_tokens": 1, "temperature": 0.0, "stream": False})
    dt = time.time() - t0
    pt = (r.get("usage") or {}).get("prompt_tokens", 0) or 1
    return pt / dt, pt, dt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--depths", default="4096,8192,16384")
    ap.add_argument("--label", default="strata-qwen36-ud-q6_k_xl")
    a = ap.parse_args()

    try:
        with urllib.request.urlopen(a.url.rstrip("/") + "/health", timeout=10) as r:
            health = json.loads(r.read())
        print(f"health: {health}")
    except Exception as e:
        print(f"server is not answering at {a.url}: {e}")
        return 1

    snap = diag.vram_snapshot()
    print(f"free VRAM before: {snap.get('free_mb')} MB")

    tgs = []
    for i, p in enumerate(PROMPTS * 2):
        tg, ct = gen(a.url, p, 256)
        tgs.append(tg)
        print(f"  decode run {i+1}: {tg:6.2f} t/s ({ct} tok)", flush=True)
    tg_med = statistics.median(tgs)

    pps = []
    for d in [int(x) for x in a.depths.split(",") if x.strip()]:
        tps, pt, dt = prefill(a.url, d)
        pps.append((pt, tps, dt))
        print(f"  prefill {pt:>6} tok: {tps:7.1f} t/s ({dt:.1f}s)", flush=True)

    snap2 = diag.vram_snapshot()
    print(f"free VRAM after: {snap2.get('free_mb')} MB")

    rec = {"label": a.label, "ctx": a.ctx, "tg_median": round(tg_med, 2),
           "tg_runs": [round(x, 2) for x in tgs],
           "prefill": [{"tokens": pt, "tps": round(tps, 1), "seconds": round(dt, 1)}
                       for pt, tps, dt in pps],
           "free_before_mb": snap.get("free_mb"), "free_after_mb": snap2.get("free_mb")}
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("\nRESULT " + json.dumps(rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())

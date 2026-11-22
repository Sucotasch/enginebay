"""Prefill throughput vs prompt depth, one server session, one model.

The needle run hit a 30-minute timeout on a 51.6K-token prompt, which contradicts
the 573 t/s measured at 4.2K. This measures the curve directly so the claim is
quantified instead of extrapolated: 4K, 8K, 16K, 32K in a single session.

Usage: python prefill_curve.py --server <exe> --model <gguf> --params "<params>"
"""
import argparse
import json
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOG = REPO / "scripts" / "_research_moe" / "_srv_curve.log"
OUT = REPO / "scripts" / "_research_moe" / "prefill_curve_2026-11.jsonl"
DEPTHS = [4096, 8192, 16384, 32768]


def post(url: str, prompt: str, timeout: float) -> dict:
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 data=json.dumps({"messages": [{"role": "user", "content": prompt}],
                                                  "max_tokens": 1, "temperature": 0.0,
                                                  "stream": False}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_health(url: str, limit_s: float = 900) -> bool:
    t0 = time.time()
    while time.time() - t0 < limit_s:
        try:
            with urllib.request.urlopen(url + "/health", timeout=3) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--params", default="")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--depths", default="4096,8192,16384,32768")
    ap.add_argument("--budget", type=float, default=1800.0,
                    help="per-depth time budget, seconds")
    a = ap.parse_args()
    depths = [int(x) for x in a.depths.split(",") if x.strip()]

    args = [a.server, "-m", a.model, *shlex.split(a.params.replace("\\", "\\\\")),
            "--host", "127.0.0.1", "--port", str(a.port)]
    log = open(LOG, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(args, cwd=str(Path(a.server).parent),
                            stdout=subprocess.DEVNULL, stderr=log)
    url = f"http://127.0.0.1:{a.port}"
    rows = []
    try:
        if not wait_health(url):
            print("server never became healthy")
            return 1
        print("healthy; measuring prefill curve", flush=True)
        filler = ("The harbour office keeps a ledger of arrivals, departures, weather "
                  "and repairs, written in ink and dated by hand. ")
        # each depth gets a unique prefix so the prompt cache cannot help
        for d in depths:
            stamp = f"[run {d} {time.time():.0f}] "
            body = stamp + filler * max(1, int(d * 3.5 // len(filler)))
            t0 = time.time()
            try:
                r = post(url, body, timeout=a.budget)
            except Exception as e:
                dt = time.time() - t0
                print(f"  {d:>6} tokens: FAILED after {dt:.0f}s ({type(e).__name__})",
                      flush=True)
                rows.append({"depth": d, "ok": False, "seconds": round(dt),
                             "error": type(e).__name__})
                with open(OUT, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rows[-1]) + "\n")
                continue
            dt = time.time() - t0
            pt = (r.get("usage") or {}).get("prompt_tokens", 0) or 1
            tps = pt / dt
            print(f"  {pt:>6} tokens in {dt:7.1f}s = {tps:6.1f} t/s", flush=True)
            rows.append({"depth": d, "tokens": pt, "seconds": round(dt, 1),
                         "tps": round(tps, 1), "ok": True})
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(rows[-1]) + "\n")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()

    print("\n=== prefill curve ===", flush=True)
    for r in rows:
        if r.get("ok"):
            print(f"  {r['tokens']:>6} tok  {r['tps']:>7.1f} t/s  ({r['seconds']}s)", flush=True)
        else:
            print(f"  {r['depth']:>6} tok  FAILED ({r['seconds']}s, {r.get('error')})",
                  flush=True)
    ok = [r for r in rows if r.get("ok")]
    if len(ok) >= 2:
        print(f"\n  first {ok[0]['tps']} t/s at {ok[0]['tokens']} tokens -> "
              f"{ok[-1]['tps']} t/s at {ok[-1]['tokens']} "
              f"({ok[-1]['tps']/ok[0]['tps']*100:.0f}% of the shallow rate)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

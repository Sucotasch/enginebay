"""Where is the largest CONTEXT that still gives stable, normal numbers on this card?

64K was picked because it is our floor, not because it was measured. The dense 27B
(13.54 GB) on beellama v0.5.0 stable with KVarN at 64K leaves ~750 MB free and is stable;
at 96K it leaves ~150 MB and swings 25.85-33.43 t/s. So the boundary is somewhere between.

Ladder: one server per context, free VRAM after load, two 250-token generations (their
difference is a within-run stability probe), then teardown verified before the next point.

Usage: python probe_ctx_ladder.py --engine bee050s --ctxs 65536,73728,81920,90112,98304
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import engine_diag as diag  # noqa: E402

PORT = 8099
MODEL = r"G:\Ai\Models\qwen3.8-27b-IQ4_XS\qwen3.8-27b-IQ4_XS-pure.gguf"
OUT = REPO / "scripts" / "_research_moe" / "ctx_ladder_2026-11.jsonl"
PROMPT = "Write a Python function that merges two sorted lists efficiently, with tests."

COMMON = ["-np", "1", "-ngl", "99", "-fa", "on", "--jinja", "--reasoning", "auto",
          "--temp", "1.0", "--min-p", "0.0", "--top-p", "0.95", "--top-k", "20",
          "--presence-penalty", "0.0", "--repeat-penalty", "1.0", "--no-mmproj-offload",
          "--host", "127.0.0.1", "--port", str(PORT)]

ENGINES = {
    "bee050s": (
        REPO / "beellama.cpp" / "versions" / "v0.5.0-cuda-13.5" / "llama-server.exe",
        lambda ctx: ["-c", str(ctx), "-b", "1024", "-ub", "256", "--kv-unified",
                     "--cache-type-k", "kvarn5", "--cache-type-v", "kvarn4",
                     "--kv-tail-tokens", "1024", "-t", "5", "-tb", "6", *COMMON]),
    "b12628": (
        REPO / "llama.cpp" / "versions" / "b12628-cuda-13.5" / "llama-server.exe",
        lambda ctx: ["-c", str(ctx), "-b", "2048", "-ub", "512", "--kv-unified",
                     "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
                     "-t", "5", "-tb", "6", *COMMON]),
}


def wait_free(min_mb: int = 15000, limit_s: float = 240):
    t0 = time.time()
    while time.time() - t0 < limit_s:
        free = diag.vram_snapshot().get("free_mb") or 0
        if free >= min_mb:
            return free
        time.sleep(5)
    return None


def gen(n: int = 250) -> float:
    payload = {"messages": [{"role": "user", "content": PROMPT}],
               "max_tokens": n, "temperature": 0.7, "stream": False}
    t = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        body = json.loads(r.read())
    ct = (body.get("usage") or {}).get("completion_tokens", 0) or 1
    return ct / (time.time() - t)


def point(engine: str, ctx: int) -> dict:
    srv, mk = ENGINES[engine]
    free = wait_free()
    if free is None:
        return {"engine": engine, "ctx": ctx, "ok": False, "error": "gpu busy"}
    res = {"engine": engine, "ctx": ctx, "free_before": free}
    logp = REPO / "scripts" / "_research_moe" / f"_ladder_{engine}_{ctx}.log"
    log = open(logp, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen([str(srv), "-m", MODEL, *mk(ctx)], cwd=str(srv.parent),
                         stdout=subprocess.DEVNULL, stderr=log)
    try:
        t0 = time.time()
        ok = False
        while time.time() - t0 < 600:
            if p.poll() is not None:
                res.update(ok=False, error=f"died rc={p.returncode}")
                print(f"  {engine} c={ctx}: DIED rc={p.returncode}", flush=True)
                return res
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        ok = True
                        break
            except Exception:
                pass
            time.sleep(2)
        if not ok:
            res.update(ok=False, error="health timeout")
            return res
        load = time.time() - t0
        time.sleep(3)
        free_load = diag.vram_snapshot().get("free_mb")
        tgs = [round(gen(250), 2) for _ in range(2)]
        spread = round(max(tgs) - min(tgs), 2)
        res.update(ok=True, load_s=round(load), free_at_load=free_load, tgs=tgs,
                   tg=round(statistics.mean(tgs), 2), spread=spread, log=logp.name)
        print(f"  {engine} c={ctx:>6}: free@load={free_load:>4} MB  tg={res['tg']:6.2f} "
              f"{tgs} spread={spread:5.2f}  load={load:.0f}s", flush=True)
    finally:
        p.terminate()
        try:
            p.wait(timeout=25)
        except Exception:
            p.kill()
        log.close()
        back = wait_free(limit_s=180)
        print(f"  {engine} c={ctx:>6}: teardown free={back} MB", flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="bee050s", choices=sorted(ENGINES))
    ap.add_argument("--ctxs", default="65536,73728,81920,90112,98304")
    a = ap.parse_args()
    ctxs = [int(x) for x in a.ctxs.split(",") if x.strip()]
    print(f"=== {a.engine}: context ladder {ctxs} ===", flush=True)
    results = [point(a.engine, c) for c in ctxs]
    print("\n=== ladder summary ===")
    print(f"  {'ctx':>7} {'free@load':>10} {'tg':>7} {'spread':>7}  verdict")
    for r in results:
        if not r.get("ok"):
            print(f"  {r['ctx']:>7} {'-':>10} {'-':>7} {'-':>7}  FAIL {r.get('error')}")
            continue
        free = r["free_at_load"]
        stable = r["spread"] <= 2.0
        head = free >= 600
        verdict = "stable, good headroom" if (stable and head) else \
                  "stable but thin" if stable else "UNSTABLE"
        print(f"  {r['ctx']:>7} {free:>10} {r['tg']:>7.2f} {r['spread']:>7.2f}  {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Same-file A/B: llama.cpp on a model Strata was measured on.

The Strata run used `Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf` (32.61 GB, with the MTP layer).
Our 40.8 t/s reference was a DIFFERENT file (plain Q6_K, 26.56 GB), so this runs
llama.cpp on the exact same bytes to isolate the engine.

The file is 6 GB bigger, so the VRAM-edge shifts: the ladder covers more CPU-expert
layers than the old preset, plus the all-experts-on-host + cache config.

Usage: python bench_llamacpp_ab.py --model <gguf> --ctx 65536
"""
import json
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import engine_diag as diag  # noqa: E402

PORT = 8099
SRV = REPO / "llama.cpp" / "versions" / "b12628-cuda-13.5" / "llama-server.exe"
OUT = REPO / "scripts" / "_research_moe" / "samefile_ab_2026-11.jsonl"
LOG = REPO / "scripts" / "_research_moe" / "_srv_ab.log"
PROMPTS = [
    "Write a Python function that merges two sorted lists efficiently, with tests.",
    "Explain how a merge sort works, then write a short story about a lighthouse.",
]

# (label, ncmoe, cache_mib)  ncmoe=None means plain -cmoe with a cache
SUITE = [
    ("ncmoe21", 21, 0),
    ("ncmoe24", 24, 0),
    ("ncmoe27", 27, 0),
    ("cmoe_cache11g", None, 11000),
]


def post(payload: dict, timeout: float = 3600) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gen(prompt: str, n: int) -> float:
    t0 = time.time()
    r = post({"messages": [{"role": "user", "content": prompt}],
              "max_tokens": n, "temperature": 0.7, "stream": False})
    ct = (r.get("usage") or {}).get("completion_tokens", 0) or 1
    return ct / (time.time() - t0)


def prefill(tokens: int) -> tuple[float, int]:
    filler = ("The harbour office keeps a ledger of arrivals, departures, weather and "
              "repairs, written in ink and dated by hand. ")
    body = f"[ab {tokens} {time.time():.6f}] " + filler * max(1, int(tokens * 3.5 // len(filler)))
    t0 = time.time()
    r = post({"messages": [{"role": "user", "content": body}],
              "max_tokens": 1, "temperature": 0.0, "stream": False})
    dt = time.time() - t0
    pt = (r.get("usage") or {}).get("prompt_tokens", 0) or 1
    return pt / dt, pt


def run(label: str, model: str, ctx: int, ncmoe, cache: int) -> dict:
    args = [str(SRV), "-m", model, "-c", str(ctx), "-np", "1", "-ngl", "99", "-fa", "on",
            "-t", "5", "-tb", "6", "-b", "2048", "-ub", "512",
            "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
            "--jinja", "--load-mode", "none",
            "--temp", "1.0", "--min-p", "0.05", "--top-p", "0.95", "--top-k", "64"]
    if ncmoe is None:
        args += ["-cmoe"]
    else:
        args += ["--n-cpu-moe", str(ncmoe)]
    if cache:
        args += ["--moe-cache-mib", str(cache)]
    args += ["--host", "127.0.0.1", "--port", str(PORT)]

    print(f"\n===== {label} =====", flush=True)
    log = open(LOG, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(args, cwd=str(SRV.parent), stdout=subprocess.DEVNULL, stderr=log)
    res = {"label": label, "ctx": ctx, "ncmoe": ncmoe, "cache_mib": cache, "model": Path(model).name}
    try:
        t0 = time.time()
        ok = False
        while time.time() - t0 < 900:
            if p.poll() is not None:
                res.update(ok=False, error=f"died rc={p.returncode}")
                print(f"  DIED rc={p.returncode}", flush=True)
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
        time.sleep(3)
        snap = diag.vram_snapshot()
        runs = []
        for i, pr in enumerate(PROMPTS * 3):
            tg = gen(pr, 256)
            runs.append(round(tg, 2))
            print(f"  decode {i+1}: {tg:6.2f} t/s", flush=True)
        pps = []
        for depth in (3072, 6144, 12288):
            tps, pt = prefill(depth)
            pps.append({"tokens": pt, "tps": round(tps, 1)})
            print(f"  prefill {pt:>6} tok: {tps:7.1f} t/s", flush=True)
        import statistics
        res.update(ok=True, tg_median=round(statistics.median(runs), 2), runs=runs,
                   prefill=pps, free_mb=snap.get("free_mb"),
                   load_s=round(time.time() - t0))
    finally:
        p.terminate()
        try:
            p.wait(timeout=20)
        except Exception:
            p.kill()
        log.close()
        time.sleep(6)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    return res


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", type=int, default=65536)
    a = ap.parse_args()
    results = [run(label, a.model, a.ctx, ncmoe, cache) for label, ncmoe, cache in SUITE]
    print("\n===== SAME-FILE A/B (llama.cpp) =====")
    for r in results:
        print(f"  {r['label']:<16} tg={r.get('tg_median')} prefill={[p['tps'] for p in r.get('prefill', [])]} "
              f"free={r.get('free_mb')} load={r.get('load_s')}s"
              + ("" if r.get("ok") else f"  FAIL {r.get('error')}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Gemma-4-26B-A4B: heretic Q4_K_M (15.71 GB) vs google Q6_K_L (21.46 GB).

Both are the same architecture (30 blocks, 128 experts x8 + 1 shared). The Q6_K_L is 5.75 GB
bigger, so it needs more expert layers on the CPU to keep the headroom our rule demands.
This measures each variant at 96K with the preset's own flags, reporting free VRAM, a 4.2K
prefill and two 250-token generations.

Usage: python bench_gemma_variants.py --config heretic_6 | q6_6 | q6_12 | q6_18 | q6_24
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
SRV = REPO / "beellama.cpp" / "versions" / "v0.5.0-cuda-13.5" / "llama-server.exe"
DIR = Path(r"G:\Ai\Models\Gemma Heretic")
OUT = REPO / "scripts" / "_research_moe" / "gemma_variants_2026-12.jsonl"
LOG = REPO / "scripts" / "_research_moe" / "_srv_gemma.log"

HERETIC = DIR / "gemma-4-26b-a4b-it-heretic.q4_k_m.gguf"
Q6 = DIR / "google_gemma-4-26B-A4B-it-Q6_K_L.gguf"

PROMPTS = [
    "Write a Python function that merges two sorted lists efficiently, with tests.",
    "Explain how a merge sort works, then write a short story about a lighthouse.",
]
PREFILL = ("Please summarize the following text. " +
           ("The harbour office keeps a ledger of arrivals, departures and repairs. " * 300))

BASE = ["-c", "98304", "-np", "1", "-ngl", "99", "-fa", "on", "-t", "5", "-tb", "6",
        "-ctk", "q4_0", "-ctv", "q4_0", "-b", "2048", "-ub", "512", "--kv-unified",
        "--load-mode", "none", "--jinja", "--warmup",
        "--temp", "1.0", "--min-p", "0.05", "--top-p", "0.95", "--top-k", "64",
        "--reasoning", "off", "--host", "127.0.0.1", "--port", str(PORT)]

CONFIGS = {}
CONFIGS["heretic_6"] = (HERETIC, BASE + ["--n-cpu-moe", "6"])
for n in (6, 12, 18, 24):
    CONFIGS[f"q6_{n}"] = (Q6, BASE + ["--n-cpu-moe", str(n)])


def post(payload: dict, timeout: float = 2400) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_clean(limit_s: float = 240):
    t0 = time.time()
    while time.time() - t0 < limit_s:
        free = diag.vram_snapshot().get("free_mb") or 0
        if free >= 14800:
            return free
        time.sleep(5)
    return None


def run(label: str) -> dict:
    model, params = CONFIGS[label]
    if not model.is_file():
        print(f"  {label}: model missing {model.name}")
        return {"label": label, "ok": False, "error": "model missing"}
    free = wait_clean()
    if free is None:
        print(f"  {label}: GPU not clean")
        return {"label": label, "ok": False, "error": "not clean"}
    print(f"\n=== {label} ({model.name}) ===", flush=True)
    log = open(LOG, "w", encoding="utf-8", errors="replace")
    t_launch = time.time()
    p = subprocess.Popen([str(SRV), "-m", str(model), *params], cwd=str(SRV.parent),
                         stdout=subprocess.DEVNULL, stderr=log)
    res = {"label": label, "model": model.name, "ctx": 98304}
    try:
        ok = False
        while time.time() - t_launch < 900:
            if p.poll() is not None:
                tail = LOG.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
                res.update(ok=False, error=f"died rc={p.returncode}")
                print(f"  DIED rc={p.returncode}: {tail[-1][:130] if tail else ''}", flush=True)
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
        load = time.time() - t_launch
        time.sleep(3)
        snap = diag.vram_snapshot()
        print(f"  loaded {load:.0f}s | free {snap.get('free_mb')} MB", flush=True)

        t = time.time()
        r = post({"messages": [{"role": "user", "content": PREFILL}],
                  "max_tokens": 4, "temperature": 0.0, "stream": False})
        pt = (r.get("usage") or {}).get("prompt_tokens", 0) or 1
        pp = pt / (time.time() - t)
        tgs = []
        for pr in PROMPTS:
            t = time.time()
            r = post({"messages": [{"role": "user", "content": pr}],
                      "max_tokens": 250, "temperature": 0.7, "stream": False})
            ct = (r.get("usage") or {}).get("completion_tokens", 0) or 1
            tgs.append(round(ct / (time.time() - t), 2))
        res.update(ok=True, load_s=round(load), free_mb=snap.get("free_mb"),
                   pp=round(pp, 1), pp_tokens=pt, tg=round(statistics.mean(tgs), 2), tg_runs=tgs)
        print(f"  pp {pt} tok = {res['pp']} t/s | tg {res['tg']} {tgs}", flush=True)
    finally:
        p.terminate()
        try:
            p.wait(timeout=25)
        except Exception:
            p.kill()
        log.close()
        time.sleep(5)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    a = ap.parse_args()
    r = run(a.config)
    print("RESULT " + json.dumps(r, ensure_ascii=False))
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())

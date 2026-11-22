"""Inkling 2 Mini on b12628: expert-placement x MoE-cache x DSpark suite.

Baseline measured 2026-11-22 with `-cmoe` (all experts in RAM): 16.8 t/s decode
and only 28 t/s prefill at 96K - prefill is CPU-bound because every routed
expert is computed on the 2014-era 6-core. This suite tests whether keeping some
expert layers on the GPU (--n-cpu-moe N) buys prefill back, and whether the
DSpark drafter lifts decode.

Each config prints: load time, free VRAM, warmup, 2 measured gens, ~4.2k prefill.
"""
import json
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
MODEL = (r"G:\Ai\Models\Inkling-2-Mini-Uncensored-Q4_0-Q8_0.gguf"
         r"\Inkling-2-Mini-Uncensored-Q4_0-Q8_0.gguf")
DRAFT = str(REPO / "scripts" / "_research_moe" / "_dspark-Inkling-2-Mini-Q8_0.gguf")
OUT = REPO / "scripts" / "_research_moe" / "inkling_2026-11.jsonl"
LOG = REPO / "scripts" / "_research_moe" / "_srv_inkling.log"

PROMPTS = [
    "Write a Python function that merges two sorted lists efficiently, with tests.",
    "Explain how a merge sort works, then write a short story about a lighthouse.",
]

# (label, ctx, ncmoe, cache_mib, batch, ubatch, use_dspark)
SUITE = [
    ("96k_ncmoe24_c10g",     98304, 24, 10000, 2048, 512, False),  # = -cmoe (baseline)
    ("96k_ncmoe20_c6g",      98304, 20,  6000, 2048, 512, False),
    ("96k_ncmoe16_c3g",      98304, 16,  3000, 2048, 512, False),
    ("96k_ncmoe12_c0",       98304, 12,     0, 2048, 512, False),
    ("96k_best_dspark",      98304, 20,  6000, 2048, 512, True),
]


def post(payload: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gen(prompt: str, n: int) -> tuple[float, int]:
    t0 = time.time()
    r = post({"messages": [{"role": "user", "content": prompt}],
              "max_tokens": n, "temperature": 0.7, "stream": False})
    dt = time.time() - t0
    ct = r.get("usage", {}).get("completion_tokens", 0) or 1
    return ct / dt, ct


def pp_shot() -> float:
    lp = ("Please summarize the following text. " +
          ("The quick brown fox jumps over the lazy dog near the river bank at dawn. " * 260))
    t0 = time.time()
    r = post({"messages": [{"role": "user", "content": lp}],
              "max_tokens": 4, "temperature": 0.0, "stream": False})
    pt = r.get("usage", {}).get("prompt_tokens", 0) or 1
    return pt / (time.time() - t0)


def run(cfg) -> dict:
    label, ctx, ncmoe, cache, b, ub, dspark = cfg
    args = [str(SRV), "-m", MODEL,
            "-c", str(ctx), "-np", "1", "-ngl", "99", "-fa", "on",
            "-t", "5", "-tb", "6", "-b", str(b), "-ub", str(ub),
            "--cache-type-k", "f16", "--cache-type-v", "f16",
            "--jinja", "--load-mode", "none",
            "--temp", "1.0", "--min-p", "0.05", "--top-p", "0.95", "--top-k", "64",
            "--n-cpu-moe", str(ncmoe)]
    if cache > 0:
        args += ["--moe-cache-mib", str(cache)]
    if dspark:
        args += ["--model-draft", DRAFT, "--spec-type", "draft-dspark",
                 "--spec-draft-n-max", "3"]
    args += ["--host", "127.0.0.1", "--port", str(PORT)]

    print(f"\n===== {label} =====", flush=True)
    print(" ".join(args), flush=True)
    log = open(LOG, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(args, cwd=str(SRV.parent), stdout=subprocess.DEVNULL, stderr=log)
    res: dict = {"label": label, "ctx": ctx, "ncmoe": ncmoe, "cache_mib": cache,
                 "batch": b, "dspark": dspark}
    try:
        t0 = time.time()
        ok = False
        while time.time() - t0 < 900:
            if p.poll() is not None:
                log.close()
                tail = LOG.read_text(encoding="utf-8", errors="replace")[-800:]
                res.update(ok=False, error=f"died rc={p.returncode}")
                print(f"  SERVER DIED rc={p.returncode}\n{tail}", flush=True)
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
        load_s = time.time() - t0
        time.sleep(3)
        snap = diag.vram_snapshot()
        res.update(load_s=round(load_s), free_mb=snap.get("free_mb"))
        print(f"  loaded {load_s:.0f}s | free={snap.get('free_mb')} MB", flush=True)

        w, _ = gen(PROMPTS[0], 200)
        runs = []
        for pr in PROMPTS:
            tg, ct = gen(pr, 250)
            runs.append(round(tg, 2))
            print(f"  steady: {tg:.2f} t/s ({ct} tok)", flush=True)
        pp = pp_shot()
        print(f"  pp: {pp:.1f} t/s  (warmup {w:.1f})", flush=True)
        res.update(ok=True, tg=round(sum(runs) / len(runs), 2), runs=runs, pp=round(pp, 1))
    finally:
        p.terminate()
        try:
            p.wait(timeout=15)
        except Exception:
            p.kill()
        log.close()
        time.sleep(6)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    return res


def main() -> int:
    results = [run(c) for c in SUITE]
    print("\n===== INKLING SUITE SUMMARY =====", flush=True)
    print(f"  {'config':<22} {'tg':>6} {'pp':>7} {'free MB':>8} {'load':>5}", flush=True)
    for r in results:
        print(f"  {r['label']:<22} {r.get('tg', '--'):>6} {r.get('pp', '--'):>7} "
              f"{r.get('free_mb', '--'):>8} {r.get('load_s', '--'):>5}"
              + ("" if r.get("ok") else f"  FAIL {r.get('error')}"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

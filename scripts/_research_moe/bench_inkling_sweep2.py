"""Inkling 2 Mini: final placement sweep - more expert layers on GPU, smaller ubatch.

Hypothesis from the 2026-11-22 suite: prefill is CPU-bound, and `--n-cpu-moe 12`
bought pp 457.8 (36x) for decode 11.19. This sweep finds the knee:
  ncmoe 10 / 8 (more expert layers on GPU), and whether ub 256 + a small cache
  lets ncmoe 12 keep its prefill AND recover decode.

VRAM note: at b2048 the compute buffers are ~3 GB on this model (48 visits), so
every config here runs at the 200 MB edge - ub256 is tested to free that.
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
OUT = REPO / "scripts" / "_research_moe" / "inkling_2026-11.jsonl"
LOG = REPO / "scripts" / "_research_moe" / "_srv_inkling.log"

PROMPTS = [
    "Write a Python function that merges two sorted lists efficiently, with tests.",
    "Explain how a merge sort works, then write a short story about a lighthouse.",
]

SUITE = [
    ("96k_ncmoe6_c0",  98304, 6, 0, 2048, 512),
    ("96k_ncmoe4_c0",  98304, 4, 0, 2048, 512),
    ("96k_ncmoe8_c0_ub1024", 98304, 8, 0, 2048, 1024),
]


def post(payload: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gen(prompt: str, n: int) -> float:
    t0 = time.time()
    r = post({"messages": [{"role": "user", "content": prompt}],
              "max_tokens": n, "temperature": 0.7, "stream": False})
    ct = r.get("usage", {}).get("completion_tokens", 0) or 1
    return ct / (time.time() - t0)


def pp_shot() -> float:
    lp = ("Please summarize the following text. " +
          ("The quick brown fox jumps over the lazy dog near the river bank at dawn. " * 260))
    t0 = time.time()
    r = post({"messages": [{"role": "user", "content": lp}],
              "max_tokens": 4, "temperature": 0.0, "stream": False})
    pt = r.get("usage", {}).get("prompt_tokens", 0) or 1
    return pt / (time.time() - t0)


def run(cfg) -> dict:
    label, ctx, ncmoe, cache, b, ub = cfg
    args = [str(SRV), "-m", MODEL,
            "-c", str(ctx), "-np", "1", "-ngl", "99", "-fa", "on",
            "-t", "5", "-tb", "6", "-b", str(b), "-ub", str(ub),
            "--cache-type-k", "f16", "--cache-type-v", "f16",
            "--jinja", "--load-mode", "none",
            "--temp", "1.0", "--min-p", "0.05", "--top-p", "0.95", "--top-k", "64",
            "--n-cpu-moe", str(ncmoe)]
    if cache > 0:
        args += ["--moe-cache-mib", str(cache)]
    args += ["--host", "127.0.0.1", "--port", str(PORT)]
    print(f"\n===== {label} =====", flush=True)
    log = open(LOG, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(args, cwd=str(SRV.parent), stdout=subprocess.DEVNULL, stderr=log)
    res: dict = {"label": label, "ctx": ctx, "ncmoe": ncmoe, "cache_mib": cache,
                 "batch": b, "ubatch": ub}
    try:
        t0 = time.time()
        ok = False
        while time.time() - t0 < 900:
            if p.poll() is not None:
                log.close()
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
        load_s = time.time() - t0
        time.sleep(3)
        snap = diag.vram_snapshot()
        res.update(load_s=round(load_s), free_mb=snap.get("free_mb"))
        print(f"  loaded {load_s:.0f}s | free={snap.get('free_mb')} MB", flush=True)
        w = gen(PROMPTS[0], 200)
        runs = [round(gen(pr, 250), 2) for pr in PROMPTS]
        pp = pp_shot()
        print(f"  tg: {runs} mean={sum(runs)/2:.2f} | pp={pp:.1f} (warmup {w:.1f})",
              flush=True)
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
    print("\n===== FINAL SWEEP =====", flush=True)
    for r in results:
        print(f"  {r['label']:<24} tg={r.get('tg')} pp={r.get('pp')} "
              f"free={r.get('free_mb')}{'' if r.get('ok') else ' FAIL ' + str(r.get('error'))}",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

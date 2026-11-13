"""A/B the MoE expert cache across engines, same protocol as the 2026-10-10 run.

Conditions per model: 96K ctx, q4_0 KV, -t 5 -tb 6, -b 2048 -ub 512, port 8099.
All experts in RAM (-cmoe) + explicit cache; warmup generation warms the LRU,
then 2 measured gens + a prefill shot (the pp path never uses the cache).

Engines:
  b11541    upstream 2026-10-10  (plain LRU)      -> our reference 40.8 / 72.2
  b12366    upstream v1.0.0-era  (ClassLRU/LRFU)  -> does the new policy help?
  bee050    beellama preview-v0.5.0 (cache merged 2026-10-25, no cpu-share)
  + optional cpu-share runs on b12366 (--moe-cache-cpu-share F)

Usage: python bench_cache_engines.py [--engines b11541,b12366,bee050] [--share 0.5]
"""
import argparse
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
OUT = REPO / "scripts" / "_research_moe" / "cache_engines_2026-11.jsonl"

ENGINES = {
    "b11541": REPO / "llama.cpp" / "versions" / "b11541-cuda-13.4" / "llama-server.exe",
    "b12366": REPO / "llama.cpp" / "versions" / "b12366-cuda-13.5" / "llama-server.exe",
    "bee050": REPO / "beellama.cpp" / "versions" / "preview-v0.5.0-cuda-13.5" / "llama-server.exe",
}

MODELS = {
    "qw": dict(path=r"G:\Ai\lmstudio-community\Qwen3.6-35B-A3B-GGUF\Qwen3.6-35B-A3B-Q6_K.gguf",
               cache=11500),
    "gm": dict(path=r"G:\Ai\Models\Gemma Heretic\gemma-4-26b-a4b-it-heretic.q4_k_m.gguf",
               cache=10500),
}

BASE = ["-c", "98304", "-np", "1", "-ngl", "99", "-fa", "on", "-t", "5", "-tb", "6",
        "-ctk", "q4_0", "-ctv", "q4_0", "-b", "2048", "-ub", "512",
        "--kv-unified", "--jinja", "--warmup", "--load-mode", "none",
        "--temp", "1.0", "--min-p", "0.05", "--top-p", "0.95", "--top-k", "64"]

PROMPTS = [
    "Write a Python function that merges two sorted lists efficiently, with tests.",
    "Explain how a merge sort works, then write a short story about a lighthouse.",
]


def post(payload: dict, timeout: float = 900) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gen(prompt: str, max_tokens: int) -> float:
    t0 = time.time()
    r = post({"messages": [{"role": "user", "content": prompt}],
              "max_tokens": max_tokens, "temperature": 0.7, "stream": False})
    ct = r.get("usage", {}).get("completion_tokens", 0) or 1
    return ct / (time.time() - t0)


def pp_shot() -> float:
    long_prompt = ("Please summarize the following text. " +
                   ("The quick brown fox jumps over the lazy dog near the river bank at dawn. " * 260))
    t0 = time.time()
    r = post({"messages": [{"role": "user", "content": long_prompt}],
              "max_tokens": 4, "temperature": 0.0, "stream": False})
    pt = r.get("usage", {}).get("prompt_tokens", 0) or 1
    return pt / (time.time() - t0)


def run_one(eng_tag: str, model_tag: str, srv: Path, extra: list[str]) -> dict:
    spec = MODELS[model_tag]
    args = [str(srv), "-m", spec["path"], *BASE,
            "-cmoe", "--moe-cache-mib", str(spec["cache"]), *extra,
            "--host", "127.0.0.1", "--port", str(PORT)]
    label = f"{eng_tag}/{model_tag}" + (f"+{'_'.join(extra)}" if extra else "")
    print(f"\n===== {label} =====", flush=True)
    logp = REPO / "scripts" / "_research_moe" / f"_srv_{eng_tag}_{model_tag}.log"
    log = open(logp, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(args, cwd=str(srv.parent), stdout=subprocess.DEVNULL, stderr=log)
    res: dict = {"engine": eng_tag, "model": model_tag, "label": label, "extra": extra}
    try:
        t0 = time.time()
        healthy = False
        while time.time() - t0 < 600:
            if p.poll() is not None:
                log.close()
                tail = logp.read_text(encoding="utf-8", errors="replace")[-500:]
                res.update(ok=False, error=f"died rc={p.returncode}: {tail}")
                print(f"  SERVER DIED rc={p.returncode}", flush=True)
                return res
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        healthy = True
                        break
            except Exception:
                pass
            time.sleep(2)
        if not healthy:
            res.update(ok=False, error="health timeout")
            return res
        load_s = time.time() - t0
        time.sleep(3)
        snap = diag.vram_snapshot()
        res["free_mb"] = snap.get("free_mb")
        res["load_s"] = round(load_s)
        print(f"  loaded in {load_s:.0f}s | free={snap.get('free_mb')} MB", flush=True)

        w = gen(PROMPTS[0], 250)
        print(f"  warmup: {w:.2f} t/s", flush=True)
        runs = []
        for pr in PROMPTS:
            tg = gen(pr, 250)
            runs.append(tg)
            print(f"  steady: {tg:.2f} t/s", flush=True)
        pp = pp_shot()
        print(f"  pp: {pp:.1f} t/s", flush=True)
        res.update(ok=True, warmup=round(w, 2),
                   steady=round(sum(runs) / len(runs), 2),
                   runs=[round(x, 2) for x in runs], pp=round(pp, 1))
    finally:
        p.terminate()
        try:
            p.wait(timeout=10)
        except Exception:
            p.kill()
        log.close()
        time.sleep(5)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="b11541,b12366,bee050")
    ap.add_argument("--models", default="qw,gm")
    ap.add_argument("--share", default="", help="cpu-share value to ALSO test on b12366")
    a = ap.parse_args()

    sel = [e.strip() for e in a.engines.split(",") if e.strip()]
    for e in sel:
        if not ENGINES[e].exists():
            print(f"missing engine binary: {e} -> {ENGINES[e]}")
            return 1

    results = []
    for eng in sel:
        for m in [x.strip() for x in a.models.split(",") if x.strip()]:
            results.append(run_one(eng, m, ENGINES[eng], []))
    if a.share and "b12366" in sel:
        for m in [x.strip() for x in a.models.split(",") if x.strip()]:
            results.append(run_one("b12366", m, ENGINES["b12366"],
                                   ["--moe-cache-cpu-share", a.share]))

    print("\n===== SUMMARY (2026-10-10 reference: qw 40.81 / gm 72.2) =====", flush=True)
    for r in results:
        print(f"  {r['label']:<34} ok={r.get('ok')} steady={r.get('steady')} "
              f"runs={r.get('runs')} pp={r.get('pp')} free={r.get('free_mb')} "
              f"{'' if r.get('ok') else r.get('error','')[:80]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

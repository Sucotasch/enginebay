"""Re-measure the beellama builds at 64K, where the headroom makes the number stable.

Root cause found 2026-11-26: at `-c 98304` a 13.54 GB dense model on a 16 GB card leaves
~150 MB free, part of the weights lands in shared memory, and the same build decodes
25.85-33.43 t/s across identical runs (39.83 vs 29.02 ms/token, graphs identical). At
`-c 65536` the headroom is ~800 MB and three runs gave 33.19 / 33.18 / 32.36 (1.02x).

So the version comparison is only defensible at 64K: two runs per build, one process each,
GPU back at baseline before every start.

Usage: python probe_bee_64k.py
"""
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
CTX = "65536"
MODEL = r"G:\Ai\Models\qwen3.8-27b-IQ4_XS\qwen3.8-27b-IQ4_XS-pure.gguf"
OUT = REPO / "scripts" / "_research_moe" / "bee_64k_2026-11.jsonl"
LOG = REPO / "scripts" / "_research_moe" / "_srv_bee64.log"
PROMPTS = [
    "Write a Python function that merges two sorted lists efficiently, with tests.",
    "Explain how a merge sort works, then write a short story about a lighthouse.",
]
REPEAT_PROMPT = ("Please summarize the following text. " +
                 ("The quick brown fox jumps over the lazy dog near the river bank at dawn. " * 260))

COMMON_TAIL = ["-np", "1", "-ngl", "99", "-fa", "on", "--jinja", "--reasoning", "auto",
               "--temp", "1.0", "--min-p", "0.0", "--top-p", "0.95", "--top-k", "20",
               "--presence-penalty", "0.0", "--repeat-penalty", "1.0", "--no-mmproj-offload",
               "--host", "127.0.0.1", "--port", str(PORT)]

CONFIGS = {
    "bee047_kvarn_64k": (
        REPO / "beellama.cpp" / "versions" / "preview-v0.4.7-cuda-13.3" / "llama-server.exe",
        ["-c", CTX, "-b", "1024", "-ub", "256", "--kv-unified",
         "--cache-type-k", "kvarn5", "--cache-type-v", "kvarn4", "--kv-tail-tokens", "1024",
         "-t", "5", "-tb", "6", *COMMON_TAIL]),
    "bee050_kvarn_64k": (
        REPO / "beellama.cpp" / "versions" / "preview-v0.5.0-cuda-13.5" / "llama-server.exe",
        ["-c", CTX, "-b", "1024", "-ub", "256", "--kv-unified",
         "--cache-type-k", "kvarn5", "--cache-type-v", "kvarn4", "--kv-tail-tokens", "1024",
         "-t", "5", "-tb", "6", *COMMON_TAIL]),
    "bee050s_kvarn_64k": (
        REPO / "beellama.cpp" / "versions" / "v0.5.0-cuda-13.5" / "llama-server.exe",
        ["-c", CTX, "-b", "1024", "-ub", "256", "--kv-unified",
         "--cache-type-k", "kvarn5", "--cache-type-v", "kvarn4", "--kv-tail-tokens", "1024",
         "-t", "5", "-tb", "6", *COMMON_TAIL]),
    "b12628_q4_64k": (
        REPO / "llama.cpp" / "versions" / "b12628-cuda-13.5" / "llama-server.exe",
        ["-c", CTX, "-b", "2048", "-ub", "512", "--kv-unified",
         "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
         "-t", "5", "-tb", "6", *COMMON_TAIL]),
}


def post(payload: dict, timeout: float = 1200) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_free(min_mb: int = 15000, limit_s: float = 240):
    t0 = time.time()
    while time.time() - t0 < limit_s:
        free = diag.vram_snapshot().get("free_mb") or 0
        if free >= min_mb:
            return free
        time.sleep(5)
    return None


def one(label: str, srv: Path, params: list[str], run_idx: int) -> dict:
    free = wait_free()
    if free is None:
        return {"label": label, "run": run_idx, "ok": False, "error": "gpu busy"}
    p = subprocess.Popen([str(srv), "-m", MODEL, *params], cwd=str(srv.parent),
                         stdout=subprocess.DEVNULL, stderr=open(LOG, "w", encoding="utf-8", errors="replace"))
    res = {"label": label, "run": run_idx, "free_mb": free, "ctx": int(CTX)}
    try:
        t0 = time.time()
        ok = False
        while time.time() - t0 < 600:
            if p.poll() is not None:
                res.update(ok=False, error=f"died rc={p.returncode}")
                print(f"  {label} #{run_idx}: DIED", flush=True)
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
        tgs = []
        for pr in PROMPTS:
            t = time.time()
            r = post({"messages": [{"role": "user", "content": pr}],
                      "max_tokens": 250, "temperature": 0.7, "stream": False})
            ct = (r.get("usage") or {}).get("completion_tokens", 0) or 1
            tgs.append(round(ct / (time.time() - t), 2))
        t = time.time()
        r = post({"messages": [{"role": "user", "content": REPEAT_PROMPT}],
                  "max_tokens": 4, "temperature": 0.0, "stream": False})
        pp = ((r.get("usage") or {}).get("prompt_tokens", 0) or 1) / (time.time() - t)
        res.update(ok=True, load_s=round(load), free_at_load=free_load,
                   tg=round(statistics.mean(tgs), 2), tg_runs=tgs, pp=round(pp, 1))
        print(f"  {label} #{run_idx}: tg {res['tg']} {tgs} | pp {res['pp']} | "
              f"free@load {free_load} MB", flush=True)
    finally:
        p.terminate()
        try:
            p.wait(timeout=25)
        except Exception:
            p.kill()
        wait_free(limit_s=180)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    return res


def main() -> int:
    if not Path(MODEL).is_file():
        print(f"model missing: {MODEL}")
        return 1
    results = []
    for label, (srv, params) in CONFIGS.items():
        for i in (1, 2):
            results.append(one(label, srv, params, i))
    print("\n===== 64K, same model, two runs per build =====")
    by = {}
    for r in results:
        if r.get("ok"):
            by.setdefault(r["label"], []).append(r["tg"])
    for label, tgs in by.items():
        print(f"  {label:<22} runs={tgs}  median={statistics.median(tgs):6.2f} t/s  "
              f"spread={max(tgs)-min(tgs):.2f}")
    ref = by.get("bee047_kvarn_64k")
    if ref:
        base = statistics.median(ref)
        for label, tgs in by.items():
            m = statistics.median(tgs)
            print(f"  {label:<22} vs v0.4.7: {(m - base) / base * 100:+.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())

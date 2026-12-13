"""Test the community llama.cpp recipe for Qwen4 on 16 GB (r/LocalLLaMA, 2026-12-08).

Their claim on a 16 GB RX 9070 XT with UD-Q4_K_S: 30-35 -> 60-70 tok/s and 500 -> 1000-1300
t/s prefill at 128K, from arguments alone:
  -ctk q8_0 -ctv q8_0 -fa on -ngl 999
  --n-cpu-moe N            (their box: 32 layers, ~0.45 GB per layer)
  --moe-cache-mib 1500     (1800 crashed at a full 128K prompt)
  -b 2048 -ub 1024
  --spec-type draft-mtp
  --load-mode none

We change ONE thing at a time against our current preset so the gain is attributable.
Our file has no usable MTP head (the 4 Dec revision), so the MTP variant is measured too -
that is the one claim we can falsify cheaply.

Usage: python bench_qwen4_recipe.py --config base64 | r22_64 | r26_64 | r22_128 | r22_64_mtp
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
SRV = REPO / "llama.cpp" / "versions" / "b13171-cuda-13.5" / "llama-server.exe"
MODEL = r"G:\Ai\lmstudio-community\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-Q4_K_M.gguf"
OUT = REPO / "scripts" / "_research_moe" / "qwen4_recipe_2026-12.jsonl"
LOG = REPO / "scripts" / "_research_moe" / "_srv_recipe.log"

SAMPLE = ["--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",
          "--presence-penalty", "0.0", "--repeat-penalty", "1.0"]
PROMPTS = [
    "Write a Python function that merges two sorted lists efficiently, with tests.",
    "Explain how a merge sort works, then write a short story about a lighthouse.",
]
FILLER = ("The harbour office keeps a ledger of arrivals, departures and repairs. ")

# PLE always on the CPU; --fit off or the override is ignored (#33908)
ALWAYS = ["-ngl", "999", "-fa", "on", "--fit", "off",
          "-ot", "per_layer_token_embd=CPU", "--load-mode", "none", "--jinja",
          "--reasoning", "auto", "--reasoning-effort", "high", *SAMPLE,
          "--host", "127.0.0.1", "--port", str(PORT)]

CONFIGS = {
    # control: our current preset shape, 64K, -ub 512, no cache, no MTP
    "base64": (65536, ["-c", "65536", "-b", "2048", "-ub", "512", "-t", "5", "-tb", "6",
                       "--kv-unified", "-ctk", "q8_0", "-ctv", "q8_0",
                       "--n-cpu-moe", "20"]),
    # recipe, one change: ub 1024 + moe cache, 64K
    "r22_64": (65536, ["-c", "65536", "-b", "2048", "-ub", "1024", "-t", "5", "-tb", "6",
                       "--kv-unified", "-ctk", "q8_0", "-ctv", "q8_0",
                       "--n-cpu-moe", "22", "--moe-cache-mib", "1500"]),
    # more layers to RAM, same cache (headroom)
    "r26_64": (65536, ["-c", "65536", "-b", "2048", "-ub", "1024", "-t", "5", "-tb", "6",
                       "--kv-unified", "-ctk", "q8_0", "-ctv", "q8_0",
                       "--n-cpu-moe", "26", "--moe-cache-mib", "1500"]),
    # same recipe at 128K
    "r22_128": (131072, ["-c", "131072", "-b", "2048", "-ub", "1024", "-t", "5", "-tb", "6",
                         "--kv-unified", "-ctk", "q8_0", "-ctv", "q8_0",
                         "--n-cpu-moe", "22", "--moe-cache-mib", "1500"]),
    "r24_192": (196608, ["-c", "196608", "-b", "2048", "-ub", "1024", "-t", "5", "-tb", "6",
                         "--kv-unified", "-ctk", "q8_0", "-ctv", "q8_0",
                         "--n-cpu-moe", "24", "--moe-cache-mib", "1500"]),
    "r28_192": (196608, ["-c", "196608", "-b", "2048", "-ub", "1024", "-t", "5", "-tb", "6",
                         "--kv-unified", "-ctk", "q8_0", "-ctv", "q8_0",
                         "--n-cpu-moe", "28", "--moe-cache-mib", "1500"]),
    # recipe + MTP (expected to lose on our 4 Dec file)
    "r22_64_mtp": (65536, ["-c", "65536", "-b", "2048", "-ub", "1024", "-t", "5", "-tb", "6",
                           "--kv-unified", "-ctk", "q8_0", "-ctv", "q8_0",
                           "--n-cpu-moe", "22", "--moe-cache-mib", "1500",
                           "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]),
}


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
    ctx, params = CONFIGS[label]
    if not SRV.is_file():
        print(f"  {label}: missing {SRV.name} - install b13171 first")
        return {"label": label, "ok": False, "error": "missing build"}
    free = wait_clean()
    if free is None:
        print(f"  {label}: GPU not clean")
        return {"label": label, "ok": False, "error": "not clean"}
    print(f"\n=== {label} (ctx {ctx}) ===", flush=True)
    log = open(LOG, "w", encoding="utf-8", errors="replace")
    t0 = time.time()
    p = subprocess.Popen([str(SRV), "-m", MODEL, *ALWAYS, *params], cwd=str(SRV.parent),
                         stdout=subprocess.DEVNULL, stderr=log)
    res = {"label": label, "ctx": ctx, "free_before": free}
    try:
        ok = False
        while time.time() - t0 < 900:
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
        load = time.time() - t0
        time.sleep(3)
        snap = diag.vram_snapshot()
        print(f"  loaded {load:.0f}s | free {snap.get('free_mb')} MB", flush=True)

        # short prefill
        body = f"[r {time.time():.6f}] " + FILLER * 300
        t = time.time()
        r = post({"messages": [{"role": "user", "content": body}],
                  "max_tokens": 4, "temperature": 0.0, "stream": False})
        pt = (r.get("usage") or {}).get("prompt_tokens", 0) or 1
        pp_small = pt / (time.time() - t)

        # deep prefill: quarter of the window, cold
        deep = int(ctx * 0.25)
        body = f"[d {time.time():.6f}] " + FILLER * max(1, int(deep * 3.2 // 60))
        t = time.time()
        r = post({"messages": [{"role": "user", "content": body}],
                  "max_tokens": 4, "temperature": 0.0, "stream": False})
        dt = time.time() - t
        dpt = (r.get("usage") or {}).get("prompt_tokens", 0) or 1
        pp_deep = dpt / dt
        print(f"  prefill {pt} tok = {pp_small:.0f} t/s | {dpt} tok = {pp_deep:.0f} t/s "
              f"({dt:.1f}s)", flush=True)

        tgs = []
        for pr in PROMPTS:
            t = time.time()
            r = post({"messages": [{"role": "user", "content": pr}],
                      "max_tokens": 250, "temperature": 0.7, "stream": False})
            ct = (r.get("usage") or {}).get("completion_tokens", 0) or 1
            tgs.append(round(ct / (time.time() - t), 2))
        res.update(ok=True, load_s=round(load), free_mb=snap.get("free_mb"),
                   pp_small=round(pp_small, 1), pp_deep=round(pp_deep, 1),
                   pp_deep_tokens=dpt, tg=round(statistics.mean(tgs), 2), tg_runs=tgs)
        print(f"  decode {res['tg']} {tgs}", flush=True)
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
    print("RESULT " + json.dumps(res, ensure_ascii=False))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    a = ap.parse_args()
    r = run(a.config)
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())

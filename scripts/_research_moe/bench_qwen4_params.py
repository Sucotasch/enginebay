"""Parameter search for Qwen4-35B-A3B (qwen4exp) on this box.

Baseline is the user's working LM Studio configuration, translated to llama.cpp flags:
  GPU offload 0 (CPU only), 4 threads, ctx 65536, batch 2048/512, unified KV,
  Flash Attention on, Q8_0 K/V cache.
Then the GPU-assisted variants: PLE (14.08 GB) to CPU, experts partly on GPU.

Protocol per config: load, 3 s settle, one 4.2K prefill, two 250-token generations,
free VRAM after load, and the server log kept for crash diagnosis.
One process per config, GPU/RAM verified between runs.

Usage: python bench_qwen4_params.py --config cpu_t4 [--ctx 65536]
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
SRV = REPO / "llama.cpp" / "versions" / "b13045-cuda-13.5" / "llama-server.exe"
MODEL = r"G:\Ai\lmstudio-community\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-Q4_K_M.gguf"
OUT = REPO / "scripts" / "_research_moe" / "qwen4_params_2026-12.jsonl"
LOG = REPO / "scripts" / "_research_moe" / "_srv_qwen4.log"
PROMPTS = [
    "Write a Python function that merges two sorted lists efficiently, with tests.",
    "Explain how a merge sort works, then write a short story about a lighthouse.",
]
PREFILL = ("Please summarize the following text. " +
           ("The harbour office keeps a ledger of arrivals, departures and repairs. " * 300))

COMMON = ["-np", "1", "-b", "2048", "-ub", "512", "--kv-unified",
          "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",
          "--presence-penalty", "0.0", "--repeat-penalty", "1.0",
          "--host", "127.0.0.1", "--port", str(PORT)]

CONFIGS = {
    # user's LM Studio mode: everything on CPU
    # is "-ngl 0" really CPU only? defaults keep op-offload and kv-offload enabled
    "cpu_t4_noop": ["-ngl", "0", "-t", "4", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
                    "--no-op-offload", "--no-kv-offload"],
    "cpu_t4": ["-ngl", "0", "-t", "4", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"],
    "cpu_t6": ["-ngl", "0", "-t", "6", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"],
    # GPU assisted: PLE to CPU, experts partly offloaded, fa off needs f16 KV
    "gpu_e18_faoff_f16": ["-ngl", "99", "-t", "5", "-tb", "6", "-fa", "off",
                          "--fit", "off", "-ot", "per_layer_token_embd=CPU",
                          "--n-cpu-moe", "18", "-ctk", "f16", "-ctv", "f16"],
    "gpu_e20_f16": ["-ngl", "99", "-t", "5", "-tb", "6", "-fa", "off",
                    "--fit", "off", "-ot", "per_layer_token_embd=CPU",
                    "--n-cpu-moe", "20", "-ctk", "f16", "-ctv", "f16"],
    "gpu_e22_f16": ["-ngl", "99", "-t", "5", "-tb", "6", "-fa", "off",
                    "--fit", "off", "-ot", "per_layer_token_embd=CPU",
                    "--n-cpu-moe", "22", "-ctk", "f16", "-ctv", "f16"],
    # fa on + q8_0 KV: much more headroom at the same offload
    "gpu_e16_mtp3": ["-ngl", "99", "-t", "5", "-tb", "6", "-fa", "on",
                     "--fit", "off", "-ot", "per_layer_token_embd=CPU",
                     "--n-cpu-moe", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                     "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
    "gpu_e16_mtp1": ["-ngl", "99", "-t", "5", "-tb", "6", "-fa", "on",
                     "--fit", "off", "-ot", "per_layer_token_embd=CPU",
                     "--n-cpu-moe", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                     "--spec-type", "draft-mtp", "--spec-draft-n-max", "1"],
    "gpu_e24_faon_q8": ["-ngl", "99", "-t", "5", "-tb", "6", "-fa", "on",
                        "--fit", "off", "-ot", "per_layer_token_embd=CPU",
                        "--n-cpu-moe", "24", "-ctk", "q8_0", "-ctv", "q8_0"],
    "gpu_e22_faon_q8": ["-ngl", "99", "-t", "5", "-tb", "6", "-fa", "on",
                        "--fit", "off", "-ot", "per_layer_token_embd=CPU",
                        "--n-cpu-moe", "22", "-ctk", "q8_0", "-ctv", "q8_0"],
    "gpu_e20_faon_q8": ["-ngl", "99", "-t", "5", "-tb", "6", "-fa", "on",
                        "--fit", "off", "-ot", "per_layer_token_embd=CPU",
                        "--n-cpu-moe", "20", "-ctk", "q8_0", "-ctv", "q8_0"],
    "gpu_e18_faon_q8": ["-ngl", "99", "-t", "5", "-tb", "6", "-fa", "on",
                        "--fit", "off", "-ot", "per_layer_token_embd=CPU",
                        "--n-cpu-moe", "18", "-ctk", "q8_0", "-ctv", "q8_0"],
    "gpu_e16_faon_q8": ["-ngl", "99", "-t", "5", "-tb", "6", "-fa", "on",
                        "--fit", "off", "-ot", "per_layer_token_embd=CPU",
                        "--n-cpu-moe", "16", "-ctk", "q8_0", "-ctv", "q8_0"],
    "gpu_e14_faon_q8": ["-ngl", "99", "-t", "5", "-tb", "6", "-fa", "on",
                        "--fit", "off", "-ot", "per_layer_token_embd=CPU",
                        "--n-cpu-moe", "14", "-ctk", "q8_0", "-ctv", "q8_0"],
    "gpu_e12_faon_q8": ["-ngl", "99", "-t", "5", "-tb", "6", "-fa", "on",
                        "--fit", "off", "-ot", "per_layer_token_embd=CPU",
                        "--n-cpu-moe", "12", "-ctk", "q8_0", "-ctv", "q8_0"],
}


def post(payload: dict, timeout: float = 3600) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_clean(limit_s: float = 240) -> dict | None:
    """Wait until no llama-server runs and VRAM is back at baseline."""
    t0 = time.time()
    while time.time() - t0 < limit_s:
        busy = subprocess.run(["powershell", "-NoProfile", "-Command",
                               "(Get-Process llama-server -ErrorAction SilentlyContinue | Measure-Object).Count"],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True).stdout.strip()
        free = diag.vram_snapshot().get("free_mb") or 0
        if busy == "0" and free >= 14000:
            return {"free_mb": free}
        time.sleep(5)
    return None


def run(label: str, extra: list[str], ctx: int) -> dict:
    clean = wait_clean()
    if clean is None:
        print(f"  {label}: GPU/processes not clean, skipping", flush=True)
        return {"label": label, "ok": False, "error": "not clean"}
    args = [str(SRV), "-m", MODEL, "-c", str(ctx), *COMMON, *extra]
    print(f"\n=== {label}  ctx={ctx} ===", flush=True)
    logp = LOG
    log = open(logp, "w", encoding="utf-8", errors="replace")
    t_launch = time.time()
    p = subprocess.Popen(args, cwd=str(SRV.parent), stdout=subprocess.DEVNULL, stderr=log)
    res = {"label": label, "ctx": ctx, "flags": extra, "free_before": clean["free_mb"]}
    try:
        ok = False
        while time.time() - t_launch < 1800:
            if p.poll() is not None:
                tail = logp.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-4:]
                res.update(ok=False, error=f"died rc={p.returncode}")
                print(f"  DIED rc={p.returncode}: {tail[-1][:140] if tail else ''}", flush=True)
                return res
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        ok = True
                        break
            except Exception:
                pass
            time.sleep(3)
        if not ok:
            res.update(ok=False, error="health timeout")
            return res
        load = time.time() - t_launch
        time.sleep(3)
        snap = diag.vram_snapshot()
        print(f"  loaded {load:.0f}s | free VRAM {snap.get('free_mb')} MB", flush=True)

        t = time.time()
        r = post({"messages": [{"role": "user", "content": PREFILL}],
                  "max_tokens": 4, "temperature": 0.0, "stream": False})
        pt = (r.get("usage") or {}).get("prompt_tokens", 0) or 1
        pp = pt / (time.time() - t)
        print(f"  prefill {pt} tok = {pp:.1f} t/s", flush=True)

        tgs = []
        for pr in PROMPTS:
            t = time.time()
            r = post({"messages": [{"role": "user", "content": pr}],
                      "max_tokens": 250, "temperature": 0.7, "stream": False})
            ct = (r.get("usage") or {}).get("completion_tokens", 0) or 1
            tgs.append(round(ct / (time.time() - t), 2))
            print(f"  gen {ct} tok = {tgs[-1]} t/s", flush=True)

        res.update(ok=True, load_s=round(load), free_mb=snap.get("free_mb"),
                   pp=round(pp, 1), pp_tokens=pt, tg=round(statistics.mean(tgs), 2), tg_runs=tgs)
    finally:
        p.terminate()
        try:
            p.wait(timeout=30)
        except Exception:
            p.kill()
        log.close()
        time.sleep(5)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(f"  RESULT {json.dumps(res, ensure_ascii=False)}", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--ctx", type=int, default=65536)
    a = ap.parse_args()
    if not Path(MODEL).is_file():
        print(f"model missing: {MODEL}")
        return 1
    r = run(a.config, CONFIGS[a.config], a.ctx)
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())

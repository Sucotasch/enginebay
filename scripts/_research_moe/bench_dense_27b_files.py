"""Dense Qwen3.8-27B: does ik_llama + trellis still beat llama.cpp + IQ4_XS at 88K?

Both files are 27B dense (65 blocks) that meet our quant floor; they differ in engine support:
  - Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS-MTP.gguf  -> ik_llama only (ggml types 144/145)
  - qwen3.8-27b-IQ4_XS-pure.gguf                    -> llama.cpp / beellama (IQ4_XS)
Context is our measured dense ceiling (88K = 90112), one process per run, GPU verified at
baseline first. 4.2K prefill + two 250-token generations.

Usage: python bench_dense_27b_files.py --config ik_trellis | lcpp_pure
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
CTX = "90112"
OUT = REPO / "scripts" / "_research_moe" / "dense_27b_files_2026-12.jsonl"
LOG = REPO / "scripts" / "_research_moe" / "_srv_27b.log"

TRELLIS = Path(r"G:\Ai\Models\Qwen3.8-27B_qkv-IQ4_KS-MTP"
               r"\Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS-MTP.gguf")
PURE = Path(r"G:\Ai\Models\qwen3.8-27b-IQ4_XS\qwen3.8-27b-IQ4_XS-pure.gguf")

IK = REPO / "ik_llama.cpp" / "versions" / "15dddc6" / "llama-server.exe"
LCPP = REPO / "llama.cpp" / "versions" / "b13045-cuda-13.5" / "llama-server.exe"

COMMON = ["-np", "1", "-ngl", "99", "-fa", "on", "-t", "5", "-tb", "6",
          "--jinja", "--reasoning", "auto",
          "--temp", "1.0", "--min-p", "0.0", "--top-p", "0.95", "--top-k", "20",
          "--presence-penalty", "0.0", "--repeat-penalty", "1.0", "--no-mmproj-offload",
          "--host", "127.0.0.1", "--port", str(PORT)]

CONFIGS = {
    # ik_llama: no --kv-unified / kvarn on this engine
    "ik_trellis": (IK, TRELLIS, ["-c", CTX, "-b", "1024", "-ub", "256",
                                 "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
                                 *COMMON]),
    # llama.cpp with the shipped upstream preset's placement (8 FFN layers on the CPU)
    "lcpp_pure": (LCPP, PURE, ["-c", CTX, "-b", "2048", "-ub", "512", "--kv-unified",
                               "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
                               "--load-mode", "none",
                               "--override-tensor", r"blk\.(6|14|22|30|38|46|54|62)\.ffn_.*=CPU",
                               *COMMON]),
    # llama.cpp, no FFN offload: does a 14.5 GB file still fit at 88K?
    "lcpp_pure_noffn": (LCPP, PURE, ["-c", CTX, "-b", "2048", "-ub", "512", "--kv-unified",
                                     "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
                                     "--load-mode", "none", *COMMON]),
}

PROMPTS = [
    "Write a Python function that merges two sorted lists efficiently, with tests.",
    "Explain how a merge sort works, then write a short story about a lighthouse.",
]
PREFILL = ("Please summarize the following text. " +
           ("The harbour office keeps a ledger of arrivals, departures and repairs. " * 300))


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
    srv, model, params = CONFIGS[label]
    if not srv.is_file() or not model.is_file():
        print(f"  {label}: missing executable or model")
        return {"label": label, "ok": False, "error": "missing"}
    free = wait_clean()
    if free is None:
        print(f"  {label}: GPU not clean")
        return {"label": label, "ok": False, "error": "not clean"}
    print(f"\n=== {label} ({model.name}) ===", flush=True)
    log = open(LOG, "w", encoding="utf-8", errors="replace")
    t0 = time.time()
    p = subprocess.Popen([str(srv), "-m", str(model), *params], cwd=str(srv.parent),
                         stdout=subprocess.DEVNULL, stderr=log)
    res = {"label": label, "model": model.name, "engine": srv.parent.name, "ctx": int(CTX)}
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

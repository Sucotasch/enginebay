"""Dense A/B: do the new engines help our non-MoE presets?

Configs (exact params of the shipped presets):
  Qwen3.8-27B (Bee KVarN pure)   -> beellama v0.4.7 (current) vs v0.5.0
  Qwen3.8-27B (llama.cpp upstream) -> b11541 (control, measured 12.08) vs b12366

Metrics per run:
  tg   - two 250-token generations (mean)
  pp   - 4.2k-token prefill
  repeat_ttft - same 3.5k-token prompt sent twice; the 2nd latency is the
                prompt-cache (KVarN checkpoint / slot cache) benefit that the
                v0.4.9 changelog says was reworked.

Model: qwen3.8-27b-IQ4_XS-pure.gguf (readable by all three engines).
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
OUT = REPO / "scripts" / "_research_moe" / "dense_engines_2026-11.jsonl"
MODEL = r"G:\Ai\Models\qwen3.8-27b-IQ4_XS\qwen3.8-27b-IQ4_XS-pure.gguf"

ENGINES = {
    "bee047": REPO / "beellama.cpp" / "versions" / "preview-v0.4.7-cuda-13.3" / "llama-server.exe",
    "bee050": REPO / "beellama.cpp" / "versions" / "preview-v0.5.0-cuda-13.5" / "llama-server.exe",
    "bee050s": REPO / "beellama.cpp" / "versions" / "v0.5.0-cuda-13.5" / "llama-server.exe",
    "b11541": REPO / "llama.cpp" / "versions" / "b11541-cuda-13.4" / "llama-server.exe",
    "b12366": REPO / "llama.cpp" / "versions" / "b12366-cuda-13.5" / "llama-server.exe",
    "b12628": REPO / "llama.cpp" / "versions" / "b12628-cuda-13.5" / "llama-server.exe",
}

KVARN = ["-c", "98304", "-np", "1", "-ngl", "99", "-b", "1024", "-ub", "256",
         "--kv-unified", "--cache-type-k", "kvarn5", "--cache-type-v", "kvarn4",
         "--kv-tail-tokens", "1024", "-t", "5", "-tb", "6", "--flash-attn", "on",
         "--jinja", "--reasoning", "auto", "--temp", "1.0", "--min-p", "0.0",
         "--top-p", "0.95", "--top-k", "20", "--presence-penalty", "0.0",
         "--repeat-penalty", "1.0", "--no-mmproj-offload"]

UPSTREAM = ["-c", "98304", "-np", "1", "-ngl", "99", "-b", "2048", "-ub", "512",
            "--kv-unified", "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
            "-t", "5", "-tb", "6", "--flash-attn", "on", "--jinja",
            "--reasoning", "auto", "--load-mode", "none",
            "--override-tensor", r"blk\.(6|14|22|30|38|46|54|62)\.ffn_.*=CPU",
            "--temp", "1.0", "--min-p", "0.0", "--top-p", "0.95", "--top-k", "20",
            "--presence-penalty", "0.0", "--repeat-penalty", "1.0", "--no-mmproj-offload"]

CONFIGS = [
    ("bee047/kvarn-pure", "bee047", KVARN),
    ("bee050/kvarn-pure", "bee050", KVARN),
    ("bee050s/kvarn-pure", "bee050s", KVARN),
    ("b11541/upstream", "b11541", UPSTREAM),
    ("b12366/upstream", "b12366", UPSTREAM),
    ("b12628/upstream", "b12628", UPSTREAM),
]

PROMPTS = [
    "Write a Python function that merges two sorted lists efficiently, with tests.",
    "Explain how a merge sort works, then write a short story about a lighthouse.",
]
REPEAT_PROMPT = ("Please summarize the following text. " +
                 ("The quick brown fox jumps over the lazy dog near the river bank at dawn. " * 260))


def post(payload: dict, timeout: float = 1200) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def timed(prompt: str, n: int) -> tuple[float, float, int]:
    """(seconds, tok/s, completion_tokens)"""
    t0 = time.time()
    r = post({"messages": [{"role": "user", "content": prompt}],
              "max_tokens": n, "temperature": 0.7, "stream": False})
    dt = time.time() - t0
    ct = r.get("usage", {}).get("completion_tokens", 0) or 1
    return dt, ct / dt, ct


def run(label: str, eng: str, params: list[str]) -> dict:
    srv = ENGINES[eng]
    args = [str(srv), "-m", MODEL, *params, "--host", "127.0.0.1", "--port", str(PORT)]
    print(f"\n===== {label} =====", flush=True)
    logp = REPO / "scripts" / "_research_moe" / f"_srv_dense_{eng}.log"
    log = open(logp, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(args, cwd=str(srv.parent), stdout=subprocess.DEVNULL, stderr=log)
    res: dict = {"label": label, "engine": eng}
    try:
        t0 = time.time()
        ok = False
        while time.time() - t0 < 900:
            if p.poll() is not None:
                log.close()
                res.update(ok=False,
                           error=f"died rc={p.returncode}: "
                                 f"{logp.read_text(encoding='utf-8', errors='replace')[-400:]}")
                print(f"  SERVER DIED rc={p.returncode}", flush=True)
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
        load_s = time.time() - t0
        time.sleep(3)
        snap = diag.vram_snapshot()
        print(f"  loaded in {load_s:.0f}s | free={snap.get('free_mb')} MB", flush=True)

        tgs = []
        for pr in PROMPTS:
            dt, tg, ct = timed(pr, 250)
            tgs.append(tg)
            print(f"  gen: {ct} tok / {dt:.1f}s = {tg:.2f} t/s", flush=True)

        # prefill
        t1 = time.time()
        r = post({"messages": [{"role": "user", "content": REPEAT_PROMPT}],
                  "max_tokens": 4, "temperature": 0.0, "stream": False})
        dt1 = time.time() - t1
        pt = r.get("usage", {}).get("prompt_tokens", 0) or 1
        pp = pt / dt1
        print(f"  pp: {pt} tok / {dt1:.1f}s = {pp:.1f} t/s", flush=True)

        # prompt-cache repeat: same prompt again, expect a much faster first token
        t2 = time.time()
        r2 = post({"messages": [{"role": "user", "content": REPEAT_PROMPT}],
                   "max_tokens": 4, "temperature": 0.0, "stream": False})
        dt2 = time.time() - t2
        print(f"  repeat: {dt2:.2f}s ({dt1/dt2:.1f}x faster than cold)", flush=True)

        res.update(ok=True, load_s=round(load_s), free_mb=snap.get("free_mb"),
                   tg=round(sum(tgs) / len(tgs), 2), runs=[round(x, 2) for x in tgs],
                   pp=round(pp, 1), pp_s=round(dt1, 2), repeat_s=round(dt2, 2),
                   repeat_gain=round(dt1 / dt2, 1))
    finally:
        p.terminate()
        try:
            p.wait(timeout=15)
        except Exception:
            p.kill()
        log.close()
        time.sleep(8)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    return res


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="substring filter on the config label")
    a = ap.parse_args()
    results = []
    for label, eng, params in CONFIGS:
        if a.only and a.only not in label:
            continue
        if not ENGINES[eng].exists():
            print(f"missing engine {eng}: {ENGINES[eng]}")
            continue
        results.append(run(label, eng, params))
    print("\n===== DENSE SUMMARY =====", flush=True)
    for r in results:
        print(f"  {r['label']:<22} ok={r.get('ok')} tg={r.get('tg')} runs={r.get('runs')} "
              f"pp={r.get('pp')} repeat={r.get('repeat_s')}s ({r.get('repeat_gain')}x) "
              f"free={r.get('free_mb')} {'' if r.get('ok') else str(r.get('error'))[:70]}",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

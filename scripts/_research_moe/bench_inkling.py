"""Inkling 2 Mini benchmark: expert-offload + MoE cache ladder on the b12628 nightly.

Model: KookiesXy/Inkling-2-Mini-Uncensored-Q4_0-Q8_0 (llama.cpp-native,
arch inkling2_loop, experts Q4_0 13.8 GB, non-expert Q8_0 1.7 GB, 128 experts,
8 active, 32 KB/token KV).

Protocol matches the rest of our campaigns: port 8099, one warmup generation,
two measured generations, one ~4.2k prefill shot, PDH VRAM snapshot.

Usage:
  python bench_inkling.py --ctx 32768 --cache 10000 --label smoke
  python bench_inkling.py --ctx 98304 --cache 10000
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
SRV = REPO / "llama.cpp" / "versions" / "b12628-cuda-13.5" / "llama-server.exe"
MODEL = (r"G:\Ai\Models\Inkling-2-Mini-Uncensored-Q4_0-Q8_0.gguf"
         r"\Inkling-2-Mini-Uncensored-Q4_0-Q8_0.gguf")
MMPROJ = (r"G:\Ai\Models\Inkling-2-Mini-Uncensored-Q4_0-Q8_0.gguf"
          r"\mmproj-Inkling-2-Mini-Uncensored-BF16.gguf")
OUT = REPO / "scripts" / "_research_moe" / "inkling_2026-11.jsonl"
LOG = REPO / "scripts" / "_research_moe" / "_srv_inkling.log"

PROMPTS = [
    "Write a Python function that merges two sorted lists efficiently, with tests.",
    "Explain how a merge sort works, then write a short story about a lighthouse.",
]


def post(payload: dict, timeout: float = 1200) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gen(prompt: str, n: int) -> tuple[float, int, str]:
    t0 = time.time()
    r = post({"messages": [{"role": "user", "content": prompt}],
              "max_tokens": n, "temperature": 0.7, "stream": False})
    dt = time.time() - t0
    ct = r.get("usage", {}).get("completion_tokens", 0) or 1
    ch = (r.get("choices") or [{}])[0]
    msg = ch.get("message", {}) or {}
    txt = (msg.get("content") or "")
    reasoning = (msg.get("reasoning_content") or "")
    return ct / dt, ct, txt if txt.strip() else reasoning


def pp_shot() -> float:
    lp = ("Please summarize the following text. " +
          ("The quick brown fox jumps over the lazy dog near the river bank at dawn. " * 260))
    t0 = time.time()
    r = post({"messages": [{"role": "user", "content": lp}],
              "max_tokens": 4, "temperature": 0.0, "stream": False})
    pt = r.get("usage", {}).get("prompt_tokens", 0) or 1
    return pt / (time.time() - t0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--cache", type=int, default=10000, help="--moe-cache-mib")
    ap.add_argument("--label", default="")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--b", type=int, default=2048)
    ap.add_argument("--ub", type=int, default=512)
    a = ap.parse_args()

    label = a.label or f"ctx{a.ctx//1024}k_cache{a.cache}"
    args = [str(SRV), "-m", MODEL,
            "-c", str(a.ctx), "-np", "1", "-ngl", "99", "-fa", "on",
            "-t", "5", "-tb", "6", "-b", str(a.b), "-ub", str(a.ub),
            "--cache-type-k", "f16", "--cache-type-v", "f16",
            "--jinja", "--load-mode", "none",
            "--temp", "1.0", "--min-p", "0.05", "--top-p", "0.95", "--top-k", "64"]
    # ALWAYS -cmoe: the MoE cache only exists for CPU-resident experts. Without
    # it, -ngl 99 keeps every expert on the GPU and the card oversubscribes
    # (measured 2026-11-22: free=101 MB, 6 t/s, WDDM spill).
    args += ["-cmoe"]
    if not a.no_cache:
        args += ["--moe-cache-mib", str(a.cache)]
    if a.vision:
        args += ["--mmproj", MMPROJ]
    args += ["--host", "127.0.0.1", "--port", str(PORT)]

    print(f"\n===== {label} =====", flush=True)
    print(" ".join(args), flush=True)
    log = open(LOG, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(args, cwd=str(SRV.parent), stdout=subprocess.DEVNULL, stderr=log)
    res: dict = {"label": label, "ctx": a.ctx, "cache_mib": None if a.no_cache else a.cache}
    try:
        t0 = time.time()
        ok = False
        while time.time() - t0 < 900:
            if p.poll() is not None:
                log.close()
                tail = LOG.read_text(encoding="utf-8", errors="replace")[-1200:]
                res.update(ok=False, error=f"died rc={p.returncode}", log_tail=tail)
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
            print("  health timeout", flush=True)
            return res
        load_s = time.time() - t0
        time.sleep(3)
        snap = diag.vram_snapshot()
        res.update(load_s=round(load_s), free_mb=snap.get("free_mb"))
        print(f"  loaded in {load_s:.0f}s | free={snap.get('free_mb')} MB", flush=True)

        tg, ct, txt = gen(PROMPTS[0], 200)
        print(f"  warmup: {tg:.2f} t/s ({ct} tok) :: {txt[:60]!r}", flush=True)
        runs = []
        for pr in PROMPTS:
            tg, ct, txt = gen(pr, 250)
            runs.append(round(tg, 2))
            print(f"  steady: {tg:.2f} t/s ({ct} tok)", flush=True)
        pp = pp_shot()
        print(f"  pp: {pp:.1f} t/s", flush=True)
        res.update(ok=True, tg=round(sum(runs) / len(runs), 2), runs=runs,
                   pp=round(pp, 1), coherent=bool(txt.strip()))
    finally:
        p.terminate()
        try:
            p.wait(timeout=15)
        except Exception:
            p.kill()
        log.close()
        time.sleep(6)
    try:
        lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()
        hits = [ln.strip() for ln in lines
                if "moe-cache" in ln.lower() or "moe cache" in ln.lower()]
        for ln in hits[:4]:
            print("  cache: " + ln[:150], flush=True)
        if not hits:
            print("  cache: (no moe-cache lines at this verbosity)", flush=True)
    except Exception:
        pass
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print("  RESULT " + json.dumps({k: v for k, v in res.items() if k != "log_tail"}),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

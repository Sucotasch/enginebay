"""How much does the embedded MTP layer actually give? Sweep the draft length.

Our earlier number (24-27 t/s on the OLD Q6_K file with the separate mtp-*.gguf drafter)
was a LOSS. This file (UD-Q6_K_XL from ...-MTP-GGUF) carries the layer inline, so the
question is different. Protocol: same model and cache, 5 reps of 256 tokens per config,
median, interleaved order (baseline, n=1..3, baseline again) so drift shows up.

Usage: python bench_mtp_sweep.py --model <gguf>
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
SRV = REPO / "llama.cpp" / "versions" / "b12628-cuda-13.5" / "llama-server.exe"
LOG = REPO / "scripts" / "_research_moe" / "_srv_mtp.log"
OUT = REPO / "scripts" / "_research_moe" / "mtp_sweep_2026-11.jsonl"
PROMPT = "Write a Python function that merges two sorted lists efficiently, with tests."

CONFIGS = [
    ("baseline", []),
    ("mtp_n1", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"]),
    ("mtp_n2", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]),
    ("mtp_n3", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]),
    ("baseline_again", []),
]


def post(payload: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run(label: str, extra: list[str], model: str, reps: int) -> dict:
    args = [str(SRV), "-m", model, "-c", "65536", "-np", "1", "-ngl", "99", "-fa", "on",
            "-t", "5", "-tb", "6", "-ctk", "q4_0", "-ctv", "q4_0", "-b", "2048", "-ub", "512",
            "--kv-unified", "-cmoe", "--moe-cache-mib", "11000", "--load-mode", "none",
            "--jinja", "--host", "127.0.0.1", "--port", str(PORT), *extra]
    log = open(LOG, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(args, cwd=str(SRV.parent), stdout=subprocess.DEVNULL, stderr=log)
    res = {"label": label, "extra": extra}
    try:
        t0 = time.time()
        ok = False
        while time.time() - t0 < 900:
            if p.poll() is not None:
                res.update(ok=False, error=f"died rc={p.returncode}")
                print(f"  {label}: DIED rc={p.returncode}", flush=True)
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
        time.sleep(2)
        vals = []
        for _ in range(reps):
            t = time.time()
            r = post({"messages": [{"role": "user", "content": PROMPT}],
                      "max_tokens": 256, "temperature": 0.7, "stream": False})
            ct = (r.get("usage") or {}).get("completion_tokens", 0) or 1
            vals.append(ct / (time.time() - t))
        med = statistics.median(vals)
        res.update(ok=True, tg_median=round(med, 2), runs=[round(v, 1) for v in vals],
                   free_mb=diag.vram_snapshot().get("free_mb"))
        print(f"  {label:<16} median {med:6.2f} t/s  runs={[round(v,1) for v in vals]}", flush=True)
    finally:
        p.terminate()
        try:
            p.wait(timeout=20)
        except Exception:
            p.kill()
        log.close()
        time.sleep(5)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    results = [run(label, extra, a.model, a.reps) for label, extra in CONFIGS]
    base = next((r["tg_median"] for r in results if r["label"] == "baseline" and r.get("ok")), None)
    base2 = next((r["tg_median"] for r in results if r["label"] == "baseline_again" and r.get("ok")), None)
    print("\n===== MTP sweep =====")
    if base and base2:
        drift = (base2 - base) / base * 100
        print(f"  drift between the two baselines: {base:.2f} -> {base2:.2f} ({drift:+.1f}%)")
    for r in results:
        if not r.get("ok"):
            print(f"  {r['label']:<16} FAIL {r.get('error')}")
            continue
        delta = f"{(r['tg_median'] - base) / base * 100:+.1f}% vs baseline" if base else ""
        print(f"  {r['label']:<16} {r['tg_median']:6.2f} t/s  {delta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

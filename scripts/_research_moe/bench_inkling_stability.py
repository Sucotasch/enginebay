"""Inkling stability under the REAL desktop load (browser + video, never idle).

The user runs a 100-tab browser and a playing video while measuring, so the
numbers that matter are the ones under that load. This script:
  - runs the two best placements alternately (ABBA) so drift/thermal is shared,
  - samples free VRAM every second DURING generation to catch spikes,
  - reports mean AND worst case per config (comfort = no surprises, not max t/s).

Usage: python bench_inkling_stability.py [--reps 3]
"""
import argparse
import json
import subprocess
import sys
import threading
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
OUT = REPO / "scripts" / "_research_moe" / "inkling_stability_2026-11.jsonl"
LOG = REPO / "scripts" / "_research_moe" / "_srv_inkling_stab.log"

PROMPTS = [
    "Write a Python function that merges two sorted lists efficiently, with tests.",
    "Explain how a merge sort works, then write a short story about a lighthouse.",
]
LP = ("Please summarize the following text. " +
      ("The quick brown fox jumps over the lazy dog near the river bank at dawn. " * 260))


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
    t0 = time.time()
    r = post({"messages": [{"role": "user", "content": LP}],
              "max_tokens": 4, "temperature": 0.0, "stream": False})
    pt = r.get("usage", {}).get("prompt_tokens", 0) or 1
    return pt / (time.time() - t0)


class VramWatch(threading.Thread):
    """Sample free VRAM once a second while the run is in flight."""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples: list[int] = []
        self._ev = threading.Event()

    def run(self):
        while not self._ev.is_set():
            try:
                s = diag.vram_snapshot()
                if s.get("free_mb") is not None:
                    self.samples.append(int(s["free_mb"]))
            except Exception:
                pass
            self._ev.wait(1.0)

    def stop(self):
        self._ev.set()


def run(label: str, ncmoe: int) -> dict:
    args = [str(SRV), "-m", MODEL,
            "-c", "98304", "-np", "1", "-ngl", "99", "-fa", "on",
            "-t", "5", "-tb", "6", "-b", "2048", "-ub", "512",
            "--cache-type-k", "f16", "--cache-type-v", "f16",
            "--jinja", "--load-mode", "none",
            "--temp", "1.0", "--min-p", "0.05", "--top-p", "0.95", "--top-k", "64",
            "--n-cpu-moe", str(ncmoe),
            "--host", "127.0.0.1", "--port", str(PORT)]
    print(f"\n===== {label} (ncmoe {ncmoe}) =====", flush=True)
    log = open(LOG, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(args, cwd=str(SRV.parent), stdout=subprocess.DEVNULL, stderr=log)
    res: dict = {"label": label, "ncmoe": ncmoe}
    watch = None
    try:
        t0 = time.time()
        ok = False
        while time.time() - t0 < 900:
            if p.poll() is not None:
                res.update(ok=False, error=f"died rc={p.returncode}")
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
        time.sleep(3)
        watch = VramWatch()
        watch.start()
        w = gen(PROMPTS[0], 200)
        runs = [round(gen(pr, 250), 2) for pr in PROMPTS]
        pp = pp_shot()
        watch.stop()
        watch.join(timeout=3)
        free = watch.samples or [0]
        res.update(ok=True, load_s=round(time.time() - t0 - 1),
                   tg=round(sum(runs) / len(runs), 2), runs=runs, pp=round(pp, 1),
                   free_min=min(free), free_max=max(free),
                   free_mean=round(sum(free) / len(free)))
        print(f"  tg={res['tg']} runs={runs} pp={pp:.1f} | free min={res['free_min']} "
              f"mean={res['free_mean']} max={res['free_max']}", flush=True)
    finally:
        if watch:
            watch.stop()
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()

    seq = []
    for i in range(a.reps):
        seq.append(6 if i % 2 == 0 else 8)
        seq.append(8 if i % 2 == 0 else 6)
    print(f"sequence: {seq}", flush=True)

    results = [run(f"rep{i+1}_ncmoe{n}", n) for i, n in enumerate(seq)]
    print("\n===== STABILITY (real desktop load) =====", flush=True)
    for n in (6, 8):
        rows = [r for r in results if r.get("ncmoe") == n and r.get("ok")]
        if not rows:
            print(f"  ncmoe{n}: no successful runs", flush=True)
            continue
        tgs = [r["tg"] for r in rows]
        pps = [r["pp"] for r in rows]
        fmin = min(r["free_min"] for r in rows)
        print(f"  ncmoe{n}: tg mean={sum(tgs)/len(tgs):.2f} min={min(tgs):.2f} {tgs} | "
              f"pp mean={sum(pps)/len(pps):.0f} min={min(pps):.0f} | worst free={fmin} MB",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

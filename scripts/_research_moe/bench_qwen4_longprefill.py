"""Does a long prompt survive on qwen4exp? (#33871: CUDA illegal access ~20K prefill, -fa on)

Runs the chosen placement and prefills 13.6K, 24K and 49K tokens in ONE server (so the
allocation is fixed), reporting t/s and dying honestly if the process aborts.

Usage: python bench_qwen4_longprefill.py [--config gpu_e16_faon_q8]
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
sys.path.insert(0, str(REPO / "scripts" / "_research_moe"))
import engine_diag as diag  # noqa: E402
import bench_qwen4_params as q4  # noqa: E402

OUT = REPO / "scripts" / "_research_moe" / "qwen4_longprefill_2026-12.jsonl"
FILLER = ("The harbour office keeps a ledger of arrivals, departures, weather and repairs, "
          "written in ink and dated by hand. ")


def post(payload: dict, timeout: float = 3600) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{q4.PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="gpu_e16_faon_q8", choices=sorted(q4.CONFIGS))
    ap.add_argument("--depths", default="13600,24000,49000")
    ap.add_argument("--ctx", type=int, default=65536)
    a = ap.parse_args()
    depths = [int(x) for x in a.depths.split(",")]

    clean = q4.wait_clean()
    if clean is None:
        print("GPU not clean, aborting")
        return 1

    args = [str(q4.SRV), "-m", q4.MODEL, "-c", str(a.ctx), *q4.COMMON, *q4.CONFIGS[a.config]]
    print(f"=== {a.config}: long prefill {depths} ===", flush=True)
    log = open(q4.LOG, "w", encoding="utf-8", errors="replace")
    t_launch = time.time()
    p = subprocess.Popen(args, cwd=str(q4.SRV.parent), stdout=subprocess.DEVNULL, stderr=log)
    results = []
    try:
        ok = False
        while time.time() - t_launch < 1800:
            if p.poll() is not None:
                print("server died during load", flush=True)
                return 1
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{q4.PORT}/health", timeout=3) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        ok = True
                        break
            except Exception:
                pass
            time.sleep(3)
        if not ok:
            print("health timeout")
            return 1
        print(f"  loaded {time.time()-t_launch:.0f}s | free {diag.vram_snapshot().get('free_mb')} MB",
              flush=True)
        time.sleep(2)

        for target in depths:
            body = f"[q4 {time.time():.6f}] " + FILLER * max(1, int(target * 3.2 // 60))
            t = time.time()
            try:
                r = post({"messages": [{"role": "user", "content": body}],
                          "max_tokens": 8, "temperature": 0.0, "stream": False})
            except Exception as e:
                tail = q4.LOG.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
                print(f"  {target}: FAILED ({type(e).__name__}) :: {tail[-1][:120] if tail else ''}",
                      flush=True)
                results.append({"target": target, "ok": False, "error": type(e).__name__})
                break
            dt = time.time() - t
            pt = (r.get("usage") or {}).get("prompt_tokens", 0) or 1
            ct = (r.get("usage") or {}).get("completion_tokens", 0) or 0
            tps = pt / dt
            alive = p.poll() is None
            print(f"  {target}: prompt {pt} tok in {dt:.1f}s = {tps:.1f} t/s prefill, "
                  f"{ct} gen, server alive={alive}", flush=True)
            results.append({"target": target, "ok": True, "prompt_tokens": pt,
                            "seconds": round(dt, 1), "prefill_tps": round(tps, 1),
                            "alive": alive})
            if not alive:
                break
        # decode AFTER the context is filled: the agent-relevant number
        t = time.time()
        r = post({"messages": [{"role": "user",
                                "content": "Now summarise what you just read, in 200 tokens."}],
                  "max_tokens": 200, "temperature": 0.7, "stream": False})
        dt = time.time() - t
        ct = (r.get("usage") or {}).get("completion_tokens", 0) or 1
        print(f"  decode after fill: {ct} tok in {dt:.1f}s = {ct/dt:.2f} t/s", flush=True)
        results.append({"decode_after_fill": round(ct / dt, 2), "gen_tokens": ct})
    finally:
        p.terminate()
        try:
            p.wait(timeout=30)
        except Exception:
            p.kill()
        log.close()
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps({"config": a.config, "results": results}, ensure_ascii=False) + "\n")
    print("\nRESULT " + json.dumps(results, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

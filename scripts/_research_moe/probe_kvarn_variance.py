"""Why does the SAME beellama build give 6 t/s and 33 t/s minutes apart?

Three identical runs of one binary, one process each, with a hard rule: do not start until
the GPU is back at its baseline (>15000 MB free) and the previous PID is gone. For every run
we record: free VRAM at load, decode t/s, GPU clocks/power/temp, and the whole server log
(kept per run so the slow and fast runs can be diffed).

Usage: python probe_kvarn_variance.py [--engine bee050s|bee047] [--runs 3]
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
MODEL = r"G:\Ai\Models\qwen3.8-27b-IQ4_XS\qwen3.8-27b-IQ4_XS-pure.gguf"
OUT = REPO / "scripts" / "_research_moe" / "kvarn_variance_2026-11.jsonl"
PROMPT = "Write a Python function that merges two sorted lists efficiently, with tests."

ENGINES = {
    "bee047": REPO / "beellama.cpp" / "versions" / "preview-v0.4.7-cuda-13.3" / "llama-server.exe",
    "bee050": REPO / "beellama.cpp" / "versions" / "preview-v0.5.0-cuda-13.5" / "llama-server.exe",
    "bee050s": REPO / "beellama.cpp" / "versions" / "v0.5.0-cuda-13.5" / "llama-server.exe",
}
CTX = 98304
KVARN = ["-c", "__CTX__", "-np", "1", "-ngl", "99", "-b", "1024", "-ub", "256",
         "--kv-unified", "--cache-type-k", "kvarn5", "--cache-type-v", "kvarn4",
         "--kv-tail-tokens", "1024", "-t", "5", "-tb", "6", "--flash-attn", "on",
         "--jinja", "--reasoning", "auto", "--temp", "1.0", "--min-p", "0.0",
         "--top-p", "0.95", "--top-k", "20", "--presence-penalty", "0.0",
         "--repeat-penalty", "1.0", "--no-mmproj-offload"]


def gpu_state() -> dict:
    """Free VRAM (system wide) plus clocks/power/temp, so thermal drift shows up."""
    snap = diag.vram_snapshot()
    out = {"free_mb": snap.get("free_mb"), "used_mb": snap.get("used_mb")}
    try:
        q = ("clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,"
             "memory.used,pcie.link.gen.current,pcie.link.width.current")
        r = subprocess.run(["nvidia-smi", "--query-gpu=" + q, "--format=csv,noheader,nounits"],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
        vals = [v.strip() for v in r.stdout.strip().split(",")]
        if len(vals) >= 8:
            out.update(sm_clock=vals[0], mem_clock=vals[1], power_w=vals[2], temp_c=vals[3],
                       util_pct=vals[4], smi_mem=vals[5], pcie_gen=vals[6], pcie_width=vals[7])
    except Exception as e:
        out["smi_error"] = str(e)[:60]
    return out


def wait_free(min_mb: int = 15000, limit_s: float = 240) -> int | None:
    t0 = time.time()
    while time.time() - t0 < limit_s:
        free = diag.vram_snapshot().get("free_mb") or 0
        if free >= min_mb:
            return free
        time.sleep(5)
    return None


def gen(n: int = 250) -> float:
    t = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps({"messages": [{"role": "user", "content": PROMPT}],
                                                  "max_tokens": n, "temperature": 0.7,
                                                  "stream": False}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        body = json.loads(r.read())
    ct = (body.get("usage") or {}).get("completion_tokens", 0) or 1
    return ct / (time.time() - t)


def one_run(idx: int, tag: str, srv: Path) -> dict:
    free = wait_free()
    if free is None:
        print(f"  run {idx}: GPU never came free, skipping", flush=True)
        return {"run": idx, "ok": False, "error": "gpu busy"}

    pre = gpu_state()
    print(f"  run {idx}: free={free} MB, clocks={pre.get('sm_clock')} MHz, "
          f"{pre.get('power_w')} W, {pre.get('temp_c')} C - starting", flush=True)

    logp = REPO / "scripts" / "_research_moe" / f"_kvarn_run{idx}_{tag}.log"
    log = open(logp, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen([str(srv), "-m", MODEL, *[x.replace("__CTX__", str(CTX)) for x in KVARN],
                          "--host", "127.0.0.1", "--port", str(PORT)],
                         cwd=str(srv.parent), stdout=subprocess.DEVNULL, stderr=log)
    res = {"run": idx, "engine": tag, "free_mb": free, "pre": pre, "log": logp.name}
    try:
        t0 = time.time()
        ok = False
        while time.time() - t0 < 600:
            if p.poll() is not None:
                res.update(ok=False, error=f"died rc={p.returncode}")
                print(f"  run {idx}: DIED rc={p.returncode}", flush=True)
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
        at_load = gpu_state()
        print(f"  run {idx}: loaded {load:.0f}s, free after load={at_load.get('free_mb')} MB "
              f"({at_load.get('smi_mem')} MiB by nvidia-smi)", flush=True)

        tgs = []
        for k in range(2):
            tg = gen(250)
            tgs.append(round(tg, 2))
            print(f"  run {idx}: gen {k+1} = {tg:.2f} t/s", flush=True)
        after = gpu_state()
        res.update(ok=True, load_s=round(load), at_load=at_load, after=after,
                   tg=round(statistics.mean(tgs), 2), tgs=tgs)
        print(f"  run {idx}: mean {res['tg']} t/s | after: {after.get('sm_clock')} MHz, "
              f"{after.get('power_w')} W, {after.get('temp_c')} C, util {after.get('util_pct')}%",
              flush=True)
    finally:
        p.terminate()
        try:
            p.wait(timeout=25)
        except Exception:
            p.kill()
        log.close()
        back = wait_free(limit_s=180)
        print(f"  run {idx}: teardown, free={back} MB", flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="bee050s", choices=sorted(ENGINES))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=98304)
    a = ap.parse_args()
    global CTX
    CTX = a.ctx
    srv = ENGINES[a.engine]
    print(f"=== {a.engine}: {a.runs} identical runs, one process each ===", flush=True)
    results = [one_run(i, a.engine, srv) for i in range(1, a.runs + 1)]
    print("\n=== summary ===")
    for r in results:
        if r.get("ok"):
            print(f"  run {r['run']}: {r['tg']:6.2f} t/s  loads={r['tgs']}  "
                  f"free@start={r['free_mb']} free@load={r['at_load'].get('free_mb')}  "
                  f"clock={r['at_load'].get('sm_clock')} MHz")
        else:
            print(f"  run {r['run']}: FAIL {r.get('error')}")
    ok = [r["tg"] for r in results if r.get("ok")]
    if len(ok) >= 2:
        print(f"  spread: {min(ok)} .. {max(ok)} t/s  (x{max(ok)/min(ok):.1f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

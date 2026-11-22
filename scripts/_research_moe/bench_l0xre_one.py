"""Test the L0xRE portable ideas one config at a time, on the validated protocol.

Baselines from the same harness/protocol tonight (qwen3.8-27b-IQ4_XS-pure.gguf, 96K):
  beellama v0.4.7 KVarN            25.37 t/s / 1025.7 pp
  upstream b12628 (8 FFN on CPU)   12.78 t/s /  890.1 pp

Configs (one per invocation, `--config NAME`):
  bee047_dflash   beellama v0.4.7 + DFlash2 drafter (the most promising: KVarN base)
  up_embd         upstream + token embeddings on the CPU (frees VRAM)
  up_t2           upstream + -t 2 -tb 6 (their thread choice)
  up_dflash       upstream + DFlash2 drafter

Every run refuses to start unless the card is genuinely free, and waits for the VRAM to come
back before exiting - the dirty-start bug that invalidated the 2026-11-22 evening runs.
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
DRAFT = REPO / "scripts" / "_research_repos" / "_drafters" / "Qwen3.8-27B-DFlash2-Q4_K_M.gguf"
OUT = REPO / "scripts" / "_research_moe" / "l0xre_2026-11.jsonl"
LOG = REPO / "scripts" / "_research_moe" / "_srv_l0xre.log"

BEE047 = REPO / "beellama.cpp" / "versions" / "preview-v0.4.7-cuda-13.3" / "llama-server.exe"
UP = REPO / "llama.cpp" / "versions" / "b12628-cuda-13.5" / "llama-server.exe"

PROMPTS = [
    "Write a Python function that merges two sorted lists efficiently, with tests.",
    "Explain how a merge sort works, then write a short story about a lighthouse.",
]
REPEAT_PROMPT = ("Please summarize the following text. " +
                 ("The quick brown fox jumps over the lazy dog near the river bank at dawn. " * 260))

DFLASH = ["--model-draft", str(DRAFT), "--spec-type", "draft-dflash",
          "--spec-draft-n-max", "7", "--spec-draft-ngl", "99",
          "--spec-draft-type-k", "q4_0", "--spec-draft-type-v", "q4_0",
          "--spec-draft-threads", "2", "--spec-draft-threads-batch", "6"]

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

CONFIGS = {
    "bee047_dflash": (BEE047, KVARN + DFLASH),
    "up_dflash": (UP, UPSTREAM + DFLASH),
    "up_embd": (UP, UPSTREAM + ["-ot", r"token_embd.*=CPU"]),
    "up_t2": (UP, UPSTREAM[:] ),
}


def post(payload: dict, timeout: float = 1200) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_free(min_mb: int = 15000, limit_s: float = 180) -> int | None:
    t0 = time.time()
    while time.time() - t0 < limit_s:
        free = diag.vram_snapshot().get("free_mb") or 0
        if free >= min_mb:
            return free
        time.sleep(5)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    a = ap.parse_args()
    srv, params = CONFIGS[a.config]
    if "dflash" in a.config and not DRAFT.is_file():
        print(f"drafter missing: {DRAFT}")
        return 1
    if a.config == "up_t2":
        params = [p for p in UPSTREAM if p not in ("-t", "5")] if False else UPSTREAM[:]
        i = params.index("-t")
        params[i + 1] = "2"

    free = wait_free()
    if free is None:
        print("refusing: the GPU never came free (dirty start would invalidate the run)")
        return 1
    print(f"[{a.config}] gpu free {free} MB, starting", flush=True)

    log = open(LOG, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen([str(srv), "-m", MODEL, *params,
                                "--host", "127.0.0.1", "--port", str(PORT)],
                               cwd=str(srv.parent),
                         stdout=subprocess.DEVNULL, stderr=log)
    res = {"label": a.config, "engine": srv.parent.name, "ctx": 98304}
    try:
        t0 = time.time()
        ok = False
        while time.time() - t0 < 600:
            if p.poll() is not None:
                tail = LOG.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-2:]
                print(f"DIED rc={p.returncode}: {tail[-1][:160] if tail else ''}")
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
        load = time.time() - t0
        time.sleep(3)
        snap = diag.vram_snapshot()
        print(f"  loaded {load:.0f}s | free {snap.get('free_mb')} MB", flush=True)

        tgs = []
        for pr in PROMPTS:
            t = time.time()
            r = post({"messages": [{"role": "user", "content": pr}],
                      "max_tokens": 250, "temperature": 0.7, "stream": False})
            dt = time.time() - t
            ct = (r.get("usage") or {}).get("completion_tokens", 0) or 1
            tgs.append(ct / dt)
            print(f"  gen {ct} tok / {dt:.1f}s = {ct/dt:.2f} t/s", flush=True)

        t = time.time()
        r = post({"messages": [{"role": "user", "content": REPEAT_PROMPT}],
                  "max_tokens": 4, "temperature": 0.0, "stream": False})
        dt1 = time.time() - t
        pt = (r.get("usage") or {}).get("prompt_tokens", 0) or 1
        pp = pt / dt1
        print(f"  pp {pt} tok / {dt1:.1f}s = {pp:.1f} t/s", flush=True)

        t2 = time.time()
        post({"messages": [{"role": "user", "content": REPEAT_PROMPT}],
              "max_tokens": 4, "temperature": 0.0, "stream": False})
        dt2 = time.time() - t2
        res.update(ok=True, load_s=round(load), free_mb=snap.get("free_mb"),
                   tg=round(statistics.mean(tgs), 2), runs=[round(x, 2) for x in tgs],
                   pp=round(pp, 1), pp_tokens=pt, repeat_s=round(dt2, 2),
                   repeat_gain=round(dt1 / dt2, 1))
        print(f"  repeat {dt2:.2f}s ({dt1/dt2:.1f}x)", flush=True)
    finally:
        p.terminate()
        try:
            p.wait(timeout=20)
        except Exception:
            p.kill()
        log.close()
        back = wait_free(limit_s=120)
        print(f"  teardown: gpu free {back} MB", flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(f"RESULT {json.dumps(res, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

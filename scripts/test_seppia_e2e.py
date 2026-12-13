"""Live end-to-end test for the seppia engine, through the launcher's own code path.

What it proves (and what it does not):
  * the binary is discovered by the launcher (get_installed_versions + exe_name),
  * the command line is the one the launcher builds (seppia_argv + the preset params),
  * the server answers /health inside the load budget,
  * a real chat completion returns actual text,
  * /props is absent - that is the DSH GUI's llama.cpp-router endpoint, so a client that
    requires it must be taught to tolerate 404 (or the engine must grow the route).

Run: python scripts/test_seppia_e2e.py [--ctx 262144] [--port 8123]
Needs the GPU and the model on disk; takes ~40 s (the engine loads in ~25 s).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import launcher  # noqa: E402

MODEL = Path(r"G:\Ai\lmstudio-community\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-Q4_K_M.gguf")
fails: list[str] = []


def check(name: str, ok: bool, detail="") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""))
    if not ok:
        fails.append(name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--port", default="8123")
    a = ap.parse_args()

    eng = launcher.ENGINES["seppia"]
    versions = launcher.get_installed_versions(eng["versions_dir"], None, eng["exe_name"])
    check("launcher finds an installed seppia build", bool(versions) and bool(versions[0]["path"]),
          versions[0]["name"] if versions else "none")
    if not versions or not versions[0]["path"]:
        return 1
    binary = versions[0]["path"]

    params = f"--quant kv=seal2 --embed-host on --ctx {a.ctx} --vram-budget 16gb --drafter none"
    argv = launcher.seppia_argv(binary, str(MODEL), params, "127.0.0.1", a.port)
    check("argv is seppia-shaped", argv[1] == "serve" and argv[2] == str(MODEL), " ".join(argv[:4]))
    print("  launching: " + " ".join(argv))

    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
                            | subprocess.CREATE_NO_WINDOW)
    base = f"http://127.0.0.1:{a.port}"
    try:
        t0, ready = time.time(), False
        while time.time() - t0 < 180:
            if proc.poll() is not None:
                tail = (proc.stdout.read() or b"").decode("utf-8", "replace").splitlines()[-3:]
                check("engine stays up", False, " | ".join(tail))
                return 1
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1.5)
        check("/health answers inside 180 s", ready, f"{time.time() - t0:.0f} s")
        if not ready:
            return 1

        body = json.dumps({"messages": [{"role": "user", "content": "Reply with the word READY."}],
                           "max_tokens": 96, "temperature": 0.0}).encode()
        req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            payload = json.loads(r.read())
        text = (payload["choices"][0]["message"].get("content") or "").strip()
        usage = payload.get("usage") or {}
        check("chat completion returns text", bool(text), repr(text[:60]))
        check("usage reports tokens", int(usage.get("completion_tokens") or 0) > 0, str(usage))

        try:
            urllib.request.urlopen(base + "/props", timeout=5)
            props_status = 200
        except urllib.error.HTTPError as e:
            props_status = e.code
        except Exception:  # noqa: BLE001
            props_status = 0
        print(f"NOTE /props -> {props_status} (the DSH GUI's router client asks for it; 404 means "
              f"that client must tolerate a missing route)")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()

    print("\n" + ("ALL OK" if not fails else f"FAILURES ({len(fails)}): {fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

"""Live end-to-end test for the seppia engine, using the SHIPPED preset.

What it proves:
  * the binary is discovered by the launcher (get_installed_versions + exe_name),
  * the preset `Qwen4-35B-A3B (seppia 256K)` carries Qwen4's official sampling defaults
    (temperature 1.0, top_p 0.95, top_k 20, min_p 0) and the engine accepts every flag,
  * the argv is the one the launcher builds (seppia_argv + those params),
  * the server answers /health inside the load budget,
  * a real chat completion returns text,
  * /props is absent - a llama.cpp-router client must tolerate that (recorded, not asserted).

Run: python scripts/test_seppia_e2e.py [--port 8123]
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
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import launcher  # noqa: E402

PRESET = "Qwen4-35B-A3B (seppia 256K)"
MODEL = Path(r"G:\Ai\lmstudio-community\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-Q4_K_M.gguf")
fails: list[str] = []


def check(name: str, ok: bool, detail="") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""))
    if not ok:
        fails.append(name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="")
    a = ap.parse_args()

    presets = json.loads((REPO / "launcher_presets.json").read_text(encoding="utf-8"))
    preset = presets[PRESET]
    params = preset["params"]
    port = a.port or preset["port"]

    check("preset exists with params and a port", bool(params) and bool(port), f"port {port}")
    for flag, want in (("--temperature", "1.0"), ("--top-p", "0.95"),
                       ("--top-k", "20"), ("--min-p", "0.0")):
        check(f"preset carries Qwen4's {flag} {want}", f"{flag} {want}" in params)
    check("preset does not pin a model path", ".gguf" not in params)

    eng = launcher.ENGINES["seppia"]
    versions = launcher.get_installed_versions(eng["versions_dir"], None, eng["exe_name"])
    check("launcher finds an installed seppia build", bool(versions) and bool(versions[0]["path"]),
          versions[0]["name"] if versions else "none")
    if not versions or not versions[0]["path"]:
        return 1
    binary = versions[0]["path"]
    check("binary belongs to the seppia engine",
          launcher.binary_belongs_to_engine(binary, "seppia") is True)

    argv = launcher.seppia_argv(binary, str(MODEL), params, preset["host"], port)
    check("argv is seppia-shaped", argv[1] == "serve" and argv[2] == str(MODEL), " ".join(argv[:4]))
    print("  launching: " + " ".join(argv))

    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
                            | subprocess.CREATE_NO_WINDOW)
    base = f"http://{preset['host']}:{port}"
    try:
        t0, ready = time.time(), False
        while time.time() - t0 < 180:
            if proc.poll() is not None:
                tail = (proc.stdout.read() or b"").decode("utf-8", "replace").splitlines()[-3:]
                check("engine stays up (all preset flags accepted)", False, " | ".join(tail))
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
                           "max_tokens": 96}).encode()      # no sampling: server defaults apply
        req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            payload = json.loads(r.read())
        text = (payload["choices"][0]["message"].get("content") or "").strip()
        usage = payload.get("usage") or {}
        check("chat completion returns text (server-side sampling)", bool(text), repr(text[:60]))
        check("usage reports tokens", int(usage.get("completion_tokens") or 0) > 0, str(usage))

        try:
            urllib.request.urlopen(base + "/props", timeout=5)
            props_status = 200
        except urllib.error.HTTPError as e:
            props_status = e.code
        except Exception:  # noqa: BLE001
            props_status = 0
        print(f"NOTE /props -> {props_status} (a llama.cpp-router client asks for it; the engine "
              f"has no such route, so that client must tolerate 404)")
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

"""E2E test for the VRAM guard: real launch → measure → record → re-check.

Runs headless (QT_QPA_PLATFORM=offscreen) with the real beellama binary and
the real IQ4_XS model on a scratch port (8099), never touching 8080/8888.

LIVE CONFIG ISOLATION (Audit.md F-12 / N-03): constructing the window registers
providers, setting the port rewrites the client configs, and _start_server()
overwrites launcher_config.json. All three module paths are pointed at a scratch
file / None before the window exists, so a run cannot repoint the user's Hermes
or DSH client at 8099. (No restore step is needed: the patching lives in this
process and dies with it.)
"""
import sys
import time
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import launcher  # noqa: E402
import engine_diag as diag  # noqa: E402

app = launcher.QApplication([])

SCRATCH = REPO / "scripts" / "_cfgtest_tmp"
SCRATCH.mkdir(exist_ok=True)
launcher.CONFIG_FILE = SCRATCH / "launcher_config.json"
launcher.HERMES_CONFIG = None
launcher.DSH_SETTINGS = None

w = launcher.LLMLauncher()

# Select the engine BEFORE the binary: since 2026-12-13 the launcher repoints a binary that
# belongs to another engine (correctly), so setting a beellama path while the combo still says
# llama.cpp silently launched llama.cpp with kvarn flags -> exit 1, never ready.
_idx = w.engine_combo.findData("beellama.cpp")
assert _idx >= 0, "beellama.cpp missing from the engine combo"
w.engine_combo.setCurrentIndex(_idx)   # runs _on_engine_changed: params + binary follow the engine

MODEL = "G:/Ai/Models/qwen3.8-27b-IQ4_XS/qwen3.8-27b-IQ4_XS-pure.gguf"
BINARY = "beellama.cpp/versions/preview-v0.4.5-cuda-13.3/llama-server.exe"
PARAMS = ("-c 98304 -np 1 -ngl 99 -b 1024 -ub 256 --kv-unified "
          "--cache-type-k kvarn5 --cache-type-v kvarn4 --kv-tail-tokens 1024 "
          "-t 5 -tb 6 --flash-attn on --jinja --reasoning auto --temp 1.0 "
          "--min-p 0.0 --top-p 0.95 --top-k 20 --no-mmproj-offload")

w.model_entry.setText(MODEL)
w.bin_entry.setText(BINARY)
w.params_text.setPlainText(PARAMS)
w.host_entry.setText("127.0.0.1")
w.port_entry.setText("8099")

print("--- launching via _start_server (guard runs first) ---")
w._start_server()
assert w.process is not None, "process failed to start"
print("pid:", w.process.pid)

deadline = time.time() + 180
while time.time() < deadline and not w._server_ready:
    app.processEvents()
    time.sleep(0.2)
print("ready:", w._server_ready)
assert w._server_ready, "server never became ready in 180s"

app.processEvents()
time.sleep(1.5)   # let the record land
app.processEvents()

key = launcher.vram_need_key(MODEL, w._current_engine_id(), PARAMS)
recs = launcher.load_vram_records()
print("record key:", key)
print("record:", recs.get(key))
assert key in recs and recs[key].get("mb", 0) > 1000, "no VRAM record written!"

need_mb, measured = w._vram_need_mb(MODEL, w._current_engine_id(), PARAMS)
print(f"second-launch need: {need_mb} MB, measured={measured}")
assert measured and need_mb == recs[key]["mb"]

snap = diag.vram_snapshot()
free_mb = snap["free_mb"]
level = ("green" if free_mb >= need_mb + 512
         else "yellow" if free_mb >= need_mb else "red")
print(f"free={free_mb}, need={need_mb} -> level={level} "
      f"(server running: second launch should be red/yellow)")

w._stop_server()
# Retry instead of asserting on one sample: WDDM releases a 15 GB dense load slowly, and
# another GPU consumer can move in the same window (Audit.md F-12). The server held ~15 GB,
# so a real release must lift free VRAM by gigabytes, not by a few MB of noise.
free2 = free_mb
deadline = time.time() + 60
while time.time() < deadline and free2 < free_mb + 2000:
    time.sleep(1)
    free2 = diag.vram_snapshot()["free_mb"]
print(f"after stop: free={free2} (VRAM released)")
assert free2 >= free_mb + 2000, f"VRAM did not free after stop (free {free_mb} -> {free2})"

print("E2E: ALL OK")

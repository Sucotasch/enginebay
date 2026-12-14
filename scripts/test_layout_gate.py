"""Layout gate: refuse a GGUF the engine's loader cannot actually read (2026-12-14).

seppia implements `inkling2_loop`, but its loader requires the official attention-sink parameter
(`blk.0.attn_sink.weight`). Unsloth-style conversions carry `attn_sink_proj.weight` and fail at load
with "missing tensor blk.0.attn_sink.weight"; the launcher must say that before spawning 14 GB.

Run: .venv\\Scripts\\python.exe scripts/test_layout_gate.py
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import launcher  # noqa: E402

fails = 0


def check(name: str, ok: bool, detail="") -> None:
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""))
    if not ok:
        fails += 1


OFFICIAL = {"ok": True, "names": ["blk.0.attn_sink.weight", "blk.0.attn_q.weight",
                                  "blk.0.ffn_gate_exps.weight"]}
UNSLOTH = {"ok": True, "names": ["blk.0.attn_sink_proj.weight", "blk.0.attn_q.weight"]}

check("official Inkling layout passes seppia",
      launcher.engine_layout_problem("seppia", "inkling2_loop", "m.gguf", layout=OFFICIAL) is None)
msg = launcher.engine_layout_problem("seppia", "inkling2_loop", "m.gguf", layout=UNSLOTH)
check("Unsloth layout is refused", bool(msg), msg)
check("refusal names the required tensor", bool(msg) and "blk.0.attn_sink.weight" in msg, msg)
check("refusal names the present alternative",
      bool(msg) and "attn_sink_proj.weight" in msg, msg)
check("llama.cpp has no such requirement",
      launcher.engine_layout_problem("llama.cpp", "inkling2_loop", "m.gguf", layout=UNSLOTH) is None)
check("another engine is not affected",
      launcher.engine_layout_problem("beellama.cpp", "qwen4exp", "m.gguf", layout=UNSLOTH) is None)
check("an unreadable layout is left to the engine",
      launcher.engine_layout_problem("seppia", "inkling2_loop", "m.gguf",
                                     layout={"ok": False}) is None)
check("empty names are left to the engine",
      launcher.engine_layout_problem("seppia", "inkling2_loop", "m.gguf",
                                     layout={"ok": True, "names": []}) is None)
check("qwen4exp on seppia is unaffected",
      launcher.engine_layout_problem("seppia", "qwen4exp", "m.gguf", layout=UNSLOTH) is None)

# the measured facts live in the preset description, not only in this test
import json  # noqa: E402
desc = json.loads((REPO / "launcher_presets.json").read_text(encoding="utf-8"))[
    "Inkling 2 Mini (MoE)"]["desc"]
check("preset desc recommends the measured build", "b13171" in desc and "39.1" in desc, desc[-120:])
check("preset desc records the seppia layout limit", "attn_sink" in desc and "seppia" in desc)

print("\n" + ("ALL OK" if not fails else f"FAILURES ({fails})"))
sys.exit(1 if fails else 0)

"""Guard the Qwen4 presets: two sampling profiles, correct mode switches, no model paths.

Only pure JSON - no GPU, no server. The official values come from
Qwen/Qwen4-35B-A3B/generation_config.json and the model card's Best Practices:

  Thinking:     temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence 0.0, repetition 1.0
  Non-thinking: temperature 0.7, top_p 0.80, top_k 20, min_p 0.0, presence 1.5, repetition 1.0

Run: python scripts/test_qwen4_presets.py
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
fails: list[str] = []


def check(name: str, ok: bool, detail="") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""))
    if not ok:
        fails.append(name)


THINK = ["--temp 1.0", "--top-p 0.95", "--top-k 20", "--min-p 0.0",
         "--presence-penalty 0.0", "--repeat-penalty 1.0"]
NON_THINK = ["--temp 0.7", "--top-p 0.8", "--top-k 20", "--min-p 0.0",
             "--presence-penalty 1.5", "--repeat-penalty 1.0"]
SEPPIA_THINK = ["--temperature 1.0", "--top-p 0.95", "--top-k 20", "--min-p 0.0",
                "--presence-penalty 0.0", "--repeat-penalty 1.0"]
SEPPIA_NON_THINK = ["--temperature 0.7", "--top-p 0.8", "--top-k 20", "--min-p 0.0",
                    "--presence-penalty 1.5", "--repeat-penalty 1.0"]


def main() -> int:
    d = json.loads((REPO / "launcher_presets.json").read_text(encoding="utf-8"))
    q4 = {k: v for k, v in d.items() if k.startswith("Qwen4-35B-A3B")}
    check("four Qwen4 presets exist (2 thinking, 2 non-thinking)", len(q4) == 4, sorted(q4))

    cases = {
        "Qwen4-35B-A3B (MoE)": THINK,
        "Qwen4-35B-A3B (MoE non-thinking)": NON_THINK,
        "Qwen4-35B-A3B (seppia 256K)": SEPPIA_THINK,
        "Qwen4-35B-A3B (seppia 256K non-thinking)": SEPPIA_NON_THINK,
    }
    for name, wanted in cases.items():
        p = d.get(name)
        check(f"{name} exists", p is not None)
        if not p:
            continue
        params = p["params"]
        missing = [f for f in wanted if f not in params]
        check(f"{name} carries the official sampler", not missing, missing)
        check(f"{name} has a non-empty description", bool(p.get("desc", "").strip()))
        check(f"{name} stores no model path", ".gguf" not in params and "/" not in params)

    moe = d["Qwen4-35B-A3B (MoE)"]["params"]
    non = d["Qwen4-35B-A3B (MoE non-thinking)"]["params"]
    check("thinking preset keeps --reasoning auto", "--reasoning auto" in moe)
    check("non-thinking preset turns thinking off with the launch flag",
          "--reasoning off" in non and "--reasoning auto" not in non)
    check("non-thinking preset drops the effort level", "--reasoning-effort" not in non)

    sep = d["Qwen4-35B-A3B (seppia 256K)"]["params"]
    sep_non = d["Qwen4-35B-A3B (seppia 256K non-thinking)"]["params"]
    for nm, pp in (("seppia thinking", sep), ("seppia non-thinking", sep_non)):
        check(f"{nm} uses seppia's own flags and no llama-server ones",
              all(f in pp for f in ("--quant kv=seal2", "--embed-host on", "--vram-budget 16gb"))
              and "-m " not in pp and "--host " not in pp)
        check(f"{nm} has no llama.cpp sampler spelling", "--temp " not in pp)

    print("\n" + ("ALL OK" if not fails else f"FAILURES ({len(fails)}): {fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

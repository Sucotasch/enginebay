"""F6 tests: params are fields both ways, and everything we do not model survives verbatim.

The property that matters: with no change the string comes back byte-identical, and an edit touches
only that flag's value - quoting, order, Windows paths and unknown flags included.

Run: python scripts/test_f6_params.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import launcher  # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, detail="") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""))
    if not ok:
        fails.append(name)


LLAMA = ("-c 98304 -np 1 -ngl 99 -b 1024 -ub 256 -t 5 -tb 6 "
         "--cache-type-k q4_0 --cache-type-v q4_0 --flash-attn on --jinja --reasoning auto "
         "--temp 1.0 --no-mmproj-offload -ot per_layer_token_embd=CPU")
SEPPIA = ("--quant kv=seal2 --embed-host on --ctx 262144 --vram-budget 16gb --drafter none "
          "--temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 "
          "--repeat-penalty 1.0")
QUOTED = '-m "G:\\\\Ai\\\\model.gguf" -c 4096 --n-cpu-moe 22 -ot "blk\\.6\\.ffn_.*=CPU" --foo bar'


def main() -> int:
    # ---- round-trip identity -------------------------------------------------------
    for name, text in (("llama.cpp", LLAMA), ("seppia", SEPPIA), ("quoted", QUOTED)):
        check(f"{name}: no change -> byte-identical", launcher.apply_fields(text, {}) == text)

    # ---- parsing -------------------------------------------------------------------
    f = launcher.parse_params(LLAMA)["fields"]
    for key, want in (("ctx", "98304"), ("np", "1"), ("ngl", "99"), ("batch", "1024"),
                      ("ubatch", "256"), ("threads", "5"), ("threads_batch", "6"),
                      ("kv_k", "q4_0"), ("kv_v", "q4_0"), ("flash", "on"),
                      ("reasoning", "auto"), ("temperature", "1.0")):
        check(f"llama.cpp field {key}", f.get(key) == want, f.get(key))

    fs = launcher.parse_params(SEPPIA)["fields"]
    for key, want in (("ctx", "262144"), ("temperature", "1.0"), ("top_p", "0.95"),
                      ("top_k", "20"), ("min_p", "0.0"), ("presence", "0.0"), ("repeat", "1.0")):
        check(f"seppia field {key}", fs.get(key) == want, fs.get(key))

    unknown = launcher.parse_params(QUOTED)["unknown"]
    check("unknown flags are listed", "--foo" in unknown and "bar" in unknown, unknown)
    check("quoted values are not mistaken for flags",
          any("blk" in tok for tok in unknown), unknown)

    # ---- edits touch only that value ------------------------------------------------
    got = launcher.apply_fields(LLAMA, {"ctx": 65536})
    check("edit ctx rewrites only its value", got == LLAMA.replace("-c 98304", "-c 65536"), got)
    got = launcher.apply_fields(LLAMA, {"ncmoe": 20})
    check("adding an absent field appends it with its spelling",
          got.endswith("--n-cpu-moe 20") and got.startswith(LLAMA), got[-40:])
    got = launcher.apply_fields(LLAMA.replace("--flash-attn on", "--flash-attn off"), {"flash": "on"})
    check("boolean-ish flag value is rewritten",
          "--flash-attn on" in got and "--flash-attn off" not in got)
    got = launcher.apply_fields(SEPPIA, {"ctx": 131072})
    check("seppia keeps --ctx spelling", "--ctx 131072" in got and "-c " not in got, got[:60])

    # ---- removal -------------------------------------------------------------------
    got = launcher.apply_fields(LLAMA, {"threads_batch": ""})
    check("empty value removes the flag and its value",
          "-tb 6" not in got and "-t 5" in got, got)
    got = launcher.apply_fields(LLAMA, {"ncmoe": ""})
    check("removing an absent field is a no-op", got == LLAMA)

    # ---- quoting and Windows paths survive ------------------------------------------
    got = launcher.apply_fields(QUOTED, {"ctx": 8192})
    check("quoted paths survive an edit", '"G:\\\\Ai\\\\model.gguf"' in got, got[:60])
    check("quoted -ot pattern survives", '"blk\\.6\\.ffn_.*=CPU"' in got, got)
    check("unknown tail survives", got.endswith("--foo bar"), got[-20:])

    # ---- = form --------------------------------------------------------------------
    inline = "-c=4096 -ub=256 --jinja"
    check("= form is parsed", launcher.parse_params(inline)["fields"].get("ctx") == "4096")
    got = launcher.apply_fields(inline, {"ctx": 8192})
    check("= form is rewritten in place", got == "-c=8192 -ub=256 --jinja", got)

    # ---- dialog --------------------------------------------------------------------
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    dlg = launcher.FieldsDialog(None, LLAMA)
    check("FieldsDialog builds with every field", len(dlg.edits) == len(launcher.PARAM_FIELDS))
    dlg.edits["ctx"].setText("32768")
    dlg._apply()
    check("dialog applies only the changed field",
          dlg.result_params is not None and "-c 32768" in dlg.result_params
          and "--jinja" in dlg.result_params and dlg.result_params != LLAMA)
    dlg.close()

    print("\n" + ("ALL OK" if not fails else f"FAILURES ({len(fails)}): {fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

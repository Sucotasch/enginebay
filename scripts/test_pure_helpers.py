"""Pure helpers that can be wrong with no Qt, no GPU and no server involved.

Covers the wave-C fixes that have no other home:
  N-02  anchored config insertion (and refusal when the key is missing)
  F-09  plausible_vram_delta bounds + ctx parsing
  N-06  path-flag resolution for the flags the engines actually ship
  F-20  Hermes discovery never falls back to the process CWD
"""
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TMP = REPO / "scripts" / "_puretest_tmp"
sys.path.insert(0, str(REPO))

import launcher  # noqa: E402

fails: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name + (f" — {detail}" if detail else ""))
    if not cond:
        fails.append(name)


def main() -> int:
    TMP.mkdir(exist_ok=True)
    try:
        # ── N-02: anchored insertion ─────────────────────────────────────
        sample = ("providers:\n  other:\n    base_url: http://x/v1\n"
                  "fallback_providers:\n  - other\n"
                  "# Supported providers:\n")
        out = launcher._insert_after_top_level_key(sample, "providers", "  local-llama:\n")
        check("insertion lands only under the top-level key",
              out is not None and out.count("local-llama") == 1, repr(out))
        check("absent key returns None",
              launcher._insert_after_top_level_key("nope: 1\n", "providers", "x") is None)
        check("_yaml_ok detects invalid YAML",
              launcher._yaml_ok("a: 1\n") is True and launcher._yaml_ok("a: [1,\n") is False)

        real = Path.home() / ".hermes" / "config.yaml"
        if real.exists():
            content = real.read_text(encoding="utf-8")
            stripped = "\n".join(l for l in content.splitlines()
                                 if "local-llama" not in l) + "\n"
            block = "  local-llama:\n    base_url: http://127.0.0.1:8888/v1\n"
            new = launcher._insert_after_top_level_key(stripped, "providers", block)
            check("real config: exactly one injection, still valid YAML",
                  new is not None and new.count("  local-llama:") == 1
                  and launcher._yaml_ok(new) is not False)
        else:
            print("SKIP real-config injection check (no ~/.hermes/config.yaml)")

        # ── F-09: measurement bounds ─────────────────────────────────────
        probe = TMP / "probe_1mb.bin"
        probe.write_bytes(b"\0" * (1024 * 1024))
        check("implausible huge delta rejected",
              launcher.plausible_vram_delta(500_000, str(probe)) is False)
        check("tiny delta rejected", launcher.plausible_vram_delta(4, str(probe)) is False)
        check("realistic delta accepted",
              launcher.plausible_vram_delta(2000, str(probe)) is True)
        check("unknown file: only the floor applies",
              launcher.plausible_vram_delta(9000, str(TMP / "missing.gguf")) is True)
        check("ctx parsed", launcher._ctx_from_params("-c 98304 -ngl 99") == "98304")
        check("ctx with --ctx-size", launcher._ctx_from_params("--ctx-size 65536") == "65536")
        check("ctx absent", launcher._ctx_from_params("-ngl 99") == "?")
        check("vram_need_key uses the same parse",
              launcher.vram_need_key("m.gguf", "ik_llama.cpp", "-c 98304")
              == "ik_llama.cpp|m.gguf|c98304")

        # ── N-06: path-taking flags ──────────────────────────────────────
        new_flags = {"--grammar-file", "--lora", "--lora-scaled", "--model-draft",
                     "--control-vector", "--control-vector-scaled"}
        check("previously missing flags are in the set",
              new_flags <= launcher._PATH_ARG_FLAGS,
              str(sorted(new_flags - launcher._PATH_ARG_FLAGS)))
        check("flag absent from every shipped engine removed",
              "--prompt-cache-file" not in launcher._PATH_ARG_FLAGS)
        tpl = REPO / "configs" / "qwen3.8_sharp_chat_template.jinja"
        if tpl.exists():
            resolved = launcher.resolve_param_paths(
                "--chat-template-file configs/qwen3.8_sharp_chat_template.jinja")
            check("project-relative template path absolutised",
                  str(tpl).replace("\\", "/") in resolved, resolved)
        missing = launcher.resolve_param_paths("--grammar-file configs/missing.gbnf")
        check("missing file left verbatim", "configs/missing.gbnf" in missing, missing)
        kwargs = launcher.resolve_param_paths(
            '--chat-template-kwargs \'{"enable_thinking": true}\' --temp 1.0')
        check("JSON kwargs survive the round-trip",
              "enable_thinking" in kwargs and "--temp 1.0" in kwargs, kwargs)

        # ── F-05: separator-insensitive path comparison ──────────────────
        check("_under accepts both separators",
              launcher._under("G:/Ai/Models/x.gguf", "G:\\Ai")
              and launcher._under("G:\\Ai\\Models\\x.gguf", "G:/Ai"))
        check("_under rejects foreign paths",
              launcher._under("G:/Other/x.gguf", "G:/Ai") is False)

        # ── F-20: Hermes is never discovered relative to the CWD ─────────
        # Path("") / "hermes" is Path("hermes") — a CWD-relative path. With
        # APPDATA/LOCALAPPDATA unset, the old code could therefore "find" a
        # hermes/config.yaml in whatever directory the launcher was started in.
        home = TMP / "home"            # empty home: no .hermes here
        home.mkdir(exist_ok=True)
        cwd = TMP / "cwd"
        (cwd / "hermes").mkdir(parents=True, exist_ok=True)
        (cwd / "hermes" / "config.yaml").write_text("providers: []\n", encoding="utf-8")
        saved_env = {k: os.environ.get(k) for k in
                     ("APPDATA", "LOCALAPPDATA", "HOME", "USERPROFILE")}
        saved_cwd = Path.cwd()
        try:
            os.environ["APPDATA"] = ""
            os.environ["LOCALAPPDATA"] = ""
            os.environ["HOME"] = str(home)
            os.environ["USERPROFILE"] = str(home)      # what Path.home() reads
            os.chdir(cwd)
            found = launcher.find_hermes_home()
            check("empty APPDATA/LOCALAPPDATA -> no CWD-relative Hermes",
                  found is None, f"got {found}")
            # Emulate the pre-fix expression and prove the check above is not
            # vacuous: Path("") is ".", so it resolves to the CWD we chdir'd to
            # (same pattern as test_config_persistence.py).
            old_candidates = [Path(os.environ.get("APPDATA", "")) / "hermes"]
            old_found = next((p for p in old_candidates
                              if p.exists() and (p / "config.yaml").exists()), None)
            check("the old expression really resolved to the CWD",
                  old_found is not None, str(old_found))
            # positive control: the lookup must still find a real one
            (home / "hermes").mkdir(exist_ok=True)
            (home / "hermes" / "config.yaml").write_text("providers: []\n",
                                                          encoding="utf-8")
            os.environ["APPDATA"] = str(home)
            check("APPDATA/Hermes still found (positive control)",
                  launcher.find_hermes_home() == home / "hermes",
                  str(launcher.find_hermes_home()))
        finally:
            os.chdir(saved_cwd)
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    finally:
        shutil.rmtree(TMP, ignore_errors=True)

    if fails:
        print("FAIL:")
        for f in fails:
            print("  -", f)
        return 1
    print("OK: pure helpers behave")
    return 0


if __name__ == "__main__":
    sys.exit(main())

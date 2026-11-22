"""Engine hooks: the llama-server path must not change, Strata must stay contained.

Run: python scripts/test_engine_hooks.py

Regression net for the `ENGINES` extension added for Strata (an engine whose CLI is not
llama-server shaped). Three kinds of assertion:
  * golden: the default argv shape is identical to what the three existing engines used;
  * contract: Strata's env/argv keep every file inside the engine folder, refuse an
    unsupported file with an actionable message, and never touch the user profile;
  * measured: the two real refusals of 2026-11-22 (no MTP layer; mainline Inkling
    layout) are caught before launch, on the real files when they are present.
"""
import os
import shlex
import shutil
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import launcher  # noqa: E402

_ORIG_FAMILY_FOR = launcher.strata_family_for
SCRATCH = REPO / "scripts" / "_engine_hooks_tmp"
fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (" — " + str(detail) if detail else ""))
    if not cond:
        fails.append(name)


# ── 1. golden: the llama-server argv shape is unchanged ──────────────────────
params = ("-c 98304 -ngl 99 -b 2048 --kv-unified --cache-type-k q4_0 "
          "--flash-attn on --temp 1.0")
argv = launcher.default_engine_argv(r"C:\bin\llama-server.exe", r"G:\m\x.gguf",
                                    params, "127.0.0.1", "8080")
check("default argv keeps the llama-server shape",
      argv[:8] == [r"C:\bin\llama-server.exe", "-m", r"G:\m\x.gguf", "--host",
                   "127.0.0.1", "--port", "8080", "--alias"], argv[:8])
check("default argv keeps the alias value", argv[8] == "Local Model", argv[8:9])
check("default argv appends params verbatim",
      argv[9:] == shlex.split(params, posix=True), argv[9:])
check("default argv with empty params adds nothing",
      launcher.default_engine_argv("s", "m.gguf", "", "h", "1")[9:] == [])

# ── 2. registry wiring ───────────────────────────────────────────────────────
eng = launcher.ENGINES["strata"]
check("strata is registered with the three hooks",
      callable(eng.get("build_argv")) and callable(eng.get("env"))
      and callable(eng.get("prepare_argv")))
check("llama.cpp/beellama/ik_llama have no builder (fallback stays theirs)",
      all("build_argv" not in launcher.ENGINES[e]
          for e in ("llama.cpp", "beellama.cpp", "ik_llama.cpp")))
check("strata declares llama-only flags as incompatible",
      "-c" in eng["incompatible_params"] and "--n-cpu-moe" in eng["incompatible_params"])
check("strata's version entry is control/strata.py",
      eng.get("entry_rel") == "control/strata.py", eng.get("entry_rel"))

# ── 3. model selection: arch + quant, refusals say what to download ──────────
fam, quant = launcher._strata_pick("qwen35moe", "Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf")
check("arch+UD-Q6_K_XL maps to qwen36", (fam, quant) == ("qwen36", "UD-Q6_K_XL"), (fam, quant))
try:
    launcher._strata_pick("qwen35moe", "Qwen3.6-35B-A3B-Q6_K.gguf")
    check("plain K-quant is refused", False, "no exception")
except ValueError as e:
    check("plain K-quant is refused with the supported list",
          "UD-Q4_K_XL" in str(e) and "Q8_0" in str(e), str(e)[:80])
try:
    launcher._strata_pick("qwen35", "x.gguf")
    check("unknown arch is refused", False, "no exception")
except ValueError as e:
    check("unknown arch names what Strata supports",
          "qwen35moe" in str(e) and "qwen36" in str(e), str(e)[:80])
check("quant detection ignores case and path",
      launcher.strata_quant_of(Path(r"G:\m\qwen3.6-ud-q4_k_xl.gguf")) == "UD-Q4_K_XL")

# ── 4-8. everything that needs a scratch folder ─────────────────────────────
shutil.rmtree(SCRATCH, ignore_errors=True)
SCRATCH.mkdir(parents=True, exist_ok=True)
try:
    v = SCRATCH / "0.1.65"
    (v / "control").mkdir(parents=True)
    (v / "control" / "strata.py").write_text("", encoding="utf-8")

    # 4. env: inside the version folder, nothing in the profile
    env = launcher.strata_env(v, r"G:\m\x.gguf")
    skip = {"PYTHONPATH", "PYTHONUTF8", "STRATA_ALLOW_NO_ENGINE"}
    outside = [k for k, val in env.items()
               if k not in skip and not Path(val).resolve().is_relative_to(v.resolve())]
    check("every STRATA_*/APPDATA/TMP path is inside the engine folder", not outside, outside)
    check("no profile path in the env",
          not any("AppData\\Roaming\\Strata" in val or "AppData\\Local\\Strata" in val
                  for val in env.values()))
    check("PYTHONPATH carries shim + control",
          str(v / "shim") in env["PYTHONPATH"] and str(v / "control") in env["PYTHONPATH"])
    check("setup is told not to fetch an engine", env["STRATA_ALLOW_NO_ENGINE"] == "1")

    # 5. version dir resolution from whatever the UI points at
    check("version dir found from strata.py",
          launcher.strata_version_dir(v / "control" / "strata.py") == v.resolve())
    check("version dir found from the bundled python",
          launcher.strata_version_dir(v / "control" / "python" / "python.exe") == v.resolve())

    # 6. prepare argv (family stubbed: the arch read is covered in part 3/9)
    launcher.strata_family_for = lambda p: ("qwen36", "UD-Q6_K_XL")
    prep = launcher.strata_prepare_argv(v, r"G:\m\Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf",
                                        "--context 65536 --parallel 1")
    joined = " ".join(prep)
    check("prepare runs setup.py with --no-start", "--no-start" in prep)
    check("prepare passes the model family and quant",
          "--family qwen36" in joined and "--model UD-Q6_K_XL" in joined)
    check("prepare takes the context from params", "--context 65536" in joined)
    check("prepare points --gguf-dir at the model's folder", "--gguf-dir G:\\m" in joined)
    check("prepare keeps the pack inside the engine folder",
          f"--data-dir {v / 'state' / 'packs'}" in joined)
    check("qwen36 prepare passes --mtp on",
          "--mtp" in prep and prep[prep.index("--mtp") + 1] == "on")

    launcher.strata_family_for = lambda p: ("inkling-2-mini", "UD-Q4_K_XL")
    ink = launcher.strata_prepare_argv(v, r"G:\m\Inkling-2-Mini-UD-Q4_K_XL.gguf", "")
    check("inkling prepare passes no --mtp and no --drafter",
          "--mtp" not in ink and "--drafter" not in ink, ink[-6:])
    check("inkling prepare still asks for the right family/model",
          "inkling-2-mini" in ink and "UD-Q4_K_XL" in ink)
    launcher.strata_family_for = _ORIG_FAMILY_FOR

    # 7. serve argv: needs a prepared run config, then serves in the foreground
    try:
        launcher.strata_serve_argv(v, "m.gguf", "", "127.0.0.1", "8080")
        check("serve refuses an unprepared model", False, "no exception")
    except ValueError as e:
        check("serve refuses an unprepared model with a next step",
              "prepare" in str(e).lower(), str(e)[:70])

    install = v / "state" / "install"
    install.mkdir(parents=True)
    old = install / "strata-qwen36-ud-q4_k_xl.json"
    new = install / "strata-qwen36-ud-q6_k_xl.json"
    old.write_text("{}", encoding="utf-8")
    new.write_text("{}", encoding="utf-8")
    os.utime(old, (1_600_000_000, 1_600_000_000))
    os.utime(new, (1_700_000_000, 1_700_000_000))
    check("serve picks the newest run config",
          launcher.strata_config_path(v) == new, launcher.strata_config_path(v))

    serve = launcher.strata_serve_argv(v, "m.gguf", "--context 65536 --parallel 2",
                                       "127.0.0.1", "8888")
    sjoined = " ".join(serve)
    check("serve uses `strata.py serve` in the foreground", "strata.py serve" in sjoined)
    check("serve passes config/host/port",
          f"--config {new}" in sjoined and "--host 127.0.0.1" in sjoined
          and "--port 8888" in sjoined)
    check("serve forwards a serve-time flag with its value",
          "--parallel" in serve and serve[serve.index("--parallel") + 1] == "2", serve[-2:])
    check("serve does not forward prepare-only flags",
          "--context" not in serve and "65536" not in serve)

    # 8. version discovery: classic layouts unchanged, Strata via entry_rel
    for layout, rel in (("flat", "llama-server.exe"), ("nested", "bin/llama-server.exe")):
        d = SCRATCH / f"versions_{layout}" / "b1234"
        target = d / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")
        got = launcher.get_installed_versions(SCRATCH / f"versions_{layout}")
        check(f"llama layout ({layout}) still resolves llama-server.exe",
              got and got[0]["path"] == str(target), got)
    empty = SCRATCH / "versions_empty" / "b1"
    empty.mkdir(parents=True, exist_ok=True)
    check("a folder without an entry file yields path=None",
          launcher.get_installed_versions(SCRATCH / "versions_empty")[0]["path"] is None)

    sv = SCRATCH / "versions_strata" / "0.1.65"
    (sv / "control").mkdir(parents=True, exist_ok=True)
    (sv / "control" / "strata.py").write_text("", encoding="utf-8")
    got = launcher.get_installed_versions(SCRATCH / "versions_strata",
                                          entry_rel="control/strata.py")
    check("strata version resolves control/strata.py",
          got and got[0]["path"] == str(sv / "control" / "strata.py"), got)
    check("strata version dir is recovered from that entry",
          launcher.strata_version_dir(got[0]["path"]) == sv.resolve())
finally:
    shutil.rmtree(SCRATCH, ignore_errors=True)

# ── 9. preflight: the two real refusals of 2026-11-22, explained before launch ─
QWEN_PLAIN = (r"G:\Ai\lmstudio-community\Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf"
              r"\Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf")
INKLING_MAINLINE = (r"G:\Ai\Models\Inkling-2-Mini-Uncensored-Q4_0-Q8_0.gguf"
                    r"\Inkling-2-Mini-Uncensored-Q4_0-Q8_0.gguf")

if Path(QWEN_PLAIN).is_file():
    try:
        launcher.strata_preflight(QWEN_PLAIN)
        check("plain Qwen GGUF is refused before launch", False, "accepted")
    except ValueError as e:
        check("plain Qwen GGUF is refused with the MTP build named",
              "MTP" in str(e) and "32.61" in str(e), str(e)[:90])
    marks = launcher.gguf_header_markers(QWEN_PLAIN)
    check("header scan finds no nextn layer in the plain file",
          marks["nextn_predict_layers"] is False, marks)
else:
    print("SKIP plain Qwen file is not on disk")

if Path(INKLING_MAINLINE).is_file():
    try:
        launcher.strata_preflight(INKLING_MAINLINE)
        check("mainline Inkling GGUF is refused before launch", False, "accepted")
    except ValueError as e:
        # a mainline file also lacks the UD-* name, so the quant rule fires first -
        # both refusals are real and both name what to download
        check("mainline Inkling GGUF is refused with an actionable message",
              "UD-" in str(e) or "Inkling-2-Mini-GGUF" in str(e), str(e)[:90])
    marks = launcher.gguf_header_markers(INKLING_MAINLINE)
    check("header scan finds no loop_res_query in the mainline file",
          marks["loop_res_query"] is False, marks)
else:
    print("SKIP mainline Inkling file is not on disk")

try:
    launcher._strata_pick("inkling2_loop", "Inkling-2-Mini-UD-Q4_K_XL.gguf",
                          {"nextn_predict_layers": False, "loop_res_query": False})
    check("inkling layout gate fires on a UD-named mainline file", False, "accepted")
except ValueError as e:
    check("inkling layout gate names the fork layout (48 visits)",
          "48" in str(e) and "Inkling-2-Mini-GGUF" in str(e), str(e)[:90])

SCRATCH.mkdir(parents=True, exist_ok=True)
try:
    stub = SCRATCH / "Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf"
    stub.write_bytes(b"GGUF" + b"\0" * 16 + b"qwen35moe.nextn_predict_layers" + b"\0" * 8)
    check("a marker-carrying stub passes the layout gate",
          launcher._strata_pick("qwen35moe", stub.name,
                                launcher.gguf_header_markers(stub)) == ("qwen36", "UD-Q6_K_XL"))
finally:
    shutil.rmtree(SCRATCH, ignore_errors=True)

print("\n" + ("ALL OK" if not fails else f"FAILURES ({len(fails)}): {fails}"))
sys.exit(1 if fails else 0)

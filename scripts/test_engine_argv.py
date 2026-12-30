"""Golden test for the llama-server argv shape every engine uses.

The three engines (llama.cpp, beellama.cpp, ik_llama.cpp) all launch through
`default_engine_argv()`. This locks the exact shape so an engine-specific experiment
cannot silently change how the others start.

Run: python scripts/test_engine_argv.py
"""
import os
import json
import shlex
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import launcher  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (" — " + str(detail) if detail else ""))
    if not cond:
        fails.append(name)


params = ("-c 98304 -ngl 99 -b 2048 --kv-unified --cache-type-k q4_0 "
          "--flash-attn on --temp 1.0")
argv = launcher.default_engine_argv(r"C:\bin\llama-server.exe", r"G:\m\x.gguf",
                                    params, "127.0.0.1", "8080")

check("argv starts with the binary and -m",
      argv[:3] == [r"C:\bin\llama-server.exe", "-m", r"G:\m\x.gguf"], argv[:3])
check("host/port/alias keep their order and values",
      argv[3:9] == ["--host", "127.0.0.1", "--port", "8080", "--alias", "Local Model"],
      argv[3:9])
check("params are appended verbatim after the alias",
      argv[9:] == shlex.split(params, posix=True), argv[9:])
check("empty params add nothing",
      launcher.default_engine_argv("s", "m.gguf", "", "h", "1")[9:] == [])
# the builder must run params through resolve_param_paths (that is where relative
# jinja/template paths become absolute); assert it is called, not what it does
_called = {}
_real = launcher.resolve_param_paths
launcher.resolve_param_paths = lambda s: (_called.setdefault("s", s), _real(s))[1]
launcher.default_engine_argv("s", "m.gguf", "--temp 1.0", "h", "1")
launcher.resolve_param_paths = _real
check("params go through resolve_param_paths", _called.get("s") == "--temp 1.0", _called)

# registry: the llama.cpp family plus seppia (GGUF-native, its own argv shape) and the
# experimental ESE fork (llama-server.exe shape, manual installer)
check("the registered engines are llama.cpp, beellama.cpp, ik_llama.cpp, seppia and ese.cpp",
      sorted(launcher.ENGINES) == ["beellama.cpp", "ese.cpp", "ik_llama.cpp", "llama.cpp", "seppia"],
      sorted(launcher.ENGINES))
# build_argv is a supported hook (seppia needs `serve <model> --port N`); the Strata-era
# hooks (env / prepare_argv / entry_rel) are gone and must stay gone.
check("no engine carries the removed launch hooks",
      all(not ({"env", "prepare_argv", "entry_rel"} & set(v))
          for v in launcher.ENGINES.values()))
check("every build_argv hook is callable",
      all(callable(v["build_argv"]) for v in launcher.ENGINES.values() if "build_argv" in v))

# seppia's shape: serve <model> --port N, no -m/--host/--alias
_sp = launcher.seppia_argv("seppia.exe", "m.gguf", "--quant kv=seal2 --ctx 262144", "h", "8888")
check("seppia argv starts with serve and the model path",
      _sp[:3] == ["seppia.exe", "serve", "m.gguf"], _sp[:3])
check("seppia argv passes the port and the preset flags",
      _sp[3:] == ["--port", "8888", "--quant", "kv=seal2", "--ctx", "262144"], _sp[3:])
check("seppia argv has no llama-server-only flags",
      not ({"-m", "--host", "--alias"} & set(_sp)), _sp)
check("seppia ships a self-contained asset (no separate cudart)",
      launcher.ENGINES["seppia"].get("needs_cudart") is False)
check("seppia looks for its own executable name",
      launcher.ENGINES["seppia"].get("exe_name") == "seppia.exe")
check("seppia asset classifier accepts cu134 and cu128 only",
      launcher._classify_seppia_asset("seppia-windows-x86_64-cu134.zip") == ("bins", "cuda-13.4")
      and launcher._classify_seppia_asset("seppia-windows-x86_64-cu128.zip") == ("bins", "cuda-12.8")
      and launcher._classify_seppia_asset("seppia-windows-x86_64.zip") is None
      and launcher._classify_seppia_asset("seppia-linux-x86_64.tar.gz") is None)


# seppia implements only some architectures - it reads ANY GGUF but its kernels are per-arch
check("seppia declares the architectures it implements",
      launcher.ENGINES["seppia"].get("supported_arch") == ("qwen4exp", "inkling2_loop"),
      launcher.ENGINES["seppia"].get("supported_arch"))

# ESE (experimental): native llama-server.exe shape, manual installer, no auto-update.
_ese_eng = launcher.ENGINES["ese.cpp"]
check("ese.cpp is manual-install only with a hint and no fake classifier",
      _ese_eng.get("manual_install") is True and _ese_eng.get("classify") is None
      and bool(_ese_eng.get("install_hint")) and not _ese_eng.get("manual_build"),
      {k: _ese_eng.get(k) for k in ("manual_install", "classify", "manual_build")})
check("ese.cpp keeps the llama-server.exe default name",
      _ese_eng.get("exe_name", "llama-server.exe") == "llama-server.exe")
check("ese.cpp rejects flags its binary does not know (--no-webui and other engines' params)",
      {"--no-webui", "kvarn", "--spec-draft-n-max"} <= set(_ese_eng.get("incompatible_params", ())),
      _ese_eng.get("incompatible_params"))
check("ese.cpp default params contain no unsupported flag",
      not any(tok in _ese_eng["default_params"] for tok in _ese_eng["incompatible_params"]),
      _ese_eng["default_params"])
check("ese.cpp default params use long, gate-tested flags",
      all(f in _ese_eng["default_params"] for f in ("-c 65536", "-np 1", "-ngl 99", "-fa on", "-b 1024", "-ub 256",
                                                     "--cache-type-k q4_0", "--cache-type-v q4_0", "--jinja",
                                                     "--swa-compress", "-ot")),
      _ese_eng["default_params"])
_ese_v = launcher.default_engine_argv(r"C:\ese\v2.7.1-cuda\llama-server.exe", r"G:\m\x.gguf",
                                      "--temperature 1.0", "127.0.0.1", "8080")
check("ese.cpp uses the standard llama-server argv shape (no custom hook needed)",
      _ese_v == [r"C:\ese\v2.7.1-cuda\llama-server.exe", "-m", r"G:\m\x.gguf", "--host", "127.0.0.1",
                 "--port", "8080", "--alias", "Local Model", "--temperature", "1.0"], _ese_v)
check("ese.cpp presets carry the low reasoning-effort server default and no --no-webui",
      all("--chat-template-kwargs" in (p.get("params") or "") and "--no-webui" not in (p.get("params") or "")
          for n, p in json.loads((REPO / "launcher_presets.json").read_text(encoding="utf-8")).items()
          if "(ESE" in n),
      [n for n, p in json.loads((REPO / "launcher_presets.json").read_text(encoding="utf-8")).items() if "(ESE" in n])

# Preset -> engine binding: every preset names the engine it belongs to, and its params carry
# no flag that engine's incompatible_params rejects. This is the structural fix for the
# 2026-12-20 mismatch where an engine switch left a stale preset label with default params.
_all_presets = json.loads((REPO / "launcher_presets.json").read_text(encoding="utf-8"))
_untagged = [n for n, p in _all_presets.items() if p.get("engine") not in launcher.ENGINES]
check("every preset is tagged with a registered engine", not _untagged, _untagged)
_bad_flags = []
for _n, _p in _all_presets.items():
    _eng = launcher.ENGINES.get(_p.get("engine"), {})
    _toks = (_p.get("params") or "").split()
    for _bad in _eng.get("incompatible_params", ()) or ():
        if any(_bad in _tok for _tok in _toks):
            _bad_flags.append((_n, _bad))
check("no preset carries a flag its declared engine rejects", not _bad_flags, _bad_flags)
check("legacy Gemma4 no-mmap uses supported --load-mode none on beellama",
      "--no-mmap" not in _all_presets["Gemma4 no-mmap"]["params"]
      and "--load-mode none" in _all_presets["Gemma4 no-mmap"]["params"]
      and _all_presets["Gemma4 no-mmap"]["engine"] == "beellama.cpp",
      _all_presets["Gemma4 no-mmap"]["params"][:120])
_q4 = Path(r"G:\Ai\lmstudio-community\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-Q4_K_M.gguf")
_q35 = Path(r"G:\Ai\Models\qwen3.8-27b-IQ4_XS\qwen3.8-27b-IQ4_XS-pure.gguf")
if _q4.is_file() and _q35.is_file():
    check("seppia accepts qwen4exp", launcher.engine_arch_supported("seppia", str(_q4))[0] is True)
    check("seppia refuses qwen35 (measured: it exits at load)",
          launcher.engine_arch_supported("seppia", str(_q35))[0] is False)
    check("llama.cpp is not architecture-gated",
          launcher.engine_arch_supported("llama.cpp", str(_q35))[0] is True)


# the binary must belong to the selected engine (the stale-path bug that left nothing on 8888)
_root = Path(__file__).resolve().parent.parent
_sep = _root / "seppia" / "versions" / "v0.6.4" / "bin" / "seppia.exe"
_be = _root / "beellama.cpp" / "versions" / "v0.5.0-cuda-13.5" / "llama-server.exe"
check("a seppia binary belongs to the seppia engine",
      launcher.binary_belongs_to_engine(str(_sep), "seppia") is True)
check("a llama-server binary does not belong to the seppia engine",
      launcher.binary_belongs_to_engine(str(_be), "seppia") is False)
check("an empty binary path is not judged here",
      launcher.binary_belongs_to_engine("", "seppia") is True)

print("\n" + ("ALL OK" if not fails else f"FAILURES ({len(fails)}): {fails}"))
sys.exit(1 if fails else 0)

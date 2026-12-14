"""F3 tests: context flag rewriting, KV slope sources and the memory table.

Policy under test (AGENTS 'VRAM-edge law'): measured rows are real launches, estimates only
extrapolate from a real measurement, and nothing is labelled measured without a record.

Run: python scripts/test_context_picker.py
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


MODEL = r"G:\Ai\lmstudio-community\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-Q4_K_M.gguf"
META = {"blocks": 41, "heads_kv": 2, "k_len": 256, "v_len": 256}
SEPPIA_LOG = "qwen4: kv-grow VMM 16384/262144 tokens mapped (120/850 MiB)"


def record(model, engine, params, mb):
    return {launcher.vram_need_key(model, engine, params): {"mb": mb}}


def main() -> int:
    # ---- flags --------------------------------------------------------------------
    check("ctx from llama.cpp params", launcher.ctx_from_params("-c 131072 -ngl 999") == 131072)
    check("ctx from seppia params", launcher.ctx_from_params("--quant kv=seal2 --ctx 262144") == 262144)
    check("ctx absent", launcher.ctx_from_params("--quant kv=seal2") is None)
    check("record key understands --ctx (seppia)",
          launcher.vram_need_key("m.gguf", "seppia", "--ctx 8192") == "seppia|m.gguf|c8192",
          launcher.vram_need_key("m.gguf", "seppia", "--ctx 8192"))
    check("record key understands --ctx-size and =",
          launcher.vram_need_key("m.gguf", "llama.cpp", "--ctx-size=4096") == "llama.cpp|m.gguf|c4096")

    got = launcher.rewrite_ctx("-c 131072 -ngl 999 --n-cpu-moe 22", 65536, "llama.cpp")
    check("llama.cpp rewrite keeps flags", got == "-c 65536 -ngl 999 --n-cpu-moe 22", got)
    got = launcher.rewrite_ctx("--ctx 262144 --quant kv=seal2", 131072, "seppia")
    check("seppia rewrite keeps flags", got == "--ctx 131072 --quant kv=seal2", got)
    got = launcher.rewrite_ctx("--ctx 4096 --n-cpu-moe 22", 8192, "llama.cpp")
    check("foreign flag is normalised to the engine spelling", got == "-c 8192 --n-cpu-moe 22", got)
    got = launcher.rewrite_ctx("--quant kv=seal2", 65536, "seppia")
    check("missing flag is appended", got == "--quant kv=seal2 --ctx 65536", got)
    check("rewrite is idempotent",
          launcher.rewrite_ctx(launcher.rewrite_ctx("-c 1", 4096, "llama.cpp"), 4096, "llama.cpp")
          == "-c 4096")

    # ---- load markers: a seppia launch must record its measured VRAM ----------------
    marker = launcher.LLMLauncher._is_model_loaded_line
    check("llama.cpp 'model loaded' is a marker", marker("[info] model loaded in 24 s"))
    check("llama.cpp 'listening on http' is a marker", marker("main: listening on http://127.0.0.1:8888"))
    check("seppia listen banner is a marker",
          marker("     : = +###   listen     http://127.0.0.1:8888"))
    check("seppia ready-for-requests is a marker", marker("strata-poly: ready for requests (context 8192)"))
    check("a loading line is not a marker", not marker("loading tensors 12%"))

    # ---- KV slope sources ---------------------------------------------------------
    check("kv kind from -ctk", launcher.kv_kind("-ctk q8_0 -ctv q8_0", "llama.cpp") == "q8_0")
    check("kv kind from seppia kv=", launcher.kv_kind("--quant kv=seal2", "seppia") == "seal2")
    check("kv kind default f16", launcher.kv_kind("--n-cpu-moe 22", "llama.cpp") == "f16")

    per1k = launcher.kv_mib_per_1k(META, "q8_0")
    check("metadata KV upper bound (q8_0, 41x2x512)", per1k is not None and 43.0 < per1k < 44.2,
          f"{per1k:.2f} MiB/1k")
    check("metadata KV missing -> None", launcher.kv_mib_per_1k({"blocks": 41}, "q8_0") is None)

    slope = launcher.log_kv_mib_per_1k(SEPPIA_LOG)
    check("engine log KV slope (850 MiB at 262144)", slope is not None and 3.2 < slope < 3.45,
          f"{slope:.2f} MiB/1k")
    check("log without KV line -> None", launcher.log_kv_mib_per_1k("ready in 24 s") is None)

    # ---- table with two measured points -------------------------------------------
    recs = {}
    recs.update(record(MODEL, "llama.cpp", "-c 131072 --n-cpu-moe 22", 14197))
    recs.update(record(MODEL, "llama.cpp", "-c 262144 --n-cpu-moe 22", 20000))
    rows = launcher.context_options(MODEL, "llama.cpp", "-c 131072 --n-cpu-moe 22", 16063,
                                    records=recs, meta=META)
    by_ctx = {r["ctx"]: r for r in rows}
    check("table covers the five candidate contexts", len(rows) == 5 and set(by_ctx) == set(launcher.CTX_CHOICES))
    check("measured row stays exactly measured", by_ctx[131072]["need_mb"] == 14197
          and by_ctx[131072]["source"] == "measured")
    check("second measured row too", by_ctx[262144]["need_mb"] == 20000
          and by_ctx[262144]["source"] == "measured")
    check("unmeasured row is an estimate, not a measurement", by_ctx[65536]["source"] == "estimate")
    slope_fit = (20000 - 14197) / (262144 - 131072)
    expect = round(14197 + slope_fit * (65536 - 131072))
    check("estimate follows the fitted slope from real points", by_ctx[65536]["need_mb"] == expect,
          f"{by_ctx[65536]['need_mb']} vs {expect}")
    check("free is total minus need",
          by_ctx[131072]["free_mb"] == 16063 - 14197, by_ctx[131072]["free_mb"])
    check("verdict follows our margins",
          by_ctx[131072]["verdict"] == "fits" and by_ctx[262144]["verdict"] == "spill",
          f"{by_ctx[131072]['verdict']}/{by_ctx[262144]['verdict']}")

    # ---- one point + metadata ------------------------------------------------------
    recs1 = record(MODEL, "llama.cpp", "-c 131072 --n-cpu-moe 22", 14197)
    rows1 = launcher.context_options(MODEL, "llama.cpp", "-c 131072 --n-cpu-moe 22", 16063,
                                     records=recs1, meta=META)
    lower = next(r for r in rows1 if r["ctx"] == 65536)
    check("one point + metadata still estimates", lower["source"] == "estimate" and lower["need_mb"] < 14197,
          lower)
    check("estimate cannot go negative",
          all((r["need_mb"] or 0) >= 0 for r in rows1))

    # ---- log slope preferred over metadata ----------------------------------------
    rows_log = launcher.context_options(MODEL, "seppia", "--quant kv=seal2 --ctx 262144", 16063,
                                        records=record(MODEL, "seppia", "--quant kv=seal2 --ctx 262144", 14500),
                                        meta=META, log_text=SEPPIA_LOG)
    at64 = next(r for r in rows_log if r["ctx"] == 65536)
    expect_log = round(14500 + (850 * 1024 / 262144) / 1024 * (65536 - 262144))
    check("seppia log line drives the slope", at64["need_mb"] == expect_log,
          f"{at64['need_mb']} vs {expect_log}")

    # ---- nothing measured ----------------------------------------------------------
    rows0 = launcher.context_options(MODEL, "seppia", "--ctx 8192", 16063, records={}, meta={})
    check("no record and no metadata -> unknown everywhere",
          all(r["source"] == "unknown" and r["verdict"] == "unknown" for r in rows0))
    check("unknown rows carry no numbers",
          all(r["need_mb"] is None and r["free_mb"] is None for r in rows0))

    # ---- verdict margins -----------------------------------------------------------
    def verdict_for(free: int) -> str:
        recs = record(MODEL, "llama.cpp", "-c 65536", 16063 - free)
        return next(r for r in launcher.context_options(MODEL, "llama.cpp", "-c 65536", 16063,
                                                        records=recs))["verdict"]
    check("600 MB free fits", verdict_for(600) == "fits")
    check("599 MB free is tight", verdict_for(599) == "tight")
    check("200 MB free is tight", verdict_for(200) == "tight")
    check("199 MB free spills", verdict_for(199) == "spill")

    # --ctx-size is llama-server's long spelling and must behave exactly like -c
    check("ctx_from_params understands --ctx-size",
          launcher.ctx_from_params("--ctx-size 131072 --jinja") == 131072)
    got = launcher.rewrite_ctx("--ctx-size 131072 --jinja", 65536, "llama.cpp")
    check("rewrite_ctx replaces --ctx-size instead of appending a second flag",
          got == "-c 65536 --jinja", got)
    check("record key understands --ctx-size",
          launcher.vram_need_key("m.gguf", "llama.cpp", "--ctx-size 4096")
          == "llama.cpp|m.gguf|c4096")

    print("\n" + ("ALL OK" if not fails else f"FAILURES ({len(fails)}): {fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

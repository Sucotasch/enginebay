"""F4 tests: tensor sizes, the layout parser, and the fit plan's arithmetic.

The plan must be explainable and conservative: KV is backed out of a real measurement when one
exists, the expert split follows the VRAM-edge law (>= 600 MB free), and a proposal that differs
from the measured config is labelled UNMEASURED.

Run: python scripts/test_fit_plan.py
"""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import engine_diag  # noqa: E402
import launcher  # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, detail="") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""))
    if not ok:
        fails.append(name)


def s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def build_gguf(path: Path) -> None:
    """Minimal v3 GGUF: one KV pair and three tensor infos, no tensor data needed."""
    tensors = [
        # name, dims, ggml type
        ("blk.0.ffn_exps.weight", [256], 12),      # Q4_K -> 144 bytes, expert
        ("blk.0.attn_norm.weight", [10], 0),       # F32  -> 40 bytes, non-expert
        ("per_layer_token_embd.weight", [1000], 0),  # F32 -> 4000 bytes, non-expert, PLE
    ]
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", len(tensors))
    out += struct.pack("<Q", 1)                     # one KV pair
    out += s("general.architecture") + struct.pack("<I", 8) + s("qwen4exp")
    for name, dims, tid in tensors:
        out += s(name)
        out += struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<I", tid)
        out += struct.pack("<Q", 0)                 # offset
    path.write_bytes(bytes(out))


def main() -> int:
    tmp = REPO / "_test_fit_tmp"
    tmp.mkdir(exist_ok=True)
    try:
        # ---- ggml type sizes ------------------------------------------------------
        check("F32 100 elements = 400 B", engine_diag.ggml_type_bytes(0, 100) == 400)
        check("Q4_K 256 elements = 144 B", engine_diag.ggml_type_bytes(12, 256) == 144)
        check("Q8_0 64 elements = 68 B", engine_diag.ggml_type_bytes(8, 64) == 68)
        check("Q4_K 257 elements rounds up to 288 B", engine_diag.ggml_type_bytes(12, 257) == 288)
        check("unknown type (ik trellis 144) is None", engine_diag.ggml_type_bytes(144, 256) is None)

        # ---- layout -----------------------------------------------------------------
        g = tmp / "synthetic.gguf"
        build_gguf(g)
        lay = engine_diag.gguf_layout(g)
        check("layout parses the synthetic file", lay.get("ok") is True, lay.get("unknown_types"))
        check("expert bytes counted", abs(lay["expert_mb"] - 144 / 2**20) < 1e-6, lay.get("expert_mb"))
        check("non-expert bytes counted", abs(lay["nonexpert_mb"] - (40 + 4000) / 2**20) < 1e-6)
        check("PLE tensor identified", abs(lay["ple_mb"] - 4000 / 2**20) < 1e-6, lay.get("ple_mb"))
        check("block index parsed", lay.get("blocks") == 1 and 0 in lay.get("per_block_mb", {}))
        check("expert per block", abs(lay["expert_per_block_mb"][0] - 144 / 2**20) < 1e-6)
        check("tensor names are exposed for layout gates",
              lay.get("names") == ["blk.0.ffn_exps.weight", "blk.0.attn_norm.weight",
                                    "per_layer_token_embd.weight"], lay.get("names"))

        # ---- fit plan with a measured anchor -----------------------------------------
        still = tmp / "still.txt"
        still.write_text("not a gguf", encoding="utf-8")
        check("non-GGUF layout is rejected quietly", engine_diag.gguf_layout(still).get("ok") is False)

        layout = {
            "ok": True, "nonexpert_mb": 13500.0, "ple_mb": 12000.0,
            "expert_per_block_mb": {i: 500.0 for i in range(40)},
        }
        meta = {"arch": "qwen4exp", "blocks": 41, "heads_kv": 2, "k_len": 256, "v_len": 256}
        params = ("-c 131072 -np 1 -ngl 999 -b 2048 -ub 1024 --n-cpu-moe 22 "
                  "-ot per_layer_token_embd=CPU --load-mode none")
        model = str(tmp / "Qwen4-test.gguf")
        recs = {launcher.vram_need_key(model, "llama.cpp",
                                       launcher.rewrite_ctx(params, 131072, "llama.cpp")):
                {"mb": 14000}}
        plan = launcher.fit_plan(model, "llama.cpp", params, 131072, 16063,
                                 records=recs, meta=meta, layout=layout)
        backed = 14000 - (1500 - 0) - (40 - 22) * 500 - launcher.FIT_BUFFER_MB
        check("KV backed out of the measurement", plan.get("kv_mb") == round(backed),
              f"{plan.get('kv_mb')} vs {round(backed)}")
        check("PLE excluded from resident non-experts", plan.get("nonexpert_mb") == 1500)
        expect_gpu = int((16063 - launcher.FIT_RESERVE_MB - plan["kv_mb"]
                          - launcher.FIT_BUFFER_MB - 1500) // 500)
        check("edge law picks the largest GPU share above 600 MB",
              plan["ncmoe"] == 40 - expect_gpu, f"{plan['ncmoe']} vs {40 - expect_gpu}")
        check("predicted free respects the reserve",
              plan["predicted_free_mb"] >= launcher.FIT_RESERVE_MB, plan["predicted_free_mb"])
        check("params get the new ncmoe", "--n-cpu-moe " + str(plan["ncmoe"]) in plan["params"],
              plan["params"][:90])
        check("params keep the context", "-c 131072" in plan["params"])
        check("params get qwen4exp batch options", "-b 2048" in plan["params"] and "-ub 1024" in plan["params"])
        check("params keep unrelated flags", "--load-mode none" in plan["params"]
              and "-ot per_layer_token_embd=CPU" in plan["params"])
        check("unmeasured proposal is labelled",
              any("UNMEASURED" in n for n in plan["notes"]), plan["notes"][-1:])

        # same config as measured -> no warning and no change to ncmoe
        params20 = params.replace("--n-cpu-moe 22", "--n-cpu-moe 20")
        recs20 = {launcher.vram_need_key(model, "llama.cpp",
                                         launcher.rewrite_ctx(params20, 131072, "llama.cpp")):
                  {"mb": 15000}}
        same = launcher.fit_plan(model, "llama.cpp",
                                 launcher.rewrite_ctx(params20, 131072, "llama.cpp"), 131072, 16063,
                                 records=recs20, meta=meta, layout=layout)
        check("proposal matching the measured config carries no warning",
              not any("UNMEASURED" in n for n in same["notes"]))

        # ---- engine boundaries --------------------------------------------------------
        sep = launcher.fit_plan(model, "seppia", "--quant kv=seal2 --ctx 262144", 262144, 16063,
                                records={}, meta=meta, layout=layout)
        check("seppia plan is not applicable (engine places experts itself)", sep["applies"] is False)
        check("seppia plan keeps its params", sep["params"] == "--quant kv=seal2 --ctx 262144")

        dense = launcher.fit_plan(model, "llama.cpp", "-c 65536", 65536, 16063, records={},
                                  meta={"arch": "qwen35"}, layout={"ok": True, "nonexpert_mb": 3000.0,
                                                                   "expert_per_block_mb": {}})
        check("dense model plans no --n-cpu-moe", dense["ncmoe"] is None
              and any("dense" in n for n in dense["notes"]), dense["notes"])

        bad = launcher.fit_plan(model, "llama.cpp", "-c 65536", 65536, 16063, records={},
                                meta={}, layout={"ok": False})
        check("unreadable layout is reported, not guessed",
              bad["ncmoe"] is None and any("unreadable" in n for n in bad["notes"]))
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)

        # no measured point, no log line, no KV shape: refusing beats assuming zero
        blind_layout = {"ok": True, "nonexpert_mb": 1500.0, "ple_mb": 0.0,
                        "expert_per_block_mb": {i: 500.0 for i in range(40)}}
        blind = launcher.fit_plan(model, "llama.cpp", "-c 131072 --n-cpu-moe 22",
                                  131072, 16063, records={}, meta={}, layout=blind_layout)
        check("no KV evidence: no layer count is invented",
              blind["ncmoe"] is None and blind["params"] == "", (blind["ncmoe"], blind["params"]))
        check("no KV evidence: the reason is stated", any("KV" in n for n in blind["notes"]),
              blind["notes"][:2])

        # a measured launch alone is enough evidence (back-out), so it must still plan
        measured_only = {"llama.cpp|m.gguf|c131072": {"mb": 14000}}
        backed = launcher.fit_plan("m.gguf", "llama.cpp", "-c 131072 --n-cpu-moe 22",
                                   131072, 16063, records=measured_only, meta={},
                                   layout={"ok": True, "nonexpert_mb": 1500.0, "ple_mb": 0.0,
                                           "expert_per_block_mb": {i: 500.0 for i in range(40)}})
        check("a measured launch is enough to back KV out", backed["ncmoe"] is not None
              and backed["params"], backed["notes"][:2])

    print("\n" + ("ALL OK" if not fails else f"FAILURES ({len(fails)}): {fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

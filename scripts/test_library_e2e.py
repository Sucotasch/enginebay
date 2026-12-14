"""E2E: ModelLibraryDialog against a temp library root (offscreen Qt).

Does NOT touch the real launcher_config.json: the dialog gets a throwaway
cfg dict, a temp root with real GGUFs (copied headers-only via 8 KB prefix
of two small zoo files), and every assertion runs on the dialog's behavior:
scan, cache write, fit dots, search filter, pick → selected_path.

Run: $env:QT_QPA_PLATFORM="offscreen"; .venv\\Scripts\\python.exe scripts/test_library_e2e.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from PyQt6.QtWidgets import QApplication  # noqa: E402

import launcher  # noqa: E402  (needs scripts/ on sys.path for engine_diag)

# Real small GGUFs from the zoo: headers are at the file start, so an 8 KB
# prefix is a valid GGUF for the parser (magic + a few KVs) and copies fast.
ZOO = [
    Path(r"G:\Ai\Models\mmproj\mmproj-google_gemma-3-12b-it-bf16.gguf"),
    # the old Qwen3.6-35B-A3B-GGUF folder was deleted on 2026-11-22 (the UD-Q6_K_XL
    # file replaced it), so the fixture list must not depend on one specific zoo entry
    Path(r"G:\Ai\lmstudio-community\Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf"
         r"\Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf"),
]
PREFIX_BYTES = 8 * 1024


def main() -> int:
    # Sandbox note: only pre-created dirs are writable here, so the temp
    # ROOT is a fixed dir under scripts/ (wiped at start and end).
    root = HERE / "_libtest_tmp"
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(HERE / "_libtest_hf", ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    try:
        copied = []
        for src in ZOO:
            if not src.exists():
                print(f"SKIP: {src} not present")
                continue
            dst = root / src.name
            with open(src, "rb") as f, open(dst, "wb") as o:
                o.write(f.read(PREFIX_BYTES))
            copied.append(dst)
        assert copied, "no zoo GGUFs available on this machine"
        # A decoy: plain text with .gguf extension must be filtered by parsing
        (root / "decoy.gguf").write_bytes(b"not a gguf at all" * 64)

        app = QApplication([])

        # ISOLATION: the dialog's _rescan persists via save_config(self.cfg)
        # → without this, the e2e test overwrites the REAL launcher_config.json
        # with the temp-root library (this is how test cache contaminated the
        # user's config once). Point CONFIG_FILE at a scratch file instead.
        real_config_file = launcher.CONFIG_FILE
        real_hf_roots = launcher.engine_core.hf_cache_roots
        launcher.engine_core.hf_cache_roots = lambda env=None: []
        scratch_cfg = HERE / "_libtest_tmp_config.json"
        launcher.CONFIG_FILE = scratch_cfg
        try:
            cfg = {"model_root": str(root), "library": {}}
            records = {"beellama.cpp|qwen3.8-27b-IQ4_XS-pure.gguf|c98304": {"mb": 15420}}

            dlg = launcher.ModelLibraryDialog(cfg, records)

            # 1) scan happened on first open (empty cache → _ensure_scan).
            # All *.gguf files under root are cached; the decoy (not a real
            # GGUF) is cached with meta: None and shows as "(unindexed)"-style.
            lib = cfg.get("library", {})
            assert lib, "library cache was not written on first open"
            assert len(lib) == len(copied) + 1, f"expected {len(copied) + 1} cached, got {len(lib)}"
            decoy_key = str(root / "decoy.gguf")
            assert decoy_key in lib, "decoy missing from cache"
            assert lib[decoy_key].get("meta") is None, "decoy parsed as GGUF?!"
            for c in copied:
                k = str(c)
                assert k in lib and lib[k].get("meta"), f"real GGUF not indexed: {k}"
            names = {os.path.basename(p) for p in lib}
            print("cached:", sorted(names))

            # 2) list filled, entries visible
            assert dlg.list_w.count() >= 1, "list is empty"
            row_texts = [dlg.list_w.item(i).text() for i in range(dlg.list_w.count())]
            for t in row_texts:
                print("row:", t.encode("ascii", "backslashreplace").decode())

            # 3) projector tag applied to mmproj files
            tagged = [t for t in row_texts if "[projector]" in t]
            assert tagged, "no [projector] tag on mmproj rows"

            # 4) fit dot present on every row (MoE files carry the black [MoE offload] marker)
            for t in row_texts:
                assert any(d in t for d in ("\U0001F7E2", "\U0001F7E1", "\U0001F534", "\u26AA", "\u26AB")), t

            # 5) search filter narrows (token taken from the fixtures, not hardcoded:
            # the zoo changes as models come and go)
            names = " ".join(c.name.lower() for c in copied)
            token = "qwen" if "qwen" in names else "gemma" if "gemma" in names \
                else copied[0].stem.split("-")[0].lower()
            dlg.search_ed.setText(token)
            rows_qwen = dlg.list_w.count()
            dlg.search_ed.setText("")
            assert rows_qwen >= 1 and rows_qwen <= len(dlg._entries), "filter broken"

            # 5b) the filter must not desync row -> model (Audit.md F-01). The
            # old _pick() indexed the UNFILTERED list with the FILTERED row.
            dlg.search_ed.setText(token)
            n_filtered = dlg.list_w.count()
            dlg.list_w.setCurrentRow(min(3, n_filtered - 1))
            shown = dlg.list_w.currentItem().text()
            dlg.selected_path = None
            dlg._pick()
            assert dlg.selected_path, "nothing selected while filtered"
            assert os.path.basename(dlg.selected_path) in shown, (
                f"picked {dlg.selected_path} but the row shows {shown}")
            dlg.selected_path = None
            dlg.search_ed.setText("")

            # 5c) a warm cache must not re-scan (Audit.md F-05). The separator
            # mismatch made every open re-walk the tree and re-read all headers.
            def open_and_count(root_cfg):
                counts = {"scan": 0, "meta": 0}
                _scan, _meta = launcher.engine_core.scan_library, launcher.diag.gguf_metadata
                launcher.engine_core.scan_library = lambda r: (
                    counts.__setitem__("scan", counts["scan"] + 1), _scan(r))[1]
                launcher.diag.gguf_metadata = lambda p: (
                    counts.__setitem__("meta", counts["meta"] + 1), _meta(p))[1]
                try:
                    launcher.ModelLibraryDialog(root_cfg, records)
                finally:
                    launcher.engine_core.scan_library, launcher.diag.gguf_metadata = _scan, _meta
                return counts

            warm = open_and_count(cfg)
            assert warm["meta"] == 0, f"warm cache still re-read {warm['meta']} headers"
            assert warm["scan"] == 1, f"expected one tree walk, got {warm['scan']}"
            # same cache, root spelled with the other separator: the raw
            # startswith() check used to fail here and rescan everything.
            fwd = {"model_root": str(root).replace("\\", "/"), "library": cfg["library"]}
            warm_fwd = open_and_count(fwd)
            assert warm_fwd["meta"] == 0, (
                f"forward-slash root re-read {warm_fwd['meta']} headers (separator bug)")

            # 6) pick → selected_path
            dlg.list_w.setCurrentRow(0)
            dlg._pick()
            assert dlg.selected_path, "nothing selected"
            assert Path(dlg.selected_path).exists(), "selected file vanished"
            print("selected:", dlg.selected_path)

            # 7) cache persistence contract: cfg["library"] paths exist on disk
            for p in lib:
                assert Path(p).exists(), f"cached path missing: {p}"

            # 8) HF cache entries are listed in place and survive Rescan
            hub = HERE / "_libtest_hf" / "models--org--repo" / "snapshots" / "s"
            shutil.rmtree(HERE / "_libtest_hf", ignore_errors=True)
            hub.mkdir(parents=True)
            (hub / "hf.gguf").write_bytes(b"GGUF" + b"h" * 32)
            launcher.engine_core.hf_cache_roots = lambda env=None: [HERE / "_libtest_hf"]
            cfg2 = {"model_root": str(root), "library": {}}
            dlg2 = launcher.ModelLibraryDialog(cfg2, records)
            labels = [dlg2.list_w.item(i).text() for i in range(dlg2.list_w.count())]
            assert any("[HF]" in s for s in labels), labels
            dlg2._rescan()
            labels = [dlg2.list_w.item(i).text() for i in range(dlg2.list_w.count())]
            assert any("[HF]" in s for s in labels), f"HF entry lost after Rescan: {labels}"
            dlg2.close()
            launcher.engine_core.hf_cache_roots = lambda env=None: []

            print("ALL OK")
            return 0
        finally:
            launcher.engine_core.hf_cache_roots = real_hf_roots
            launcher.CONFIG_FILE = real_config_file
            scratch_cfg.unlink(missing_ok=True)
    finally:
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(HERE / "_libtest_hf", ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())

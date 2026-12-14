"""F10 tests: the HF hub cache as a read-only model source.

Contract: only `snapshots/**/*.gguf` are listed, with the repo parsed from `models--org--repo`;
`blobs/` and `datasets--*` are ignored; roots honour HF_HUB_CACHE and HF_HOME with deduplication;
merging with the model root never duplicates a path; the file is used in place (a plain GGUF).

Run: python scripts/test_hf_cache.py
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import doctor  # noqa: E402
import launcher  # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, detail="") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""))
    if not ok:
        fails.append(name)


def make_hub(root: Path) -> None:
    snap = root / "models--org--repo" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "model-Q4_K_M.gguf").write_bytes(b"GGUF" + b"x" * 1000)
    (snap / "mmproj-F16.gguf").write_bytes(b"GGUF" + b"y" * 100)
    blobs = root / "models--org--repo" / "blobs"
    blobs.mkdir()
    (blobs / "deadbeef.gguf").write_bytes(b"GGUF" + b"z" * 500)   # must be ignored
    ds = root / "datasets--someone--data" / "snapshots" / "s1"
    ds.mkdir(parents=True)
    (ds / "data.gguf").write_bytes(b"GGUF")                        # datasets are not models
    (root / "models--org--repo" / "refs").mkdir()


def main() -> int:
    tmp = REPO / "_test_hf_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        hub_a = tmp / "hub_a"
        hub_b = tmp / "hub_b"
        make_hub(hub_a)
        (hub_b / "models--other--model2" / "snapshots" / "s2").mkdir(parents=True)
        (hub_b / "models--other--model2" / "snapshots" / "s2" / "m2.gguf").write_bytes(b"GGUF")

        # ---- roots ------------------------------------------------------------------
        roots = launcher.hf_cache_roots({"HF_HUB_CACHE": str(hub_a), "HF_HOME": str(hub_a)})
        check("HF_HUB_CACHE comes first and is not duplicated",
              roots and roots[0] == hub_a and len(roots) == len(set(roots)), roots)
        check("the default cache stays discoverable last (additive listing)",
              roots[-1] == Path.home() / ".cache" / "huggingface" / "hub" or
              not (Path.home() / ".cache" / "huggingface" / "hub").is_dir(), roots)
        (tmp / "hub").mkdir(exist_ok=True)
        roots = launcher.hf_cache_roots({"HF_HOME": str(tmp)})
        check("HF_HOME resolves to <home>/hub first", roots and roots[0] == tmp / "hub", roots)
        check("a nonexistent override is ignored",
              all(p.is_dir() for p in launcher.hf_cache_roots({"HF_HUB_CACHE": str(tmp / "nope")})))
        check("empty env still yields existing roots only",
              all(p.is_dir() for p in launcher.hf_cache_roots({})))

        # ---- scan -------------------------------------------------------------------
        entries = launcher.scan_hf_cache([hub_a, hub_b])
        names = sorted(Path(e["path"]).name for e in entries)
        check("snapshot GGUFs from both roots are found",
              names == ["m2.gguf", "mmproj-F16.gguf", "model-Q4_K_M.gguf"], names)
        check("blobs are not walked", all("blobs" not in e["path"] for e in entries))
        check("datasets are not models", all("datasets--" not in e["path"] for e in entries))
        check("repo is parsed from the directory",
              any(e["repo"] == "org/repo" for e in entries)
              and any(e["repo"] == "other/model2" for e in entries))
        check("entries carry source=hf and a size", all(
            e["source"] == "hf" and e["size"] > 0 for e in entries))
        check("max_files is respected", len(launcher.scan_hf_cache([hub_a, hub_b], max_files=1)) == 1)
        check("no roots -> nothing", launcher.scan_hf_cache([tmp / "missing"]) == [])

        # ---- merge with the model root ---------------------------------------------
        root = tmp / "models"
        root.mkdir()
        (root / "local.gguf").write_bytes(b"GGUF" + b"L" * 100)
        only_root = launcher.library_entries(root, include_hf=False)
        check("include_hf=False lists only the root", [Path(e["path"]).name for e in only_root] == ["local.gguf"])
        merged = launcher.library_entries(root, include_hf=True, hf_roots=[hub_a])
        check("merged lists root + HF", len(merged) == 3, [Path(e["path"]).name for e in merged])
        check("HF entries keep their source", all(
            e["source"] == "hf" for e in merged if "model-Q4_K_M" in e["path"] or "mmproj" in e["path"]))

        # same file visible through both paths must not duplicate
        dup_root = tmp / "dup_root"
        dup_root.mkdir()
        shutil.copytree(hub_a / "models--org--repo", dup_root / "models--org--repo")
        merged2 = launcher.library_entries(dup_root, include_hf=True, hf_roots=[dup_root])
        paths = [launcher._norm_path(e["path"]) for e in merged2]
        check("a path under both sources appears once", len(paths) == len(set(paths)), paths)

        # ---- doctor -----------------------------------------------------------------
        st = {c.name: c.status for c in doctor.check_hf_cache([hub_a])}
        check("doctor reports the cache as OK", st.get("hf.cache") == doctor.OK, st)
        st = {c.name: c.status for c in doctor.check_hf_cache([tmp / "missing"])}
        check("doctor skips when there is no cache", st.get("hf.cache") == doctor.SKIP, st)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + ("ALL OK" if not fails else f"FAILURES ({len(fails)}): {fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

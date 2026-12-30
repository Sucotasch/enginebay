"""Guard: no test script may modify the live configuration files.

Audit.md N-03 / F-12. Running the documented gate used to repoint the user's real
`~/.hermes/config.yaml` (preset apply -> port field -> port hook -> rewrite) and to
rewrite the real `launcher_config.json`. This test snapshots the four live files,
runs every standalone test script as a subprocess, and asserts that not one byte
changed.

It is the only check that fails when a *future* test reintroduces an unattended
write, so the assertions must not be weakened to "the tests passed" — a failing
test and a live write are reported separately and both fail this script.

Caveat: the comparison is a before/after snapshot, so a concurrently running tool
that legitimately edits one of these files will show up as a failure.

Run: QT_QPA_PLATFORM=offscreen python scripts/test_no_live_writes.py
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent

# Live, machine-local state that no test may touch.
LIVE_FILES = [
    REPO / "launcher_config.json",
    REPO / "vram_records.json",
    Path.home() / ".hermes" / "config.yaml",
    Path.home() / ".dsh" / "settings.yaml",
]
# The launcher writes the DSH provider into the profile patch on this install, not into
# settings.yaml (measured 2026-12-14). Watch whichever file actually exists, or the guard
# would miss the file a future test could corrupt.
try:
    sys.path.insert(0, str(REPO))
    import launcher as _launcher  # noqa: E402

    _dsh = _launcher.find_dsh_settings()
    if _dsh is not None and _dsh not in LIVE_FILES:
        LIVE_FILES.append(_dsh)
except Exception:  # noqa: BLE001 - the guard must not fail because launcher cannot import
    pass

# Every standalone test that must be write-free. test_vram_e2e.py is excluded on
# purpose: it needs the GPU and the real model, and it touches live configs by
# design until F-12 lands.
TESTS = [
    "test_preset_desc.py",
    "test_library_e2e.py",
    "test_lib_fit_dots.py",
    "test_config_persistence.py",
    "test_gguf_meta.py",
    "test_gguf_moe.py",
    "test_launcher_smoke.py",
    "test_pure_helpers.py",
      "test_engine_diag.py",
      "test_health_timer.py",
      "test_decensor.py",
      "test_job_tree.py",
    "test_release_tools.py",
    "test_smoke_exit.py",
    "test_layout_gate.py",
]
# These two read the real library cache and need a real first run (AGENTS.md).
NEEDS_REAL_LIBRARY = {"test_lib_fit_dots.py", "test_launcher_smoke.py"}
NEEDS_YAML = {"test_pure_helpers.py", "test_release_tools.py"}
try:
    import yaml as _yaml  # noqa: E402,F401
    HAVE_YAML = True
except Exception:  # noqa: BLE001
    HAVE_YAML = False


def snap() -> dict[str, tuple[int, str]]:
    out: dict[str, tuple[int, str]] = {}
    for p in LIVE_FILES:
        if p.exists():
            b = p.read_bytes()
            out[str(p)] = (len(b), hashlib.sha256(b).hexdigest()[:16])
        else:
            out[str(p)] = (0, "<absent>")
    return out


def real_model_root() -> str | None:
    cfg_file = REPO / "launcher_config.json"
    if not cfg_file.exists():
        return None
    try:
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    except Exception:
        return None
    root = cfg.get("model_root")
    return root if root and Path(root).is_dir() else None


def main() -> int:
    failures: list[str] = []
    skipped: list[str] = []

    have_root = real_model_root()
    before = snap()
    watched = sum(1 for _size, sig in before.values() if sig != "<absent>")
    print(f"watching {watched} of {len(LIVE_FILES)} live files "
          f"({len(LIVE_FILES) - watched} absent / never created on this box)")

    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    for name in TESTS:
        script = HERE / name
        if not script.exists():
            failures.append(f"{name}: script missing")
            continue
        if name in NEEDS_YAML and not HAVE_YAML:
            skipped.append(f"{name} (PyYAML missing in this interpreter)")
            print(f"  {name}: SKIP - needs PyYAML (run with the system Python for full coverage)")
            continue
        if name in NEEDS_REAL_LIBRARY and not have_root:
            skipped.append(f"{name} (model_root unset or missing on disk)")
            print(f"  {name}: SKIP — needs a real library root")
            continue
        r = subprocess.run([sys.executable, str(script)], capture_output=True,
                           text=True, env=env, cwd=str(REPO))
        tail = (r.stdout.strip().splitlines() or [""])[-1]
        print(f"  {name}: exit={r.returncode} | {tail[:70]}")
        if r.returncode != 0:
            failures.append(f"{name} exited {r.returncode}")
            err = r.stderr.strip()
            if err:
                print("      " + err.replace("\n", "\n      ")[:700])

    after = snap()
    for path, sig in before.items():
        if after[path] != sig:
            failures.append(f"LIVE WRITE to {path}: {sig} -> {after[path]}")

    print()
    if skipped:
        print("skipped: " + "; ".join(skipped))
    if failures:
        print("FAIL:")
        for f in failures:
            print("  -", f)
        return 1
    print(f"OK: {len(TESTS) - len(skipped)} test scripts ran, "
          f"0 of {watched} watched live files changed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

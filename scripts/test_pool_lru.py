"""F5 tests: pool registry pruning, LRU eviction planning, and safe PID termination.

Policy: free until `free + freed >= need + 1024 MB`, oldest first; never stop anything whose image
is not one of our engine binaries.

Run: python scripts/test_pool_lru.py
"""
from __future__ import annotations

import json
import os
import shutil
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


def entry(pid: int, started: str, need_mb: int, model="m.gguf") -> dict:
    return {"pid": pid, "started": started, "need_mb": need_mb, "model": model,
            "engine": "llama.cpp", "host": "127.0.0.1", "port": "8080"}


def main() -> int:
    tmp = REPO / "_test_pool_tmp"
    tmp.mkdir(exist_ok=True)
    pool_path = tmp / "launcher_pool.json"
    try:
        # ---- plan_evictions ---------------------------------------------------------
        srv = [entry(101, "2026-12-14 10:00:00", 8000),
               entry(102, "2026-12-14 11:00:00", 6000),
               entry(103, "2026-12-14 12:00:00", 4000)]
        check("no eviction when VRAM already suffices",
              launcher.plan_evictions(4000, 9000, srv) == [])
        got_margin = launcher.plan_evictions(8000, 8000, srv)
        check("margin is part of the target (need 8000 + 1024 > 8000 free)",
              [s["pid"] for s in got_margin] == [101], [s["pid"] for s in got_margin])

        got = launcher.plan_evictions(8000, 3000, srv)
        check("oldest first", [s["pid"] for s in got] == [101], [s["pid"] for s in got])
        check("stops only as many as needed", [s["pid"] for s in got] == [101])

        got = launcher.plan_evictions(12000, 2000, srv)
        check("keeps evicting until the target is reachable",
              [s["pid"] for s in got] == [101, 102], [s["pid"] for s in got])

        got = launcher.plan_evictions(99000, 0, srv)
        check("impossible target returns every candidate (caller must say so)",
              len(got) == 3, len(got))
        check("no candidates, no evictions", launcher.plan_evictions(9000, 0, []) == [])

        # ---- registry ---------------------------------------------------------------
        alive = {1, 2}
        pool = {"servers": {"1": entry(1, "2026-12-14 10:00:00", 100),
                            "2": entry(2, "2026-12-14 11:00:00", 200),
                            "3": entry(3, "2026-12-14 12:00:00", 300)}}
        pruned = launcher.prune_pool(pool, alive=lambda p: p in alive)
        check("prune drops dead pids only", sorted(pruned["servers"]) == ["1", "2"], pruned["servers"])
        check("prune keeps entries intact", pruned["servers"]["2"]["model"] == "m.gguf")

        launcher.save_pool({"servers": {}}, pool_path)
        launcher.pool_register(entry(555, "2026-12-14 13:00:00", 1234), path=pool_path)
        data = json.loads(pool_path.read_text(encoding="utf-8"))
        check("register writes the entry",
              "555" in data["servers"] and data["servers"]["555"]["need_mb"] == 1234)
        launcher.pool_unregister(555, path=pool_path)
        data = json.loads(pool_path.read_text(encoding="utf-8"))
        check("unregister removes it", "555" not in data["servers"], data["servers"].keys())

        # ---- safe termination -------------------------------------------------------
        kills = []
        ok, detail = launcher.terminate_engine_pid(
            777, {"llama-server.exe"}, name_lookup=lambda p: "chrome.exe",
            kill=lambda p: kills.append(p))
        check("refuses a foreign process", ok is False and "chrome" in detail and not kills, detail)

        ok, detail = launcher.terminate_engine_pid(
            777, {"llama-server.exe"}, name_lookup=lambda p: "LLAMA-SERVER.EXE",
            kill=lambda p: kills.append(p))
        check("matches the image name case-insensitively", ok is True and kills == [777], detail)

        ok, detail = launcher.terminate_engine_pid(
            777, {"seppia.exe"}, name_lookup=lambda p: "", kill=lambda p: kills.append(p))
        check("refuses when the image cannot be read", ok is False and "cannot read" in detail)

        check("1 GiB margin constant", launcher.POOL_EVICT_MARGIN_MB == 1024)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + ("ALL OK" if not fails else f"FAILURES ({len(fails)}): {fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

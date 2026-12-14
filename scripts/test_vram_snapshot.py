"""F8 tests: the per-LUID aggregation behind used/shared/committed, and the snapshot contract.

Run: python scripts/test_vram_snapshot.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import engine_diag  # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, detail="") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""))
    if not ok:
        fails.append(name)


def main() -> int:
    # The counter instance names look like "luid_0x00000000_0x0000C4F2_phys_0".
    items = [
        ("luid_0x00000000_0x0000C4F2_phys_0", 1.5 * 1024 ** 3),
        ("luid_0x00000000_0x0000C4F2_phys_1", 0.5 * 1024 ** 3),   # same LUID, mirror: sums
        ("luid_0x00000000_0x0000ABCD_phys_0", 0.25 * 1024 ** 3),  # other adapter: smaller
    ]
    mb = engine_diag._max_luid_mb(items)
    check("mirrors of one LUID are summed", mb == 2048, mb)
    check("the largest LUID wins, not the sum of adapters", mb < 2048 + 256)

    check("empty input -> 0", engine_diag._max_luid_mb([]) == 0)
    check("garbage names are ignored", engine_diag._max_luid_mb([("nonsense", 1e12)]) == 0)
    check("negative and non-numeric values are ignored",
          engine_diag._max_luid_mb([("luid_0x00000000_0x0000C4F2_phys_0", -5),
                                    ("luid_0x00000000_0x0000C4F2_phys_0", "x")]) == 0)
    check("None input is safe", engine_diag._max_luid_mb(None) == 0)

    # ---- snapshot contract (live, tolerant of a headless machine) -------------------
    snap = engine_diag.vram_snapshot()
    check("snapshot is a dict with the documented keys",
          {"ok", "total_mb", "used_mb", "free_mb", "source",
           "shared_mb", "committed_mb", "holders"} <= set(snap), sorted(snap))
    check("shared/committed are int or None",
          all(snap.get(k) is None or isinstance(snap.get(k), int)
              for k in ("shared_mb", "committed_mb")), snap)
    if snap.get("ok"):
        check("free = total - used when both are known",
              snap["free_mb"] == max(0, snap["total_mb"] - snap["used_mb"]),
              (snap["total_mb"], snap["used_mb"], snap["free_mb"]))
        check("shared does not exceed committed (soft invariant)",
              snap.get("shared_mb") is None or snap.get("committed_mb") is None
              or snap["shared_mb"] <= snap["committed_mb"] + 64,
              (snap.get("shared_mb"), snap.get("committed_mb")))
        print(f"  live: total={snap['total_mb']} used={snap['used_mb']} free={snap['free_mb']} "
              f"shared={snap.get('shared_mb')} committed={snap.get('committed_mb')}")
    else:
        print("  live: no usable VRAM sample on this machine (snapshot still well-formed)")

    print("\n" + ("ALL OK" if not fails else f"FAILURES ({len(fails)}): {fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

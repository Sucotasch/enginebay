"""F7 tests: the autotuner's pure parts (space, mapping, TPE-lite, loop detector).

Run: python scripts/test_autotune.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import autotune  # noqa: E402
import launcher  # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, detail="") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""))
    if not ok:
        fails.append(name)


BASE = "-c 131072 --n-cpu-moe 22 -b 2048 -ub 1024 -ctk q4_0 --jinja"


def main() -> int:
    # ---- space -------------------------------------------------------------------
    space = autotune.parse_space('{"ncmoe": [18, 20], "ubatch": [512, 1024]}')
    check("space parsed", space == {"ncmoe": ["18", "20"], "ubatch": ["512", "1024"]}, space)
    g = autotune.grid(space)
    check("grid is the cartesian product", len(g) == 4 and {"ncmoe": "18", "ubatch": "512"} in g, g)

    for bad in ('{}', '{"nope": [1]}', '{"ncmoe": []}'):
        try:
            autotune.parse_space(bad)
            check(f"rejects {bad}", False)
        except ValueError:
            check(f"rejects {bad}", True)

    # ---- mapping and application ----------------------------------------------------
    check("ncmoe maps to the modelled field", autotune.param_changes({"ncmoe": "20"}) == {"ncmoe": "20"})
    check("ubatch maps to ub", autotune.param_changes({"ubatch": "512"}) == {"ubatch": "512"})
    got = autotune.apply_cfg(BASE, {"ncmoe": "20", "ubatch": "512"})
    check("apply rewrites only the chosen flags",
          "--n-cpu-moe 20" in got and "-ub 512" in got and "-c 131072" in got and "--jinja" in got,
          got)
    check("apply keeps kv and batch untouched", "-b 2048" in got and "-ctk q4_0" in got)

    # ---- loop detector ---------------------------------------------------------------
    looped = "the cat sat on the mat " * 12
    check("looping text is detected", autotune.looping(looped) is True)
    check("normal prose is not a loop",
          autotune.looping("Merging two sorted lists keeps a pointer per list and takes the "
                           "smaller head each time, which is O(n) in total.") is False)
    check("short text is never a loop", autotune.looping("READY") is False)

    # ---- median ---------------------------------------------------------------------
    check("median odd", autotune.median([10.0, 40.0, 30.0]) == 30.0)
    check("median even", autotune.median([10.0, 20.0, 30.0, 40.0]) == 25.0)
    check("median empty", autotune.median([]) == 0.0)

    # ---- TPE-lite -------------------------------------------------------------------
    cands = autotune.grid(autotune.parse_space('{"ncmoe": [1, 2, 3, 4, 5, 6]}'))
    tpe = autotune.TpeLite(cands, startup=3)
    seen = []
    evaluated = []
    for step in range(6):
        c = tpe.suggest(evaluated)
        check(f"step {step}: a candidate is proposed", c is not None)
        if c is None:
            break
        seen.append(c["ncmoe"])
        check(f"step {step}: never repeats a tried config", c["ncmoe"] not in [s for s in seen[:-1]])
        # synthetic score: 5 is best, distance-based
        evaluated.append((c, 10.0 - abs(int(c["ncmoe"]) - 5)))

    check("startup explores distinct configs", len(set(seen[:3])) == 3, seen[:3])
    check("after startup it stays near the good region",
          any(v in ("4", "5", "6") for v in seen[3:]), seen)

    exhausted = autotune.TpeLite(cands)
    all_done = [(c, 1.0) for c in cands]
    check("exhausted grid returns None", exhausted.suggest(all_done) is None)

    # a failing config must not be proposed again (it burned the budget before)
    import autotune as _at
    evaluated: list = []
    _at.record_result(evaluated, {"ncmoe": "3"}, {"ok": False, "error": "boom"})
    check("a failed trial is recorded with a losing score", evaluated == [({"ncmoe": "3"}, -1.0)])
    sampler = _at.TpeLite(cands, startup=1)
    check("a failed config is not proposed again",
          sampler.suggest(evaluated)["ncmoe"] != "3", sampler.suggest(evaluated))

    print("\n" + ("ALL OK" if not fails else f"FAILURES ({len(fails)}): {fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

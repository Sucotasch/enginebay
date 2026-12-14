"""F2 doctor tests: every check is exercised with injected data, no GPU or live config needed.

Run: python scripts/test_doctor.py
"""
from __future__ import annotations

import json
import os
import sys
import shutil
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


def statuses(checks):
    return {c.name: c.status for c in checks}


def main() -> int:
    tmp = REPO / "_test_doctor_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()

    # ---- config -------------------------------------------------------------------
    good = {"engine_id": "seppia", "model_root": str(tmp), "host": "127.0.0.1", "port": "8888"}
    st = statuses(doctor.check_config(good))
    check("good config passes", st.get("config.engine_id") == doctor.OK
          and st.get("config.model_root") == doctor.OK, st)

    bad = dict(good, engine_id="nope", model_root=str(tmp / "missing"), port="notaport")
    st = statuses(doctor.check_config(bad))
    check("unknown engine fails", st.get("config.engine_id") == doctor.FAIL)
    check("missing model_root fails", st.get("config.model_root") == doctor.FAIL)
    check("bad port fails", st.get("config.port") == doctor.FAIL)

    st = statuses(doctor.check_config({"host": "127.0.0.1"}))
    check("unset engine/model_root warns, does not fail",
          st.get("config.engine_id") == doctor.WARN and st.get("config.model_root") == doctor.WARN, st)

    # ---- presets ------------------------------------------------------------------
    def preset_file(data) -> Path:
        p = tmp / "presets.json"
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return p

    goodp = preset_file({"A": {"params": "--x 1", "desc": "which model, which engine"},
                         "B": {"params": "--y 2", "desc": "another"}})
    st = statuses(doctor.check_presets(goodp))
    check("good presets pass", st.get("presets.rules") == doctor.OK, st)

    badp = preset_file({"A": {"params": "--x 1", "desc": "  "},
                        "B": {"params": "-m G:/x.gguf", "desc": "d"},
                        "C": {"params": "", "desc": "d"}})
    st = statuses(doctor.check_presets(badp))
    check("empty description fails", st.get("presets.desc") == doctor.FAIL)
    check("stored model path fails", st.get("presets.model_path") == doctor.FAIL)
    check("empty params fails", st.get("presets.params") == doctor.FAIL)

    broken = tmp / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    st = statuses(doctor.check_presets(broken))
    check("unreadable presets fail", st.get("presets.load") == doctor.FAIL, st)

    # ---- clients ------------------------------------------------------------------
    home = tmp / "home"
    (home / ".hermes").mkdir(parents=True)
    (home / ".hermes" / "config.yaml").write_text(
        "providers:\n  local-llama:\n    base_url: http://127.0.0.1:9999/v1\n",
        encoding="utf-8")
    (home / ".dsh" / "profiles" / "desktop").mkdir(parents=True)
    (home / ".dsh" / "profiles" / "desktop" / "cordis.patch.yml").write_text(
        "llm-pi-ai:\n  providers:\n      local_llama:\n        baseURL: http://127.0.0.1:8888/v1\n",
        encoding="utf-8")

    # discovery must prefer the profile file when no settings.yaml exists
    found = launcher.find_dsh_settings(home)
    check("discovery falls back to the profile config",
          found is not None and found.name == "cordis.patch.yml", str(found))

    st = statuses(doctor.check_clients({"host": "127.0.0.1", "port": "8888"}, home=home))
    check("matching client passes", st.get("clients.dsh") == doctor.OK, st)
    check("stale client warns", st.get("clients.hermes") == doctor.WARN, st)

    empty_home = tmp / "empty-home"
    empty_home.mkdir()
    st = statuses(doctor.check_clients({"host": "127.0.0.1", "port": "8888"}, home=empty_home))
    check("missing client configs are skipped, not failed",
          all(v == doctor.SKIP for v in st.values()), st)

    # ---- summarize / exit semantics ------------------------------------------------
    s = doctor.summarize([doctor.Check(doctor.OK, "a", ""), doctor.Check(doctor.WARN, "b", "")])
    check("warnings alone do not fail", s["counts"][doctor.FAIL] == 0 and not s["failed"])
    s = doctor.summarize([doctor.Check(doctor.FAIL, "a", ""), doctor.Check(doctor.WARN, "b", "")])
    check("a failure is reported", s["counts"][doctor.FAIL] == 1 and s["failed"] == ["a"])

    # ---- full runner with injected inputs ------------------------------------------
    checks = doctor.run_checks(cfg=good, presets_path=goodp, home=empty_home,
                               project=tmp, releases=False)
    check("run_checks returns every section", checks
          and {c.name.split(".")[0] for c in checks} >= {"config", "engine", "gpu", "presets", "disk"},
          len(checks))

    shutil.rmtree(tmp, ignore_errors=True)
    print("\n" + ("ALL OK" if not fails else f"FAILURES ({len(fails)}): {fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

"""F2 doctor: one command that tells you whether the launcher is healthy.

Checks, without starting a model:
  * config: engine id known, model_root set and present, host/port sane;
  * engines: every registry entry's installed versions, newest executable, DLL/import health
    (engine_diag.hint - the same check the launcher runs before a launch);
  * GPU: total and free VRAM right now, with a warning under ~2 GB free;
  * client sync: does ~/.hermes/config.yaml and ~/.dsh/settings.yaml point at the launcher's
    current host:port, or at a stale port;
  * presets: descriptions present, no model paths stored, params non-empty (our user rules);
  * disk: free space on the model root and the project drive;
  * optional `--releases`: the engines' latest GitHub release, so a stale install is visible.

Run: python scripts/doctor.py [--releases] [--json]
Exit code 1 when any check FAILs (warnings alone do not fail).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import namedtuple
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import engine_diag as diag  # noqa: E402
import launcher  # noqa: E402

Check = namedtuple("Check", "status name detail")
OK, WARN, FAIL, SKIP = "OK", "WARN", "FAIL", "SKIP"


# ── config ───────────────────────────────────────────────────────────────────────────
def check_config(cfg: dict) -> list[Check]:
    out: list[Check] = []
    eid = cfg.get("engine_id")
    if not eid:
        out.append(Check(WARN, "config.engine_id", "not set - the first engine is used"))
    elif eid not in launcher.ENGINES:
        out.append(Check(FAIL, "config.engine_id", f"unknown engine {eid!r}"))
    else:
        out.append(Check(OK, "config.engine_id", eid))

    root = cfg.get("model_root")
    if not root:
        out.append(Check(WARN, "config.model_root", "not set - the Model Library cannot scan"))
    elif not Path(str(root)).is_dir():
        out.append(Check(FAIL, "config.model_root", f"missing: {root}"))
    else:
        out.append(Check(OK, "config.model_root", str(root)))

    host = str(cfg.get("host") or launcher.HOST)
    port = str(cfg.get("port") or launcher.PORT)
    if not port.isdigit() or not (1 <= int(port) <= 65535):
        out.append(Check(FAIL, "config.port", f"not a port: {port!r}"))
    else:
        key = str(cfg.get("api_key") or "").strip()
        problem = launcher.host_policy_problem(host, key)
        if problem:
            out.append(Check(FAIL, "config.host", problem))
        elif launcher.is_loopback(host):
            out.append(Check(OK, "config.host", f"{host}:{port} (loopback - no key needed)"))
        else:
            out.append(Check(WARN, "config.host",
                             f"{host}:{port} exposed with a key - clients must send it"))
    return out


# ── engines ──────────────────────────────────────────────────────────────────────────
def check_engines(cfg: dict | None = None) -> list[Check]:
    out: list[Check] = []
    for eid, eng in launcher.ENGINES.items():
        exe = eng.get("exe_name", "llama-server.exe")
        versions = launcher.get_installed_versions(eng["versions_dir"], None, exe)
        if not versions:
            out.append(Check(WARN, f"engine.{eid}", f"nothing installed (looked in {eng['versions_dir']})"))
            continue
        newest = versions[0]
        path = newest.get("path") or ""
        if not path or not Path(path).is_file():
            out.append(Check(FAIL, f"engine.{eid}", f"newest entry has no executable: {newest.get('name')}"))
            continue
        try:
            problem = diag.hint(path)
        except Exception as e:  # noqa: BLE001 - the check is advisory
            problem = f"check failed: {type(e).__name__}"
        detail = f"{newest['name']} ({len(versions)} installed)"
        if problem:
            out.append(Check(FAIL, f"engine.{eid}", f"{detail} - {problem}"))
        else:
            out.append(Check(OK, f"engine.{eid}", detail))
    return out


# ── GPU ──────────────────────────────────────────────────────────────────────────────
def check_gpu() -> list[Check]:
    try:
        snap = diag.vram_snapshot() or {}
    except Exception as e:  # noqa: BLE001
        return [Check(SKIP, "gpu.vram", f"unavailable: {type(e).__name__}")]
    total, free = snap.get("total_mb"), snap.get("free_mb")
    if not total:
        return [Check(SKIP, "gpu.vram", "no DXGI adapter reported")]
    detail = f"{free} MB free of {total} MB"
    status = OK if (free or 0) >= 2048 else WARN
    shared = snap.get("shared_mb")
    if isinstance(shared, int):
        detail += f", shared {shared} MB"
        if shared >= 1024:
            # Shared = host/PCIe spill: the VRAM-edge law in action, speed is already hurt.
            detail += " (spill present - experts are outside dedicated VRAM)"
            status = WARN
    if (free or 0) < 600:
        detail += " - a launch will spill or refuse (guard reserve is 512 MB)"
    return [Check(status, "gpu.vram", detail)]


# ── client configs ───────────────────────────────────────────────────────────────────
def _base_url_near(text: str, key: str) -> str | None:
    """First base_url/baseURL within 500 chars after a `local-llama`/`local_llama` key."""
    m = re.search(key, text)
    if not m:
        return None
    window = text[m.start():m.start() + 500]
    u = re.search(r"base_?url\s*:\s*[\"']?([^\s\"']+)", window, re.I)
    return u.group(1) if u else None


def check_clients(cfg: dict, home: Path | None = None) -> list[Check]:
    home = home or Path(os.path.expanduser("~"))
    want = f"{cfg.get('host') or launcher.HOST}:{cfg.get('port') or launcher.PORT}"
    out: list[Check] = []
    dsh_cfg = launcher.find_dsh_settings(home) or (home / ".dsh" / "settings.yaml")
    targets = (
        ("hermes", home / ".hermes" / "config.yaml", r"local[-_]llama"),
        ("dsh", dsh_cfg, r"local_llama"),
    )
    for name, path, key in targets:
        if not path.is_file():
            out.append(Check(SKIP, f"clients.{name}", f"{path} not found"))
            continue
        try:
            url = _base_url_near(path.read_text(encoding="utf-8", errors="replace"), key)
        except Exception as e:  # noqa: BLE001
            out.append(Check(WARN, f"clients.{name}", f"unreadable: {type(e).__name__}"))
            continue
        if not url:
            out.append(Check(WARN, f"clients.{name}", "no local llama provider block"))
        elif want in url:
            out.append(Check(OK, f"clients.{name}", url))
        else:
            out.append(Check(WARN, f"clients.{name}", f"points at {url}, launcher is {want}"))
    return out


# ── presets ──────────────────────────────────────────────────────────────────────────
def check_presets(path: Path | None = None) -> list[Check]:
    path = path or REPO / "launcher_presets.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        return [Check(FAIL, "presets.load", f"{path.name}: {type(e).__name__}: {e}")]
    if not isinstance(data, dict):
        return [Check(FAIL, "presets.shape", "not a JSON object")]
    out: list[Check] = [Check(OK, "presets.count", f"{len(data)} presets")]
    bad_desc = [k for k, v in data.items() if not str((v or {}).get("desc", "")).strip()]
    bad_path = [k for k, v in data.items() if ".gguf" in str((v or {}).get("params", ""))]
    bad_params = [k for k, v in data.items() if not str((v or {}).get("params", "")).strip()]
    if bad_desc:
        out.append(Check(FAIL, "presets.desc", f"missing description: {bad_desc[:3]}"))
    if bad_path:
        out.append(Check(FAIL, "presets.model_path", f"stores a model path: {bad_path[:3]}"))
    if bad_params:
        out.append(Check(FAIL, "presets.params", f"empty params: {bad_params[:3]}"))
    if not (bad_desc or bad_path or bad_params):
        out.append(Check(OK, "presets.rules", "descriptions and params follow the rules"))
    return out


# ── HF cache ─────────────────────────────────────────────────────────────────────────
def check_hf_cache(roots=None) -> list[Check]:
    """Informational: how many standard GGUFs HF already holds (used in place, never copied)."""
    roots = roots if roots is not None else launcher.hf_cache_roots()
    if not roots:
        return [Check(SKIP, "hf.cache", "no HF hub cache found")]
    entries = launcher.scan_hf_cache(roots)
    if not entries:
        return [Check(SKIP, "hf.cache", f"{len(roots)} HF root(s), no GGUF snapshots")]
    total_gib = sum(e["size"] for e in entries) / 2**30
    return [Check(OK, "hf.cache",
                  f"{len(entries)} GGUFs ({total_gib:.1f} GiB) in {len(roots)} root(s), used in place")]


# ── disk ─────────────────────────────────────────────────────────────────────────────
def check_disk(cfg: dict, project: Path | None = None) -> list[Check]:
    project = project or REPO
    out: list[Check] = []

    def free_gb(p: Path) -> float | None:
        try:
            return shutil.disk_usage(str(p)).free / 2**30
        except Exception:  # noqa: BLE001
            return None

    for name, p in (("project", project), ("models", Path(str(cfg.get("model_root") or project)))):
        gb = free_gb(p)
        if gb is None:
            out.append(Check(SKIP, f"disk.{name}", f"{p} unavailable"))
        else:
            out.append(Check(OK if gb >= 20 else WARN, f"disk.{name}", f"{gb:.0f} GiB free on {p}"))
    return out


# ── releases (optional, rate limited) ────────────────────────────────────────────────
def check_releases() -> list[Check]:
    import subprocess

    out: list[Check] = []
    for eid, eng in launcher.ENGINES.items():
        repo = eng.get("repo")
        if not repo:
            continue
        try:
            r = subprocess.run(["gh", "api", f"repos/{repo}/releases/latest"],
                               capture_output=True, text=True, timeout=30, errors="replace")
            if r.returncode != 0:
                out.append(Check(WARN, f"release.{eid}", (r.stderr or "gh api failed").strip()[:100]))
                continue
            tag = (json.loads(r.stdout) or {}).get("tag_name", "")
            installed = launcher.get_installed_versions(eng["versions_dir"], None,
                                                        eng.get("exe_name", "llama-server.exe"))
            newest = installed[0]["name"] if installed else "none"
            same = bool(tag) and (tag in newest or newest in tag)
            out.append(Check(OK if same else WARN, f"release.{eid}",
                             f"latest {tag}, installed {newest}"))
        except Exception as e:  # noqa: BLE001
            out.append(Check(SKIP, f"release.{eid}", f"{type(e).__name__}"))
    return out


# ── runner ───────────────────────────────────────────────────────────────────────────
def run_checks(cfg: dict | None = None, presets_path: Path | None = None,
               home: Path | None = None, project: Path | None = None,
               releases: bool = False) -> list[Check]:
    cfg = cfg if cfg is not None else launcher.load_config()
    out: list[Check] = []
    out += check_config(cfg)
    out += check_engines(cfg)
    out += check_gpu()
    out += check_clients(cfg, home)
    out += check_presets(presets_path)
    out += check_hf_cache()
    out += check_disk(cfg, project)
    if releases:
        out += check_releases()
    return out


def summarize(checks: list[Check]) -> dict:
    counts = {s: sum(1 for c in checks if c.status == s) for s in (OK, WARN, FAIL, SKIP)}
    return {"counts": counts, "failed": [c.name for c in checks if c.status == FAIL]}


def main() -> int:
    # Keep cp1251 Windows pipes/consoles from crashing on non-encodable glyphs.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="EngineBay health report")
    ap.add_argument("--releases", action="store_true", help="also ask GitHub for the latest release")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    a = ap.parse_args()
    checks = run_checks(releases=a.releases)
    if a.json:
        print(json.dumps({"checks": [c._asdict() for c in checks], **summarize(checks)},
                         ensure_ascii=False, indent=2))
    else:
        print("EngineBay doctor\n")
        section = ""
        for c in checks:
            sec = c.name.split(".", 1)[0]
            if sec != section:
                section = sec
                print(f"-- {sec} " + "-" * max(0, 60 - len(sec)))
            print(f"  [{c.status}] {c.name:26} {c.detail}")
        s = summarize(checks)
        print(f"\n  OK {s['counts'][OK]} | WARN {s['counts'][WARN]} | "
              f"FAIL {s['counts'][FAIL]} | SKIP {s['counts'][SKIP]}")
        if s["failed"]:
            print("  failed: " + ", ".join(s["failed"]))
    return 1 if summarize(checks)["counts"][FAIL] else 0


if __name__ == "__main__":
    sys.exit(main())

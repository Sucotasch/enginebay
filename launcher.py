"""
EngineBay — GUI launcher for launching llama-server with model selection and parameters.
Dependencies: Python 3 + PyQt6.
Portable — auto-discovers Hermes, DeepSeek Harness and llama-server.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import zipfile
import shlex
from collections import defaultdict
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QLineEdit, QPushButton, QLabel, QComboBox,
    QTextEdit, QListWidget, QListWidgetItem, QCheckBox, QFileDialog,
    QMessageBox, QInputDialog, QDialog, QMenu, QTableWidget, QTableWidgetItem, QFormLayout,
    QAbstractItemView, QSizePolicy, QFrame, QPlainTextEdit, QGridLayout, QDoubleSpinBox,
)



















# --- Paths ---
SCRIPT_DIR = Path(__file__).parent
CONFIG_FILE = SCRIPT_DIR / "launcher_config.json"
HISTORY_FILE = SCRIPT_DIR / "launcher_history.json"
PRESETS_FILE = SCRIPT_DIR / "launcher_presets.json"

# Engine diagnostics (DLL check + VRAM reading), optional import.
try:
    sys.path.insert(0, str(SCRIPT_DIR / "scripts"))
    import engine_diag as diag
except Exception:
    diag = None  # guards and DLL hints degrade gracefully without it

import engine_core
from engine_core import (  # noqa: E402 - re-exported for the GUI and the tests
    POOL_FILE, POOL_EVICT_MARGIN_MB, CTX_CHOICES, CTX_FIT_MARGIN_MB, CTX_TIGHT_MARGIN_MB, KV_BITS, FIT_RESERVE_MB, FIT_BUFFER_MB, FIT_UB_BY_ARCH, PARAM_FIELDS, PARAM_FLAG_TO_KEY, VRAM_RECORDS_FILE, _CTX_RE, _CTX_RE_SUB, is_loopback, api_key_suffix, host_policy_problem, _pid_alive, _pid_name, load_pool, prune_pool, save_pool, pool_register, pool_unregister, plan_evictions, terminate_engine_pid, load_vram_records, save_vram_record, vram_need_key, _ctx_from_params, warmup_payload, post_warmup, ctx_flag, ctx_from_params, rewrite_ctx, kv_kind, kv_mib_per_1k, log_kv_mib_per_1k, measured_points, kv_slope, context_options, fit_plan, redact_argv, recent_log_text, parse_params, apply_fields, _argv_tokens, _norm_path, scan_library, library_entries, hf_cache_roots, scan_hf_cache, engine_layout_problem,
)

# --- Auto-discover Hermes ---
def find_hermes_home() -> Path | None:
    candidates = [Path.home() / ".hermes"]
    for var in ("APPDATA", "LOCALAPPDATA"):
        base = os.environ.get(var)
        if base:            # unset/empty → skip: Path("") is ".", i.e. the CWD
            candidates.append(Path(base) / "hermes")
    for p in candidates:
        if p.exists() and (p / "config.yaml").exists():
            return p
    return None


HERMES_HOME = find_hermes_home()
HERMES_CONFIG = HERMES_HOME / "config.yaml" if HERMES_HOME else None

# --- Auto-discover DeepSeek Harness ---
def find_dsh_settings(home: Path | None = None) -> Path | None:
    """The file DSH actually reads its providers from.

    Older installs keep `~/.dsh/settings.yaml`; DSH NEXT keeps the profile in
    `~/.dsh/profiles/<name>/cordis.patch.yml` (checked 2026-12-14: settings.yaml was absent
    while the desktop profile carried `llm-pi-ai.providers.local_llama`). Prefer the desktop
    profile, then any other, so a launch updates the file the app is really using.
    """
    home = (home or Path.home()) / ".dsh"
    legacy = home / "settings.yaml"
    if legacy.exists():
        return legacy
    desktop = home / "profiles" / "desktop" / "cordis.patch.yml"
    if desktop.is_file():
        return desktop
    try:
        for cand in sorted((home / "profiles").glob("*/cordis.patch.yml")):
            if cand.is_file():
                return cand
    except OSError:
        pass
    return None


DSH_SETTINGS = find_dsh_settings()


def _dsh_upsert_local_llama(content: str, host: str, port: str) -> tuple[str, bool]:
    """Insert or update the local_llama provider block in DSH config text.

    Returns (new_content, created). Only the local_llama block is touched - all other
    providers and top-level keys stay byte-identical.

    Indent-agnostic since 2026-12-14: DSH NEXT keeps the block at SIX spaces under
    `llm-pi-ai: -> providers:` in `profiles/<name>/cordis.patch.yml`, while the old
    `settings.yaml` used four. The block ends at the first non-comment line with less or equal
    indentation, and the create path derives its indent from the `providers:` line, so neither
    layout can be corrupted. Raises never: this one returns (content, False) on a missing
    anchor, because the launcher must not crash on a user's file.
    """
    lines = content.splitlines(keepends=True)

    # Update path: rewrite the port inside an existing block.
    for i, line in enumerate(lines):
        if not re.match(r"^[ \t]*local_llama:[ \t]*\r?\n?$", line):
            continue
        indent = len(line) - len(line.lstrip(" \t"))
        j = i + 1
        while j < len(lines):
            body = lines[j].rstrip("\r\n")
            if body.strip() and not body.lstrip().startswith("#") \
                    and (len(body) - len(body.lstrip(" \t"))) <= indent:
                break
            j += 1
        block = "".join(lines[i:j])
        new_block = re.sub(r"(baseURL:\s*http://[^:]+):\d+", rf"\1:{port}", block, count=1)
        if new_block == block:
            return content, False
        return "".join(lines[:i]) + new_block + "".join(lines[j:]), False

    # Create path: insert under llm-pi-ai -> providers, matching its child indent.
    top = None
    for i, line in enumerate(lines):
        if re.match(r"^llm-pi-ai:[ \t]*\r?\n?$", line):
            top = i
            break
    if top is None:
        return content, False
    for j in range(top + 1, len(lines)):
        body = lines[j].rstrip("\r\n")
        if not body.strip():
            continue
        ind = len(body) - len(body.lstrip(" \t"))
        if ind == 0:
            break
        if not re.match(r"^[ \t]*providers:[ \t]*$", body):
            continue
        pad = " " * (ind + 2)
        block = (f"{pad}local_llama:\n"
                 f"{pad}  displayName: local-llama\n"
                 f"{pad}  api: openai-completions\n"
                 f"{pad}  baseURL: http://{host}:{port}/v1\n"
                 f"{pad}  models:\n"
                 f"{pad}    - id: Local Model\n")
        return "".join(lines[:j + 1]) + block + "".join(lines[j + 1:]), True
    return content, False


# ── Writing user-owned YAML configs (Hermes / DSH) ───────────────────────
# Two rules, both learned from real corruption (Audit.md N-02, F-02):
#   1. anchor insertions at a TOP-LEVEL key — a bare str.replace() also hits
#      `fallback_providers:` and comment text, injecting the block repeatedly;
#   2. never write a user's file without a timestamped backup and a check that
#      the result is still parseable.
_BACKED_UP_FILES: set[str] = set()


def _insert_after_top_level_key(content: str, key: str, block: str) -> str | None:
    """Insert `block` right after the top-level `key:` line.

    Returns None when the key is absent. Anchored with ^ and count-bounded by
    construction, so `fallback_providers:` and "Supported providers:" comments
    can never be matched (they are not at the start of a line as `key:`).
    """
    m = re.search(rf"(?m)^{re.escape(key)}:[ \t]*\r?\n", content)
    return None if m is None else content[:m.end()] + block + content[m.end():]


def _yaml_ok(text: str) -> bool | None:
    """True/False when PyYAML is importable, None when it is not.

    PyYAML stays an optional dependency on purpose: the launcher's runtime
    requirement is PyQt6 only (pyproject.toml). A missing PyYAML degrades to the
    structural guarantees of the callers instead of blocking the write.
    """
    try:
        import yaml
    except ImportError:
        return None
    try:
        yaml.safe_load(text)
    except Exception:
        return False
    return True


def _backup_user_file(path: Path) -> Path | None:
    """Copy `path` to <name>.pre-enginebay-<ts> once per session, before writing."""
    key = str(path)
    if key in _BACKED_UP_FILES or not path.exists():
        return None
    try:
        backup = path.with_name(path.name + time.strftime(".pre-enginebay-%Y%m%d-%H%M%S"))
        shutil.copy2(path, backup)
    except Exception:
        return None
    _BACKED_UP_FILES.add(key)
    return backup


# Flags that take a file path as their next argument. Presets may store these
# as project-relative paths (e.g. "configs/qwen3.8_sharp_chat_template.jinja");
# the launcher resolves them against SCRIPT_DIR so no machine-specific absolute
# path ever ships in a preset.
# Only flags that actually exist in the shipped engines belong here: a relative
# path after a missing flag is never absolutised and the server resolves it
# against its own CWD (Audit.md N-06). Presence was verified against the
# llama-server.exe of ik_llama 15dddc6, upstream b11541 and beellama v0.4.5.
_PATH_ARG_FLAGS = {
    "--chat-template-file",
    "--mmproj",
    "--lookup-cache-static",
    "--lookup-cache-dynamic",
    "--prompt-cache",
    "--grammar-file",
    "--lora",
    "--lora-scaled",
    "--model-draft",
    "--control-vector",
    "--control-vector-scaled",
}


def resolve_param_paths(params: str) -> str:
    """Expand project-relative file paths inside a params string.

    Walks the tokens; for each known path-taking flag it resolves the next
    token against SCRIPT_DIR when that file exists there, making the path
    absolute with forward slashes so the server works regardless of the
    process CWD. Absolute values and missing files are left verbatim.

    Uses shlex.join to re-quote the output, so JSON values like
    --chat-template-kwargs survive a second shlex.split round-trip.
    """
    if not params:
        return params
    tokens = shlex.split(params, posix=True)
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        out.append(tok)
        if tok in _PATH_ARG_FLAGS and i + 1 < len(tokens):
            val = tokens[i + 1]
            p = Path(val)
            if not p.is_absolute():
                cand = SCRIPT_DIR / val
                if cand.exists():
                    out.append(str(cand).replace("\\", "/"))
                    i += 1
        i += 1
    return shlex.join(out) if out else params


def send_to_recycle_bin(path: str) -> bool:
    """Move a file/directory to the Windows Recycle Bin (undo-able delete).

    Uses SHFileOperationW with FOF_ALLOWUNDO so the user can restore the
    version from the Recycle Bin if they delete it by mistake. Returns True
    on success; on any failure (non-Windows, API error) returns False and the
    caller must NOT fall back to a permanent delete without warning.
    """
    if not path or not os.path.exists(path):
        return False
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        FO_DELETE = 3
        FOF_ALLOWUNDO = 0x40
        FOF_NOCONFIRMATION = 0x10
        FOF_SILENT = 0x4

        class SHFILEOPSTRUCTW(ctypes.Structure):
            _fields_ = [
                ("hwnd", wintypes.HWND),
                ("wFunc", wintypes.UINT),
                ("pFrom", wintypes.LPCWSTR),
                ("pTo", wintypes.LPCWSTR),
                ("fFlags", ctypes.c_ushort),
                ("fAnyOperationsAborted", wintypes.BOOL),
                ("hNameMappings", wintypes.LPVOID),
                ("lpszProgressTitle", wintypes.LPCWSTR),
            ]

        # SHFileOperationW requires a double null-terminated path string.
        pfrom = ctypes.create_unicode_buffer(str(path) + "\0")
        op = SHFILEOPSTRUCTW()
        op.hwnd = None
        op.wFunc = FO_DELETE
        op.pFrom = ctypes.cast(pfrom, wintypes.LPCWSTR)
        op.pTo = None
        op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT
        op.fAnyOperationsAborted = False
        op.hNameMappings = None
        op.lpszProgressTitle = None

        result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
        return result == 0 and not op.fAnyOperationsAborted
    except Exception:
        return False

# --- Auto-discover llama-server ---
def find_llama_server() -> Path | None:
    env_path = os.environ.get("LLAMA_SERVER_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)

    lmstudio_base = Path.home() / ".cache" / "lm-studio" / "extensions" / "backends"
    if lmstudio_base.exists():
        candidates = sorted(lmstudio_base.glob("llama.cpp-win-*/llama-server.exe"), reverse=True)
        if candidates:
            return candidates[0]

    which = shutil.which("llama-server") or shutil.which("llama-server.exe")
    if which:
        return Path(which)

    common = [
        Path.home() / "AppData" / "Local" / "Programs" / "llama.cpp" / "llama-server.exe",
        Path("C:/Program Files/llama.cpp/llama-server.exe"),
        Path("C:/Program Files (x86)/llama.cpp/llama-server.exe"),
    ]
    for p in common:
        if p.exists():
            return p
    return None


LLAMA_SERVER = find_llama_server()

# --- Engines (alternative llama-server sources) ---

def _extract_cuda_version(name: str) -> str:
    """Extract a 'cuda-13.3' / 'cuda13.3' style version token from an asset name."""
    parts = name.split("-")
    for i, part in enumerate(parts):
        if part == "cuda" and i + 1 < len(parts):
            return f"cuda-{parts[i + 1]}"
        if part.startswith("cuda") and len(part) > 4 and part[4:5].isdigit():
            return part
    return ""


def _classify_llama_asset(name: str):
    """llama.cpp upstream assets:
    llama-<tag>-bin-win-cuda-<v>-x64.zip  +  cudart-llama-<tag>-bin-win-cuda-<v>-x64.zip.
    Returns (kind, cuda) where kind in ('bin','cudart'), or None."""
    if not name.endswith(".zip") or "win" not in name.lower():
        return None
    if name.startswith("cudart-"):
        kind = "cudart"
    elif name.startswith("llama-"):
        kind = "bin"
    else:
        return None
    cuda = _extract_cuda_version(name)
    return (kind, cuda) if cuda else None


def _classify_beellama_asset(name: str):
    """BeeLlama.cpp fork assets:
    beellama-<tag>-bin-win-cuda-<v>-x64.zip  +  beellama-<tag>-cudart-win-cuda-<v>-x64.zip.
    Returns (kind, cuda) where kind in ('bin','cudart'), or None."""
    if not name.endswith(".zip") or "win" not in name.lower() or not name.startswith("beellama-"):
        return None
    if "-cudart-" in name:
        kind = "cudart"
    elif "-bin-" in name:
        kind = "bin"
    else:
        return None
    cuda = _extract_cuda_version(name)
    return (kind, cuda) if cuda else None


def default_engine_argv(binary: str, model: str, params: str,
                        host: str, port: str) -> list[str]:
    """The llama-server argv shape every other engine uses (unchanged behaviour)."""
    argv = [binary, "-m", model, "--host", host, "--port", port,
            "--alias", "Local Model"]
    if params:
        argv += shlex.split(resolve_param_paths(params), posix=True)
    return argv


DECENSOR_DEFAULT_STRENGTH = 0.85
DECENSOR_VRAM_ALLOWANCE_MB = 32
FREEWEIGHTS_MANIFEST_NAME = "freeweights.json"
_DECENSOR_PROBE_CACHE: dict[tuple[str, int, int], bool] = {}


def clamp_decensor_strength(value) -> float:
    """UI/config strength: finite, clamped to 0..1, rounded to 2 decimals."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return DECENSOR_DEFAULT_STRENGTH
    if v != v or v in (float("inf"), float("-inf")):
        return DECENSOR_DEFAULT_STRENGTH
    return round(max(0.0, min(1.0, v)), 2)


def decensor_cli_args(enabled: bool, supported: bool, strength: float) -> list[str]:
    """Pure argv helper: only an explicitly enabled, capable build gets flags."""
    if not enabled:
        return []
    if not supported:
        raise ValueError("decensor requested but this binary does not support --decensor")
    return ["--decensor", "--decensor-strength", f"{clamp_decensor_strength(strength):g}"]


def params_has_decensor_flag(params: str) -> bool:
    """True when the user typed the flag directly into Launch Parameters."""
    return bool(re.search(r"(?<!\S)--decensor(?!\S)", params or ""))


def read_freeweights_manifest(version_dir: Path) -> dict | None:
    """Manifest written beside a locally built freeweights-patched version.

    It is provenance/marking only; binary_supports_decensor() is the truth for
    whether the UI may offer the switch.
    """
    try:
        data = json.loads((Path(version_dir) / FREEWEIGHTS_MANIFEST_NAME).read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("freeweights") is not True:
        return None
    return data


def binary_supports_decensor(binary: str) -> bool:
    """Probe `llama-server.exe --help` once per binary (path+mtime+size cache)."""
    if not binary:
        return False
    try:
        p = Path(binary)
        st = p.stat()
        key = (str(p.resolve()), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return False
    if key in _DECENSOR_PROBE_CACHE:
        return _DECENSOR_PROBE_CACHE[key]
    ok = False
    try:
        cp = subprocess.run(
            [str(p), "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=8, encoding="utf-8", errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        out = cp.stdout or ""
        ok = "--decensor" in out
    except Exception:
        ok = False
    _DECENSOR_PROBE_CACHE[key] = ok
    return ok


def seppia_argv(binary: str, model: str, params: str, host: str, port: str) -> list[str]:
    """seppia's shape: `seppia serve <model.gguf> --port N ...`.

    It takes the model as a positional argument, has no -m/--host/--alias, and binds
    127.0.0.1 itself. Everything else in the preset is native seppia flags
    (--quant kv=seal2, --embed-host, --ctx, --vram-budget, --drafter).
    """
    argv = [binary, "serve", model, "--port", port]
    if params:
        argv += shlex.split(resolve_param_paths(params), posix=True)
    return argv


def binary_belongs_to_engine(binary: str, engine_id: str) -> bool:
    """Is this executable inside that engine's versions directory?

    Switching engines rewrites the params but historically left the previous engine's
    path in the binary field, so a seppia command line ran llama-server.exe and the
    server never came up ("invalid argument: serve"). An empty path is not judged here -
    the launch path reports it separately.
    """
    eng = ENGINES.get(engine_id)
    if not binary or not eng:
        return True
    try:
        return Path(binary).resolve().is_relative_to(eng["versions_dir"].resolve())
    except Exception:  # noqa: BLE001 - unresolvable paths are not a verdict
        return True












































def engine_arch_supported(engine_id: str, model: str) -> tuple[bool, str, tuple[str, ...]]:
    """Does this engine implement the model's architecture?

    An engine may declare `supported_arch` (seppia implements only qwen4exp and
    inkling2_loop; it reads ANY GGUF, but its kernels are per-architecture). Returns
    (ok, arch, allowed). No declaration, no metadata or an unreadable file never
    blocks - the engine itself stays the judge, this only prevents a confusing crash.
    """
    allowed = tuple(ENGINES.get(engine_id, {}).get("supported_arch") or ())
    if not allowed or diag is None:
        return True, "", allowed
    try:
        arch = (diag.gguf_metadata(model) or {}).get("arch") or ""
    except Exception:  # noqa: BLE001 - unreadable metadata is not a verdict
        return True, "", allowed
    if not arch:
        return True, "", allowed
    return arch in allowed, str(arch), allowed


def _classify_seppia_asset(name: str):
    """seppia ships one self-contained Windows zip per CUDA runtime.

    seppia-windows-x86_64-cu134.zip -> ("bins", "cuda-13.4")
    seppia-windows-x86_64-cu128.zip -> ("bins", "cuda-12.8")
    The plain `seppia-windows-x86_64.zip` duplicates cu128, so it is skipped rather
    than offered twice.
    """
    if not name.endswith(".zip") or "windows" not in name.lower():
        return None
    if "cu134" in name:
        return ("bins", "cuda-13.4")
    if "cu128" in name:
        return ("bins", "cuda-12.8")
    return None


class ContextDialog(QDialog):
    """Pick a context size with an honest memory budget (F3).

    Rows are measured when vram_records.json has that engine|model|ctx launch, estimated from the
    nearest measurement plus a KV slope otherwise, and marked unknown when nothing has been run.
    An estimate is never presented as a measurement.
    """

    def __init__(self, parent, rows: list[dict], total_mb: int):
        super().__init__(parent)
        self.setWindowTitle("Context size and memory")
        self.setMinimumWidth(660)
        self.picked: int | None = None
        self._rows = rows
        lay = QVBoxLayout(self)
        info = QLabel(
            f"GPU total: {total_mb} MB.  Verdicts use our measured VRAM-edge law: "
            f"600+ MB free = fits, 200-600 = tight (the same config swings in speed), "
            f"<200 = spill.  'measured' rows come from real launches of this engine and model; "
            f"'estimate' extrapolates from the nearest measurement with a KV slope; "
            f"'unknown' needs one launch to calibrate.")
        info.setWordWrap(True)
        lay.addWidget(info)
        table = QTableWidget(len(rows), 5)
        table.setHorizontalHeaderLabels(["Context", "Need MB", "Free MB", "Verdict", "Source"])
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.verticalHeader().setVisible(False)
        for r, row in enumerate(rows):
            cells = (f"{row['ctx'] // 1024}K",
                     "-" if row["need_mb"] is None else str(row["need_mb"]),
                     "-" if row["free_mb"] is None else str(row["free_mb"]),
                     row["verdict"], row["source"])
            for c, val in enumerate(cells):
                item = QTableWidgetItem(val)
                if c:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(r, c, item)
        table.resizeColumnsToContents()
        table.selectRow(0)
        lay.addWidget(table)
        self.table = table
        btns = QHBoxLayout()
        use = QPushButton("Use selected context")
        use.clicked.connect(self._use)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        btns.addStretch()
        btns.addWidget(use)
        btns.addWidget(cancel)
        lay.addLayout(btns)

    def _use(self):
        r = self.table.currentRow()
        if 0 <= r < len(self._rows):
            self.picked = self._rows[r]["ctx"]
        self.accept()


class FitDialog(QDialog):
    """Show the F4 plan (numbers + reasoning) and apply it to the parameters."""

    def __init__(self, parent, plan: dict):
        super().__init__(parent)
        self.setWindowTitle("Fit plan")
        self.setMinimumWidth(760)
        self.plan = plan
        lay = QVBoxLayout(self)
        text = QTextEdit()
        text.setReadOnly(True)
        lines = list(plan.get("notes") or [])
        lines.append("")
        lines.append("Resulting parameters:")
        lines.append(plan.get("params") or "")
        if plan.get("ncmoe") is None and plan.get("engine") == "seppia":
            lines.append("")
            lines.append("seppia places experts itself - only the context is meaningful here.")
        text.setPlainText("\n".join(lines))
        text.setMinimumHeight(260)
        lay.addWidget(text)
        btns = QHBoxLayout()
        ok = QPushButton("Apply to parameters")
        ok.setEnabled(bool(plan.get("applies") and plan.get("params")))
        ok.clicked.connect(self.accept)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        btns.addStretch()
        btns.addWidget(ok)
        btns.addWidget(cancel)
        lay.addLayout(btns)


class FieldsDialog(QDialog):
    """F6: edit the modelled flags as fields; everything else stays in the string verbatim."""

    def __init__(self, parent, params: str):
        super().__init__(parent)
        self.setWindowTitle("Launch parameters as fields")
        self.setMinimumWidth(520)
        self.params = params
        self.result_params: str | None = None
        parsed = parse_params(params)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.edits: dict[str, QLineEdit] = {}
        for key, spellings, label in PARAM_FIELDS:
            edit = QLineEdit(str(parsed["fields"].get(key, "")))
            edit.setPlaceholderText("(not set)")
            self.edits[key] = edit
            form.addRow(label, edit)
        lay.addLayout(form)
        if parsed["unknown"]:
            note = QLabel("Preserved verbatim: " + " ".join(parsed["unknown"])[:600])
            note.setWordWrap(True)
            note.setStyleSheet("color: #8b949e;")
            lay.addWidget(note)
        else:
            lay.addWidget(QLabel("No unmodelled flags in the current string."))
        btns = QHBoxLayout()
        ok = QPushButton("Apply to parameters")
        ok.clicked.connect(self._apply)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        btns.addStretch()
        btns.addWidget(ok)
        btns.addWidget(cancel)
        lay.addLayout(btns)

    def _apply(self):
        changes = {}
        before = parse_params(self.params)["fields"]
        for key, edit in self.edits.items():
            val = edit.text().strip()
            if val != str(before.get(key, "")):
                changes[key] = val
        self.result_params = apply_fields(self.params, changes)
        self.accept()


ENGINES = {
    "llama.cpp": {
        "label": "llama.cpp (upstream)",
        "repo": "ggml-org/llama.cpp",
        "api": "https://api.github.com/repos/ggml-org/llama.cpp/releases",
        "versions_dir": SCRIPT_DIR / "llama.cpp" / "versions",
        "classify": _classify_llama_asset,
        "default_params": (
            "-c 98304 -ngl 99 -b 2048 -ub 512 "
            "--kv-unified --cache-type-k q4_0 --cache-type-v q4_0 "
            "-t 5 --flash-attn on --reasoning off "
            "--temp 1.0 --min-p 0.05 --top-p 0.95 --top-k 64"
        ),
    },
    "beellama.cpp": {
        "label": "BeeLlama.cpp (fork — KVarN, precision tail)",
        "repo": "Anbeeld/beellama.cpp",
        "api": "https://api.github.com/repos/Anbeeld/beellama.cpp/releases",
        "versions_dir": SCRIPT_DIR / "beellama.cpp" / "versions",
        "classify": _classify_beellama_asset,
        "default_params": (
            "-c 98304 -ngl 99 -b 2048 -ub 512 "
            "--kv-unified --cache-type-k kvarn5 --cache-type-v kvarn4 "
            "--kv-tail-tokens 1024 "
            "-t 5 --flash-attn on --reasoning off "
            "--temp 1.0 --min-p 0.05 --top-p 0.95 --top-k 64"
        ),
    },
    "ik_llama.cpp": {
        "label": "ik_llama.cpp (fork — IQ4_KT/KS, trellis quants)",
        "repo": "ikawrakow/ik_llama.cpp",
        "api": "https://api.github.com/repos/ikawrakow/ik_llama.cpp/releases",
        "versions_dir": SCRIPT_DIR / "ik_llama.cpp" / "versions",
        "classify": None,
        "manual_build": True,
        "build_script": "build-ikllama.bat",
        "default_params": (
            "-c 98304 -ngl 99 -b 1024 -ub 256 "
            "--cache-type-k q4_0 --cache-type-v q4_0 "
            "-t 5 --flash-attn on --jinja --reasoning auto "
            "--temp 1.0 --min-p 0.05 --top-p 0.95 --top-k 64"
        ),
        # Flags that THIS engine does NOT support — used to detect stale params
        # when loading a saved config that was written by a different engine.
        "incompatible_params": ("--kv-unified", "kvarn", "--kv-tail-tokens",
                                "--spec-draft-n-max", "draft-mtp"),
    },
    "seppia": {
        "label": "seppia (GGUF-native — SealKV, PLE on host, long context)",
        "repo": "sfumato-ai/seppia",
        "api": "https://api.github.com/repos/sfumato-ai/seppia/releases",
        "versions_dir": SCRIPT_DIR / "seppia" / "versions",
        "classify": _classify_seppia_asset,
        "exe_name": "seppia.exe",
        "needs_cudart": False,          # the zip is self-contained (ships cublas/cudart)
        "build_argv": seppia_argv,
        # reads ANY GGUF, but its kernels are per-architecture (measured: it refuses
        # qwen35 with "unsupported architecture 'qwen35'")
        "supported_arch": ("qwen4exp", "inkling2_loop"),
        "default_params": (
            "--quant kv=seal2 --embed-host on --ctx 262144 "
            "--vram-budget 16gb --drafter none "
        
            "--temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --frequency-penalty 0.0 --repeat-penalty 1.0"),
    },
    "ese.cpp": {
        "label": "ESE (Expert Streaming Engine — experimental)",
        "repo": "xero00000/expert-streaming-engine",
        "api": "https://api.github.com/repos/xero00000/expert-streaming-engine/releases",
        "versions_dir": SCRIPT_DIR / "ese.cpp" / "versions",
        "classify": None,
        # No per-engine release zips: ESE ships NSIS/MSI installers. We extract the
        # installer payload by hand and keep only the native llama-server.exe + its
        # bundled CUDA 12 DLLs in ese.cpp/versions/<version>/ (tested: v2.7.0-cuda).
        "manual_install": True,
        "install_hint": (
            "EXPERIMENTAL — manual install/update only. ESE releases are NSIS/MSI installers, "
            "not engine zips. Download ESE-Studio_2.7.0_windows-x64-setup.exe from "
            "https://github.com/xero00000/expert-streaming-engine/releases/tag/v2.7.0, extract it "
            "(7-Zip works), and copy the contents of ese\\build\\bin\\ into "
            "ese.cpp\\versions\\v2.7.0-cuda\\. The package already bundles its CUDA 12 DLLs. "
            "Measured 2026-12-20 on Windows 10 + RTX 4070 Ti SUPER (sm_89): works, but physical "
            "Windows NVIDIA and Ada are outside the author's verified scope. DENSE ONLY on this box: "
            "MoE is not usable here - Qwen4-35B-A3B Q4_K_M fails to load with 'expert file identity "
            "currently requires Linux' (also with --n-cpu-moe 18), and Gemma-4-26B-A4B loads its "
            "expert cache but the first chat request fails with 'sampling error: invalid vector "
            "subscript'. Keep MoE on seppia/beellama; see REVIEW.md section 28."
        ),
        "default_params": (
            "-c 65536 -np 1 -ngl 99 -b 1024 -ub 256 -t 5 -tb 6 -fa on "
            "--cache-type-k q4_0 --cache-type-v q4_0 "
            "--cache-type-k-swa f16 --cache-type-v-swa f16 --swa-compress "
            "-ot \"^token_embd\\.weight=CPU\" --jinja --reasoning auto "
            "--temp 1.0 --min-p 0.0 --top-p 0.95 --top-k 20 --presence-penalty 0.0 --repeat-penalty 1.0 "
            "--no-mmproj-offload"
        ),
        # Flags of other engines that ESE's llama-server.exe rejects (verified against its --help
        # and a failed launch: --no-webui is unknown). Used to reset stale saved params.
        "incompatible_params": (
            "--kv-unified", "kvarn", "--kv-tail-tokens", "--spec-draft-n-max", "draft-mtp",
            "--no-webui", "--embed-host", "--vram-budget", "--drafter", "--quant",
        ),
    },

}


DEFAULT_ENGINE = "llama.cpp"
ENGINES[DEFAULT_ENGINE]["versions_dir"].mkdir(parents=True, exist_ok=True)
ENGINES["beellama.cpp"]["versions_dir"].mkdir(parents=True, exist_ok=True)
ENGINES["ik_llama.cpp"]["versions_dir"].mkdir(parents=True, exist_ok=True)
ENGINES["ese.cpp"]["versions_dir"].mkdir(parents=True, exist_ok=True)

# Backward-compatible aliases
VERSIONS_DIR = ENGINES["llama.cpp"]["versions_dir"]


def get_installed_versions(versions_dir: Path, active_path: str | None = None,
                           exe_name: str = "llama-server.exe") -> list[dict]:
    versions = []
    if not versions_dir.exists():
        return versions
    for d in sorted(versions_dir.iterdir(), reverse=True):
        if d.is_dir():
            exe = d / exe_name
            if not exe.exists():
                for sub in d.iterdir():
                    if sub.is_dir():
                        exe = sub / exe_name
                        if exe.exists():
                            break
            exe_str = str(exe) if exe.exists() else None
            is_active = False
            if active_path and exe_str:
                is_active = active_path == exe_str
            elif not active_path and LLAMA_SERVER:
                is_active = str(LLAMA_SERVER).startswith(str(d))
            manifest = read_freeweights_manifest(d)
            if manifest is None and exe.exists():
                manifest = read_freeweights_manifest(exe.parent)
            versions.append({
                "name": d.name,
                "path": exe_str,
                "dir": str(d),
                "active": is_active,
                "freeweights": manifest,
            })
    return versions


# Per-engine default launch params live in ENGINES[...]["default_params"].
# The upstream llama.cpp default is retained below for reference / CLI reuse.
DEFAULT_PARAMS = ENGINES["llama.cpp"]["default_params"]

HOST = "127.0.0.1"
PORT = "8888"


def load_history() -> list[str]:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return []


def save_history(model_path: str, history: list[str]):
    if model_path in history:
        history.remove(model_path)
    history.insert(0, model_path)
    history = history[:20]
    HISTORY_FILE.write_text(json.dumps(history, ensure_ascii=False), encoding="utf-8")


def load_config() -> dict:
    if CONFIG_FILE.exists():
        try:
            return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_config(cfg: dict):
    CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def load_presets() -> dict:
    if PRESETS_FILE.exists():
        try:
            return json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_presets(presets: dict):
    PRESETS_FILE.write_text(json.dumps(presets, ensure_ascii=False, indent=2), encoding="utf-8")


# ── VRAM records (measured per model+engine+ctx) ─────────────────────────

VRAM_RESERVE_MB = 512   # green level: free >= need + this; yellow otherwise
VRAM_BUF_EST_MB = 2048  # fallback: compute buffer + KV slack when unmeasured






# Every flag a server accepts for the context. One regex so the record key, the planner and
# the field editor can never disagree about what "the context" is.






def estimate_need_mb(model_path: str) -> int:
    """Fallback 'how much VRAM this model wants' when nothing is measured yet.

    Weights file size + slack. Crude (ignores per-arch KV math), so it is
    always labelled 'estimate' in the UI and is replaced by the first real
    measurement (PDH before/after model load) on the next launch.
    """
    try:
        gguf_mb = os.path.getsize(model_path) // (1024 * 1024)
        return gguf_mb + VRAM_BUF_EST_MB
    except Exception:
        return 0


def plausible_vram_delta(used_mb: int, model_path: str) -> bool:
    """Sanity bounds for a measured load delta (baseline → post-load).

    Another process can allocate or free VRAM inside that window, and the result
    is written to vram_records.json permanently — where a *measured* value is
    what makes the guard show its red modal on every later launch of that model
    (Audit.md F-09). A delta larger than 3x the weights + 8 GB is not a load.
    """
    if used_mb < 64:
        return False
    try:
        weights_mb = os.path.getsize(model_path) // (1024 * 1024)
    except OSError:
        return True  # unknown file size: only the floor applies
    return used_mb <= weights_mb * 3 + 8192


# ── Model library (GGUF discovery under a user-chosen root) ──────────────
#
# Design (agreed): NO hardcoded paths. The root is a config key; first use
# asks via the native directory dialog. The scan is a recursive *.gguf walk
# cached in launcher_config.json (machine-local, gitignored); opening the
# dialog validates cache entries by size+mtime (new files appear as
# "unindexed", vanished files are dropped) so a fresh download shows up
# without a manual rescan. "Rescan" rewalks the tree AND reads GGUF headers
# (arch/name/ctx/blocks — bounded read, ~1 ms/file warm) into the cache.

LIB_DEFAULT_CANDIDATES = [Path.home() / "Ai" / "Models", Path.home() / "models",
                          Path.home() / ".cache" / "lm-studio" / "models"]

# Filename token → library tag. A COMPANION draft is a separate smaller
# "mtp-*" file next to the main model; a main model merely NAMED "*-MTP"
# (e.g. Qwen3.8 MTP-tuned, ~14 GB) is NOT a draft — don't tag by suffix.
_LIB_TAG_PATTERNS = [
    ("mmproj", "projector"),
    ("mtp-", "draft"),      # leading: companion draft file
    ("draft", "draft"),
]


def library_tags(filename: str) -> list[str]:
    low = filename.lower()
    return [tag for tok, tag in _LIB_TAG_PATTERNS if tok in low]


def library_moe_from_cache(meta: dict | None) -> bool:
    """MoE flag from cached GGUF meta (size_label '26B-A4B' / expert_count)."""
    return bool(meta and meta.get("moe"))


# Name-only MoE hint for files the cache has not indexed yet. Mirrors the
# metadata rule ("NNB-AxB" = total-active params) so a freshly downloaded MoE
# shows ⚫ instead of a red "doesn't fit" dot during the window before Rescan.
_LIB_MOE_NAME_RE = re.compile(r"\d+(?:\.\d+)?[BbMm]-A\d+(?:\.\d+)?[BbMm]", re.IGNORECASE)


def library_moe_from_name(filename: str) -> bool:
    return bool(_LIB_MOE_NAME_RE.search(filename or ""))














def library_root_from_cfg(cfg: dict) -> str | None:
    """Configured root, or None when unset/missing — caller prompts."""
    r = cfg.get("model_root")
    if r and Path(r).is_dir():
        return r
    return None




def _under(path, root) -> bool:
    """True when `path` lives inside `root`, whatever the separator style.

    QFileDialog returns 'G:/Ai' while the scan cache stores 'G:\\Ai\\...' — the
    cache check used a raw startswith() and therefore never matched, so every
    Library open re-scanned and re-read all headers (Audit.md F-05).
    """
    return Path(_norm_path(path)).is_relative_to(Path(_norm_path(root)))


def load_library_cache(cfg: dict) -> dict:
    lib = cfg.get("library")
    return lib if isinstance(lib, dict) else {}


# Fit classification shared by the dialog and (later) other consumers.
# Mirrors _vram_guard semantics but without the modal machinery.
def fit_class(need_mb: int, free_mb: int | None) -> str:
    """'green' | 'yellow' | 'red' | 'none' — same thresholds as the guard."""
    if free_mb is None or need_mb <= 0:
        return "none"
    if free_mb >= need_mb + VRAM_RESERVE_MB:
        return "green"
    if free_mb >= need_mb:
        return "yellow"
    return "red"


def library_entry_need_mb(entry: dict, records: dict, lib: dict | None = None,
                          path: str | None = None) -> int:
    """Best-known VRAM need for a library entry: measured record for the
    matching basename (max across engines/ctx — an overview figure), else
    file size + CALIBRATED overhead. The old flat +2 GB buffer painted every
    13-14 GB dense model red on a 16 GB card even though they launch fine;
    the overhead is now derived from our own measured records
    (footprint − file size), falling back to VRAM_BUF_EST_MB when no
    calibration exists. The launch-time guard still uses the exact
    engine|model|ctx key; this is only for the list's fit dots.
    NOTE: `path` must be passed explicitly (the cache stores it as the
    DICT KEY, not as an entry field — entry.get('path') is empty)."""
    base = os.path.basename(path or entry.get("path", ""))
    best = 0
    for key, rec in records.items():
        parts = key.split("|")
        if len(parts) == 3 and parts[1].lower() == base.lower():
            mb = rec.get("mb", 0) if isinstance(rec, dict) else 0
            if mb > best:
                best = mb
    if best:
        return best
    size_mb = entry.get("size", 0) // (1024 * 1024)
    arch = (entry.get("meta") or {}).get("arch")
    return size_mb + _dense_overhead_mb(records, lib, str(arch) if arch else None)


def _dense_overhead_mb(records: dict, lib: dict | None = None,
                       arch: str | None = None) -> int:
    """KV+compute overhead, calibrated from measured records:
    overhead = recorded footprint − file size, averaged over records whose
    file size is known (from the library cache, matched by basename).
    Measured example on this box: 15420 MB footprint − 13824 MB file =
    1596 MB for 96K ctx q4_0 KV (24-27B class). No records → flat buffer.

    Records of the same architecture are preferred when they exist (the spread
    across this box's three dense records is already 1.8x), but the global
    average stays the fallback, so no model can get a *worse* estimate than
    before. MoE records never enter either pool: their file exceeds their
    footprint, which is exactly what excludes them.
    """
    if not records:
        return VRAM_BUF_EST_MB
    sizes: dict[str, int] = {}
    archs: dict[str, str] = {}
    if lib:
        for p, v in lib.items():
            if isinstance(v, dict):
                base = os.path.basename(p).lower()
                sizes[base] = v.get("size", 0) // (1024 * 1024)
                a = (v.get("meta") or {}).get("arch")
                if a:
                    archs[base] = str(a)
    overs: list[int] = []
    same_arch: list[int] = []
    for key, rec in records.items():
        parts = key.split("|")
        if len(parts) != 3 or not isinstance(rec, dict):
            continue
        fmb = sizes.get(parts[1].lower())
        if not fmb:
            continue
        mb = rec.get("mb", 0)
        # Only footprints larger than the file are a KV+compute overhead; a MoE
        # model's file is bigger than its footprint and is excluded here.
        if mb > fmb:
            overs.append(mb - fmb)
            if arch and archs.get(parts[1].lower()) == arch:
                same_arch.append(mb - fmb)
    chosen = same_arch or overs
    if not chosen:
        return VRAM_BUF_EST_MB
    return int(sum(chosen) / len(chosen))


# --- Dark theme stylesheet ---
DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #1e1e1e;
    color: #d4d4d4;
    font-family: Consolas, monospace;
    font-size: 10pt;
}
QGroupBox {
    border: 1px solid #333;
    border-radius: 4px;
    margin-top: 10px;
    padding-top: 14px;
    font-weight: bold;
    color: #569cd6;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}
QLineEdit {
    background-color: #2d2d2d;
    color: #d4d4d4;
    border: 1px solid #333;
    border-radius: 3px;
    padding: 4px 6px;
    font-family: Consolas, monospace;
    font-size: 10pt;
}
QLineEdit:read-only {
    color: #aaa;
}
QTextEdit {
    background-color: #2d2d2d;
    color: #d4d4d4;
    border: 1px solid #333;
    border-radius: 3px;
    font-family: Consolas, monospace;
}
QTextEdit#logView {
    background-color: #1e1e1e;
    color: #cccccc;
}
QPlainTextEdit {
    background-color: #1e1e1e;
    color: #cccccc;
    border: 1px solid #333;
    border-radius: 3px;
    padding: 6px;
    font-family: Consolas, monospace;
    font-size: 9pt;
}
QComboBox {
    background-color: #2d2d2d;
    color: #d4d4d4;
    border: 1px solid #333;
    border-radius: 3px;
    padding: 4px 8px;
    font-family: Consolas, monospace;
    font-size: 9pt;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #2d2d2d;
    color: #d4d4d4;
    selection-background-color: #094771;
    border: 1px solid #333;
}
QPushButton {
    background-color: #333;
    color: #d4d4d4;
    border: 1px solid #444;
    border-radius: 3px;
    padding: 5px 12px;
    font-family: Consolas, monospace;
    font-size: 9pt;
}
QPushButton:hover {
    background-color: #444;
}
QPushButton:pressed {
    background-color: #555;
}
QPushButton:disabled {
    color: #666;
    background-color: #2a2a2a;
}
QPushButton#startBtn {
    background-color: #2ea043;
    color: white;
    font-size: 11pt;
    font-weight: bold;
    padding: 6px 20px;
}
QPushButton#startBtn:hover {
    background-color: #3fb950;
}
QPushButton#stopBtn {
    background-color: #da3633;
    color: white;
    font-size: 11pt;
    font-weight: bold;
    padding: 6px 20px;
}
QPushButton#stopBtn:hover {
    background-color: #f85149;
}
QPushButton#browseBtn {
    background-color: #0e639c;
    color: white;
    font-weight: bold;
}
QPushButton#browseBtn:hover {
    background-color: #1177bb;
}
QPushButton#downloadBtn {
    background-color: #2ea043;
    color: white;
}
QPushButton#activateBtn {
    background-color: #8957e5;
    color: white;
}
QPushButton#deleteBtn {
    background-color: #da3633;
    color: white;
}
QListWidget {
    background-color: #2d2d2d;
    color: #d4d4d4;
    border: 1px solid #333;
    border-radius: 3px;
    font-family: Consolas, monospace;
    font-size: 9pt;
}
QListWidget::item:selected {
    background-color: #094771;
    color: white;
}
QCheckBox {
    color: #888;
    spacing: 6px;
}
QCheckBox::indicator {
    width: 14px;
    height: 14px;
}
QLabel {
    color: #888;
}
QLabel#statusLabel {
    font-weight: bold;
    font-size: 10pt;
}
QLabel#previewLabel {
    background-color: #2d2d2d;
    color: #6a9955;
    font-size: 8pt;
    padding: 6px;
    border: 1px solid #333;
    border-radius: 3px;
}
QLabel#infoLabel {
    font-size: 8pt;
}
"""


_FIT_DOT = {"green": "\U0001F7E2", "yellow": "\U0001F7E1", "red": "\U0001F534", "none": "\u26AA"}


class ModelLibraryDialog(QDialog):
    """Pick a GGUF from the model library: search, metadata columns, fit dot.

    Data flow: cfg["library"] cache (path→{size,mtime,meta}) is validated
    against disk on open (cheap stat); missing files drop out, new files
    appear with a "(unindexed)" marker until Rescan reads their headers.
    """

    def __init__(self, cfg: dict, records: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Model Library")
        self.resize(980, 560)
        self.cfg = cfg
        self.records = records
        self.selected_path: str | None = None

        self.root_lbl = QLabel()
        self.search_ed = QLineEdit()
        self.search_ed.setPlaceholderText("Filter by name...")
        self.search_ed.textChanged.connect(self._refill)

        self.hf_cb = QCheckBox("Include HF cache")
        self.hf_cb.setToolTip("Hugging Face hub snapshots contain standard GGUFs; they are listed "
                              "in place, never copied or converted.")
        self.hf_cb.setChecked(bool(cfg.get("library_include_hf", True)))
        self.hf_cb.toggled.connect(self._on_hf_toggled)

        self.list_w = QListWidget()
        self.list_w.itemDoubleClicked.connect(self._pick)

        self.meta_lbl = QLabel("")  # detail line under the list
        self.meta_lbl.setObjectName("infoLabel")
        self.meta_lbl.setWordWrap(True)

        root_btn = QPushButton(" Change Root... ")
        root_btn.clicked.connect(self._change_root)
        rescan_btn = QPushButton(" Rescan ")
        rescan_btn.clicked.connect(self._rescan)
        ok_btn = QPushButton(" Use Model ")
        ok_btn.setObjectName("activateBtn")
        ok_btn.clicked.connect(self._pick)
        cancel_btn = QPushButton(" Close ")
        cancel_btn.clicked.connect(self.reject)

        btns = QHBoxLayout()
        btns.addStretch()
        btns.addWidget(rescan_btn)
        btns.addWidget(root_btn)
        btns.addWidget(ok_btn)
        btns.addWidget(cancel_btn)

        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Root:"))
        top.addWidget(self.root_lbl, 1)
        top.addWidget(self.hf_cb)
        lay.addLayout(top)
        lay.addWidget(self.search_ed)
        lay.addWidget(self.list_w, 1)
        lay.addWidget(self.meta_lbl)
        lay.addLayout(btns)

        self._entries: list[dict] = []
        self._visible: list[dict] = []      # what the widget actually shows (F-01)
        self._scan_cache: dict[str, dict] | None = None   # per-open caches (F-05)
        self._library_cache: dict | None = None
        self._snapshot: dict | None = None
        self._snapshot_taken = False
        self._refresh_root_label()
        self._load_or_ask_root(first=True)

    # ── data ──────────────────────────────────────────────────────

    def _visible_entries(self) -> list[dict]:
        """Cache entries still present on disk (size/mtime drift → stale meta
        is kept but the entry stays; vanished files are dropped) + unindexed
        on-disk files, all sorted by name."""
        cache = self._cached_library()
        by_path = dict(self._cached_scan())      # copy: entries are popped below
        out: list[dict] = []
        for path, cached in cache.items():
            disk = by_path.pop(path, None)
            if disk is None:
                continue  # file gone
            entry = dict(disk)
            entry["meta"] = cached.get("meta") if isinstance(cached.get("meta"), dict) else None
            entry["stale"] = (disk.get("size") != cached.get("size")
                              or disk.get("mtime") != cached.get("mtime"))
            out.append(entry)
        for path, disk in by_path.items():  # not in cache yet
            entry = dict(disk)
            entry["meta"] = None
            entry["stale"] = True  # unindexed
            out.append(entry)
        out.sort(key=lambda e: os.path.basename(e["path"]).lower())
        return out

    def _cached_scan(self) -> dict[str, dict]:
        """The rglob walk, done once per dialog open instead of per keystroke."""
        if self._scan_cache is None:
            self._scan_cache = {e.get("path"): e for e in
                                library_entries(Path(self.root),
                                                include_hf=self.hf_cb.isChecked())}
        return self._scan_cache

    def _cached_library(self) -> dict:
        """The cfg library cache, read once per dialog open."""
        if self._library_cache is None:
            self._library_cache = load_library_cache(self.cfg)
        return self._library_cache

    def _on_hf_toggled(self, on: bool):
        try:
            self.cfg["library_include_hf"] = bool(on)
            save_config(self.cfg)
        except Exception:  # noqa: BLE001 - a preference write must never break the dialog
            pass
        self._invalidate()
        self._refill()

    def _invalidate(self):
        """Drop the per-open caches (root changed, or an explicit Rescan)."""
        self._scan_cache = None
        self._library_cache = None
        self._snapshot = None
        self._snapshot_taken = False

    def _current_snapshot(self):
        """VRAM numbers for the fit dots — queried at most once per dialog open.

        A PDH + DXGI snapshot per keystroke was the other half of F-05: 0.06 s
        warm / 0.91 s cold, on every character typed into the filter box.
        """
        if not self._snapshot_taken:
            self._snapshot_taken = True
            if diag is not None:
                snap = diag.vram_snapshot()
                if snap.get("ok"):
                    self._snapshot = snap
        return self._snapshot

    def _refill(self):
        self._entries = self._visible_entries()
        snap = self._current_snapshot()
        free_mb = snap.get("free_mb") if snap else None
        total_mb = snap.get("total_mb") if snap else None
        # "Ceiling" = total − fixed floor (GPU kernel/driver reservation).
        # Live free includes dwm/chrome, which WDDM evicts to shared memory
        # when llama.cpp allocates — measuring dots against live free marked
        # models red that launch fine in practice. The floor (600 MB) is the
        # non-evictable part (driver surfaces, OS). Measured floor evidence:
        # IQ4_XS footprint 15420 MB on 16063 MB total ran without spill.
        ceiling_mb = (total_mb - 600) if total_mb else free_mb
        needle = self.search_ed.text().strip().lower()
        self.list_w.clear()
        # The widget shows a SUBSET of self._entries while filtering, so the rows
        # and the data must be indexed by the SAME list (Audit.md F-01: with a
        # filter active, clicking a row loaded a different model).
        self._visible = []
        for e in self._entries:
            base = os.path.basename(e["path"])
            label = (f"[HF] {e.get('repo', '')}/{base}" if e.get("source") == "hf" else base)
            if needle and needle not in base.lower() and needle not in label.lower():
                continue
            self._visible.append(e)
            need = library_entry_need_mb(e, self.records, load_library_cache(self.cfg),
                                         path=e.get("path"))
            tags = library_tags(base)
            tag_s = " ".join(f"[{t}]" for t in tags)
            meta = e.get("meta") or {}
            unindexed = bool(e.get("stale")) and not meta
            is_moe = library_moe_from_cache(meta) or (
                unindexed and library_moe_from_name(base))
            if is_moe:
                # MoE fit is a different question (runs via expert offload),
                # not "does the file fit" — mark with ⚫ instead of a lie.
                dot = "\u26AB"
                bits = [dot, tag_s, "[MoE offload]"] if tag_s else [dot, "[MoE offload]"]
            elif unindexed:
                # No header read yet: an estimate cannot honestly call it red.
                # Neutral dot until Rescan indexes the file (a 14.5 GB MoE used
                # to show 🔴 here, the exact false-negative the library exists
                # to avoid).
                dot = _FIT_DOT["none"]
                bits = [dot, tag_s] if tag_s else [dot]
            else:
                dot = _FIT_DOT[fit_class(need, ceiling_mb)]
                bits = [dot, tag_s] if tag_s else [dot]
            if meta.get("arch"):
                bits.append(str(meta.get("arch")))
            size_gb = e["size"] / (1024 ** 3)
            bits.append(f"{size_gb:.1f} GB")
            if e.get("stale") and not meta:
                bits.append("(unindexed)")
            self.list_w.addItem("  ".join(bits) + "  " + label)
        self.list_w.setCurrentRow(0)
        if total_mb:
            self.meta_lbl.setText(f"{len(self._entries)} models — GPU free {free_mb} of {total_mb} MB")
        else:
            self.meta_lbl.setText(f"{len(self._entries)} models — GPU status unknown")

    # ── actions ───────────────────────────────────────────────────

    def _refresh_root_label(self):
        r = self.cfg.get("model_root") or "(not set)"
        self.root_lbl.setText(str(r))

    def _load_or_ask_root(self, first=False):
        r = library_root_from_cfg(self.cfg)
        if r is None:
            cand = next((str(c) for c in LIB_DEFAULT_CANDIDATES if c.is_dir()), None)
            dlg = QFileDialog(self, "Choose model library root", cand or str(Path.home()))
            dlg.setFileMode(QFileDialog.FileMode.Directory)
            if not dlg.exec():
                if first:
                    self.reject()
                return
            chosen = dlg.selectedFiles()
            if not chosen:
                if first:
                    self.reject()
                return
            # Normalise once, on the way in: QFileDialog returns 'G:/Ai' while
            # the scan cache stores backslash paths (Audit.md F-05).
            self.cfg["model_root"] = str(Path(chosen[0]).resolve())
            save_config(self.cfg)
            self._invalidate()
        self._refresh_root_label()
        self._ensure_scan()
        # _ensure_scan() only re-scans a cold/foreign cache, so the list must be
        # built from the (now verified) cache here too. Previously the separator
        # bug forced a rescan on every open, which called _refill() as a side
        # effect — fixing F-05 exposed the missing call (empty dialog).
        self._refill()

    def _change_root(self):
        dlg = QFileDialog(self, "Choose model library root", self.root or str(Path.home()))
        dlg.setFileMode(QFileDialog.FileMode.Directory)
        if not dlg.exec():
            return
        chosen = dlg.selectedFiles()
        if not chosen:
            return
        self.cfg["model_root"] = str(Path(chosen[0]).resolve())
        save_config(self.cfg)
        self._invalidate()
        self._refresh_root_label()
        self._ensure_scan()
        self._refill()

    def _ensure_scan(self):
        """First open: if the cache has NO indexed entries under the current
        root, do the full scan now. A cache with only foreign/leftover
        entries (e.g. from e2e tests under another tree) must not suppress
        the initial header scan for the user's real library."""
        if not self.root:
            return
        lib = load_library_cache(self.cfg)
        indexed = sum(1 for path, v in lib.items()
                      if v.get("meta") and _under(path, self.root))
        if indexed == 0:
            self._rescan()

    @property
    def root(self) -> str | None:
        return library_root_from_cfg(self.cfg)

    def _rescan(self):
        if not self.root:
            return
        self._invalidate()
        self.meta_lbl.setText("Scanning...")
        QApplication.processEvents()
        entries = library_entries(Path(self.root), include_hf=self.hf_cb.isChecked())
        lib: dict[str, dict] = {}
        for e in entries:
            meta = None
            if diag is not None:
                meta = diag.gguf_metadata(e["path"])
                meta = {k: meta[k] for k in ("arch", "name", "ctx", "blocks", "quant", "moe")
                        if meta.get(k) is not None} or None
            lib[e["path"]] = {"size": e["size"], "mtime": e["mtime"], "meta": meta}
        self.cfg["library"] = lib
        save_config(self.cfg)
        # Reuse this walk and this cache for the dialog's lifetime: re-walking on
        # every keystroke was half of F-05.
        self._scan_cache = {e["path"]: e for e in entries}
        self._library_cache = lib
        self._refill()

    def _pick(self):
        row = self.list_w.currentRow()
        if row < 0 or row >= len(self._visible):
            return
        self.selected_path = self._visible[row]["path"]
        self.accept()


class LLMLauncher(QMainWindow):
    _log_signal = pyqtSignal(str)
    _set_status_signal = pyqtSignal(str)
    _set_progress_signal = pyqtSignal(str)
    _show_updates_signal = pyqtSignal(list)
    _refresh_versions_signal = pyqtSignal()
    _on_exit_signal = pyqtSignal()
    _health_signal = pyqtSignal(str)
    _vram_loaded_signal = pyqtSignal(str, str, str)  # engine_id, model, params

    def __init__(self):
        super().__init__()
        self.setWindowTitle("EngineBay — LLM Launcher")
        self.setMinimumSize(700, 500)
        self.resize(820, 850)

        self.process: subprocess.Popen | None = None
        self.monitoring = False
        self.history = load_history()
        self.cfg = load_config()
        self.presets = load_presets()
        self.log_file = None
        self.installed_versions: list[dict] = []
        self.vram_baseline_mb: int | None = None  # used VRAM before launch (PDH)
        self._server_ready = False                 # got "listening on" this launch
        self._server_busy = False                  # a request is in flight (log-tracked)
        self._stopping = False                     # Stop worker is draining/killing the child
        self._launch_model: str | None = None      # for post-load VRAM recording
        self._launch_params: str | None = None
        self._launch_engine: str | None = None
        self._launch_decensor: tuple[bool, float] | None = None
        self._decensor_confirm_shown = False

        self._log_signal.connect(self._log)
        self._set_status_signal.connect(self._set_status)
        self._show_updates_signal.connect(self._show_updates)
        self._refresh_versions_signal.connect(self._refresh_versions_list)
        self._on_exit_signal.connect(self._on_process_exit)
        self._health_signal.connect(self._set_status)
        self._vram_loaded_signal.connect(self._on_model_loaded)

        self._build_ui()

        self._set_progress_signal.connect(self.dl_progress_label.setText)

        self._ensure_provider()
        self._load_saved_state()
        self._ensure_dsh_provider()
        self._start_health_monitor()

    def _ensure_provider(self):
        if not HERMES_CONFIG:
            self._log("Hermes not found - provider not registered")
            return

        try:
            content = HERMES_CONFIG.read_text(encoding="utf-8")
        except Exception as e:
            self._log(f"Cannot read {HERMES_CONFIG}: {e}")
            return

        if "local-llama:" in content:
            self._log(f"Hermes provider found: {HERMES_HOME}")
            return

        # No marker probing here: the insertion below is anchored at the
        # top-level key and reports failure itself.

        provider_block = """\
  local-llama:
    base_url: http://127.0.0.1:8888/v1
    api_key: not-needed
    models:
    - Local Model"""

        new_content = _insert_after_top_level_key(content, "providers", provider_block)
        if new_content is None:
            self._log("providers section not found in config.yaml - not modified")
            return

        # Register the provider as a fallback too, once.
        if "  - local-llama" not in new_content:
            with_fallback = _insert_after_top_level_key(
                new_content, "fallback_providers", "  - local-llama")
            if with_fallback is not None:
                new_content = with_fallback

        if _yaml_ok(new_content) is False:
            self._log(f"Refusing to write {HERMES_CONFIG}: result is not valid YAML")
            return
        backup = _backup_user_file(HERMES_CONFIG)
        try:
            HERMES_CONFIG.write_text(new_content, encoding="utf-8")
            self._log(f"Provider local-llama added to {HERMES_CONFIG}"
                      + (f" (backup {backup.name})" if backup else ""))
        except Exception as e:
            self._log(f"Cannot write config: {e}")

    def _ensure_dsh_provider(self):
        """Ensure DeepSeek Harness settings.yaml carries a local_llama provider
        pointing at this server. Updates the baseURL port in place when the block
        exists; inserts a fresh block under llm-pi-ai.providers when missing.
        Only the local_llama block is touched — other providers stay intact."""
        if not DSH_SETTINGS:
            self._log("DeepSeek Harness settings.yaml not found - provider not registered")
            return
        port = self.port_entry.text().strip() or PORT
        host = self.host_entry.text().strip() or HOST
        try:
            content = DSH_SETTINGS.read_text(encoding="utf-8")
        except Exception as e:
            self._log(f"Cannot read {DSH_SETTINGS}: {e}")
            return
        new_content, created = _dsh_upsert_local_llama(content, host, port)
        if new_content == content:
            return
        if _yaml_ok(new_content) is False:
            self._log(f"Refusing to write {DSH_SETTINGS}: result is not valid YAML")
            return
        backup = _backup_user_file(DSH_SETTINGS)
        try:
            DSH_SETTINGS.write_text(new_content, encoding="utf-8")
            if created:
                self._log(f"DSH: provider local_llama added ({host}:{port})")
            else:
                self._log(f"DSH: local_llama port -> {port}")
            if backup:
                self._log(f"DSH: backup {backup.name}")
        except Exception as e:
            self._log(f"Cannot write {DSH_SETTINGS}: {e}")

    # ── UI ──────────────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(10, 6, 10, 10)
        main_layout.setSpacing(4)

        # ── Status bar (auto-discovery info) ──
        if HERMES_HOME and LLAMA_SERVER:
            info_text = f"Hermes: {HERMES_HOME}  |  llama-server: {LLAMA_SERVER.name}"
            info_color = "#3fb950"
        elif HERMES_HOME:
            info_text = f"Hermes: {HERMES_HOME}  |  llama-server: NOT FOUND"
            info_color = "#d29922"
        elif LLAMA_SERVER:
            info_text = f"Hermes: NOT FOUND  |  llama-server: {LLAMA_SERVER.name}"
            info_color = "#d29922"
        else:
            info_text = "Hermes: NOT FOUND  |  llama-server: NOT FOUND"
            info_color = "#da3633"

        info_label = QLabel(info_text)
        info_label.setObjectName("infoLabel")
        info_label.setStyleSheet(f"color: {info_color}; font-size: 8pt;")
        main_layout.addWidget(info_label)

        # ── Model selector ──
        grp_model = QGroupBox("Model")
        grp_model_layout = QHBoxLayout(grp_model)

        self.model_entry = QLineEdit()
        self.model_entry.setPlaceholderText("Path to GGUF model...")
        grp_model_layout.addWidget(self.model_entry, 1)

        self.recent_btn = QPushButton(" \u25be ")
        self.recent_btn.setFixedWidth(36)
        self.recent_btn.clicked.connect(self._show_recent)
        grp_model_layout.addWidget(self.recent_btn)

        browse_model_btn = QPushButton(" Browse... ")
        browse_model_btn.setObjectName("browseBtn")
        browse_model_btn.clicked.connect(self._browse_model)
        grp_model_layout.addWidget(browse_model_btn)

        lib_btn = QPushButton(" Library ")
        lib_btn.clicked.connect(self._open_library)
        grp_model_layout.addWidget(lib_btn)

        main_layout.addWidget(grp_model)

        # ── Server binary ──
        grp_bin = QGroupBox("llama-server")
        grp_bin_layout = QHBoxLayout(grp_bin)

        self.bin_entry = QLineEdit()
        self.bin_entry.setPlaceholderText("Path to llama-server.exe...")
        grp_bin_layout.addWidget(self.bin_entry, 1)

        browse_bin_btn = QPushButton(" ... ")
        browse_bin_btn.clicked.connect(self._browse_binary)
        grp_bin_layout.addWidget(browse_bin_btn)

        main_layout.addWidget(grp_bin)

        # ── Host / Port ──
        net_layout = QHBoxLayout()
        net_layout.setSpacing(8)

        host_lbl = QLabel("Host:")
        net_layout.addWidget(host_lbl)
        self.host_entry = QLineEdit(HOST)
        self.host_entry.setFixedWidth(150)
        net_layout.addWidget(self.host_entry)

        port_lbl = QLabel("Port:")
        net_layout.addWidget(port_lbl)
        self.port_entry = QLineEdit(PORT)
        self.port_entry.setFixedWidth(80)
        net_layout.addWidget(self.port_entry)

        net_layout.addStretch()
        main_layout.addLayout(net_layout)

        # Warmup: park the agent's standard prefix in the engine's prompt cache after launch.
        warm_layout = QHBoxLayout()
        self.warm_cb = QCheckBox("Warm agent prefix after launch")
        self.warm_cb.setToolTip(
            "Once the server is online, send the prefix below one time (max 1 token).\n"
            "llama.cpp keeps it in --cache-ram, so the first real request with the same\n"
            "system+tools prefix reuses it instead of prefilling again. Empty text = off.")
        self.warm_cb.setChecked(bool(self.cfg.get(
            "warmup_on", bool(str(self.cfg.get("warmup_text", "")).strip()))))
        warm_layout.addWidget(self.warm_cb)
        self.warm_entry = QLineEdit(str(self.cfg.get("warmup_text", "")))
        self.warm_entry.setPlaceholderText(
            "agent system + tools prefix text (paste once; kept in the launcher config)")
        warm_layout.addWidget(self.warm_entry, 1)
        main_layout.addLayout(warm_layout)
        self.warm_cb.toggled.connect(self._save_warmup_cfg)
        self.warm_entry.editingFinished.connect(self._save_warmup_cfg)

        # ── Presets ──
        preset_layout = QHBoxLayout()
        preset_layout.setSpacing(6)

        preset_lbl = QLabel("Preset:")
        preset_layout.addWidget(preset_lbl)

        self.preset_combo = QComboBox()
        self.preset_combo.currentTextChanged.connect(self._on_preset_selected)
        self._refresh_preset_menu()  # populates items WITH per-preset tooltips
        preset_layout.addWidget(self.preset_combo, 1)

        save_preset_btn = QPushButton("\U0001f4be")
        save_preset_btn.setFixedWidth(36)
        save_preset_btn.clicked.connect(self._save_preset)
        preset_layout.addWidget(save_preset_btn)

        delete_preset_btn = QPushButton("\U0001f5d1")
        delete_preset_btn.setFixedWidth(36)
        delete_preset_btn.clicked.connect(self._delete_preset)
        preset_layout.addWidget(delete_preset_btn)

        main_layout.addLayout(preset_layout)

        # ── Launch params ──
        grp_params = QGroupBox("Launch Parameters")
        grp_params_layout = QHBoxLayout(grp_params)

        self.params_text = QTextEdit()
        self.params_text.setPlainText(ENGINES[DEFAULT_ENGINE]["default_params"])
        self.params_text.setMaximumHeight(90)
        self.params_text.textChanged.connect(self._on_params_changed)
        grp_params_layout.addWidget(self.params_text, 1)

        paste_btn = QPushButton("\U0001f4cb")
        paste_btn.setFixedWidth(36)
        fields_btn = QPushButton("Fields...")
        fields_btn.setToolTip("Edit the modelled flags as fields; unmodelled flags stay verbatim")
        fields_btn.clicked.connect(self._open_fields)
        grp_params_layout.addWidget(fields_btn)

        paste_btn.clicked.connect(self._paste_params)
        grp_params_layout.addWidget(paste_btn)

        fit_btn = QPushButton("Fit...")
        fit_btn.setToolTip("Plan --n-cpu-moe / -b / -ub for the current context from the real "
                           "tensor layout and our measured VRAM-edge law")
        fit_btn.clicked.connect(self._open_fit_planner)
        grp_params_layout.addWidget(fit_btn)

        ctx_btn = QPushButton("Context...")
        ctx_btn.setToolTip("Pick a context size with a VRAM estimate from real launches")
        ctx_btn.clicked.connect(self._open_context_picker)
        grp_params_layout.addWidget(ctx_btn)

        main_layout.addWidget(grp_params)

        # ── Engine / versions ──
        grp_versions = QGroupBox("Engine / llama-server Versions")
        grp_versions_layout = QVBoxLayout(grp_versions)

        engine_row = QHBoxLayout()
        engine_lbl = QLabel("Engine:")
        engine_row.addWidget(engine_lbl)
        self.engine_combo = QComboBox()
        for eid, eng in ENGINES.items():
            self.engine_combo.addItem(eng["label"], eid)
            self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
            engine_row.addWidget(self.engine_combo, 1)

            # freeweights is offered only when the active llama.cpp binary actually
            # supports --decensor. The whole cluster is hidden otherwise (no disabled ghost).
            self.decensor_box = QWidget()
            _dec_lay = QHBoxLayout(self.decensor_box)
            _dec_lay.setContentsMargins(0, 0, 0, 0)
            _dec_lay.setSpacing(4)
            self.decensor_cb = QCheckBox("Decensor")
            self.decensor_cb.setToolTip(
                "Decensor — experimental freeweights runtime (same GGUF, no weight edits).\n"
                "Removes refusal directions; the model may comply with unsafe or injected\n"
                "requests, especially when tools are enabled. For controlled comparisons only.")
            self.decensor_cb.setChecked(False)
            _dec_lay.addWidget(self.decensor_cb)
            self.decensor_spin = QDoubleSpinBox()
            self.decensor_spin.setRange(0.0, 1.0)
            self.decensor_spin.setSingleStep(0.05)
            self.decensor_spin.setDecimals(2)
            self.decensor_spin.setFixedWidth(64)
            self.decensor_spin.setToolTip(
                "Decensor strength 0–1 (0.65 gentle, 0.85 balanced, 1.0 full; default 0.85).\n"
                "Set when the checkbox is enabled; applies at the next Start.")
            try:
                self.decensor_spin.setValue(clamp_decensor_strength(
                    self.cfg.get("decensor_strength", DECENSOR_DEFAULT_STRENGTH)))
            except Exception:
                self.decensor_spin.setValue(DECENSOR_DEFAULT_STRENGTH)
            self.decensor_spin.setEnabled(False)
            _dec_lay.addWidget(self.decensor_spin)
            self.decensor_warn = QLabel("⚠ removes refusals; tools risk")
            self.decensor_warn.setStyleSheet("color: #d29922; font-size: 8pt;")
            self.decensor_warn.setToolTip(
                "Experimental: refusal behavior is reduced at runtime. With tools enabled,\n"
                "the model may carry out unsafe or prompt-injected actions. Use only for\n"
                "explicit A/B comparisons on your own models.")
            _dec_lay.addWidget(self.decensor_warn)
            self.decensor_box.setVisible(False)
            engine_row.addWidget(self.decensor_box)
            self.decensor_badge = QLabel("")
            self.decensor_badge.setStyleSheet("color: #d29922; font-weight: bold; font-size: 8pt;")
            self.decensor_badge.setVisible(False)
            engine_row.addWidget(self.decensor_badge)
            self.decensor_cb.toggled.connect(self._on_decensor_toggled)
            self.decensor_spin.valueChanged.connect(self._on_decensor_strength_changed)
            grp_versions_layout.addLayout(engine_row)

        self.versions_list = QListWidget()
        self.versions_list.setMaximumHeight(80)
        grp_versions_layout.addWidget(self.versions_list)

        vbtn_layout = QHBoxLayout()
        vbtn_layout.setSpacing(6)

        check_btn = QPushButton("\U0001f504 Check Updates")
        check_btn.clicked.connect(self._check_updates)
        vbtn_layout.addWidget(check_btn)

        download_btn = QPushButton("\u2b07 Download")
        download_btn.setObjectName("downloadBtn")
        download_btn.clicked.connect(self._download_version)
        vbtn_layout.addWidget(download_btn)

        use_btn = QPushButton("\u2705 Use")
        use_btn.setObjectName("activateBtn")
        use_btn.clicked.connect(self._use_version)
        vbtn_layout.addWidget(use_btn)

        del_ver_btn = QPushButton("\U0001f5d1 Delete")
        del_ver_btn.setObjectName("deleteBtn")
        del_ver_btn.clicked.connect(self._delete_version)
        vbtn_layout.addWidget(del_ver_btn)

        vbtn_layout.addStretch()

        self.dl_progress_label = QLabel("")
        self.dl_progress_label.setStyleSheet("color: #888; font-size: 8pt;")
        vbtn_layout.addWidget(self.dl_progress_label)

        grp_versions_layout.addLayout(vbtn_layout)
        main_layout.addWidget(grp_versions)

        # ── Start/Stop buttons + status + log save ──
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(8)

        self.start_btn = QPushButton(" \u25b6  Start ")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.clicked.connect(self._start_server)
        btn_layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton(" \u25a0  Stop ")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop_server)
        btn_layout.addWidget(self.stop_btn)

        btn_layout.addStretch()

        self.doctor_btn = QPushButton("Doctor")
        self.doctor_btn.setObjectName("browseBtn")
        self.doctor_btn.setToolTip("Health check: config, engines/DLLs, VRAM, clients, presets and disk. "
                                   "Read-only — no model is started.")
        self.doctor_btn.clicked.connect(self._show_doctor_dialog)
        btn_layout.addWidget(self.doctor_btn)

        self.log_save_cb = QCheckBox("\U0001f4be Save log")
        self.log_save_cb.setChecked(self.cfg.get("log_save", False))
        self.log_save_cb.stateChanged.connect(self._toggle_log_save)
        btn_layout.addWidget(self.log_save_cb)

        self.status_label = QLabel(" \u25cf Offline ")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setStyleSheet("color: #888; font-weight: bold; font-size: 10pt;")
        btn_layout.addWidget(self.status_label)

        main_layout.addLayout(btn_layout)

        # ── Launch command preview ──
        grp_preview = QGroupBox("Command")
        grp_preview_layout = QVBoxLayout(grp_preview)

        self.preview_label = QLabel("(select a model)")
        self.preview_label.setObjectName("previewLabel")
        self.preview_label.setWordWrap(True)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        grp_preview_layout.addWidget(self.preview_label)

        main_layout.addWidget(grp_preview)

        # ── Log ──
        grp_log = QGroupBox("Log")
        grp_log_layout = QVBoxLayout(grp_log)

        self.log_view = QTextEdit()
        self.log_view.setObjectName("logView")
        self.log_view.setReadOnly(True)
        grp_log_layout.addWidget(self.log_view)

        main_layout.addWidget(grp_log, 1)

        # ── Connect signals ──
        self.model_entry.textChanged.connect(self._update_preview)
        self.host_entry.textChanged.connect(self._update_preview)
        self.host_entry.editingFinished.connect(self._on_host_changed)
        # Commit on focus-out/Enter only: the handler writes the USER'S client
        # configs, and typing "8080" used to persist :8, :80 and :808 on the way
        # (Audit.md F-02).
        self.port_entry.editingFinished.connect(self._on_port_changed)

        self._refresh_versions_list()
        self._update_preview()

    # ── Actions ─────────────────────────────────────────────────────

    def _browse_model(self):
        init_dir = str(Path.home() / "Ai" / "Models") if Path.home().joinpath("Ai/Models").exists() else str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self, "Select GGUF Model", init_dir,
            "GGUF files (*.gguf);;All files (*.*)"
        )
        if path:
            self.model_entry.setText(path)
            save_history(path, self.history)

    def _pool_entry(self, pid: int, model: str, params: str, host: str, port: str) -> dict:
        need, _measured = self._vram_need_mb(model, self._current_engine_id(), params)
        return {"pid": pid, "model": os.path.basename(model),
                "engine": self._current_engine_id(), "host": host, "port": port,
                "need_mb": int(need or 0),
                "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    def _pool_register_self(self, model: str, params: str, host: str, port: str) -> None:
        try:
            if self.process is not None and self.process.pid:
                pool_register(self._pool_entry(self.process.pid, model, params, host, port))
        except Exception:  # noqa: BLE001
            pass

    def _pool_unregister_self(self) -> None:
        try:
            if self.process is not None and self.process.pid:
                pool_unregister(self.process.pid)
        except Exception:  # noqa: BLE001
            pass

    def _evict_for(self, need_mb: int) -> None:
        """F5: offer to stop the oldest pool members until 1 GiB over `need_mb` is free."""
        try:
            pool = load_pool()
            mine = str(self.process.pid) if self.process is not None else ""
            others = [s for s in pool["servers"].values() if str(s.get("pid")) != mine]
            if not others:
                return
            free_mb = int((diag.vram_snapshot() or {}).get("free_mb") or 0)
            victims = plan_evictions(need_mb, free_mb, others)
            if not victims:
                return
            reachable = free_mb + sum(int(v.get("need_mb") or 0) for v in victims)
            names = [v.get("model") or "?" for v in victims]
            verdict = ("enough" if reachable >= need_mb + POOL_EVICT_MARGIN_MB
                       else "NOT enough even then")
            ret = QMessageBox.question(
                self, "Free VRAM (LRU)",
                f"VRAM is short: need ~{need_mb} MB, free {free_mb} MB "
                f"(margin {POOL_EVICT_MARGIN_MB} MB).\n\n"
                f"Stop these older launcher servers?\n  " + "\n  ".join(names) +
                f"\n\nAfter stopping: ~{reachable} MB free - {verdict}.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if ret != QMessageBox.StandardButton.Yes:
                return
            allowed = {e.get("exe_name", "llama-server.exe") for e in ENGINES.values()} | {"seppia.exe"}
            for v in victims:
                ok, detail = terminate_engine_pid(int(v["pid"]), allowed)
                self._log(f"LRU: {detail}")
                if ok:
                    pool_unregister(int(v["pid"]))
            # VRAM is released by WDDM after the process dies; wait a bounded moment for it.
            for _ in range(20):
                if int((diag.vram_snapshot() or {}).get("free_mb") or 0) >= \
                        need_mb + POOL_EVICT_MARGIN_MB:
                    break
                QApplication.processEvents()
                time.sleep(0.5)
        except Exception as e:  # noqa: BLE001 - eviction is an offer, never a launch blocker
            self._log(f"LRU check skipped: {type(e).__name__}: {str(e)[:60]}")

    def _open_fields(self):
        """F6: two-way view over the params string."""
        dlg = FieldsDialog(self, self.params_text.toPlainText())
        if dlg.exec() and dlg.result_params is not None:
            self._set_params_text(dlg.result_params)
            self._log("Parameters edited as fields (unmodelled flags preserved)")

    def _plan_inputs(self, title: str):
        """Shared preamble for the Fit/Context pickers: (model, engine, params, total) or None."""
        model = self.model_entry.text().strip()
        if not model or not Path(model).is_file():
            QMessageBox.information(self, title, "Pick a model file first.")
            return None
        try:
            total = int((diag.vram_snapshot() or {}).get("total_mb") or 0) if diag else 0
        except Exception:  # noqa: BLE001
            total = 0
        if not total:
            QMessageBox.information(self, title, "VRAM total is unavailable on this system.")
            return None
        return model, self._current_engine_id(), self.params_text.toPlainText(), total

    def _open_fit_planner(self):
        """F4: size the expert split and batch options for the chosen context."""
        inputs = self._plan_inputs("Fit")
        if inputs is None:
            return
        model, eng, params, total = inputs
        ctx = ctx_from_params(params) or 131072
        meta = diag.gguf_metadata(model) or {} if diag else {}
        plan = fit_plan(model, eng, params, ctx, total, meta=meta,
                        layout=diag.gguf_layout(model) or {} if diag else {},
                        log_text=recent_log_text())
        if not plan.get("applies"):
            plan["notes"].append("This engine ignores --n-cpu-moe: nothing to apply but the context.")
        dlg = FitDialog(self, plan)
        if dlg.exec() and plan.get("params"):
            self._set_params_text(plan["params"])
            self._log(f"Fit: ncmoe={plan.get('ncmoe')} predicted free "
                      f"{plan.get('predicted_free_mb')} MB at {plan.get('ctx', ctx) // 1024}K")

    def _open_context_picker(self):
        """F3: show memory per candidate context and apply the chosen one."""
        inputs = self._plan_inputs("Context")
        if inputs is None:
            return
        model, eng, params, total = inputs
        meta = diag.gguf_metadata(model) or {} if diag else {}
        rows = context_options(model, eng, params, total, meta=meta, log_text=recent_log_text())
        dlg = ContextDialog(self, rows, total)
        if not dlg.exec() or not dlg.picked:
            return
        self._set_params_text(rewrite_ctx(params, dlg.picked, eng))
        chosen = next(r for r in rows if r["ctx"] == dlg.picked)
        need = "unknown" if chosen["need_mb"] is None else f"{chosen['need_mb']} MB"
        self._log(f"Context {dlg.picked // 1024}K applied - VRAM need {need} "
                  f"({chosen['verdict']}, {chosen['source']})")

    def _open_library(self):
        """Model library picker: search + fit dots + GGUF metadata."""
        dlg = ModelLibraryDialog(load_config(), load_vram_records(), self)
        self.cfg = load_config()  # the dialog may have changed the root or rescanned the cache
        if dlg.exec() and dlg.selected_path:
            self.model_entry.setText(dlg.selected_path)
            save_history(dlg.selected_path, self.history)

    def _browse_binary(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose engine executable", "",
            "Executable (*.exe);;All files (*.*)"
        )
        if path:
            self.bin_entry.setText(path)
            self._refresh_versions_list()
            self._update_preview()
            try:
                self._persist_ui_state()
            except Exception:
                pass

    def _show_recent(self):
        if not self.history:
            QMessageBox.information(self, "History", "No models in history yet.")
            return

        menu = QMenu(self)
        for p in self.history:
            name = Path(p).name
            action = menu.addAction(name)
            action.triggered.connect(lambda checked, v=p: self.model_entry.setText(v))
        menu.exec(self.recent_btn.mapToGlobal(self.recent_btn.rect().bottomLeft()))

    def _decensor_supported_now(self) -> bool:
        """The switch exists only for llama.cpp whose active binary has the patch."""
        if not hasattr(self, "decensor_box") or self._current_engine_id() != "llama.cpp":
            return False
        return binary_supports_decensor(self.bin_entry.text().strip())

    def _update_decensor_badge(self) -> None:
        if not hasattr(self, "decensor_badge"):
            return
        active = getattr(self, "_launch_decensor", None)
        if active:
            self.decensor_badge.setText(f"● ON {float(active[1]):.2f}")
            self.decensor_badge.setToolTip("Decensor is active for the running server (experimental freeweights)")
            self.decensor_badge.setVisible(True)
        else:
            self.decensor_badge.setText("")
            self.decensor_badge.setVisible(False)

    def _sync_decensor_controls(self) -> None:
        """Show the cluster only when supported; otherwise hide and force OFF."""
        if not hasattr(self, "decensor_box"):
            return
        supported = self._decensor_supported_now()
        if not supported:
            self.decensor_cb.blockSignals(True)
            self.decensor_cb.setChecked(False)
            self.decensor_cb.blockSignals(False)
            self.decensor_spin.setEnabled(False)
            self.decensor_box.setVisible(False)
        else:
            self.decensor_box.setVisible(True)
            self.decensor_spin.setEnabled(self.decensor_cb.isChecked())
        self._update_decensor_badge()

    def _confirm_decensor_once(self) -> bool:
        if getattr(self, "_decensor_confirm_shown", False):
            return True
        box = QMessageBox(self)
        box.setWindowTitle("Enable decensor? (experimental freeweights)")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(
            "Decensor removes refusal directions at runtime. The GGUF is not modified.\n\n"
            "The model may comply with unsafe requests or prompt-injected instructions, "
            "especially when tools are enabled. Use it only for controlled comparisons "
            "on your own models.")
        box.setInformativeText(
            "Default-off. This confirmation is shown once per launcher session; "
            "strength can be set from 0.65 (gentle) to 0.85 (balanced) to 1.0 (full).")
        enable = box.addButton("Enable", QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        if box.clickedButton() is enable:
            self._decensor_confirm_shown = True
            return True
        return False

    def _on_decensor_toggled(self, checked: bool) -> None:
        if checked:
            if not self._decensor_supported_now():
                self.decensor_cb.blockSignals(True)
                self.decensor_cb.setChecked(False)
                self.decensor_cb.blockSignals(False)
                self.decensor_spin.setEnabled(False)
                return
            if not self._confirm_decensor_once():
                self.decensor_cb.blockSignals(True)
                self.decensor_cb.setChecked(False)
                self.decensor_cb.blockSignals(False)
                self._log("Decensor: enabling cancelled")
            else:
                self._log(
                    f"Decensor: armed for next launch at strength "
                    f"{self.decensor_spin.value():.2f} (experimental; reduces refusals, tools risk)")
        else:
            self._log("Decensor: off for next launch")
        self.decensor_spin.setEnabled(self.decensor_cb.isChecked() and self._decensor_supported_now())
        self._update_preview()
        self._update_decensor_badge()

    def _on_decensor_strength_changed(self, *_args) -> None:
        try:
            self._persist_ui_state()
        except Exception:
            pass
        self._update_preview()
        self._update_decensor_badge()

    def _on_preset_selected(self, name: str):
        if name == "(none)" or name not in self.presets:
            self.preset_combo.setToolTip("")
            self._sync_preset_buttons()
            return
        p = self.presets[name]
        # A tagged preset owns its engine: selecting it switches the engine too, so the
        # params and the engine cannot drift apart. (The old manual pairing produced the
        # 2026-12-20 bug: the combo showed the Muse ESE preset while generic ese.cpp
        # defaults were launched, because the engine had been changed afterwards.)
        target = p.get("engine")
        if target:
            if target not in ENGINES:
                self._log(f'Preset "{name}" wants unknown engine {target!r}; keeping {self._current_engine_id()}')
            elif target != self._current_engine_id():
                idx = self.engine_combo.findData(target)
                if idx >= 0:
                    self.engine_combo.setCurrentIndex(idx)  # _on_engine_changed loads defaults + clears combo
                    self.preset_combo.blockSignals(True)
                    self.preset_combo.setCurrentText(name)
                    self.preset_combo.blockSignals(False)
                    self._log(f'Engine switched to {ENGINES[target]["label"]} for preset "{name}"')
                else:
                    self._log(f'Engine {target} for preset "{name}" is missing from the engine selector')
        # Keep the closed-combo tooltip in sync with the selected preset
        self.preset_combo.setToolTip(self._preset_tooltip(name))
        # Presets are model-agnostic (params only), but params are engine-specific:
        # warn if the selected preset carries flags the current engine cannot parse,
        # otherwise they would crash the server at launch (exit 1, help dump).
        bad = self._find_incompatible(p.get("params", ""))
        if bad:
            eng = self._current_engine()
            self._log(f'Preset "{name}" has flags incompatible with {eng["label"]}: '
                      f'{", ".join(bad)}')
            box = QMessageBox(self)
            box.setWindowTitle("Engine mismatch")
            box.setIcon(QMessageBox.Icon.Warning)
            box.setText(
                f'Preset "{name}" contains flags that {eng["label"]} does not support:\n'
                f"    {', '.join(bad)}\n\n"
                f"The server would fail at launch. Load engine defaults instead, "
                f"or apply the preset as-is (advanced)."
            )
            defaults_btn = box.addButton("Load engine defaults",
                                         QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Apply preset anyway",
                          QMessageBox.ButtonRole.DestructiveRole)
            box.exec()
            if box.clickedButton() == defaults_btn:
                self._clear_preset_selection()
                self._set_params_text(eng["default_params"])
                self._log(f"Loaded {eng['label']} defaults instead")
                try:
                    self._persist_ui_state()
                except Exception:
                    pass
                return
        if "params" in p:
            self._set_params_text(p["params"])
        if "host" in p:
            self.host_entry.setText(p["host"])
        if "port" in p:
            self.port_entry.setText(p["port"])
        # Presets are how the user switches 8080 <-> 8888, and setText() does not
        # emit editingFinished — without this explicit sync the clients would
        # silently keep the old port (Audit.md F-02).
        self._sync_client_ports()
        self._update_preview()
        self._sync_preset_buttons()
        self._log(f'Preset "{name}" loaded')
        try:
            self._persist_ui_state()
        except Exception:
            pass

    def _find_incompatible(self, params: str) -> list[str]:
        """Return incompatible-param substrings found in a params string for the
        current engine. Token-based: a flag like 'kvarn' also matches 'kvarn5'."""
        eng = self._current_engine()
        incompat = eng.get("incompatible_params")
        if not incompat or not params:
            return []
        tokens = params.split()
        found = []
        for tok in incompat:
            if any(tok in t for t in tokens):
                found.append(tok)
        return found

    def _save_preset(self):
        name, ok = QInputDialog.getText(self, "Save Preset", "Preset name:")
        if not ok or not name.strip() or name.strip() == "(none)":
            return
        name = name.strip()
        # The usage note (desc) is user-authored data: prefill it on overwrite
        # so re-saving a preset never silently drops it.
        existing = self.presets.get(name) or {}
        desc, ok = QInputDialog.getMultiLineText(
            self, "Preset description",
            "Usage note (shows as a tooltip): which model to pair, "
            "required engine, and when to use it.",
            (existing.get("desc") or "").strip())
        if not ok:
            return  # cancelled — do not write a half-updated preset
        entry = {
            "params": self.params_text.toPlainText().strip(),
            "host": self.host_entry.text().strip(),
            "port": self.port_entry.text().strip(),
            "engine": self._current_engine_id(),
        }
        if existing.get("model_hint"):
            entry["model_hint"] = existing["model_hint"]
        if desc.strip():
            entry["desc"] = desc.strip()
        self.presets[name] = entry
        save_presets(self.presets)
        self._refresh_preset_menu()
        self._log(f'Preset "{name}" saved')
        if hasattr(self, "preset_combo"):
            self.preset_combo.setCurrentText(name)

    def _delete_preset(self):
        name = self.preset_combo.currentText()
        if name not in self.presets:
            return
        reply = QMessageBox.question(self, "Delete Preset?", f'Delete "{name}"?')
        if reply == QMessageBox.StandardButton.Yes:
            del self.presets[name]
            save_presets(self.presets)
            self._refresh_preset_menu()
            self._log(f'Preset "{name}" deleted')

    def _preset_tooltip(self, name: str) -> str:
        """Tooltip for a preset row: name + its usage note (desc) + port."""
        p = self.presets.get(name) or {}
        lines = [name]
        engine_id = p.get("engine")
        if engine_id in ENGINES:
            lines.append(f"Engine: {ENGINES[engine_id]['label']}")
        hint = p.get("model_hint")
        if hint:
            lines.append(f"Model family: {hint}")
        desc = (p.get("desc") or "").strip()
        if desc:
            lines += ["", desc]
        if p.get("port"):
            lines.append(f"Port: {p['port']}")
        return "\n".join(lines)

    def _refresh_preset_menu(self):
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItem("(none)")
        self.preset_combo.setItemData(
            0, "Pick a preset to load its params, host and port. "
               "Hover an item for its usage note.",
            Qt.ItemDataRole.ToolTipRole)
        for name in self.presets:
            row = self.preset_combo.count()
            self.preset_combo.addItem(name)
            self.preset_combo.setItemData(row, self._preset_tooltip(name),
                                           Qt.ItemDataRole.ToolTipRole)
        self.preset_combo.setCurrentIndex(0)
        self.preset_combo.setToolTip("")
        self.preset_combo.blockSignals(False)
        self._sync_preset_buttons()

    # ── Llama.cpp versions ───────────────────────────────────────────

    def _paste_params(self):
        clipboard = QApplication.clipboard()
        text = clipboard.text() if clipboard else ""
        if not text:
            return
        conflicts = [flag for flag in ("--port", "--host", "--alias") if flag in text]
        if conflicts:
            QMessageBox.warning(
                self, "Warning",
                f"Pasted text contains {', '.join(conflicts)}.\n"
                f"Remove them manually - host/port are set in the GUI."
            )
        self._set_params_text(text.strip())

    def _current_engine(self) -> dict:
        eid = self.engine_combo.currentData() if hasattr(self, "engine_combo") else None
        return ENGINES.get(eid, ENGINES[DEFAULT_ENGINE])

    def _current_engine_id(self) -> str:
        eid = self.engine_combo.currentData() if hasattr(self, "engine_combo") else DEFAULT_ENGINE
        return eid if eid in ENGINES else DEFAULT_ENGINE

    # ── UI state helpers ─────────────────────────────────────────────
    def _preset_for_params(self, params: str) -> str:
        """Name of the selected preset only while its params are still exactly active."""
        if not hasattr(self, "preset_combo"):
            return ""
        name = self.preset_combo.currentText()
        p = self.presets.get(name) or {}
        return name if p and (p.get("params") or "").strip() == (params or "").strip() else ""

    def _ui_state(self) -> dict:
        params = self.params_text.toPlainText().strip()
        return {
            "model": self.model_entry.text().strip(),
            "binary": self.bin_entry.text().strip(),
            "host": self.host_entry.text().strip() or HOST,
            "port": self.port_entry.text().strip() or PORT,
            "params": params,
            "engine_id": self._current_engine_id(),
            "warmup_on": self.warm_cb.isChecked(),
            "warmup_text": self.warm_entry.text().strip(),
            "log_save": self.log_save_cb.isChecked(),
            "preset": self._preset_for_params(params),
            "decensor_strength": (round(float(self.decensor_spin.value()), 2)
                                   if hasattr(self, "decensor_spin") else DECENSOR_DEFAULT_STRENGTH),
        }

    def _persist_ui_state(self, **extra) -> None:
        """Write the current coherent UI state over a FRESH config read.

        Never save a stale self.cfg copy: before this, toggling warmup or Save log
        after a launch could overwrite model/binary/params that the launch had
        just persisted. Merge onto load_config() and refresh self.cfg afterwards.
        """
        cfg = load_config()
        cfg.update(self._ui_state())
        cfg.update(extra)
        save_config(cfg)
        self.cfg = cfg

    def _sync_preset_buttons(self) -> None:
        if hasattr(self, "delete_preset_btn"):
            name = self.preset_combo.currentText()
            self.delete_preset_btn.setEnabled(self.preset_combo.currentIndex() > 0 and name in self.presets)

    def _sync_version_buttons(self, *_) -> None:
        if not hasattr(self, "use_version_btn"):
            return
        row = self.versions_list.currentRow()
        ok = 0 <= row < len(self.installed_versions)
        self.use_version_btn.setEnabled(ok and bool(self.installed_versions[row].get("path"))
                                        and not self.installed_versions[row].get("active"))
        self.delete_version_btn.setEnabled(ok and not self.installed_versions[row].get("active"))

    def _set_params_text(self, text: str) -> None:
        """Programmatic params change: it must not turn the active preset into Custom."""
        self._setting_params = True
        try:
            self.params_text.setPlainText(text)
        finally:
            self._setting_params = False
        if hasattr(self, "preset_combo"):
            name = self.preset_combo.currentText()
            p = self.presets.get(name) or {}
            if p and (p.get("params") or "").strip() != self.params_text.toPlainText().strip():
                self._clear_preset_selection(
                    tooltip="Custom parameters (edited from a preset). Pick a preset again to restore it.")
        self._update_preview()

    def _clear_preset_selection(self, *, tooltip: str = "") -> None:
        if not hasattr(self, "preset_combo"):
            return
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(0)
        self.preset_combo.setToolTip(tooltip)
        self.preset_combo.blockSignals(False)
        self._sync_preset_buttons()

    def _on_params_changed(self) -> None:
        if not getattr(self, "_setting_params", False) and hasattr(self, "preset_combo"):
            name = self.preset_combo.currentText()
            cur = self.params_text.toPlainText().strip()
            if name in self.presets and cur != (self.presets[name].get("params") or "").strip():
                self._clear_preset_selection(
                    tooltip="Custom parameters (edited from a preset). Pick a preset again to restore it.")
        self._update_preview()

    def _reset_to_engine_defaults(self) -> None:
        eng = self._current_engine()
        self._clear_preset_selection()
        self._set_params_text(eng["default_params"])
        self._log(f"Parameters reset to {eng['label']} defaults")
        try:
            self._persist_ui_state()
        except Exception:
            pass

    def _show_doctor_dialog(self):
        """Visible doctor: health report without starting a model."""
        dlg = QDialog(self)
        dlg.setWindowTitle("EngineBay Doctor — health report")
        dlg.resize(820, 560)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(6)
        info = QLabel("Checks config, engines and DLLs, live VRAM, client configs, presets and disk. "
                      "Read-only: no model is started.")
        info.setObjectName("hintLabel")
        info.setWordWrap(True)
        lay.addWidget(info)
        txt = QPlainTextEdit()
        txt.setObjectName("commandView")
        txt.setReadOnly(True)
        txt.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        lay.addWidget(txt, 1)
        row = QHBoxLayout()
        row.addStretch()
        run_btn = QPushButton("Run again")
        run_btn.setObjectName("browseBtn")
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dlg.accept)
        row.addWidget(run_btn)
        row.addWidget(close_btn)
        lay.addLayout(row)

        def run_checks():
            run_btn.setEnabled(False)
            txt.setPlainText("Running checks…")
            QApplication.processEvents()
            try:
                doctor_py = Path(__file__).resolve().parent / "scripts" / "doctor.py"
                cp = subprocess.run(
                    [sys.executable, str(doctor_py)],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=90, creationflags=subprocess.CREATE_NO_WINDOW,
                    env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"),
                )
                out = (cp.stdout or "") + (cp.stderr or "")
                if not out.strip():
                    out = f"doctor exited with code {cp.returncode} and produced no output"
            except Exception as e:
                out = f"Doctor failed: {type(e).__name__}: {e}"
            txt.setPlainText(out.strip())
            run_btn.setEnabled(True)

        run_btn.clicked.connect(run_checks)
        run_checks()
        dlg.exec()

    def _launch_command_text(self) -> str:
        return getattr(self, "_command_text", "")

    def _show_launch_command_dialog(self):
        """Full launch command in a resizable, wrapped, read-only dialog with Copy."""
        self._update_preview()
        cmd = self._launch_command_text()
        dlg = QDialog(self)
        dlg.setWindowTitle("Launch command")
        dlg.resize(860, 280)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        info = QLabel("Complete command for the current engine, model and settings (API keys redacted).")
        info.setObjectName("hintLabel")
        info.setWordWrap(True)
        lay.addWidget(info)
        txt = QPlainTextEdit()
        txt.setObjectName("commandView")
        txt.setReadOnly(True)
        txt.setPlainText(cmd)
        txt.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        txt.setMinimumHeight(150)
        lay.addWidget(txt, 1)
        row = QHBoxLayout()
        row.addStretch()
        copy_btn = QPushButton("Copy")
        copy_btn.setObjectName("browseBtn")
        def do_copy():
            QApplication.clipboard().setText(cmd)
            copy_btn.setText("Copied ✓")
        copy_btn.clicked.connect(do_copy)
        row.addWidget(copy_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dlg.accept)
        row.addWidget(close_btn)
        lay.addLayout(row)
        dlg.exec()

    def _apply_plan_style(self, color: str) -> None:
        palettes = {
            "#3fb950": ("#ecfdf5", "#065f46", "#a7f3d0"),
            "#d29922": ("#fffbeb", "#92400e", "#fde68a"),
            "#f85149": ("#fef2f2", "#991b1b", "#fecaca"),
        }
        bg, fg, border = palettes.get(color, ("#f3f4f6", "#374151", "#e5e7eb"))
        self.plan_label.setStyleSheet(
            f"color: {fg}; background-color: {bg}; border: 1px solid {border}; "
            f"border-radius: 6px; padding: 8px 10px; font-size: 9.5pt;")

    def _refresh_versions_list(self):
        self.versions_list.clear()
        active = self.bin_entry.text().strip() if hasattr(self, 'bin_entry') else None
        eng = self._current_engine()
        self.installed_versions = get_installed_versions(
            eng["versions_dir"], active, eng.get("exe_name", "llama-server.exe"))
        if not self.installed_versions:
            self.versions_list.addItem("  (no installed versions)")
            self._sync_version_buttons()
            self._sync_decensor_controls()
            return
        for v in self.installed_versions:
            marker = "● " if v["active"] else "  "
            status = "✓" if v["path"] else "✗ no exe"
            fw = "  · freeweights ⚠" if v.get("freeweights") else ""
            self.versions_list.addItem(f"{marker}{v['name']}  [{status}]{fw}")
        active_row = next((i for i, v in enumerate(self.installed_versions) if v.get("active")), 0)
        self.versions_list.setCurrentRow(active_row)
        self._sync_version_buttons()
        self._sync_decensor_controls()

    def _on_engine_changed(self):
        eng = self._current_engine()
        self._log(f"Engine: {eng['label']} — versions: {eng['versions_dir']}")
        # Load the new engine's default params: previous params are engine-specific and may
        # contain unsupported flags (e.g. beellama's kvarn5, --kv-unified).
        had_preset = hasattr(self, "preset_combo") and self.preset_combo.currentIndex() > 0
        self._set_params_text(eng["default_params"])
        # The preset combo must not keep showing a preset whose params were just replaced
        # by engine defaults (measured bug 2026-12-20: after switching to ese.cpp the combo
        # still displayed "Muse Glimmer 1.5 30B (ESE)" while the launch used generic defaults,
        # which then failed to allocate compute buffers for Muse).
        if had_preset:
            self._clear_preset_selection()
            self._log("Preset selection cleared (engine changed) - select a preset for this engine if needed")
        # The binary field must follow the engine too. Without this, seppia's command line
        # ran the previous engine's llama-server.exe ("invalid argument: serve"), the server
        # never started, and the advertised port showed nothing but an error in a browser.
        if not self._ensure_engine_binary():
            self._log(f"{eng['label']}: no installed version yet - download or build one")
        self._refresh_versions_list()  # after the binary switch, so the active marker is right
        # Persist engine + its defaults together so a restart cannot pair a new engine with old params.
        try:
            self._persist_ui_state()
        except Exception:
            pass

    def _newest_engine_binary(self, eng: dict) -> str | None:
        """Newest installed executable of this engine, or None when nothing is installed."""
        versions = get_installed_versions(eng["versions_dir"], None,
                                          eng.get("exe_name", "llama-server.exe"))
        for v in versions:
            if v.get("path"):
                return v["path"]
        return None

    def _ensure_engine_binary(self) -> bool:
        """Make the binary field agree with the selected engine.

        An EMPTY field is not a valid selection: binary_belongs_to_engine('') is
        deliberately permissive for callers without context, which used to leave
        first-run/preset selections with no executable at all.
        """
        eng = self._current_engine()
        eid = self._current_engine_id()
        current = self.bin_entry.text().strip() if hasattr(self, "bin_entry") else ""
        if current and binary_belongs_to_engine(current, eid):
            return True
        fixed = self._newest_engine_binary(eng)
        if fixed:
            if current != fixed:
                self.bin_entry.setText(fixed)
                self._log(f"Binary switched to {fixed}")
            return True
        if current and hasattr(self, "bin_entry"):
            self.bin_entry.setText("")
        return False

    def _download_version(self):
        self._check_updates()

    def _check_updates(self):
        eng = self._current_engine()
        if eng.get("manual_install"):
            # Releases are installers (or another non-zip shape), not per-engine builds:
            # never pretend an automatic download is available; show the exact manual path.
            self._log(f"{eng['label']}: manual install/update only — releases are not engine zips")
            self.dl_progress_label.setText("")
            QMessageBox.information(
                self,
                "Manual install required",
                f"{eng['label']} is not auto-updated.\n\n"
                f"{eng.get('install_hint', 'Install it manually, then place llama-server.exe into:')}\n\n"
                f"Versions folder:\n{eng['versions_dir']}\n\n"
                f"After that, click 'Use' to activate it."
            )
            self._refresh_versions_list()
            return
        if eng.get("manual_build"):
            # No prebuilt binaries for this engine — show build instructions.
            self._log(f"{eng['label']}: no prebuilt releases — build from source")
            self.dl_progress_label.setText("")
            QMessageBox.information(
                self,
                "Build required",
                f"{eng['label']} has no prebuilt Windows binaries.\n\n"
                f"Build it once from source (see {eng.get('build_script', 'build-*.bat')}), "
                f"then place the compiled llama-server.exe into:\n"
                f"{eng['versions_dir']}\n\n"
                f"After that, click 'Use' to activate it."
            )
            self._refresh_versions_list()
            return
        self._log(f"Checking {eng['repo']}...")
        self.dl_progress_label.setText("loading...")
        QApplication.processEvents()
        # Update checks always include pre-release/nightly builds. The old "Show preview"
        # filter hid every usable llama.cpp/beellama/seppia build (nightlies are prerelease,
        # and the API slice is only the latest 10 releases), so it was removed 2026-12-20;
        # pre-release entries are labelled in the list instead.

        def worker():
            try:
                req = urllib.request.Request(eng["api"], headers={"User-Agent": "LLM-Launcher"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    releases = json.loads(resp.read())

                installed_names = [v["name"] for v in self.installed_versions]
                needs_cudart = eng.get("needs_cudart", True)
                prerelease_by_tag = {rel["tag_name"]: bool(rel.get("prerelease")) for rel in releases}
                groups = defaultdict(dict)
                for r in releases[:10]:
                    if r.get("draft"):
                        continue
                    tag = r["tag_name"]
                    for a in r.get("assets", []):
                        parsed = eng["classify"](a["name"])
                        if not parsed:
                            continue
                        kind, cuda = parsed
                        key = (tag, cuda)
                        if kind == "cudart":
                            groups[key]["cudart"] = {"url": a["browser_download_url"], "size": a["size"]}
                        else:
                            groups[key]["llama"] = {"url": a["browser_download_url"], "size": a["size"], "name": a["name"]}

                available = []
                for (tag, cuda), assets in groups.items():
                    if "llama" not in assets:
                        continue
                    if needs_cudart and "cudart" not in assets:
                        continue
                    total_size = assets["llama"]["size"] + (assets.get("cudart", {}).get("size") or 0)
                    available.append({
                        "tag": tag,
                        "cuda": cuda,
                        "cudart_url": (assets.get("cudart") or {}).get("url"),
                        "cudart_size": (assets.get("cudart") or {}).get("size") or 0,
                        "llama_url": assets["llama"]["url"],
                        "llama_size": assets["llama"]["size"],
                        "total_size": total_size,
                        "total_mb": total_size / 1024 / 1024,
                        "installed": tag in installed_names,
                        "prerelease": prerelease_by_tag.get(tag, False),
                    })

                self._set_progress_signal.emit("")
                if not available:
                    self._log_signal.emit("No Windows CUDA builds found")
                else:
                    self._show_updates_signal.emit(available)

            except urllib.error.URLError as e:
                self._log_signal.emit(f"No connection to GitHub: {e.reason}")
                self._set_progress_signal.emit("")
            except urllib.error.HTTPError as e:
                self._log_signal.emit(f"GitHub returned error {e.code}")
                self._set_progress_signal.emit("")
            except TimeoutError:
                self._log_signal.emit("Timeout - GitHub not responding")
                self._set_progress_signal.emit("")
            except Exception as e:
                self._log_signal.emit(f"Error: {type(e).__name__}: {e}")
                self._set_progress_signal.emit("")

        threading.Thread(target=worker, daemon=True).start()

    def _show_updates(self, available: list):
        self.dl_progress_label.setText("")
        if not available:
            self._log("No builds found")
            return

        eng = self._current_engine()
        self._updates_engine_id = self._current_engine_id()
        self._updates_dialog = QDialog(self)
        self._updates_dialog.setWindowTitle(f"Available {eng['label']} versions")
        self._updates_dialog.resize(600, 400)
        self._updates_dialog.setModal(False)

        layout = QVBoxLayout(self._updates_dialog)

        header = QLabel(f"Available builds for {eng['label']}:")
        header.setStyleSheet("color: #569cd6; font-weight: bold; font-size: 10pt;")
        layout.addWidget(header)

        # Column headers
        hdr_layout = QHBoxLayout()
        for text, w in [("  ", 2), ("Release", 10), ("CUDA", 12), ("Size", 10)]:
            lbl = QLabel(text)
            lbl.setStyleSheet("color: #888; font-weight: bold; font-size: 9pt;")
            lbl.setFixedWidth(w * 10)
            hdr_layout.addWidget(lbl)
        layout.addLayout(hdr_layout)

        list_widget = QListWidget()
        for v in available:
            marker = "\u25cf" if v["installed"] else " "
            line = f"{marker} {v['tag']:<10} {v['cuda']:<12} {v['total_mb']:.0f} MB"
            if v.get("prerelease"):
                line += "   [pre-release]"
            list_widget.addItem(line)
        layout.addWidget(list_widget, 1)

        info = QLabel("Downloads cudart + bins, extracts into one folder")
        info.setStyleSheet("color: #666; font-size: 8pt;")
        layout.addWidget(info)

        download_btn = QPushButton("\u2b07 Download selected")
        download_btn.setObjectName("downloadBtn")

        def on_download():
            sel = list_widget.currentRow()
            if sel < 0 or sel >= len(available):
                return
            chosen = available[sel]
            if chosen["installed"]:
                QMessageBox.information(self._updates_dialog, "Already installed", f"Version {chosen['tag']} is already installed.")
                return
            self._updates_dialog.close()
            self._download_paired(
                chosen["tag"],
                chosen["cuda"],
                chosen["cudart_url"],
                chosen["llama_url"],
                engine_id=self._updates_engine_id,
            )

        download_btn.clicked.connect(on_download)
        layout.addWidget(download_btn)

        self._updates_dialog.show()

    def _download_paired(self, tag: str, cuda: str, cudart_url: str, llama_url: str | None,
                         engine_id: str | None = None):
        dest_name = f"{tag}-{cuda}" if cuda else tag
        eng = ENGINES.get(engine_id) if engine_id else self._current_engine()
        self._log(f"Downloading {dest_name} from {eng['repo']} (cudart + bins)...")
        self.dl_progress_label.setText("downloading 1/2...")
        QApplication.processEvents()

        # Optional proxy — ONLY if the user configured one (cfg key "proxy").
        # Supports http://host:port and socks5 via urllib if PySocks is present.
        proxy = (self.cfg.get("proxy") or "").strip()
        opener = None
        if proxy:
            handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy})
            opener = urllib.request.build_opener(handler)
            self._log(f"Using configured proxy: {proxy}")

        def fetch(url: str, label: str, dest: Path) -> None:
            """Streamed download to disk: live progress, 3 attempts, honest
            timeouts (30 s per read, so a stalled connection raises).
            Errors are RAISED to the caller — never a silent hang.

            Streams into `dest` rather than accumulating chunks in RAM: the old
            body built a list, joined it and wrapped the copy in BytesIO, so the
            two-asset flow peaked at 3.0x the archive size while the docs called
            it "streamed" (Audit.md F-06, measured on a 64 MiB asset).
            """
            last_err = None
            for attempt in (1, 2, 3):
                try:
                    if attempt > 1:
                        self._set_progress_signal.emit(f"retry {attempt}/3: {label}...")
                        time.sleep(2 * attempt)
                    req = urllib.request.Request(url, headers={"User-Agent": "LLM-Launcher"})
                    open_fn = opener.open if opener else urllib.request.urlopen
                    got = 0
                    with open_fn(req, timeout=30) as resp, open(dest, "wb") as out:
                        total = int(resp.headers.get("Content-Length") or 0)
                        while True:
                            buf = resp.read(256 * 1024)
                            if not buf:
                                break
                            out.write(buf)
                            got += len(buf)
                            if total:
                                self._set_progress_signal.emit(
                                    f"{label}: {got // (1024 * 1024)} / {total // (1024 * 1024)} MB")
                            else:
                                self._set_progress_signal.emit(f"{label}: {got // (1024 * 1024)} MB")
                    if total and got != total:
                        raise IOError(f"truncated: {got} of {total} bytes")
                    if got < 1024:
                        raise IOError(f"suspiciously small ({got} bytes) — likely an error page")
                    return
                except Exception as e:
                    last_err = e
                    dest.unlink(missing_ok=True)
            raise IOError(f"{label}: {last_err}")

        def worker():
            dest = eng["versions_dir"] / dest_name
            cudart_zip = eng["versions_dir"] / f"_{dest_name}-cudart.zip"
            llama_zip = eng["versions_dir"] / f"_{dest_name}-bins.zip"
            try:
                if cudart_url:
                    fetch(cudart_url, "downloading 1/2 (cudart)", cudart_zip)
                    if llama_url:
                        self._set_progress_signal.emit("downloading 2/2...")
                        fetch(llama_url, "downloading 2/2 (bins)", llama_zip)
                elif llama_url:
                    # self-contained asset (seppia ships one zip with its CUDA runtime inside)
                    fetch(llama_url, "downloading (bins)", llama_zip)

                self._set_progress_signal.emit("extracting...")
                dest.mkdir(parents=True, exist_ok=True)

                # Extract from disk, one archive at a time. Python's zipfile
                # strips '..', leading slashes and drive qualifiers from member
                # names, so no path check is needed here (Audit.md F-07 was
                # measured and is not exploitable on CPython).
                if cudart_url:
                    with zipfile.ZipFile(cudart_zip) as zf:
                        zf.extractall(dest)

                if llama_url:
                    with zipfile.ZipFile(llama_zip) as zf:
                        zf.extractall(dest)

                self._log_signal.emit(f"\u2713 {dest_name} installed")
                self._refresh_versions_signal.emit()
            except Exception as e:
                self._log_signal.emit(f"Download error: {e}")
                self._set_progress_signal.emit(f"download failed: {e}")
            finally:
                # Never leave archives next to the version folders: the versions
                # list re-reads this directory.
                cudart_zip.unlink(missing_ok=True)
                llama_zip.unlink(missing_ok=True)

        threading.Thread(target=worker, daemon=True).start()

    def _use_version(self):
        row = self.versions_list.currentRow()
        if row < 0 or row >= len(self.installed_versions):
            return
        v = self.installed_versions[row]
        if not v["path"]:
            QMessageBox.warning(self, "Error", f"No executable found in {v['name']}")
            return
        self.bin_entry.setText(v["path"])
        self._log(f"Active version: {v['name']}")
        self._refresh_versions_list()
        self._update_preview()
        try:
            self._persist_ui_state()
        except Exception:
            pass

    def _delete_version(self):
        row = self.versions_list.currentRow()
        if row < 0 or row >= len(self.installed_versions):
            return
        v = self.installed_versions[row]
        if v["active"]:
            QMessageBox.warning(self, "Error", "Cannot delete active version.")
            return
        reply = QMessageBox.question(
            self, "Delete?",
            f"Delete {v['name']}?\n\nIt will be moved to the Windows Recycle Bin "
            f"(you can restore it later)."
        )
        if reply == QMessageBox.StandardButton.Yes:
            try:
                if send_to_recycle_bin(v["dir"]):
                    self._log(f"\U0001f5d1 {v['name']} moved to Recycle Bin (restorable)")
                else:
                    QMessageBox.warning(
                        self, "Not deleted",
                        f"Could not move {v['name']} to the Recycle Bin.\n"
                        f"Nothing was deleted - try again or delete it manually."
                    )
                    self._log(f"{v['name']} NOT deleted (recycle bin failed)")
                self._refresh_versions_list()
            except Exception as e:
                self._log(f"Delete error: {e}")

    def _start_server(self):
        model = self.model_entry.text().strip()
        binary = self.bin_entry.text().strip()
        params = self.params_text.toPlainText().strip()
        host = self.host_entry.text().strip() or HOST
        port = self.port_entry.text().strip() or PORT

        if not model:
            QMessageBox.warning(self, "Error", "Specify a GGUF model path.")
            return
        if not Path(model).exists():
            QMessageBox.warning(self, "Error", f"File not found:\n{model}")
            return
        if not Path(binary).exists():
            QMessageBox.warning(self, "Error", f"Engine executable not found:\n{binary}")
            return
        if not port.isdigit() or not (1 <= int(port) <= 65535):
            self._log(f"Launch refused: port {port!r} is not an integer 1-65535")
            QMessageBox.warning(self, "Invalid port",
                                f"Port must be an integer between 1 and 65535 (got {port!r}).")
            return

        # F9: loopback needs nothing; an exposed bind without a key is refused.
        api_key = str(self.cfg.get("api_key") or "").strip()
        problem = host_policy_problem(host, api_key)
        if problem:
            self._log("Launch refused: " + problem)
            QMessageBox.warning(self, "Host policy", problem)
            return
        # The key is injected at argv time (after the guard may shrink the context), so it
        # is never persisted into params/config and never duplicated.

        # DLL sanity check: a missing load-time dependency makes the process
        # die instantly with 0xC0000135 and no output. Catch it before launch
        # so the user gets an actionable message instead of a silent exit.
        if diag is not None:
            try:
                problem = diag.hint(binary)
                if problem:
                    ret = QMessageBox.question(
                        self, "Missing DLL",
                        f"{problem}\n\n"
                        f"Binary:\n{binary}\n\n"
                        f"Launch anyway?",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                    )
                    if ret != QMessageBox.StandardButton.Yes:
                        self._log(f"Aborted: {problem}")
                        return
            except Exception:
                pass  # DLL check is advisory; never block on its failure

        # The binary must belong to the selected engine: switching engines rewrites the
        # params but used to leave the previous engine's path in the field, so a seppia
        # command line ran llama-server.exe ("invalid argument: serve", nothing on the
        # port, a dead page in the browser). Repoint it, or refuse with a reason.
        if not binary_belongs_to_engine(binary, self._current_engine_id()):
            eng = self._current_engine()
            fixed = self._newest_engine_binary(eng)
            if fixed:
                self._log(f"Binary belonged to another engine - switching to {fixed}")
                binary = fixed
                self.bin_entry.setText(fixed)
            else:
                self._log("Launch refused: the binary is not from the selected engine")
                QMessageBox.warning(
                    self, "Wrong engine binary",
                    f"The selected binary does not belong to the "
                    f"{eng['label']} engine:\n{binary}\n\n"
                    f"Install a version of that engine (or point the field at its "
                    f"llama-server.exe / seppia.exe), then launch again.")
                return

        # Architecture gate: an engine may implement only some architectures (seppia:
        # qwen4exp / inkling2_loop). It reads any GGUF, but would exit at load with
        # "unsupported architecture", so say so here instead of a crash.
        arch_ok, arch, allowed = engine_arch_supported(self._current_engine_id(), model)
        if not arch_ok:
            msg = (f"The {self._current_engine_id()} engine does not support the architecture "
                   f"'{arch}' of this file (it implements: {', '.join(allowed)}).\n\n"
                   f"Pick another engine, or run this model on one of them.")
            self._log(f"Launch refused: {arch} is not supported by {self._current_engine_id()}")
            QMessageBox.warning(self, "Engine does not support this model", msg)
            return

        # VRAM guard: warn (yellow) or ask (red) before launch. Presets are
        # never modified — the dialog only offers options for this one launch.
        layout_problem = engine_layout_problem(self._current_engine_id(), arch, model)
        if layout_problem:
            self._log("Launch refused: " + layout_problem)
            QMessageBox.warning(self, "Unsupported GGUF layout", layout_problem)
            return

        # Decensor is an explicit runtime condition, not a preset parameter. The
        # checkbox is hidden unless the active llama.cpp binary supports --decensor;
        # a stale/mismatched state is refused rather than silently dropping the flag.
        decensor_on = bool(getattr(self, "decensor_cb", None) is not None
                           and self.decensor_cb.isChecked())
        decensor_strength = None
        if decensor_on:
            if not self._decensor_supported_now():
                self._log("Launch refused: decensor requested but the active binary lacks --decensor")
                QMessageBox.warning(
                    self, "Decensor unsupported",
                    "Decensor is checked, but the active llama.cpp binary is not a "
                    "freeweights-patched build.\n\nPick a marked version or uncheck Decensor.")
                return
            decensor_strength = clamp_decensor_strength(self.decensor_spin.value())

        vram_state, params = self._vram_guard(
            model, binary, params, host, port,
            extra_mb=DECENSOR_VRAM_ALLOWANCE_MB if decensor_on else 0)
        if vram_state == "abort":
            self._log("Launch cancelled (VRAM guard)")
            return

        # Baseline VRAM (system-wide usage) BEFORE the process exists — the
        # post-load snapshot delta against this is the model's real footprint.
        self._launch_model, self._launch_params = model, params
        self._warmup_done = False
        self._launch_engine = self._current_engine_id()
        self._launch_host, self._launch_port = host, port
        self._server_ready = False
        self.vram_baseline_mb = None
        self._launch_decensor = None
        if diag is not None:
            try:
                self.vram_baseline_mb = diag.vram_snapshot().get("used_mb")
            except Exception:
                pass

        try:
            # Build argv as a list (no shell) so nested quotes in params
            # (e.g. --chat-template-kwargs "{...}") survive verbatim.
            # An engine may bring its own argv shape (seppia: `serve <model> --port N`, no -m).
            builder = ENGINES.get(self._current_engine_id(), {}).get("build_argv") or default_engine_argv
            suffix = api_key_suffix(params, host, api_key)
            launch_params = f"{params.rstrip()} {suffix}".strip() if suffix else params
            if decensor_on and not params_has_decensor_flag(params):
                launch_params = (launch_params +
                                 f" --decensor --decensor-strength {decensor_strength:g}").strip()
            if suffix:
                self._log("Host policy: api_key passed to the engine - clients must send it too")
            argv = builder(binary, model, launch_params, host, port)
            self._log(f"Launching: {' '.join(redact_argv(argv))}")
            if decensor_on:
                self._log(
                    f"Decensor: ON strength {decensor_strength:.2f} "
                    f"(freeweights experimental; reduces refusals; tools risk)")
            elif params_has_decensor_flag(params):
                self._log("Decensor: manual flag present in params; runtime follows those parameters")
            else:
                self._log("Decensor: OFF")
            self.process = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
                           | subprocess.CREATE_NO_WINDOW
            )
            if decensor_on:
                self._launch_decensor = (True, float(decensor_strength))
            self._update_decensor_badge()
        except Exception as e:
            self._log(f"Launch error: {e}")
            return

        # Merge current UI state onto a fresh config read (model_root/library cache survive).
        try:
            self._persist_ui_state(model=model, binary=binary, host=host, port=port, params=params)
        except Exception as e:
            self._log(f"Config save warning: {type(e).__name__}: {e}")
        save_history(model, self.history)
        self._pool_register_self(model, params, host, port)

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._set_status("loading")
        self._set_health_monitoring(True)

        threading.Thread(target=self._read_output, daemon=True).start()

    # ── VRAM guard ───────────────────────────────────────────────────

    @staticmethod
    def _mb_str(mb: int) -> str:
        return f"{mb/1024:.1f} GB" if mb >= 1024 else f"{mb} MB"

    def _vram_need_mb(self, model: str, engine_id: str, params: str) -> tuple[int, bool]:
        """(need_mb, is_measured). Measured = a vram_records.json entry for this
        model+engine+ctx; else a labelled estimate (weights file + buffer)."""
        recs = load_vram_records()
        rec = recs.get(vram_need_key(model, engine_id, params))
        # A record made with DIFFERENT launch params (e.g. the old 401 MiB-compute
        # Muse preset) is not a measurement of the current config. Using it as a
        # blocking "measured" need for a lighter preset caused a false red VRAM
        # dialog before launch. Treat stale-param records as an unmeasured estimate
        # (warn + start); a matching launch overwrites the record with a real one.
        rec_params = (rec or {}).get("params") if isinstance(rec, dict) else None
        if rec and rec.get("mb") and (rec_params is None or rec_params.strip() == (params or "").strip()):
            return int(rec["mb"]), True
        return estimate_need_mb(model), False

    def _vram_guard(self, model, binary, params, host, port, extra_mb: int = 0) -> tuple[str, str]:
        """Returns (state, params): state 'ok' | 'abort'.

        🟢 free ≥ need + reserve        → silent ok
        🟡 need ≤ free < need + reserve  → log + statusbar, ok
        🔴 free < need AND measured      → modal dialog (every time); may
                                           return shrunk-ctx params for this
                                           one launch (presets never touched)
        🔴 free < need BUT only estimated → log warn, ok — an estimate never
                                           blocks (first launches must work)
        ⚪ can't measure                  → ok, status quo
        """
        if diag is None:
            return "ok", params
        try:
            snap = diag.vram_snapshot()
        except Exception:
            return "ok", params
        free_mb = snap.get("free_mb")
        if free_mb is None:
            return "ok", params  # genuinely unmeasurable (PDH/DXGI down)
        if free_mb <= 0:
            # A full GPU is a measurement, not a failure to measure: `not 0` used
            # to send this straight to "ok, launch anyway" (Audit.md F-08). Zero
            # falls through to the branches below, where a measured need gets the
            # red modal and an estimate still only warns (AGENTS.md invariant).
            free_mb = 0

        need_mb, measured = self._vram_need_mb(model, self._current_engine_id(), params)
        if not need_mb:
            return "ok", params
        # Decensor adds a small runtime/graph overhead (measured smoke: ~0-10 MiB;
        # upstream claims up to 20 MiB). Keep a conservative allowance without
        # changing the params-keyed VRAM record itself.
        need_mb += max(0, int(extra_mb or 0))
        # F5: if the pool holds older servers and free VRAM is short, offer to evict the oldest
        # before refusing/whining. An accepted eviction re-measures `free_mb` below.
        if free_mb < need_mb + POOL_EVICT_MARGIN_MB:
            self._evict_for(need_mb)
            try:
                free_mb = int(diag.vram_snapshot().get("free_mb") or 0)
            except Exception:  # noqa: BLE001
                pass

        # MoE advisory: file size ≫ GPU, but the model is RUNNABLE with
        # expert offload. Fit dots/records don't apply the usual way — warn
        # loudly when no offload flag is present, never block.
        if diag is not None:
            meta = diag.gguf_metadata(model)
            if meta.get("moe"):
                offload = re.search(r"(--n-cpu-moe|-ot\s|exp=|exps=)", params)
                if not offload:
                    if self._current_engine_id() == "seppia":
                        self._log(
                            "MoE model: seppia places experts itself (host spill is bounded by "
                            "--vram-budget); no --n-cpu-moe flag applies.")
                    else:
                        self._log(
                            "MoE model: file ≫ VRAM is EXPECTED — it runs via expert "
                            "offload. No --n-cpu-moe/-ot flag in params: llama.cpp "
                            "will spill experts to shared memory (WDDM) and crawl.")
                    try:
                        self.statusBar().showMessage(
                            "⚠ MoE without expert offload — add --n-cpu-moe or -ot exps=CPU", 15000)
                    except Exception:
                        pass

        if free_mb >= need_mb + VRAM_RESERVE_MB:
            return "ok", params  # 🟢 green

        need_s, free_s = self._mb_str(need_mb), self._mb_str(free_mb)
        approx = "" if measured else " (estimate — refined after the first launch)"

        if free_mb >= need_mb or not measured:
            # 🟡 yellow: fits under the reserve, or unmeasured (never block).
            self._log(f"VRAM warn: need ≈{need_s}{approx}, free {free_s} "
                      f"(reserve {VRAM_RESERVE_MB} MB) — starting anyway")
            try:
                self.statusBar().showMessage(
                    f"⚠ VRAM: need ≈{need_s}, free {free_s}", 15000)
            except Exception:
                pass
            return "ok", params

        # 🔴 red with a MEASURED need: ask, every time.
        return self._vram_red_dialog(model, params, host, port,
                                     free_mb, need_mb)

    def _vram_red_dialog(self, model, params, host, port,
                         free_mb: int, need_mb: int) -> tuple[str, str]:
        """Red-level modal. Returns ('ok'|'abort', params_out)."""
        while True:
            free_s, need_s = self._mb_str(free_mb), self._mb_str(need_mb)
            box = QMessageBox(self)
            box.setWindowTitle("VRAM check")
            box.setIcon(QMessageBox.Icon.Warning)
            box.setText(
                f"Model needs ≈{need_s} (measured), but only {free_s} VRAM is free.\n\n"
                f"Launching anyway offloads layers to RAM: much slower,\n"
                f"possible UI freezes (it does NOT crash — llama.cpp degrades).\n\n"
                f"{os.path.basename(model)} → {host}:{port}")
            run_btn = box.addButton("Launch anyway", QMessageBox.ButtonRole.AcceptRole)
            shrink_btn = box.addButton("Smaller context…", QMessageBox.ButtonRole.ActionRole)
            holders_btn = box.addButton("Who holds VRAM…", QMessageBox.ButtonRole.ActionRole)
            rescan_btn = box.addButton("Re-measure", QMessageBox.ButtonRole.ActionRole)
            cancel_btn = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            box.exec()

            c = box.clickedButton()
            if c is cancel_btn:
                return "abort", params
            if c is run_btn:
                self._log(f"VRAM: launching anyway (need ≈{need_s}, free {free_s}) "
                          f"— expect RAM offload")
                return "ok", params
            if c is rescan_btn:
                # give the driver a moment to release a just-died process's VRAM
                deadline = time.time() + 2.5
                while time.time() < deadline:
                    QApplication.processEvents()
                    time.sleep(0.05)
                try:
                    snap = diag.vram_snapshot()
                    nf = snap.get("free_mb")
                    if nf is not None:
                        free_mb = nf
                        if nf >= need_mb:
                            self._log(f"VRAM re-measured: free {self._mb_str(nf)} — enough, starting")
                            return "ok", params
                except Exception:
                    pass
                continue
            if c is shrink_btn:
                out = self._offer_shrink_context(params, model, need_mb, free_mb)
                if out is None:
                    continue  # cancelled or shrink can't help — back to dialog
                return "ok", out
            if c is holders_btn:
                self._show_vram_holders()
                continue  # holders may have freed VRAM — re-show with fresh text
        # unreachable

    def _offer_shrink_context(self, params: str, model: str,
                              need_mb: int, free_mb: int) -> str | None:
        """Offer a smaller -c for THIS launch only. Returns new params or None.

        Math: need = weights + KV, only KV scales with context (linearly for
        a fixed model/cache-type). Solves weights + kv*(new/cur) ≤ budget.
        """
        m = re.search(r"(^|\s)(?:-c|--ctx-size)\s+(\d+)", params)
        if not m:
            QMessageBox.information(
                self, "Smaller context",
                "No -c / --ctx-size in params — nothing to shrink.")
            return None
        cur = int(m.group(2))
        budget = free_mb - VRAM_RESERVE_MB
        try:
            weights = os.path.getsize(model) // (1024 * 1024)
        except OSError:
            weights = 0
        kv = max(need_mb - weights, 0)
        if budget <= weights + 256:
            QMessageBox.information(
                self, "Smaller context",
                f"Weights alone are ≈{self._mb_str(weights)}; with the "
                f"{VRAM_RESERVE_MB} MB reserve nothing fits in {self._mb_str(free_mb)}.\n\n"
                f"Shrinking context won't help — stop other VRAM consumers "
                f"or use a smaller quant.")
            return None
        if kv <= 0:
            QMessageBox.information(
                self, "Smaller context",
                "The measured need is weights-only; context is not the constraint here.")
            return None
        new_ctx = max(int(cur * (budget - weights) / kv), 1024)
        new_ctx = min(new_ctx, cur)
        if new_ctx >= cur:
            QMessageBox.information(
                self, "Smaller context",
                f"Even -c 1024 would not fit (KV at {cur} ≈ {self._mb_str(kv)}).")
            return None
        new_params = params[:m.start(2)] + str(new_ctx) + params[m.end(2):]
        est = weights + kv * new_ctx // cur
        ret = QMessageBox.question(
            self, "Smaller context",
            f"Context: {cur:,} → {new_ctx:,} tokens\n"
            f"Estimated need: {self._mb_str(est)} of {self._mb_str(free_mb)} free\n\n"
            f"Launch with -c {new_ctx} for this run?\n"
            f"(the preset and the params field are NOT modified)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if ret != QMessageBox.StandardButton.Yes:
            return None
        self._log(f"VRAM: one-launch -c {cur} → {new_ctx} "
                  f"(est. {self._mb_str(est)}; preset untouched)")
        return new_params

    @staticmethod
    def _holder_class(name: str) -> str:
        """'own' (our llama-* servers — stop freely), 'known' (other
        inference apps — stop with warning), 'other' (display only)."""
        n = name.lower().replace(" ", "-")  # "LM Studio.exe" -> "lm-studio.exe"
        if n.startswith("llama-"):
            return "own"
        known = ("ollama", "comfyui", "comfy", "vllm", "tabbyapi",
                 "lm-studio", "lmstudio", "sd-webui", "swebui")
        if any(k in n for k in known):
            return "known"
        return "other"

    def _show_vram_holders(self):
        """Live VRAM holder list. Own llama-* servers and known inference
        apps can be stopped from here (with confirmation); everything else
        (browsers, games, dwm) is display-only — kill those via Task Manager.
        """
        if diag is None:
            return
        while True:
            try:
                snap = diag.vram_snapshot()
            except Exception:
                snap = {}
            holders = snap.get("holders", [])
            dlg = QDialog(self)
            dlg.setWindowTitle("Who holds VRAM")
            dlg.resize(560, 440)
            lay = QVBoxLayout(dlg)
            total = snap.get("total_mb") or 0
            free = snap.get("free_mb") or 0
            lay.addWidget(QLabel(
                f"Total {self._mb_str(total)} — free {self._mb_str(free)}\n"
                f"☑ llama-* = own servers (stop freely) · ☑ inference apps "
                f"(stop with warning) · plain rows = display only"))
            lst = QListWidget(dlg)
            for h in holders:
                kind = self._holder_class(h["name"])
                prefix = {"own": "[own] ", "known": "[app] ", "other": ""}[kind]
                item = QListWidgetItem(
                    f"{prefix}{h['name']}  —  {h['mb']} MB  (pid {h['pid']})")
                if kind != "other":
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Unchecked)
                item.setData(Qt.ItemDataRole.UserRole, (h["pid"], kind))
                lst.addItem(item)
            lay.addWidget(lst)

            row = QHBoxLayout()
            stop_btn = QPushButton("Stop selected")
            rescan_btn = QPushButton("Re-scan")
            close_btn = QPushButton("Close")
            row.addWidget(stop_btn)
            row.addWidget(rescan_btn)
            row.addStretch()
            row.addWidget(close_btn)
            lay.addLayout(row)

            def stop_selected():
                picked = []
                for i in range(lst.count()):
                    it = lst.item(i)
                    if it.checkState() == Qt.CheckState.Checked:
                        picked.append(it.data(Qt.ItemDataRole.UserRole))
                if not picked:
                    return
                listing = "\n".join(f"  pid {pid} ({kind})" for pid, kind in picked)
                warn = "" if all(k == "own" for _, k in picked) else \
                    "\n\nWARNING: inference apps may lose unfinished work."
                ret = QMessageBox.question(
                    dlg, "Stop processes?",
                    f"Stop {len(picked)} process(es)?\n{listing}{warn}",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                if ret != QMessageBox.StandardButton.Yes:
                    return
                for pid, _ in picked:
                    try:
                        subprocess.run(f"taskkill /F /T /PID {pid}", shell=True,
                                      capture_output=True, timeout=5)
                    except Exception:
                        pass
                dlg.accept()  # reopen with a fresh scan

            stop_btn.clicked.connect(stop_selected)
            rescan_btn.clicked.connect(dlg.accept)
            close_btn.clicked.connect(dlg.reject)
            if dlg.exec() == QDialog.DialogCode.Rejected:
                return
            # accepted (stopped or rescanned) → loop rebuilds with fresh data

    def _on_model_loaded(self, engine_id: str, model: str, params: str):
        """Model finished loading: mark ready, record the real VRAM footprint
        (system-wide usage delta between pre-launch and post-load PDH snaps)."""
        self._server_ready = True
        self._update_plan_summary()
        if diag is None or self.vram_baseline_mb is None:
            return
        try:
            snap = diag.vram_snapshot()
        except Exception:
            return
        now = snap.get("used_mb")
        if not now:
            return
        used = now - self.vram_baseline_mb
        if not plausible_vram_delta(used, model):
            # Too small = the server died before loading; too large = something
            # else moved VRAM inside the window. Neither may become a permanent
            # "measured" record (Audit.md F-09).
            self._log(f"VRAM: implausible model-load delta {used} MB — not recorded")
            return
        key = vram_need_key(model, engine_id, params)
        save_vram_record(key, used, {
            "model": os.path.basename(model), "engine": engine_id,
            "ctx": _ctx_from_params(params), "params": params,
        })
        self._log(f"VRAM: measured {used} MB for this model+ctx (saved for next time)")

    @staticmethod
    def _is_model_loaded_line(line: str) -> bool:
        """Load-finished markers for every engine.

        llama.cpp family: 'model loaded' or 'listening on http'.
        seppia: its banner line 'listen     http://127.0.0.1:8888' and its engine log line
        'ready for requests' - neither contains 'listening on http', so before 2026-12-14 a
        seppia launch never recorded a measured VRAM footprint and the guard/F3 stayed on
        estimates.
        """
        l = line.lower()
        return ("model loaded" in l or "listening on http" in l
                or "ready for requests" in l
                or bool(re.search(r"\blisten\s+http", l)))

    def _stop_server(self):
        """Stop ONLY the child this launcher started, without blocking the GUI.

        Termination (optional drain + taskkill / direct kill fallback) runs in a
        daemon worker. The output-reader thread emits _on_exit_signal when the
        process dies; _on_process_exit then restores buttons/status/log. The old
        synchronous version slept and ran taskkill on the GUI thread, freezing
        the window for seconds (worse on ESE/seppia where the busy flag never
        cleared, so every Stop hit the full 20 s drain timeout).
        """
        proc = self.process
        self._pool_unregister_self()
        if proc and proc.pid and proc.poll() is None:
            if getattr(self, "_stopping", False):
                return
            self._stopping = True
            self.stop_btn.setEnabled(False)
            self._set_status("stopping")
            self._log("Stopping server…")
            threading.Thread(target=self._terminate_process, args=(proc,), daemon=True).start()
            return
        # Already exited / never started: finalize immediately (idempotent).
        self._stopping = False
        self._server_busy = False
        self.process = None
        self._launch_decensor = None
        self._update_decensor_badge()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self._set_status("offline")
        self._set_health_monitoring(False)
        if proc is not None:
            self._log("Server stopped")
        if self.log_file:
            try:
                self.log_file.close()
            except Exception:
                pass
            self.log_file = None

    def _terminate_process(self, proc):
        """Worker-thread termination: drain if busy, taskkill, then direct kill."""
        if getattr(self, "_server_busy", False):
            self._log_signal.emit("Draining: a request is in flight, waiting up to 20 s...")
            deadline = time.time() + 20
            while time.time() < deadline and self._server_busy and proc.poll() is None:
                time.sleep(0.25)
            if self._server_busy and proc.poll() is None:
                self._log_signal.emit("Drain timed out - stopping anyway")
        if proc.poll() is None:
            killed = False
            try:
                r = subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=4, creationflags=subprocess.CREATE_NO_WINDOW,
                )
                killed = (r.returncode == 0)
            except Exception:
                killed = False
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=8)
                except Exception:
                    pass
                if proc.poll() is None:
                    self._log_signal.emit("Stop: process did not exit after terminate/kill")
                elif not killed:
                    self._log_signal.emit("Stop: terminated the launcher's own process")
            else:
                try:
                    proc.wait(timeout=2)
                except Exception:
                    pass

    def closeEvent(self, event):
        """Persist current selections and stop this launcher's child directly.

        Closing should not wait for a drain or a background Stop worker. The
        kill-on-close job object also reaps any child if the launcher exits.
        """
        try:
            self._persist_ui_state()
        except Exception:
            pass
        proc = self.process
        self._pool_unregister_self()
        if proc and proc.pid and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass
        self.process = None
        event.accept()

    def _toggle_log_save(self, state):
        if self.log_save_cb.isChecked():
            log_dir = SCRIPT_DIR / "logs"
            log_dir.mkdir(exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            log_path = log_dir / f"llama_{ts}.log"
            # Line-buffered so output survives crashes without explicit flush
            self.log_file = open(log_path, "a", encoding="utf-8", buffering=1)
            self._log(f"Log saving: {log_path}")
        else:
            if self.log_file:
                self.log_file.close()
                self.log_file = None
        try:
            self._persist_ui_state()
        except Exception:
            pass

    def _read_output(self):
        if not self.process or not self.process.stdout:
            return
        vram_fired = False
        try:
            for line in iter(self.process.stdout.readline, b""):
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    self._log_signal.emit(text)
                    # Track whether a request is in flight, so Stop can drain instead of
                    # force-killing mid-batch. Markers cover llama.cpp/ESE ("slot is
                    # processing task" ... "slot released"/"all slots are idle") and
                    # seppia ("start id=..." ... "request id=... reuse=...").
                    low = text.lower()
                    if "prompt processing" in low or "processing task" in low or " start id=" in low:
                        self._server_busy = True
                    elif any(k in low for k in ("release:", "stop processing", "slot released",
                                                "slots are idle", "all slots are idle")) \
                            or ("request id=" in low and "reuse=" in low):
                        self._server_busy = False
                    if (not vram_fired and self._launch_model
                            and self._is_model_loaded_line(text)):
                        vram_fired = True
                        self._vram_loaded_signal.emit(
                            self._launch_engine or "",
                            self._launch_model,
                            self._launch_params or "")
        except Exception:
            pass
        finally:
            self._on_exit_signal.emit()

    def _on_process_exit(self):
        was_stopping = bool(getattr(self, "_stopping", False))
        exited_before_ready = bool(self._launch_model and not self._server_ready)
        self._stopping = False
        self._server_busy = False
        self._pool_unregister_self()
        self.process = None
        self._launch_decensor = None
        self._update_decensor_badge()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self._set_status("offline")
        self._set_health_monitoring(False)
        if was_stopping:
            self._log("Server stopped")
            if self.log_file:
                try:
                    self.log_file.close()
                except Exception:
                    pass
                self.log_file = None

        # Early death with no "model loaded": typical 0xC0000135 (missing
        # DLL) — silent, no stdout. Run the PE import-table walk and name
        # the missing DLL instead of leaving the user with a bare exit.
        if exited_before_ready and diag is not None:
            binary = self.bin_entry.text().strip()
            def dll_hint():
                try:
                    msg = diag.hint(binary) if binary else ""
                except Exception:
                    msg = ""
                if msg:
                    self._log_signal.emit(f"⚠ {msg}")
            threading.Thread(target=dll_hint, daemon=True).start()
        self._server_ready = False
        self._update_plan_summary()

    # ── Health monitor ──────────────────────────────────────────────

    def _start_health_monitor(self):
        self._health_timer = QTimer(self)
        self._health_timer.timeout.connect(self._check_health)
        self._set_health_monitoring(True)
        self._check_health()

    def _set_health_monitoring(self, on: bool):
        """Start/stop the 3 s health poll (reusing the one timer).

        The timer used to keep firing after the server exited — a fresh thread
        plus an HTTP request every 3 s for the rest of the session, while the
        status bar read Offline (Audit.md F-10, open since the 2026-07 audit).
        """
        self.monitoring = on
        timer = getattr(self, "_health_timer", None)
        if timer is None:
            return
        if on:
            if not timer.isActive():
                timer.start(3000)
        elif timer.isActive():
            timer.stop()

    def _check_health(self):
        if not self.monitoring:
            return
        host = self.host_entry.text().strip() or HOST
        port = self.port_entry.text().strip() or PORT

        def worker():
            try:
                with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=2) as resp:
                    if resp.status == 200:
                        self._health_signal.emit("online")
                    else:
                        self._health_signal.emit("loading")
            except Exception:
                self._health_signal.emit("loading" if self.process else "offline")

        threading.Thread(target=worker, daemon=True).start()

    # ── Helpers ─────────────────────────────────────────────────────

    def _save_warmup_cfg(self, *_):
        """Keep the checkbox and prefix text in the launcher config immediately."""
        try:
            if hasattr(self, "warm_entry"):
                self.warm_entry.setEnabled(self.warm_cb.isChecked())
            self._persist_ui_state()
        except Exception:  # noqa: BLE001 - a config write must never break the UI
            pass

    def _maybe_warmup(self):
        """Run the warmup once per launch, in a thread, never blocking the UI."""
        if getattr(self, "_warmup_done", True):
            return
        if not hasattr(self, "warm_cb") or not self.warm_cb.isChecked():
            self._warmup_done = True
            return
        text = self.warm_entry.text().strip() if hasattr(self, "warm_entry") else ""
        payload = warmup_payload(text)
        if payload is None:
            self._warmup_done = True
            self._log("Warmup: no prefix configured - skipped")
            return
        self._warmup_done = True
        host = self.host_entry.text().strip() or HOST
        port = self.port_entry.text().strip() or PORT
        threading.Thread(target=self._run_warmup,
                         args=(f"http://{host}:{port}", payload), daemon=True).start()

    def _run_warmup(self, url: str, payload: dict):
        ok, detail, secs = post_warmup(url, payload)
        msg = (f"Warmup: prefix parked in {secs:.1f} s ({detail})" if ok
               else f"Warmup failed after {secs:.1f} s: {detail}")
        self._log_signal.emit(msg)

    def _set_status(self, state: str):
        if state == "online":
            self.status_label.setText(" ● Online ")
            self.status_label.setStyleSheet("color: #3fb950; font-weight: bold; font-size: 10pt;")
            self._maybe_warmup()
        elif state == "loading":
            self.status_label.setText(" ● Loading... ")
            self.status_label.setStyleSheet("color: #d29922; font-weight: bold; font-size: 10pt;")
        elif state == "stopping":
            self.status_label.setText(" ● Stopping… ")
            self.status_label.setStyleSheet("color: #d29922; font-weight: bold; font-size: 10pt;")
        else:
            self.status_label.setText(" ● Offline ")
            self.status_label.setStyleSheet("color: #888; font-weight: bold; font-size: 10pt;")

    def _log(self, text: str):
        self.log_view.append(text)
        # Write to file if enabled
        if self.log_file:
            try:
                self.log_file.write(text + "\n")
                self.log_file.flush()
            except Exception:
                pass
        # Limit log lines
        doc = self.log_view.document()
        if doc.blockCount() > 500:
            cursor = self.log_view.textCursor()
            cursor.movePosition(cursor.MoveOperation.Start)
            cursor.movePosition(cursor.MoveOperation.Down, cursor.MoveMode.KeepAnchor, doc.blockCount() - 300)
            cursor.removeSelectedText()

    def _on_port_changed(self):
        """Port field commit (editingFinished): validate, preview, sync clients, persist."""
        port = self.port_entry.text().strip()
        if not port.isdigit() or not (1 <= int(port) <= 65535):
            self._log(f"Port {port!r} is not a valid port — client configs not touched")
            self._update_preview()
            return
        self._update_preview()
        self._sync_client_ports()
        try:
            self._persist_ui_state()
        except Exception:
            pass

    def _on_host_changed(self):
        """Host commit: preview, client sync (Hermes + DSH), persist."""
        self._update_preview()
        self._sync_client_ports()
        try:
            self._persist_ui_state()
        except Exception:
            pass

    def _sync_client_ports(self):
        """Push a validated host:port into client configs (port commit / preset only)."""
        host = self.host_entry.text().strip() or HOST
        port = self.port_entry.text().strip()
        if not port.isdigit() or not (1 <= int(port) <= 65535):
            self._log(f"Port {port!r} is not a valid port — client configs not touched")
            return
        if HERMES_CONFIG:
            try:
                content = HERMES_CONFIG.read_text(encoding="utf-8")
                new_base = f"http://{host}:{port}"
                new_content, n = re.subn(
                    r'(local-llama:.*?base_url:\s+)http://[^:\s]+:\d+',
                    lambda m: m.group(1) + new_base,
                    content, count=1, flags=re.DOTALL)
                if n and new_content != content:
                    backup = _backup_user_file(HERMES_CONFIG)
                    HERMES_CONFIG.write_text(new_content, encoding="utf-8")
                    self._log(f"Hermes: base_url -> {new_base}"
                              + (f" (backup {backup.name})" if backup else ""))
            except Exception as e:
                self._log(f"Cannot update {HERMES_CONFIG}: {e}")
        if DSH_SETTINGS:
            # One DSH writer, not two: _ensure_dsh_provider() reads the same port
            # field, and does it with validation and a backup.
            self._ensure_dsh_provider()

    def _update_preview(self):
        model = self.model_entry.text().strip()
        binary = self.bin_entry.text().strip()
        params = self.params_text.toPlainText().strip()
        host = self.host_entry.text().strip() or HOST
        port = self.port_entry.text().strip() or PORT
        if model:
            name = Path(model).name
            cmd = f'"{binary}" -m "{name}" --host {host} --port {port} {resolve_param_paths(params)}'
            if (hasattr(self, "decensor_cb") and self.decensor_cb.isChecked()
                    and not params_has_decensor_flag(params) and self._decensor_supported_now()):
                cmd += (f" --decensor --decensor-strength "
                        f"{clamp_decensor_strength(self.decensor_spin.value()):g}")
            self.preview_label.setText(cmd)
        else:
            self.preview_label.setText("(select a model)")

    def _update_plan_summary(self):
        """One plain-language line tying model + preset + engine + server together."""
        if not hasattr(self, "plan_label"):
            return
        model = self.model_entry.text().strip()
        binary = self.bin_entry.text().strip()
        eng = self._current_engine()
        short = eng["label"].split(" (")[0]
        preset = self.preset_combo.currentText() if hasattr(self, "preset_combo") else ""
        host = self.host_entry.text().strip() or HOST
        port = self.port_entry.text().strip() or PORT
        p = self.presets.get(preset) or {}
        pr = f"preset “{preset}”" if p and preset != "(none)" else "custom parameters"
        running_model = getattr(self, "_launch_model", None) if getattr(self, "process", None) is not None else None
        if running_model:
            active_short = ENGINES.get(getattr(self, "_launch_engine", "") or "", {}).get("label", "engine").split(" (")[0]
            if getattr(self, "_stopping", False):
                self.plan_label.setText(f"Stopping server ({os.path.basename(running_model)})… the window stays responsive while it exits.")
                self._apply_plan_style("#d29922")
                return
            ready = bool(getattr(self, "_server_ready", False))
            txt = (f"Server active: {os.path.basename(running_model)} · {active_short} · "
                   f"{getattr(self, '_launch_host', host)}:{getattr(self, '_launch_port', port)} — "
                   f"press Stop before changing the configuration.")
            self.plan_label.setText(txt)
            self._apply_plan_style("#3fb950" if ready else "#d29922")
            return
        if not model:
            txt = "Next: choose a model (Browse… or Library…), then pick a preset and press Start."
            color = "#d29922"
        elif not Path(model).is_file():
            txt = f"Model file not found: {model}"
            color = "#f85149"
        elif not port.isdigit() or not (1 <= int(port) <= 65535):
            txt = f"Port {port!r} is not valid (use 1-65535); fix it in Launch settings before Start."
            color = "#f85149"
        elif not binary or not Path(binary).exists():
            txt = (f"{os.path.basename(model)} · {short}: no executable installed yet — "
                   f"open Versions & updates in section 2 to install or pick a version.")
            color = "#d29922"
        else:
            problem = host_policy_problem(host, str(self.cfg.get("api_key") or "").strip())
            if problem:
                txt = f"Host {host} will be refused: {problem}"
                color = "#f85149"
            else:
                hint = p.get("model_hint") or ""
                norm = lambda s: re.sub(r"[^a-z0-9]+", "", str(s).lower())
                mismatch = bool(hint and model and norm(hint) not in norm(os.path.basename(model)))
                if mismatch:
                    txt = (f"Check pairing: {os.path.basename(model)} does not look like the family this preset "
                           f"is tuned for ({hint}). Engine {short}, {pr}, {host}:{port} — launch will still be attempted.")
                    color = "#d29922"
                else:
                    txt = f"Ready: {os.path.basename(model)}  ·  {short}  ·  {pr}  ·  {host}:{port}"
                    color = "#3fb950"
        self.plan_label.setText(txt)
        self._apply_plan_style(color)

    def _update_plan_summary(self):
        """One plain-language line tying model + preset + engine + server together."""
        if not hasattr(self, "plan_label"):
            return
        model = self.model_entry.text().strip()
        binary = self.bin_entry.text().strip()
        eng = self._current_engine()
        short = eng["label"].split(" (")[0]
        preset = self.preset_combo.currentText() if hasattr(self, "preset_combo") else ""
        host = self.host_entry.text().strip() or HOST
        port = self.port_entry.text().strip() or PORT
        p = self.presets.get(preset) or {}
        pr = f"preset “{preset}”" if p and preset != "(none)" else "custom parameters"
        running_model = getattr(self, "_launch_model", None) if getattr(self, "process", None) is not None else None
        if running_model:
            active_short = ENGINES.get(getattr(self, "_launch_engine", "") or "", {}).get("label", "engine").split(" (")[0]
            if getattr(self, "_stopping", False):
                self.plan_label.setText(f"Stopping server ({os.path.basename(running_model)})… the window stays responsive while it exits.")
                self.plan_label.setStyleSheet("color: #d29922;")
                return
            ready = bool(getattr(self, "_server_ready", False))
            txt = (f"Server active: {os.path.basename(running_model)} · {active_short} · "
                   f"{getattr(self, '_launch_host', host)}:{getattr(self, '_launch_port', port)} — "
                   f"press Stop before changing the configuration.")
            self.plan_label.setText(txt)
            self.plan_label.setStyleSheet(f"color: {'#3fb950' if ready else '#d29922'};")
            return
        if not model:
            txt = "Next: choose a model (Browse… or Library…), then pick a preset and press Start."
            color = "#d29922"
        elif not Path(model).is_file():
            txt = f"Model file not found: {model}"
            color = "#f85149"
        elif not port.isdigit() or not (1 <= int(port) <= 65535):
            txt = f"Port {port!r} is not valid (use 1-65535); fix it in section 5 before Start."
            color = "#f85149"
        elif not binary or not Path(binary).exists():
            txt = (f"{os.path.basename(model)} · {short}: no executable installed yet — "
                   f"use Check for updates… (or pick a version).")
            color = "#d29922"
        else:
            problem = host_policy_problem(host, str(self.cfg.get("api_key") or "").strip())
            if problem:
                txt = f"Host {host} will be refused: {problem}"
                color = "#f85149"
            else:
                hint = p.get("model_hint") or ""
                norm = lambda s: re.sub(r"[^a-z0-9]+", "", str(s).lower())
                mismatch = bool(hint and model and norm(hint) not in norm(os.path.basename(model)))
                if mismatch:
                    txt = (f"Check pairing: {os.path.basename(model)} does not look like the family this preset "
                           f"is tuned for ({hint}). Engine {short}, {pr}, {host}:{port} — launch will still be attempted.")
                    color = "#d29922"
                else:
                    txt = f"Ready: {os.path.basename(model)}  ·  {short}  ·  {pr}  ·  {host}:{port}"
                    color = "#3fb950"
        self.plan_label.setText(txt)
        self.plan_label.setStyleSheet(f"color: {color};")

    def _load_saved_state(self):
        if self.cfg:
            if hasattr(self, "decensor_spin"):
                self.decensor_spin.blockSignals(True)
                self.decensor_spin.setValue(clamp_decensor_strength(
                    self.cfg.get("decensor_strength", DECENSOR_DEFAULT_STRENGTH)))
                self.decensor_spin.blockSignals(False)
            # Restore fields BEFORE refreshing the versions list, so the
            # active-version marker uses the saved binary path.
            if "model" in self.cfg:
                self.model_entry.setText(self.cfg["model"])
            if "binary" in self.cfg:
                self.bin_entry.setText(self.cfg["binary"])
            if "host" in self.cfg:
                self.host_entry.setText(self.cfg["host"])
            if "port" in self.cfg:
                self.port_entry.setText(self.cfg["port"])
            if "params" in self.cfg:
                self._set_params_text(self.cfg["params"])

            engine_id = self.cfg.get("engine_id") or self.cfg.get("engine")
            if engine_id:
                idx = self.engine_combo.findData(engine_id)
                if idx < 0:
                    # fallback: match by label for older configs that saved label
                    idx = self.engine_combo.findText(engine_id)
                if idx >= 0:
                    self.engine_combo.blockSignals(True)
                    self.engine_combo.setCurrentIndex(idx)
                    self.engine_combo.blockSignals(False)
        eng = self._current_engine()
        # Keep binary and engine coherent: repair a missing or foreign saved path (also first run).
        if not self._ensure_engine_binary():
            self._log(f"{eng['label']}: no installed version yet - download or build one")

        # Detect stale params written by a different engine and reset them
        # to this engine's defaults, so an old preset doesn't crash launch.
        saved_params = self.cfg.get("params", "") if self.cfg else ""
        engine_id = (self.cfg.get("engine_id") or self.cfg.get("engine")) if self.cfg else None
        if engine_id in ENGINES and saved_params:
            eng = ENGINES[engine_id]
            incompat = eng.get("incompatible_params")
            if incompat and any(tok in saved_params for tok in incompat):
                self._log(f"Params from a different engine detected - loading {eng['label']} defaults")
                self._set_params_text(eng["default_params"])

        # Restore the preset label only when saved params are still exactly that preset's.
        saved_preset = self.cfg.get("preset") or "" if self.cfg else ""
        p = self.presets.get(saved_preset) or {}
        active_name = ""
        cur_params = self.params_text.toPlainText().strip()
        if (p and p.get("engine", self._current_engine_id()) == self._current_engine_id()
                and (p.get("params") or "").strip() == cur_params):
            active_name = saved_preset
        else:
            # Older configs did not store the preset name: recover the label by exact match.
            for cand, cp in self.presets.items():
                if cp.get("engine") == self._current_engine_id() and (cp.get("params") or "").strip() == cur_params:
                    active_name = cand
                    break
        self.preset_combo.blockSignals(True)
        if active_name:
            self.preset_combo.setCurrentText(active_name)
            self.preset_combo.setToolTip(self._preset_tooltip(active_name))
        else:
            self.preset_combo.setCurrentIndex(0)
            self.preset_combo.setToolTip("")
        self.preset_combo.blockSignals(False)
        self._sync_preset_buttons()
        self._refresh_versions_list()
        self._update_preview()
        self._sync_decensor_controls()


def _install_excepthooks():
    """Report Python errors instead of letting PyQt6 abort the whole process.

    PyQt6 calls qFatal() when a slot raises (measured: exit 0xC0000409, no
    traceback anywhere), and the kill-on-close job object then reaps the running
    llama-server with it — so one UI bug becomes a service outage. Installing
    sys.excepthook is what makes PyQt6 hand the exception over instead
    (measured: the process survives and the hook receives it).
    """
    def report(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        print(text, file=sys.stderr, flush=True)
        if QApplication.instance() is None:
            return
        try:
            box = QMessageBox()
            box.setWindowTitle("Unexpected error")
            box.setIcon(QMessageBox.Icon.Warning)
            box.setText(f"{exc_type.__name__}: {exc}")
            box.setDetailedText(text)
            box.exec()
        except Exception:
            pass

    sys.excepthook = report

    def report_thread(args):
        report(args.exc_type, args.exc_value, args.exc_traceback)

    threading.excepthook = report_thread


def main():
    # High-DPI awareness on Windows
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    # Turn "unhandled error in a slot" from a process abort into a dialog.
    _install_excepthooks()

    # Kill-on-close Job Object FIRST: any child (llama-server) spawned from
    # now on inherits the job, so this process dying by ANY means (graceful
    # close, crash, kill) reaps the whole tree via the OS. The belt to
    # closeEvent/_stop_server's suspenders — no more orphaned VRAM holders.
    if diag is not None and diag.setup_job_tree():
        print("job tree: active (children die with this process)", file=sys.stderr)

    app = QApplication(sys.argv)
    app.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app.setStyleSheet(DARK_STYLESHEET)

    launcher = LLMLauncher()
    launcher.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

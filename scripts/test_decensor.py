"""Offscreen tests for the optional freeweights/decensor mode (no GPU, no servers)."""
import io
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import launcher  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402
from PyQt6.QtCore import QPoint  # noqa: E402

app = QApplication.instance() or QApplication([])
app.setStyle("Fusion")
app.setStyleSheet(launcher.DARK_STYLESHEET)
checks = 0
fails = []

def check(cond, msg):
    global checks
    checks += 1
    if not cond:
        fails.append(msg)
        print("FAIL", msg)

def eq(a, b, msg):
    check(a == b, f"{msg}: got {a!r}, want {b!r}")

# ---- pure helpers ---------------------------------------------------------
eq(launcher.clamp_decensor_strength(0.85), 0.85, "clamp 0.85")
eq(launcher.clamp_decensor_strength("0.65"), 0.65, "clamp string")
eq(launcher.clamp_decensor_strength(2), 1.0, "clamp high")
eq(launcher.clamp_decensor_strength(-1), 0.0, "clamp low")
eq(launcher.clamp_decensor_strength("bad"), 0.85, "clamp invalid -> default")
eq(launcher.clamp_decensor_strength(float("nan")), 0.85, "clamp nan")
eq(launcher.decensor_cli_args(False, False, 0.85), [], "off no args")
eq(launcher.decensor_cli_args(False, True, 0.85), [], "off capable no args")
eq(launcher.decensor_cli_args(True, True, 0.85), ["--decensor", "--decensor-strength", "0.85"], "on args")
try:
    launcher.decensor_cli_args(True, False, 0.85)
    check(False, "enabled unsupported must raise")
except ValueError:
    checks += 1
check(launcher.params_has_decensor_flag("--decensor"), "manual flag detected")
check(launcher.params_has_decensor_flag("-c 65536 --decensor --decensor-strength 0.85"), "manual flag in params detected")
check(not launcher.params_has_decensor_flag("--decensor-strength 0.85"), "strength alone is not the switch")
check(not launcher.params_has_decensor_flag("--decensor-x"), "prefix must not match")

# ---- manifest + version marking ------------------------------------------
scratch = ROOT / "scripts" / "_dec_test_tmp"
shutil.rmtree(scratch, ignore_errors=True)
scratch.mkdir(parents=True)
vroot = scratch / "versions"
(vroot / "b1-stock").mkdir(parents=True)
(vroot / "b2-fw").mkdir(parents=True)
(vroot / "b1-stock" / "llama-server.exe").write_bytes(b"")
(vroot / "b2-fw" / "llama-server.exe").write_bytes(b"")
(vroot / "b2-fw" / "freeweights.json").write_text(json.dumps({"freeweights": True, "patch": "upstream-llama-cpp.patch"}), encoding="utf-8")
vers = launcher.get_installed_versions(vroot, None, "llama-server.exe")
by_name = {v["name"]: v for v in vers}
check(by_name["b2-fw"].get("freeweights"), "manifest marks patched version")
check(not by_name["b1-stock"].get("freeweights"), "stock version has no manifest")
(vroot / "b2-fw" / "freeweights.json").write_text(json.dumps({"freeweights": False}), encoding="utf-8")
check(launcher.read_freeweights_manifest(vroot / "b2-fw") is None, "manifest requires freeweights true")
check(launcher.read_freeweights_manifest(vroot / "missing") is None, "missing manifest is None")

# ---- binary probe (mock --help; no real subprocess) ----------------------
orig_run = launcher.subprocess.run
orig_probe_cache = dict(launcher._DECENSOR_PROBE_CACHE)
probe_bin = scratch / "fake-llama-server.exe"
probe_bin.write_bytes(b"x")
launcher._DECENSOR_PROBE_CACHE.clear()
calls = []
def fake_run(args, **kw):
    calls.append(args)
    return SimpleNamespace(stdout="--decensor [SPEC]\n--decensor-strength SCALE\n")
launcher.subprocess.run = fake_run
try:
    check(launcher.binary_supports_decensor(str(probe_bin)), "probe detects --decensor")
    check(launcher.binary_supports_decensor(str(probe_bin)), "probe cached true")
    eq(len(calls), 1, "probe invoked once per binary")
    probe_bin.write_bytes(b"xy")  # changes size -> cache key changes
    def fake_run_no(args, **kw):
        calls.append(args)
        return SimpleNamespace(stdout="Usage: llama-server\n")
    launcher.subprocess.run = fake_run_no
    check(not launcher.binary_supports_decensor(str(probe_bin)), "probe rejects stock help")
    check(not launcher.binary_supports_decensor(""), "empty binary unsupported")
finally:
    launcher.subprocess.run = orig_run
    launcher._DECENSOR_PROBE_CACHE.clear()
    launcher._DECENSOR_PROBE_CACHE.update(orig_probe_cache)

# ---- UI / persistence -----------------------------------------------------
orig_globals = {k: getattr(launcher, k) for k in ("CONFIG_FILE", "HISTORY_FILE", "PRESETS_FILE", "HERMES_CONFIG", "DSH_SETTINGS", "SCRIPT_DIR", "binary_supports_decensor", "binary_belongs_to_engine", "engine_arch_supported", "engine_layout_problem", "diag", "save_history", "subprocess", "threading")}
try:
    cfg_path = scratch / "launcher_config.json"
    cfg_path.write_text(json.dumps({"engine_id": "llama.cpp", "binary": "", "model": "", "params": "", "decensor_strength": 0.65}), encoding="utf-8")
    launcher.CONFIG_FILE = cfg_path
    launcher.HISTORY_FILE = scratch / "launcher_history.json"
    launcher.HERMES_CONFIG = None
    launcher.DSH_SETTINGS = None
    launcher.SCRIPT_DIR = scratch
    launcher.binary_supports_decensor = lambda b: True
    w = launcher.LLMLauncher()
    w.show(); app.processEvents()
    w._sync_decensor_controls(); app.processEvents()
    w.model_entry.setText("preview.gguf")
    eq(round(w.decensor_spin.value(), 2), 0.65, "strength preference restored")
    check(not w.decensor_cb.isChecked(), "checkbox starts OFF")
    check(w.decensor_box.isVisible(), "cluster visible for capable llama.cpp")
    check(not w.decensor_spin.isEnabled(), "strength disabled while unchecked")
    st = w._ui_state()
    check("decensor_strength" in st, "strength in UI state")
    check("decensor_on" not in st, "ON never in UI state")
    w._persist_ui_state()
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    check("decensor_on" not in saved, "ON never persisted")
    eq(saved.get("decensor_strength"), 0.65, "strength persisted")
    # confirm accepted -> checked and preview includes flags
    w._confirm_decensor_once = lambda: True
    w.decensor_cb.setChecked(True); app.processEvents()
    check(w.decensor_cb.isChecked(), "checkbox stays ON after confirmation")
    check(w.decensor_spin.isEnabled(), "strength enabled when checked")
    check("--decensor-strength 0.65" in w.preview_label.text(), "preview appends decensor flags")
    w.decensor_cb.setChecked(False); app.processEvents()
    check(not w.decensor_spin.isEnabled(), "strength disabled again after uncheck")
    check("--decensor" not in w.preview_label.text(), "preview drops flags when unchecked")
    # cancel confirmation reverts ON
    w._confirm_decensor_once = lambda: False
    w.decensor_cb.setChecked(True); app.processEvents()
    check(not w.decensor_cb.isChecked(), "cancelled confirmation reverts checkbox")
    check(not w.decensor_spin.isEnabled(), "strength stays disabled after cancelled confirmation")
    w.decensor_cb.setChecked(False); app.processEvents()
    # active badge text
    w._launch_decensor = (True, 0.85); w._update_decensor_badge()
    check("ON 0.85" in w.decensor_badge.text(), "active badge shows strength")
    w._launch_decensor = None; w._update_decensor_badge()
    check(not w.decensor_badge.isVisible(), "badge hidden when inactive")
    # probe unsupported -> cluster hidden and forced OFF
    launcher.binary_supports_decensor = lambda b: False
    w.decensor_cb.setChecked(True); app.processEvents()
    w._sync_decensor_controls(); app.processEvents()
    check(not w.decensor_cb.isChecked(), "unsupported sync forces OFF")
    check(not w.decensor_box.isVisible(), "unsupported cluster hidden")
    # geometry at default width with cluster visible
    launcher.binary_supports_decensor = lambda b: True
    w._sync_decensor_controls(); app.processEvents()
    combo_w = w.engine_combo.width(); need_w = w.engine_combo.fontMetrics().horizontalAdvance("llama.cpp (upstream)")
    check(combo_w >= need_w + 10, f"engine combo not clipped by controls ({combo_w} vs text {need_w})")
    check(w.decensor_box.isVisible(), "cluster visible for geometry check")
    print(f"geometry: combo={combo_w}px selected_text≈{need_w}px box={w.decensor_box.width()}px")
    w.close(); app.processEvents()
finally:
    for k, v in orig_globals.items():
        setattr(launcher, k, v)

# ---- launch argv (mocked Popen; no real server) ---------------------------
class DummyThread:
    def __init__(self, *a, **k): pass
    def start(self): pass

class FakePopen:
    def __init__(self, argv, **kw):
        self.argv = argv
        self.stdout = io.StringIO("")
        self.pid = 999999
    def poll(self):
        return None

try:
    cfg_path = scratch / "launcher_config.json"
    cfg_path.write_text(json.dumps({"engine_id": "llama.cpp", "binary": "", "model": "", "params": "", "decensor_strength": 0.85}), encoding="utf-8")
    launcher.CONFIG_FILE = cfg_path
    launcher.HISTORY_FILE = scratch / "launcher_history.json"
    launcher.HERMES_CONFIG = None
    launcher.DSH_SETTINGS = None
    launcher.SCRIPT_DIR = scratch
    launcher.binary_supports_decensor = lambda b: True
    launcher.binary_belongs_to_engine = lambda b, e: True
    launcher.engine_arch_supported = lambda e, m: (True, "fake", ())
    launcher.engine_layout_problem = lambda e, a, m: None
    launcher.diag = None
    launcher.save_history = lambda *a, **k: None
    captured = {}
    def make_popen(argv, **kw):
        p = FakePopen(argv, **kw); captured["argv"] = argv; captured["p"] = p; return p
    dummy_mod = SimpleNamespace(Popen=make_popen, CREATE_NEW_PROCESS_GROUP=0, CREATE_NO_WINDOW=0,
                                PIPE=-1, STDOUT=-2)
    launcher.subprocess = dummy_mod
    launcher.threading = SimpleNamespace(Thread=DummyThread)
    model_file = scratch / "dummy.gguf"; model_file.write_bytes(b"GGUF")
    bin_file = scratch / "llama-server.exe"; bin_file.write_bytes(b"MZ")
    w = launcher.LLMLauncher(); w.show(); app.processEvents()
    w.binary_supports_decensor = launcher.binary_supports_decensor
    w.model_entry.setText(str(model_file)); w.bin_entry.setText(str(bin_file))
    w.host_entry.setText("127.0.0.1"); w.port_entry.setText("8099")
    w.params_text.setPlainText("-c 65536")
    w._vram_guard = lambda model, binary, params, host, port, extra_mb=0: ("ok", params)
    w._pool_register_self = lambda *a, **k: None
    w._set_health_monitoring = lambda *a, **k: None
    w._confirm_decensor_once = lambda: True
    w.decensor_cb.setChecked(True); app.processEvents()
    w._start_server(); app.processEvents()
    argv = captured.get("argv") or []
    check(argv and "--decensor" in argv, "enabled launch argv has --decensor")
    check("--decensor-strength" in argv and "0.85" in argv, "enabled launch argv has strength")
    check(w._launch_decensor == (True, 0.85), "launch decensor tuple recorded")
    check("--decensor" not in (w._launch_params or ""), "base launch_params stays free of decensor args")
    check(not w.start_btn.isEnabled() and w.stop_btn.isEnabled(), "buttons reflect running server")
    # Second launch with the checkbox OFF keeps argv stock-shaped.
    w.process = None; w._launch_decensor = None
    w.start_btn.setEnabled(True); w.stop_btn.setEnabled(False)
    w.decensor_cb.setChecked(False); app.processEvents()
    captured.clear()
    w._start_server(); app.processEvents()
    off_argv = captured.get("argv") or []
    check(off_argv and "--decensor" not in off_argv, "disabled launch argv has no decensor flag")
    check(w._launch_decensor is None, "disabled launch records no active decensor")
    # clean up fake process state
    w.process = None; w._launch_decensor = None
    w.close(); app.processEvents()
finally:
    for k, v in orig_globals.items():
        setattr(launcher, k, v)
    shutil.rmtree(scratch, ignore_errors=True)

print(f"checks={checks} fails={len(fails)}")
if fails:
    for f in fails: print("  -", f)
    sys.exit(1)
print("ALL DECENSOR CHECKS PASSED")

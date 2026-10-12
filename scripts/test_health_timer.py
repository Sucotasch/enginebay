"""The 3 s health timer must stop with the server and resume with a launch.

Audit.md F-10: `_on_process_exit` cleared `self.process` but left the QTimer
running, so every 3 s a new thread plus an HTTP request were spawned forever
while the status bar read Offline.

Isolated like test_library_e2e.py: the scratch config and None client paths are
installed BEFORE the window is constructed (Audit.md N-03).
"""
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parents[1]
TMP = REPO / "scripts" / "_puretest_tmp"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from PyQt6.QtWidgets import QApplication  # noqa: E402
import launcher  # noqa: E402


def main() -> int:
    TMP.mkdir(exist_ok=True)
    app = QApplication.instance() or QApplication([])

    saved = (launcher.CONFIG_FILE, launcher.HERMES_CONFIG, launcher.DSH_SETTINGS)
    launcher.CONFIG_FILE = TMP / "launcher_config.json"
    launcher.HERMES_CONFIG = None
    launcher.DSH_SETTINGS = None
    failures: list[str] = []
    try:
        win = launcher.LLMLauncher()
        if not win._health_timer.isActive() or not win.monitoring:
            failures.append("timer/monitoring not active after construction")
        first_timer = win._health_timer

        win._on_process_exit()
        if win._health_timer.isActive():
            failures.append("timer still active after the server exited")
        if win.monitoring:
            failures.append("monitoring still True after the server exited")

        win._set_health_monitoring(True)
        if not win._health_timer.isActive() or not win.monitoring:
            failures.append("timer did not resume")
        if win._health_timer is not first_timer:
            failures.append("resume created a second QTimer instead of reusing it")

        win._set_health_monitoring(False)
        if win._health_timer.isActive():
            failures.append("timer did not stop on the second stop")
        win.close()
    finally:
        (launcher.CONFIG_FILE, launcher.HERMES_CONFIG, launcher.DSH_SETTINGS) = saved
        shutil.rmtree(TMP, ignore_errors=True)

    if failures:
        print("FAIL:")
        for f in failures:
            print("  -", f)
        return 1
    print("OK: health timer starts, stops on exit, resumes without a second timer")
    return 0


if __name__ == "__main__":
    sys.exit(main())

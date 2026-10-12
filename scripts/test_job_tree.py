"""Live test of setup_job_tree(): hard-kill the parent, the child must die.

Three levels, because the parent cannot check its own post-condition — it is
already dead when the child should die.

    runner (no args)  -> spawns the parent, watches the child die
    parent            -> joins the job, spawns "child", hard-kills itself
    parent no-job     -> the negative control: same, without setup_job_tree()
    child             -> sleeps

The runner runs BOTH, and asserts four things:

  1. NEGATIVE CONTROL — with no job, the child must SURVIVE the parent's hard
     death. Without this, an absence check that always reports "gone" (child
     never started, probe window broken) would look like a pass.
  2. POSITIVE CONTROL — the child is alive before the parent dies.
  3. the parent exited with code 1, which only happens if TerminateProcess
     actually fired (the call used to silently fail with truncated ctypes
     signatures, the script fell off the end and exited 0 — Audit.md F-03).
  4. ABSENCE — with the job, the child is gone within CHILD_DEADLINE, verified
     through OpenProcess + WaitForSingleObject (no psutil).

The defect this test was written against (fixed 2026-10-13): BREAKAWAY_OK was
written as 0x1000, which is really SILENT_BREAKAWAY_OK — "children do not join
the job" — so every llama-server outlived the launcher while all three kernel32
calls kept returning TRUE. The parent prints child_same_job=, which is False
exactly for that class of failure, so a future break says which mechanism gave
way. (The call ORDER was suspected too and measured not to matter; don't revisit
it.)

The runner must NOT call setup_job_tree(): if it joined the job itself it would
be reaped together with the parent and could not assert anything.
"""
import ctypes
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CHILD_DEADLINE = 15.0
PARENT_EXIT_CODE = 1          # what the parent passes to TerminateProcess
SYNCHRONIZE = 0x00100000
WAIT_TIMEOUT = 0x102


def pid_alive(pid: int) -> bool | None:
    """True = running, False = exited, None = handle could not be opened."""
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.OpenProcess.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_uint]
    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = k32.OpenProcess(SYNCHRONIZE, False, pid)
    if not handle:
        return None
    try:
        return k32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT
    finally:
        k32.CloseHandle(handle)


def _same_job_as_me(handle: int) -> bool:
    """Is `handle` in this process's job? (NULL = the current process's job.)"""
    k32 = ctypes.windll.kernel32
    k32.IsProcessInJob.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.POINTER(ctypes.c_int)]
    res = ctypes.c_int(0)
    if not k32.IsProcessInJob(handle, None, ctypes.byref(res)):
        return False
    return bool(res.value)


def _child_mode() -> int:
    print("child-alive", flush=True)
    time.sleep(300)
    return 0


def _parent_mode(use_job: bool) -> int:
    if use_job:
        import engine_diag as diag

        ok = diag.setup_job_tree()
        print(f"job tree active: {ok}", flush=True)
        if not ok:
            print("FATAL: setup_job_tree() failed", file=sys.stderr, flush=True)
            return 2

    # stdout inherited on purpose: the runner must be able to see "child-alive".
    child = subprocess.Popen(
        [sys.executable, __file__, "child"],
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW,
    )
    print(f"child_pid={child.pid}", flush=True)
    # Diagnostic: False here means the child never joined the job (the
    # SILENT_BREAKAWAY class of defect), not that the kill flags are missing.
    print(f"child_same_job={_same_job_as_me(child._handle)}", flush=True)
    print(f"child_probe=alive", flush=True)
    time.sleep(1.5)

    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p      # 64-bit pseudo-handle
    k32.TerminateProcess.restype = ctypes.c_int
    k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    me = k32.GetCurrentProcess()
    print(f"parent: hard self-kill (TerminateProcess) on handle 0x{me:x}", flush=True)
    rc = k32.TerminateProcess(me, PARENT_EXIT_CODE)

    # Reaching this line means the kill did not happen. Say so loudly instead of
    # exiting 0 and letting the caller believe the test passed.
    print(f"FATAL: TerminateProcess returned {rc}, GetLastError={k32.GetLastError()}",
          file=sys.stderr, flush=True)
    return 3


def _kill(pid: int) -> None:
    subprocess.run(f"taskkill /F /PID {pid}", shell=True, capture_output=True)


def _run_parent(use_job: bool) -> tuple[list[str], int | None, bool]:
    """Spawn a parent, wait for it to die, return (lines, child_pid, alive)."""
    args = [sys.executable, __file__, "parent"] + ([] if use_job else ["no-job"])
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    lines: list[str] = []
    threading.Thread(target=lambda: [lines.append(l.rstrip())
                                     for l in proc.stdout], daemon=True).start()

    child_pid = None
    deadline = time.time() + 20
    while time.time() < deadline:
        got = [l for l in list(lines) if l.startswith("child_pid=")]
        if got:
            child_pid = int(got[0].split("=", 1)[1])
            break
        time.sleep(0.05)
    if child_pid is None:
        print(f"FATAL: no child pid reported; output so far: {lines}", file=sys.stderr)
        proc.kill()
        return lines, None, False

    # 2. positive control — the probe must see a LIVE process before the kill.
    alive_before = False
    for _ in range(10):
        if pid_alive(child_pid) is True:
            alive_before = True
            break
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    if not alive_before:
        print("FATAL: the child was never observed alive — the absence check "
              "below would pass vacuously", file=sys.stderr)

    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        print("FATAL: parent never exited — TerminateProcess did not fire",
              file=sys.stderr)
        proc.kill()
        _kill(child_pid)
        return list(lines), child_pid, False
    time.sleep(0.3)
    for line in list(lines):
        print(f"  parent> {line}")

    if proc.returncode != PARENT_EXIT_CODE:
        print(f"FATAL: expected exit {PARENT_EXIT_CODE} from the hard kill, got "
              f"{proc.returncode} — TerminateProcess silently failed", file=sys.stderr)
        _kill(child_pid)
        return list(lines), child_pid, False

    # 3./4. absence — the child must be gone within CHILD_DEADLINE.
    started = time.time()
    while time.time() - started < CHILD_DEADLINE:
        if pid_alive(child_pid) is not True:
            print(f"  child gone {time.time() - started:.1f}s after the parent died")
            return list(lines), child_pid, False
        time.sleep(0.25)
    print(f"  child {child_pid} SURVIVED the parent's death", file=sys.stderr)
    return list(lines), child_pid, True


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "child":
        return _child_mode()
    if sys.argv[1:2] == ["parent"]:
        return _parent_mode(use_job=sys.argv[2:3] != ["no-job"])

    ok = True

    # 1. negative control — no job, so the child MUST survive.
    print("--- negative control: parent WITHOUT a job ---")
    lines, pid, survived = _run_parent(use_job=False)
    if pid is None:
        return 1
    if not survived:
        print("FATAL: the child died although the parent had no job — the probe "
              "does not measure what the next case claims", file=sys.stderr)
        ok = False
    else:
        print("OK: without a job the child survives (the check below is not vacuous)")
    _kill(pid)

    # 2. the real thing — with the job, the child must die.
    print("--- setup_job_tree(): parent hard-killed ---")
    lines, pid, survived = _run_parent(use_job=True)
    if pid is None:
        return 1
    if survived:
        print("FATAL: child %d survived a hard-killed parent — the job object "
              "reaped nothing (engine_diag.setup_job_tree)" % pid, file=sys.stderr)
        _kill(pid)
        ok = False
    else:
        print("OK: a hard-killed parent reaped its child through the job object")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

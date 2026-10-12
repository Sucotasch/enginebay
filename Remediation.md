# Remediation plan — EngineBay

**Date:** 2026-10-13 · **Inputs:** `Audit.md` (§1–§5, F-01…F-20) + `Audit.md` §6 (verification
pass, N-01…N-07) · **Status:** approved plan, no code changed yet.

Every solution below is written out before implementation, and every one was checked for its
effect on the other findings. Sections 2–4 are the answers to "what exactly", "what breaks",
"what order".

## 0. Rules of engagement

1. **Surgical.** Each edit traces to one finding. No formatting sweeps, no adjacent refactors,
   no new abstractions for single-use code. The 2.5k-line single-file `launcher.py` stays single.
2. **Cause, not symptom.** Where the audit proposed moving a symptom (F-04's worker thread), the
   measurement below replaces it with the cause fix (bounded read) — no continuation machinery.
3. **Behaviour changes are declared.** Two findings have a real UX decision (F-02, N-04); both are
   spelled out with what the user sees before/after.
4. **No invariant is broken to fix a bug** — §1 lists the ones that constrain the patches.
5. **Every fix carries a test that can fail honestly**: a positive control plus the absence check,
   not just "no exception raised".
6. **Verification is the documented gate** (`AGENTS.md`) plus the new tests. Live-GPU tests are
   named where they are the only proof, and reported as not-run when I cannot run them.

## 1. Invariants the patches must preserve

| Invariant (source) | Which patches are constrained |
|---|---|
| Presets store params/host/port, never model paths; every preset has a non-empty `desc` (`AGENTS.md`, `test_preset_desc.py`) | none of the patches touch preset shape; F-02's patch must not write into a preset |
| Only the `local_llama` block of `~/.dsh/settings.yaml` is ever touched; keep `.pre-*` backups (`AGENTS.md`) | N-02, F-02: the new backup + validation helper is shared by the Hermes and DSH writers |
| "An estimate must never block a first launch" (`AGENTS.md`, `_vram_guard` docstring) | F-08: the `free_mb == 0` split must NOT send an estimate to the red modal |
| Library tests must not touch the real `launcher_config.json` — monkey-patch `launcher.CONFIG_FILE` (`AGENTS.md`, `test_library_e2e.py`) | N-03 extends the same pattern to two more tests; **prerequisite** for F-02 |
| `-np 1`, `-c 98304`, `q4_0` KV, `--reasoning auto` on qwen35, port 8080/8888 split (`AGENTS.md`) | no patch touches launch params, presets, or the engine registry |
| `engine_diag.setup_job_tree()` failure must return False, never raise; job is a safety net | F-03's redesign must not put the *runner* in a job |
| The minimum gate = py_compile + JSON load + `test_preset_desc.py` + offscreen `test_library_e2e.py` | F-06 must keep the source substrings `test_launcher_smoke.py` asserts on |

## 2. Decisions per finding

### Wave A — safety scaffold (must be first)

**N-03 · isolate the gate from live configs.** `scripts/test_preset_desc.py` and
`scripts/test_launcher_smoke.py` get the pattern `test_library_e2e.py` already uses, applied
**before** the window/dialog is constructed:

```python
real_config, real_hermes, real_dsh = launcher.CONFIG_FILE, launcher.HERMES_CONFIG, launcher.DSH_SETTINGS
launcher.CONFIG_FILE = scratch                      # scratch file, removed in finally
launcher.HERMES_CONFIG = None                       # _ensure_provider / _on_port_changed no-op
launcher.DSH_SETTINGS = None
try:
    win = launcher.LLMLauncher()
finally:
    launcher.CONFIG_FILE, launcher.HERMES_CONFIG, launcher.DSH_SETTINGS = real_config, real_hermes, real_dsh
```

`test_launcher_smoke.py` keeps reading the **real** config dict (it asserts on real fit dots) but
patches `CONFIG_FILE` so `_rescan` cannot rewrite it. New guard test
`scripts/test_no_live_writes.py`: sha256-snapshot the four live files
(`launcher_config.json`, `vram_records.json`, `~/.hermes/config.yaml`, `~/.dsh/settings.yaml`),
run the other test scripts as subprocesses, assert **no byte changed**. This is the regression
lock for N-03/F-12 and the only way a future test cannot silently reintroduce the write.

### Wave B — destructive bugs and the abort amplifier

**N-01 · missing import.** Add `QListWidgetItem` to the `PyQt6.QtWidgets` import. In the same
edit, delete the now-empty `from PyQt6.QtGui import ...` line (F-17 row 1 — AST-verified all four
names unused, and nothing uses the `QtGui.` module form). Locking test: an AST check in
`test_launcher_smoke.py` that every `Q*` name referenced in `launcher.py` is bound in the module —
three lines, catches this class forever.

**N-02 · three-way provider injection.** Anchor the insertion at the top-level key and refuse
ambiguous input:

```python
def _insert_after_top_level_key(content: str, key: str, block: str) -> str | None:
    """Insert block right after the top-level `key:` line. None = not found/ambiguous."""
    m = re.search(rf"(?m)^{re.escape(key)}:[ \t]*\r?\n", content)
    return None if m is None else content[:m.end()] + block + content[m.end():]
```

`_ensure_provider` uses it for both `providers:` and the `fallback_providers:` patch (the second is
the same unanchored-`replace` defect, currently harmless only because that string occurs once),
then validates before writing:

```python
def _yaml_ok(text: str) -> bool | None:
    """None when PyYAML is absent (optional dep — launcher stays PyQt6-only)."""
```

Policy: `_insert_after_top_level_key` returns None → log and **do not write**; `_yaml_ok(new) is False`
→ log and do not write; `None` → write with the structural check only (the marker count is exactly 1
by construction). A timestamped backup (`.pre-enginebay-<ts>`, once per path per session) precedes
the first write, reusing the helper from F-02.

**N-04 · no excepthook.** Measured: without a hook an unhandled slot exception aborts with
`0xC0000409`; with `sys.excepthook` installed the process survives (`exit=0`, hook received the
exception). Install both hooks in `main()`, before `QApplication`:

```python
def _install_excepthooks(log_fn):
    """Report Python errors instead of letting PyQt6 qFatal() the process.

    Without this, any unhandled exception in a slot aborts the launcher, and the
    kill-on-close job object then reaps the running llama-server with it.
    """
    sys.excepthook = ...           # traceback -> log + message box
    threading.excepthook = ...     # same for worker threads
```

Behaviour change (declared): a latent UI bug now shows a dialog and the app keeps running instead
of disappearing and taking the model server down. Nothing else about error handling changes; the job
object stays.

### Wave C — small behaviour fixes with locking tests

**F-01 · filter/pick desync.** Keep a `self._visible: list[dict] = []` initialised in `__init__`
(mandatory: if the root is unset/vanished, `_ensure_scan` returns before `_refill` and `_pick` would
hit `AttributeError` on an uninitialised attribute — today it early-returns on `row < 0`), fill it in
`_refill`, index it in `_pick`. Locking test appended to `test_library_e2e.py` (their snippet, which
is valid: rows end with the basename, `accept()` does not clear the widget).

**F-02 · port sync.** Commit on `editingFinished` with validation + backup, and **restore the
programmatic sync** so presets keep working (measured: `setText` emits only `textChanged`, and 7
presets carry `8080`):

```python
self.port_entry.editingFinished.connect(self._on_port_changed)   # was: textChanged
# end of _on_preset_selected, after host/port are applied:
self._sync_client_ports(self.host_entry.text().strip() or HOST,
                        self.port_entry.text().strip() or PORT)
```

`_sync_client_ports(host, port)` = one place that (a) rejects a non-numeric / out-of-range port,
(b) → `_dsh_upsert_local_llama` (pure, already verified idempotent), (c) Hermes regex,
(d) backs up once, (e) compares before writing. `_ensure_dsh_provider` and `_on_port_changed` both
delegate to it, so there is one writer, not three. Bounded waits instead of the current 2.5 s
`processEvents` spin are *not* touched (out of scope).

**F-08 · full GPU.** Two lines, preserving the estimate invariant:

```python
free_mb = snap.get("free_mb")
if free_mb is None:      # genuinely unmeasurable (PDH/DXGI down) -> status quo
    return "ok", params
if free_mb <= 0:         # GPU full: fall through to the existing measured/estimate branches
    free_mb = 0
```

The existing branches then do the right thing (estimate → yellow + launch, measured → red modal).
**Not** doing the audit's extra "treat as red even without a measurement" — it contradicts §1.

**F-10 · health timer.** Never create a second QTimer:

```python
def _set_health_monitoring(self, on: bool):
    self.monitoring = on
    t = getattr(self, "_health_timer", None)
    if t is None:
        return
    if on and not t.isActive():
        t.start(3000)
    elif not on and t.isActive():
        t.stop()
```

`_on_process_exit` → `False`; `_start_server` (after a successful `Popen`) → `True`;
`_start_health_monitor` creates the timer and delegates. Test `scripts/test_health_timer.py`
(isolated window): active after construction, stopped and `monitoring is False` after
`_on_process_exit()`, active again after the resume call — no server launch involved.

**F-14 · strings.** `approx` → English; drop the Russian `taskkill` literal (dead on both locales:
`err` is cp866 bytes, the literal is UTF-8) and keep `returncode == 0 or b"not found" or
proc.poll() is not None`.

**F-17 · dead code.** `expect_mb` param removed **inside F-06's rewrite** (both call sites);
`finally: pass` removed; the dead `stall = 0` removed — with the note that the docstring's
"30 s max stall" claim is actually true, because `urlopen(timeout=30)` applies to each read, so only
the variable is dead. `AGENTS.md`'s identical wording stays accurate for the same reason (no doc edit).

**F-09 · poisoning a record.** Two changes: dedupe the ctx extraction into
`_ctx_from_params(params)` (used by `vram_need_key` and `_on_model_loaded`), and make the bound a
pure function so it is testable without a GPU:

```python
def plausible_vram_delta(used_mb: int, model_path: str) -> bool:
    """A load delta as big as 3x the weights + 8 GB is already implausible."""
```

Test asserts the reject cases (huge delta, negative, zero-ish) and the accept case for the four
real records in `vram_records.json`. Live occurrence stays unverified (needs a launch).

**F-05 · separator + per-keystroke cost.** `_norm`/`_under` helpers used by `_ensure_scan`; store
`str(Path(chosen[0]).resolve())` (compatible with `scan_library`'s `str(Path)` — both backslash form
on Windows, so the cache is not orphaned); cache the scan and the VRAM snapshot for the dialog's
lifetime, invalidated in `_rescan`/`_change_root`. Note the snapshot must move too — caching only the
scan still leaves a PDH+DXGI query per keystroke (measured 0.06 s warm / 0.91 s cold). Locking test
in `test_library_e2e.py`: counter-instrumented second open must show **zero** new `gguf_metadata`
calls; the first open must still rescan (empty cache → the `indexed == 0` trigger stays).

**N-06 · `_PATH_ARG_FLAGS`.** Add `--grammar-file`, `--lora`, `--lora-scaled`, `--model-draft`,
`--control-vector`, `--control-vector-scaled`; drop `--prompt-cache-file` (verified absent from all
three shipped engines, including `llama-common.dll`). Test `scripts/test_param_flags.py`:
`--chat-template-file configs/qwen3.8_sharp_chat_template.jinja` → absolutised;
`--grammar-file configs/missing.gbnf` → left verbatim; a `--chat-template-kwargs "{...}"` value
survives a shlex round-trip. Over-inclusion is harmless, under-inclusion loses the feature — the test
encodes that asymmetry.

**F-04 · GUI freeze.** `pe_imports` becomes a bounded read: `open` + `mmap`, same body (the parser is
index-based, so it works unchanged on an mmap object), with `read_bytes` fallback when mmap fails
(empty file, network path). Measured on the prototype: output **identical** for both binaries,
1.47 ms vs 0.44 s, 19 KiB vs 458 MiB peak, full `hint()` 0.030 s / 0.0 MiB. **The worker thread is
dropped** — the cause fix removes the freeze, so `_start_server` keeps its synchronous modal flow and
no continuation signal is needed. Test `scripts/test_engine_diag.py`: mmap output == `read_bytes`
output on every shipped binary (skip when none), and `tracemalloc` peak below 4 MiB.

**F-13 item `_dense_overhead_mb` (corrected).** Not "exclude MoE" (the `mb > fmb` guard already
excludes it — measured mean 1110 MB from three dense records). Instead: prefer a same-arch average
when the entry's cached `meta.arch` has records, keep today's global average as the fallback. Strictly
better: no model's need can grow, so no fit dot can turn more red. `test_lib_fit_dots.py`'s
`need == 15204` assertion is on a record path and is unaffected.

### Wave D — scripts, download path, live tests

> **Outcome (2026-10-13, during execution): the redesign found a real defect — `F-21`.**
> The rewritten `test_job_tree.py` failed against the shipped code: the child outlived a
> hard-killed parent. Cause: `JOB_OBJECT_LIMIT_BREAKAWAY_OK` was `0x1000`, which is
> `SILENT_BREAKAWAY_OK` — "children do not join the job" — so the job object reaped nothing and
> every `llama-server.exe` could outlive the launcher. Fixed to `0x0800`; the test asserts the
> child's death plus a no-job negative control, and was verified to fail on the old code and pass
> on the new one. `Audit.md` §6.7 has the numbers. The call order was **not** changed: an
> intermediate "order matters" reading came from a bug in my own probe, and a clean single-variable
> re-measurement showed it is irrelevant.

**F-03 · the job test that cannot fail.** The parent hard-kills itself, so it can never assert its
own child died — the audit's "assert from the caller side" is impossible inside that process.
Redesign as a three-level test with no psutil (probe verified: alive → `WaitForSingleObject` 258,
dead → 0):

- *runner* (no args, **not** in a job) spawns the parent, reads `child_pid=<pid>` from its stdout,
  then: (a) positive control — the pid is still alive right after `child-alive`; (b) waits for the
  parent to exit and asserts its exit code is **1** (`TerminateProcess(me, 1)`; if the call silently
  fails the process falls off the end and exits 0 — that is the honest failure signal); (c) absence
  check — `OpenProcess(SYNCHRONIZE)` + `WaitForSingleObject(pid, 0)` becomes signaled within 15 s.
- *parent* (`parent` arg): `setup_job_tree()`, spawn the child, print the pid, kill itself with
  correct ctypes signatures (`GetCurrentProcess.restype = c_void_p`,
  `TerminateProcess.argtypes = [c_void_p, c_uint]`, exit 2 if the call returns 0).
- *child* (`child` arg): sleeps.

I will run this test — it only kills its own children.

**F-06 · download in RAM.** `fetch(url, label, dest)` streams into `dest` (retry re-opens with `wb`,
so a partial file is truncated), checks `Content-Length` and the `>= 1024` sanity floor, returns
nothing; `worker` extracts from disk and unlinks both temp zips in a `finally`. Constraint from §1:
keep the literals `def fetch(url`, `retry {attempt}/3`, `Content-Length`, `self.cfg.get("proxy")` —
`test_launcher_smoke.py` asserts on them. Verification without the network: point `fetch` at a
`file://` URL of a ~50 MB scratch file and measure `tracemalloc` peak for old vs new (closes §6.6.1
with a real number).

**F-07 · zip-slip — DROPPED, measured (Audit.md §6.8).** The proposed `_safe_extract(zf, dest)` was
not written: a 7-member hostile archive (`../`, `..\`, `sub/../../`, `C:/`, `D:/`, `/` forms)
extracted with the plain `zipfile.extractall` produced **0 escapes** — the stdlib sanitises those
names itself, so the guard would defend against an unreachable scenario. Left here as a decision,
not as pending work; the residual risk (the guarantee is the interpreter's, not ours) is recorded in
§6.8.

**F-12 · the live VRAM test.** Same isolation as N-03 plus the bounded waits and a retry-based
"VRAM was released" assertion instead of a single `assert free2 > free_mb`. **Not executed by me** —
it needs the GPU and the 14 GB model and it rewrites live configs by design; the isolation is covered
by `test_no_live_writes.py`.

**F-13 / N-05 · benchmark.** `except Exception` + log; `try/finally: stop_server(proc)` around both
`wait_for_server` and `run_test`; `proc` passed into `wait_for_server` so a dead child fails fast;
a pre-flight check that port 8099 is not already answering (otherwise the sweep measures the stale
server and reports it under the new config's name — the F-13 leak's real damage); `shlex.split(...,
posix=False)`; model name from `os.path.basename(MODEL)`; raw docstring (the `\p` SyntaxWarning).
The `-c 131072` / `q8_0` configs stay — they are the sweep's deliberate negatives — with a comment
saying so.

**F-16 · opencode script.** `validate_yaml` raises with the install hint when PyYAML is missing;
write via sibling `os.replace`; `_verify_model`'s unreachable `except ImportError: return True`
removed. Note: PyYAML becomes a hard requirement for *this script* (importable here, 6.0.3) — no
`requirements.txt` change, the error message names the command.

**F-18 · packaging.** Discover the newest `ik_llama.cpp/versions/*/llama-server.exe` instead of the
literal `15dddc6`, and use that directory's name in both the source path and the archive prefix.

**F-11 / F-19 / N-07 / F-20.** `probe_hardware.py`: drive from `__file__`/CWD, `shutil.which` instead
of `where`+`2>/dev/null` (measured: no stray file, only a locale error — still worth removing).
`smoke_test.py`: client `timeout=30.0, max_retries=0`, `with ... as stream:`, and a failure counter
so a failed streaming test exits 1 instead of printing "All smoke tests passed!" (N-07).
`find_hermes_home`: skip empty `APPDATA`/`LOCALAPPDATA` values.

**F-15 · duplicate DSH rule.** Not refactoring into a shared module: the two bodies do different
things (patch `baseURL` vs replace a whole block), and a shared helper with a `strict` flag adds a
module to a deliberately single-file app. Instead a one-line cross-reference comment in each function
("keep the block boundary rule in sync with …"), which is the anti-drift intent at a fraction of the
cost. If you prefer the extracting version, it is a separate, isolated change.

## 3. Cross-effects checked (the interactions that decide the order)

| # | Interaction | Consequence for the plan |
|---|---|---|
| 1 | F-02 ↔ N-03 | restoring preset-driven sync makes `test_preset_desc.py` write live configs **again** → N-03 and `test_no_live_writes.py` first, F-02 after. Hard ordering. |
| 2 | F-01 ↔ F-05 | both rewrite `_refill`/`_pick` → F-01 first, then F-05 on top; doing F-05 first means re-doing the index logic. |
| 3 | F-17 ↔ N-01 | the `QtGui` import can only be deleted in the same edit that adds `QListWidgetItem`. |
| 4 | F-17 `expect_mb` ↔ F-06 | the parameter disappears inside F-06's rewrite, not as a separate edit. |
| 5 | F-06 ↔ `test_launcher_smoke.py` | the test greps source literals; the rewrite must keep them, otherwise the gate fails and looks like a regression. |
| 6 | F-04 ↔ `_start_server` | the mmap fix removes the need for a worker → the launch flow, modal ordering and `_server_ready` bookkeeping stay untouched (the audit's threading variant would have required a continuation). |
| 7 | F-08 ↔ `_vram_guard` docstring/AGENTS.md | estimate must stay non-blocking; the "red without a measurement" sentence is dropped. |
| 8 | F-10 ↔ `_start_health_monitor` | resuming must reuse the existing QTimer and re-set `monitoring`, or the status label freezes while the thread churn continues. |
| 9 | `_dense_overhead_mb` ↔ `test_lib_fit_dots.py` | the per-arch preference only affects models *without* a record; the fallback keeps today's value, so no dot can get worse and `need == 15204` still holds. |
| 10 | F-05 ↔ `test_library_e2e.py` | the first open must still rescan; the cache must be invalidated in `_rescan`/`_change_root`, or the test's `len(lib)` assertion breaks. |
| 11 | N-02 ↔ `_ensure_provider`'s `fallback_providers` patch | same unanchored-`replace` class inside the same function → harden both in one edit. |
| 12 | N-04 ↔ N-01 | with the hook installed, a residual slot bug degrades to a dialog; without it, wave C's UI edits could kill a running server while being tested. |
| 13 | F-03 ↔ job object | the runner must **not** call `setup_job_tree()`, or it dies with the parent and cannot assert anything. |
| 14 | F-12 ↔ F-13 | both are live-GPU/live-server paths; only F-13's fast-fail logic is verified here, the GPU run stays for the user's box. |

## 4. Sequence (waves, each ends with a verification run)

| Wave | Contents | Why here | Verification |
|---|---|---|---|
| A | N-03 + `test_no_live_writes.py` | the gate currently corrupts a live config; every later run depends on this | the new test + a hash comparison of the four live files |
| B | N-01, N-02, N-04 | destructive + the amplifier that turns any future UI bug into a server outage; all tiny | py_compile, AST name check, `_insert_after_top_level_key` unit test on a copy of the real config, excepthook probe |
| C | F-01, F-02, F-08, F-10, F-14, F-17(rest), F-09, F-05, N-06, F-04, `_dense_overhead_mb` | behaviour fixes and the measured performance pair; ordering inside follows §3.1–3.10 | gate + 4 new/expanded tests; F-04 peak re-measured |
| D | F-03, F-06, F-12, F-13 (F-07 dropped by measurement, §6.8) | script/download/live tests, no interaction with the UI | gate + `test_job_tree.py` run + `file://` peak measurement |
| E | F-11, F-16, F-18, F-19, N-07, F-20, F-15(comment) | isolated small files | gate (they are not all in it) + direct runs |

> **Wave-E outcome (2026-10-13, executed).** All seven landed. Two new locks:
> `scripts/test_smoke_exit.py` drives the real `smoke_test.py` against a stub OpenAI server and
> asserts the exit code for a broken stream (exit 1, previously "All smoke tests passed!" + exit 0)
> AND for a healthy one (exit 0) — the N-07 failure was reproduced on a pre-fix copy before the fix
> was accepted. `scripts/test_release_tools.py` covers F-11 (runs the real `probe_hardware.py` from a
> scratch CWD: reports its own drive, leaves no `nul` entry), F-16 (PyYAML missing is a hard error,
> invalid YAML refused, verifier raises without `curl_cffi`) and F-18 (newest build discovered on a
> synthetic tree, `start-llama.bat` default parsed). F-20's guard went into `test_pure_helpers.py`
> with a non-vacuity check that the pre-fix expression really did resolve to the CWD. One lesson
> worth keeping: the first `test_release_tools.py` draft failed on `Path("nul").exists()`, which is
> always True on Windows for the reserved device name — hence `os.listdir` in the finished test.

After each wave: `python -m py_compile`, the JSON load check, the offscreen tests, and
`test_no_live_writes.py`. Never a wave without a green run before the next one starts.

## 5. Deliberately not doing

1. **F-04 worker thread** — superseded by the measured mmap fix; adding the thread would add a
   continuation path to the launch flow for no remaining benefit.
2. **F-08 "red without a measurement"** — contradicts the documented non-blocking estimate rule.
3. **F-15 module extraction** — the two functions are different operations; a cross-reference
   comment carries the intent. Available as a separate change if you want it.
4. **`_refill`'s `ceiling_mb` falsy check** — the audit's addendum for `total_mb == 0` is
   unreachable: `DxgiAdapter.refresh()` only appends adapters with `total_mb > 0`, so `total_mb` is
   either a positive int or `None` (which lands on `free_mb` anyway).
5. **F-07 `_safe_extract`** — refuted by measurement (§6.8): `extractall` already sanitises
   traversal names, so the guard has no reachable failure to prevent. Revisit only if the extraction
   target can contain symlinks or the interpreter changes.
6. **Touching README wording** about the download path — accurate after F-06. AGENTS.md *was*
   edited during execution, because its job-object ordering claim was what sent the F-21
   investigation down a false trail and its gate list no longer matched the tests; those two edits
   are recorded in §4 wave D's outcome note.
7. **Committing** — per the repo rule, only on your explicit command.

## 6. What I can verify, and what I cannot

**Can and will:** py_compile, the JSON load check, all offscreen tests, `test_no_live_writes.py`,
`test_job_tree.py` (kills only its own children), the new unit tests (F-01 desync, F-05 cache
counters, F-04 mmap equality + peak, N-06 flag resolution, F-09 bounds, F-10 timer,
wave-E exit codes / Hermes-CWD guard / build discovery),
the `file://` download measurement, and a re-run of the two repros from §6 (F-01 filter desync, F-05
double scan) to confirm they now fail-before/pass-after.

**Cannot:** anything needing the GPU and the real models — `test_vram_e2e.py`, a real server launch,
the F-09 live occurrence, and the 581 MB download. Those are named as not-run in the final report;
F-12's isolation is still covered structurally by `test_no_live_writes.py`.

## 7. One decision I need from you

**F-02's restored sync.** With `editingFinished` + an explicit sync on preset apply, applying
`Qwen3.8-27B (ik_llama pure)` will repoint `~/.hermes/config.yaml` to **8080** (today it does that
too, but also on every keystroke). If you would rather the launcher **never** rewrite a client config
without a click on an explicit button ("Sync clients →"), say so now: then preset apply updates the
port field and the preview only, and the sync happens on demand. That is one extra button and it
removes the last unattended write — I can implement either, but not both.

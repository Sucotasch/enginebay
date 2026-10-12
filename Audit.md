# Audit.md — EngineBay repository review

**Date:** 2026-10-13 · **Scope:** full engineering review (correctness → consistency → maintainability → standards)
**Baseline:** commit `8161941` + uncommitted `AGENTS.md` (rewrite) and `ReviewPrompt.txt` (per user decision, the tree was NOT committed before the audit)
**Code reviewed:** `launcher.py`, `scripts/engine_diag.py`, `scripts/{smoke_test,probe_hardware,package_release,update_opencode_models}.py`, `scripts/test_*.py`, `benchmarks/systematic_bench.py` — ~3.8k lines
**Out of scope:** `beellama.cpp/`, `ik_llama.cpp/`, `vllm_research/`, `qwen3090_research/` are git-ignored vendored checkouts; not ours to review.

## 0. How the evidence was obtained

Nothing in this report is guessed. Every finding below was verified by reading the code and, where marked **MEASURED**, by running it:

| What was run | Result |
|---|---|
| `py_compile` + all 7 runnable test scripts | all pass (exit 0) |
| AST sweep for bare/broad excepts, mutable defaults, unused imports, non-ASCII strings | results in §0 table + F-17 |
| `diag.hint(ik_llama llama-server.exe)` | **7.04 s wall, 458 MiB peak** |
| `diag.vram_snapshot()` ×3 | 1.21 s cold, 0.05 s warm |
| `diag.gguf_metadata()` over all 21 GGUFs on `G:\Ai\Models` | 3–10 ms each, MoE detection correct |
| `ModelLibraryDialog` open ×2 + 1 keystroke, instrumented | **29 GGUF header reads + 2 rglob walks + 1 config rewrite per open** |
| `ModelLibraryDialog` search filter + `_pick()` | **wrong model selected** (proved) |
| `_dsh_upsert_local_llama` on a copy of the real `settings.yaml.imported` | port update correct, idempotent |
| Hermes port regex on a copy of the real `config.yaml` | writes on every keystroke, including empty port |
| `TerminateProcess(0xFFFFFFFF, 1)` (the pattern in `test_job_tree.py`) | **returns 0, GetLastError 6** |
| `scripts/test_job_tree.py` run | exit 0 — while its "hard kill" never happened |

**Validation gate used** (what CI would run if there were CI):

```bat
python -m py_compile launcher.py scripts\engine_diag.py scripts\test_*.py benchmarks\systematic_bench.py
set QT_QPA_PLATFORM=offscreen && python scripts\test_library_e2e.py
python scripts\test_preset_desc.py
python scripts\test_lib_fit_dots.py
```

No linter, type checker, formatter or test runner exists in this repo (nothing in `.venv`, no CI, no config files). Findings that a linter would have caught are listed in **F-17**.

## 1. Findings summary

Severity: **C**ritical (wrong behaviour / data loss) · **H**igh (defeats a documented invariant, or a live hang/freeze) · **M**edium · **L**ow.

| ID | Sev | Where | One-line |
|---|---|---|---|
| F-01 | **C** | `launcher.py:960-965` | Library search filter → wrong model is selected and launched |
| F-02 | **H** | `launcher.py:2397-2425` | Port field writes the user's Hermes/DSH YAML on every keystroke, no backup, no validation |
| F-03 | **H** | `scripts/test_job_tree.py:45` | The job-tree safety-net test cannot perform its kill — it is vacuous |
| F-04 | **H** | `scripts/engine_diag.py:51` | `hint()` freezes the GUI 7 s and reads 458 MiB to parse a 4 KB import table |
| F-05 | **H** | `launcher.py:933-936` | Path-separator mismatch makes every Library open re-scan all headers |
| F-06 | **M** | `launcher.py:1708-1744` | "Streamed" download buffers the whole asset in RAM (~3× size) |
| F-07 | **M** | `launcher.py:1759-1764` | `extractall` without member-path validation (zip-slip) |
| F-08 | **M** | `launcher.py:1946` | A completely full GPU (`free == 0`) silently disables the VRAM guard |
| F-09 | **M** | `launcher.py:2202-2215` | A bad VRAM measurement permanently poisons `vram_records.json` and blocks launches |
| F-10 | **M** | `launcher.py:2318-2338` | Health timer never stops → a thread + HTTP poll every 3 s forever (open since 2026-07) |
| F-11 | **M** | `scripts/probe_hardware.py:87` | Hardcoded `D:` drive crashes the probe on any other drive |
| F-12 | **M** | `scripts/test_vram_e2e.py:32-35` | Test rewrites the user's real `launcher_config.json`, Hermes and DSH configs |
| F-13 | **M** | `benchmarks/systematic_bench.py` | 3 bare `except`, unguarded `choices[0]`, 90 s wasted per dead config, broken arg splitting |
| F-14 | **M** | `launcher.py:1975,2248` | Cyrillic in a user-facing string; locale-dependent error matching |
| F-15 | **L** | `launcher.py:69` / `update_opencode_models.py:139` | The same "upsert a DSH provider block" logic exists twice, with different error semantics |
| F-16 | **L** | `update_opencode_models.py:163-215` | YAML validation silently no-ops; non-atomic write of a user-owned file |
| F-17 | **L** | several | Dead imports, dead parameters, SyntaxWarning, unreachable branch, cross-class averaging |
| F-18 | **L** | `scripts/package_release.py:63` | Hardcoded ik_llama commit hash — rebuild packaging silently SKIPs |
| F-19 | **L** | `scripts/smoke_test.py` | No client timeout (can hang forever); stream never closed |
| F-20 | **L** | `launcher.py:48-49` | `Path("")` when APPDATA is unset → discovery resolves against CWD |

**Verified correct — do not "fix" these:** `save_config` merge pattern (regression-locked by `test_config_persistence.py`); `_dsh_upsert_local_llama` port update (correct and idempotent on the real file); `gguf_metadata` (3–10 ms, correct MoE detection on all 21 files); `setup_job_tree` ctypes signatures (but **not** its limit constant — §6.7); `_offer_shrink_context` math; the KVarN/q4_0/`-np 1`/`-c 98304` tuning facts in `AGENTS.md` (all match the code and scripts).

## 2. Findings in detail

### F-01 · CRITICAL — Library search filter selects the wrong model

**Where:** `launcher.py:840-878` (`_refill`) and `launcher.py:960-965` (`_pick`)

**Symptom.** With any text in the Library search box, picking a row loads a *different* model than the one clicked — then writes that wrong path into `launcher_config.json` and the recent-model history, and launches it.

**Root cause.** `_refill()` stores the **unfiltered** list in `self._entries`, then only *displays* the rows that match the filter:

```python
self._entries = self._visible_entries()      # full list, 29 items
for e in self._entries:
    if needle and needle not in base.lower():
        continue                             # skipped in the WIDGET only
    self.list_w.addItem(...)
```

`_pick()` then maps the widget row straight onto the unfiltered list:

```python
row = self.list_w.currentRow()               # index into the FILTERED widget
self.selected_path = self._entries[row]["path"]   # index into the UNFILTERED list
```

**MEASURED.** Filter `qwen` on the real 29-entry library → 16 visible rows. Clicking visible row 3 (`mmproj-Qwen3VL-8B-Instruct-F16.gguf`, 1.1 GB) returned
`...Heretic\gemma-4-26b-a4b-it-heretic.q4_k_m.gguf` (15.7 GB MoE). Unrelated file.

**Why the tests miss it.** `scripts/test_library_e2e.py:105` asserts only the *row count* after filtering (`rows_qwen <= len(dlg._entries)`), and `:108` calls `_pick()` with row 0 on an *unfiltered* list — the only case where the indices agree.

**Fix.** Keep a parallel list of what is actually shown and index that.

```python
# launcher.py — in ModelLibraryDialog
def _refill(self):
    self._entries = self._visible_entries()
    snap = self._current_snapshot()
    ...
    needle = self.search_ed.text().strip().lower()
    self.list_w.clear()
    self._visible: list[dict] = []          # NEW: what the widget shows
    for e in self._entries:
        base = os.path.basename(e["path"])
        if needle and needle not in base.lower():
            continue
        self._visible.append(e)             # NEW
        ... self.list_w.addItem(...)
    if self._visible:                       # was: setCurrentRow(0)
        self.list_w.setCurrentRow(0)

def _pick(self):
    row = self.list_w.currentRow()
    if not (0 <= row < len(self._visible)):  # was: self._entries
        return
    self.selected_path = self._visible[row]["path"]
    self.accept()
```

Also initialise `self._visible: list[dict] = []` next to `self._entries` in `__init__`.

**Locking test** (add to `test_library_e2e.py`, after the filter check):

```python
# search filter must not desync the pick index
dlg.search_ed.setText("qwen")
n = dlg.list_w.count()
dlg.list_w.setCurrentRow(min(3, n - 1))
dlg._pick()
assert dlg.selected_path, "nothing selected"
assert os.path.basename(dlg.selected_path) in dlg.list_w.currentItem().text(), \
    f"picked {dlg.selected_path} but row shows {dlg.list_w.currentItem().text()}"
dlg.search_ed.setText("")
```

**Consequence / risk of fixing.** None — the unfiltered path keeps identical indices. Touches only the dialog; no config or preset behaviour changes.

### F-02 · HIGH — the Port field rewrites the user's client configs on every keystroke

**Where:** `launcher.py:1318` (`self.port_entry.textChanged.connect(self._on_port_changed)`) and `2397-2425`

**Symptom.** Typing in the Port field persists `http://127.0.0.1:8/v1`, then `:80/v1`, then `:808/v1` into `~/.hermes/config.yaml` and `~/.dsh/settings.yaml`, one write per character, with no backup and no validation. Abandon the edit (or crash mid-typing) and both clients point at a port that does not exist.

**Evidence (MEASURED, on copies of the real files).** Feeding `"8099"`, `"80"`, `"8080"` and `""` through the exact regex used by `_on_port_changed` produced `:8099/v1`, `:80/v1`, `:8080/v1` and `:*/v1`. The empty-port case is guarded in the launcher (`if not port: return`) but the *partial* values are not, and the DSH helper itself will happily emit `http://127.0.0.1:/v1` (verified via `_dsh_upsert_local_llama(content, "", "")`).

**Root cause.** A side-effecting write is wired to `textChanged` instead of a commit signal. `AGENTS.md` documents "keep `~/.dsh/settings.yaml.pre-*` backups if you hand-edit it" — the launcher creates none, yet it is the one doing the editing.

**Fix.** Commit on `editingFinished`, validate the port, and back up before writing — the same discipline `scripts/update_opencode_models.py:211-215` already uses.

```python
# launcher.py — _build_ui(), signal wiring
self.port_entry.editingFinished.connect(self._on_port_changed)   # was: textChanged
self.host_entry.editingFinished.connect(self._on_port_changed)

def _on_port_changed(self):
    self._update_preview()
    port = self.port_entry.text().strip()
    host = self.host_entry.text().strip() or HOST
    if not port.isdigit() or not (1 <= int(port) <= 65535):
        self._log(f"Port {port!r} is not a valid port — client configs not touched")
        return
    for path, rewrite, label in (
        (HERMES_CONFIG, hermes_port_rewrite, "Hermes"),
        (DSH_SETTINGS, dsh_port_rewrite, "DSH"),
    ):
        if not path:
            continue
        try:
            content = path.read_text(encoding="utf-8")
            new_content = rewrite(content, host, port)
            if new_content == content:
                continue
            shutil.copy2(path, path.with_name(
                path.name + f".pre-enginebay-{time.strftime('%Y%m%d-%H%M%S')}"))
            path.write_text(new_content, encoding="utf-8")
            self._log(f"{label}: port -> {port}")
        except Exception as e:
            self._log(f"Cannot update {path}: {e}")
```

with the two rewrites factored out as pure module-level functions (testable, no Qt):

```python
def hermes_port_rewrite(content: str, host: str, port: str) -> str:
    return re.sub(r'(local-llama:.*?base_url:\s+)http://([^:]+):\d+',
                  rf'\1http://\2:{port}', content, flags=re.DOTALL)

def dsh_port_rewrite(content: str, host: str, port: str) -> str:
    new, _ = _dsh_upsert_local_llama(content, host, port)
    return new
```

**Consequence.** The port stops syncing while the user is still typing — which is the point. Anything that reads the client configs between keystrokes sees the old (valid) port instead of an invalid one.

### F-03 · HIGH — the job-tree test cannot perform its own kill

**Where:** `scripts/test_job_tree.py:43-45`

**Symptom.** `scripts/test_job_tree.py` prints `parent: hard self-kill (TerminateProcess)` and exits 0 — but no hard kill ever happened. The test that is supposed to prove "orphaned llama-server.exe holding VRAM is impossible" cannot detect a broken job.

**Evidence (MEASURED).** The line is:

```python
ctypes.windll.kernel32.TerminateProcess(ctypes.windll.kernel32.GetCurrentProcess(), 1)
```

`GetCurrentProcess()` is called **without** `restype = ctypes.c_void_p`, so the 64-bit pseudo-handle `0xFFFFFFFFFFFFFFFF` arrives as the Python int `-1`. Passing that to `TerminateProcess` with no `argtypes` sends it as a 32-bit argument; the call **fails**: verified directly — `TerminateProcess(0xFFFFFFFF, 1)` returns `0` with `GetLastError() == 6` (`ERROR_INVALID_HANDLE`). The script then simply runs off the end of the file and exits normally, which reaps the child through the *graceful* path — exactly the scenario the test claims to exclude.

This is the same trap `AGENTS.md` documents for `setup_job_tree()`, reintroduced in the test.

**Fix.**

```python
import ctypes  # noqa: E402
k = ctypes.windll.kernel32
k.TerminateProcess.restype = ctypes.c_int
k.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
k.GetCurrentProcess.restype = ctypes.c_void_p          # <- the missing line
me = k.GetCurrentProcess()
print("parent: hard self-kill (TerminateProcess) on handle", hex(me), flush=True)
r = k.TerminateProcess(me, 1)
if r == 0:
    # Never let this pass silently again: a vacuous test is worse than none.
    print(f"FATAL: TerminateProcess failed, GetLastError={k.GetLastError()}",
          file=sys.stderr, flush=True)
    sys.exit(2)
```

And assert the outcome from the *caller* side (the child must die within N seconds):

```python
deadline = time.time() + 15
while time.time() < deadline and child.poll() is None:
    time.sleep(0.5)
assert child.poll() is not None, "child survived the parent's hard kill"
```

**Consequence.** The test starts failing loudly if the job mechanism is ever broken — which is what it was written for.

### F-04 · HIGH — `hint()` freezes the GUI for 7 s at every launch

**Where:** `scripts/engine_diag.py:51` (`pe_imports` → `Path(path).read_bytes()`), called from `launcher.py:1844`

**Symptom.** Clicking **Start Server** hangs the whole GUI, then the server starts.

**Evidence (MEASURED).** `diag.hint('ik_llama.cpp/versions/15dddc6/llama-server.exe')` → **7.04 s wall, 458 MiB peak traced allocation**. The graph walk parses `ggml.dll` (233 MB), `ggml-cuda.dll` (141 MB) and `cublasLt64_13.dll` (**470 MB**) — each fully read into RAM to look at a ~4 KB import table. And `launcher.py:1844` calls it **synchronously on the GUI thread** (the later call in `_on_process_exit:2337` correctly uses a worker thread).

**Root cause.** `pe_imports` reads the entire file. Nothing in the parse needs more than the headers plus the section table, which live in the first few KB.

**Fix.** Bounded read. The PE import directory name lives in the header, but RVAs can point far into the file — so mmap and read only the ranges actually referenced, exactly the pattern `gguf_metadata()` already uses.

```python
def pe_imports(path: str | os.PathLike) -> list[str]:
    import mmap
    with open(path, "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return _pe_imports_buf(data, size)
```

with `_pe_imports_buf(data, size)` holding the existing body (a `mmap` object supports slicing, `len()` and `find`, so the current code works unchanged — only `read_bytes()` becomes `open`/`mmap`). Peak memory drops from 458 MiB to ~0; the parse becomes I/O-bound on a few pages.

Additionally, move the pre-launch check off the GUI thread:

```python
# launcher.py:1842 — run the DLL check in a worker, like _on_process_exit does
if diag is not None:
    self._set_status("checking DLLs…")
    def dll_check():
        try:
            problem = diag.hint(binary)
        except Exception:
            problem = ""
        self._dll_result_signal.emit(problem or "")
    threading.Thread(target=dll_check, daemon=True).start()
    …  # continue the launch when the signal returns
```

**Consequence.** Startup stays responsive; VRAM/DLL diagnostics still run before every launch.

### F-05 · HIGH — every Library open re-reads every GGUF header

**Where:** `launcher.py:925-936` (`_ensure_scan`), `launcher.py:942-958` (`_rescan`), `launcher.py:501-506` (`library_root_from_cfg`)

**Symptom.** Opening the Library dialog always performs a full scan — 29 GGUF header reads, 2 recursive directory walks and a rewrite of `launcher_config.json` — even when the cache is warm. On a large model library on a slow disk this is seconds of stall on every open.

**Evidence (MEASURED, instrumented counters).**

```
model_root: G:/Ai   cache entries: 29
after open #1: {'meta': 29, 'scan': 2, 'save': 1}   rows: 29
after open #2: {'meta': 58, 'scan': 4, 'save': 2}   rows: 29
after 1 keystroke: {'meta': 58, 'scan': 5, 'save': 2}   rows: 16
```

**Root cause — separator mismatch.** `ModelLibraryDialog._load_or_ask_root()` stores `chosen[0]` from `QFileDialog.selectedFiles()`, which on Windows returns **forward slashes** (`G:/Ai`). `scan_library()` produces cache keys via `str(Path(...))`, i.e. **backslashes** (`G:\Ai\Models\...`). `_ensure_scan` then tests:

```python
indexed = sum(1 for path, v in lib.items()
              if v.get("meta") and str(path).startswith(self.root))
```

`"G:\\Ai\\Models\\x".startswith("G:/Ai")` → always `False` → `indexed == 0` → `_rescan()` on every open. The documented design ("opening the dialog = cheap stat validation") never takes effect.

**Fix.** Normalise both sides once, in a helper used by every path comparison:

```python
def _norm(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))

def _under(path: str, root: str) -> bool:
    try:
        return Path(_norm(path)).is_relative_to(_norm(root))
    except AttributeError:      # Python < 3.9
        return _norm(path).startswith(_norm(root) + os.sep)
```

Use `_under(path, self.root)` in `_ensure_scan`, and normalise when *storing* too, so the two never diverge again:

```python
# _load_or_ask_root / _change_root
self.cfg["model_root"] = str(Path(chosen[0]).resolve())
```

**Also fix the per-keystroke cost** (same code path): `_refill()` runs `scan_library()` (a full `rglob`) **and** `diag.vram_snapshot()` (1.21 s on the first call, MEASURED) on every `textChanged`. Cache the scan for the lifetime of the dialog:

```python
def _visible_entries(self) -> list[dict]:
    if self._scan_cache is None:
        by_path = {e.get("path"): e for e in scan_library(Path(self.root))}
        self._scan_cache = by_path
    ...
```
(`search_ed.textChanged` → `_refill`, which now only re-filters.) Invalidate `self._scan_cache` in `_rescan`/`_change_root`.

**Consequence.** The Library opens in milliseconds with a warm cache; behaviour with a cold cache is unchanged.

**Note.** `scripts/test_lib_fit_dots.py:69-72` "verifies" `_ensure_scan` by re-implementing the same broken predicate inline and asserting a stub has 0 entries — it enshrines the bug instead of covering it. Replace that check with one that builds a real cache under a real root and asserts `_ensure_scan` does **not** rescan (count `gguf_metadata` calls, as in the measurement above).

### F-06 · MEDIUM — "streamed" download buffers the whole asset in RAM

**Where:** `launcher.py:1708-1744` (`fetch`) and `1746-1774` (`worker`)

**Symptom.** Downloading a large engine build uses roughly **three times** the archive size in RAM, and `launcher_config.json`/`README.md` describe the fetch as "streamed 256 KB chunks".

**Root cause.** The 256 KB chunk loop only feeds the progress label; every chunk is appended to a list, joined into one `bytes`, and then wrapped in `io.BytesIO` for `zipfile`. Peak = archive + joined copy + extraction.

**Fix.** Stream into a real file, then open the zip from disk; drop the dead code in the same function (`stall` is assigned but never incremented, `expect_mb` is never used, the `finally: pass` at `:1771` is a no-op).

```python
def fetch(url: str, label: str, dest: Path):
    last_err = None
    for attempt in (1, 2, 3):
        try:
            if attempt > 1:
                self._set_progress_signal.emit(f"retry {attempt}/3: {label}...")
                time.sleep(2 * attempt)
            req = urllib.request.Request(url, headers={"User-Agent": "LLM-Launcher"})
            open_fn = opener.open if opener else urllib.request.urlopen
            with open_fn(req, timeout=30) as resp, open(dest, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                got = 0
                while True:
                    buf = resp.read(256 * 1024)
                    if not buf:
                        break
                    out.write(buf)
                    got += len(buf)
                    self._set_progress_signal.emit(
                        f"{label}: {got // (1024**2)} / {(total or got) // (1024**2)} MB")
            if total and got != total:
                raise IOError(f"truncated: {got} of {total} bytes")
            if got < 1024:
                raise IOError(f"suspiciously small ({got} bytes) — likely an error page")
            return
        except Exception as e:
            last_err = e
            dest.unlink(missing_ok=True)
    raise IOError(f"{label}: {last_err}")
```

and in `worker`, extract from disk, cleaning up on failure:

```python
cudart_zip, llama_zip = dest_dir / "cudart.zip", dest_dir / "llama.zip"
fetch(cudart_url, "downloading 1/2 (cudart)", cudart_zip)
...
try:
    with zipfile.ZipFile(cudart_zip) as zf: _safe_extract(zf, dest)
finally:
    cudart_zip.unlink(missing_ok=True); llama_zip.unlink(missing_ok=True)
```

**Consequence.** Peak RAM ≈ 0 instead of ~3× asset size; a failed download no longer leaves a partial directory that `_refresh_versions_list` never re-reads.

### F-07 · MEDIUM — `extractall` without member-path validation

**Where:** `launcher.py:1759-1764`

**Symptom.** A release asset (or a MITM on a plain-HTTP mirror) containing `..\..\..\Windows\System32\evil.dll` or an absolute path would be written outside `versions_dir`.

**Fix.**

```python
def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    base = dest.resolve()
    for member in zf.namelist():
        target = (base / member).resolve()
        if not target.is_relative_to(base):
            raise IOError(f"refusing to extract outside {base}: {member}")
    zf.extractall(dest)
```

**Consequence.** None for legitimate assets (their members are already relative).

### F-08 · MEDIUM — a completely full GPU disables the VRAM guard

**Where:** `launcher.py:1945-1947`

```python
free_mb = snap.get("free_mb")
if not free_mb:
    return "ok", params      # can't measure → status quo
```

`free_mb == 0` means "the GPU is full", not "cannot measure", and `not 0` is `True`. The guard silently launches into the worst case.

**Fix.**

```python
if free_mb is None:
    return "ok", params      # genuinely unmeasurable (PDH/DXGI down)
if free_mb <= 0:
    ...  # treat as red even without a measurement
```

Apply the same `is None` test in `ModelLibraryDialog._refill:851` (`ceiling_mb = (total_mb - 600) if total_mb else free_mb`) so a `total_mb` of 0 does not silently fall back to `None`.

### F-09 · MEDIUM — one bad VRAM measurement blocks launches forever

**Where:** `launcher.py:2202-2215`

`used = now - self.vram_baseline_mb` has no sanity bounds. If another application allocates or releases VRAM between the two snapshots, the delta is wrong — and `save_vram_record` writes it permanently. Because a *measured* value is what makes the guard show the modal (`:1977`), a single inflated record makes every later launch of that model show the red dialog until the file is hand-edited.

**Fix.** Bound it against the model's own file size and refuse to record the implausible:

```python
used = now - self.vram_baseline_mb
try:
    weights_mb = os.path.getsize(model) // (1024 * 1024)
except OSError:
    weights_mb = None
lo, hi = 64, (weights_mb * 3 + 8192) if weights_mb else 64 * 1024
if not (lo <= used <= hi):
    self._log(f"VRAM: implausible load delta {used} MB — not recorded")
    return
```

**Also:** the context is parsed twice — `vram_need_key()` already extracts it, then `:2212-2213` re-runs the same regex inline. Extract it once:

```python
def _ctx_from_params(params: str) -> str:
    m = re.search(r"(?:^|\s)(?:-c|--ctx-size)\s+(\d+)", params)
    return m.group(1) if m else "?"
```
and have `vram_need_key()` use it.

### F-10 · MEDIUM — the health timer never stops (open since the 2026-07 audit)

**Where:** `launcher.py:2318-2338` (`_on_process_exit`)

The previous audit's finding #4 was never applied: `_on_process_exit` clears `self.process` and re-enables the buttons, but never stops `self._health_timer`. `_check_health` therefore spawns a **new thread** and an HTTP request every 3 s for the rest of the launcher's life, even with no server running. (`_check_health` is otherwise correct — the worker thread and the `with` from findings #1/#2 of that audit are in place.)

**Fix.**

```python
def _on_process_exit(self):
    ...
    self.monitoring = False
    if getattr(self, "_health_timer", None) and self._health_timer.isActive():
        self._health_timer.stop()
```

and restart the timer in `_start_server()` next to `self.start_btn.setEnabled(False)` so monitoring resumes with a launch.

### F-11 · MEDIUM — `probe_hardware.py` crashes on any drive but D:

**Where:** `scripts/probe_hardware.py:87` — `shutil.disk_usage("D:/")`

Uncaught `FileNotFoundError` if the process is not on `D:`. This contradicts the repo's own portability requirement ("paths come from env vars, no hardcoded paths", repeated in `start-llama.bat`, `AGENTS.md`, `README.md`).

**Fix.**

```python
drive = os.path.splitdrive(os.path.abspath(__file__))[0] or os.path.splitdrive(os.getcwd())[0]
total, used, free = shutil.disk_usage(drive + "/")
print(f"  {drive}: Total {total/1024**3:.0f} GB, Free {free/1024**3:.0f} GB")
```

Also replace the `2>/dev/null` bash-ism at `:92` with a plain `shutil.which("llama-server")`.

### F-12 · MEDIUM — `test_vram_e2e.py` rewrites the user's live configuration

**Where:** `scripts/test_vram_e2e.py:18-19, 32, 35`

Constructing `LLMLauncher()` runs `_ensure_provider()` and `_ensure_dsh_provider()` (`launcher.py:1009-1011`), which **write to `~/.hermes/config.yaml` and `~/.dsh/settings.yaml`**. Then:

- `w.port_entry.setText("8099")` → `textChanged` → `_on_port_changed()` → rewrites the user's Hermes config to port **8099** (see F-02);
- `w._start_server()` → `launcher.py:1899` `save_config({**self.cfg, ...})` overwrites the real `launcher_config.json` (model, binary, host, port, params) — the very file `test_library_e2e.py` carefully monkey-patches to protect.

**Why it has not bitten yet (MEASURED):** `~/.dsh/settings.yaml` does not exist on this box (`find_dsh_settings()` → `None`), and `~/.hermes/config.yaml` is still on port 8888, so the test has not been run since `_on_port_changed` gained the DSH branch. One run would silently repoint the user's clients at 8099.

**Fix.** Give the test the same isolation the library test already has:

```python
real_cfg_file = launcher.CONFIG_FILE
scratch = Path(tempfile.mkdtemp()) / "launcher_config.json"
launcher.CONFIG_FILE = scratch
launcher.HERMES_CONFIG = None      # do not touch the user's clients
launcher.DSH_SETTINGS = None
try:
    ...
finally:
    launcher.CONFIG_FILE = real_cfg_file
```

plus `timeout`-bounded waits instead of the 180 s deadline, and assert on `free` release with a retry rather than a single `assert free2 > free_mb` (flaky if any other GPU consumer moves in the 3 s window).

### F-13 · MEDIUM — `benchmarks/systematic_bench.py` robustness

**Where:** `scripts`-adjacent `benchmarks/systematic_bench.py`

| Line | Issue | Fix |
|---|---|---|
| 47, 102, 105 | bare `except:` / `except: pass` | `except Exception:` and log |
| 75 | `data["choices"][0]["message"]` on an error response → `IndexError`, which escapes `run_config` and **leaks the running llama-server** (13.5 GB VRAM) | check `resp.status` / `data.get("choices")`, and wrap `run_config` in `try/finally: stop_server(proc)` |
| 119 | `wait_for_server(90)` does not notice a dead child → 90 s wasted per failing config (the 2026-07 audit's #5, only half fixed) | pass `proc` in and `if proc.poll() is not None: return False` |
| 30 | `extra_args.split()` breaks any quoted path (`--chat-template-file "C:\path with space\x.jinja"`) | `shlex.split(extra_args, posix=False)` — the same convention `launcher.resolve_param_paths` uses |
| 57 | model name in the payload hardcoded to `Qwen3.6-27B.i1-IQ4_XS-attn_qkv-IQ4_XS.gguf`, unrelated to `MODEL` | derive from `os.path.basename(MODEL)` (or `--alias`) |
| 7 | docstring `\p` invalid escape → `SyntaxWarning` on every run | make the docstring raw |
| 149-173 | configs use `-c 131072` and `q8_0` KV, i.e. exactly what `AGENTS.md` records as measured-slower; the "best" picker can therefore advertise a config the project has ruled out | comment the configs as a deliberate sweep, or cap them at 96K/q4_0 |

### F-14 · MEDIUM — untranslated / locale-dependent user-facing strings

**Where:** `launcher.py:1975` and `launcher.py:2248`

- `:1975` — `approx = " (estimate — уточнится после первого запуска)"` is shown in the log/status bar. Russian inside an otherwise English UI.
- `:2248` — `b"\u043d\u0435 \u043d\u0430\u0439\u0434\u0435\u043d" in err` matches a **Russian** `taskkill` error message. On an English Windows install the comparison never matches (the English "not found" is still checked, so it degrades rather than breaks).

**Fix.** `approx = " (estimate — refined after the first launch)"`; for the error match, rely on `r.returncode == 0 or proc.poll() is not None` and drop the locale-specific string entirely.

### F-15 · LOW — the "upsert a DSH provider block" logic exists twice

**Where:** `launcher.py:69-97` (`_dsh_upsert_local_llama`) and `scripts/update_opencode_models.py:139-160` (`upsert_opencode_free`)

Both functions carry the same block-boundary regex and the same `"llm-pi-ai:\n  providers:"` marker handling, but with **different failure semantics**: the launcher silently returns `(content, False)` when the marker is missing (so `_ensure_dsh_provider` logs nothing and the user never learns the provider was not registered), while the script raises `RuntimeError`. Two copies of a YAML-mutation rule on the same user-owned file is a drift trap.

**Fix.** Extract one helper, keep the two behaviours as an explicit argument:

```python
def upsert_provider_block(content: str, name: str, block: str, *, strict: bool):
    """(new_content, changed). Only the <name> block is touched."""
    block_re = re.compile(rf"(    {re.escape(name)}:.*?)(?=\n    \S|\n  \S|\Z)", re.DOTALL)
    m = block_re.search(content)
    if m:
        if m.group(1) == block:
            return content, False
        return content[:m.start()] + block + content[m.end():], True
    marker = "llm-pi-ai:\n  providers:"
    if marker not in content:
        if strict:
            raise RuntimeError("settings.yaml has no `llm-pi-ai: providers:` section")
        return content, False
    return content.replace(marker, marker + "\n" + block, 1), True
```

Host it in a new `scripts/dsh_config.py` (imported by `launcher.py` next to `engine_diag`, and by `update_opencode_models.py`); `_dsh_upsert_local_llama` keeps its narrower "patch the port only" body and delegates the create path, `upsert_opencode_free` becomes a three-line wrapper. If you would rather not add a module, add a test that runs both functions over the same sample YAML and asserts identical block boundaries.

### F-16 · LOW — `update_opencode_models.py`: validation that can silently no-op, non-atomic write

**Where:** `scripts/update_opencode_models.py:163-169, 204-215`

1. `validate_yaml()` returns silently when PyYAML is missing, so the documented "always validates the result with `yaml.safe_load` before writing" guarantee can be a no-op on a machine without PyYAML. Make it explicit:

```python
def validate_yaml(text: str) -> None:
    try:
        import yaml
    except ImportError:
        raise RuntimeError("PyYAML is required to edit settings.yaml safely — pip install pyyaml")
    try:
        yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise RuntimeError(f"refusing to write invalid YAML: {e}")
```

2. `args.settings.write_text(...)` truncates the user's file in place. A sibling temp file plus `os.replace()` (atomic on Windows) means a crash mid-write cannot destroy it:

```python
tmp = args.settings.with_name(args.settings.name + ".tmp")
tmp.write_text(new_content, encoding="utf-8")
os.replace(tmp, args.settings)
```

3. `_verify_model`'s `except ImportError: return True` is unreachable — `verify_models` already checked the import and returned early. `True` ("assume available") is also the wrong default for a filter whose job is to drop unavailable models; make it `raise`.

### F-17 · LOW — dead code, dead imports, warnings

| Where | Issue |
|---|---|
| `launcher.py:23` | 7 unused `QtGui` imports: `QPalette, QColor, QFont, QIcon, QSizePolicy, QScrollArea, QFrame` |
| `launcher.py:1724,1731` | `stall` assigned, never incremented — the "30 s max stall between reads" claim in the docstring is only the socket timeout |
| `launcher.py:1708` | `expect_mb` parameter never used (both call sites pass `0`) |
| `launcher.py:1771-1772` | `finally: pass` |
| `launcher.py:553-579` | `_dense_overhead_mb` averages overhead across *all* records, mixing model classes (MoE vs dense), so a MoE record drags the dense estimate down. Group by arch or by `size_label` |
| `scripts/update_opencode_models.py:105` | `import curl_cffi  # noqa: F401` then `_verify_model` imports it again |
| `scripts/test_*.py` | unused imports: `json` (`test_lib_fit_dots`, `test_library_e2e`, `test_vram_e2e`), `re` (`test_launcher_smoke`), `json`+`tempfile` (`test_library_e2e`), `os` (`update_opencode_models`) |
| `test_lib_fit_dots.py:30,44` | `hasattr(launcher, "load_vram_records")` guards a function that always exists; `need == 15204` is a magic number tied to the current file size — derive it from the record instead of hardcoding |
| `test_library_e2e.py:39` | the docstring says "temp ROOT" but it is the fixed `scripts/_libtest_tmp/`; keep the comment honest about the sandbox constraint |
| `launcher.py:104-111` | `_PATH_ARG_FLAGS` lists `--lookup-cache-static/-dynamic` and `--prompt-cache`; confirm those flags still exist in the shipped engine builds before relying on them |

### F-18 · LOW — release packaging hardcodes the ik_llama commit

**Where:** `scripts/package_release.py:63`

`ik_dir = REPO / "ik_llama.cpp" / "versions" / "15dddc6"` — after an ik_llama rebuild at a new commit the script prints `SKIP` (or silently packages a stale directory), even though its own help says "re-run with `--ik`". `start-llama.bat` hardcodes the same `15dddc6` default.

**Fix.** Discover the built version:

```python
ik_root = REPO / "ik_llama.cpp" / "versions"
cands = [d for d in ik_root.iterdir() if d.is_dir()
         and (d / "llama-server.exe").exists()] if ik_root.is_dir() else []
if not cands:
    print("SKIP: no built ik_llama under ik_llama.cpp/versions/")
    return 0
ik_dir = max(cands, key=lambda d: d.stat().st_mtime)
```

then use `ik_dir.name` in the archive paths and warn when it differs from what `start-llama.bat` points at.

### F-19 · LOW — `smoke_test.py` can hang forever

**Where:** `scripts/smoke_test.py:26, 70`

The `OpenAI` client has no timeout, so a stalled server blocks the smoke test indefinitely; the streaming test never closes the stream. `OpenAI(base_url=..., api_key=..., timeout=30.0, max_retries=0)` and `with client.chat.completions.create(...) as stream:` fix both.

### F-20 · LOW — Hermes discovery can resolve against the CWD

**Where:** `launcher.py:48-49`

`Path(os.environ.get("APPDATA", ""))` yields `Path("")` == `Path(".")` when `APPDATA` is unset, so the candidate becomes `./hermes/config.yaml` relative to the process CWD. Guard it:

```python
for var in ("APPDATA", "LOCALAPPDATA"):
    base = os.environ.get(var)
    if base:
        candidates.append(Path(base) / "hermes")
```

## 3. Suggested order of work

1. **F-01, F-02** — user-visible wrong behaviour / config corruption. Small, local, both carry a locking test.
2. **F-04, F-05** — the two performance/hang defects; both measured, both one-function fixes.
3. **F-03, F-12** — test integrity; without these the remaining fixes cannot be trusted.
4. **F-06 … F-11, F-13, F-14** — robustness, in file order.
5. **F-15 … F-20** — cleanup; safe to batch.

Every fix above preserves existing behaviour except where the behaviour *is* the defect. None of them changes launch parameters, presets, or the engine registry.

## 4. Remaining concerns — not safely fixable automatically

1. **`~/.dsh/settings.yaml` is missing on this box**, while `~/.dsh/` holds 17 `settings.yaml.pre-*` backups, a `settings.yaml.broken-20260826-210916.bak`, `settings.yaml.bak` and `settings.yaml.imported`. The launcher's DSH path is therefore dormant *and* untested against the real file — I verified the regex against `settings.yaml.imported` on a copy (it works), but I cannot prove what removed `settings.yaml`. **Do not run `test_vram_e2e.py` or the port-sync path until F-02/F-12 are applied**, and consider restoring `settings.yaml` from `.imported` (with a fresh backup) so the integration is exercised.
2. **No CI exists.** Nothing runs these tests automatically; the gate in §0 is manual. A GitHub Actions workflow running the four offscreen tests on `windows-latest` would catch F-01/F-03-class regressions. Out of scope for a report-only pass.
3. **`vram_records.json` is machine-local state that the guard treats as truth.** Its entries were measured under a different driver/OS state; stale numbers make the red modal misleading. Consider timestamp-based expiry (records older than N days fall back to the estimate path).
4. **`benchmarks/systematic_bench.py` and `scripts/_research_moe/*` launch real servers** and are the only provenance for the tuning facts in `AGENTS.md`. They are research tools, not part of the gate; F-13 makes them safer to re-run but not reproducible.
5. **`_download_paired` has no integrity check** beyond `Content-Length`. A per-release SHA-256 (GitHub publishes `*.sha256` for some assets, or pin a digest in the script) would close F-07 for real rather than partially.

## 5. Assumptions made

1. **No code was changed.** `ReviewPrompt.txt` asks both "don't change anything in the code" (§60) and "add or update tests where needed" (§9). I resolved that contradiction toward report-only: every fix and every test is written out above, ready to apply.
2. **No commit was made** (your decision), even though §41 of the prompt asks to commit first. The audit baseline is the working tree described at the top.
3. **Engine tuning data treated as authoritative.** The MoE/VRAM numbers in `AGENTS.md`/`dev_guide.md` were not re-derived — except where the code contradicted them, in which case I reported the code (F-05's separator mismatch invalidates the documented "cheap stat validation" design).
4. **`G:\Ai\Models` (21 GGUFs) is the model library** used for every live measurement; findings that depend on it are marked MEASURED.
5. **`dev_guide.md` §4b is stale** (it claims `--n-cpu-moe` counts from the last layers upstream). `AGENTS.md` records the source-verified correction. I did not edit `dev_guide.md`; flagging it as a follow-up.
6. **Severity is judged from the user's perspective**, not code size: a 12-line bug that loads the wrong model (F-01) outranks a 100-line refactor.
7. **Windows-only.** All `ctypes`, PDH/DXGI and `taskkill` findings assume the supported platform; POSIX paths are out of scope.

---

# Independent verification pass — 2026-10-13 (second reviewer)

Every finding above was re-checked against the code. **No source file was modified.** This pass
was read-only on the repository: the only tracked file it touches is this one. Scratch scripts
lived in `%TEMP%\ebaudit\` (outside the repo).

## 6.0 What was actually executed

| Check | Command / probe | Result |
|---|---|---|
| Compile gate | `python -m py_compile` over `launcher.py`, all `scripts/*.py`, `benchmarks/systematic_bench.py` | exit 0, but `SyntaxWarning: invalid escape sequence '\p'` at `systematic_bench.py:7` |
| Test gate | all 7 runnable `scripts/test_*.py`, offscreen, exit codes captured individually | **all exit 0** — §0's claim holds |
| User-config watch | sha256 of `launcher_config.json`, `vram_records.json`, `~/.hermes/config.yaml`, `~/.dsh/settings.yaml` before/after every test | `~/.hermes/config.yaml` **changed** (see N-03) |
| F-01 repro | real 29-entry library, filter `qwen` → 16 rows, `_pick()` on rows 0/1/3/5 | **4/4 mismatches** (row 3: shows `mmproj-Qwen3VL-8B-Instruct-F16.gguf` → picks `gemma-4-26b-a4b-it-heretic.q4_k_m.gguf`) |
| F-03 probe | `kernel32.GetCurrentProcess()` with default ctypes sigs | returns `-1`; `TerminateProcess(-1, 1)` → `0`, `GetLastError()==6` — kill never happens |
| F-04 probe | `diag.hint()` per engine, `tracemalloc` | ik_llama: **458.4 MiB peak**, 0.44 s warm; upstream b11541: 8.8 MiB / 0.57 s; beellama v0.4.5: 8.6 MiB / 0.38 s |
| F-05 repro | dialog opened twice + 1 keystroke, `scan_library`/`gguf_metadata`/`save_config` instrumented, `CONFIG_FILE` → scratch | open#1 `scan=2 meta=29 save=1`; open#2 `scan=4 meta=58 save=2`; 1 keystroke `scan=5` — matches §0 exactly |
| F-05 premise | real config | `model_root = 'G:/Ai'`, cache keys are backslash paths → `startswith` is **False** |
| F-10 | `_health_timer` occurrences in source | 3 hits (create/connect/start) — **no `stop()` anywhere** |
| F-14 | real `~/.hermes`, `taskkill` probe | both claims reproduced (see 6.2) |
| F-17 | AST unused-import sweep | exactly the 7 `QtGui` names at lines 23–24 |
| F-17 last row | flag strings inside the shipped binaries | see N-06: the flag set is both over- and under-inclusive |

**Side effect this pass caused, and how it was undone.** The documented gate itself rewrites the
user's Hermes config (N-03). Before running the gate I copied `~/.hermes/config.yaml` to
`%TEMP%\ebaudit\backup_before_gate\`; after the run the live file differed. I restored it from
that snapshot — verified byte-identical on disk (16804 bytes, sha256 `1cd733fe80ef19de`). The
mutated version is kept for inspection at `%TEMP%\ebaudit\hermes_config_AFTER_gate.yaml`.
This is not a test artefact: it is F-02 firing through the project's own gate.

## 6.1 Verdict ledger

| ID | Verdict | Basis |
|---|---|---|
| F-01 | **CONFIRMED** | reproduced 4/4; independent of the author's 29-file library |
| F-02 | **CONFIRMED, understated** | see N-03: not keystrokes only — preset apply / state restore hit it too, and the gate does it on every run |
| F-03 | **CONFIRMED** | measured identical failure of the kill |
| F-04 | **CONFIRMED with corrections** | 458 MiB peak reproduced to 0.1 MiB; the 7 s / 458 MiB is ik_llama-only (6.2) |
| F-05 | **CONFIRMED** | predicate false on the real config; instrumented counts match §0 exactly |
| F-06 | **CONFIRMED (code-level)** | `b"".join(chunks)` → `io.BytesIO`; dead `stall`/`expect_mb`/`finally: pass`; the "3x peak" factor was **not** re-measured with a live download |
| F-07 | **REFUTED — measured, see §6.8** | `extractall` ×2, no member validation in our code, but `zipfile.extractall` sanitises traversing names itself: 0 escapes out of 7 hostile members |
| F-08 | **CONFIRMED** | `not free_mb` treats full GPU as "cannot measure" |
| F-09 | **CONFIRMED (code-level)** | `used = now - baseline` with no upper bound; not reproduced live (needs a real launch) |
| F-10 | **CONFIRMED** | no `stop()` call exists |
| F-11 | **CONFIRMED (code-level)** | hardcoded `"D:/"`; does not reproduce on this box (D: exists); the `2>/dev/null` stray-file risk did **not** materialise (6.2) |
| F-12 | **CONFIRMED, scope too narrow** | the live offender inside the documented gate is `test_preset_desc.py` (N-03) |
| F-13 | **CONFIRMED** | every item reproduced or read out; SyntaxWarning measured (N-05 adds one more) |
| F-14 | **CONFIRMED** | both strings present; one detail corrected (6.2) |
| F-15 | **CONFIRMED** | duplicate rule, `silent-return` vs `RuntimeError` (fix over-engineered — 6.4) |
| F-16 | **CONFIRMED** | silent no-op without PyYAML; non-atomic write; unreachable `except ImportError` in `_verify_model` |
| F-17 | **MOSTLY CONFIRMED — one claim is wrong** | 7 unused imports exact; `_dense_overhead_mb` claim disproved (6.2) |
| F-18 | **CONFIRMED** | hardcoded `15dddc6` as source dir *and* archive prefix |
| F-19 | **CONFIRMED, incomplete** | no timeout + unclosed stream, plus the exit-code bug (N-07) |
| F-20 | **CONFIRMED (code-level)** | `Path("")` → `.` |

## 6.2 Corrections to the findings as written

1. **F-04 is engine-scoped, and its headline number is cache-dependent.** The 458.4 MiB peak is
   real and reproducible (it is `cublasLt64_13.dll`, 458.42 MiB, read whole), but it happens
   **only on the ik_llama engine**: that build ships a monolithic 7.71 MiB `llama-server.exe`
   whose *load-time* imports include `ggml.dll` (233 MiB) and `cublasLt64_13.dll`. The upstream
   (b11541) and beellama (v0.4.5) builds ship a 0.01 MiB stub exe plus `*-impl.dll`; their
   import graph stops at small DLLs — measured peak **8.8 MiB / 8.6 MiB**, wall 0.57 s / 0.38 s.
   So "clicking Start freezes the GUI for 7 s and reads 458 MiB" is true for the primary
   (ik_llama) path and should say so; for the other two engines the defect is ~0.5 s of frozen
   UI, not 7 s. Wall time is also disk-cache dependent: I measured 0.44 s warm on ik_llama
   against the report's 7.04 s cold. The **memory** claim (458 MiB) and the fix (mmap + worker
   thread) are unaffected — the fix is right and should still be applied to all three engines.
2. **F-17's `_dense_overhead_mb` claim is wrong as stated.** The report says the average "mixes
   model classes (MoE vs dense), so a MoE record drags the dense estimate down". It cannot:
   `_dense_overhead_mb` only appends `mb - fmb` when `mb > fmb`, and every MoE record on this box
   has a *file size larger than its footprint*, so it is skipped. Measured on the live data:
   IQ4_XS 1559 MB, IQ4_KT 909 MB, Magistry-24B 864 MB are averaged (mean **1110 MB**); the
   Qwen3.6-35B-A3B MoE record contributes `-12182` and is **excluded**. The residual defect is
   different and still real: one global average is applied to every dense model regardless of
   architecture, quant or context, and the spread across three 24–27B records is already 1.8x —
   at the VRAM edge that is ±650 MB of error in a fit dot. Fix: group by `arch`/`size_label`/ctx,
   or fall back to the flat buffer when the group is not represented — **not** "exclude MoE".
3. **F-12's scope is too narrow, and its live case is in the standard gate.** F-12 names
   `test_vram_e2e.py` (dormant here: `~/.dsh/settings.yaml` does not exist). But
   `scripts/test_preset_desc.py` — required by the AGENTS.md minimum gate — constructs
   `launcher.LLMLauncher()`, which calls `_ensure_provider()` and `_ensure_dsh_provider()`, and
   then calls `preset_combo.setCurrentText("Qwen3.8-27B (ik_llama pure)")`. That preset carries
   `port: 8080`, `_on_preset_selected` does `port_entry.setText("8080")`, and the `textChanged`
   hook rewrites the **real** `~/.hermes/config.yaml` from `:8888` to `:8080`. Measured: same
   byte length (16804), different hash, no backup, on an ordinary gate run. Separately,
   `test_launcher_smoke.py` opens `ModelLibraryDialog` against the real config without patching
   `CONFIG_FILE`, so `_ensure_scan` → `_rescan` → `save_config` rewrites the real
   `launcher_config.json` (currently byte-identical, so latent, not yet harmful).
4. **F-14's locale detail.** The Russian `taskkill` literal is dead code on **both** locales, not
   only on English installs: `err` is raw stdout bytes lowercased, `taskkill` writes its message
   in the OEM codepage (cp866 here — the message this box produced decoded as
   "системе не удается найти указанный путь"), while the literal is UTF-8. The English
   `b"not found"` check is the only one that can ever fire, so the `returncode == 0 or
   proc.poll() is not None` simplification the report proposes is the correct call.
5. **F-11's `2>/dev/null` consequence is milder than implied.** Under `shell=True` on Windows the
   command runs through `cmd.exe`, where the redirect target is not `/dev/null`: cmd fails to
   open it,
   prints a locale error to stderr and continues. Measured: no stray file was created, exit 0,
   stdout `NOT_FOUND`. Still worth replacing with `shutil.which`, but it is a cosmetic bug, not a
   file-creating one.

## 6.3 New findings (verified, not in §1–§2)

### N-01 · CRITICAL — the "Who holds VRAM" dialog crashes the launcher and takes the server with it

**Where:** `launcher.py:2141` (inside `_show_vram_holders`, `launcher.py:2114`)

```python
item = QListWidgetItem(          # launcher.py:2141
    f"{prefix}{h['name']}  —  {h['mb']} MB  (pid {h['pid']})")
```

`QListWidgetItem` is **never imported**. `launcher.py:23` imports four `QtGui` names and
`launcher.py:26-29` imports `QtWidgets` names — `QListWidgetItem` is not among them, and it is
not bound in the module namespace. Proof: `eval("QListWidgetItem('x')", vars(launcher))` raises
`NameError: name 'QListWidgetItem' is not defined`.

**Why it is critical.** The statement sits inside a loop over `snap["holders"]`, so it fires as
soon as one process holds VRAM (14 holders on this box). The function is reachable only from the
red VRAM dialog's "Who holds VRAM…" button — i.e. exactly when the user is at the VRAM edge and
needs the diagnostic. Worse, the exception escapes a Qt slot, and PyQt6's default policy for an
unhandled exception in a slot is `qFatal()`/`abort()` — measured with an offscreen probe:
the process dies with exit code **0xC0000409** (the same code AGENTS.md records for the `q2_0`
KV crash). Since `setup_job_tree()` puts the launcher in a `KILL_ON_JOB_CLOSE` job, that abort
closes the last job handle and **reaps the running `llama-server.exe`** (this last step is by
documented design, not directly re-measured here). Net effect: the button that exists to rescue
a tight-VRAM launch destroys the running model instead.

**Fix:** add `QListWidgetItem` to the `PyQt6.QtWidgets` import. One token. A linter would have
caught it — which is the point worth recording: §0 says "findings a linter would have caught are
in F-17", and F-17 lists seven imports that are *unused* while missing the one that is *undefined*.

**Locking test:** instantiate the row widget in the launcher namespace, or assert that every
`QtWidgets` name referenced in `launcher.py` is importable — a three-line AST check that would
have caught this and costs nothing to keep.

### N-02 · HIGH — `_ensure_provider()` injects the Hermes block three times

**Where:** `launcher.py:1029-1042`

```python
insert_marker = "providers:"
...
new_content = content.replace(insert_marker, insert_marker + "\n" + provider_block)
```

`str.replace` without a count. The real `~/.hermes/config.yaml` contains the substring
`providers:` **three** times: the top-level `providers:` key, the `fallback_providers:` key
(it contains `providers:`), and a documentation comment near the end
("Supported providers:"). Simulated on a copy of the real file with the existing `local-llama`
key neutered (the only state in which this path runs — the function returns early when
`local-llama:` is present):

```
lines added: 15 (5 lines x 3 sites)

providers:
+  local-llama:            <- correct (site 1)
fallback_providers:
+  local-llama:            <- injected into a YAML *list* (site 2)
   - zyloo
# Supported providers:
+  local-llama:            <- injected into a comment block (site 3)
```

Site 2 produces a mapping where a sequence is expected, i.e. a document that
`yaml.safe_load` rejects — Hermes would fail to start with a parse error. Site 3 injects live YAML
into a commented region. This is the same failure class as F-02 (writing a JSON/YAML file the
user owns without validation), on the *create* path, and §2 never examined `_ensure_provider`.

**Fix:** anchor the insertion at the top-level key (`re.sub(r"(?m)^providers:\s*$", ..., count=1)`) *and*
validate the result with `yaml.safe_load` before writing, with a timestamped backup — the
discipline `update_opencode_models.py` already uses. A minimal version, without adding a YAML
dependency to the launcher: refuse to write when the marker count is not exactly 1, and log it.

**Note for the record:** the failure needs `local-llama:` to be absent, and §4.1 already observed
that `~/.dsh/settings.yaml` *disappeared* on this box. If the same happened to the Hermes provider
block, the next launcher start would have silently corrupted the file. Worth checking
`~/.hermes/config.yaml.pre-*` backups for a corrupted copy.

### N-03 · HIGH — the documented gate rewrites live client configuration

Covered numerically in 6.2(3). Two points belong in the fix list rather than the appendix:

1. `scripts/test_preset_desc.py` must get the same isolation `test_library_e2e.py` already has —
   `launcher.CONFIG_FILE` → scratch **and** `launcher.HERMES_CONFIG = None`,
   `launcher.DSH_SETTINGS = None` — applied *before* `LLMLauncher()` is constructed.
2. `scripts/test_launcher_smoke.py` needs the `CONFIG_FILE` patch too (it currently writes the real
   file, byte-identically today only because the scan happens to reproduce itself exactly).
3. Ordering: this isolation is a **prerequisite** for the F-02 fix, not an afterthought.
   If F-02 is fixed with `editingFinished` only, the programmatic preset path stops syncing at
   all — and if the sync is instead re-attached to preset application (see 6.4), the gate would
   start corrupting the file again unless the tests are isolated first.

### N-04 · MEDIUM — any slot exception aborts the app (no `sys.excepthook`)

Measured: an unhandled exception inside a Qt slot terminates the process with `0xC0000409`
(PyQt6 default = `qFatal`). Nothing in `launcher.py` installs `sys.excepthook` or
`threading.excepthook`. Combined with the `KILL_ON_JOB_CLOSE` job, **every** latent UI exception
(N-01 is just the first one found) is a service outage: the launcher dies and the model server
dies with it.

**Fix:** install `sys.excepthook` (and `threading.excepthook`) early in `main()` that logs the
traceback to the log view and shows a message box, so a slot bug degrades to an error dialog
instead of an abort. Keep the job object — the goal (no orphaned VRAM holders) is right; only the
failure mode is wrong. This is a small, contained change with a large blast-radius reduction, and
it is also what would have turned N-01 into a visible bug report instead of a silent disappear.

### N-05 · MEDIUM — `systematic_bench.py` can silently benchmark a stale server

Beyond F-13's leak: `wait_for_server()` polls the **port**, not the child. If a crash (or the
`IndexError` F-13 identifies) leaves a server alive on 8099, then for every later config the new
child dies on the busy port while `wait_for_server` sees the *old* server healthy — returns
`True`, `run_test()` measures the stale server, and the results are recorded under the new
config's name. The sweep would then report near-identical numbers for different configs, and the
"best config" picker would be picking noise. This is a data-trust issue for the tuning provenance
(`scripts/_research_moe/RESEARCH.md`, AGENTS.md's measured tables), not just a process leak.

**Fix:** F-13's `finally: stop_server(proc)` **and** pass `proc` into `wait_for_server` so a dead
child fails fast **and** a pre-existing listener is detected (e.g. probe the port *before*
starting, and refuse to run if it is already answering).

### N-06 · MEDIUM — `_PATH_ARG_FLAGS` is both over- and under-inclusive

Measured against the shipped ik_llama binary (the only one of the three with visible flag
strings; upstream/beellama are stub exes with the parser in `llama-server-impl.dll`):

| Flag | In the binary | In `_PATH_ARG_FLAGS` |
|---|---|---|
| `--chat-template-file`, `--mmproj`, `--prompt-cache`, `--lookup-cache-static/-dynamic` | yes | yes |
| `--grammar-file`, `--lora`, `--lora-scaled`, `--model-draft`, `--control-vector`, `--control-vector-scaled` | **yes** | **no** |
| `--prompt-cache-file` | **no** | yes |

Consequence of the gap: `resolve_param_paths()` absolutises only the listed flags, so a preset
with a *project-relative* argument for any of the six missing flags (e.g. `--grammar-file
configs/x.gbnf`, or a draft model for `--model-draft`) is handed to the server verbatim and
resolved against the launcher's CWD — which is not the repo directory when the GUI is started
from `Launcher.vbs`. The model itself is safe (`-m` gets an absolute path), so this is latent
until someone writes such a preset. The over-inclusive entry is harmless (a flag that does not
exist is never matched).

**Fix:** add the six, drop `--prompt-cache-file`, and add a test that every entry in
`_PATH_ARG_FLAGS` appears in at least one shipped `llama-server.exe` and that the known
path-taking flags are all present.

### N-07 · LOW — `smoke_test.py` reports success on a failed streaming test

`scripts/smoke_test.py:97` prints `All smoke tests passed!` unconditionally. Test 3's handler
(`except Exception as e: print(f"  FAIL — {e}")`) neither exits non-zero nor sets a flag, so a
broken streaming path still yields exit 0 and a green headline. Test 1 and 2 do call `sys.exit(1)`.
F-19 fixes the hang; this fixes the lie.

**Fix:** count failures and `return 1` at the end, with the summary line derived from the count.

## 6.4 Review of the proposed fixes — consequences checked

Each §2 patch was re-read against the call sites. Verdicts: **safe as written**, **safe with an
amendment**, or **needs rework**.

| Fix | Verdict | What I checked |
|---|---|---|
| F-01 | **safe** | `_visible` mirrors the widget 1:1, so filtered and unfiltered indices coincide again; the `_visible: list[dict] = []` init in `__init__` is **mandatory**, not cosmetic — if the root is unset or vanished, `_ensure_scan` returns before `_refill` ever runs and `_pick` would hit `AttributeError` on an uninitialised `self._visible` (today it early-returns on `row < 0`). The proposed locking test is valid (`list_w` rows end with the basename, and `accept()` does not clear the widget). |
| F-02 | **safe with an amendment — see below** | idempotence confirmed (both rewrite functions return the same text for an unchanged port); validation kills the `:8` / `:80` / `:*/v1` corruption. |
| F-03 | **safe** | the corrected signatures match what `setup_job_tree()` already does; the caller-side `child.poll()` assertion is what makes the test non-vacuous. |
| F-04 | **safe** | mmap keeps the existing slice/`find`/`len` usage intact (the body is index-based, no `.read()`), so the parse is unchanged. The worker-thread variant needs a queued-signal continuation, otherwise the launch proceeds before the check returns. |
| F-05 | **safe with an amendment** | storing `str(Path(chosen[0]).resolve())` is compatible with `_visible_entries`, which looks cache keys up against `str(Path)` from `scan_library` — both yield backslash form on Windows, so the cache stops being orphaned. Amendment: `_refill` also calls `diag.vram_snapshot()` on every keystroke (measured 0.06 s warm / 0.91 s cold); caching only the scan leaves a PDH + DXGI query per character. Hoist the snapshot too (once per dialog open). |
| F-06 | **safe** | `dest.unlink(missing_ok=True)` needs 3.8+ (repo requires 3.11); retry-by-reopen truncates correctly; partial files no longer reach `_refresh_versions_list`. |
| F-07 | **safe** | `(base / member).resolve()` also rejects absolute members (an absolute right operand wins in `pathlib`, then fails the relative check), so drive-absolute and `..` members are both covered. |
| F-08 | **needs rework — see below** | the `is None` split is right; the follow-up "treat as red even without a measurement" collides with the guard contract. |
| F-09 | **safe** | bounds are sane (64 MB floor already exists in code as `used < 64`; the ceiling `3 x weights + 8192` cannot reject a legitimate measurement); `_ctx_from_params` has exactly two call sites, both in this file. |
| F-10 | **safe** | `_on_process_exit` is the single funnel for both Stop and crash (via `_read_output`'s `finally`), so stopping there covers every path; restarting in `_start_server` after a successful `Popen` is the right hook (a failed launch leaves monitoring off, which is correct). |
| F-12 | **safe, incomplete** | needs N-03's two extra files; the `finally` restore pattern is the one `test_library_e2e.py` already uses. |
| F-13 | **safe, incomplete** | add N-05; keep `stop_server` in a `finally` around both `wait_for_server` *and* `run_test`. |
| F-15 | **over-engineered** | the two functions are not the same operation: the launcher patches only `baseURL`, the script replaces a whole block. A shared helper with a `strict` flag adds a new module imported by the single-file launcher — against the repo's "single file by design" and "no abstraction for single-use code" rules. The cheaper option the report itself offers (a test asserting both produce identical block boundaries) achieves the anti-drift goal. |
| F-16 | **safe with a consequence** | `validate_yaml` raising makes PyYAML mandatory for that script, and `requirements.txt` does not list it — either add `pyyaml` there or accept the loud failure (the message does name the install command). Note the timestamped backup already exists *before* the write, so "cannot destroy it" was already true; `os.replace` is still the right addition. |
| F-17 | **safe, minus one item** | the 7 `QtGui` names are unused (AST-verified), so the whole import line can go — **if** N-01's missing import is added in the same edit. Drop the `_dense_overhead_mb` item (6.2.2) and replace it with the per-arch/ctx grouping issue. |
| F-18 | **safe** | `max(..., key=st_mtime)` picks the most recent build; the "use `ik_dir.name` in the archive paths" part must be applied to both the source dir *and* the zip prefix, or the asset layout changes. |
| F-19 | **safe, incomplete** | add N-07. |
| F-20 | **safe** | guard on a non-empty env value only. |

### F-02: the amendment matters (functional regression)

`editingFinished` alone fixes the corruption but **removes the documented sync from the workflow it
was built for**. `QLineEdit.setText()` does not emit `editingFinished`, and the port is changed
programmatically in three places: `_load_saved_state` (startup), `_on_preset_selected`
(`if "port" in p`), and any future engine-switch path. Seven presets carry `port: 8080` — that is
*the* documented way to move the clients between 8080 and 8888 (AGENTS.md: 8080 = Qwen, 8888 =
Gemma/MoE). Under the patch as written, applying `Qwen3.8-27B (ik_llama pure)` would no longer
repoint Hermes at 8080, and the user would silently talk to the wrong port. That is a real loss of
function, not a cleanup.

Recommended shape — keep the invariant *"the clients follow a port that is committed and valid"*,
and reach it from both entry points:

```python
def _sync_client_ports(self, host: str, port: str):
    """Both writes, validated, backed up once per session. Idempotent."""

# wiring
self.port_entry.editingFinished.connect(self._on_port_changed)      # commit on focus-out/Enter
# end of _on_preset_selected, after host/port are applied:
self._sync_client_ports(self.host_entry.text().strip() or HOST,
                        self.port_entry.text().strip() or PORT)
```

Consequences of this shape: keystroke garbage is gone (only validated ports are ever written);
preset-driven switching still works; `_load_saved_state` stays silent (no write at startup — an
improvement over today). One ordering detail I did **not** verify: that focus-out (`editingFinished`)
fires before `clicked` when the user edits the port and immediately presses Start. Qt emits the
focus change on mouse-press and `clicked` on release, so the sync should land first — but this is
worth a two-minute manual check rather than an assumption, and the F-02 test should cover it.

Prerequisite: N-03. As soon as the preset path syncs again, `test_preset_desc.py` is a
config-corrupting test unless it is isolated first.

### F-08: the amendment matters (invariant conflict)

`_vram_guard`'s contract (documented in AGENTS.md and in its own docstring) is: red **with a
measured need** asks; red **with only an estimate** warns and launches, because "an estimate must
never block a first launch". The proposed `if free_mb <= 0: ...  # treat as red even without a
measurement` would block on a *full GPU plus an estimate* — exactly the first-launch case the rule
exists to protect. Correct split:

```python
if free_mb is None:      # genuinely unmeasurable (PDH/DXGI down) -> status quo
    return "ok", params
if free_mb <= 0:         # GPU full: measured need -> red modal; estimate -> yellow + launch
    ...                  # (falls through to the existing measured/unmeasured branches)
```

With the `not free_mb` short-circuit replaced by this, the existing branches already do the right
thing: `free_mb >= need_mb or not measured` sends an estimate to the yellow path, and a measured
need at `free_mb == 0` reaches `_vram_red_dialog`. So the fix is a two-line change, and the
report's extra sentence is the one thing in §2 that would introduce a regression.

## 6.5 Revised priority order

The two new destructive findings outrank everything in §3's step 1, and both are small:

1. **N-01** (missing import) — one line, prevents a crash that kills the running server.
2. **N-02** (provider injection) — small, prevents YAML corruption of a user-owned file.
3. **N-03** (isolate `test_preset_desc.py` + `test_launcher_smoke.py`) — prerequisite for F-02.
4. **F-01, F-02** (with 6.4's amendment) — user-visible wrong behaviour, both carry a locking test.
5. **N-04** (excepthooks) — small change, turns every future slot bug from an abort into a dialog.
6. **F-04, F-05** (with the snapshot hoist) — the measured performance defects.
7. **F-03, F-12** — test integrity.
8. Everything else per §3.

## 6.6 Still unverified by this pass

1. **F-06's "~3x the asset size" peak** — code-level confirmed (`b"".join(chunks)` + `BytesIO`),
   but I did not run a real 581 MB download to measure the peak. Direction and mechanism are not in
   doubt; the factor is the author's measurement, not mine.
2. **F-09's real-world occurrence** — needs a live launch with a foreign VRAM allocator inside the
   load window. The missing upper bound is code-confirmed; the "one bad measurement blocks launches
   forever" outcome is a plausible consequence, not a reproduction.
3. **F-12's live path** — deliberately not run (it would rewrite the user's configs and needs the
   GPU). Its *sibling* case (N-03) was measured instead.
4. **The job-object consequence in N-01** — I measured the abort (0xC0000409) and the
   `KILL_ON_JOB_CLOSE` design is documented, but I did not watch a server die as a result.
5. **The report's 7.04 s cold-cache figure** — reproduced only warm (0.44 s); the 458 MiB peak
   matched to 0.1 MiB. Disk-cache state explains the gap, but the cold number is the author's.
6. **`editingFinished` vs `clicked` ordering** (6.4) — not tested.
7. **All live-GPU tuning numbers** in AGENTS.md / `scripts/_research_moe/RESEARCH.md` — untouched,
   as in §5.3.

## 6.7 F-21 (new) — the job-object safety net was disabled by one wrong constant

**Where:** `scripts/engine_diag.py:598` (`JOB_OBJECT_LIMIT_BREAKAWAY_OK`), used by
`setup_job_tree()`. Found and fixed 2026-10-13 while executing §4.D (F-03), so it carries a new
ID rather than belonging to the first pass.

**What.** The constant was `0x1000`. The real value is `0x0800`; `0x1000` is
`JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK` — *"processes created after this flag is set do not join
the job"*. So the mechanism whose entire purpose is "no orphaned `llama-server.exe` holding VRAM"
put the launcher into the job and then let every child silently out of it. After a launcher crash
the server survives with the model still resident, and nothing reports a problem: the three
kernel32 calls all return TRUE, `setup_job_tree()` returns True, and `main()` prints *"job tree:
active (children die with this process)"*. This is the failure mode §6.2.4 and the F-03 report
were circling.

**Measured** — three levels, with a real hard kill (`TerminateProcess(GetCurrentProcess(), 1)`),
aliveness checked by image name *and* process creation time (so a recycled PID cannot pass):

| variant | child in the parent's job | child after the parent died | runs |
|---|---|---:|---|
| no job (negative control) | False | alive | 3/3 |
| `0x1000`, shipped | **False** | **alive** | 8/8 |
| `0x0800` (fixed) | True | dead | 6/6 |

The discriminator is `IsProcessInJob(child, NULL)`: `False` means the child never joined the job
at all — the silent-breakaway signature, not a missing kill flag.

**Fix.** One constant, plus a regression lock. `scripts/test_job_tree.py` (rewritten per §4.D) now
runs a **no-job negative control first** (the child must survive, or the absence check would be
vacuous), then asserts the child's death. Verified to fail on the old code (exit 1,
`child_same_job=False`, "child survived a hard-killed parent") and to pass on the fixed code.
Each defect was isolated on the shipped function, one variable at a time: constant-wrong-only →
fails, order-changed-only → passes.

**A false lead, recorded so nobody repeats it.** Cycling the two kernel32 calls (assign self
before setting the limits) looked like a second defect for several rounds: in that order a
replica read `LimitFlags` back as `0x0` and the child survived. The replica was wrong, not the
code — it assigned `info.LimitFlags` on a ctypes struct whose field is
`BasicLimitInformation.LimitFlags`, so no flags were set at all. Re-measured cleanly, the call
order is irrelevant and `AGENTS.md`'s documented order was restored verbatim. The lesson is the
audit's own rule: a plausible failure is not evidence until the variant that *should* pass does.

**Closes §6.6.4** — the server's death, and its non-death, were watched on the real function.

## 6.8 F-07 re-measured — no zip-slip on this interpreter (won't fix)

The first pass called F-07 CONFIRMED on a code reading: two `extractall` call sites with no
member validation of our own. Measured before writing a guard, that reading does not produce a
vulnerability on this interpreter. `zipfile.extractall` sanitises the member names itself.

Re-measured 2026-10-13 (Python 3.13, `%TEMP%\ebwavetest\zip_slip_probe.py`), one archive holding
every traversal shape — `../evil_rel.txt`, `..\evil_backslash.txt`, `sub/../../evil_deep.txt`,
`C:/evil_absolute.txt`, `D:/evil_drive.txt`, `/evil_rooted.txt`, plus a benign file:

| hostile members in | escapes outside `dest` | where they landed |
|---:|---:|---|
| 7 (5 traversal/absolute shapes) | **0** | all inside `dest`, flattened except `sub\evil_deep.txt` |

So a `_safe_extract()` guard would defend against an attack the stdlib already neutralises — code
for an unreachable scenario, which the remediation plan's own rule 1 (surgical, cause not symptom)
forbids. **Decision: not fixed, deliberately.** The plan entry and the wave-D row are marked
accordingly so the audit and the plan no longer contradict the measurement.

**Residual risk, stated rather than hidden:** the guarantee is the stdlib's, not ours, so it
depends on the interpreter the launcher runs under (3.11+ per `pyproject.toml`; verified on 3.13)
and on `os.replace`/symlink behaviour we do not control. If the download path ever extracts an
archive produced by an untrusted party into a directory that already contains symlinks, revisit
this — the measurement above covers name traversal only.

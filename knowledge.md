# knowledge.md — EngineBay

Condensed working knowledge for agents and contributors. Sources of truth (read these
for detail): `AGENTS.md` (measured constraints, build steps, gotchas) and
`scripts/_research_moe/RESEARCH.md` (raw MoE benchmark campaign data).

## What this is

Windows-only **llama.cpp launcher**: a PyQt6 GUI (`launcher.py`) that wraps **three**
`llama-server` engines behind one OpenAI-compatible API (port **8080** or **8888**) for the
Hermes CLI and DeepSeek Harness GUI.

Target box: RTX 4070 Ti SUPER 16 GB, i7-5820K (6 cores), CUDA 13.1.
Reference result: Qwen3.8-27B IQ4_KT/KS, 96K context, pure mode, **35.9 t/s** (ik_llama).

Engines: upstream `llama.cpp`, `BeeLlama.cpp` (fork, KVarN KV cache), `ik_llama.cpp`
(fork, source-built — only engine that reads trellis quants IQ4_KT/KS).

## Where the code lives

| Path | Role |
|---|---|
| `launcher.py` (~2.5k lines) | **The whole app**: GUI (`LLMLauncher`, `ModelLibraryDialog`), `ENGINES` registry, presets, VRAM guard, version downloader, client-config sync. Single file by design — do not split without a reason. |
| `launcher.py:269` `ENGINES` dict | Multi-engine extension point: `label`, `repo`, `api`, `versions_dir`, `classify()`, `default_params`, optional `incompatible_params`. |
| `scripts/engine_diag.py` | Portable helpers + CLI: `check <exe>` (PE import walk → missing DLLs), `vram` (PDH+DXGI free VRAM + holders), `gguf <file>` (arch/ctx/blocks/MoE from a bounded header read). `setup_job_tree()` lives here (dependency-free ctypes). |
| `launcher_presets.json` | Saved presets — **params/host/port only, never model paths**. Every preset needs a non-empty `desc`. |
| `configs/inference.env`, `configs/*.jinja` | Server params and chat templates. |
| `scripts/test_*.py` | The test suite (standalone scripts, not pytest). |
| `benchmarks/systematic_bench.py`, `scripts/_research_moe/` | Benchmark harness and the 2026-09/10 MoE research campaign. |
| `start-llama.bat`, `start-beellama.bat`, `stop-llama.bat`, `launch-hermes-llama.bat`, `Launcher.vbs`, `setup-deps.bat`, `build-ikllama.bat`, `build-beellama.bat` | Console / GUI entry points. |

## Commands

Install (one-time):

```bat
setup-deps.bat
:: or
pip install -r requirements.txt      :: PyQt6, openai, httpx
```

Run:

```bat
Launcher.vbs                          :: GUI, no terminal
python launcher.py                    :: GUI from a terminal

set MODEL_GGUF=<path> && start-llama.bat      :: ik_llama, port 8080
start-beellama.bat                            :: BeeLlama KVarN preset
launch-hermes-llama.bat                       :: server + Hermes client
python scripts/smoke_test.py                  :: needs a running server
python scripts/probe_hardware.py              :: GPU/CPU/RAM detection
```

Minimum verification gate before committing (run with `.venv\Scripts\python.exe`):

```bat
python -m py_compile launcher.py
python -c "import json;[json.load(open(f,encoding='utf-8')) for f in ('launcher_presets.json','launcher_config.json')]"
python scripts/test_preset_desc.py
set QT_QPA_PLATFORM=offscreen && python scripts/test_library_e2e.py
```

Other tests: `scripts/test_library_e2e.py`, `test_config_persistence.py`, `test_engine_diag.py`,
`test_gguf_meta.py`, `test_gguf_moe.py`, `test_health_timer.py`, `test_lib_fit_dots.py`,
`test_job_tree.py`, `test_launcher_smoke.py`, `test_no_live_writes.py`, `test_pure_helpers.py`,
`test_release_tools.py`, `test_smoke_exit.py`, `test_vram_e2e.py`. The
`*_e2e`/`*_smoke`/`*_fit_dots` ones need the real GPU and models on `G:\Ai\Models`;
`test_job_tree.py` spawns and hard-kills its own children and needs neither.
`test_no_live_writes.py` runs the others and fails if any of them touches a live config.

**No CI, no pytest, no lint/format config.** "Tests" are these scripts, run directly.

## Hard constraints (measured — do not "fix")

- **`-c 98304` (96K)** is optimal; 128K drops decode 35.9 → 32.1 t/s.
- **KV cache `q4_0` for both K and V.** `q8_0` kills speed; `q2_0` crashes qwen35 (0xC0000409).
  KVarN (`kvarn5`/`kvarn4` + `--kv-tail-tokens 1024`) is BeeLlama-only and dense-qwen35-only —
  it costs speed on MoE archs.
- **`-np 1` is mandatory** — auto-parallel makes 4 slots × 96K KV → VRAM overflow, ~3.8 t/s.
- **`--reasoning auto` + `--jinja` on qwen35** (Qwen3.8-27B): `--reasoning off` breaks tool
  requests. Qwen3.6-27B and Gemma use `--reasoning off`. Engine `default_params` ship `off`;
  the Qwen3.8 presets override it.
- **`--n-cpu-moe N` moves the FIRST N layers' experts to CPU** (beellama and upstream). It is
  a no-op on dense Qwen3.8-27B. The opposite claim in `dev_guide.md` §4b is **stale**.
- **CPU/FFN offload is always slower on this 6-core CPU** (8 layers on CPU → 5.7 t/s). Keep the
  whole model in VRAM where it fits.
- **`--override-tensor` on ik_llama takes a SPACE, not `=`**
  (`--override-tensor "blk\.6\.ffn_.*=CPU"`); the `=` form exits 1 with help text.
- **Ports never mix:** 8080 = Qwen3.6/3.8-27B, 8888 = Gemma 4 26B / Agentic / all MoE presets.
- **`--cache-ram` (default 8192 MiB)** is the RAM prompt-state cache — ~30× on repeated agent
  requests (26.5 s warmup → 0.86 s repeat). Never tune it off.

### The VRAM-edge law (MoE)

Fewer CPU-expert layers is **not** faster: once the GPU share exceeds VRAM the driver silently
spills to WDDM shared memory and decode craters (33 → 6 t/s). Optimum = largest GPU share that
fits with **~600+ MB headroom**; the cliff is one expert layer wide.

| Model | Preset | Config | Decode | Prefill | Free |
|---|---|---|---:|---:|---:|
| Qwen3.6-35B-A3B Q6_K | `(Bee MoE)` | `--n-cpu-moe 21`/40, `-b 2048 -ub 512 -t 5 -tb 6` | 29.6 t/s | 420 t/s | 650 MB |
| Gemma-4-26B-A4B Q4_K_M | `(Bee MoE)` | `--n-cpu-moe 6`/30, same base | 47.5 t/s | 1530 t/s | 660 MB |
| Qwen3.6-35B-A3B Q6_K | `(MoE cache)` | `-cmoe --moe-cache-mib 11500` | **40.8** warm | ~250 | 1043 MB |
| Gemma-4-26B-A4B Q4_K_M | `(MoE cache)` | `-cmoe --moe-cache-mib 10500` | **72.2** warm | ~1101 | 1006 MB |

- MoE cache (`--moe-cache-mib`, upstream ≥ **b11541**, `llama.cpp/versions/b11541-cuda-13.4/`)
  is decode-only (≤32-token batches; prefill keeps the CPU path). LRU is **cold after load** —
  first ~200 tokens are slow. **Never combine with `--fit`** (under-reserves → ~200 MB free →
  spill → 3.65 t/s).
- Measured negatives, don't retry blindly: MTP draft on the A3B; KVarN on MoE; `-ub 1024` at
  the edge; `-t 6` (25.2 vs 29.0 at `-t 5` — keep `-t 5 -tb 6`); configs with <200 MB headroom;
  upstream b10712 / ik_llama on MoE.
- ik_llama is for the **dense IQ4_KT/KS niche only**, not for MoE.

## Launcher internals worth knowing

- **VRAM guard** (`_vram_guard`, 512 MB reserve): green = silent launch; yellow = log +
  statusbar; red with a **measured** need = modal every launch; red with only an **estimated**
  need = warn and launch. Presets are never modified by the guard. Need comes from
  `vram_records.json` (key `engine|model-basename|c<ctx>`, PDH system-wide delta around "model
  loaded"); fallback = file size + `VRAM_BUF_EST_MB`.
- **Library fit dots** compare against `total − 600 MB`, not live free (WDDM evicts dwm/chrome).
  MoE files get a ⚫ `[MoE offload]` marker instead of a red dot. A companion draft is a
  separate `mtp-*` file; a model merely *named* `*-MTP` is not a draft.
- **Job Object** (`setup_job_tree()` in `main()` before QApplication): launcher puts itself in
  a `KILL_ON_JOB_CLOSE | BREAKAWAY_OK` job and leaks the handle → child `llama-server.exe` dies
  with it. ctypes trap: set `restype=c_void_p` on `CreateJobObjectW` and
  `argtypes=[c_void_p, c_void_p]` on `AssignProcessToJobObject`, and assign **before**
  `SetInformationJobObject` for self (order is not load-bearing — don't chase it).
  **Flag trap (measured 2026-10-13):** `JOB_OBJECT_LIMIT_BREAKAWAY_OK` is **0x0800**; 0x1000 is
  `SILENT_BREAKAWAY_OK` — "children do not join the job", which silently broke the net (children
  outlived a hard-killed launcher) while all three API calls returned TRUE. `test_job_tree.py`
  asserts the child's death. Failure must return False — it's a safety net.
- **Client config sync**: writes a local provider into `~/.hermes/config.yaml` (`local-llama`,
  `base_url`) and `~/.dsh/settings.yaml` (`local_llama` under `llm-pi-ai.providers`,
  `baseURL`); port changes sync to both. `_dsh_upsert_local_llama(content, host, port)` is a
  pure function — keep it that way. Only the `local_llama` block is ever touched.
- **Built-in router** (upstream/beellama; absent in ik_llama): `--models-dir`,
  `--models-preset` (INI, option names without leading dashes, shared values in `[*]`, CLI
  overrides preset, never put `hf-token` in a preset), `--models-max N` (LRU eviction),
  `--sleep-idle-seconds` (real VRAM release).

## Adding an engine or model

EngineBay is a multi-engine shell, not a llama.cpp launcher. A candidate qualifies on
(a) Windows availability, (b) a capability the current engines lack, (c) still manageable by
the launcher (versions dir + DLL diagnostics + presets). Reject by naming the failing letter.
`classify: None` + `manual_build: True` + `build_script` is the source-built-engine pattern.
Standing candidates: `scripts/_research_repos/REVIEW.md`.

## Gotchas that cost real debugging time

- **A UTF-8 BOM breaks the launcher** — JSON is read with `read_text(encoding="utf-8")`, and
  PowerShell v5 `Set-Content -Encoding UTF8` adds a BOM → `json.load` dies. Rewrite with
  `utf8NoBOM` or Python.
- PowerShell `Select-String` on 148k-line server logs times out — read line ranges.
- `llama-server -dr --dry-run ...` skips tensor loading — fastest way to check layout/VRAM.
- Server subprocess needs
  `creationflags=CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW`, or a console window pops.
- GitHub API is rate-limited (60 req/hr unauthenticated/IP); a 403 used to hang "Downloading…".
  `_download_paired` streams 256 KB chunks with progress, a 30 s stall timeout, and 3 retries;
  optional `"proxy"` key in `launcher_config.json`.
- **Building ik_llama.cpp:** set `CUDA_PATH_V13_1` *before* vcvars64; run `build-ikllama.bat`
  **by hand, never through the agent sandbox** (sandbox blocks MSBuild worker-node pipes → the
  build silently degrades to one process); no Ninja generator; copy runtime CUDA DLLs
  (`cublas64_13.dll`, `cublasLt64_13.dll`, `cudart64_13.dll`) from
  `beellama.cpp/versions/preview-v0.4.5-cuda-13.3/`; 30–90 min, a partial build restarts from
  scratch — never interrupt.
- `start-beellama.bat` defaults to binary path `v0.4.3-cuda-13.3`, **which is not installed** —
  set `LLAMA_SERVER` to v0.4.5/v0.4.7 or install via the GUI.
- Release layout: the main zip is git-tracked files only (engines download on demand);
  ik_llama binaries are a one-time GitHub release asset
  (`ik_llama-v3.0.0-win64.zip`), re-uploaded only when ik_llama moves commit/CUDA arch
  (`scripts/package_release.py --ik`).

## Conventions

- Presets never store model paths; `desc` is required (enforced by `test_preset_desc.py`) and
  preserved by `_save_preset`.
- Machine-local, git-ignored, never edit-portable: `launcher_config.json`,
  `launcher_history.json`, `vram_records.json`, `logs/`, `llama.cpp/versions/`,
  `beellama.cpp/`, `ik_llama.cpp/`.
- A library test **must not touch the real `launcher_config.json`** — monkey-patch
  `launcher.CONFIG_FILE` to a scratch file (see `test_library_e2e.py`).
- Admission (load-time, 512 MB reserve) and shed (running-model eviction) VRAM ceilings must
  differ, or a model sized inside the reserve unload/reload-loops forever.
- **Commits and pushes happen only on an explicit user command.** Finishing a task is not
  consent: make the change, run the tests, propose the commit message, and wait.
- `dev_guide.md` (Russian, 2026-08) predates the 2026-09/10 campaigns and contains at least one
  wrong claim (`--n-cpu-moe` direction, §4b). `AGENTS.md` and
  `scripts/_research_moe/RESEARCH.md` win; fix `dev_guide.md` when you touch it.

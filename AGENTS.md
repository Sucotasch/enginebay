# AGENTS.md — EngineBay

## What this is

Windows-only launcher (`launcher.py`, PyQt6) wrapping **five** engines — four `llama-server`
forks (including the experimental, manually installed **ESE**) and **seppia** (its own `serve <model> --port N` shape) — behind one OpenAI-compatible API
(port 8080 / 8888) for the Hermes CLI and DeepSeek Harness GUI. Target box: RTX 4070 Ti SUPER
16 GB, i7-5820K, CUDA 13.1. Reference speed: Qwen3.8-27B IQ4_KT/KS trellis, 96K pure, **39.3-39.7 t/s**
(ESE v2.7.0 primary, measured 2026-12-20; ik_llama 15dddc6 fallback: 35.9 t/s @96K, 34.74 @64K);
Qwen4-35B-A3B Q4_K_M at 256K, **68.1 t/s** (seppia, measured 2026-12-13).

## Architecture (read before editing)

- **`launcher.py` (GUI) + `scripts/engine_core.py` (pure logic)**: `launcher.py` keeps the window,
  dialogs, engine registry, presets, VRAM guard, downloader and client-config sync;
  `engine_core.py` holds the Qt-free half - params parsing, context/KV planning, the VRAM-record
  key, the server-pool registry, the HF cache scan, host policy and the warmup payload. The
  launcher re-exports every name, so the GUI and the tests keep one API. `engine_core` can be
  imported without Qt (`import engine_core` with `scripts/` on `sys.path`).
- **`scripts/engine_diag.py`** = portable helpers, also a CLI:
  `python scripts/engine_diag.py check <exe>` (PE import walk → missing-DLL report),
  `vram` (PDH+DXGI free VRAM + per-process holders), `gguf <file>` (arch/ctx/blocks/MoE
  from a bounded header read). `setup_job_tree()` lives here and is dependency-free (ctypes).
- **`ENGINES` dict (launcher.py:660)** is the multi-engine extension point: `label`, `repo`,
  `api`, `versions_dir`, `classify()`, `default_params`, optional `incompatible_params`,
  `manual_build`/`manual_install` + `install_hint`. ESE (`ese.cpp`) is manual-install only:
  releases are NSIS/MSI installers, not per-engine zips; its `llama-server.exe` + bundled CUDA 12
  DLLs live in `ese.cpp/versions/<version>/` (installed here: `v2.7.0-cuda`). Windows NVIDIA and
  Ada/sm_89 are outside the author's verified scope; treat ESE as experimental (REVIEW §26/§28).
  **On our Windows box ESE is dense-only:** Qwen4-35B-A3B Q4_K_M fails at load with "expert file
  identity currently requires Linux" (with `--auto-vram -cmoe` and with `--n-cpu-moe 18`), and
  Gemma-4-26B-A4B loads its expert cache but dies on the first request with "sampling error: invalid
  vector subscript". MoE stays on seppia/beellama. See REVIEW §28 before retrying. Dense presets:
  `Qwen3.8-27B (ESE trellis)` (64K, 39.70 t/s, free 958-971 MB) and `(ESE trellis 96K)` (39.33 t/s
  median, free 439 MB, QA 23/26 + needle 3/3) are primary; `Qwen3.8-27B (ik_llama pure)` is
  fallback/reference; the old `(ik_llama MTP)` preset was removed (trellis+draft only measured up to
  48K, below our 64K floor).
- **Presets never store model paths** — `launcher_presets.json` carries `params/host/port/desc/engine/model_hint`
  only (user rule). Every preset must carry a non-empty `desc` (which model, which engine,
  when to use) — enforced by `scripts/test_preset_desc.py`; `_save_preset` preserves it.
  Since 2026-12-20 every preset declares `engine` (an `ENGINES` id): selecting a preset switches
  the engine to that id and applies its params (one-click pairing, no manual engine choice); a
  later manual engine change resets params to engine defaults and clears the preset label to
  `(none)`. `scripts/test_engine_argv.py` checks tags are registered and no preset carries a flag
  its engine's `incompatible_params` rejects. Legacy `Gemma4 no-mmap` uses `--load-mode none`
  (`--no-mmap` is rejected by current llama.cpp/beellama builds).
- **Update checks list all non-draft releases including pre-release/nightly builds**, labelled
  `[pre-release]` in the version dialog. The old `Show preview` checkbox/filter was removed
  2026-12-20: usable llama.cpp/beellama/seppia builds are nightlies (API `prerelease: true`) and
  the API slice is the latest 10 releases, so unchecked preview hid everything and made updates
  look unavailable unless re-ticked. ESE remains manual-install (its releases are installers).
- **Main window: ORIGINAL dark UI restored 2026-12-21 at the user's request** (layout and
  `DARK_STYLESHEET` from commit `26e016f`; groups Model, llama-server, Host/Port/warmup, Preset,
  Launch Parameters, Engine/versions, Command, Log). Every 2026-12-21 experimental UI redesign
  (six-section, light theme, accordions, two-column workspace) was rejected and removed — do not
  reintroduce them unasked. Functional fixes made after `26e016f` remain in code: preset engine
  auto-switch + clearing/custom labeling + preset persistence (`_persist_ui_state`,
  `_ensure_engine_binary`, `_set_params_text`), Muse-safe ESE defaults/preset JSON, async Stop,
  stale-VRAM-record guard, host/port sync, venv launcher preference, doctor encoding fix.
  Active wiring is the original `_build_ui` plus `params_text.textChanged -> _on_params_changed`
  and `host_entry.editingFinished -> _on_host_changed`. Some helpers added for the rejected UI
  remain dead (`_update_plan_summary` returns without `plan_label`, `_show_doctor_dialog`,
  `_show_launch_command_dialog`); the active UI has no Doctor button. Experimental UI backup and
  removed `scripts/test_ui_scenarios.py` live outside the repo in `%TEMP%`; tests are the original
  HEAD `test_preset_desc.py` plus engine/persistence tests that still pass.
- **Persistence invariant:** never save a stale `self.cfg` from a UI handler. Use
  `_persist_ui_state(**extra)`, which merges the current UI state onto a fresh `load_config()` and
  refreshes `self.cfg` — used by launch, close, preset/engine selection, Use version, Save log,
  warmup and host/port commit. Programmatic params changes go through `_set_params_text` (do not
  mean Custom); a user edit that differs from the selected preset clears the label to `(none)`.
  `preset` is stored/restored only on an exact engine+params match (with exact-match recovery for
  older configs). `_ensure_engine_binary()` fills a blank/foreign binary on first run and on
  preset/engine switch; an empty binary is not a valid engine choice. `scripts/test_config_persistence.py`
  pins the fresh-merge invariant.
- **Boot path matters:** `Launcher.bat` → `start /b pythonw launcher.py` → `main()` →
  `_install_excepthooks()` (module-level, before `QApplication`). After bulk method edits always
  run the real entry point, not just import the module: a bad refactor once deleted the
  module-level `_install_excepthooks` definition and `pythonw` died with `NameError` before any
  window appeared. (The temporary `test_ui_scenarios.py` guard was removed with the rejected UI;
  always smoke-test `Launcher.bat` after bulk edits.)
- **Runtime honesty:** `Launcher.bat`/`Launcher.vbs` now prefer `.venv\Scripts\pythonw.exe` when
  present, falling back to PATH `pythonw`; `setup-deps.bat` targets system Python. The release zip
  from `scripts/package_release.py` is git-tracked files only — no bundled Python/venv, so it is
  NOT a download-and-run standalone exe yet (needs PyInstaller/Nuitka or embedded Python). Doctor
  is invoked with `PYTHONIOENCODING=utf-8`/`PYTHONUTF8=1` and itself uses ASCII section rules +
  `errors="replace"` so cp1251 pipes never crash it. See REVIEW §37 for the honest backlog audit:
  CLI/backend "DONE" in BACKLOG does not mean GUI-integrated; F7 is CLI-only, F5 partial,
  L1/L2/L3/L5/L6 etc. are still candidates/partial.
- Machine-local, git-ignored, never edit-portable: `launcher_config.json`,
  `launcher_history.json`, `vram_records.json`, `logs/`.
- **No CI, no pytest, no lint/format config.** "Tests" = standalone `scripts/test_*.py`
  scripts run directly with Python (`.venv\Scripts\python.exe`).

## Verify before committing (minimum gate)

```bat
python -m py_compile launcher.py
python -c "import json;[json.load(open(f,encoding='utf-8')) for f in ('launcher_presets.json','launcher_config.json')]"
python scripts/test_preset_desc.py
python scripts/test_no_live_writes.py     REM hashes the live configs around every other test
set QT_QPA_PLATFORM=offscreen && python scripts/test_library_e2e.py
```

- `test_library_e2e.py` **must not touch the real `launcher_config.json`** — it monkey-patches
  `launcher.CONFIG_FILE` to a scratch file. Keep that pattern in any new library test.
- Offscreen, no GPU, no server — run these too (`test_no_live_writes.py` watches all of them for
  live-config writes): `test_config_persistence.py`, `test_engine_diag.py`, `test_gguf_meta.py`,
  `test_gguf_moe.py`, `test_health_timer.py`, `test_job_tree.py`, `test_pure_helpers.py`,
  `test_release_tools.py` (needs PyYAML - the profile writer it exercises requires it, so run
  it with the system Python like `test_pure_helpers.py`), `test_smoke_exit.py`, `test_layout_gate.py`.
  `test_job_tree.py` spawns its own children and hard-kills them (negative control included) — it
  needs neither the GPU nor `model_root`. `test_smoke_exit.py` runs the real `smoke_test.py` against
  a stub OpenAI server on a loopback port (no llama-server needed).
- Live tests (need the GPU + real models on `G:\Ai\Models`): `test_vram_e2e.py` (launches a
  real server on scratch port 8099), `test_launcher_smoke.py` / `test_lib_fit_dots.py` (read the
  real config; need `model_root` already set from a real run).

## Hard constraints — measured on this box, do not "fix" them

- **CONTEXT BELOW 64K IS NOT INTERESTING (user rule, 2026-11-22).** Hermes and our
  other agents need **at least 64K** to run at all, so a 32K preset is not a
  compromise, it is a non-starter: a fast model that forgets the conversation after
  two sentences is worthless to us. Every preset ships >= 64K, every long-context
  measurement runs at >= 64K, and "it fits at 32K" is never an argument.
- **`-c 98304` (96K) is optimal.** 128K drops decode 35.9 → 32.1 t/s.
- **KV cache must be `q4_0` for both K and V** (upstream/ik_llama). `q8_0` kills speed;
  `q2_0` **crashes qwen35** (0xC0000409). BeeLlama's KVarN (`kvarn5`/`kvarn4` + `--kv-tail-tokens 1024`)
  is the fork's own optimization — only valid on **dense** qwen35, costs speed on MoE archs.
- **`-np 1` is mandatory.** Auto-parallel creates 4 slots × 96K KV → VRAM overflow, ~3.8 t/s.
- **`--reasoning auto` + `--jinja` on qwen35 (Qwen3.8-27B)** — `--reasoning off` breaks tool
  requests. Upstream Qwen3.6-27B and Gemma use `--reasoning off`. Note `ENGINES[...]`
  `default_params` ships `--reasoning off`; the Qwen3.8 presets override it.
- **`--n-cpu-moe` does nothing on Qwen3.8-27B** (dense, qwen35). It is for qwen35moe/gemma4 only.
- **FFN/CPU offload on this 6-core CPU is always slower** — 8 layers on CPU → 5.7 t/s on
  ik_llama. Whole model in VRAM wins.
- **`--override-tensor` on ik_llama takes a SPACE, not `=`** (`--override-tensor "blk\.6\.ffn_.*=CPU"`);
  the `=` form makes the server exit 1 with the help text.
- Two ports: **8080 = Qwen3.6/3.8-27B, 8888 = Gemma 4 26B / Agentic / all MoE presets.** Never mix.
- `--cache-ram` (default 8192 MiB) is the RAM prompt-state cache — ~30× on repeated agent
  requests (26.5 s warmup → 0.86 s repeat). Capacity feature, never tune it off.

## MoE — measured configs and the VRAM-edge law

Campaign 2026-09-10, full data in `scripts/_research_moe/RESEARCH.md`
(benchmarks, raw `.jsonl` logs). Reference box: beellama v0.4.5, 96K, q4_0 KV, port 8099 protocol.

**The VRAM-edge law:** fewer CPU-expert layers is **not** faster. Once the GPU share exceeds
VRAM the driver silently spills to WDDM shared memory and decode craters (33 → 6 t/s). The
optimum is the largest GPU share that still fits with **~600+ MB headroom**; the cliff is one
expert layer wide.

| Model | Preset | Config | Decode | Prefill | Free |
|---|---|---|---:|---:|---:|
| Qwen3.6-35B-A3B Q6_K | `(Bee MoE)` | `--n-cpu-moe 21`/40, `-b 2048 -ub 512 -t 5 -tb 6` | 29.6 t/s | 420 t/s | 650 MB |
| Gemma-4-26B-A4B Q4_K_M | `(Bee MoE)` | `--n-cpu-moe 6`/30, same base | 47.5 t/s | 1530 t/s | 660 MB |
| Qwen3.6-35B-A3B Q6_K | `(MoE cache)` | `-cmoe --moe-cache-mib 11500` | **40.8** warm | ~250 | 1043 MB |
| Gemma-4-26B-A4B Q4_K_M | `(MoE cache)` | `-cmoe --moe-cache-mib 10500` | **72.2** warm | ~1101 | 1006 MB |
| Inkling 2 Mini Q4_0/Q8_0 | `(MoE)` | `--n-cpu-moe 6`/24, **f16 KV**, **64K** | **31.4** | ~550 at 4K, ~200 at 14K | 231 MB |

- **Inkling 2 Mini (loop-MoE, `inkling2_loop`) — preset `(MoE)`, engine b12628.** Our
  VRAM-edge law applies unchanged, and the MoE **cache is the wrong tool here**: with a
  13.76 GB expert pool, holding 18 of 24 expert layers on the GPU beats caching.
  **Prefill is quadratic in depth on this box** (3.5K 470 t/s, 7K 443, 14K 208, and a
  51K prompt did not finish in 30 minutes). The preset ships **`-c 65536`** because 64K is
  the agent floor — but a 64K prompt costs ~20+ minutes of prefill, so it is a quality
  reference, **not an agent workhorse**. Measured
  ladder at 96K under real desktop load: `--n-cpu-moe` 24+`-cmoe`+cache10G = 17.1/12.7;
  12 = 11.2/457.8; 10 = 18.5/524.4; 8 = 23.6/572.7; **6 = 32.3/621.5**; 4 = 7.0/5.7 (spill,
  cliff is one layer wide). Use **f16 KV** for this model — quantized KV costs MORE VRAM and
  is slower (r/LocalLLaMA measurement; the model also ships FP8/MXFP8 weights). DSpark the
  drafter does not load (`markov_w1` expects 200 058 rows, our GGUF has 201 024). Requires
  llama.cpp **≥ b12600**; `llama.cpp/versions/b12628-cuda-13.5/` is installed (CUDA DLLs
  copied from b12366 — same 13.5 runtime). Quality rationale: it leads Qwen3.8-27B on most
  coding/agentic benchmarks (SWEBench Pro v2 Hard 77.9 vs 73.8, DeepSWE 48.2 vs 42.2) —
  the preset exists for quality, not speed.
  **2026-12-14 follow-up (b13171 vs b12628, 64K preset, measured):** **b13171 is the build to
  use** - 39.10 t/s decode (6x256 median) / 806.6 t/s prefill at 9.1K / 1196 MB free / shared
  4092 MB, against b12628's 25.97 / 556.3 / 164 MB free / shared 8821 MB. Both passed the QA
  gate (b13171 24/26, b12628 25/26; deterministic, 0 loops) and the pre-#32807 corruption did not
  reproduce on this file/config, but #32807 (fixed in b12642) is exactly the "experts in system
  RAM" path this preset uses - do not recommend b12628. Template: the GGUF carries the 6867-char
  Inkling template (role tokens `<|message_user|>`, `reasoning_effort` map); verified plain chat,
  `chat_template_kwargs {"reasoning_effort": "none"|"high"}`, and a real `tool_calls`
  response. Needle 3/3 at 16K (25% of 64K) in about a minute; 64K prompts remain the documented
  20+ min prefill case. **seppia cannot load this file**: it implements `inkling2_loop` but its
  loader requires the official `blk.0.attn_sink.weight`, while this Unsloth-style GGUF carries
  `attn_sink_proj.weight` and exits at load. The launcher now checks `LAYOUT_REQUIREMENTS` in
  `engine_core.engine_layout_problem()` before spawning and refuses with that exact reason
  (`scripts/test_layout_gate.py`).
- **MoE detection must read `{arch}.expert_count`.** Inkling declares
  `size_label = "128x1.8B"` (not `NNB-AxB`) and puts the count at
  `inkling2_loop.expert_count`, which sits AFTER `context_length` — i.e. past the GGUF
  reader's early exit. Both were real bugs (a 13.6 GB MoE file got a red dot); fixed in
  `engine_diag.gguf_metadata` with a 32-key grace window, regression in
  `scripts/test_gguf_moe.py`.
- **Measured negatives, do not retry blindly:** MTP draft on the A3B (24–27 t/s always);
  KVarN cache on MoE archs; `-ub 1024` at the edge (10.9 t/s, spill); `-t 6` (25.2 vs 29.0 at
  `-t 5` — the 6th thread starves the GPU driver, keep `-t 5 -tb 6`); blade-edge configs with
  <200 MB headroom (a dwm/browser spike flips them into spill); upstream b10712 and ik_llama
  on MoE (both lose to beellama on the no-cache path).
- **MoE cache (`--moe-cache-mib`, upstream PR #29887, in b11541, installed at
  `llama.cpp/versions/b11541-cuda-13.4/`):** decode-only win (≤32-token batches; prefill keeps
  the CPU path → −40%/−28% pp). LRU is **cold after load** — first ~200 tokens run slow.
  **Never combine with `--fit`**: fit under-reserves → ~200 MB free → WDDM spill → 3.65 t/s.
  Place experts explicitly (`-cmoe`) and size the cache by hand.
  **Dense KVarN: v0.5.0 stable is fine, v0.4.7 is the slowest of the four** - measured
  2026-11-26 at **64K**, two runs per build, GPU verified back at baseline before every
  start: v0.4.7 **32.25 t/s / 1125 pp**, preview-v0.5.0 **34.66 / 1310**, v0.5.0 stable
  **33.94 / 1269**, upstream b12628 **34.95 / 1652**. Spread within a build: 0.04-0.73 t/s.
  At **96K** the same model leaves only ~150 MB free, part of the weights goes to shared
  memory, and the SAME binary swings 25.85-33.43 t/s (39.83 vs 29.02 ms/token, identical
  graphs) - so every 96K comparison of this model is worthless, including the earlier
  "beellama 2x upstream" and the "v0.5.0 is 11% slower" claims, both withdrawn.
    **Rule: never compare builds with less than ~600 MB free after load.** For dense 27B on
    this card that means 64K for comparisons; at 96K only the ik_llama IQ4_KT path is a valid
    reference (35.9 t/s), because that file/KV combination actually fits. **Update 2026-12-20:**
    ESE v2.7.0 on the same trellis file measured 39.33-39.67 t/s @96K with 421-439 MB free
    (QA 23/26, needle 3/3, deterministic); still tight, see REVIEW §29.
  **Engine support (checked 2026-11-13):** beellama **v0.4.9+ / v0.5.0 also carry
  `--moe-cache-mib`** (it merged upstream master `d327bf1f0` on 2026-10-25), so the old
  "beellama rejects the flag" note is dead. `--moe-cache-cpu-share` is upstream-only
  (v1.0.0-era) and, per upstream `docs/moe-cache.md`, it mostly does NOT help when the host
  experts are pinned — and our presets pin them via `--load-mode none`.
  Upstream also ships **`docs/moe-cache.md` + `scripts/moe-cache-tune.py`** (auto-tunes
  `--moe-cache-mib` and the cpu-share: 6 runs, fits upload/CPU speeds, replays routing) —
  use it before hand-tuning a cache size again.
- ik_llama is for its **dense IQ4_KT/KS niche** (trellis quants, ggml types 144/145, unreadable
  by the other engines) — not for MoE. **As of 2026-12-20 ESE covers this niche faster** (same
  trellis file, QA identical) and is primary; ik_llama 15dddc6 stays installed as the known-good
  fallback. ESE's MoE path does not work on our Windows box (REVIEW §28).

## Built-in router (relevant to any auto-swap feature)

Upstream and beellama ship a router server; **ik_llama has none of it**. Flags:
`--models-dir`, `--models-preset` (INI), `--models-max N` (LRU eviction + request queueing),
`--sleep-idle-seconds` (sleep calls `destroy()`, real VRAM release). Live proof of swapping:
`scripts/_research_moe/test_router_swap.py`. INI schema (`beellama.cpp/docs/preset.md`):
option names **without** leading dashes (`ctx-size`, `n-cpu-moe`), shared values in `[*]`,
CLI overrides preset, never put `hf-token` in a preset. Observed live: the router also
publishes unrelated local-HF-cache entries — scope with `--models-dir`/`dedup-cache-models`.

## Measurement protocol (adopted 2026-11-22 from the inference-optimisation skill)

Our old habit was two samples and a coin-flip verdict. That produced at least three
wrong conclusions in one week (Inkling "16.5 vs 23", prefill "12.7 vs 27.8", v0.5.0
"tg equal"). Rules from now on:

- **Ceiling first.** `python scripts/ceiling.py` computes the decode ceiling from
  bytes-per-token and the *measured* bandwidth, and the prefill ceiling from
  TFLOPS×MFU. Report `measured / ceiling`, not a bare t/s. Ceilings need the
  offload share: `--offload-frac N/blocks` plus `--host-bandwidth` (PCIe ~25 GB/s;
  CPU-computed experts are slower) and `--cache-hit` for `--moe-cache-mib`.
  Current standings: Qwen Bee MoE 29.6 of 46.0 (64%), Qwen cache 40.8 of 75.3
  (54%), Inkling ncmoe6 30.3 of 71.9 (42%), Inkling cache 17.1 of 71.9 (24%).
- **Noise is ±5–10%.** Take ≥6 samples and use the median; interleave
  control → candidate → control and compare a candidate only with its neighbours
  (the same config measured 53.8 and 49.5 an hour apart on the reference box).
  Never force-kill a server mid-batch before measuring: drain first.
- **Never publish a cache-hit prefill as prefill.** Use a cold, unique prompt
  (random prefix) unless cache hits are the thing being measured.
- **Count tokens from `usage`, never from streamed chunks** — with speculative
  decoding one chunk carries several tokens.
- **A preset is only "good" after the gates, not after the speed run:**
  `scripts/test_longctx_needle.py` (three codes planted at 20/55/90% depth, exact
  match required) and, for any heretic/abliterated/uncensored file,
  `scripts/qa_modified_model.py` (math/code-compile/mcq + determinism + loop
  detection). Speed without retrieval is worthless; an edit that cannot do
  arithmetic is damaged.
- **Output sanity is mandatory:** flag looping (repeated 8-word shingles),
  failed requests, and answers that ignore the question. A 117 tok/s "record"
  was once a model emitting a numbered list in a loop.
- **Log every run** to a `.jsonl` line (we already do) with the flags above, and
  never rerun a rejected experiment without a new reason.

## VRAM guard, DLL diagnostics, Model Library (launcher internals)

- **Guard** (`_vram_guard`, reserve 512 MB — below ~100 MB free llama.cpp offloads to RAM
  instead of crashing): green = silent launch; yellow = log+statusbar; red with a **measured**
  need = modal every launch (launch anyway / shrink `-c` / who-holds-VRAM / re-measure);
  red with only an **estimated** need = warn and launch (an estimate must never block a first
  launch). Presets are never modified by the guard.
- **Need source**: `vram_records.json`, key `engine|model-basename|c<ctx>`, measured as a PDH
  system-wide delta around "model loaded" (works on engines that print no VRAM line).
  Estimate fallback = file size + `VRAM_BUF_EST_MB`.
- **Library fit dots compare against `total − 600 MB`, not live free** — WDDM evicts
  dwm/chrome when llama.cpp allocates, so live-free dots called 14 GB models red that launch
  fine. MoE files get a ⚫ `[MoE offload]` marker, never a red dot. A companion draft is a
  separate `mtp-*` file; a main model merely *named* `*-MTP` is **not** a draft.
- **Job Object** (`setup_job_tree()`, called in `main()` before QApplication): the launcher puts
  itself in a `KILL_ON_JOB_CLOSE | BREAKAWAY_OK` job and leaks the handle → every child
  `llama-server.exe` dies with it by any means. **ctypes trap:** kernel32 pointers default to
  `restype=c_int` and truncate 64-bit handles (`GetCurrentProcess()` → `ERROR_INVALID_HANDLE`);
  set `restype=c_void_p` on `CreateJobObjectW` and `argtypes=[c_void_p, c_void_p]` on
  `AssignProcessToJobObject`, and assign **before** `SetInformationJobObject` when the target
  is self (order measured not to matter once the flag below is right — don't chase it).
  **flag trap, measured 2026-10-13:** `JOB_OBJECT_LIMIT_BREAKAWAY_OK` is **0x0800**; 0x1000 is
  `SILENT_BREAKAWAY_OK` — *"children created after this flag is set do not join the job"*, i.e.
  the opposite of the net. It silently disabled the whole mechanism (every child outlived a
  hard-killed launcher) while `CreateJobObjectW` / `AssignProcessToJobObject` /
  `SetInformationJobObject` all kept returning TRUE, so the regression test asserts the **child's
  death**, never the return value. On failure return False — the job is a safety net, never a
  requirement.

## Gotchas that cost real debugging time

- **`-ngl 0` is not "CPU only" in llama.cpp, and LM Studio's "GPU offload 0" is a ratio, not
  a layer count.** llama.cpp keeps `--op-offload` and `--kv-offload` on by default, so host
  tensors' operations still run on the device: measured on Qwen4 with `-ngl 0`, prefill was
  **178 t/s with defaults versus 20.6 t/s with `--no-op-offload --no-kv-offload`** (8.6x), and
  630 MB of VRAM stayed in use. LM Studio's SDK exposes `gpu: { ratio: 0-1 }` plus a separate
  `offload_kv_cache_to_gpu`, and "unspecified" means the app picks. Never label such a run
  "CPU only" or compare it against a real CPU run.

- **Never start the next server within seconds of killing the previous one.** `terminate()`
  removes the process, but WDDM releases the VRAM later; a start inside that window spills
  from the first token. Measured 2026-11-22: the SAME dense-27B-96K config gave
  **16.03 t/s / 1096 pp with 883 MB free** and **5.22 / 33.2 with 174 MB**, and every
  "collapse" run had started seconds after a kill. Before each launch wait until the PID is
  gone AND free VRAM is back to its baseline (≥15 GB on an empty card), then start. This,
  not the engine, is what made a 100×-tested preset look unstable.
- **Live stop uses no pipes, and live tests must pick the engine before the binary.** Two real findings from the 2026-12-14 live runs. (1) `_stop_server` ran `taskkill` with `capture_output=True`; under the sandbox that spawn fails with EPERM, so Stop left a 15 GB server alive until the launcher process died. It now uses `stdout/stderr=DEVNULL`, and if `taskkill` still cannot run it falls back to `proc.kill()` on our own child - measured: free VRAM 231 MB -> 15 662 MB after stop. (2) `test_vram_e2e.py` set a beellama binary while the engine combo still said llama.cpp; the launcher correctly repointed it to llama.cpp, which then exited 1 on `kvarn5` and never became ready. The test now selects `beellama.cpp` first (the user-facing rule too: the engine selects the binary, not the other way round).
- **A browser caches the previous engine's web UI on the same host:port.** Switching from
  llama.cpp/beellama to seppia on 8888 and reloading normally keeps the OLD page, whose JS asks
  llama.cpp-specific endpoints (`GET /props`); seppia answers 404 and the page shows
  "Server unavailable no route for GET /props". That is a cached page, NOT an engine defect:
  `Ctrl+Shift+R` (or a private window) loads the engine's real UI. Confirmed 2026-12-13 — after the
  hard reload seppia's own chat answers normally. Same trap for any two engines that share a port.
- **A UTF-8 BOM breaks the launcher**: JSON files are read with `read_text(encoding="utf-8")`,
  and PowerShell `Set-Content -Encoding UTF8` (v5) writes a BOM → `json.load` dies. Rewrite
  with `utf8NoBOM` or Python.
- PowerShell `Select-String` on 148k-line server logs times out — read line ranges.
- `llama-server -dr --dry-run ...` skips tensor loading — fastest way to check layout/VRAM.
- Server subprocess needs `creationflags=CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW`, or a
  console window pops when launched from the GUI.
- **GitHub API is rate-limited to 60 req/hr unauthenticated per IP** — a 403 here used to hang
  "Downloading..." forever. `_download_paired` streams 256 KB chunks with live MB progress,
  a 30 s stall timeout, and 3 retries; optional `"proxy": "http://host:port"` in
  `launcher_config.json`.
- Release layout: main zip = git-tracked files only (engines download on demand);
  ik_llama binaries are a **one-time asset** (`ik_llama-v3.0.0-win64.zip`) linked from README —
  re-upload only when ik_llama moves commit/CUDA arch (`scripts/package_release.py --ik`).

## Building ik_llama.cpp (source-only engine, no prebuilt Windows binaries)

1. Needs VS BuildTools (vcvars64), CMake, CUDA 13.1 (nvcc + cublas.lib).
2. `CUDA_PATH_V13_1` must be set **before** vcvars64 or MSBuild fails with
   "CUDA Toolkit directory '' does not exist".
3. **Run `build-ikllama.bat` by hand — never through the agent sandbox**: the sandbox blocks
   MSBuild's worker-node pipes and the build silently degrades to one process (hours).
4. Do **not** use the Ninja generator (ABI detect hangs; Strawberry gcc on PATH gets picked up).
5. Runtime CUDA DLLs (`cublas64_13.dll`, `cublasLt64_13.dll`, `cudart64_13.dll`) are not in
   the CUDA Toolkit `bin` — copy them from `beellama.cpp/versions/preview-v0.4.5-cuda-13.3/`.
6. 30–90 min on this CPU; a partial build restarts from scratch. Never interrupt.

## Adding a new engine / model

- **Rule 0 (user, 2026-12-13): an engine must run a standard GGUF in place.** The user downloads
  any GGUF from Hugging Face and points the launcher at it - no conversion, no allow-list of
  releases. An engine that needs its own format (a re-cut trunk, a pack, a blob store) or that
  only knows two or three specific models **does not enter the launcher**: it is better used
  standalone. Allowed without breaking the rule: sidecar GGUFs from the same repo (`mmproj`,
  `mtp-*`/`dflash-*` drafters, a separate PLE table) and caches (prompt/KV/moe cache) - these do
  not change the model file. Forbidden: a required derived copy of the model.
  - **Strata fails Rule 0** (trunk view + pack + separate PLE shard = 33.9 GB of derived files
    for a 36.1 GB model) and was removed; measured 23.87-24.18 t/s at 64K against llama.cpp's
    38.65 on the same file - see `REVIEW.md` §19.
  - **atomic-engine measured 2026-12-14 and NOT integrated** (details `REVIEW.md` §21):
    `strata-poly.exe` reads a standard GGUF in place (Rule 0 passes) and its embedded MTP
    really drafts (101/106 accepted at 8K), but with its own documented `--qwen4-cuda-fast`
    it decodes 36.6 t/s at 128K (37.3 at 33K) - last of the three (seppia 70.56, llama.cpp
    40.17) - and its binary has **no HTTP listener**: `--serve` is stdio with token-ID input
    and a 64 KiB cap, while their HTTP server is `terminal/serve/server.py` tied to their
    tokenizer/pack flow. Its 3x claim is for 2-bit PLE packs on 8-12 GB cards, not this case.
  - Integration target that passed: **seppia** (GGUF-native, Windows sm_89 build, HTTP).
  - **seppia is integrated and verified (2026-12-13).** Qwen4-35B-A3B Q4_K_M on our card:
    **256K -> 68.11 t/s** decode (64.77/71.45), 2364 t/s prefill at 48.9K, 1.0 GB free;
    128K -> 70.56 t/s, 2286 t/s at 24.5K. llama.cpp on the same file and context:
    **53.43 t/s at `--n-cpu-moe 18`** (measured 2026-12-14; the older 40.17 was the
    22-layer config). The expert edge is one layer wide: `17` spills to 17.95 t/s with
    63 MB free, while 18/19/20/21/22 give 53.43/51.41/49.06/47.88/45.75.
    Gates all pass: needle 3/3 at 37.7K / 103.5K / 169.4K, QA **26/26** (math 10/10, code 6/6,
    mcq 10/10), deterministic at temp 0, 0 loops - `kv=seal2` (2-bit KV) did not cost quality.
    **`--drafter none` is the right default**: the in-file MTP head gives 74.4 t/s and the
    official 2 GB sidecar also 74.4 (inside our +/-8% noise) while costing ~0.3 GB of headroom.
    **Architecture limit:** it reads ANY GGUF, but implements only `qwen4exp` and
    `inkling2_loop` - a qwen35 file exits with "unsupported architecture 'qwen35'", so the
    launcher checks `supported_arch` before launching and refuses with a clear message.
    **Sampling:** the preset and the engine defaults carry Qwen4's own generation_config
    (temperature 1.0, top_p 0.95, top_k 20, min_p 0) because seppia applies server-side
    defaults when a request omits them; the E2E test proves the shipped flags are accepted.
    **Thinking:** seppia forwards the template variables - `chat_template_kwargs
    {"reasoning_effort": "off"}` and `enable_thinking: false` both give 0 reasoning
    tokens (134 by default, 80 at `low`) - so the level is per-request, no launch flag.
    Two seppia presets ship: thinking and non-thinking samplers. llama.cpp needs
    `--reasoning off` at launch and 500s on a bare `reasoning_effort: off`; its two
    presets mirror this. `scripts/test_qwen4_presets.py` guards all four.
- **2026-12-14 evaluation of two new candidates** (details REVIEW.md §22): **Betelgeuse**
  (MIT llama.cpp fork, GGUF) ships a Windows CUDA13 package built for **sm_86 only**. On our sm_89
  the plain CUDA path runs (Inkling GGUF 45.06 t/s vs b13171 39.10, prefill 577 vs 807, QA 24/26),
  but its differentiator - host-backed BasinKV 512K / NVFP4 KV - dies with "requires a CUDA backend
  with tiled QSA support", and the legacy Qwen4 path is only 27.0 t/s vs 53.4 (llama.cpp) / 70.6
  (seppia). Not integrated until an Ada/sm_89 build exists. **Basalt** needs Blackwell (sm_120) and
  serves a derived `.basalt` pack (Rule 0), so it is rejected for this box; **Basalt-Easy** is only a
  portable wrapper around it.
- **EngineBay is a multi-engine shell, not a llama.cpp launcher.** "Not llama.cpp-shaped" is
  not a disqualifier: a candidate qualifies on (a) Windows availability (shipped binaries or
  buildable with our MSVC+CUDA toolchain), (b) a capability the current engines lack, (c) still
  manageable by the launcher (versions dir + DLL diagnostics + presets). Reject on failing
  (a)–(c) **today**, and say which. Standing candidates: `scripts/_research_repos/REVIEW.md`
  (vllm.cpp §10 — EXL3, waiting on Windows. Strata is **not** a standing candidate: it was
  integrated, measured and removed — see the next bullet.)
- **Strata was integrated, measured, and REMOVED from the app (2026-11-22).** The engine
  entry, the `build_argv`/`env`/`prepare_argv` hooks and `entry_rel` are gone; only
  `default_engine_argv()` (the old argv, covered by `scripts/test_engine_argv.py`) remains.
  Why: on the SAME file and context it decoded 25.94 t/s against llama.cpp's 35.12 at 64K,
  and it refuses llama.cpp-layout models - `missing qwen35moe.nextn_predict_layers` unless
  the GGUF carries the MTP layer (`...-MTP-GGUF` 32.61 GB vs `...-GGUF` 31.84 GB, zero
  nextn tensors; `--mtp 0`, `--spec 0` and omitting `--mtp` all fail at load), and
  `strata-inkling` needs Unsloth's 48-visit fork layout (`missing tensor
  loop_res_query.weight` on our 24-block build). Adopting it would mean a SECOND copy of
  every model. Read `scripts/_research_repos/REVIEW.md` §7 and the "THIRD-PARTY ENGINES"
  section of RESEARCH.md before re-adding it; the code is in history at f8c8833.
- `classify: None` + `manual_build: True` + `build_script` is the source-built-engine pattern.
- Known engine flag boundaries: ik_llama does **not** support `--kv-unified`, `kvarn*`,
  `--kv-tail-tokens`, `--spec-draft-n-max`, `draft-mtp` (its `incompatible_params`); the
  launcher resets params to engine defaults when it detects a foreign flag on config load,
  on engine switch, and offers a dialog when a preset mismatches.
- **Admission vs shed ceilings must differ** (lesson from Quartermaster): the load-time guard
  charges a 512 MB reserve; a future watchdog that evicts a *running* model must not, or a
  model sized inside the reserve will unload/reload-loop forever.

## Client config sync (Hermes + DeepSeek Harness)

The launcher writes a local provider into **both** `~/.hermes/config.yaml` (`local-llama`,
`base_url`) and the DSH config, and keeps the port in sync on change.
`_dsh_upsert_local_llama(content, host, port)` is a pure function — keep it that way. **Only the
`local_llama` block is ever touched**; the file is user-owned, so keep timestamped backups when
hand-editing.

**Where DSH actually lives (measured 2026-12-14, this install):** **not** `~/.dsh/settings.yaml`
— that path does not exist here. DSH NEXT keeps providers in
`~/.dsh/profiles/desktop/cordis.patch.yml`, with `local_llama:` at **six** spaces under
`llm-pi-ai: -> providers:`. Consequences that were real bugs until this date: `find_dsh_settings()`
returned None, so DSH sync never ran, and the block regex required four spaces, so a legacy file
would also have been missed. `find_dsh_settings(home=None)` now tries `settings.yaml`, then
`profiles/desktop/cordis.patch.yml`, then any `profiles/*/cordis.patch.yml`; the upsert is
indent-agnostic (block ends at the first line with less-or-equal indent, create path derives its
padding from the `providers:` line). `scripts/test_dsh_sync.py` pins both indents, the create
path, the no-anchor case and idempotency.

## Prefix warmup (F1, shipped 2026-12-14)

llama.cpp keeps prompt states in RAM (`--cache-ram`, default 8192 MiB) and reuses one whose
prefix matches - measured before as 26.5 s cold against 0.86 s on a repeat. The launcher now lets
the prefix be **parked once per launch**:

- GUI row "Warm agent prefix after launch" + a line edit for the agent's system+tools text;
  config keys `warmup_on` / `warmup_text` (persisted on edit and on launch).
- When the health monitor first reports **Online** after a launch, `_maybe_warmup()` posts one
  request (system=prefix, user="warmup", `max_tokens 1`, `temperature 0`, `cache_prompt: true`)
  in a background thread and logs `Warmup: prefix parked in N s`. An empty prefix disables it and
  logs that instead; the checkbox defaults on only when text is already configured.
- Never blocks the UI, never raises: `post_warmup()` returns `(ok, detail, seconds)` and a failure
  is only a log line, because a warmup must never cost a launch.
- Engines that do not know `cache_prompt` (seppia, ik_llama variants) answer normally - one extra
  token, nothing else. The benefit is llama.cpp-family only, which is where the RAM cache is.

`scripts/test_warmup.py` (no GPU) covers the payload shape (prefix as system, `cache_prompt`,
one token, temperature 0, no model path), the empty/whitespace off switch, a successful post
against a stub OpenAI server, and that a 500 or an unreachable host is reported rather than raised.

## F3 context picker (shipped 2026-12-14)

`Context...` next to the launch parameters shows one row per candidate context (64K, 96K, 128K,
192K, 256K) with need MB, free MB after it, a verdict and the **source of the number**, and applies
the chosen one by rewriting `-c` / `--ctx` in place (`rewrite_ctx`, engine-aware, every other flag
byte-identical).

The policy follows our measured VRAM-edge law, and it never dresses an estimate as a measurement:

- **measured** - `vram_records.json` has an entry for this engine + model basename + context. The
  launcher writes one on every launch that reaches a load-finished marker.
- **estimate** - the nearest measured point extrapolated with a KV slope. Slope sources in order:
  a linear fit through two or more measured points; the engine's own log line
  (seppia: `kv-grow ... (120/850 MiB)` -> 3.32 MiB per 1K tokens on Qwen4); the GGUF's KV shape
  (`blocks x heads_kv x (k_len+v_len) x bits/8`) as an **upper bound**, because hybrid models
  (qwen4exp = GDN layers + a few attention layers) hold KV only for the attention subset.
- **unknown** - nothing measured and no anchor; the row says so and one launch calibrates it.

Verdicts: **600+ MB free fits**, 200-600 **tight** (the same config swings in speed - our 96K dense
27B evidence), **<200 spills**.

Two real bugs surfaced while building it:

1. `_ctx_from_params` (the `vram_records` key) understood `-c` and `--ctx-size` but **not
   `--ctx`**, so every seppia record collapsed into `c?` and the guard could hand a 256K
   measurement to a 64K launch. Fixed; `scripts/test_context_picker.py` pins it.
2. `_is_model_loaded_line` only matched `model loaded` / `listening on http`. **seppia's banner says
   `listen     http://127.0.0.1:8888`** and its engine log says `ready for requests`, so no seppia
   launch ever recorded a measured footprint - which is exactly why the F3 table was `unknown` for
   seppia while llama.cpp had a record. Both markers added (plus a negative check that a
   "loading tensors" line is not a marker).

`engine_diag.gguf_metadata` now also returns `heads`, `heads_kv`, `k_len`, `v_len`, `embed`. Two
parser details were needed: the attention window must wait for `key_length` itself (Qwen4 writes
`256`, the embed/heads fallback would say `128`), and the early exit on `expert_count` must wait
until `key_length` is in hand - Qwen4 writes `expert_count` right after `head_count_kv`.

## F4 fit planner (shipped 2026-12-14)

`Fit...` next to the launch parameters plans the expert split and batch options for the chosen
context and shows its reasoning; applying rewrites `-c`/`--ctx`, `--n-cpu-moe`, `-b`, `-ub` in
place and keeps every other flag.

Inputs and how they are obtained:

- **Tensor layout** (`engine_diag.gguf_layout`): reads the GGUF header and tensor table, computes
  exact bytes per tensor via `ggml_type_bytes` (unknown types such as ik_llama's trellis 144/145
  are reported, never guessed). Our Qwen4 Q4_K_M: **expert 19 098 MB, non-expert 15 298 MB**
  (including the **13 428 MB PLE table**), expert layers ~**498 MB** each, 41 blocks. One read,
  ~0.4 s, no model load.
- **KV at the target context**: a linear fit over measured launches, else seppia's log line, else
  the GGUF shape. The shape is only an **upper bound** for hybrid models, so when a measured launch
  exists at this context the planner **backs KV out of the measurement**:
  `kv = measured - non_expert - gpu_layers x per_layer - buffer`.
  On our Qwen4 at 128K with `--n-cpu-moe 22` (19 GPU layers) that yields **2353 MB** where the
  raw shape would claim 5576 MB - the difference is exactly why the back-out exists.
- **VRAM-edge law**: pick the **largest GPU expert share that still leaves >= 600 MB**
  (`FIT_RESERVE_MB`), with 512 MB compute slack (`FIT_BUFFER_MB`).

**Correction, same day:** the autotuner (F7) measured the real edge on this model - 18 ->
53.43 t/s, 17 -> 17.95 with only 63 MB free. So the plan's 20 was **two layers too
conservative**: the 600 MB reserve is a safety rule from other models, and the
record-based KV/non-expert back-out does not model actual residency exactly. The
shipped presets now use 18 (the measured optimum). Use the planner for a first safe
guess on an unmeasured model, then let `scripts/autotune.py` find the true edge.

The plan for our Qwen4 at 128K: 21 GPU layers -> `--n-cpu-moe 20`, predicted free ~870 MB, and it
states plainly that the measured config was `--n-cpu-moe 22` and that **20 is UNMEASURED - verify
with one run** before keeping it. That is deliberate: the planner is a calculator over our data,
not an oracle.

Boundaries: **seppia** places experts itself and has no `--n-cpu-moe`, so its plan says so and
leaves the params untouched; a **dense** model plans no `--n-cpu-moe`; an unreadable layout is
reported instead of a guessed layer count.

`--n-cpu-moe`/`-b`/`-ub` rules are a measured table by architecture (`qwen4exp`: `-b 2048 -ub 1024`;
`qwen35moe`/`gemma4*`: `-b 2048 -ub 512`; `inkling2_loop`/`qwen35`: `-b 1024 -ub 256`), taken from
the campaigns above - not a universal optimum.

From now on `vram_records.json` also stores the **params** of the measured launch, so a config -
not only "engine + model + ctx" - can be identified later. Older records lack it and are treated
as config-agnostic measurements.

`scripts/test_fit_plan.py`: 28 checks - ggml type sizes (incl. rounding and an unknown type), a
synthetic GGUF exercising `gguf_layout` (expert/non-expert/PLE/block indexing), the KV back-out, the
edge-law ncmoe, the reserve respected, batch options applied per architecture, unrelated flags
preserved, the UNMEASURED label, a matching measured config producing no warning, seppia and dense
boundaries, and a quiet refusal on an unreadable layout.

## F5 multi-model LRU (shipped 2026-12-14)

One launcher runs one server, but this box may have several launchers (8080 + 8888). F5 gives them
a **shared, git-ignored registry** and an eviction policy so a new model does not have to be refused
because an old one is still resident.

- `launcher_pool.json`: `{"servers": {"<pid>": {pid, model, engine, host, port, need_mb, started}}}`.
  A launcher registers right after a successful spawn (`_pool_register_self`) and unregisters on
  stop, on spontaneous exit, and on the next read of a dead PID (`prune_pool` uses
  `OpenProcess` + `GetExitCodeProcess == STILL_ACTIVE`).
- **Policy** (`plan_evictions`): free until `free + freed >= need + 1024 MB` (`POOL_EVICT_MARGIN_MB`),
  **oldest `started` first**, stopping only as many as needed. If even stopping everything cannot
  reach the target the list is returned anyway and the dialog says "NOT enough even then" - the user
  decides, nothing is killed silently.
- **Safety** (`terminate_engine_pid`): a PID is stopped only after `QueryFullProcessImageNameW`
  shows one of our engine images (case-insensitive `llama-server.exe` / `seppia.exe`). An unreadable
  image or a foreign process is refused with the reason, never "killed just in case".
- The guard calls `_evict_for(need_mb)` before its measured/estimate verdict when
  `free < need + 1024`; an accepted eviction waits (bounded, 10 x 0.5 s with `processEvents`) for
  WDDM to release the VRAM - the same lag documented under "never start the next server within
  seconds of killing the previous one" - then re-snapshots free VRAM and continues the normal path.

Boundaries: this is **eviction, not serving**. Routing several models behind one base URL is the
engines' own router (`--models-dir`/`--models-max`, upstream/beellama only, see the router section);
ik_llama and seppia have none, and the launcher still runs one model at a time. F5 removes the
"VRAM is taken by an idle model" dead end and makes the 8080/8888 split usable without manual
hunting.

`scripts/test_pool_lru.py`: 14 checks - the 1 GiB margin in the target, oldest-first order, stopping
only as many as needed, the impossible-target case returning every candidate, prune dropping dead
PIDs only, the registry round-trip, and termination refusing a foreign image, matching a case-
insensitive engine name, and refusing an unreadable image.

## F6 two-way argv (shipped 2026-12-14)

Presets are still opaque strings, but the launcher can now read and edit them as fields without
losing anything it does not model.

- `PARAM_FIELDS` (launcher.py) is the modelled set: `ctx`, `ncmoe`, `ngl`, `np`, `batch`, `ubatch`,
  `threads`, `threads_batch`, `kv_k`, `kv_v`, `flash`, `reasoning`, `temperature`, `top_p`, `top_k`,
  `min_p`, `presence`, `repeat`. Each entry lists every spelling an engine uses (`-c` / `--ctx` /
  `--ctx-size`, `--temp` / `--temperature`, ...).
- `parse_params` is quote-aware and does **not** treat backslash as an escape, so Windows paths and
  `-ot "blk\.6\.ffn_.*=CPU"` survive. It returns the fields, the token index of each value, the
  flag index, and the tokens it does not model.
- `apply_fields` rewrites **only the value token of a changed field**; every other token stays
  byte-identical. With no changes it returns the input string unchanged. An absent field is appended
  with its first spelling; an empty value removes the flag (and its separate value token). Both
  `--flag value` and `--flag=value` are handled, and the original flag spelling is kept (`--ctx`
  stays `--ctx` on seppia).
- `Fields...` opens `FieldsDialog`: a form over those 18 fields plus a read-only line listing the
  preserved tokens. Apply re-renders the params text; nothing else in the GUI changes.

Scope: this is inspectability and safe editing, not a second source of truth - presets keep their
params string, and an engine switch still resets params to that engine's defaults (deliberate: a
foreign flag on another engine is excluded by the flag-boundary rules).

`scripts/test_f6_params.py`: 40 checks - byte-identical round-trip for a llama.cpp string, a seppia
string and a quoted one; every modelled field parsed from both engines; unknown tokens listed;
edits touching only their own value; an absent field appended; a boolean-ish value rewritten; the
seppia `--ctx` spelling kept; removal dropping flag+value; quoted paths and the `-ot` pattern
surviving; the `=` form; and the dialog applying only the changed field.

## F7 TPE-lite autotuner (shipped 2026-12-14)

`python scripts/autotune.py` searches a small discrete space of launch knobs and ranks configs by
measured decode, with a quality gate before a winner is accepted.

- **Search**: `TpeLite` is a dependency-free Parzen/TPE over the grid. The first `startup` trials
  use a deterministic spread (first, last, middle, ...) so the space is seen before modelling; after
  that each unevaluated candidate gets `lg / lb` where `lg` is the mean `exp(-hamming/scale)` to the
  top-quartile configs and `lb` the same to the rest. Never repeats a tried config; returns None when
  the grid is exhausted.
- **Space**: `--space '{"ncmoe": [18,20,22,24], "ubatch": [512,1024]}'` over the F6 field names
  (`ncmoe`, `ubatch`, `batch`, `ctx`, `ngl`, `threads`, `kv_k`, `kv_v`); `apply_cfg` rewrites only
  those flags through `apply_fields`, so everything else in the base params is preserved.
- **Per trial**: launch on a scratch port through the launcher's own argv builders, wait `/health`,
  a 4-token warmup, then `samples` completions at `temperature 0`; tokens come from `usage`, the
  score is the **median** t/s (our protocol: never a single sample). Sanity: no repeated 8-word
  shingles. Then the trial is killed and the script waits (<= 60 s) for free VRAM to return to its
  baseline - the launch-after-kill trap applies to every trial.
- **Thinking caveat, measured live**: with `max_tokens 32` a thinking model spends the whole budget
  on reasoning and returns **empty content**. That is not a failed trial (the speed is in `usage`),
  so `ok` requires tokens and no loop, and the empty-content count is recorded separately.
- **Quality gate** on the winner: three QA tasks (17*23 = 391, sum of squares 1..10 = 385, "reply
  with exactly READY") plus determinism (the first task answered twice at temperature 0). A failure
  rejects the winner. **PPL is not used**: no engine here exposes logits/PPL over the OpenAI API, and
  building a second inference path for it was judged out of scope; QA + determinism is the standing
  substitute, and `scripts/qa_modified_model.py` plus the long-context needle remain the adoption
  gates for a preset.
- Output: a `.jsonl` with one row per trial (`cfg`, `params`, `median_ts`, `samples`, `looped`,
  `error`) and the gate verdict, so a run is re-readable rather than a printed table that scrolls.

Live validation (one candidate, the shipped Qwen4 MoE params at 128K): trial ok, median ~32 t/s with
samples 23.3 / 40.6 at `max_tokens 32` - short generations are noisy (first-token overhead), which is
why the default is `--samples 3 --max-tokens 256`; gate PASS (3/3 + deterministic).

`scripts/test_autotune.py`: 31 checks - space parsing and rejection, cartesian grid, field mapping
(`ubatch` -> `-ub`), `apply_cfg` preserving unknown flags, the loop detector (looped text, prose,
short text), median (odd/even/empty), and TPE-lite (a proposal each step, never repeating, distinct
startup, staying near the good region, None on an exhausted grid).

## F8 VRAM reading: shared/committed added, D3DKMT rejected (2026-12-14)

The backlog item was "VRAM through D3DKMT". The investigation went the other way, and the reasoning
is recorded here so nobody repeats it:

- **PDH has no budget counter on this box.** `GPU Adapter Memory(*)` exposes `Dedicated Usage`,
  `Shared Usage` and `Total Committed` - there is **no** `Dedicated Limit`, so the WDDM budget is not
  reachable through the machinery we already trust.
- **`D3DKMT_QUERYSTATISTICS` is a trap for a launcher.** In the Windows SDK 10.0.26100.0 it is a
  version-dependent struct whose union grows with WDDM3.1 members (`QuerySegment2`,
  `QuerySegmentUsage`, ...) and whose result is another large union. A ctypes mirror with one wrong
  offset does not return a bad number - it crashes the process. The value we actually need (free
  VRAM) is already measured reliably by PDH usage + DXGI total, validated against every benchmark.
- **The documented route to the budget is DXGI 1.4** (`IDXGIAdapter3::QueryVideoMemoryInfo`), not
  D3DKMT. It needs raw COM vtable calls; that is the path to take **if** the budget is ever required,
  and it should be done as COM with an index check, never as D3DKMT structs.

What was worth adding from the same counters is now in the snapshot: **`shared_mb`** and
**`committed_mb`** (`_max_luid_mb` aggregates per LUID, mirrors summed, largest adapter taken).
`shared_mb` is the direct signal of the VRAM-edge law - when experts fall out of dedicated VRAM this
number climbs - so doctor now shows it and warns at >= 1 GB ("spill present"). Measured idle on this
box: total 16063, used ~487, free ~15576, shared ~76, committed ~882 MB.

`scripts/test_vram_snapshot.py`: 9 checks - per-LUID mirror summing, largest-adapter selection,
empty/garbage/negative/None input, the documented snapshot keys, shared/committed being int or None,
`free = total - used`, and the soft invariant `shared <= committed`.

## F9 host-binding guardrail, not an api-key feature (shipped 2026-12-14)

The backlog item was "router key". The user's question before building it - what is a key even for in
our scenarios - produced a negative answer for loopback, and the reasoning is recorded so the feature
is not "added back" later by accident:

- Every scenario here is a launcher + agents + clients **on the same machine**, bound to `127.0.0.1`.
  A key protects nothing against local processes (they can read it from the configs) and the
  launcher would have to inject it into Hermes and DSH - a new "401" failure mode in setups that
  worked. **Loopback never requires a key, and no key is generated by default.**
- The only real exposure is binding beyond loopback (`0.0.0.0`, a LAN address). There the absence of
  a key is an actual hole, so that is the one case the launcher refuses.

Implementation:

- `is_loopback(host)`: `localhost`, `::1`, `[::1]`, the whole `127.0.0.0/8`, and an empty host (the
  launcher falls back to `HOST`). Everything else is "exposed".
- `host_policy_problem(host, api_key)`: None for loopback (with or without a key); for an exposed
  host, a readable reason when `api_key` is missing, None when it is set.
- Launch: an exposed host without a key is **refused** with a dialog (and a log line), never started
  silently. With a key it passes `--api-key <key>` to the engine and logs that clients must send it
  too - the launcher deliberately does **not** rewrite client auth formats, because a half-migrated
  client config is worse than an explicit instruction.
- Doctor: loopback -> OK, "loopback - no key needed"; exposed without a key -> **FAIL**; exposed with
  a key -> WARN (clients must carry it).

`scripts/test_host_policy.py`: 23 checks - loopback detection over 127.0.0.0/8, localhost, ::1 and the
empty host; an empty key on loopback still allowed (the whole point); exposed hosts refused without a
key and allowed with one; a whitespace key counting as missing; and the three doctor statuses
(OK/FAIL/WARN).

## F10 Hugging Face hub cache as a model source (shipped 2026-12-14)

Rule 0 is unchanged: nothing is copied and nothing is converted. HF already stores the standard
GGUF at `hub/models--<org>--<repo>/snapshots/<commit>/<file>.gguf`, which is exactly the file the
engines run in place - the launcher only had no way to see those paths.

- `hf_cache_roots(env=None)`: `HF_HUB_CACHE`, then `HF_HOME/hub`, then `~/.cache/huggingface/hub`;
  existing directories only, deduplicated. The list is **additive on purpose** - it is read-only
  discovery, so the default cache stays visible when `HF_HOME` points elsewhere. Measured on this
  box: a custom `D:\Works\taggui\Model\huggingface\hub` **and** the default, one GGUF found.
- `scan_hf_cache(roots=None, max_files=1000)`: walks `models--*/snapshots/**/*.gguf`, parses the
  repo (`models--org--repo` -> `org/repo`), tags entries `source="hf"`. **`blobs/` is never walked**
  (content-addressed copies without names) and `datasets--*` is ignored.
- `library_entries(root, include_hf=True)`: the model-root scan plus HF entries, de-duplicated by
  normalised path, so a file visible through both sources appears once.
- Library dialog: an "Include HF cache" checkbox (persisted as `library_include_hf`, default on)
  merges the entries; HF rows are labelled `[HF] org/repo/file.gguf` and keep the same metadata,
  size and fit-dot logic. Launching one uses the snapshot path directly.
- Doctor: `hf.cache` reports how many GGUFs and GiB HF already holds ("used in place"), or SKIPs
  when there is no cache.

`scripts/test_hf_cache.py`: 18 checks - root precedence/dedup, nonexistent overrides ignored,
snapshot files from two roots, `blobs/` and `datasets--*` excluded, repo parsing, `source` and size,
`max_files`, a missing root returning nothing, `include_hf=False` listing only the model root, the
merged list, single occurrence when the same path is reachable twice, and the doctor OK/SKIP states.

## F2 doctor (shipped 2026-12-14)

`python scripts/doctor.py [--releases] [--json]` — one health report, no model start. Checks:
config (engine id known, `model_root` present, host/port sane), every engine's installed
versions + newest executable + DLL/import health (`engine_diag.hint`, the same check a launch
runs), live VRAM with a warning under 2 GB free, both client configs against the launcher's
current `host:port`, presets (descriptions, no stored model paths, non-empty params), and free
disk on the model root and project drive. `--releases` additionally asks GitHub for each engine's
latest tag (rate limited, opt-in).

Exit code is 1 only on a FAIL; warnings do not fail. Every check is a pure function taking injected
data, which is what `scripts/test_doctor.py` exercises (unknown engine, missing root, bad port,
empty descriptions, stored paths, unreadable JSON, stale clients, missing client files, and the
summarize semantics) - no GPU and no live config needed.

First thing it caught on this box: the DSH config path above, i.e. a client sync that had been
silently doing nothing for this install.

## Audit of the F1-F10 changes (2026-12-14): findings and fixes

A full read of the unpushed code (not the commit messages) plus a scenario harness found real
defects. Every one is fixed and pinned by a committed test.

- **`--ctx-size` was a blind spot.** `ctx_from_params`/`rewrite_ctx` (F3) matched `-c` and `--ctx`
  only, while the record key and the field editor knew `--ctx-size`; a preset using the long spelling
  would have had a second `-c` appended and a wrong `vram_records` key. One shared `_CTX_RE` now
  serves every path, and `rewrite_ctx` replaces the long spelling instead of appending.
- **The api-key could leak and accumulate.** `_start_server` appended `--api-key` to `params`
  before the guard, so the key was (a) persisted into `launcher_config.json` and re-restored into
  the GUI on the next start, (b) appended again on every non-loopback launch, and (c) printed in
  full by the `Launching:` log line. Now `api_key_suffix()` adds it once at argv build time only
  (never on loopback, never when one is already present), the config keeps the user's clean params,
  and `redact_argv()` hides the value in the log.
- **`fit_plan` could plan with KV = 0.** With no measured point, no engine log line and no GGUF KV
  shape it silently assumed zero KV and proposed a layer count; a plan with no room returned the
  original params and left "Apply" enabled. Now a measured back-out or a slope is required,
  otherwise it refuses with the reason and clears the params; the no-room path clears them too.
- **`Rescan` dropped the HF cache.** The dialog's first open rescans when the library cache is empty,
  and `_rescan` rebuilt from `scan_library(root)` alone, so `[HF]` rows vanished immediately (or on
  any manual Rescan) while the checkbox claimed they were included. `_rescan` now uses
  `library_entries(..., include_hf=checkbox)`, and `test_library_e2e.py` pins open + rescan.
- **The autotuner retried broken configs.** Failures were left out of `evaluated`, so the sampler
  could propose the same failing config again and burn the budget. `record_result()` consumes every
  trial with a losing score, tested.
- **The live-write guard missed the file we actually write.** `test_no_live_writes.py` watched
  `~/.dsh/settings.yaml` (absent here) and not `profiles/desktop/cordis.patch.yml`; it also failed
  on the two PyYAML-dependent tests when run with the venv interpreter. It now watches the
  discovered DSH profile and skips the PyYAML tests honestly (run it with the system Python for full
  coverage).
- **KV policy existed twice.** `context_options` and `fit_plan` duplicated the measured-fit →
  log-line → GGUF-shape ladder; one `kv_slope()`/`measured_points()` pair now serves both, and the
  two pickers share `_plan_inputs()`.
- **Preset adoption had a gate gap.** The shipped `--n-cpu-moe 18` was measured for speed but the
  quality gate had only run on 20/22. Re-ran it on 18: PASS (3/3 QA + deterministic, 49.47 t/s).

Measured after the fixes: unit suite green (21 venv + 2 system-Python scripts), GUI offscreen with
all four dialogs, scenario harness green (ctx-size, KV refusal, api-key, HF rescan, host policy,
LRU, warmup, failed-trial), library scan 400 files in ~45 ms, doctor `OK 15 / FAIL 0`, live seppia
E2E `ALL OK` (`/health` 28 s, chat answered), 13 test scripts with 0 live-config writes.

**Structural debt paid (same day).** The pure logic was extracted into `scripts/engine_core.py`:
38 functions and 14 constants, 795 lines, no Qt import. `launcher.py` dropped from 4 108 to 3 446
lines and re-exports every moved name, so the GUI and all tests keep the same surface. The only
semantic consequence: monkeypatching `launcher.hf_cache_roots`/`launcher.scan_library` no longer
reaches the core internals - `test_library_e2e.py` now patches `launcher.engine_core.*`, and any
future test that needs to intercept those calls must do the same. Verified after the move: the full
unit suite (23 scripts) green, GUI offscreen with all four dialogs and the new buttons, scenario
checks (ctx-size, fit without KV, api-key, log redaction, HF rescan), library scan 400 files in
45 ms, doctor `OK 15 / FAIL 0`, live seppia E2E `ALL OK`.

## Git rules (user-mandated, 2026-10-10)

**Commits and pushes happen ONLY on an explicit user command.** Finishing a task is not
consent: make the change, run the tests, then propose the commit with a ready message and
wait. Plain `git push` fails in this sandbox (credential manager GUI + broken `sh.exe` signal
pipe) — use the authenticated `gh` token via a temporary embedded URL, then restore the
original remote:

```powershell
$token = gh auth token
$orig  = git remote get-url origin
git remote set-url origin "https://x-access-token:$token@github.com/Sucotasch/enginebay.git"
git push origin main
git remote set-url origin "$orig"   # always restore
```

## Stale-doc warning

`dev_guide.md` (Russian, last updated 2026-08) predates the 2026-09/10 campaigns and contains
**at least one wrong claim** (`--n-cpu-moe` direction, §4b). This file and
`scripts/_research_moe/RESEARCH.md` are the sources of truth; fix dev_guide.md when you touch it.

## Reference launch command (ik_llama, Qwen3.8-27B IQ4_KT/KS, 96K pure, 35.9 t/s)

```bash
llama-server -m "<model>.gguf" -c 98304 -np 1 -ngl 99 -b 1024 -ub 256 \
  --cache-type-k q4_0 --cache-type-v q4_0 -t 5 -tb 6 --flash-attn on --jinja --reasoning auto \
  --temp 1.0 --min-p 0.0 --top-p 0.95 --top-k 20 --presence-penalty 0.0 --repeat-penalty 1.0 \
  --no-mmproj-offload --host 127.0.0.1 --port 8080
```

Console entry points: `start-llama.bat` (ik_llama, needs `MODEL_GGUF`; binary defaults to
`ik_llama.cpp/versions/15dddc6/`), `start-beellama.bat` (KVarN preset — **its default binary
path `v0.4.3-cuda-13.3` is not installed**, set `LLAMA_SERVER` to
`beellama.cpp/versions/v0.5.0-cuda-13.5`: at 64K it is +5.2% over v0.4.7, see the MoE section),
`stop-llama.bat`, `Launcher.vbs` / `python launcher.py` (GUI),
`launch-hermes-llama.bat` (server + Hermes client), `setup-deps.bat` (pip install),
`python scripts/smoke_test.py` (needs a running server), `python scripts/probe_hardware.py`.

- UI update 2026-12-21: original dark UI kept; `Show preview` removed; `Doctor` button added in utilities row.

## freeweights decensor mode (first pass, 2026-12-30)

- Optional default-off Decensor cluster in the Engine row, visible only for llama.cpp when the active binary is a freeweights-patched build (--help probe; marked versions via freeweights.json). Checkbox + strength spin (0-1 step 0.05, default 0.85); one confirmation per session; badge while a decensor launch is active; decensor_strength is persisted, decensor_on never is. Hidden/forced OFF for stock llama.cpp and other engines; manual --decensor in params is allowed (no duplicate append); presets schema unchanged; VRAM record stays keyed to base params with +32 MiB guard allowance.
- Installed marked build: llama.cpp/versions/b13815-cuda-13.1+fw/ (b13815 + freeweights upstream patch + local two-hunk port; see scripts/_research_repos/FREEWEIGHTS_PLAN.md and FREEWEIGHTS_PHASE0.md). Auto-patching new versions is deferred; stock updates stay unchanged. Tests: scripts/test_decensor.py (in 	est_no_live_writes.py). No commit/push was done for this feature yet.

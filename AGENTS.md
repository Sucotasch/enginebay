# AGENTS.md

## What this is

Windows-only llama.cpp inference server (EngineBay). Runs Qwen3.8-27B (IQ4_KT/KS, 14GB GGUF) on RTX 4070 Ti SUPER (16GB VRAM) via ik_llama.cpp. Provides OpenAI-compatible API for Hermes CLI client and DeepSeek Harness GUI.

## Key files

| File | Purpose |
|------|---------|
| `start-llama.bat` | Start server — Qwen3.8-27B on port 8080 |
| `start-beellama.bat` | Start server — Qwen3.8-27B with BeeLlama KVarN (port 8080) |
| `stop-llama.bat` | Kill server |
| `Launcher.bat` | Open PyQt6 GUI (`launcher.py`) |
| `launch-hermes-llama.bat` | Start server + Hermes with local provider |
| `launcher.py` | GUI: model selection, presets, llama.cpp version management, **engine selection**, **VRAM guard + DLL diagnostics**, **Model Library** |
| `launcher_presets.json` | Saved configs: 10 dense (Qwen3.8-27B/Agentic/Gemma4/KVarN/MTP) + "Qwen3.6-35B-A3B (Bee MoE)" + "Gemma-4-26B-A4B (Bee MoE)" (port 8888, `--n-cpu-moe 21/6`) + "Qwen3.6-35B-A3B (MoE cache)" + "Gemma-4-26B-A4B (MoE cache)" (port 8888, `-cmoe --moe-cache-mib 11500/10500`, **upstream engine ≥ b11541 only**). Every preset carries a `desc` usage note (which model to pair, required engine, when to use) shown as a combo-box tooltip; `_save_preset` preserves/edits `desc` on overwrite — never write a bare `{params, host, port}` dict over a preset. Enforced by `scripts/test_preset_desc.py` |
| `vram_records.json` | Measured VRAM footprints per model+engine+ctx (auto-written after each model load; feeds the guard AND Library fit dots). Git-ignored, machine-local |
| `scripts/_research_moe/RESEARCH.md` | MoE campaign fact base: sources, benchmarks (server_96k.jsonl etc), VRAM-edge law, measured negatives |
| `configs/inference.env` | Server parameters |
| `scripts/start_llama_cpp.sh` | Alternative launcher (Git Bash) |
| `scripts/smoke_test.py` | Verify server is responding |
| `scripts/update_opencode_models.py` | Refresh OpenCode Free models in `~/.dsh/settings.yaml` (see skill `dsh-providers`) |
| `scripts/engine_diag.py` | CLI: `check <exe>` (missing-DLL report via PE import walk), `vram` (PDH/DXGI free VRAM + per-process holders), `gguf <file>` (GGUF header metadata: arch/ctx/blocks/MoE). Ported from Quartermaster (MIT) |
| `scripts/test_job_tree.py`, `test_gguf_meta.py`, `test_gguf_moe.py`, `test_library_e2e.py` | Live/e2e tests: job-tree orphan kill, GGUF parser, MoE detect, Library dialog |

## Critical constraints

- **96K context (98304) is optimal.** 128K drops decode speed (32.1 vs 35.9 t/s on ik_llama). Do not change `-c` to 131072.
- **Upstream llama.cpp: q4_0 KV cache required.** q8_0 kills speed. Both `--cache-type-k` and `--cache-type-v` must be `q4_0`.
- **BeeLlama engine: use KVarN cache types** — `--cache-type-k kvarn5 --cache-type-v kvarn4 --kv-tail-tokens 1024` (balanced default). Upstream q4_0 also works but forfeits the fork's KV compression.
- **`--n-cpu-moe` is useless** for Qwen3.8-27B — it's a dense model, not MoE.
- **`--reasoning auto` + `--jinja` required on Qwen3.8 (qwen35)** — `--reasoning off` breaks tools requests. (Upstream Qwen3.6-27B and Gemma use `--reasoning off`.)
- **`-np 1` on Qwen3.8 presets** — auto parallel (`n_parallel=-1`) creates 4 slots × 96K KV cache, which tanks VRAM and drops speed to ~3.8 tok/s.
- **Two ports**: 8080 (Qwen3.6/3.8-27B) and 8888 (Gemma 4 26B / Agentic). Do not mix presets.

## MoE models — measured optimal configs (2026-09-10 campaign)

Full research: `scripts/_research_moe/RESEARCH.md` (sources + benchmark logs: `server_96k.jsonl`, `upstream_96k.jsonl`, `qwen_results.txt`, `gemma_edge.txt` etc). All numbers live-measured on this box (RTX 4070 Ti SUPER, i7-5820K, 64 GB RAM, beellama v0.4.5-cuda-13.3), 96K ctx, port 8099 test protocol.

**The VRAM-edge law (most important finding):** fewer CPU-expert layers is NOT faster. Once the GPU part exceeds VRAM, the driver silently spills to WDDM shared memory and tg craters (33 → 6 t/s). The optimum is the largest GPU expert share that still fits with ~600+ MB headroom. The cliff is one layer wide: qw ncmoe20 fits (blade-edge), 18 spills; gm 4 fits (blade-edge), 2 spills.

**Qwen3.6-35B-A3B Q6_K (qwen35moe)** — preset "Qwen3.6-35B-A3B (Bee MoE)": `--n-cpu-moe 21` (of 40 blocks), KV q4_0, `-b 2048 -ub 512 -t 5 -tb 6` → **~29.6 t/s tg / ~420 t/s pp**, 650 MB free. vs dense Qwen3.8-27B's 35.9 t/s — slower but 35B-total/A3B with 26.6 GB Q6_K quality.
**Gemma-4-26B-A4B heretic Q4_K_M (gemma4)** — preset "Gemma-4-26B-A4B (Bee MoE)": `--n-cpu-moe 6` (of 30 blocks), same base → **~47.5 t/s tg / ~1530 t/s pp**, 660 MB free. Faster than every dense 27B we run.

Measured negatives (do not retry blindly):
- **MTP draft on the A3B** (mtp-Q8_0 +1.9 GB): 24-27.5 t/s in ALL tested combos (ncmoe 22/24/26) — never beats pure. The 3B-active MoE leaves no VRAM for the draft and acceptance doesn't cover the cost.
- **KVarN cache on MoE archs**: qw 28.0 vs 33.0 q4_0; gm 34.0 vs 54.3 q4_0. KVarN is a dense-qwen35 optimization — on qwen35moe/gemma4 it costs VRAM AND speed. (Existing kvarn presets for DENSE Qwen3.8-27B stay valid.)
- **ub > 512 at the edge**: ub1024 on qw ncmoe20 → 10.9 t/s (spill). DS-guide's `-b/-ub 4096` advice targets huge-CPU-weight rigs, inverts at our VRAM edge.
- **threads 6**: 25.2/40.1 vs 29.0/47.2 at t5 — the 6th thread starves the GPU driver. Keep `-t 5 -tb 6`.
- **Blade-edge configs are real but not preset material**: qw ncmoe20 (33 t/s, 150 MB free) and gm ncmoe4 (54 t/s, 160 MB free) run faster until any dwm/browser spike pushes them into WDDM spill — on a desktop system they flake (rep runs dropped to 26/44 t/s).
- **Upstream llama.cpp b10712 loses to beellama on both MoE** (qw 26.8 vs 29.5; gm 42.7 vs 47.5) — beellama v0.4.5 is THE MoE engine for the no-cache path. (2026-10-10 update: upstream b11541 + `--moe-cache-mib` now WINS decode by +38%/+52% — see the expert-cache section below; beellama keeps the prefill crown.)
- **ik_llama 15dddc6 also loses on both MoE** (qw 26.5; gm 24.0-27.1; pp 130-160 t/s vs beellama's 420-1530) and uses MORE VRAM at the same ncmoe. Its fused-MoE/`-t 1` tuning targets big-EPYC+300GB-RAM rigs: `-t 1` on our 6-core dropped tg to 12.1 t/s. `--no-fmoe` crashed the server on qw. Keep ik_llama for its DENSE Qwen3.8 IQ4_KT/KS niche (trellis quants) — not for MoE.

Engine note (CORRECTED 2026-09-10 — the earlier claim here was WRONG): `--n-cpu-moe N` moves the **first N layers'** experts to CPU in **both** beellama and upstream. Verified in source, not just help text: `llm_ffn_block_regex()` builds `blk\.%d` for `i = 0..N-1` (`beellama.cpp/common/common.h:1242`, applied at `common/arg.cpp:3046`), and upstream b10894's own help reads "keep the Mixture of Experts (MoE) weights of the first N layers in the CPU". There is NO opposite counting direction — the same N transfers between these two engines.

## Built-in router mode (verified 2026-09-10 — relevant to any auto-swap feature)

Upstream llama.cpp **and** beellama ship a router server; ik_llama has **none** of it
(484 help lines, zero router flags). Verified by running `--help` on each local
`llama-server.exe` and by a live launch on this box (logs `router mode` +
`models will be automatically loaded on-demand`).

| Flag | upstream | beellama | ik_llama |
|---|---|---|---|
| `--models-dir PATH`, `--models-preset PATH` (INI) | yes | yes | no |
| `--models-max N` (default 4, 0 = unlimited) | yes | yes | no |
| `--models-autoload` / `--no-models-autoload` | yes | yes | no |
| `--sleep-idle-seconds` (unload an idle model) | yes | yes | no |
| `LRU eviction` + request queueing at `models_max` | yes | yes | no |
| `dedup-cache-models` preset key (hide HF-cache dupes) | yes | yes | no |
| `/models/load`, `/models/unload`, `/models/reload`, `/models/sse` | — | yes | no |
| preset-only `load-on-startup`, `stop-timeout` | — | yes | no |

- **Live proof of swapping** (`scripts/_research_moe/test_router_swap.py`): router with
  `--models-max 1` + an INI carrying our real MoE flags; loading a second model logged
  `unload_lru: models_max limit reached, removing LRU name=...` then loaded the new one.
  So on-demand swap with a concurrency cap needs **no** llama-swap on a single-backend box.
- **INI schema** (`beellama.cpp/docs/preset.md`): option names WITHOUT leading dashes
  (`ctx-size`, `n-cpu-moe`, `cache-type-k`), shared values in `[*]`, one section per
  model named as its router model id, CLI args override the preset, remote presets via
  `-hf user/preset-repo`. Never put `hf-token` in a preset.
- Sleep = real VRAM release: entering it calls `destroy()`, waking calls `load_model()`
  (`beellama.cpp/tools/server/server-context.cpp:1114-1130`, armed by
  `queue_tasks.start_loop(params.sleep_idle_seconds * 1000)` at L4785).
- `unload_lru()`/`ensure_model_ready()`/`dedup-cache-models` exist in upstream master too
  (`tools/server/server-models.cpp:1107/1121/1488/756`); beellama's addition is the
  `/models/*` API plus the two preset-only keys.
- **Router caveat observed live**: it also published an unrelated
  `unsloth/gemma-4-E2B-it-GGUF:Q4_K_XL` entry auto-discovered from the local HF cache —
  use `dedup-cache-models`/`--models-dir` scoping to avoid surprising `/v1/models` rows.
- Reference stack found in the wild (`thecodacus/local-ai-configs`): llama-swap in front
  of `llama-server --models-preset models.ini --models-max 1`, with `sleep-idle-seconds =
  600` in `[*]` and per-model `n-cpu-moe` in each section — i.e. the INI router is the
  right substrate for a preset fleet.

## MoE expert cache — UPSTREAMED 2026-10-07, no fork needed (re-checked 2026-10-10)

**The expert cache is in upstream llama.cpp** — PR #29887 *"llama: add a GPU cache for
MoE experts kept in host memory"* (author `am17an`, a ggml maintainer; an explicit
**port of the qvac-fabric MoE cache**, `tetherto/qvac-fabric-llm.cpp`, Tether's
edge-inference project), merged **2026-10-07**; multi-GPU in PR #30112, merged
2026-10-08. Verified against the **b11541** tag (nightly 2026-10-10):
`src/llama-moe-cache.cpp` (25 546 bytes) and the flag are present.

**Usage:** `--moe-cache-mib N` — GPU cache (MiB) for MoE experts kept in host memory
via `-cmoe`/`--n-cpu-moe`. LRU eviction; MUL_MAT_ID on host experts runs on the GPU,
only misses upload; **decode batches only (≤ 32 tokens — pp keeps the regular
path)**; separate banks per expert layout; **~10% of total expert size is a good N**.
Env: `LLAMA_ARG_MOE_CACHE_MIB`. With `--fit` the cache is counted against the budget
(we don't use --fit; explicit `-cmoe`/`--n-cpu-moe` + the flag works per the PR's own
best rows).

**Measured claims:**
- Upstream PR (Qwen3.8-Flash-Next Q4_0, EPYC 7742): RTX 4090 25.0 → 39.4 t/s
  (1.57×, `--fit` + 6.4 GB cache), 40.7 (1.62×, `-cmoe` + 10.7 GB cache);
  RTX 5090 30.8 → 67.8 (2.20×, `-cmoe` + 18.6 GB). Hit rates 72–89%.
- Independent blog (dotnetperls, 2026-10-08, RTX 3060): **gemma-4-26B q4_0
  48 → 68 t/s (+29%) at `--moe-cache-mib 7200`** — tips: free VRAM matters
  (quantized KV q4_0 — we already do), disabling MTP helped (matches our
  MTP-on-A3B negative).
- No regressions reported yet (3 days old); tracker shows only per-device-comma
  feature requests (#30205/#30163) and future work (#29949 GPU-resident LRU,
  #29963 pipeline parallelism).

**Measured on THIS box (2026-10-10, b11541, 96K, q4_0 KV, port-8099 protocol;**
`scripts/_research_moe/bench_moe_cache*.py`, logs `moe_cache_b11541.jsonl`,
`moe_cache_steady.jsonl`, `moe_cache_hybrid.jsonl`). Warm-cache steady state
(warmup gen + 2 measured), all experts in RAM (`-cmoe`) + cache:

| Model | config | cold 220-tok | **steady tg** | pp | free |
|---|---|---:|---:|---:|---:|
| Qwen3.6-35B-A3B Q6_K | `-cmoe --moe-cache-mib 9000` | 25.7 | — | 216 | 3481 |
| Qwen3.6-35B-A3B Q6_K | `-cmoe --moe-cache-mib 10500` | 28.8 | 36.0 | 228 | 1988 |
| Qwen3.6-35B-A3B Q6_K | `-cmoe --moe-cache-mib 11500` | 27.8 | **40.8** | 251 | 1043 |
| Gemma-4-26B-A4B Q4_K_M | `-cmoe --moe-cache-mib 8500` | 44.4 | — | 707 | 2973 |
| Gemma-4-26B-A4B Q4_K_M | `-cmoe --moe-cache-mib 9500` | 46.9 | 65.8 | 836 | 1979 |
| Gemma-4-26B-A4B Q4_K_M | `-cmoe --moe-cache-mib 10500` | 46.0 | **72.2** | 1101 | 1006 |

vs the standing beellama records (qw 29.6 tg / 420 pp; gm 47.5 tg / 1530 pp):
**+38% / +52% decode**, at the cost of **−40% / −28% prefill** (large batches
keep the regular CPU path — only decode batches ≤32 tokens use the cache).
Cache scales with size until the VRAM edge (qw 11500 → free 1043 MB is the
sweet spot; do NOT go further). **Cold-start is real**: the LRU is empty after
load — the first ~200 tokens run at 25–47 t/s; steady state needs a warm cache.

**Measured negative — `--fit` + `--moe-cache-mib` on 16 GB (do not retry):** fit
under-reserves for the cache (free ended ~200 MB on both models) → WDDM spill →
qw **3.65 t/s**, gm 13.5 t/s (vs 40.8/72.2 for the explicit `-cmoe` recipe).
This is the VRAM-edge law hitting the auto-planner: with the cache as a VRAM
consumer, place experts EXPLICITLY (`-cmoe`) and size the cache by hand.

**New presets (ADD-only, the 12 old ones untouched):**
`Qwen3.6-35B-A3B (MoE cache)` = base params + `-cmoe --moe-cache-mib 11500`,
`Gemma-4-26B-A4B (MoE cache)` = base + `-cmoe --moe-cache-mib 10500`, both port
8888. **They require the upstream engine ≥ b11541** (beellama rejects the flag
and dies at startup); installed at `llama.cpp/versions/b11541-cuda-13.4/`.
Use them for chat/agentic (long generations); keep the (Bee MoE) presets for
prompt-heavy work (2× better prefill).

**Dense Qwen3.8-27B — checked, nothing new (2026-10-10):**
- The new GDN CUDA kernel (#30087, "four GDN state columns per warp", merged
  2026-10-08, in b11541) did NOT move the needle here: IQ4_XS-pure with the
  "Qwen3.8-27B (llama.cpp upstream)" preset params measured **12.08 t/s on
  b11541 vs 12.29 t/s on beellama v0.4.7** (same model, same params). That
  preset is CPU-FFN-limited (`--override-tensor ...ffn_.*=CPU`, 8 layers →
  ~1.1 GB of FFN computed per token on the i7-5820K) — the engine doesn't
  matter. ik_llama + IQ4_KT (whole model in VRAM, 35.9 t/s) stays the dense
  champion; `dense_b11541.jsonl` has the A/B.
- `--cpu-mtp` (CPU-offloaded MTP drafter) was **NOT merged** — three attempts
  (#29618/#29619/#29620) all closed unmerged. The 48K MTP limit stands.
- `--cache-ram` (default 8192 MiB) is the **RAM prompt-state cache** for idle
  slots (PR #16391) — a capacity/UX feature (conversation switching), not a
  decode-speed feature. Noted, not tuned.

**Consequences for EngineBay (updated after measurement):**
- The gain DID reproduce — warm-cache steady decode beats our beellama records by
  +38% (qw) / +52% (gm). The (MoE cache) presets above ship it; b11541 is already
  installed at `llama.cpp/versions/b11541-cuda-13.4/` and the asset naming is
  unchanged, so Check Updates fetches newer builds with no code change.
- beellama remains the engine for the no-cache path (its `(Bee MoE)` presets keep
  the prefill crown: 420/1530 t/s pp vs the cache configs' ~250/1101). Watch for a
  beellama rebase onto ≥ b11541 — then it inherits the cache too.

**The three third-party forks, for reference (all pre-date/pre-empt the upstream
port; the core idea won and is upstream now):**
- `GenerelSchwerz/llama.cpp` (`moe-cache` default branch, 138★): richer variant
  (`--moe-expert-cache-size/-mib/-layers/-host-pinned-mb`, early-router, grouped
  decode). Its wiki claims Qwen3.6 35B 64→147 t/s on a 5070 Ti 16 GB, but its
  extras have open crashes (#151 `--moe-expert-profile` on our exact arch,
  #112 illegal access in `prepare_residency`) and it has **no releases** — build
  only if upstream's gain disappoints. Its `beellama/main` branch has KVarN but
  NOT the expert cache (separate lineages per #113).
- `thecodacus/llama.cpp` (`perf`): profile-based cache (`llama-moe-trace` → CSV →
  `--moe-cache-profile/--moe-cache-slots`), supports `qwen35moe`; issues disabled,
  zero releases — no public validation.
- Its "Fable prefill" claim (`GGML_CUDA_REGISTER_HOST=1`, +64% pp): already
  upstream, **live-tested here as NEGATIVE** (ABBA: tg −4.6%, pp −0.3%,
  `scripts/_research_moe/host_register_abba.jsonl`). Do not enable.
- `FreeToken` (dedicated MoE runtime, Linux/CUDA): measured at parity with the
  moe-cache approach on a 5070 Ti by the fork's own wiki — not a better engine,
  and not for Windows.

Full consolidated assessment: `scripts/_research_repos/REVIEW.md` (§2.0 has the
upstream-merge update; §8/P0 is the revised no-build test plan).

## VRAM guard + DLL diagnostics (launcher)

Ported from Quartermaster (github.com/Quartermaster-Labs/Quartermaster, MIT — attribution kept in `scripts/engine_diag.py`).

**DLL diagnostics** (`scripts/engine_diag.py check <exe>`): walks the PE import table (graph, app-dir→System32→SysWOW64→SystemRoot→PATH, api-ms-*/ext-ms-* skipped) and names missing DLLs with actionable advice (CUDA runtime / NVIDIA driver / VC++ / HIP). Wired into the launcher: checked before launch (advisory Yes/No) and re-run automatically when the server dies before "model loaded" (typical 0xC0000135 silent exit).

**VRAM reading** (`scripts/engine_diag.py vram`): vendor-neutral, no nvidia-smi — PDH `\GPU Adapter Memory(*)\Dedicated Usage` (system-wide usage, grouped/summed per LUID) + classic DXGI `IDXGIFactory::EnumAdapters`/`GetDesc` (total; matched to the PDH adapter by LUID). Free = total − used. Also lists per-process VRAM holders via PDH `\GPU Process Memory(*)` (pid from instance names).

**Guard behavior** (in `launcher.py` `_vram_guard`, reserve = 512 MB — below ~100 MB free llama.cpp offloads to RAM instead of crashing):
- 🟢 free ≥ need + 0.5 GB → silent launch
- 🟡 need ≤ free < need + 0.5 GB → log + status bar, launch
- 🔴 free < need **and need is MEASURED** → modal, EVERY launch (nothing remembered): Launch anyway / Smaller context (one-launch `-c` shrink: weights + KV·ratio ≤ budget; preset untouched) / Who holds VRAM (live holder list; own llama-* servers stop freely, other inference apps stop with warning, browsers/games display-only) / Re-measure (2.5 s driver settle)
- 🔴 free < need **but only estimated** → warn only, launch — an estimate NEVER blocks (first launch of a new model must work)
- ⚪ PDH/DXGI unavailable → launch without check

**Need value source**: `vram_records.json`, keyed `engine|model-basename|c<ctx>`. Real measurement = PDH system-wide delta between pre-launch baseline and post-"model loaded" snapshot (works on engines that don't print VRAM lines, e.g. beellama v0.4.5). Fallback estimate = GGUF file size + 2 GB buffer, always labelled "estimate". Presets are NEVER modified by the guard.

## Update downloader (fixed 2026-09-10)

`_download_paired` in `launcher.py`: streamed 256 KB-chunk fetch with **live MB progress** (`X / Y MB` via `_set_progress_signal`), 30 s stall-timeout per read, 3 retries with backoff, truncation/size checks, errors surfaced to BOTH the log and the `dl_progress_label`. Root cause of the old "hangs forever on Downloading...": GitHub API 403 rate-limit (60 req/hr unauth per IP — reproduced live) or a stalled asset connection left the old `resp.read()` silent for up to 300 s with zero feedback.

**Optional proxy** (user-mandated design — never forced): `"proxy": "http://host:port"` in `launcher_config.json` → `urllib.request.build_opener(ProxyHandler({...}))` for API + asset fetches; empty/absent = direct. Works for any proxy system (HTTP CONNECT).

**Release layout (v3.0.0+)**: the main zip (code, presets, scripts; engines download on demand via the GUI) is repackaged every release via `scripts/package_release.py`. The ik_llama binaries live as a **one-time asset** (`ik_llama-v3.0.0-win64.zip`, 608 MB) — subsequent releases do NOT re-upload it; README links directly to the permanent asset URL (`releases/download/v3.0.0/ik_llama-v3.0.0-win64.zip`). Rebuild + re-upload happens only when ik_llama itself moves to a new commit or a different CUDA arch: then package with `--ik`, upload as a new asset, and update the README link. Machine-local files (`launcher_config.json`, `vram_records.json`, `launcher_history.json`, logs) are never packaged.

## Model Library (launcher "Library" button)

`ModelLibraryDialog` in `launcher.py`: recursive `*.gguf` discovery under a **user-chosen root** (nothing hardcoded — `cfg["model_root"]` in `launcher_config.json`, gitignored; first open asks via native directory dialog, defaults checked: `~/Ai/Models`, `~/models`, `~/.cache/lm-studio/models`). Search-by-substring, per-row fit dot, `[projector]`/`[draft]` tags from filename, arch/size columns.

- **Fit-dot math (fixed 2026-09-10)**: need = measured record (max across engines/ctx, case-insensitive basename match) else size + **calibrated overhead** (`_dense_overhead_mb`: avg of measured footprint−file_size across `vram_records.json`, fallback flat `VRAM_BUF_EST_MB`). Compared against a **ceiling = total−600 MB**, NOT live free: WDDM evicts dwm/chrome when llama.cpp allocates, so live-free dots called 14 GB models red that launch fine (measured: IQ4_KT 15204 MB, Magistry 15237 MB, both fit 16063−600). `library_entry_need_mb` takes the path as an explicit arg — the library cache stores it as the DICT KEY (`entry.get("path")` is empty → records never matched; this bug made every row use the estimate branch).
- **Cache contract** (chosen by user over full-scan/lazy variants): `cfg["library"]` = {path: {size, mtime, meta}}. Opening the dialog = cheap stat validation (new files appear as unindexed, vanished files drop). "Rescan" = full rewalk + GGUF header read into cache. `_ensure_scan` counts indexed entries **under the current root only** — leftover foreign-dir entries (e.g. from an e2e test) must never suppress the first scan.
- **GGUF header reader** `diag.gguf_metadata(path)`: bounded stream (≤8 MB read, early exit once arch+name+ctx known — tokenizer arrays at header tail skipped; ~1 ms warm vs 2.3 s naive full parse on HDD). Returns arch/name/size_label/ctx/blocks/quant/file_type. `general.file_type` is often ABSENT (ik-quant builds) — quant falls back to filename.
- **MoE models (Qwen3.6-35B-A3B, Gemma-4-26B-A4B)**: detected via `size_label` regex `NNB-AxB` (total-active params) or `expert_count` KV — no tensor parsing. In the list: ⚫ dot + `[MoE offload]` tag instead of a false 🔴 (a 26.6 GB MoE file does NOT mean "doesn't fit" — it runs with `--n-cpu-moe`/`-ot exps=CPU` keeping only attention+KV+shared on GPU). At launch (`_vram_guard`), a MoE model without an offload flag in params gets a loud log+statusbar warning (never blocks): experts would spill to shared memory (WDDM) and crawl.
- **Draft tagging rule**: a companion draft is a separate `mtp-*` file (e.g. `mtp-Qwen_Qwen3.6-35B-A3B-Q8_0.gguf`); a main model merely NAMED `*-MTP` (Qwen3.8-27B MTP-tuned, 14 GB) is NOT a draft — never tag by suffix.
- **Tests must not touch `launcher_config.json`**: the dialog persists via `save_config(self.cfg)` — `test_library_e2e.py` monkey-patches `launcher.CONFIG_FILE` to a scratch file (an earlier version leaked `_libtest_tmp` entries into the real config and suppressed the user's first scan). Tests: `test_gguf_meta.py`, `test_gguf_moe.py`, `test_library_e2e.py` (isolated), `test_lib_fit_dots.py` (dots vs records), `test_launcher_smoke.py` (offscreen: 0 red rows, MoE markers, download-path asserts).

## Job Object — children die with the parent (PORTABLE RECIPE)

`engine_diag.setup_job_tree()` (called once in `launcher.py:main()` before QApplication): the process assigns ITSELF to a Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | BREAKAWAY_OK` and leaks the handle. Every spawned child inherits the job → when the parent dies BY ANY MEANS (graceful close, crash, kill -9, TerminateProcess), the OS reaps the whole tree. Orphaned llama-server.exe holding VRAM becomes physically impossible.

- **ctypes gotcha (the reason a naive port fails)**: kernel32 function pointers default to `restype=c_int` and TRUNCATE 64-bit handles — `GetCurrentProcess()`'s pseudo-handle arrives as `0x00000000FFFFFFFF` → `ERROR_INVALID_HANDLE (6)`. You MUST set `restype = c_void_p` on `CreateJobObjectW` and `argtypes = [c_void_p, c_void_p]` on `AssignProcessToJobObject` (assign BEFORE SetInformationJobObject — order matters when the target is self).
- Nested jobs are fine on Win8+ (task scheduler / CI parents).
- `BREAKAWAY_OK` keeps self-update relaunch legal (`CREATE_BREAKAWAY_FROM_JOB`), costs nothing.
- On failure return False and keep manual taskkill fallbacks — the job is a safety net, never a requirement.
- Verified live (`scripts/test_job_tree.py`): parent hard-kills itself with TerminateProcess → child dies with it, zero orphans.
- **Reusable in other projects** (e.g. qwengate-deepseek when it spawns long-lived children): copy `setup_job_tree()` from `scripts/engine_diag.py` — it is dependency-free (ctypes only).

## Lessons from Quartermaster (for future work)

- **Admission vs shed ceilings must differ**: admission (can I load?) charges a reserve; a shed/watchdog ceiling (should I evict a RUNNING model?) must NOT — otherwise a model sized within the reserve of the budget unload/reload-loops forever (they hit this exact bug). Relevant the day EngineBay runs two servers (8080+8888) against one GPU.
- **Quant token parsing belongs in ONE place**: model-name → (base, quant) parsing, written as stable quant FAMILIES (IQ*, K*, TQ, MXFP4, NVFP4…) rather than an enumeration, or every new ggml type breaks four consumers at once (their `quant.go` story). Relevant when the model fleet grows beyond Qwen/Gemma.
- **GGUF parser + auto load-planner** (`autogen/gguf.go` + `generate_sizing.go`, ~1.5k lines Go): reads arch/blocks/quant-from-tensors from the GGUF header and computes -ngl/-c/--n-cpu-moe per architecture (dense vs MoE vs recurrent, KV per-token per-arch, MTP-draft overhead). DELIBERATELY DEFERRED, not rejected: the measured-record approach (PDH before/after) is more accurate for already-launched presets, but the parser still covers (a) FIRST launch of a brand-new model with no record, (b) real quant read from tensor types, not filename, (c) cross-arch context tiering when new models arrive. Implement when adding vLLM/Gemma models or when preset hand-tuning hurts.

## How to run

```bash
# Start server (Windows CMD, upstream llama.cpp)
start-llama.bat

# Start server (Windows CMD, BeeLlama KVarN)
start-beellama.bat

# Start server + Hermes
launch-hermes-llama.bat

# Open GUI
Launcher.bat

# Smoke test (after activating venv)
source .venv/Scripts/activate
python scripts/smoke_test.py
```

## Git workflow rule (user-mandated, 2026-10-10)

**Commits and pushes happen ONLY on an explicit user command.** Finishing a
task does NOT include committing it: make the changes, run the tests, then
PROPOSE the commit (with the ready message) and WAIT for the user's
confirmation. Same for pushes. (Established after the assistant committed and
pushed several steps without asking; the user accepted those particular
commits, but the process rule is now explicit.)

## Git push from this workspace (working method)

Plain `git push` fails in this sandbox: `credential.helper=manager` tries to
open a GUI prompt and `sh.exe` can't create its signal pipe. The working
method uses the already-authenticated GitHub CLI token via an embedded URL
(push only; remote is restored to the clean URL afterwards):

```powershell
$token = gh auth token          # gh is logged in as Sucotasch
$orig  = git remote get-url origin
git remote set-url origin "https://x-access-token:$token@github.com/Sucotasch/enginebay.git"
git push origin main
git remote set-url origin "$orig"   # always restore!
```

(Tested 2026-09-01: pushed `main`, worked. Don't commit the embedded-token URL.)

## Alternative engines

The launcher supports multiple llama-server engines. Each engine has its own GitHub release source, version download dir, and asset parser:

| Engine | Repo | Versions dir | Extra cache types |
|--------|------|--------------|-------------------|
| `llama.cpp` (upstream) | `ggml-org/llama.cpp` | `llama.cpp/versions/` | — |
| `beellama.cpp` (fork) | `Anbeeld/beellama.cpp` | `beellama.cpp/versions/` | `kvarn2`-`kvarn8`, `q2_0`-`q6_1`, `--kv-tail-tokens` |
| `ik_llama.cpp` (fork, **manual build**) | `ikawrakow/ik_llama.cpp` | `ik_llama.cpp/versions/` | IQ4_KT/IQ4_KS, IQK quants (ggml types > 49) |

**ik_llama.cpp has NO prebuilt Windows binaries** (only tag `t0002` with 0 assets). It must be built from source. This is the ONLY engine that can read models quantized with ik_llama.cpp's extended types — e.g. `Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS-MTP.gguf` (ggml type 144, unreadable by beellama which stops at type 49).

To build (see `build-ikllama.bat`):
1. Requires: VS BuildTools (vcvars64.bat), CMake ≥ 3.24, Git, CUDA Toolkit (nvcc + cublas.lib).
2. CUDA 13.1 + MSVC 14.44 need `CUDA_PATH_V13_1` env var set BEFORE vcvars64, or MSBuild fails with "CUDA Toolkit directory '' does not exist".
3. Build command: `cmake -S ik_llama.cpp -B ik_llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_LLAMAFILE=OFF` then `cmake --build ... --config Release --parallel 6`. **Run `build-ikllama.bat` by hand (double-click / own terminal), NOT through the agent sandbox** — the sandbox blocks the inter-process pipes MSBuild uses for parallel worker nodes, so the build silently degrades to ONE process (11-13% CPU, several hours). Outside the sandbox, `--parallel N` (default 6) runs 4-6 parallel cl.exe processes like normal MSVC projects.
4. Runtime CUDA DLLs (cublas64_13.dll, cublasLt64_13.dll, cudart64_13.dll) are NOT in the local CUDA v13.1 `bin` — copy them from `beellama.cpp/versions/preview-v0.4.4-cuda-13.1/`.
5. **Builds take 30-90 min on i7-5820K.** Never interrupt — partial builds must restart from scratch.
6. The launcher's "Check Updates" on this engine shows build instructions (manual_build flag); it does NOT query GitHub releases.

To add a new engine: extend the `ENGINES` dict in `launcher.py` with `label`, `repo`, `api`, `versions_dir`, a `classify(asset_name) -> (kind, cuda)` parser (or `classify: None` + `manual_build: True` for source-built engines), and `default_params`. The GUI dropdown, update checker, and version download all read from this registry.

**Engine-candidate principle (user-reminded 2026-10-10): EngineBay is a MULTI-ENGINE
shell, not a llama.cpp launcher.** The registry is the extension point, and "not
llama.cpp-shaped" is NOT a disqualifier. A candidate enters when it can be evaluated
on three criteria only: (a) Windows availability — shipped binaries, or buildable
with our MSVC+CUDA toolchain (ik_llama precedent); (b) it adds a capability the
current engines lack (new quant family, new serving model, new API surface); (c) it
is manageable by the launcher (versions dir + DLL diagnostics + presets still apply).
Standing candidates kept warm in `scripts/_research_repos/REVIEW.md`: vllm.cpp
(§10 — EXL3 quants, radix prefix caching; waiting on Windows), Strata (§7 — would
need stability + Windows + multi-model). Never reject a candidate for being "a
different engine class" — reject it for failing (a)-(c) today, and say which.

To use BeeLlama:
1. In the GUI, set the **Engine** dropdown to "BeeLlama.cpp (fork)".
2. **Check Updates** → download a Windows CUDA build (e.g. `v0.4.3-cuda-13.3`).
3. Click **Use** to activate it, then load the "Qwen3.8-27B (Bee KVarN pure)" preset.

## Model details

Qwen3.8-27B (qwen35 arch) is a **dense** model (not MoE). The primary
`Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS-MTP.gguf` (~14 GB) is only readable by
ik_llama.cpp (trellis quants 144/145). The IQ4_XS variant (~13.5 GB) is readable
by all engines. On 16 GB VRAM, measured 35.9 t/s at 96K context (pure mode);
MTP speculation fits only up to 48K. (The older Qwen3.6-27B is a hybrid dense
model: 48 DeltaNet layers + 16 GQA attention layers.)

## llama-server binary

Auto-discovered from:
1. `LLAMA_SERVER_PATH` env var
2. LM Studio cache: `~/.cache/lm-studio/extensions/backends/`
3. PATH
4. Common install locations
5. Installed engine versions (via the "Use" button in the GUI)

## Hermes + DeepSeek Harness integration

Launcher auto-registers the server as a local provider in BOTH clients, and
port changes in the GUI auto-sync to both configs:

| Client | Config | Provider | Sync mechanism |
|---|---|---|---|
| Hermes CLI | `~/.hermes/config.yaml` | `local-llama` | `_on_port_changed` → regex update of `base_url` |
| DeepSeek Harness GUI | `~/.dsh/settings.yaml` | `local_llama` (under `llm-pi-ai.providers`) | `_on_port_changed` → `_dsh_upsert_local_llama()` block-scoped update of `baseURL` |

The provider is created on first launch if missing. DSH settings.yaml is a
user-owned config — only the `local_llama` block is ever touched, and `_ensure_dsh_provider()`
backs up nothing itself: always keep `~/.dsh/settings.yaml.pre-*` backups if you
hand-edit it. `_dsh_upsert_local_llama(content, host, port)` is a pure module-level
function (unit-testable); it updates the port when the block exists and inserts a
fresh block under `llm-pi-ai: providers:` when it doesn't.

## Optimal launch command (ik_llama, Qwen3.8-27B IQ4_KT/KS, 96K pure, 35.9 t/s)

```bash
llama-server \
  -m "/path/to/Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS-MTP.gguf" \
  -c 98304 -np 1 -ngl 99 -b 1024 -ub 256 \
  --cache-type-k q4_0 --cache-type-v q4_0 \
  -t 5 -tb 6 --flash-attn on --jinja --reasoning auto \
  --temp 1.0 --min-p 0.0 --top-p 0.95 --top-k 20 \
  --presence-penalty 0.0 --repeat-penalty 1.0 --no-mmproj-offload \
  --host 127.0.0.1 --port 8080
```

For upstream llama.cpp with Qwen3.6-27B IQ4_XS, use `--reasoning off --kv-unified -b 2048 -ub 512` instead.

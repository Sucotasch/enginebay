# EngineBay — LLM Inference Server

![EngineBay Launcher](Screenshot/enginebay-launcher.png)

Local llama.cpp inference server with PyQt6 GUI launcher, multi-engine support,
and version management. Provides OpenAI-compatible API for Hermes CLI client
and DeepSeek Harness GUI.

**Primary model:** Qwen3.8-27B (IQ4_KT/KS / IQ4_XS, ~14 GB GGUF) on **RTX 4070 Ti SUPER
(16 GB VRAM)**. Achieved: **35.9 t/s** at 96K context (pure mode, ik_llama.cpp),
**~30x on repeated agent requests** (prompt cache in RAM, verified 26.5s warmup → 0.86s repeats).

**Qwen4-35B-A3B (2026-12, measured here):** the 36.1 GB `qwen4exp` MoE runs on the same 16 GB
card in place (Rule 0 — a standard GGUF, no conversion, no derived copies). **seppia** reaches
**68.1 t/s at 256K** (70.6 at 128K, ~2.3K t/s prefill, `--drafter none`); **llama.cpp b13171**
with the measured expert edge `--n-cpu-moe 18` reaches **53.4 t/s at 128K** (median of 6×512,
temp 0). The edge is one expert layer wide: 17 spills to 18.0 t/s with 63 MB free, while
18/19/20/21/22 give 53.4/51.4/49.1/47.9/45.8. Presets: `Qwen4-35B-A3B (MoE)`,
`(MoE non-thinking)`, `(seppia 256K)`, `(seppia 256K non-thinking)`. Gates: needle 3/3 at
37.7K/103.5K/169.4K, QA 26/26, deterministic at temp 0.

**MoE fleet (2026-09 campaign, measured):** Qwen3.6-35B-A3B Q6_K (26.6 GB) and
Gemma-4-26B-A4B (23.5 GB) run on the same 16 GB card via expert offload
(`--n-cpu-moe`) — **29.6 t/s** and **47.5 t/s** decode respectively. Presets
"(Bee MoE)" ship in `launcher_presets.json`. Full research:
[scripts/_research_moe/RESEARCH.md](scripts/_research_moe/RESEARCH.md).

**MoE expert cache (2026-10, upstream llama.cpp ≥ b11541, measured here):** the
new `--moe-cache-mib` (PR #29887, a port of the qvac-fabric cache) keeps the
hottest experts resident in VRAM with LRU eviction and runs decode MUL_MAT_ID on
the GPU — only misses upload over PCIe. With all experts in RAM (`-cmoe`) plus a
~10.5–11.5 GB cache, **warm-cache steady decode hits 40.8 t/s (Qwen3.6-35B-A3B,
+38%) and 72.2 t/s (Gemma-4-26B-A4B, +52%)** on this 16 GB card — at the cost of
~40% slower prefill (large batches keep the regular CPU path). Presets
"(MoE cache)" ship for chat/agentic workloads; the "(Bee MoE)" presets remain
prefill champions. The cache is in upstream **and** beellama v0.4.9+/v0.5.0 (it merged upstream
`d327bf1f0`); see the MoE section of AGENTS.md for the flag boundaries.

**Inkling 2 Mini (2026-11, llama.cpp ≥ b12600, measured here):** Thinking Machines' looped
26B MoE (3.4B active, 48 layer visits) as a GGUF. Measured **under ordinary desktop load**
(100-tab browser + playing video): `--n-cpu-moe 6` at 96K with **f16 KV** gives **30.3 t/s
decode (min 29.7 over 3 reps) and ~550 t/s prefill**, worst free VRAM 46 MB with no spill
(the shipped preset measured **31.4 t/s / 621.5 pp / 231 MB free** on an idle card).
Re-measured 2026-12-14 with b13171: **39.1 t/s decode / 807 t/s prefill at 9K, 1.2 GB free**
(b12628: 26.0 / 556 / 164 MB); QA 24-26/26, needle 3/3 at 16K, the GGUF's own Inkling template
(6867 chars, `reasoning_effort` and tool calls verified). **seppia cannot load this GGUF** - it
needs the official `blk.0.attn_sink.weight`, while this file carries `attn_sink_proj.weight`; the
launcher now refuses before launch with that exact reason.
The preset "(MoE)" ships it. The expert cache is the *wrong* tool for this model — with a
13.76 GB expert pool, holding 18 of 24 expert layers on the GPU beats caching (cache config:
17.1 t/s at pp 12.7). It earns its place on quality, not speed: it leads Qwen3.8-27B on most
coding/agentic benchmarks (SWEBench Pro v2 Hard 77.9 vs 73.8, DeepSWE 48.2 vs 42.2).

## Features

- **PyQt6 GUI launcher** — model selection, presets, llama.cpp version management
- **Auto-discovery** — finds Hermes config and llama-server binary automatically
- **Version manager** — download, install, and switch between llama.cpp releases from GitHub (streamed download with live MB progress, stall-timeout, retries, and an optional configurable proxy via `launcher_config.json` `"proxy"` key)
- **Four engines, one API** — upstream llama.cpp, BeeLlama.cpp (fork), ik_llama.cpp (fork,
  source-built) and **seppia** (GGUF-native, SealKV, PLE on host), each with its own version
  directory, download/activation, DLL diagnostics and flag boundaries
- **Model Library** — recursive GGUF discovery under a user-chosen root with a persistent header cache: search, per-row fit dots (🟢🟡🔴 against measured VRAM records / calibrated estimates), `[MoE offload]` ⚫ markers for MoE files (they run with expert offload — a red dot would be a lie), `[projector]`/`[draft]` tags
- **MoE expert offload + expert cache presets** — measured `--n-cpu-moe` configs for Qwen3.6-35B-A3B and Gemma-4-26B-A4B (see the VRAM-edge law below), plus upstream `--moe-cache-mib` variants (+38%/+52% warm decode, see the cache table)
- **Preset usage tooltips** — every preset carries a `desc` note (which model to pair, required engine, when to use it) shown as a tooltip when hovering the preset list and the selected preset; preserved and editable when re-saving a preset
- **Engine-safe presets** — presets carry params/host/port only (never model paths); incompatible flags are auto-detected when switching engines or loading presets, with a warning dialog instead of a crash
- **Health monitor** — real-time server status in the GUI
- **Hugging Face cache as a source** — the library also lists the GGUFs already inside the HF hub
  cache (`~/.cache/huggingface/hub`, `HF_HOME`, `HF_HUB_CACHE`) and launches them in place, labelled
  `[HF] org/repo/file.gguf`; nothing is copied (Rule 0)
- **Prefix warmup (F1)** — a GUI row parks the agent's system+tools prefix in the engine's RAM prompt
  cache once per launch (measured 1.6 s for a 261-token prefix; later requests report
  `cached_tokens`), so the first real request does not pay the cold prefill
- **`Context...` picker (F3)** — one row per candidate context (64K/96K/128K/192K/256K) with need MB,
  free MB, verdict (fits / tight / spill) and the **source** of each number: a real `vram_records`
  measurement, an estimate from the nearest measurement plus a KV slope, or `unknown`; applying
  rewrites only the context flag
- **`Fit...` planner (F4)** — sizes the expert split from the GGUF's own tensor table and the KV at
  the chosen context, applies `--n-cpu-moe`/`-b`/`-ub` in place and prints its reasoning; it refuses
  rather than invent a layer count when KV cannot be backed by a measurement, log line or GGUF shape
- **`Fields...` editor (F6)** — the params string as 18 modeled fields; applying rewrites only the
  edited value and keeps every other flag byte-identical (quoted `-ot` patterns and both
  `--flag value` / `--flag=value` survive)
- **Multi-model VRAM pool (F5)** — launchers on the same box share `launcher_pool.json`; when VRAM is
  short the guard offers to stop the oldest launcher's server (oldest-first, 1 GiB margin, only
  after verifying the PID is one of our engine images)
- **Host-binding guardrail (F9)** — loopback needs no key and no key is generated; an exposed bind
  (`0.0.0.0`, a LAN address) is refused unless `api_key` is configured, and the launch log redacts it
- **TPE-lite autotuner (F7)** — `python scripts/autotune.py` searches a discrete knob space, ranks
  configs by median decode from `usage`, sanity-checks for loops, and runs a QA + determinism gate
  before accepting a winner
- **`doctor` (F2)** — `python scripts/doctor.py` reports config, engines/DLL health, live VRAM (incl.
  shared/committed, spill warning), client sync, presets and disk in one pass; exit 1 only on FAIL
- **Hermes + DeepSeek Harness sync** — auto-registers the running server as a local provider in both
  `~/.hermes/config.yaml` and the DSH profile (`~/.dsh/profiles/*/cordis.patch.yml` on DSH NEXT;
  `~/.dsh/settings.yaml` on older layouts), keeping the port in sync when you change it
  - **Decensor (experimental, optional)** — a default-off Decensor checkbox in the Engine row for
    freeweights-patched llama.cpp builds only; same GGUF in place, runtime strength 0-1 (default
    0.85), one confirmation per session, no decensor_on persistence, hidden for stock/other engines.
    See [FREEWEIGHTS_PLAN.md](scripts/_research_repos/FREEWEIGHTS_PLAN.md),
    [FREEWEIGHTS_PHASE0.md](scripts/_research_repos/FREEWEIGHTS_PHASE0.md) and
    [FREEWEIGHTS_MUSE.md](scripts/_research_repos/FREEWEIGHTS_MUSE.md).

### Engine candidate under test: PolyStrata

[`scripts/_research_repos/POLYSTRATA.md`](scripts/_research_repos/POLYSTRATA.md) records the
2026-12-27 test of [PolyStrata](https://github.com/simplexai-labs/PolyStrata)'s `strata-poly`
on our Qwen4 / Gemma4 / Inkling GGUFs. It reads standard GGUF in place (Rule 0 passes); at 64K
our three files ran at 96–103 t/s six-sample medians. Qwen4 was also tested at 128K/256K (loads,
needle 3/3); with a *filled* ~112,940-token prompt at 256K it decodes 70.5 t/s vs seppia 67.8 t/s
(~4%, prefill equal). The earlier 101–104 t/s "equal-context" numbers were short prompts at a high
capacity cap, not long-context speed. Not integrated: determinism (Qwen4/Inkling at temp 0) and
broader QA gates remain. No standard models were downloaded.

### Research tool (experimental, parked): gguf-guillotine

Not part of the launcher yet. [`scripts/_research_repos/GGUF_GUILLOTINE.md`](scripts/_research_repos/GGUF_GUILLOTINE.md)
records a parked investigation of [gguf-guillotine](https://github.com/disneyyensid6-cmyk/gguf-guillotine),
a GGUF v3 MoE expert slicer (no re-quantization; Qwen4 calibration bundled, other architectures
need their own). Our read-only checks: Qwen4 Q4_K_M `--keep 160` projects 28.54 GB (−7.54 GB from
36.08 GB); Gemma-4-26B and Inkling inspect but need calibration. This produces a derived model
(outside Rule 0 for normal presets); no output was written. Re-check upstream ~2026-12-29/30.

**2026-12-29:** upstream now warns Qwen4 160E v2 is still experimental and reproduced
incoherent/negation errors; issue #3 reports worse quality than original quantizations. Stay parked;
do not use 160E V2.

### The VRAM-edge law (MoE offload, measured)

Fewer CPU experts is **not** faster: once the GPU-resident share exceeds VRAM, the
driver silently spills to WDDM shared memory and decode craters (33 → 6 t/s). The
optimum is the largest GPU share that still fits with **~600+ MB headroom**; the
spill cliff is one expert layer wide. On this box (RTX 4070 Ti SUPER, beellama
v0.4.5, 96K ctx, q4_0 KV):

| Model | File | Preset | Decode | Prefill | VRAM free |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B Q6_K | 26.6 GB | `--n-cpu-moe 21` (of 40) | **29.6 t/s** | 420 t/s | 650 MB |
| Gemma-4-26B-A4B Q4_K_M | 23.5 GB | `--n-cpu-moe 6` (of 30) | **47.5 t/s** | 1530 t/s | 660 MB |

The expert cache changes the trade-off (upstream ≥ b11541, all experts in RAM +
`--moe-cache-mib`; warm-cache steady state, same box and protocol):

| Model | Preset | Decode (steady) | Prefill | VRAM free |
|---|---|---|---|---|
| Qwen3.6-35B-A3B Q6_K | `-cmoe --moe-cache-mib 11500` | **40.8 t/s** (+38%) | ~250 t/s (−40%) | 1043 MB |
| Gemma-4-26B-A4B Q4_K_M | `-cmoe --moe-cache-mib 10500` | **72.2 t/s** (+52%) | ~1101 t/s (−28%) | 1006 MB |

Cold-start note: the LRU is cold after load — the first ~200 tokens run ~25–47 t/s
below steady state. Do **not** combine the cache with `--fit`: fit under-reserves
VRAM for the cache on a 16 GB card (measured: free ~200 MB → WDDM spill → 3.6 t/s).

Measured negatives (do not retry blindly): MTP draft on A3B, KVarN on MoE archs,
`-ub > 512` at the edge, `-t 6`, blade-edge configs (no headroom — a dwm/browser
spike flips them into spill). Full data: [scripts/_research_moe/RESEARCH.md](scripts/_research_moe/RESEARCH.md).

> Engineering notes, measured VRAM budgets, engine flag differences, and build
> gotchas live in **[dev_guide.md](dev_guide.md)**.

## Quality gates and live verification (2026-12-14)

The launcher ships with 31 standalone test scripts (`scripts/test_*.py`; no pytest, no CI). The
minimum gate before a commit is: `py_compile` both modules, JSON-parse the configs,
`test_preset_desc.py`, `test_no_live_writes.py` and the offscreen `test_library_e2e.py`; the full
set is listed in [AGENTS.md](AGENTS.md#verify-before-committing-minimum-gate).

Measured on the reference box after the 2026-12-14 audit:

| Check | Result |
|---|---|
| Full unit suite (23 scripts, 21 venv + 2 system-Python for PyYAML) | 0 failures |
| GUI offscreen (window + Fields/Context/Fit/Library dialogs) | 12/12 checks |
| Library scan, 200 root + 200 HF GGUFs | 400 entries in 45 ms |
| `doctor.py` | `OK 15 / WARN 0 / FAIL 0 / SKIP 0` |
| Live beellama launch (dense 27B IQ4_XS, 96K, via `_start_server`) | ready, **15 407 MB** recorded, stop frees 15 662 MB |
| Live Qwen4 launch (llama.cpp b13171, `--n-cpu-moe 18`, 128K) | ready in 13-19 s; warmup 1.6 s / 261 tok; **53.42 t/s** median of 6x512 at temp 0; 15 539 MB recorded |
| Live seppia E2E | `/health` 28 s, chat answered `READY` |

Two real defects were found by those live runs and fixed: `_stop_server` spawned `taskkill` with
captured pipes (EPERM in confined environments, so a 15 GB server survived Stop; now no pipes, with
a `proc.kill()` fallback), and `test_vram_e2e.py` set a beellama binary without selecting the engine
(the launcher correctly repointed it to llama.cpp, which then rejected `kvarn5`).

## Project Structure

```
enginebay/
├── launcher.py              ← PyQt6 GUI (model selection, presets, engines, versions, dialogs)
├── launcher_presets.json    ← saved presets (params only — no model paths)
├── launcher_config.json     ← last used config (git-ignored)
├── requirements.txt         ← Python dependencies
├── setup-deps.bat           ← one-time dependency installer
├── dev_guide.md             ← engineering notes, VRAM budgets, engine flags, gotchas
├── AGENTS.md                ← agent instruction file (engine table, build steps)
├── Launcher.vbs             ← launch GUI (no terminal)
├── Launcher.bat             ← launch GUI (fallback)
├── start-llama.bat          ← start server (ik_llama, Qwen3.8-27B, port 8080)
├── start-beellama.bat       ← start server (Qwen3.8-27B, BeeLlama KVarN, port 8080)
├── stop-llama.bat           ← stop server
├── launch-hermes-llama.bat  ← start server + Hermes
├── build-ikllama.bat        ← build ik_llama.cpp from source (manual-build engine)
├── configs/
│   └── inference.env        ← server parameters
├── scripts/
│   ├── engine_core.py       ← pure logic (no Qt): params, ctx/KV planning, pool, HF scan, warmup
│   ├── engine_diag.py       ← PE import walk, VRAM snapshot, GGUF header/layout reader
│   ├── doctor.py            ← one health report (exit 1 only on FAIL)
│   ├── autotune.py          ← TPE-lite knob search + QA/determinism gate
│   ├── start_llama_cpp.sh   ← launcher (Git Bash)
│   ├── start_llama_cpp.bat  ← launcher (Windows CMD)
│   ├── smoke_test.py        ← verify server
│   ├── probe_hardware.py    ← detect GPU/CPU/RAM
│   ├── qa_modified_model.py ← QA + determinism gate for a preset/file
│   ├── test_longctx_needle.py ← needle at 20/55/90% depth
│   └── test_*.py            ← 31 standalone tests (no pytest; see AGENTS.md)
├── benchmarks/
│   ├── bench.sh             ← TTFT/TPOT benchmark
│   └── systematic_bench.py  ← automated config testing
├── Screenshot/
│   └── enginebay-launcher.png ← GUI screenshot
├── llama.cpp/versions/      ← downloaded upstream llama.cpp releases
├── beellama.cpp/            ← BeeLlama source checkout (reference)
│   └── versions/            ← downloaded BeeLlama releases
├── ik_llama.cpp/            ← ik_llama source + build output (git-ignored; manual-build)
│   └── versions/            ← built llama-server.exe + DLLs
├── seppia/                  ← seppia engine (GGUF-native, long context)
│   └── versions/            ← seppia.exe + runtime DLLs
└── pyproject.toml
```

## Client integration (Hermes + DeepSeek Harness)

The launcher auto-registers the running server as a local provider in **both**
clients, and port changes in the GUI auto-sync to both configs:

| Client | Config | Provider | Sync mechanism |
|---|---|---|---|
| **Hermes** CLI | `~/.hermes/config.yaml` | `local-llama` | `_on_port_changed` → regex update of `base_url` |
| **DeepSeek Harness** GUI | `~/.dsh/profiles/<profile>/cordis.patch.yml` (DSH NEXT; older layouts: `~/.dsh/settings.yaml`) | `local_llama` (under `llm-pi-ai.providers`) | `_on_port_changed` → `_dsh_upsert_local_llama()` block-scoped update of `baseURL` |

The provider is created on first launch if missing; only the `local_llama` block is ever
touched. The DSH file is discovered at runtime (`settings.yaml` first, then
`profiles/desktop/cordis.patch.yml`, then any `profiles/*/cordis.patch.yml`), so the sync works
on both the current DSH NEXT profile layout and older installs. See
[AGENTS.md](AGENTS.md#client-config-sync-hermes--deepseek-harness).

# EngineBay Technical Documentation

Welcome to the technical documentation for **EngineBay**, a tailored, Windows-optimized `llama.cpp` inference environment equipped with a PyQt6 Graphical User Interface (GUI). This project is specifically engineered to run large models (like Qwen3.8-27B in IQ4_XS / IQ4_KT/KS) natively on consumer-grade hardware (such as the RTX 4070 Ti SUPER with 16GB VRAM) while providing a seamless OpenAI-compatible API for CLI clients like Hermes and GUI clients like DeepSeek Harness.

---

## 1. Real Capabilities of the Program

The application acts as a comprehensive wrapper and manager for local LLM inference, delivering the following core features:

* **PyQt6 GUI Launcher:** A rich graphical interface for managing model selection, network parameters (host/port), and inference flags.
* **Llama.cpp Version Manager:** Automatically fetches release data from the GitHub API, allowing users to download, install, and hot-swap between different `llama-server` binary versions without leaving the UI.
* **Auto-Discovery Engine:** Intelligently locates essential dependencies without manual configuration:
  * Automatically finds existing `llama-server` binaries (via environment variables like `LLAMA_SERVER_PATH`, system `PATH`, or within LM Studio's cache).
  * Auto-discovers the Hermes CLI configuration directory (`~/.hermes/config.yaml`).
* **Hermes + DeepSeek Harness Integration:** Automatically registers and updates the server as a local provider in `~/.hermes/config.yaml` (`local-llama`) and in the DSH profile (`local_llama` under `llm-pi-ai.providers`; DSH NEXT keeps it in `~/.dsh/profiles/*/cordis.patch.yml`; older layouts use `~/.dsh/settings.yaml`), keeping API ports synchronized. The provider is created on first launch if missing.
* **Console-Free Execution:** Utilizes VBScript (`Launcher.vbs`) to start the server and GUI silently in the background, preventing terminal clutter.
* **Health & Status Monitoring:** Built-in polling to verify if the inference server is responding and healthy.

---

## 2. Algorithm of Operation and Architecture

### System Architecture
The repository relies on a loosely coupled architecture separating the graphical management layer from the underlying execution engine:

1. **Presentation layer (`launcher.py`)** — PyQt6: window, dialogs, engine registry, presets, VRAM
   guard, downloader and client sync.
2. **Pure logic (`scripts/engine_core.py`)** — no Qt: params parsing, context/KV planning, the
   VRAM-record key, the server-pool registry, the HF cache scan, host policy and the warmup
   payload. `launcher.py` re-exports every name, so the GUI and the tests share one API.

State is preserved across sessions using lightweight JSON storage:
   * `launcher_config.json`: Saves the last-used state (model path, binary path, ports).
   * `launcher_presets.json`: Stores user-defined parameter profiles (e.g., specific ports for specific models).
   * `vram_records.json`: measured per-engine/model/context VRAM footprints, written by a launch.
   * `launcher_pool.json`: which launcher-started servers are running (F5 eviction).
3. **Execution engine (`llama-server.exe` / `seppia.exe`):**
   The underlying C++ inference backend. When launched via the GUI, a subprocess is created. The GUI intercepts process state and exposes an OpenAI-compatible REST API (typically on port 8080 or 8888).
4. **Integration layer:**
   When settings change in the GUI, the application parses and mutates the YAML configuration of external agents (like Hermes) to ensure local endpoints are perfectly aligned with the running server.

### Hardware & Model Optimization (Qwen3.8-27B — reference config)
The server is configured around the capabilities of **Qwen3.8-27B** (qwen35
architecture, GGUF). All three llama.cpp-family engines can run it (seppia implements only the
`qwen4exp` and `inkling2_loop` architectures and refuses `qwen35` with a clear message), but only **ik_llama.cpp**
reads the IQ4_KT/KS trellis quants used in the MTP variant:
* **Measured decode (pure mode, 96K context, ik_llama):** **35.9 t/s** —
  prompt eval 691 t/s (313 tokens). Fits entirely in 16 GB VRAM (CUDA0 buffer
  ~12781 MiB constant, KV separate).
* **MTP speculative decoding:** Up to 47.3 t/s at 48K context, but MTP head
  (~216 MiB) + MTP KV (~72 MiB) overflows VRAM past 48K — **for ≥64K use pure.**
* **Prompt cache (RAM):** Built-in via `--cache-ram 8192` (default on). Measured:
  ~20K-token prefix — warmup 26.5 s, **repeats 0.86 s** (f_keep 1.00, 30965 cached
  tokens). This is a ~30× speedup on repeated agent requests (e.g. Hermes
  system prompt reused across turns).
* **KV cache:** `--cache-type-k q4_0 --cache-type-v q4_0` (q2_0 crashes on this
  model — 0xC0000409). KV at 64K = 1224 MiB, 96K = 1836 MiB.
* **`-np 1` is mandatory** — auto-parallel creates 4 slots × 96K KV, which
  overflows VRAM and drops speed to ~3.8 t/s.
* **`--reasoning auto`** (not `off`) — qwen35 arch breaks with `--reasoning off`
  on tools requests. `--jinja` is also required for tool use.
* **FFN offload to CPU is counterproductive** — even 4 layers dropped decode
  to 10.1 t/s (i7-5820K bottleneck). All layers on GPU is fastest.

### Qwen4-35B-A3B (qwen4exp MoE — two engines, measured 2026-12-14)

The 36.1 GB `Qwen4-35B-A3B-Q4_K_M.gguf` (lmstudio-community) runs **in place** on both engines —
a standard GGUF, no conversion, no derived copies (Rule 0):

* **seppia** (v0.6.4, `--drafter none`): **70.6 t/s at 128K**, **68.1 t/s at 256K**, 2286-2364 t/s
  prefill, ~1.0 GB free at 256K. It reads any GGUF but implements only `qwen4exp` and
  `inkling2_loop`; the launcher refuses another architecture with a clear message instead of a
  load-time crash.
* **llama.cpp b13171**: **53.4 t/s at 128K** with the measured expert edge `--n-cpu-moe 18`
  (median of 6x512 at temp 0). The edge is one layer wide: 17 spills to 18.0 t/s with 63 MB free,
  while 18/19/20/21/22 give 53.4/51.4/49.1/47.9/45.8. The 13.4 GB PLE table stays on the host via
  `-ot per_layer_token_embd=CPU`; the preset also carries `--moe-cache-mib 1500`.
* Gates (both engines): needle 3/3 at 37.7K/103.5K/169.4K, QA 26/26, deterministic at temp 0, no
  loops. `--drafter none` is deliberate: the in-file MTP head and the 2 GB sidecar both measure
  74.4 t/s — inside our ±8% noise — while the sidecar costs ~0.3 GB of headroom.

128K is the llama.cpp preset default (the model's native 1M context does not fit 16 GB). Presets:
`Qwen4-35B-A3B (MoE)`, `(MoE non-thinking)` on llama.cpp, and `(seppia 256K)`,
`(seppia 256K non-thinking)` on seppia. Thinking is a **per-request** choice on seppia
(`chat_template_kwargs {"reasoning_effort": "off"}` or `enable_thinking: false`); llama.cpp needs
`--reasoning off` at launch, which is why it ships a separate non-thinking preset.

### Model downloads (Hugging Face)

| Model | Variant | Engines | Notes |
|---|---|---|---|
| [cHunter789/Qwen3.8-27B-i1-IQ4_KS_KT-GGUF](https://huggingface.co/cHunter789/Qwen3.8-27B-i1-IQ4_KS_KT-GGUF) | IQ4_KT/KS (MTP) | **ik_llama.cpp only** | Trellis quants (ggml 144/145) — our primary `Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS-MTP.gguf` |
| [jpetrina/Qwen3.8-27B-IQ4_XS-pure-GGUF](https://huggingface.co/jpetrina/Qwen3.8-27B-IQ4_XS-pure-GGUF) | IQ4_XS (pure, ~13.5 GB) | All engines | Best choice for upstream llama.cpp / BeeLlama |
| [jpetrina/Qwen3.8-27B-MTP-IQ4_XS-pure-GGUF](https://huggingface.co/jpetrina/Qwen3.8-27B-MTP-IQ4_XS-pure-GGUF) | IQ4_XS (MTP) | All engines (MTP-capable) | MTP spec decoding variant — fits ≤48K on 16 GB |
| [jrell/Qwen3.8-27B-i1-IQ4_XS-GGUF-Smaller](https://huggingface.co/jrell/Qwen3.8-27B-i1-IQ4_XS-GGUF-Smaller) | IQ4_XS (Smaller, 12.6 GB) | All engines | Slimmest option — more KV headroom |
| Qwen3.6-35B-A3B (Q6_K, 26.6 GB) | MoE 35B-A3B | beellama.cpp | Expert offload `--n-cpu-moe 21` → 29.6 t/s @ 96K on 16 GB (preset "Qwen3.6-35B-A3B (Bee MoE)"); with the upstream expert cache `--moe-cache-mib 11500` → 40.8 t/s warm (preset "Qwen3.6-35B-A3B (MoE cache)", upstream ≥ b11541) |
| Gemma-4-26B-A4B (Q4_K_M/Q6_K_L) | MoE 26B-A4B | beellama.cpp | Expert offload `--n-cpu-moe 6` → 47.5 t/s @ 96K on 16 GB (preset "Gemma-4-26B-A4B (Bee MoE)"); with the upstream expert cache `--moe-cache-mib 10500` → 72.2 t/s warm (preset "Gemma-4-26B-A4B (MoE cache)") — fastest decode in the fleet |
| [lmstudio-community/Qwen4-35B-A3B-GGUF](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF) | Q4_K_M (36.1 GB, `qwen4exp`) | llama.cpp b13171, **seppia** | 53.4 t/s @128K with `--n-cpu-moe 18`; **68.1 t/s @256K on seppia**. Our Qwen4 presets (`(MoE)` / `(MoE non-thinking)` / `(seppia 256K)` / `(seppia 256K non-thinking)`) |

The sharp chat template (used by the MTP preset via
`--chat-template-file configs/qwen3.8_sharp_chat_template.jinja`) comes from
[peculiar-ragdoll/Qwen-Sharp-Chat-Templates](https://huggingface.co/peculiar-ragdoll/Qwen-Sharp-Chat-Templates).

---

## 3. Installation and Configuration

### Prerequisites
* **OS:** Windows 10/11
* **Hardware:** Modern GPU with at least 16GB VRAM (e.g., RTX 4070 Ti SUPER)
* **Software:** Python 3.x

### Setup Process
1. Clone the repository to your local machine.
2. Install the necessary Python dependencies — either double-click `setup-deps.bat`
   or run manually:
   ```bash
   pip install -r requirements.txt
   ```
   (Packages: `PyQt6`, `openai`, `httpx` — see `requirements.txt`.)
3. *(Optional but Recommended)* Ensure `llama-server.exe` is either in your system PATH, or download it directly through the Launcher's built-in Version Manager. The **ik_llama.cpp** engine has no prebuilt binaries — use `build-ikllama.bat` to build it (the release archive ships it pre-built).

### First Launch (quick start)

1. **Unzip** the release archive anywhere (or clone the repo). The main archive
   is code, presets, and scripts; upstream/BeeLlama engine binaries download on
   demand from the GUI. IQ4_KT/KS trellis-quant users additionally need the
   source-built ik_llama engine — download it **once** from
   [ik_llama-v3.0.0-win64.zip](https://github.com/Sucotasch/enginebay/releases/download/v3.0.0/ik_llama-v3.0.0-win64.zip)
   (608 MB) and unzip into `ik_llama.cpp/versions/`. The binary is stable and
   carried across EngineBay releases (not repackaged every time); a new asset
   appears only when ik_llama itself is rebuilt.
2. **Install deps:** double-click `setup-deps.bat` (installs `PyQt6`, `openai`, `httpx`).
3. **Launch the GUI:** double-click `Launcher.vbs` (no terminal window) or run `python launcher.py`.
4. **Select your model:** pick the GGUF in the *Model* field (e.g. from the HF links above), or open **Library** and pick from your collection (first open asks for your models root; fit dots show what fits in VRAM, ⚫ marks MoE models runnable via expert offload).
5. **Pick the engine:** set the *Engine* dropdown to `ik_llama.cpp` (for IQ4_KT/KS), `llama.cpp`, `BeeLlama.cpp`, or **`seppia`** (Qwen4 long context / PLE-on-host) — use **Check Updates → Use** to activate a binary.
6. **Load a preset:** choose `Qwen3.8-27B (ik_llama pure)` from the presets list (96K, q4_0 KV, `--reasoning auto`), or a `(Bee MoE)` preset for Qwen3.6-35B-A3B / Gemma-4-26B-A4B (expert offload, see the VRAM-edge law above). For maximum decode speed on chat/agentic workloads use the `(MoE cache)` presets instead — they need the **llama.cpp (upstream)** engine ≥ b11541 (Check Updates → download b11541 or newer → Use).
7. *(Optional)* Tune before starting: **Context...** shows need/free/verdict per context,
   **Fit...** sizes the expert split from the GGUF layout, **Fields...** edits 18 modeled flags
   without touching the rest of the string, and the **Warm agent prefix** row parks your system
   prompt in the engine's RAM cache after the server is Online.
8. **Start:** click **Start Server** and wait for the model to load into VRAM.

From the console instead: `set MODEL_GGUF=<path>` then `start-llama.bat`
(or `start-beellama.bat` for the KVarN preset).

### Critical Server Tuning & Constraints
To achieve optimal performance (**~35.9 tokens/sec decoding at 96K on ik_llama**,
see the Hardware section above), you **must** adhere to the following configuration constraints:

* **Optimal Context Limit (`-c 98304`):** 96K is the absolute optimal context. Pushing the context to 128K will degrade decoding speeds (measured 32.1 t/s vs 35.9 t/s).
* **KV Cache Quantization (`--cache-type-k q4_0 --cache-type-v q4_0`):** Both Key and Value caches **must** be quantized to `q4_0`. Higher precision (like `q8_0`) at large contexts exhausts VRAM; `q2_0` crashes this model (0xC0000409).
* **CPU MoE Flag:** Do not use `--n-cpu-moe`. Qwen3.8-27B is a dense model; this flag will have no effect.
* **Reasoning mode:** On qwen35 (Qwen3.8-27B) use `--reasoning auto` + `--jinja` — `--reasoning off` breaks tools requests on this architecture. (Upstream Qwen3.6-27B still uses `--reasoning off`.)

### Alternative Engines (BeeLlama.cpp)

The launcher can manage multiple llama-server engines. Besides upstream `llama.cpp`, it supports **BeeLlama.cpp** — a performance-focused fork that adds:

- **KVarN KV-cache quantization** — variance-normalized cache types `kvarn2`–`kvarn8` (e.g. `--cache-type-k kvarn5 --cache-type-v kvarn4`)
- **KV cache precision tail** — keep recent tokens exact in F16/BF16 (`--kv-tail-tokens 1024`)
- **Additional low-bit caches** — `q2_0`–`q6_1`
- **Adaptive DFlash draft control** and **reasoning-loop protection**

To use it:

1. Open `Launcher.bat`
2. Set the **Engine** dropdown to `BeeLlama.cpp (fork)`
3. **Check Updates** → download a Windows CUDA build (e.g. `v0.4.3-cuda-13.3`)
4. Click **Use** to activate the binary
5. Load the `Qwen3.8-27B (Bee KVarN pure)` preset — it swaps the KV cache to KVarN + 1024-token tail

Each engine keeps its own versions directory (`llama.cpp/versions/` vs `beellama.cpp/versions/`), so you can switch back and forth freely. See [AGENTS.md](AGENTS.md#alternative-engines) for how to register additional engines.

### ik_llama.cpp (fork — trellis quants, manual build)

**ik_llama.cpp** is the **only engine that can read the IQ4_KT/IQ4_KS trellis
quants** (ggml types 144/145, e.g. `Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS-MTP.gguf`).
Neither beellama (stops at type 49) nor vllm.cpp (decodes only up to IQ4_XS) can
open these files.

- **No prebuilt Windows binaries** (tag `t0002`, 0 assets) — build from source via
  `build-ikllama.bat` (CMake + CUDA, arch 89). See [dev_guide.md](dev_guide.md#5-сборка-ik_llama.cpp-из-исходников) for build details.
- Adds speculative MTP chains: `--spec-type ngram-mod:... --spec-type mtp:...`
  (two-stage), but on 16GB VRAM MTP only fits up to 48K context — **for ≥64K use
  the pure preset** (measured 35.9 t/s @ 96K).
- Does **not** support `--kv-unified`, `kvarn*`, `--kv-tail-tokens`, or
  `draft-mtp` (beellama flags). The launcher detects these and warns.

### seppia (GGUF-native — long context, PLE on host)

**seppia** is the fourth engine: a Windows `sm_89` build (`seppia/versions/v0.6.4/bin/seppia.exe`,
repo `sfumato-ai/seppia`) that runs a standard GGUF in place and exposes an OpenAI-compatible HTTP
API. It is managed like the other engines (Check Updates → Use), with its own versions directory
and DLL diagnostics.

* **argv shape:** `seppia.exe serve <model> --port N` (no `-m`), and the context flag is `--ctx`
  rather than `-c`; the launcher's argv builder and the context picker know both spellings.
* **Architectures:** `qwen4exp` and `inkling2_loop` only. It reads any GGUF but exits with
  "unsupported architecture" for e.g. `qwen35`; the launcher checks `supported_arch` before the
  launch and refuses with an actionable message.
* **Quality-neutral 2-bit KV:** the preset uses `--quant kv=seal2`; gates measured needle 3/3 and
  QA 26/26, so the KV compression is not a quality tax on this model. `--embed-host on` keeps the
  PLE table on the host (it would not fit beside the experts on 16 GB).
* **No speculative draft by default:** `--drafter none`. The MTP head in a `*-MTP` file and the
  2 GB `mtp-*` sidecar both measure 74.4 t/s at 128K — within our ±8% noise — so the sidecar is
  only worth it when its headroom does not flip the config into spill.
* **Sampling/thinking:** the preset and the engine defaults carry Qwen4's own generation_config
  (temp 1.0, top_p 0.95, top_k 20, min_p 0), because seppia applies server-side defaults when a
  request omits them. Thinking is per request via template kwargs; the server needs no launch flag.

### Engine-safe presets

Presets store **params/host/port only — never model paths** (the model is picked
in the GUI). Because each engine uses different flag names for the same concept
(KV cache, speculative decoding, reasoning), the launcher:

1. Resets params to the engine's defaults whenever you switch engines;
2. Detects stale/foreign flags on config load and resets to safe defaults;
3. **Warns with a dialog when you load a preset whose flags the current engine
   cannot parse** (offers "Load engine defaults" or "Apply preset anyway").

---

## 4. Usage Examples

### 1. Launching the GUI (Recommended)
To open the graphical interface without spawning an annoying terminal window, double-click:
```text
Launcher.vbs
```
*Alternatively, you can run `Launcher.bat` or execute `python launcher.py` from your terminal.*

### 2. One-Click Launch (Server + Client)
If you want to immediately boot the inference server, wait for the model to load into VRAM, and simultaneously start the Hermes CLI client attached to it, run:
```bat
launch-hermes-llama.bat
```

### 3. CLI: The Optimal Launch Command
If you are bypassing the GUI and scripting your own environment, use this
optimized launch string for **Qwen3.8-27B on ik_llama.cpp** (96K pure,
measured **35.9 t/s**). Note the flags differ from upstream llama.cpp —
`--reasoning auto`, no `--kv-unified`, MTP omitted at ≥64K context:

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

For **Qwen3.8-27B IQ4_XS** (readable by any engine, incl. upstream llama.cpp):
`-m ".../qwen3.8-27b-IQ4_XS-pure.gguf"` with the same params, but upstream
llama.cpp accepts `--reasoning off` and `--kv-unified`.

### 4. Running the Smoke Test
To verify that your server is running, healthy, and successfully exposing the OpenAI-compatible API, execute the built-in Python diagnostic tool:

```bash
# Ensure your virtual environment is active if applicable
python scripts/smoke_test.py
```
*Output Expectation:* The script will connect to `http://127.0.0.1:8080/v1` and list the available loaded models, confirming API health.

### 5. Context, fit and field dialogs (GUI)

All three work on the params string and keep every flag they do not model byte-identical:

* **Context...** — one row per candidate context (64K/96K/128K/192K/256K) with need MB, free MB,
  verdict and the number's source (`measured` from a real launch, `estimate` from the nearest
  measurement plus a KV slope, or `unknown`). *Use selected context* rewrites only `-c`/`--ctx`.
* **Fit...** — reads the GGUF's own tensor table, backs KV out of a measured launch when one exists
  (otherwise uses the engine log line or the GGUF shape), applies the VRAM-edge law, and rewrites
  `--n-cpu-moe`/`-b`/`-ub`. It refuses with the reason when no KV evidence exists, and labels an
  unmeasured layer count as UNMEASURED — run `scripts/autotune.py` to find the true edge.
* **Fields...** — the 18 modeled fields (`ctx`, `ncmoe`, `ngl`, `np`, `batch`, `ubatch`, threads,
  KV types, flash, reasoning, samplers); Apply changes only edited values.
* **Warm agent prefix** — paste the agent's system+tools text; after the next launch reaches
  Online, one request parks the prefix (measured 1.6 s for 261 tokens) and later requests report
  `cached_tokens`. Leave it empty to disable.

### 6. One health report without launching a model

```bash
python scripts/doctor.py
```

Checks config, every engine's installed versions and DLL health, live VRAM (including shared and
committed memory — a rising shared number means spill), both client configs against the
launcher's current host:port, preset descriptions, and free disk. Exit code is 1 only on FAIL.

### 7. Probing Hardware Capabilities
To double-check how much VRAM/RAM your system currently has available before loading massive 96K contexts, use the hardware probe script:
```bash
python scripts/probe_hardware.py
```

# BACKLOG — what we build next, and what we take from the research

Rule 0 (AGENTS.md): an engine runs a standard GGUF in place. Everything below respects it.

Sources: `IDEAS.md` (A–G), `REVIEW.md` §14–§19. "Steal" = reimplement the idea in our launcher,
not the code (their licences differ: Unsloth AGPL, Quartermaster MIT, giga-strata unknown).

> Status note (2026-12-21): **DONE below means code/CLI/tests exist, not that the feature is fully integrated into a polished user workflow.** See `REVIEW.md` §37 for a feature-by-feature audit of what is GUI-visible, partial or still only CLI/candidate (doctor UI only became working in §37; F7 autotuner is CLI-only; L1/L2/L3 etc. remain candidates).

## 1. Engine integration (real targets)

| # | Engine | Why it passes Rule 0 | What it brings | Steps |
|---|---|---|---|---|
| E1 | **seppia** — **DONE 2026-12-13** (v0.6.4, official Windows build) | reads GGUF directly (`serve <file.gguf> --quant kv=seal2 --embed-host --ctx N`) | GGUF-native, `--embed-host` = PLE in RAM at 0 GiB VRAM (our trick, built in), `--vram-budget` for 12/16 GiB, SealKV, 1M ctx, OpenAI + Anthropic endpoints, `warmup`/`doctor` | 1) take the Windows build (upstream 530 MB, or the fork's 606 MB with MSVC/CUDA-13.5 fixes); 2) `ENGINES` entry + `default_params`; 3) smoke test on OUR Q4 file at 64K (no conversion, by design); 4) measure decode/prefill vs llama.cpp; 5) preset with `--vram-budget 16gb` |
| E2 | **DONE 2026-12-14 (measured, not integrated, reasons in REVIEW §21)** - atomic-engine — **MEASURED 2026-12-14, not integrated** | drop-in `llama-server` binary (no conversion) | same CLI as our engines, drop-in for the existing presets | 1) confirm the Windows archive layout; 2) `ENGINES` entry with `classify()` like beellama; 3) run one of our existing MoE presets unchanged; 4) compare against the current engine on the same file |

Test order: E1 smoke first (it is the one with a real capability gap — 16 GiB budget), E2 is
cheap because it needs no new argv shape.

## 2. Launcher features worth stealing (from today's five launchers)

| # | Feature | From | Why it matters here | Effort |
|---|---|---|---|---|
| F1 | **DONE 2026-12-14** - launcher parks the agent prefix once per launch at Online; `cache_prompt: true`, one token, off when the prefix is empty; `scripts/test_warmup.py`. | **Prefix warmup / parking**: send the agent's system+tools prompt once at start, park it in the prompt cache (and on disk when the engine allows) | seppia `warmup` | 0.97 s → 0.40 s TTFT on every new conversation; we already pay `--cache-ram` 8 GB, this fills it | S |
| F2 | **DONE 2026-12-14** - `scripts/doctor.py` (config, engines+DLL, VRAM, clients, presets, disk, optional releases; exit 1 only on FAIL) + `scripts/test_doctor.py`; it caught the dead DSH sync path. | **`doctor`**: one command that reports GPU, sidecars (mmproj/mtp/dflash), KV cache path, model files, engine version, live VRAM | seppia `doctor` | replaces three ad-hoc preflights we keep repeating | S |
| F3 | **DONE 2026-12-14** - `Context...` picker: measured rows from `vram_records`, estimates only from a real anchor + KV slope (fit / log line / GGUF upper bound), verdicts at 600/200 MB. Fixed two bugs on the way: `--ctx` was not parsed into the record key, and seppia's load marker never recorded a footprint. `scripts/test_context_picker.py`. | **Context picker with a memory estimate per option**, remembered per model | official ggml-org/Llama-Windows | cheapest real version of the fit planner; stops the "96K looked fine" class of mistakes | S-M |
| F4 | **DONE 2026-12-14** - `Fit...` planner: exact tensor layout (`gguf_layout`), KV backed out of measured launches (2353 MB at 128K vs 5576 from the hybrid shape), ncmoe by the 600 MB edge law, measured batch table by arch; proposals that differ from a measured config are labelled UNMEASURED. `scripts/test_fit_plan.py`. | **Fit planner**: from the GGUF header price dense + experts + KV (per architecture: SWA / recurrent / GQA / intervals) + compute buffer + vision tower, and suggest `--n-cpu-moe` from the model's own expert byte fraction; re-plan live when ctx or split changes | giga-strata, Quartermaster | turns the 600 MB headroom law into UI instead of a paragraph in AGENTS.md | M |
| F5 | **DONE 2026-12-14** - shared `launcher_pool.json` registry + LRU eviction with a 1 GiB margin, oldest first, image-verified termination, and a bounded wait for WDDM to release VRAM. Eviction only: multi-model serving stays with the engines' own router. `scripts/test_pool_lru.py`. | **Memory-bounded multi-model serving**: keep models loaded while they fit, 1 GiB safety margin, LRU eviction, admission and shed ceilings kept different | Llama-Windows, Quartermaster (lesson already in AGENTS.md) | our launcher is one-model-at-a-time with ports; this is the scheduler we sketched | M-L |
| F6 | **DONE 2026-12-14** - 18 modelled fields (ctx, ncmoe, ngl, np, b/ub, t/tb, KV types, flash, reasoning, sampling); `parse_params`/`apply_fields` rewrite only the changed value, keep everything else byte-identical (quotes, Windows paths, unknown flags, `=` form, engine spellings); `Fields...` dialog. `scripts/test_f6_params.py`. | **Editable argv, two-way**: every computed value is a field, the command line syncs both ways, flags we do not model are preserved verbatim | Quartermaster | we keep presets as opaque strings today; this makes them inspectable | M |
| F7 | **DONE 2026-12-14** - `scripts/autotune.py`: TPE-lite over discrete knobs, median of >=3 samples, loop sanity, VRAM-release wait between trials, QA+determinism gate on the winner (PPL unavailable over the API - stated). Live-validated. `scripts/test_autotune.py`. | **Auto-tuner with a quality gate**: Bayesian (Optuna TPE) search over threads/batch/ubatch/fit/KV/draft, trials that change the cache validated by `llama-perplexity` against a baseline | llama-launcher | replaces our manual `--n-cpu-moe` ladders; also try upstream `scripts/moe-cache-tune.py` first | M |
| F8 | **DONE 2026-12-14 (revised)** - D3DKMT rejected with reasons (PDH has no Dedicated Limit here; D3DKMT_QUERYSTATISTICS is a version-dependent union that crashes on a wrong offset; DXGI 1.4 COM is the documented budget route). Added `shared_mb`/`committed_mb` to the snapshot + doctor spill warning; `scripts/test_vram_snapshot.py`. | **Live VRAM from D3DKMT + PDH** (NVIDIA/AMD/Intel) | Quartermaster | `engine_diag.vram` covers NVIDIA via PDH+DXGI; D3DKMT adds AMD | S |
| F9 | **DONE 2026-12-14 (as a guardrail, not a key feature)** - loopback never needs a key (same-machine agents/clients; a key would add only a 401 failure mode); an exposed bind without `api_key` is refused, with a key `--api-key` is passed and clients are told, not silently rewritten. doctor: OK/FAIL/WARN. `scripts/test_host_policy.py`. | **Router key even on localhost**, dashboard bound to 127.0.0.1 | LlamaForge | our router/HTTP server is reachable from any page in a browser | S |
| F10 | **DONE 2026-12-14** - `scr_hf_cache()` in launcher: HF hub snapshots listed in place (never copied/converted, `blobs/` skipped), `[HF] org/repo/file` rows in the library with an Include checkbox (`library_include_hf`), dedupe against the model root, doctor `hf.cache`. `scripts/test_hf_cache.py`. | **HF cache as a model source**: list models already in `~/.cache/huggingface` next to our own library | Llama-Windows | users already have GGUFs downloaded by other tools | S |

Priorities: **F1, F2** now (small, daily value); **F3, F4** next (the planner is the biggest
quality-of-life win); **E1, E2** in parallel with F3/F4; the rest after.

## 3. Ideas explicitly parked

- **SealKV / `--kv-grow`** (seppia internals): kernel-level, not portable to llama.cpp.
- **Cascade of drafters** (`DFlash2`, `DSpark`, `LiLiCorr`): worth a measurement pass on our
  files with upstream `--spec-type` (cheap, no integration), but not a feature.
- **Unsloth Studio's engine matrix**: reference only (AGPL, full stack).
- **BasinKV sparse KV**: needs a patched llama.cpp fork; our bottleneck is weights, not KV.

## 4. Cleanup state after the Strata episode

- Strata removed from the app; cache on `G:` deleted (33.9 GB); two forgotten bundles deleted.
- Project dir 15.05 → 9.44 GB. Remaining bulk is the engine binaries (7.2 GB) — all
  re-downloadable from the launcher.

## 5. E1 closed (2026-12-13)

seppia v0.6.4 is the fourth engine: `ENGINES["seppia"]` with `exe_name`, `needs_cudart: False`,
`build_argv` (`serve <model> --port N`) and `supported_arch`; preset `Qwen4-35B-A3B (seppia 256K)`;
`scripts/test_engine_argv.py` covers the argv shape, the asset classifier, the cudart exemption and
the architecture gate. Verified: 68.11 t/s at 256K, needle 3/3 at three depths, QA 26/26,
deterministic, no loops, `--drafter none` (MTP buys ~5% and costs headroom). Remaining for later:
a QA pass on a very long document (the needle covers retrieval, not summarisation), and the same
treatment for Inkling-2-Mini if we ever want it on this engine.

## 6. E2 closed by measurement (2026-12-14)

atomic-engine v0.1.66 runs a standard GGUF in place (Rule 0 OK) and its embedded MTP genuinely
drafts (101/106 accepted at 8K), but on this card it decodes **28.2 t/s at 128K and 25.8 at 256K**
against seppia's 70.56/68.11 and llama.cpp's 40.17, and its binary has **no HTTP listener**
(stdio only, token-ID input, 64 KiB protocol cap). Integrating it would cost a bridge process and
a tokenizer for a slower engine. Revisit only if an HTTP mode appears; then re-measure decode
first. Full table in `REVIEW.md` §21.

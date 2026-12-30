# Consolidated repo review — 6 repositories vs EngineBay (2026-09-10)

Scope: what to integrate, what to borrow, what to skip. Evidence-first: every claim
below was verified either in local source/binaries on this machine or via the
authenticated GitHub API. Raw material: `scripts/_research_repos/`.

Machine context: Windows, RTX 4070 Ti SUPER 16 GB, i7-5820K 6C/12T, 64 GB RAM,
models on `G:/Ai`. Current MoE winners: Qwen3.6-35B-A3B Q6_K `--n-cpu-moe 21` →
29.6 t/s tg / ~420 pp; Gemma-4-26B-A4B Q4_K_M `--n-cpu-moe 6` → 47.5 t/s tg / ~1530 pp.

## 0. The decisive local finding — the built-in router already does what llama-swap does

Verified in source AND live on this box (not from the web):

| Capability | upstream b10894 | beellama v0.4.5/v0.4.7 | ik_llama 15dddc6 |
|---|---|---|---|
| `--models-dir` (auto-discover) | yes | yes | **no** |
| `--models-preset` (INI presets) | yes | yes | **no** |
| `--models-max N` (default 4, 0 = unlimited) | yes | yes | **no** |
| `--models-autoload` / `--no-models-autoload` | yes | yes | **no** |
| `--sleep-idle-seconds` (unload an idle model) | yes | yes | **no** |
| `/models/load`, `/models/unload`, `/models/reload`, `/models/sse` | — | yes | **no** |
| LRU eviction + request queueing at `models_max` | yes | yes | no |
| preset `dedup-cache-models` (hide HF-cache duplicates) | yes | yes | no |
| preset-only `load-on-startup`, `stop-timeout` | — | yes | no |

Evidence:
- Flags confirmed by running `--help` on each local `llama-server.exe`:
  `llama.cpp/versions/b10894-cuda-13.3/`, `beellama.cpp/versions/preview-v0.4.5-cuda-13.3/`,
  `beellama.cpp/versions/preview-v0.4.7-cuda-13.3/`, `ik_llama.cpp/versions/15dddc6/`.
  ik_llama printed 484 help lines with **zero** router/idle flags.
- Router mode is compiled in on Windows: the server logs
  `the following feature(s) are enabled: router mode` and
  `starting server in router mode. models will be automatically loaded on-demand`.
  (`common/subproc.cpp` gates it on `LLAMA_SUBPROCESS`; the release build has it.)
- INI schema: `beellama.cpp/docs/preset.md` — `[*]` shared section, one section per
  model named as the router model id, option names WITHOUT leading dashes
  (`ctx-size`, `n-cpu-moe`, `cache-type-k`), CLI args override preset values,
  remote presets via `-hf user/preset-repo`, never put `hf-token` in a preset.
- LRU/eviction/queue implementation: `beellama.cpp/tools/server/server-models.cpp`
  `unload_lru()` (L956), queue-at-limit (L78-113), `ensure_model_ready()` (L1389,
  evicts an idle LRU victim to make room), `last_used` bumped on POST (L1521),
  `stop-timeout` with force-kill (L1129). Upstream master has the same core:
  `unload_lru()` at `tools/server/server-models.cpp:1107`,
  `models_max limit reached, removing LRU` at L1121, `ensure_model_ready()` at L1488,
  and `dedup-cache-models` at L756-787 (verified via the GitHub API against master).
  So LRU swapping and dedup are NOT fork-only — beellama's addition is the
  `/models/*` management API plus the two preset-only keys.
- Sleep semantics (the mechanism behind `--sleep-idle-seconds`):
  `beellama.cpp/tools/server/server-context.cpp:1114-1130` — entering the sleeping
  state calls `destroy()` (model unloaded, VRAM released) and exiting it calls
  `load_model()` again; the queue loop arms it with
  `queue_tasks.start_loop(params.sleep_idle_seconds * 1000)` (L4785) and a request
  wakes the server (`server-queue.cpp:117-127`, "requesting to stop sleeping").
  This is an idle-VRAM-release mechanism built into the server, not a wrapper feature.
- `/v1/models` shape: `{data: [{id, aliases, tags, object, owned_by, created,
  status: {value, args, preset, failed, exit_code}, source, can_remove,
  architecture}]}` (L1983-2054); router `/props` returns
  `{role: "router", max_instances, models_autoload}` (L1893-1915).

**Live proof of automatic swapping** (`scripts/_research_moe/test_router_swap.py`,
router with `--models-max 1` and an INI carrying our real MoE flags):

```
starting server in router mode. models will be automatically loaded on-demand
[11919] model loaded
unload_lru: models_max limit reached, removing LRU name=qwen-moe
unload: stopping model instance name=qwen-moe
ensure_model: model name=gemma-moe is not loaded, loading...
```

Loading `gemma-moe` when `qwen-moe` held the single slot evicted the running model
and loaded the new one — i.e. the built-in router performs llama-swap's core job
(on-demand swap with a concurrency cap) with **no Go binary and no extra process**.
Caveat observed: the router also published an unrelated
`unsloth/gemma-4-E2B-it-GGUF:Q4_K_XL` entry auto-discovered from the local HF cache
(beellama's `dedup-cache-models` preset key exists to hide such duplicates).
Caveat 2: with `--models-max 1` and a 16 GB card, only one model can be resident at
a time — which is exactly the honest fit for this GPU.

## 1. Verdict table

| # | Repo | What it really is | Verdict | Effort |
|---|---|---|---|---|
| 1 | `mostlygeek/llama-swap` | Go swap-router/proxy in front of any OpenAI/Anthropic server; 5912★, MIT | **BORROW-IDEAS** (config/UX contracts); not needed as a dependency | S–M |
| 2 | `thecodacus/local-ai-configs` | 10★ reference stack: llama-swap → llama.cpp router + `models.ini` presets | **BORROW-IDEAS** (best single reference for our target architecture) | S |
| 3 | `GenerelSchwerz/llama.cpp` (`moe-cache` branch) | llama.cpp fork adding a **budgeted CUDA expert cache**: hot experts resident in VRAM, cold in host RAM | **SUPERSEDED by upstream** (PR #29887, merged 2026-10-07) — test upstream first, fork = fallback only | **S** (was M–L) |
| 4 | `thecodacus/llama.cpp` (`perf` branch) | llama.cpp fork with its own MoE expert cache + host-register/prefetch env vars | **BORROW-IDEAS / MONITOR** — issues disabled, no releases; key env var already upstream | S to test, M to adopt |
| 5 | `Edge0-AI/Edge0` | Apple-MLX-first streaming-MoE framework + model release; Windows layer is a thin llama.cpp fork | **MONITOR** | S (ideas) |
| 6 | `Niko1221/Strata` | Standalone C++/CUDA engine for one model family (Qwen3.8-Flash-Next), 20k★ | **BORROW-IDEAS** (supervisor/API contracts) — engine itself **SKIP** | S–M |

## 2. GenerelSchwerz/llama.cpp — the MoE expert cache (highest-value finding)

**§2.0 UPDATE 2026-10-10 (web check before building — this changes the recommendation).**
The expert cache **is now in upstream llama.cpp**; the fork build is NOT needed:

- **PR #29887** *"llama: add a GPU cache for MoE experts kept in host memory"* by
  `am17an` (a ggml maintainer), **merged 2026-10-07** — an explicit **port of the
  qvac-fabric MoE cache** (`tetherto/qvac-fabric-llm.cpp`, Tether's edge-inference
  project, 133★). Mechanism: LRU cache of experts — MUL_MAT_ID ops on host experts
  run on the GPU, only cache misses get uploaded; **small batches only (≤ 32
  tokens**, i.e. the decode path — large batches keep the regular offload path);
  layers with different expert layouts get separate banks; guidance: **~10% of the
  total expert size is a good `--moe-cache-mib` value**.
- **PR #30112** *multi-GPU support*, merged 2026-10-08 (same author).
- **Nightly `b11541` (published 2026-10-10, today) contains it** — verified via the
  GitHub API against the tag: `src/llama-moe-cache.cpp` (25 546 bytes) and
  `--moe-cache-mib` in `common/arg.cpp`. Windows CUDA asset naming is unchanged
  (`llama-b11541-bin-win-cuda-13.4-x64.zip` + `cudart-…`) and our launcher's
  classifier (`_classify_llama_asset` / `_extract_cuda_version`) parses it fine —
  Check Updates → download is the whole integration cost.
- **Upstream's own benchmark** (PR #29887, Qwen3.8-Flash-Next Q4_0, 93.7 GiB model
  with 65.4 GiB of experts, EPYC 7742, SPEED-Bench, no MTP):

  | GPU | config | experts in VRAM | tg t/s | speed-up | hit rate |
  |---|---|---|---:|---:|---:|
  | RTX 4090 | master `--fit` | 16.5 + 0.0 GB | 25.0 | 1.00× | — |
  | RTX 4090 | `--fit --moe-cache-mib 6544` | 10.4 + 6.4 GB | 39.4 | **1.57×** | 72% |
  | RTX 4090 | `-cmoe --moe-cache-mib 11000` | 0 + 10.7 GB | 40.7 | **1.62×** | 77% |
  | RTX 5090 | `-cmoe --moe-cache-mib 19000` | 0 + 18.6 GB | 67.8 | **2.20×** | 89% |

- **Independent field report** (dotnetperls.com, 2026-10-08): RTX 3060,
  **gemma-4-26B q4_0: 48 → 68 tok/s (+29%) with `--moe-cache-mib 7200`**; tips that
  match our preset discipline — the cache needs free VRAM (quantize KV, we already
  run q4_0 KV) and disabling MTP helped (consistent with our MTP-on-A3B negative).
- **No regressions reported so far** — the feature is 3 days old; the issue tracker
  shows only follow-ups: per-device comma values (#30205, #30163), GPU-resident LRU
  as a future improvement (#29949), pipeline parallelism (#29963). An earlier
  attempt of the same idea existed as #24524 (closed).
- **FreeToken** (dedicated MoE serving runtime, Linux/CUDA-focused) measured at
  **parity** with the moe-cache approach on an RTX 5070 Ti 16 GB by the fork's own
  wiki (short: 150.9 vs 148.6 t/s; filled 64 K: 117.9 vs 121.4) — so there is no
  "better engine to switch to", the llama.cpp path is already at the frontier, and
  FreeToken does not serve our Windows box anyway.
- **beellama does NOT have the cache** (Anbeeld/beellama.cpp last pushed
  2026-10-07, before the merge) — so the A/B must run on the upstream engine. Our
  earlier "upstream loses to beellama on MoE by ~10%" (b10712 era) is dwarfed by
  the cache's expected +29…+77 %.

**Revised verdict:** the fork is demoted from "build it" to "reference material".
Its remaining extras (early-router, host-pinning, generic hybrid execution,
profiling) are exactly the parts with open crashes (#151, #112) and were NOT
taken upstream. Test upstream `--moe-cache-mib` first — effort **S** instead of
M–L, zero new code (the launcher already downloads nightly builds).

**What this means for our two MoE presets** (16 GB VRAM, 64 GB RAM): raise
`--n-cpu-moe` to free VRAM and hand it to the cache — e.g. Qwen3.6-35B-A3B from
`ncmoe 21` (29.6 t/s, 650 MB free) to `ncmoe 40` + `--moe-cache-mib ~9000`
(modeled on the PR's best `-cmoe + 10.7 GB cache` row), Gemma from `ncmoe 6` to
`ncmoe 30` + `--moe-cache-mib ~9500`. Decode is the target path (batches ≤ 32
tokens); prefill keeps the regular offload path.

**The original fork assessment follows for reference.**

**What it is** (README + `docs/fork-features.md` + wiki): a maintained llama.cpp fork
whose `moe-cache` branch is the **default branch**, adding an opt-in, CUDA-only
**expert cache**. Frequently routed experts of each layer stay resident in VRAM while
cold experts remain host-backed. Same server, same API. No flag = stock behaviour.

Flags: `--moe-expert-cache-size N` (slots per cached expert tensor per owning CUDA
backend), `--moe-expert-cache-mib MiB[,MiB...]` (byte budget per device),
`--moe-expert-cache-layers N[,N-M]`, `--moe-expert-cache-host-pinned-mb N`
(0 = try full pinning, then auto-register whatever groups CUDA accepts),
`--moe-early-router` (predict next layer's experts, lookahead 1), `--experimental-logs`.
Env aliases `LLAMA_ARG_MOE_EXPERT_CACHE_*`. Eviction is decaying-frequency with LRU
tie-break (`GGML_CUDA_MOE_FREQUENCY=0` forces plain LRU).

**Measured claims on hardware in our class** — RTX 5070 Ti 16 GB, one request at a
time, stock vs fork, stock peak VRAM *higher* in every pair
(`scripts/_research_repos/schwerz-wiki/Short-Prompt-MoE-Comparison-2026-09-26.md`):

| Model | stock tg | fork tg | stock peak VRAM | fork peak VRAM |
|---|---:|---:|---:|---:|
| Qwen3.6 35B Q4_K_M | 64.08 | **146.77** | 11 751 MiB | 11 443 MiB |
| Qwen3.6 28B REAP Q4_K_M | 64.68 | **152.95** | 9 923 | 9 687 |
| Gemma 4 Q4_0 | 56.09 | **151.24** | 9 303 | 9 081 |
| Nemotron 3.5 Lightning | 55.74 | **108.60** | 14 147 | 13 469 |

Geometry: `-c 4096 -b 2048 -ub 512 -np 1 -n 1024 --load-mode none -fa on -ctk f16
-ctv f16 -kvo --fit off --jinja --reasoning off -ngl all --cache-ram 0`, fork with
`--moe-expert-cache-size SLOTS --moe-early-router --ple-prefetch --backend-sampling
--decode-overlap --decode-boundary-overlap --phase-aware-workspace`, plus inherited
`--n-cpu-moe 20` for Qwen 35B / Gemma. Long-prompt run: prefill **442 t/s** at 64 K.
The fork's own showcase table also lists Qwen3.6 35B 42.8 → 111.6 tok/s and Gemma 4
34.2 → 102.2 (RTX 5070 Ti 16 GB, ~62 GiB RAM), explicitly labelled *historical
results, not measurements of the current head*.

**Windows reality (matters most for us):** the fork ships a dedicated wiki page
*Windows WDDM setup* — WDDM refuses to pin a whole expert source, so the guidance is
`--moe-expert-cache-host-pinned-mb 0` = automatic partial pinning (full pinning
attempted, then each complete group CUDA accepts is retained, the rest is staged),
`--load-mode none` as the baseline, and *"Leave ~900 MB of VRAM free beyond the pack"*.
The page is honest that its 24 GB partial-pin benchmarks ran on Linux and do **not**
verify native-Windows speed. `--ple-prefetch` performance is likewise marked
"native Windows remains unverified".

**Risks / open problems** (from its issue tracker):
- `#90` (open): the expert slot pool was pinned to CUDA0 — irrelevant for our single
  GPU, but it shows the multi-GPU path is young; even after the fix a reporter measured
  a 2× regression vs the earlier commit.
- `#151` (open): `--moe-expert-profile` **crashes on the first request** on
  Qwen3.6-35B-A3B (our exact architecture) with
  `op not supported ffn_moe_gate-0 (MUL_MAT_ID) -> unspecified launch failure`
  (single-GPU non-Optional: their test was a merged local branch).
- `#120` (open), `#104` (closed): grouped MoE / MoE-cache failures on
  Qwen3.8-Flash-Next; `#104` was "corrupted output with MoE expert cache enabled on
  Windows 11", closed same day.
- `#112` (open): CUDA illegal memory access in `prepare_residency`.
- **No releases at all** (`releases` = 0 assets, `NONE`) — only tags
  (`moe-cache-b11814-28d73c8`, `moe-cache-b11612-167742d`, ...). The wiki expects you
  to build from source or fetch a "matched fork executable and DLL set" yourself.
- Maintainer is a recent graduate (README "Job Outreach"); repo created 2026-06-09,
  138★, 78 open issues, pushed 2026-10-10 — active but single-maintainer.

**Why it still tops the list:** the claim is exactly our problem (experts that don't
fit VRAM), measured on a 16 GB card, and it beats our current best by ~3–5× in the
single-request scenario while *reducing* peak VRAM. If it reproduces on this box, the
MoE presets get a step change. Verification path is cheap: build the branch
(~30–90 min on this CPU, same manual process as ik_llama) or obtain a matched binary,
then A/B our existing preset with `--n-cpu-moe 20` + a slot count.

**Cross-check on lineage:** GenerelSchwerz also maintains a `beellama/main` branch
combining BeeLlama's KVarN with this fork's memory controls and 16 GB guidance —
but the maintainer states explicitly (`#113`) that KVarN is **not** integrated into
the `moe-cache` expert-cache path and that this is a separate lineage. So: KVarN
(beellama) and the expert cache (moe-cache) do **not** currently combine. For MoE
models KVarN already measured as a loss on this box, so that is not a blocker.

## 3. thecodacus/llama.cpp — second expert cache, different design

`perf` is the default branch (352★, MIT, created 2026-05-06, pushed 2026-10-09).
Its README documents TWO independent fork features:

1. **MoE expert cache** (hot experts VRAM-resident, cold on CPU; output claimed
   bit-identical). Needs a one-time routing profile per model captured with
   `llama-moe-trace` (`tools/moe-trace/moe-trace.cpp` exists, 4886 bytes), then
   `--moe-cache-profile mymodel.csv --moe-cache-slots 112`. Supported architectures
   listed: `qwen35moe` (**ours**), `qwen4exp`, `deepseek2`, `laguna`.
   Measured on RTX 3060 12 GB with `-ncmoe 99`: Qwen3.6-35B-A3B Q4_K_M 42.3 → 51.3
   t/s (+21%) at 124 slots; **+66%** stacked with `--spec-type draft-mtp`; **+78%**
   with async CPU splits. Guidance: leave ~900 MB VRAM free; the pack is
   all-or-nothing (`pack allocation failed - expert cache disabled` falls back to
   baseline); ~25% expert traffic coverage is roughly break-even; wrong-workload
   profile still helps ~+28% worst case.
   Crucially it also works per model inside `--models-preset` INI sections
   (`moe-cache-profile = ...`, `moe-cache-slots = ...`) and via
   `LLAMA_ARG_MOE_CACHE_*` env vars — i.e. it composes with the built-in router.
2. **Fable's prefill optimizations** via env vars:
   `GGML_CUDA_REGISTER_HOST=1` and `GGML_SCHED_PREFETCH_EXPERTS=1`, claimed
   ~1143 → ~1880 t/s prefill (+64%) on Qwen3.6-35B-A3B with `--n-cpu-moe 26`.

**Important correction to that second claim:** `GGML_CUDA_REGISTER_HOST` is **already
in upstream ggml-org master** (`ggml/src/ggml-cuda/ggml-cuda.cu`, verified via the
GitHub API) and **already in our local beellama tree**
(`beellama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu:4712`, gated by `getenv`, paired with
`cudaHostRegister(..., cudaHostRegisterPortable | cudaHostRegisterReadOnly)`), and it
is exposed as a backend proc at `ggml-cuda.cu:5801`. So the pinning half is not
fork-exclusive — and we **live-tested it: no benefit on our preset** (ABBA, tg −4.6%,
pp −0.3%; see §8/P1). Only `GGML_SCHED_PREFETCH_EXPERTS` is absent from beellama's
source, and that half remains untested here.

**Maturity red flags:** `open_issues_count` is 9 but the issue lists came back
**completely empty** for both open and closed — issues/discussions are not an open
channel for this fork. **Zero releases** (`releases: []`), only tags. 352★ / 103
forks with a single visible maintainer. No public bug backlog means no public
validation of the cache's edge cases — the opposite of GenerelSchwerz, where the
failures are at least documented.

## 4. llama-swap — the reference implementation of what the router now does natively

Go binary, zero dependencies, one YAML config. 5912★, MIT, 100 open issues, active
(2026-10-10). Its value for us is the *feature list and contracts*, not the binary:

- OpenAI **and Anthropic** (`/v1/messages`, `/v1/messages/count_tokens`) on the same
  port, plus `/v1/responses`, embeddings, audio, images, rerank, infill.
- `ttl` (auto-unload after idle), `unloadTimeout`, `aliases`, `env`, `${PORT}`,
  `hooks` (preload at startup), `matrix` DSL for concurrency, `filters`
  (`stripParams`/`setParams`), groups for exclusivity.
- Management surface: `GET /running`, `POST /api/models/unload[/:id]`, `/ui`,
  `/logs/stream[/{model}]`, `/health`, `/metrics`, `/api/mcp`.
- Issue evidence that our design choices are right: **`#100`** "Terminating
  llama-swap doesn't always kill child process" (32 comments) — EngineBay already
  solves this permanently with the Job Object; **`#1004`** (open) requests exactly
  the memory-budget scheduler (`ram_gb` per model + eviction priority) with
  community pushback that a single number is too coarse and that naive LRU can evict
  the wrong model — i.e. our measured-record + admission-reserve approach is
  ahead of the reference implementation here; **`#1127`** asks for `swappable: false`
  to protect heavy models from accidental unloads — a good idea to steal as a preset
  flag ("protected: never auto-unload"); **`#426`** is the community debate
  "New in llama.cpp: Model Management — does llama-swap still make sense?", where
  maintainer and users agree llama-swap retains value mainly for *multi-backend*
  routing (llama.cpp + vLLM + whisper + stable-diffusion) and for exclusivity groups.
  That distinction is the key to our decision: EngineBay is single-backend, so the
  built-in router suffices.

## 5. thecodacus/local-ai-configs — the target architecture, already proven

Tiny repo (10★, MIT, created 2026-10-05, 9 files) but it is precisely the stack we
would build, and it is *documented with measurements*:

- `llama-swap/config.yaml` defines a model `llamacpp` whose `cmd` starts
  **`llama-server --models-preset /models/models.ini --models-max 1`**, with
  `ttl: 0` and `includeAliasesInList: true`, and lists every INI section name as an
  alias so `/v1/models` exposes each preset individually. Comment: *"the router itself
  idles at ~0 VRAM (its presets sleep after 600 s, see models.ini)"*.
- `llama-swap/models.ini` uses `sleep-idle-seconds = 600` in the `[*]` shared
  section — *"unload the model (free VRAM) after 10 idle minutes; the next request
  reloads it (~11 s for the 27B)"*. Other shared keys: `ngl = 99`, `fa = on`,
  `jinja = 1`, `metrics = 1`, `no-mmap = 1`, `parallel = 1`, `cache-reuse = 256`,
  `batch-size = 2048`, `ctk/ctv = q8_0`, and `spec-type = draft-mtp` +
  `spec-draft-n-max = 2`.
- Per-model sections carry the MoE placement directly:
  `[qwen36-35b-a3b-128k] n-cpu-moe = 10`, `[qwen36-35b-a3b-256k] n-cpu-moe = 13`,
  plus a note that *"Two keys may differ on upstream llama.cpp: `no-mmap` (upstream
  uses `load-mode`) and `spec-type = draft-mtp`"* — a portability warning exactly
  like the one we would need to encode.
- Measured swap times on their box: llama.cpp router → Strata ~34 s, Strata → router
  ~15 s.

This is the strongest single argument that the INI-preset router is the right
substrate for EngineBay: a third party already runs the whole fleet — including
Qwen3.6-35B-A3B MoE presets and MTP drafting — through it, on 2× 12 GB cards.

## 6. Edge0 — MONITOR (not applicable on this machine)

Summary of the delegated digest: it is a product + model release + research project,
not a library. Half the tree is a vendored copy of Apple MLX
(`macos/third_party/mlx/`, 567 of 1131 files). The Python framework is
**macOS/Apple-Silicon/MLX-only**; `backends/cuda/` is a reserved slot and the unified
framework is promised for "Q4 2026". Weights are safetensors (GGUF only as an export
path). Windows is a thin Tauri/React shell over a private llama.cpp fork with only
`windows/serve/{mem_budget,prefetch}.cc` of native code — no own GPU kernels.
The prerouter is a *trained* head bound to their checkpoints, and no training code is
in the repo, so it cannot be reused for third-party GGUFs.

The advertised memory figure is also softer than the tagline: README says 2.9 GiB peak
*active* memory, and a code-reading issue (`#106`) establishes that this is the MLX
allocator high-water mark, excluding file-backed expert pages and the MLX buffer
cache — the paper reports process RSS of 4.91/5.61/6.39 GiB against allocator peaks of
2.33/2.60/3.22 GiB. Observed throughput on real user machines: 0.7-0.8 tok/s on an
M1 8 GB (`#17`, "~30x below documented"), 7-13 s TTFT on an M1 Pro 16 GB (`#110`),
~5 tok/s from an external USB SSD (`#16`). On our box the whole 26.6 GB Q6_K MoE
already fits in 64 GB of RAM, so SSD streaming buys nothing and costs latency.

One genuinely portable idea: their patches add **byte-budget flags** (`--pool-mb`,
`--mem-budget-mb`, `edge0_apply_mem_budget`) instead of a layer count — conceptually
closer to our measured "VRAM-edge law" (pick bytes, not layers) and implementable in
`_vram_guard`/`vram_records.json` without any Edge0 code. Verdict: **MONITOR**, S for
the idea, L for any real integration (blocked on their roadmap, not on us).

## 7. Strata — REWORKED to run in our layout (2026-11-22); blocked only on model format

**Status:** not rejected. The engine is installed, recognised and its setup runs to the last
step in our environment, after a set of targeted patches. The one remaining blocker is a
format rule inside their setup, not a placement or platform problem.

### Why the engine cannot be "installed as-is" here

Strata is a desktop application that owns its installation: it defaults to
`%LOCALAPPDATA%\Strata`, verifies its own files against an owner-only DACL, and runs every
helper through `subprocess` **pipes**. In this environment three of those assumptions fail:
the sandbox forbids `CreatePipe`, cannot modify DACLs at all (`icacls` on our own file:
"Access denied"), and confines child writes to the workspace.

### The patches (all scripted, idempotent, reversible)

1. **`shim/sitecustomize.py`** — `subprocess.PIPE`/`capture_output` become temporary files,
   keeping the API (`run` → CompletedProcess, `Popen` → `communicate`/`.stdout`/`poll`/`kill`).
   Without this, GPU detection reports **"no NVIDIA GPU found (nvidia-smi did not answer)"**
   on a working RTX 4070 Ti SUPER, because their detector captures `nvidia-smi` through a pipe.
2. **`STRATA_ACL_POLICY=inherit`** (`strata_control/private_files.py`) — skip the owner-only
   DACL rewrite. Inherited ACLs are correct for a single-user local install, and the token
   here cannot set a DACL anyway.
3. **Path relocation** — `STRATA_HOME`, `STRATA_INSTALL_DIR`, `STRATA_DATA_DIR`,
   `STRATA_COMPONENTS_DIR`, `STRATA_SETTINGS_FILE`, plus `APPDATA`/`LOCALAPPDATA`/`TMP`:
   nothing is written to the user profile, everything stays on the data drive.
4. **Engine component placement** — the published CUDA 13 tarball (`strata-engine-0.1.65-…`)
   goes into `<components>/engine/0.1.65-windows-x86_64-cuda/` **and** into `control/engine/`
   (the flat layout `get_prebuilt()` expects). Setup then reports
   `[ok] ready-made engine already installed` instead of trying the (404) update feed and
   falling back to a CMake build that cannot work (the bundle ships no engine sources).
5. **`pip` bootstrap** — the bundled runtime has no pip and `ensurepip` dies on `chmod`
   (sandbox). The pip wheel is unpacked into `Lib\site-packages` with `zipfile`, no chmod.
6. **`pip_cuda_libs`** (`setup.py`) — the engine component already carries
   `cublas64_13.dll`/`cublasLt64_13.dll`, so the `nvidia-cublas` pip step is skipped.

With those, setup passes Step 1 (hardware: GPU, CPU AVX2, PCIe), Step 2 (choices), Step 3
(python packages), Step 4 (engine + CUDA libraries) and stops at Step 5 only.

### The remaining blocker: quant format, by design

`setup.py` documents `SUPPORTED_GGUFS`: Strata loads ISTA-DASLab's GSQ-RCO files and
"Unsloth's UD-IQ1_M, UD-Q2_0, UD-IQ2_XS, UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL, UD-IQ4_XS,
UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL and Q8_0 only: other GGUFs (Unsloth's UD-IQ1_S, **other
K-quant files**) cannot be used." Our `Qwen3.6-35B-A3B-Q6_K.gguf` is "other K-quant", so it
is refused by name and by content, and the MTP layer we hold separately
(`mtp-Qwen_Qwen3.6-35B-A3B-Q8_0.gguf`, `blk.40.nextn.*`) is expected *inside* the file.

**Decision: download `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` → `UD-Q6_K_XL` (32.6 GB).**
Reasons: (a) our llama.cpp reference for this model is Q6_K, so the same bit width isolates
the engine instead of confounding it with quantisation; (b) UD-Q6_K_XL is a normal GGUF, so
the *same file* can be run under llama.cpp — the cleanest A/B we can get; (c) 32.6 GB on a
16 GB card is exactly the case their host/SSD streaming claims to fix; (d) quality: 94.6%
top-token agreement with Q8 vs 93.1% for UD-Q4_K_XL. Q8_0 is rejected: 37.8 GB and a 52 GB
RAM plan, too close to the `no host memory for the experts` cliff beside a browser.
Exact expected name: `Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf` (from `Qwen3.6-35B-A3B-{q}.gguf`).

### Reference numbers to beat (their table, UD-Q4_K_XL, decode only)

| Hardware | Decode |
|---|---:|
| Radeon R9700 32 GB | 117.8 tok/s |
| RTX 3060 12 GB, most experts on the CPU | 59.7 tok/s |

Ours on the same model family: 29.6 t/s (`--n-cpu-moe 21`) and 40.8 t/s (`-cmoe` + cache) on
a 16 GB 4070 Ti SUPER. Their KV is fp32 over 10 attention layers + the MTP block,
`11*2*256*2*4 = 45 056 B/token` (2.9 GB at 64K per slot) - 12-14x our q4_0.

### Caveats on the record

0.1.x with ~1700 issues in ~12 days: crashes (`#872` PC restart on gfx1100, `#1468` illegal
memory access in prefill, `#1549` 72x slower prefill), output degeneration traced to MoE
output rows (`#606`), host OOM from expert pinning (`#1250`), multi-GPU unsolved. Their own
docs warn the 3060 row "does not describe a 16 GB card sharing 32 GB of system RAM".

### Borrowable regardless

- **Anthropic `/v1/messages` shim** over llama-server — EngineBay exposes OpenAI only; the
  hard part is documented in their `#804` (a `tool_call` inside ` thinking` leaves the parser
  in the reasoning state and silently yields `tool_calls: []`).
- **`fit_max_tokens`** (`#1736`): shrink instead of refusing when prompt + max_tokens exceeds
  the context. Useful at our 64K/96K floor.
- **Restart supervisor contract** (`test_fatal_recovery.py`, `test_restart_waiters.py`).
- Anti-lesson: their `--resident-budget-gib` default made a user's system "dead slow" until
  removed (`#1080`) — an estimate must never block or auto-modify a preset.
## 8. Prioritised action list

**P0 — verify the MoE cache on this box. DONE 2026-10-10 — RESULT: +38%/+52% decode, presets shipped.**
No build was needed (upstream PR #29887; nightly b11541 downloaded via the standard
release assets into `llama.cpp/versions/b11541-cuda-13.4/`). Measured ladder
(`scripts/_research_moe/bench_moe_cache*.py`, `bench_moe_hybrid.py`): with `-cmoe` +
`--moe-cache-mib 11500` (qw) / `10500` (gm), warm-cache steady decode hit
**40.8 t/s (Qwen3.6-35B-A3B, +38% vs 29.6)** and **72.2 t/s (Gemma-4-26B-A4B, +52%
vs 47.5)**, at the cost of −40%/−28% prefill (large batches keep the CPU path).
Two new presets added (ADD-only): "Qwen3.6-35B-A3B (MoE cache)" and
"Gemma-4-26B-A4B (MoE cache)" — upstream engine ≥ b11541 required.
Measured negatives: `--fit` + cache oversubscribes on 16 GB (free ~200 MB → WDDM
spill → 3.65 t/s — do not combine); cold-start under-reports the cache by ~30–45%
(always warm up before measuring); cache ceiling at 11500/10500 (free ~1000 MB —
going further breaches the 600 MB reserve).
Dense follow-up (b11541 vs beellama v0.4.7, same IQ4_XS-pure model + preset params):
12.08 vs 12.29 t/s — the new GDN kernel changed nothing here; ik_llama IQ4_KT
(35.9 t/s) keeps the dense crown. `--cpu-mtp` NOT merged (#29618/19/20 closed).
Full data: `scripts/_research_moe/RESEARCH.md` §"MoE EXPERT CACHE CAMPAIGN".

**P1 — test the free prefill win already in our binaries. RESULT: NEGATIVE, closed.**
`GGML_CUDA_REGISTER_HOST=1` was measured live on the current beellama MoE preset
(Qwen3.6-35B-A3B Q6_K, `--n-cpu-moe 21`, 96 K, port 8099) with an ABBA design to
control order bias — `scripts/_research_moe/bench_host_register_abba.py`,
log `host_register_abba.jsonl`:

| run | condition | tg t/s | pp t/s |
|---|---|---:|---:|
| 1 | BASE | 30.57 | 421.2 |
| 2 | REGISTER_HOST=1 | 28.42 | 421.3 |
| 3 | REGISTER_HOST=1 | 27.61 | 418.2 |
| 4 | BASE | 28.19 | 420.8 |
| — | **BASE mean** | **29.38** | **421.0** |
| — | **REG mean** | **28.02** | **419.8** |
| — | **delta** | **−4.6%** | **−0.3%** |

An earlier single-run A/B showed 18.57 → 29.59 t/s, which was **run-order/cold-HDD
noise**: the ABBA baseline reproduces our historical 29.6 t/s, and the env var is
neutral-to-slightly-negative. So the thecodacus fork's headline prefill claim does
**not** transfer to this box. Hypothesis (not verified): with `--load-mode none` the
expert source is ordinary allocated RAM rather than an mmap'd mapping, and the
registration path is aimed at mapped buffers — but whatever the reason, the measured
answer for our preset is "no benefit", so no preset or config change is warranted.
Do not re-test without a different load mode.
**P2 — router-mode support in EngineBay.** Since upstream and beellama already ship
`--models-preset`/`--models-max`/`--sleep-idle-seconds` with LRU eviction, EngineBay
can offer **auto-swap** without llama-swap: generate a `models.ini` from our existing
presets (one section per preset, `[*]` for shared params, per-model `n-cpu-moe`),
launch one router server with `--models-max 1` and `--sleep-idle-seconds`, and let the
client ask for any preset by name. Steal from local-ai-configs: expose each section
name as an alias so `/v1/models` lists them individually, and reuse `dedup-cache-models`
to hide HF-cache duplicates (the duplicate entry our live test surfaced). Effort M.
Note: ik_llama has no router mode, so this is a beellama/upstream-only feature — the
dense ik_llama presets must keep the classic single-model launch path.

**P3 — Anthropic `/v1/messages` shim.** EngineBay currently speaks OpenAI only;
llama-swap and Strata both treat Anthropic compatibility as table stakes.
S for the basic bridge, M for correct tool-call/reasoning boundaries.

**P4 — small borrowings, all S:** `swappable: false`-style "protected preset" flag
(llama-swap `#1127`); byte-budget framing of the expert share instead of layer counts
(Edge0 patches + our own VRAM-edge law); `fit_max_tokens` truncation instead of refusal
(Strata `#1736`).

**Explicitly not doing:** adopting llama-swap as a dependency (the built-in router
covers our single-backend case), adopting the Strata or Edge0 engines (different
problem class, unstable 0.1.x, not our platform), and the `GGML_SCHED_PREFETCH_EXPERTS`
half of the thecodacus fork until P0/P1 are settled (issues disabled, zero releases).

## 9. Corrections to our own notes made during this review

- **`--n-cpu-moe` counting direction was documented WRONG** in `AGENTS.md` and is now
  fixed: `N` moves the **first N layers'** experts to CPU in *both* beellama and
  upstream. Evidence: `llm_ffn_block_regex()` builds `blk\.%d` for `i = 0..N-1`
  (`beellama.cpp/common/common.h:1242`, applied at `common/arg.cpp:3046`), and upstream
  b10894 help says "keep the Mixture of Experts (MoE) weights of the first N layers in
  the CPU". There is no opposite direction; the same `N` transfers between engines.
- **`GGML_CUDA_REGISTER_HOST` is not a fork feature** — it is in upstream master and in
  our local beellama build (see §3).

## 10. Revisit: localai-org/vllm.cpp (2026-10-10, re-checked 2026-11-13)

**What it is:** a C++ 1:1 port of vLLM by the LocalAI team — "Same tokens as vLLM. Same
throughput. 140x less to install" — continuous batching, paged KV, RadixAttention
prefix caching, cache-aware scheduling, 44 registered architectures, CUDA/CPU/Metal/
Vulkan, **one 66 MiB binary, no Python**. **GGUF-native** (loads GGUF quants directly,
incl. IQ2_XS/IQ4_XS, plus EXL3 checkpoints) — so it does NOT change the safetensors/
ComfyUI verdict above. Very disciplined for a pre-0.1 project: versioned C ABI
(`VLLM_ABI_VERSION`), token-exact parity harness vs vLLM, ADR-style `record(...)`
commits, per-benchmark methodology docs.

**State (2026-11-13):** created 2026-07-02, **485★**, 382 open issues, pushed daily.
**Still NO release since v0.0.2 (2026-08-11)** — three months of unreleased churn; the
README warns "Under heavy development… expect breakage if you track main".

**Windows verdict (evidence, 2026-11-13) — infrastructure moves, runtime is deliberately deferred:**
- **Release pipeline now HAS Windows jobs** (`.github/workflows/release.yml`): `cpu_windows`
  and `vulkan_windows`, both on `windows-2022`, producing
  `vllm.cpp-<ver>-windows-x86_64-msvc-cpu.zip` / `-msvc-vulkan.zip` triplets
  (zip + sha256 + provenance). `release/release-matrix.json` marks both
  **`"channel": "preview", "required": true`** — i.e. mandatory for the next release.
- **NO CUDA-Windows job exists** — the matrix has `cuda_x86`/`cuda_arm64` (Linux) only.
  For our CUDA fleet this is the decisive gap: even after Windows ships, it ships as
  **CPU + Vulkan**, and a CUDA build would be ours to make (MSVC + CUDA, our ik_llama
  precedent).
- `ci.yml` runs **two `windows-2022` lanes on every push** — Windows is compiled
  continuously, so compile regressions get caught.
- Compile health keeps improving: #3479 (`[[maybe_unused]]` NUMA guards, Oct 19),
  #3490 (BFDOT arm scope, Oct 21), #3246/#3308/#3380 earlier. But **#3530 (open,
  updated Nov 12)** shows `windows-msvc-vulkan` still red: six `/WX` diagnostics in
  `flint.cpp` / `flint_tt.cpp` / `qwen3_5.cpp` (`C4456` shadowing, `C3861 __builtin_memcpy`).
- **Runtime explicitly deferred — their own words** (#3480, closed 2026-10-19,
  record-only): *"the windows-msvc lanes now proceed past the #3479 compile repairs and
  die at test_openai_api_server.exe (0xC0000409 fail-fast at startup, before doctest
  enumeration)… **Investigation is deferred — the team's focus is P150/Kolibri-1** — and
  this issue owns the deferral with the first probes written down."* So the OpenAI
  server — the only surface we need — is still broken on Windows **on purpose, for now**.
  #3151 (STATUS_ACCESS_VIOLATION) remains open since Sep 12.
- `docs/BUILD.md` has **no Windows build section** — Windows is a preview-channel
  artifact, not a documented platform yet.
- Net: they are **moving toward Windows binaries** (CPU/Vulkan, mandatory in the next
  release) but **not toward Windows-CUDA**, and the server runtime is parked behind
  P150/Kolibri-1 work. Nothing to integrate today; the earlier MONITOR verdict stands.

**Does it solve anything we lack?** No:
- GGUF-only → no change to the safetensors/ComfyUI conclusion (§"txt_encoder").
- Continuous batching targets multi-user throughput; our single-user 16 GB card has
  no VRAM for concurrent slots (15 GB models, ~1 GB free). Paged-KV CPU-offload
  tiers exist in tests, but every offloaded page costs PCIe per token — the same
  trade our VRAM-edge law already prices.
- Prefix caching (RadixAttention): llama.cpp's prompt cache already gives us
  ~30× on repeated agent requests (measured, in README).
- Genuinely interesting future option: **EXL3 checkpoints for Qwen3.8-27B + DFlash2
  draft** (their Sept news) — our flagship model in a different quant family — but
  that path is CUDA-only, new, and Windows-blocked like the rest.

**Verdict: MONITOR (unchanged, re-confirmed 2026-11-13).** Still no release for three
months while commits pile up. Revisit triggers, all concrete and now sharper because
the Windows target is known to be CPU/Vulkan-only:
(a) a release ≥ v0.0.3 whose RELEASE_INDEX includes **Windows** assets — then check
whether they are CPU/Vulkan only (expected) or CUDA appeared;
(b) the Windows server runtime fixed — #3151 / the #3480 deferral lifted (the OpenAI
server is the only surface we need);
(c) a `cuda_windows` job appearing in `release.yml`/`release-matrix.json` — that is the
signal that would actually matter for our CUDA fleet.
Our local clone: `vllm_research/` @ af9171a (2026-08-30), gitignored.

## 11. Inkling 2 Mini (Thinking Machines) + NInfer-all (2026-11-22)

### The model
`thinkingmachines/Inkling-2-Mini` — released 2026-11-20/22. A **looped MoE**, not a plain
transformer: 26.4B params, **3.4B active per token (5.4B across its three passes)**, 24
stored layers of width 2304 executed as **48 visits** (prelude 0-5, core 6-17 repeated
three times on the same weights, coda 18-23). Every visit carries its own K/V and
convolution history; no RoPE (a learned distance table + attention sinks instead); 8 of
128 experts per token, expert width 1152, SiTU, no shared expert. Vision tower included.
Marketed context: 1M tokens.

GGUF quantizations already exist (unsloth 238k downloads / 706 likes, lmstudio-community,
nace-ai, JoaoZaokk Heretic):
`UD-IQ1_S 7.8 GB`, `UD-IQ1_M 8.0`, `UD-IQ2_XXS 8.5`, `UD-Q2_K_XL 9.1`, `UD-IQ3_XXS 11.7`,
`UD-Q3_K_XL 13.6`, `UD-IQ4_XS 15.7`, `UD-Q4_K_M 16.6`, `UD-Q4_K_XL 17.6`, `UD-Q8_K_XL 22.9`,
plus `mmproj-BF16/F16/F32` and a `dspark-*Q8_0` drafter. lmstudio-community ships
`Q4_K_M 17.5 / Q6_K 23.5 / Q8_0 27.8`.

### llama.cpp support (the cheap path)
- `#32217` "feat: add Inkling 2 support (text + vision)" landed **2026-11-14**;
  `#32429` attention-mask fixes **2026-11-19**; `#32694` "model: Inkling 2 Mini"
  **2026-11-20**; `#32669` `.scale` tensors + correctness **2026-11-21**.
- Present on master and **in tonight's nightly `b12628`**: `src/models/inkling2.cpp`,
  `src/models/inkling2-loop.cpp` (the loop), `tools/mtmd/models/inkling2v.cpp` (vision),
  `conversion/inkling2.py`, `common/parsers/inkling.cpp`, both chat templates.
- Windows CUDA 13.5 assets for b12628: `llama-b12628-bin-win-cuda-13.5-x64.zip` 215 MB +
  `cudart-...-cuda-13.5-x64.zip` 407 MB — our launcher downloads this with **zero code
  changes** (same classifier, same paired download).
- Our GGUF metadata reader already handles it: the MoE regex accepts a decimal active
  share (`26B-A3.4B`) and `general.expert_count` is the fallback
  (`scripts/engine_diag.py:865-871`), so the Library will mark these files
  `[MoE offload]` rather than red.
- **16 GB reality check (estimate, must be measured):** the IQ4_XS file alone is 15.7 GB —
  it does not fit next to attention/KV, so expert offload is mandatory. Worse, if
  llama.cpp also keeps K/V per visit (as NInfer does: 8 KV heads x 128 width x 48 visits
  = 98 304 values/token), q4_0 KV costs ~54 KB/token → ~1.7 GB at 32K and ~5.2 GB at 96K.
  Our usual 96K preset is therefore unlikely to fit; expect 16K-32K with q4_0 KV, or a
  smaller quant (Q3_K_XL 13.6 / Q2_K_XL 9.1) plus `-cmoe --moe-cache-mib`.

### NInfer-all (iamwavecut/ninfer-all) — engine candidate
**What it is:** a C++/CUDA engine, **not** a llama.cpp fork — own executors and runtime,
`.ninfer` artifacts for some families but it reads llama.cpp GGUFs for others. 278 stars,
Apache-2.0, created 2026-08-20, pushed daily. It covers the Qwen3.5 family (Qwen3.6/3.8-27B,
Qwen3.6-35B-A3B, Ternary Bonsai 2), Qwen3.8-Flash-Next, Edge0 latent-MoE, **Gemma 4 26B-A4B
and 31B**, Flint, DeepSeek-V4.1-Flash and **Inkling 2 Mini** (since 2026-11-21, with its own
`docs/inkling2.md`, `configs/inkling2-mini*.ini`, and an MXFP8 KV default plus
`int8`/`rk8v4`/`rk4v4` KV formats added 2026-11-22).

**Three-criteria check (our engine-candidate rule):**
- (a) Windows availability — **PASS**: native Windows x64 releases (CUDA 12.9 / 13.4,
  sm75-80-86-89-120a), `docs/build-windows.md`, `native-windows.yml` CI, SHA256SUMS per
  build.
- (b) New capability — **STRONG PASS**: serves **OpenAI + Anthropic + llama.cpp APIs** from
  one process (this closes our Anthropic `/v1/messages` gap without writing a shim); host or
  **disk** expert placement; a **CPU share** of host experts; expert parallelism; disk KV
  tier, prefix-cache files, session slots; MXFP8/int8/rk8v4/rk4v4 KV; typed-decision
  endpoints (`/v1/decisions`, `/v1/systemone`); DSpark/DFlash2/MTP drafting.
- (c) Launcher manageability — **PARTIAL**: releases are **multi-part 7z** (Windows CUDA
  13.4 = 1900 + 618 MB, CUDA 12.9 = 1900 + 555 MB), so our single-zip downloader and
  packager need multi-part support plus a 7z extractor; the CLI is a different parameter
  model (`ninfer serve <model> --max-context --kv-capacity --kv-dtype --spec dspark`), with
  no `-c/-ngl/--n-cpu-moe` equivalents to reuse our preset strings.

**Verdict:** the strongest engine candidate we have found (vllm.cpp has no Windows build at
all; Strata is single-model and unstable). Integration is a **medium (M)** project, not an
evening: multipart-7z download + extraction, a parameter-mapping layer for presets, and a
`.ninfer`-vs-GGUF distinction in the model picker.

### Recommended order
1. **Cheap, now:** install nightly **b12628** (no code change) and measure Inkling 2 Mini
   from GGUF — Q3_K_XL (13.6 GB) or Q2_K_XL (9.1 GB) with `-cmoe --moe-cache-mib`, small
   context first; verify the per-visit KV assumption before promising 96K.
2. **Only if (1) shows the model is worth it OR the Anthropic API matters:** prototype
   NInfer as the 4th engine, starting from its Windows 7z parts and its own
   `configs/inkling2-mini-host.ini` recipe.

### What the two saved r/LocalLLaMA threads add (Docs/, 2026-11-22)

Sources: `Docs/reddit_com__inkling_2_mini_is_now_supported_in_ninferall.md` (the NInfer
author's own post + comments) and
`Docs/reddit_com__inkling2mini_do_not_quantize_your_kv_cache_in_llam.md`.

**1. NInfer vs llama.cpp on the same GGUF (prefill 10K prompt, tok/s):**

| Card | Prefill NInfer vs llama.cpp | Decode | +DSpark |
|---|---|---|---:|
| RTX 5090 | 6 664 vs 2 318 | 182 vs 97 | 213 |
| RTX 4090 | 4 537 vs 2 307 | 140 vs 75 | 159 |
| RTX 3090 | 2 046 vs 1 236 | 112 vs 60 | 126 |
| **RTX 5080 16 GB** | **3 238 vs 1 377** | **117 vs 41** | **126** |
| RTX 3060 12 GB | 759 vs 387 | 49 vs 25 | 49 |
| RTX 5060 8 GB | 1 074 vs 293 | 33 vs 15 | 32 |

Caveat the author states: on <=16 GB the model does not fit, so experts sit in system RAM
and the GPU caches the hot ones — "**llama.cpp gets its own `--fit`**". We measured in our own
campaign that `--fit` + MoE cache on 16 GB oversubscribes and spills (3.65 t/s), so the
"41 t/s" llama.cpp figure is plausibly **pessimistic**; our explicit
`-cmoe --moe-cache-mib` recipe should beat it. Treat the gap as "NInfer is faster", not as
"llama.cpp can only do 41".

**2. KV cost is 32 KB/token** (NInfer author, for Inkling 2 Mini) — not the ~54 KB/token I
estimated from 48 visits x 8 KV heads x 128 width. At 16 GB that means: 32K ctx ~1.0 GB,
96K ~3.0 GB, 128K ~4.0 GB, 302K ~9.7 GB (and in tensor-parallel mode the whole KV stays on
the first GPU). This is the number to budget with.

**3. NInfer on Windows is BLOCKED for our exact configuration.** A user on Windows
(5070 Ti + 5060 Ti, 64 GB) reports `--expert-residency host` for Inkling "loads fine" but
after prefill "**decode 0.2 tok/s (1 tok) ... the CPU expert threads never even woke up**".
The author confirms he has no Windows hardware and that expert-residency host should be
faster. So the 117 t/s path that matters for a 16 GB card is currently **Linux-only**; on
Windows the alternatives are experts on GPU (does not fit IQ4_XS) or on disk (~9 t/s).

**4. Unsloth's UD GGUFs do not load on mainline llama.cpp yet** — the NInfer author used
"Unsloth's llama.cpp build because mainline doesn't load this GGUF, yet", and a commenter
adds that Unsloth's fork implements the model differently and "the UD GGUFs don't work
directly on main". Mainline-shaped GGUFs exist but are large: lmstudio-community
Q4_K_M 17.5 / Q6_K 23.5 / Q8_0 27.8 GB; nace-ai IQ4_XS 15.7 / NVFP4 19.1. Sub-16 GB
choices are Unsloth-derived: Q3_K_XL 13.6, Q2_K_XL 9.1 (also in a Heretic/uncensored
variant: `JoaoZaokk/Inkling-2-Mini-Heretic-GGUF` 9.1 / 13.6 / 15.7 / 16.6 / 17.6 GB).

**5. KV quantization on this model behaves oddly (unsloth build, Win11, 5070 Ti,**
UD-Q4_K_XL + dspark, 131072 ctx, experts on CPU, dedicated VRAM):

| KV | Dedicated VRAM |
|---|---:|
| f16 | **8.78 GB** |
| q8_0 | 12.31 GB |
| q4_0 | 11.20 GB |

The OP also saw up to **+50% t/g with f16**. A commenter's arithmetic (q8_0 = 34 bytes per
32 values = ~53% of f16) suggests the extra VRAM is *not* the KV cache but the graph/expert
buffers — "if the cache went down and total vram still went up, it isn't the cache". Either
way the practical recipe users converge on for Inkling is **f16 KV**, which contradicts our
blanket q4_0 rule for THIS model. Not transferable to Qwen/Gemma without its own test.

**6. Maturity signal:** "current inference engine implementations for that model are very
immature right now, and currently it's much slower than it should theoretically be"; "it runs
really bad on llama.cpp"; UD builds called "buggy tonight". One 5060 Ti 16 GB user compared
it against another model (Ignis) on 81 synthetic tasks: Ignis 20.5% faster overall, accuracy
matched, Inkling won a code-tracing subset.

**Revised verdict (2026-11-22): FREEZE, do not build presets yet.** Three independent
blockers for a 16 GB Windows box: (a) the fast NInfer path with host experts hangs on
Windows; (b) mainline llama.cpp does not load the Unsloth UD files that are the only
sub-16 GB options; (c) the model is 2-3 days old and both engines are being patched daily.
Re-check triggers: mainline loading Unsloth/nace-ai IQ4_XS, the Windows host-expert fix in
NInfer, and any llama.cpp PR that fixes Inkling KV/compute-buffer accounting.

### Candidate files: three repos, three different ecosystems (2026-11-22)

Probed each GGUF by HTTP Range (header only) + model cards:

| Repo / file | Size | Real quant (header) | Engine | Usable for us? |
|---|---:|---|---|---|
| `KookiesXy/Inkling-2-Mini-Uncensored-GGUF` / `-Q4_0-Q8_0.gguf` | 15.6 GB | arch **`inkling2_loop`**; experts **Q4_0 13.8 GB**; non-expert Q8_0 1.7 + F32 0.1 | **llama.cpp** - card says "b12600 or newer; both files loaded and generated tokens with b12600" | **YES - the candidate** |
| same repo / `-Q8_0.gguf` | 27.8 GB | Q8_0 + F32 sensitive | llama.cpp | yes, for quality-first runs |
| `IndrasMirror/Inkling-2-Mini-XQ-Uncensored` | 13.93 GB | experts mixed **~4.0 bpw**: NVFP4 7.9 + IQ3_XXS 1.0 + IQ3_S 0.9 + IQ4_NL 0.8 + **Q2_0 0.4** + IQ4_XS 0.4; dense Q8_0 | **Xolotl** (Indras-Mirror/Xolotl, 558 stars, MIT, C++, source-only, no releases) | **no** - below our IQ4_XS floor (contains Q2_0/IQ3) and Xolotl-only |
| `WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-v3` | 16.5 GB | `.ninfer` artifact, not GGUF | **NInfer-all** | no - and NInfer's Windows host-expert path hangs for Inkling |

Notes that matter:
- **Two architectures exist**: `inkling2` (Unsloth's UD files, 48 blocks, `size_label`
  "128x1.8B") and **`inkling2_loop`** (24 physical layers / 48 cache slots, used by
  KookiesXy and Xolotl). llama.cpp ships BOTH paths (`src/models/inkling2.cpp` and
  `inkling2-loop.cpp`), so b12628 covers both names — but each file must be tested.
- Xolotl is worth keeping on the candidate list for its own sake: DeepSeek-V4.1-Flash 552B
  on one 4090 + 110 GB RAM (~33 tok/s agent, 512K ctx), MoE experts tiered across
  VRAM/RAM/NVMe, **OpenAI + Anthropic API**, and it is built **on top of Strata** - the
  engine we skipped as single-model; Xolotl ports llama.cpp's forward graph onto it. No
  releases and C++ source only, so Windows is unproven.
- Xolotl's card claims for the XQ file on an RTX 4090: 113 tok/s decode (140 with
  `--dspark`), and **512K context on one 24 GB card** with k8v4 KV.

**Predicted on our 16 GB card with the Q4_0-Q8_0 file** (estimate, same arithmetic as
above): non-expert 1.7 + KV 3.0 @96K + buffers ~0.7 = 5.4 GB used, ~10.2 GB left for the
expert cache = **74% of the 13.76 GB expert pool resident** (vs ~48% for a Q6_K file and
~39% for Q8_0). Expected decode ballpark 45-60 t/s for Q4_0, ~18-22 t/s for Q8_0 - a
gradient, not a cliff, exactly as the MoE reasoning predicts.

## 11. L0xRE-BeeLLama-Low (2026-11-22) - a patched beellama, mostly kernels

Repo: https://github.com/seanyourhighness/L0xRE-BeeLLama-Low (Cuda, 9 stars, pushed 2026-11-21).
A 27B dense agent on a **12 GB RTX 3060** claiming 54.7/98.4 tok/s with 256K context, on
Windows and Linux. What it actually is:

- **Patches on top of beellama v0.4.7-dev** (`source/escha-v047-*.patch`, up to 554 KB):
  custom GDN (gated delta net) kernels, "packed decode", fused SwiGLU, fused norm+gate,
  f16 MMVF, plus `sm89-eligibility.patch`. Behaviour is switched by **environment variables**
  (`ESCHA_*`, `L0XRE_INT8_PREFILL=1`), and it ships prebuilt `.cubin` kernels (sm_120 and
  sm_89) with bridge `.dll`/`.so` libraries. Runtime pinned: beellama 0.4.7-dev build 6,
  MSVC 19.44, **CUDA 13.0**.
- **A measured sm_89 profile we can read for free**:
  `tools/universal/r6-windows-sm89-4070ti-profile.json` (73 server args + 46 env vars) and
  `docs/SM89-WINDOWS-CONFIG.md`. Their tested host was an RTX 4070 Ti **12 GB**, driver
  616.64 - the closest documented sm_89 configuration we have. Measured 67.88 prose /
  115.76 code tok/s (mean of two starts) at `-c 81920`.
- Portable settings that differ from ours: `-t 2 -tb 6` (generation on two threads),
  `-c 81920` (80K, not 96K), `-ctk kvarn4 -ctv kvarn4 --kv-tail-tokens 128` (tail 128, not
  1024), `--spec-type draft-dflash --spec-draft-n-max 7` with a separate DFlash2 drafter
  (`Qwen3.8-27B-DFlash2-Q4_K_M.gguf`, 1.14 GB, public at `z-lab/Qwen3.8-27B-DFlash2-GGUF`),
  `-ot token_embd.*=CPU`, `--cache-ram 0`, `--no-op-offload --fit off --fit-target 768`,
  and process affinity over all logical CPUs.
- **Admission:** (a) Windows - yes, shipped zips for sm_86/sm_89/sm_120; (b) capability our
  engines lack - yes, custom GDN/matvec kernels and INT8 prefill, which is where their speed
  comes from; (c) manageable by the launcher - only as a separate pinned fork with its own
  env-var contract and a CUDA 13.0 pin, not as a version drop-in.
- **Verdict: not adopted; the portable flags were measured and rejected or marginal**
  (2026-11-22, 96K, validated protocol, baseline upstream b12628 = 12.78 t/s / 890.1 pp):
  `draft-dflash` with their DFlash2 drafter -> 4.11 t/s (the drafter's own 262144-token
  context eats the headroom and the target spills; the drafter also refuses to load in
  beellama v0.4.7 at all), `-t 2 -tb 6` -> 7.44 t/s (-42%, generation needs threads because
  8 FFN layers live on the CPU), `-ot token_embd.*=CPU` -> 13.31 t/s (+4%, inside noise).
  None of it is worth adopting. Their real gain is the custom kernels (ESCHA/INT8 prefill),
  which means building a pinned beellama 0.4.7-dev fork on CUDA 13.0 - not a drop-in.

## 12. Six candidates re-checked, 2026-11-26

Same admission test as always: (a) Windows availability for sm_89 + 16 GB, (b) a capability
our three llama.cpp-family engines lack, (c) manageable by the launcher (versions dir, DLL
diagnostics, presets). GGUF and 64K context stay hard requirements.

| Repo | What it is | (a) Windows/sm_89 | (b) we lack | (c) launcher | Verdict |
|---|---|---|---|---|---|
| **AtomicBot-ai/atomic-engine** | llama.cpp fork (branch `engine-development`, merges upstream master) adding a **hard memory budget with SSD/RAM expert streaming** from the GGUF in place, plus `turbo3`/`turbo4` KV types | yes: `llama-turboquant-windows-x64-cuda-{12.4,13.3}.zip`, `89-real` compiled; **but** the only published CUDA qualification is an RTX 4070 Laptop 8 GiB on Ubuntu, ctx 256 | **yes** - fixed-MiB budget with eviction/leases for experts, and turbo KV. Their numbers are Apple-silicon IQ2_M (below our Q4 floor): 105.7 tok/s at 14 GiB budget | **yes** - ships real `llama-server`/`llama-cli`/`llama-bench`, all llama.cpp flags plus `--engine-budget-mib`, `--engine-ram-mib/--engine-vram-mib`, `-md`, `-fit off` | **watch, strongest new candidate.** Only thing that is a drop-in binary AND adds a capability we lack with zero model-format change. Risk: dev preview (`b10298-2.1.0` is from 2026-10-27; everything newer is unreleased staging), nothing shows 64K on sm_89 |
| **Niko1221/Strata** | own C++ engine, three binaries (`strata-engine`, `strata-inkling`, `strata-hy4`), SSD expert tier, GGUF in place, desktop app | yes: `Strata-0.2.22-windows-x64-setup.exe`, CUDA 13 needs driver >= 580 (ours 610.62 ok), sm_89 budgets BF16 | nothing on this box (its SSD tier duplicates `--n-cpu-moe`, FP4 kernels are sm_120) | no: separate stack with own flags + `STRATA_*`, CLI/Control/updater | **watch.** Both of our 2026-11-22 blockers are **fixed in source**: `nextn_predict_layers` is now optional (defaulting to 0 when absent, landed 0.2.20-0.2.22) and `ink_gguf_loader` accepts both the 48-visit and the merged-mainline layout. Docs still describe the Unsloth MTP file as the supported input, and setup still pulls a ~5 GB drafter, so plain-GGUF use is tolerated but undocumented - **unverified end-to-end** |
| **iamwavecut/ninfer-all** | C++/CUDA engine, own `.ninfer` artifact format (GGUF quant blocks preserved byte-for-byte, but only through its converter), tiered `host`/`disk` expert residency, 10 KV formats, DFlash2/DSpark drafters | yes: CUDA 13.4 build carries `sm_75..sm_89..sm_120a` images, libs bundled, Win11 x64 + recent driver (610.62 unverified) | yes: expert tiering that runs a 32.6 GB MoE on 16 GB, rk8v4/rk4v4 KV, DFlash2/DSpark | partial: own server (`--expert-residency`, `--kv-dtype`, `--spec`) but implements llama.cpp's `/completion`, `/slots`, `/props`, `/metrics` | **watch (strong).** Proven on our box: 64K Inkling, 32.28 t/s decode, 1072 t/s at 49K vs llama.cpp 34.6. Release `2026-11-25.3` is packaging-only; the real news is in commits: DSpark Markov head now scores only each row's 16384 candidates (#452), **DFlash2 drafter for Inkling** (#469/#470), `--loop-kv`, host/disk cache tiering (+15% on Qwen3.6-35B-A3B), Bonsai 2.5 PTQ1_0. **Our `markov_w1` 200058-row failure was a stale drafter layout** - the converter now wants the current Unsloth DSpark file (#450), re-convert from it. Still `.ninfer`-only: `ninfer-serve <file.gguf>` fails with "`.ninfer model path is required`" |
| **SystemPanic/vllm-windows** | upstream vLLM built for Windows (branch `vllm-for-windows`): prebuilt CUDA wheels + Windows kernels (DeepGEMM, NCCL, Rust frontend) | only a wheel: x64 = cp312 + cu132, Spark = cp314/cu134; sm coverage is builder-set, **sm_89 unverified** | nothing we need - it has PagedAttention/continuous batching/FP8/EAGLE, but no host or disk expert tier | no: `vllm serve` in a Python env with HF model dirs | **reject.** 13.5 GB weights + 64K KV cannot fit `gpu_memory_utilization 0.8` on 16 GB, the 32.6 GB MoE is impossible without a host tier, and the branch is effectively dormant (1 commit since 11-12, last release 2026-10-22) |
| **1CatAI/1Cat-vLLM** | vLLM fork treating Volta as first-class: `sm70_*` attention/MoE/decode kernels, Flash-V100 | **Linux only** (wheel `linux_x86_64`, no Windows build path) and every fast path is hand-written for SM70 | n/a | n/a | **reject.** Cannot run on sm_89 at all; benchmarks need 4x V100-SXM2-32GB on NVLink |
| **guqiong96/Lvllm** | vLLM + `lk_moe`: NUMA-aware split of MoE experts between VRAM and system RAM | Linux only (`manylinux_2_34` wheel, bash scripts, Docker); SM89 is nominally adapted, reference host is 2x EPYC 7642 + 1 TiB RAM | n/a (MoE-only host offload; dense gets none) | no | **reject.** No GGUF (safetensors + experimental plugin), dense 27B cannot be helped at all, and the design assumes many cores/multi-socket NUMA - a 6C/12T single socket would be slower than our current paths |

### What actually changed since our last look

- **Strata 0.1.65 -> 0.2.22**: both blockers gone in source (optional MTP, two Inkling layouts).
  That removes the format disqualification; it does not create a reason to adopt, because on
  the same file it decoded 25.94 t/s against llama.cpp's 35.12.
- **NInfer 2026-11-22.5 -> 2026-11-25.3**: DSpark for the *current* Unsloth file (our
  mismatch was the stale one), DFlash2 for Inkling, host/disk tiering, and a 15% MoE gain
  claimed on Qwen3.6-35B-A3B. Still a separate artifact per model.
- **New and worth a look: atomic-engine** - the only candidate that is simultaneously a
  `llama-server`-shaped binary, plain-GGUF-in-place, Windows-built, and adds the one thing
  we genuinely lack: a hard memory budget with expert eviction instead of mmap + `-cmoe`.
  Unreleased since 2026-10-27 and qualified only at 8 GiB / ctx 256, so it is a watch item,
  not a candidate for the next release.

## 13. magnitude and GooseInfer (2026-12-03)

Both are tiered-streaming engines - the class our own measurement says matters most: a 13.5 GB
model on a 16 GB card leaves 39-193 MB free at 96K, the driver decides how much stays
resident, and 4 of 10 runs fall into a -22% mode. Anything that replaces "hope the driver
fits it" with an explicit budget is attacking the right problem.

### magnitude (magnitudedev/magnitude) - **watch, strongest candidate so far**

Rust, Apache-2.0, 9.5k stars, pushed 2026-12-03, releases on npm (`@magnitudedev/cli@0.3.15`).
Not a llama.cpp fork: its own engine with per-family implementations. What the repo and docs
actually say:

- **Families include ours**: `inference/engine/families/qwen35/`, `.../inkling2/` (and
  `inkling2_loop` appears in the conversion code). GitHub code search finds `qwen35moe` 23
  times, `qwen35` 70, `inkling2_loop` 6 - so Qwen3.8-27B (dense), Qwen3.6-35B-A3B (MoE) and
  Inkling-2-Mini are in scope, and "any quant or fine-tune of a supported family" runs.
- **Runs our files in place**: it finds GGUF already on the machine (LM Studio, Ollama,
  llama.cpp, HF cache) and runs them without copying; unknown families are listed as
  "Doesn't run in Magnitude yet".
- **Tiers**: VRAM holds shared layers + hottest experts, RAM the next tier, NVMe the rest,
  with predictive prefetch of upcoming experts per token. Cache is read-only (no SSD wear),
  direct uncached reads instead of swap, KV shrinks when sessions idle.
- **Kernels are compiled/tuned per model on the host GPU** at download time, and a drafter is
  paired automatically (Inkling benchmarks use DFlash 2).
- **Windows x64 native** (not WSL): installer, `%LOCALAPPDATA%\Programs\Magnitude`, CUDA on
  Ampere and newer - our sm_89 qualifies; Vulkan for other GPUs; Docker/Linux/macOS too.
- **API**: OpenAI-compatible `http://127.0.0.1:10100/inference/v1`, Anthropic-compatible
  `/inference/anthropic`, no key on localhost, and one-click integrations including **Hermes**.
- Their published benchmarks use **64k context** and list Inkling 2 Mini (RTX 3060 12 GB,
  NVFP4 19 GB: 2843/164 tok/s on a 3090; the 3060 IQ2_XXS disk-tier case is 83/4).

Caveats that decide a test, not an adoption:
1. It is a **product with its own server** on a fixed port, not a `versions_dir` +
   `llama-server.exe` binary - the launcher can point clients at it, not manage it.
2. **Context is per-model profile**, not a flag: `models list` reports the context it picked,
   so we cannot force our measured 88K ceiling. That collides with the headroom rule.
3. Autotuning and kernel compilation are a **black box** - we cannot reproduce our measured
   argv, so any comparison is "their config versus ours", which we must label as such.
4. Vendor benchmarks; nothing independently checked on a 16 GB card.

**Test plan (not run yet):** install on this box, let it pick up
`qwen3.8-27b-IQ4_XS-pure.gguf` and the Inkling GGUF in place, ask `magnitude hardware` and
`models list` for the context it chooses, then measure with our protocol (2x250 tokens +
4.2K prefill, GPU verified back at baseline) and compare with our 64K figures - llama.cpp
b12628 34.95 t/s / 1652 pp, beellama v0.5.0 33.94 / 1269 - remembering theirs is a different
configured context.

### GooseInfer (Endorpheen/GooseInfer) - **reject (for now)**

A one-author alpha engine written in the Goose language, CUDA + experimental Vulkan, GGUF,
expert streaming. v0.15.0 (2026-11-27), 6 stars, 0 forks, Apache-2.0, 2 open issues.

- **Linux first**: the tested configuration is Linux x86-64 on an RTX 4070 8.9 / 12 GB, and the
  binaries require **glibc 2.43**. The Windows archive exists but is labelled experimental, and
  the Vulkan alpha's "native Windows GPU inference remains unverified" (it was checked under
  Wine).
- **Hardcoded profiles, not flags**: Apex 35B at 262144 context with a 6290 MiB expert cache;
  **Inkling at 36864 context** with 6720 MiB - i.e. Inkling ships **below our 64K floor** - and
  the recorded CPU masks target a **16-thread** placement (we have 12).
- Ports 9101/9102/9103, OpenAI-compatible `/v1` plus a native `/completion`.
- Their numbers are single-response checkpoints on a 4070 12 GB: Inkling 296 prefill / 22
  decode, Bonsai 648/32.7, Apex 3505/82.1 - none at 64K, so not comparable to ours.

Verdict: the interesting idea (expert streaming in a non-llama.cpp engine) is real, but three
blockers are objective today - Linux-first with a bleeding-edge glibc, Inkling profile capped at
36K, and profiles tuned for a 16-thread host. Revisit only if it ships a native Windows CUDA
build and a >=64K Inkling profile.

### What the class means for us

Three engines now compete on tiered streaming: **atomic-engine** (llama-server-shaped, GGUF in
place, unreleased since 2026-10-27), **magnitude** (product, own server, widest platform
support, all three of our families), **NInfer** (own `.ninfer` format, proven faster on Inkling
prefill at depth). The headroom measurement is the reason to care: our current best fix is
"pick a context where the driver still behaves", which is a workaround, not a design.

## 14. Three projects aimed exactly at our problem (2026-12-07)

All three attack the wall we measured: a 35B-A3B MoE whose weights + PLE do not fit 16 GB, and
a KV/attention bill that grows with context. They differ in how much they ask of us.

### SmallTide (raspy135) - **watch + test; the most complete answer to our exact box**

Rust, MIT, 65 stars, v0.3.3 (2026-12-07), Windows and Linux one-line install. Runs
**Qwen4-35B-A3B and Inkling-2-Mini** with adaptive expert residency; our card is named in the
requirements ("RTX 40-series Ada `sm_89`: RTX 4060 Ti 16 GB, **4070 Ti SUPER**, 4080, 4090").

What it does that we cannot:
- **DXGI residency budget on Windows** instead of trusting `hipMemGetInfo`/CUDA's "free" figure
  - this is precisely the lie we measured when 96K left 39-193 MB and the driver decided what
  stayed resident. It probes copy bandwidth per 256 MiB window and sizes pools to what is
  really dedicated.
- Loop-aware priors for Inkling (the 3x-executed Loop Core stays resident, ~98% hit rate), and
  a two-stage miss path: warm host tier + 4 KB direct NVMe reads (`FILE_FLAG_NO_BUFFERING`),
  DMA + on-GPU spin-wait rescue.
- Lossless DFlash2/DSpark drafting; OpenAI API on `:8000`; a live expert map at `/expert-map`.

Costs and caveats:
- It **does not eat our GGUF**: it wants the native HF checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`,
  46.9 GB) plus an auto-packed `experts_nvfp4.stide` (16.9 GB) - ~64 GB of new disk, since PLE
  (19.1 GB) is read zero-copy from NVMe.
- **It is approximate by design**: on 16 GB cards the miss gates skip experts and renormalise
  (1.2-5.6% skipped weight), with ~96% top-1 agreement against the exact model. Their own
  framing: "~96% top-1 agreement ... without 3-bit GGUF degradation".
- Its 16 GB numbers come from an RTX 5070 Ti (108.8 prose / 136.4 code tok/s, ~1.8K tok/s
  prefill at 8K, 14.05 GiB VRAM, 32 GB RAM), not from us.

### seppia (empatraai) - **watch + test; the most compatible with our model library**

Single-binary C++20/CUDA for Qwen4-35B-A3B and Inkling-2-Mini, native **Windows** build,
targets `sm_86 / sm_89 / sm_120a`, v0.5.0-empatra.1 (2026-12-05), Windows x64 zip 530 MB.

- **Reads GGUF directly**: `seppia serve Qwen4-...-UD-IQ4_XS-00001-of-00002.gguf --drafter
  dflash2 --quant kv=seal2 --embed-host --ctx 1048576`. `--embed-host` keeps the 20.5B PLE
  table in host RAM at 0.00 GiB VRAM - the same trick we do with `-ot`, but native.
- **`--vram-budget`**: documents running that GGUF with **128K context on 12 GiB and 16 GiB**
  via an on-device per-expert LRU cache; 1M context on 24 GiB with SealKV KV compression.
- OpenAI-compatible server + built-in chat UI.
- Caveats: two days old, 8 stars, **no license**, one release asset, and it asks for the
  `UD-IQ4_XS` shard (~31 GB) rather than our Q4_K_M - so either a new download or an
  experiment to see whether it accepts our file.

### BasinKV (zellige-ai) - **reject for now**

Python + CUDA/ROCm/Metal research project (212 stars, v0.1.1), "bounded-VRAM sparse KV-cache
serving". The llama.cpp path is a **pinned wiring patch on commit 15dd330d5 plus a CUDA core
copied into `ggml/src/ggml-cuda/`**, i.e. we would have to build and maintain a fork instead of
using the nightlies. Its own table scopes the llama.cpp use case to **"Local long context (64K
to 256K+) on 24 GB to 80 GB GPUs"**. Quality is approximate sparse attention (Quest/SphereIndex;
they report raising 128K RULER from 0/5 to 5/5 with `alpha=0.25`, and "matched uncompressed
BF16 runner-up logit margins" in an H100 ablation).

Why reject: **our bottleneck is weights, not KV.** On Qwen4 the hybrid QSA+GDN KV is ~10 KiB/token
at Q8_0, so 192K costs ~2 GB; on the dense 27B an 88K Q4_0 KV is ~1.4 GB. Shrinking KV does not
buy us the 14 GB of PLE or the 20 GB of experts. It would be a real option only if we moved to
a 24 GB+ card, where it could hold 256K+ natively.

### Suggested order of experiments

1. **seppia** first: it is GGUF-native, has a native sm_89 Windows build, and its `--vram-budget`
   path matches our Qwen4 use case. One 31 GB download and one smoke test settle whether its
   "128K on 16 GiB" claim holds and what quality it gives.
2. **SmallTide** second: bigger commitment (~64 GB of checkpoint + sidecar) and explicitly
   approximate, but it is the only candidate that fixes the Windows residency accounting we
   measured, and it targets our card by name.
3. BasinKV only with a 24 GB+ card.

## 15. Unsloth Studio/Desktop - a 83k-star product that picked Strata for Qwen4 (2026-12-13)

`unslothai/unsloth` is no longer only a fine-tuning library: the repo description is now
"Local UI to run and train LLMs and diffusion models", 83.7k stars, AGPL-3.0, beta releases
almost daily (`v0.1.934-beta`, 2026-12-12), Windows/macOS/Linux installers. It is worth
reading for one reason: **it shows which engines a serious team bundles, and for what.**

Their engine model (`studio/INFERENCE_ENGINES.md` + `studio/backend/core/inference/`):

| Engine | Role |
|---|---|
| built-in backend (llama.cpp family) | the default for GGUF and most models |
| **Strata** (`engine_strata.py`, `strata_server.py`, `strata_native_server.py`) | **installed as a managed engine specifically for Qwen4** |
| vLLM / SGLang | optional, opt-in, **Linux x86_64 only**, compute 8.0+, driver 580+ |
| MLX | Apple Silicon |
| TabbyAPI, Maya | extra adapters |
| diffusion (sd.cpp) | image/video |

How the Strata integration works, from `engine_strata.py`:

- installs from `https://github.com/Niko1221/Strata/releases/download`, driven by Strata's
  signed `strata-feed.json`, and pins the installer of `Strata.version`;
- runs `strata.py ... --context <ctx> --port <port> --gpu <ids> --access local`, with
  `STRATA_DATA_DIR / STRATA_BIN_DIR / XDG_*` relocated and, on Windows, `APPDATA` redirected
  (exactly the env containment our own launcher needed);
- pins the Qwen4 inputs by size and SHA-256: `UD-Q4_K_XL` (24.72 GB), `UD-IQ4_XS` (20.52 GB),
  `UD-IQ3_XXS` (17.21 GB), a separate **PLE table shard** (`...-00002-of-00002.gguf`, 11.52 GB)
  and `mmproj-BF16.gguf` (902 MB);
- only the official `unsloth/Qwen4-35B-A3B-GGUF` selection may resolve through Strata's catalog
  (`qwen4_catalog_build`), and Strata then prepares its own `models/packs/mtp` data;
- the Strata adapter has **zero Inkling references** - it exists for the qwen4 family.

What this changes for us:

1. **It validates the engine-entry idea we removed.** A product at this scale ships Strata
   behind an installer with env containment, i.e. the `strata_install.py` + prepare-in-thread
   plan we drafted in November. Our reason to drop it (25.94 vs 35.12 t/s on the same dense
   file at 64K, plus its own repacks) still holds for **dense 27B**, where llama.cpp is fine.
2. **For Qwen4 the calculus is different.** There, llama.cpp is the rough path (MTP, prefill
   crashes, PLE-on-CPU quirks) and a large team chose Strata as the engine to ship. Our Qwen4
   numbers are llama.cpp numbers; a Strata 0.2.30 + `UD-IQ4_XS` comparison is the missing
   data point before we claim our 42 t/s / 192K recipe is the best available.
3. Its Qwen4 recipe also confirms the PLE-as-separate-shard layout we found in llama.cpp's
   `--shard` docs.

Not adopted as an app (AGPL, another full stack), but its engine matrix and pinned file set are
the most useful reference we have for how to package Qwen4 on consumer hardware.

## 16. Idea harvest, 2026-12-13 (not just Qwen4)

Four projects read for mechanisms rather than for adoption. Lineage first:
`sfumato-ai/seppia` is the real upstream (564 stars, pushed daily); `empatraai/seppia` and
`devxplay-forks/seppia` are forks. The devxplay fork is **4 commits ahead and 44 behind**,
and those four commits are exactly our toolchain: "improve MSVC 19.44 and CUDA 13.5
compatibility", Qwen4 configuration tiers, suffix/AIMD threshold tweaks.
`ChrisColeTech/giga-strata` is **not** the Strata engine (0 references to Niko1221; "strata"
there is the geological metaphor for memory tiers) - it is a Qt6 desktop app bundling
llama-server. `magnitude` has doubled since our last look (9.5k -> 18.7k stars).

### 1. Fit planner before load (giga-strata) - highest value for EngineBay

giga-strata reads the GGUF header, splits the model across GPU / RAM / SSD and **budgets KV,
compute buffers, MTP drafts and vision projectors before anything loads**, then **re-plans
live** when the user changes context or GPUs. We do this by hand, per preset, from measured
records. A planner panel in our launcher would show, for the selected file and context:
dense + experts (with `--n-cpu-moe`/`-ot` choices) + KV (`q4_0`/`q8_0`/f16 at this ctx) +
buffers -> predicted VRAM, predicted overflow, predicted t/s from `vram_records.json`, and a
red line at our measured 600 MB headroom. That turns the "VRAM edge law" from documentation
into UI. It is pure Python + an existing GGUF parser, no engine work.

### 2. Agent-prefix warmup/parking (seppia)

`seppia warmup --preset opencode --kv-disk auto` pre-warms the agent's system+tools prefix and
parks it on NVMe: **0.97 s -> 0.40 s first-token latency**. We have `--cache-ram` (8 GB prompt
cache) but nothing that pre-builds the standard prefix at startup or persists it. A launcher-side
"warm the preset" button that sends the standard system+tools prompt once after launch (and
optionally saves the slot) is a few dozen lines and helps every new conversation.

### 3. Drafter ranking we have not tried (magnitude + llama.cpp)

magnitude's own doc ranks speculative methods by decode speed:
**None -> MTP -> DFlash -> DSpark -> DFlash2 -> LiLiCorr** (fastest), with the caveat that it
depends on the model and acceptance. Our `llama-server` (b13045) already advertises
`draft-lilicorr` and `draft-dspark` among `--spec-type` values; we only tested MTP (a loss) and
DFlash (VRAM-hungry on that file). One afternoon of tests over `draft-lilicorr`/`draft-dspark`
on Qwen4 and on the dense 27B is the cheapest unexplored speed left.

### 4. Adaptive per-expert residency with routing priors (seppia, magnitude, SmallTide)

All three replaced "offload N expert layers" with a per-expert cache driven by recorded routing:
seppia has an on-device per-expert LRU (`src/kernels/moe/cache.cu`), magnitude has an experts
watcher (`residency.rs`, `horizon.rs`, `overflow.rs`, `resize.rs`, `prefetch.rs`), SmallTide
keeps routing priors per model. Our `--moe-cache-mib` is a plain LRU without routing knowledge.
A wrapper cannot fix that inside llama.cpp, but recording routing from one session and reordering
the cache warm-up is a reachable experiment; a proper fix belongs upstream (`docs/moe-cache.md`
+ `scripts/moe-cache-tune.py` exist, and #29887 is the cache PR).

### 5. `doctor` with sidecar awareness (seppia)

`seppia doctor <model>` reports GPU, DFlash2/vision sidecars, KV disk cache and local agent
histories in one shot. Our `engine_diag` covers GPU/DLL/GGUF, and we have preflights per engine;
a single `doctor` that also lists expected sidecars (MTP/draft/vision) and their presence would
replace three ad-hoc checks we keep repeating.

### 6. Suffix drafting corpus from local agent history (seppia)

`seppia suffix-build --from opencode --from claude --since 90d` builds a scrubbed drafting
corpus from the user's own agent transcripts. llama.cpp ships ngram drafters
(`ngram-simple`, `ngram-map-k`, `ngram-map-k4v`) that could consume such a corpus for agent
workloads. Speculative, unexplored, but cheap to try on our MoE presets.

### What is not usable

- **SealKV** (2-bit trellis KV) and `--kv-grow` elastic VMM are kernel-level: they live in
  seppia's own engine, not in llama.cpp.
- **giga-strata's bundled server on Windows is built for RTX 50 only** (RTX 30/40/50 on Linux),
  so it cannot serve our sm_89 card - the app is an idea source, not a tool.
- **Unsloth Studio** is AGPL-3.0 and a full stack; only its engine matrix (section 15) is useful.

## 17. A field report we can calibrate against: Habr on seppia + Qwen4 (2026-12-13)

Article: https://habr.com/ru/articles/1117168/ (Russian; Ilya / ArtGeneration.me). An RTX 4090
24 GB, Windows, Qwen4-35B-A3B served by seppia and wired into Claude Code through the
Anthropic-compatible endpoint. Its value is that the author measured on a consumer card and
published the numbers the vendor did not.

What he found:

- **The vendor's README numbers do not reproduce**: seppia's own Windows build gave **421 tok/s**
  on a code prompt where the README claims up to 854. Our own rule P4 in `IDEAS.md` exactly.
- **A community fork is faster**: `timoncool/seppia` (22 stars, releases with a **606 MB
  Windows zip** and a Linux tarball) gives **514 tok/s** on IQ4 and up to **+40%** on prose
  explanation. The fork is 21 commits ahead of upstream, including:
  int8 dp4a fast paths for IQ2/IQ3 MoE experts in up/down kernels and IQ formats on the int8
  tensor-core prefill GEMM; `qwen4: prefill chunk cap 8192, selection scratch 192 MiB`;
  int8 fast path for IQ1_M; **mask stop tokens while a think block is open** (his "empty diff"
  bug - reasoning truncated mid-word produced five no-op runs); Anthropic `output_config.effort`
  passed through as `reasoning_effort`; and **`--lora PATH[:SCALE]` for llama.cpp GGUF adapters**.
  (The Windows build only compiles after porting the devxplay fork's MSVC 19.44/CUDA 13.5 fixes.)
- **3-bit Qwen4 beat 4-bit**: after teaching seppia the IQ3 formats and porting fast kernels
  from llama.cpp, IQ3_XXS ran at **585 tok/s on code (647 on TypeScript)** versus 514 for IQ4,
  in **16.8 GB instead of 22 GB**. HumanEval: both ~150/164, a 1-3 task difference he calls
  noise. Cost: thinking mode is about a third slower.
- LoRA adapters work on both quants once the fork adds `--lora`.
- Two real Rust tasks were accepted on the same terms as Sonnet/Opus: builds, green tests,
  clean linter; wall-clock sometimes 2x faster, sometimes 1.5x slower.

Why it matters, and why it does not overturn our rules:

1. **It validates the direction** in `IDEAS.md`: a purpose-built engine for this architecture
   runs an order of magnitude faster than our llama.cpp path (421-514 vs our 42 t/s at 64K).
   The gap is not our tuning; it is the engine class.
2. **It does not validate 3-bit for us.** 16.8 GB of VRAM is *above* our card's 16.06 GB, so
   that recipe cannot run here without spilling, and our policy stays "never below Q4". It is,
   however, the strongest evidence we have that on qwen4exp specifically the 3-bit penalty is
   small - worth remembering if a 16 GB-capable 3-bit path with PLE packed differently appears.
3. **The fork is the practical Windows artifact**: prebuilt Windows zip, IQ3/IQ2 kernels, LoRA,
   think-block stop masking. If we test seppia, we test `timoncool`'s build, not upstream's,
   and we pin the commit - it is 88 commits behind upstream, so it will rot.
4. **Two transferable bug classes** for our own presets: masked stop tokens during reasoning
   (truncated "empty" answers) and the Anthropic `effort` -> `reasoning_effort` mapping.

Net: seppia stays the top experiment in `IDEAS.md` section F, now with a concrete Windows
build and a realistic speed expectation on our card (roughly a third of a 4090, and without
the 24 GB residency comfort).

## 18. Five launchers reviewed - and what a mature one does that we do not (2026-12-13)

All five solve our problem (a GUI over llama-server) with different levels of ambition.

| Project | Stars | Stack | One-line verdict |
|---|---:|---|---|
| **ggml-org/Llama-Windows** (official) | 654 | C#/WinUI 3 | Windows tray app; the reference for "memory-bounded multi-model serving" |
| **dadwritestech/LlamaForge** | 134 | Python, MIT | dashboard over llama.cpp's **router API**; deliberately does not pin ctx/ngl/split and lets `--fit` size them |
| **pytraveler/Corrallama** | 88 | C#, MIT | profiles, build updates, HF downloads, **benchmarks and automatic parameter tuning** |
| **Quartermaster-Labs/Quartermaster** | 38 | Go, MIT | the closest sibling to EngineBay: computes per-model flags from the GGUF, plans the load, hot-swaps behind one OpenAI+Anthropic API, **uses Strata for MoE bigger than VRAM** |
| **SolaryKryptic/llama-launcher** | 18 | Python | stale (Oct 15) but has a **Bayesian (Optuna TPE) auto-optimiser** with PPL gating |

### The ideas worth taking

1. **Per-architecture KV math, not one formula** (Quartermaster). Cache cost is priced per
   architecture: Gemma's sliding window, the recurrent/hybrid layers of Qwen3.5/3.6, LFM2,
   GQA layouts, full-attention intervals. We currently use measured numbers per preset, which is
   accurate for those presets and useless for a new model.
2. **`--n-cpu-moe` derived from the model's own expert byte fraction** (Quartermaster), instead
   of guessing a layer count. Our ladders took an evening per model; this would start from a
   computed value and let us verify, not hunt.
3. **Compute buffer and vision tower in the budget** (Quartermaster). "The compute buffer is the
   one large-vocab models silently spill on", and the vision tower is charged at the largest image
   it can be handed. Our guard estimates file size + a fixed buffer - that is the gap where our
   600 MB rule comes from.
4. **Every computed value editable, command line two-way synced, unmodelled flags preserved
   verbatim** (Quartermaster). That is the honest version of a flag UI: the fields are a view over
   the argv, not a replacement.
5. **Context picker with a memory estimate per option, remembered per model** (official
   Llama-Windows). The cheapest useful version of the fit planner: each ctx option shows what it
   will cost before you pick it.
6. **Memory-bounded multi-model serving: keep models loaded while they fit, 1 GiB safety margin,
   LRU eviction** (official Llama-Windows). Our launcher is one-model-at-a-time with ports; this is
   the scheduler we sketched in AGENTS.md ("admission vs shed ceilings must differ") and they ship
   it with a 1 GiB margin.
7. **Live VRAM from the platform (D3DKMT + PDH on Windows, for NVIDIA/AMD/Intel), never from a
   vendor tool** (Quartermaster). `engine_diag.vram` already uses PDH+DXGI; D3DKMT would add AMD.
8. **Bayesian auto-optimiser with PPL validation** (llama-launcher). Optuna TPE over threads,
   batches, fit, KV types, draft settings; trials that change cache type are gated by
   `llama-perplexity` against a baseline, and failures return finite penalties. This is our manual
   ladder plus a quality gate, automated - and it is the single biggest time saver on this list.
9. **Router keyed even on localhost, dashboard on 127.0.0.1 only** (LlamaForge). A localhost-only
   server is still reachable from a web page; ours would benefit from a key.
10. **Models in the Hugging Face cache, shared with llama.cpp** (Llama-Windows). Our library scans
    our own folders; also recognising the HF cache would find models the user already has.

### The Strata signal is now three independent products

Quartermaster ships Strata as a built-in backend for "MoE models bigger than your GPU", with
**Strata's own scheduling switched off** so the launcher owns the card, and **speed shortcuts that
change the answer disabled**. Its Qwen4 defaults are measured, not guessed: **256K context on a
24 GB card at about 100-130 tok/s**. Together with Unsloth (Studio) that is two production-grade
apps choosing Strata exactly where our pain is - not for dense models, where llama.cpp is fine.

That reframes our earlier removal: dropping Strata was right for the dense 27B, but for
Qwen4-class MoE on a 16 GB card the evidence now says llama.cpp is the fallback and Strata is what
people ship. A 24 GB figure of 100-130 tok/s at 256K suggests our 16 GB could see roughly 60-100
tok/s at 96-128K - three times our current 34.6 at 192K.

### What we do better (keep it)

- Measured, versioned presets with the reason written in the description, and a gate that enforces
  it (`test_preset_desc`).
- Long-context retrieval gates (needle 3/3) and a QA pack, not just speed.
- Documented failure modes with issue numbers (#33871, #33908, #33673) and the headroom law.

## 19. Strata: rejected on the project rule, not on speed (2026-12-13)

The project rule is explicit: an engine must run the GGUF **where it lies**, as it is. Strata does
not, and cannot by design - its engine reads a *pack* (`dense.bin` + `index.txt` with absolute
expert offsets) plus a trunk-view GGUF in its own layout (`block_count` 40, merged tensors split
apart) and the PLE table as its own shard. Even for its own four pinned Unsloth builds it stores a
`trunk_view` of 24.1 GB next to a 24.7 GB source file (its catalog says so).

So working around its converter meant writing a **second copy of the model in its format**:

| What we built for a 36.1 GB file | Size |
|---|---:|
| `trunk.gguf` (its layout, 40 blocks) | 20.0 GB |
| `ple.gguf` (the table, re-written as its own shard) | 13.1 GB |
| `pack/` (dense.bin, index, tokenizer) | 0.8 GB |
| **total** | **33.9 GB** |

That is the rule violation, and it is also the answer to "why is the cache as big as the model":
the engine does not consume a llama.cpp GGUF, it re-cuts one.

Measured while it was running (so the record is honest about both sides):

- load from the **SSD**: `loaded 18.16 GiB at 2.96 GiB/s`, ready in 29 s - versus **0.09 GiB/s**
  when the same files sat on the HDD, a 33x difference that confirms the storage rule;
- decode at 64K, `--kv q4_0`, expert cache 1200 -> 4000 slots: **23.87 / 24.18 t/s**, cache size
  changing nothing (the CPU pool is the limit: the engine prints `CPU expert kernels: AVX-2`, and
  this Haswell CPU has no AVX-512);
- our tuned llama.cpp on the same file and context: **38.65 t/s** at 64K, **40.17 t/s** at 128K.

Caveats that keep this from being a verdict on Strata's speed in general: we ran it **without a
drafter** (its published numbers rely on MTP/DFlash2), without its autotune (cache size vs
context, prefill chunk, prompt CPU share, PCIe fraction), and on a CPU that puts it on its slow
expert kernel path. For a model whose experts genuinely exceed VRAM (Q6 at 53 GB, or 125B-class
MoE) its adaptive residency may well beat llama.cpp's static `--n-cpu-moe` split. That question
stays open - but it cannot be answered inside this project while the engine needs its own copy
of every model.

**Decision: Strata is out of EngineBay.** The converter, the `iq_pack` patch and the protocol
benchmark were used to obtain the numbers above and then deleted together with the engine bundle;
the pipeline and its pitfalls are recorded here, which is what matters if the engine ever grows a
native path for arbitrary GGUFs.

### Cleanup, same session

| Removed | Size |
|---|---:|
| Strata cache on the SSD (`G:\strata-cache`) | 33.9 GB |
| Two forgotten Strata bundles in `scripts/_research_repos` (`_strata30`, `_strata`) | 2.26 GB |
| Unused llama.cpp builds (b9873, b10894, b11541) and beellama `preview-v0.5.0` | 3.16 GB |
| beellama `build/` (compile artifacts) and `models/` (vocab test files) | 0.83 GB |
| Empty temp dirs (`tmpdhv_ldku`, `tmpxntgzzj`) and an empty `strata/` | ~0 |

Project directory: **15.05 GB -> 9.69 GB**. What remains is the engine binaries themselves
(llama.cpp x4, beellama x3, ik_llama x1 = 7.2 GB), the venv (0.24), the research notes (0.9) and
a `vllm_research` clone (0.26). This is a multi-engine launcher: the builds are the bulk, and each
one is re-downloadable from the GUI.

## 20. seppia v0.6.4 on our own Q4_K_M: the first engine that beats llama.cpp (2026-12-13)

Official Windows build `seppia-windows-x86_64-cu134.zip` (v0.6.4, 2026-12-09, 547 MB), unpacked
to `seppia/versions/v0.6.4/`. Command, on the very file we use for llama.cpp - **no conversion,
Rule 0 satisfied**:

```
seppia.exe serve <Qwen4-35B-A3B-Q4_K_M.gguf> --quant kv=seal2 --embed-host on \
  --ctx 131072|262144 --vram-budget 16gb --drafter none --port 8111
```

| Config | decode (250 tok, 2 runs) | prefill 4.2K | prefill deep | free VRAM | needle |
|---|---:|---:|---:|---:|---|
| llama.cpp b13171, 128K preset | **40.17** | 891 | 1373 (24.5K) | 745 MB | 3/3 @ 84.7K (1146 t/s) |
| **seppia, 128K** | **70.56** (67.14 / 73.99) | 1234 | **2286 (24.5K)** | 1006-1122 MB | **3/3 @ 84.7K (2153 t/s, 39.3 s)** |
| **seppia, 256K** | **68.11** (64.77 / 71.45) | 1236 | **2364 (48.9K, 20.7 s)** | 1002-1118 MB | **3/3 @ 169.4K (2176 t/s, 77.8 s)** |

So on the same weights, same 16 GB card: **+76 % decode, +57-72 % prefill, and a 256K context
that llama.cpp cannot offer at safe headroom at any speed** (its 256K attempt was 29-31 t/s with
24 CPU layers). Ready time 24 s, which is faster than our llama.cpp load as well.

Why it is legitimate under Rule 0: seppia reads the GGUF in place. `--embed-host` keeps the
20.5B PLE table in host RAM at 0 GiB VRAM (the same idea we implement with
`-ot per_layer_token_embd=CPU`, built in), `--quant kv=seal2` is 2-bit trellis KV (their
SealKV), `--vram-budget 16gb` sizes the expert LRU, and the drafter is optional
(`--drafter none` here, so these numbers are WITHOUT speculative decoding).

Caveats to keep:

- `kv=seal2` is 2-bit KV; the needle gate passes at 65 % of both contexts, but a full QA pack on
  a long document is still owed before we call the quality equal to q8_0 KV.
- One file, one engine version, two runs each. The two runs differ by ~7-10 % (67.1/74.0,
  64.8/71.5) - consistent with our own noise band.
- No drafter yet: seppia supports `--drafter mtp|dflash2|dspark`, and its published numbers lean
  on them. Our file's in-file MTP head is the 7 MB stub, so a real drafter needs the official
  sidecar.
- 256K costs 1.8 GB of "parking" and still leaves ~1.0 GB free, so it passes our 600 MB rule.

Next: integrate as engine E1 (versions dir + `ENGINES` entry + preset at 256K), then try the
official MTP sidecar, then E2 atomic-engine.

### Verification completed the same evening

| Check | Result |
|---|---|
| needle at 37.7K / 103.5K / 169.4K tokens (256K config) | **3/3 at every depth**, prefill 1813 / 2166 / 2186 t/s |
| QA pack (math, code-compile, MCQ) | **26/26** (10/10, 6/6, 10/10) - better than the llama.cpp run's 25/26 |
| determinism at temp 0, same prompt twice | identical |
| looping answers | 0 |
| drafter `mtp` with the in-file 7 MB stub | 74.38 t/s (68.44/80.31) |
| drafter `mtp` with the official `mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.01 GB) | 74.42 t/s (67.94/80.91) |
| no drafter | 70.56 t/s (67.14/73.99), 1.0-1.1 GB free |

The two drafter arms land on the same number inside our +/-8% noise, so MTP buys ~5% and costs
~0.3 GB of headroom: **ship `--drafter none`**. The acceptance counter in seppia's own perf line
read `accept=1.04/rnd`, i.e. the draft head barely extends a window on this file.

**Architecture limit, measured:** the dense Qwen3.8-27B (`qwen35`) is refused at load -
`unsupported architecture 'qwen35'`. seppia reads any GGUF but implements only `qwen4exp` and
`inkling2_loop`. That is a capability boundary, not a Rule 0 violation (no conversion, no
copy), and the launcher now enforces it: `ENGINES["seppia"]["supported_arch"]` plus
`engine_arch_supported()` checked before launch, with a dialog instead of a crash.

## 21. atomic-engine measured: reads GGUF in place, but slower and without HTTP (2026-12-14)

`AtomicBot-ai/atomic-engine` v0.1.66 (release `atomic-v0.1.66-r5`, 2026-12-09) ships one
self-contained Windows CUDA 13 zip: `strata-poly.exe` (176 MB) + `cublas(64|Lt64)_13.dll`,
`engine-component.json` (id `strata-engine`, archs sm_75/86/89/120, min driver 580.65).

**It passes Rule 0.** Usage is `strata-poly --model FILE.gguf (--serve | --tokens ...)`: our
`lmstudio` Q4_K_M runs **in place**, no conversion, no derived copy. Load 8-36 s depending on
context, and it keeps **6272 of 10496 routed experts in VRAM (11.1 GiB)** on our 16 GB card.

What it does well: its embedded MTP **actually drafts** - acceptance 101/106 at 8K, 105/130 at
128K, 76/93 at 256K - which neither llama.cpp nor seppia achieves on this file (our in-file MTP
head is a 7 MB stub). Automatic BasinKV INT8/QSA, FATTN/FDEC kernels, Horizon batching, adaptive
VRAM and a built-in expert profile are all on by default.

Measured decode (our Q4_K_M, short prompt, 250 generated tokens, same protocol as the others):

| Engine | 8K | 128K | 256K | HTTP |
|---|---:|---:|---:|---|
| **atomic-engine** | 34.5 | **28.2** | **25.8** | **no** |
| seppia v0.6.4 | - | **70.56** | **68.11** | yes |
| llama.cpp b13171 | - | 40.17 | - | yes |

Two blockers, both independent of speed:
1. **No HTTP listener.** `--serve` is a stdio line protocol (`READY <ctx> stop`, `GEN <n> <opts>
   <ids>`, `DONE ...`, `T <id>` lines). netstat shows zero sockets for the process; the repo's
   docs say the management channel is owner-local IPC with "no HTTP listener", and the OpenAI/
   Anthropic seams live in the Atomic Chat Node host. Our launcher needs an HTTP engine, so
   integrating it would mean writing and maintaining a bridge process.
2. **It only takes token IDs** (`--tokens ID,ID,...`), so any bridge would also have to own a
   tokenizer - and the protocol's input is capped at 64 KiB, which rules out handing it a large
   prompt in one line.

**Verdict: not integrated.** It passes the file rule (worth recording - it proves a Strata-lineage
engine *can* read GGUFs in place), but it is the slowest of the three on this box and costs a
bridge plus a tokenizer. Kept as a watch item: if a later build grows an HTTP mode, the first
thing to re-measure is 8K-128K decode against seppia.

### Correction, same day: the first atomic numbers were defaults, not their recipe

I measured `strata-poly --serve --max-context N` and nothing else. Their documentation prescribes
more, and it matters:

- the README's engine example is `strata-poly --serve --model <gguf> --max-context 33792`;
- `--qwen4-cuda-fast` selects the Qwen4 family and requests the embedded MTP;
- their own HTTP flow is `terminal/serve/server.py` (Python, in the repo) on **127.0.0.1:8080**,
  started by the setup wrappers (`START-HERE.bat --family qwen4-poly --model AD-IQ2_XS --context
  33792 --yes`), and their bench client requires the **pack's tokenizer directory** plus server
  and engine logs;
- their primary target is a **2-bit PLE pack** (`AD-IQ2_XS-PLE`) on **8-12 GB** cards - the
  "up to 3x faster than llama.cpp" claim lives on that hardware and those quants, not on our
  16 GB card with a 4-bit single-file GGUF.

Re-measured with their flag (same short prompt, 250 generated tokens):

| Config (our Q4_K_M) | 33K | 128K |
|---|---:|---:|
| defaults | - | 28.2 |
| **`--qwen4-cuda-fast`** | **37.3** | **36.6** |
| `--qwen4-cuda-fast --vram-reserve-mib 256` | - | 33.7 |
| `--qwen4-cuda-fast --threads 5` | - | 36.0 |

For comparison on the same file and context: llama.cpp b13171 **40.17**, seppia v0.6.4 **70.56**.
So the honest standing is "closest of the three to llama.cpp, still last", not the 28.2 first
reported. Caveat kept in the verdict: their HTTP server and benchmark protocol were **not**
exercised (it needs their tokenizer/pack layout), so a fully canonical run could differ - but the
release still ships no HTTP listener, which is what blocks launcher integration.

**Decision and cleanup (2026-12-14, user):** the project is dropped as a class, not only for this
box. Its pitch is reachable only through low quants, short contexts and approximate attention -
capability on paper, not quality. Removed `atomic-engine/` (0.67 GB of binaries) and its
`.gitignore` rule; kept the research extracts next to this section (`_atomic_README.md`,
`_atomic_BENCHMARK_PROTOCOL.md`, `_atomic_MANAGEMENT_PROTOCOL.md`, `_atomic_SPLIT_SERVE.md`,
`_atomic_bench_server.py`) so the numbers above stay checkable. Do not re-download to re-measure
without a new reason: correctness first, claims after.

## 22. Two 2026-12 candidates: Betelgeuse (near miss on this card) and Basalt (not this box) (2026-12-14)

Both repositories were read, their release artifacts inspected, and Betelgeuse was actually run here.
Verdicts use the three admission criteria in AGENTS.md (Windows availability, a capability the current
engines lack, launcher manageability) plus Rule 0.

### Betelgeuse-AI/Betelgeuse v0.10.0 (MIT, C++ llama.cpp fork, ~726 stars)

**What it adds on paper:** a llama.cpp fork for out-of-core MoE - host-backed **BasinKV** NVFP4 KV at
up to 512K on a 12 GB card, phase-aware prefill, MoE expert cache, optional DFlash2/Sagittarius-A
drafters, native Inkling from Safetensors (Linux only). Windows package:
`betelgeuse-0.10.0-windows-x86_64-cuda13.zip`, 469 MB, GGUF only.

**Measured here (RTX 4070 Ti SUPER, sm_89, driver 610.62, 64 GB RAM):**

| Test | Result |
|---|---|
| `bel-server --version` on sm_89 | 0.10.0 runs; the sm_86-only SASS still executes (PTX forward compatibility on the plain CUDA path) |
| Inkling 2 Mini GGUF, 64K, same preset as llama.cpp | **45.06 t/s** decode (43.95-45.23 over 6x256), prefill **576.7 t/s** at 9053 tok, QA **24/26**, template 6867 chars; llama.cpp b13171 on the same file: 39.10 / 806.6 / 24/26 |
| Qwen4 512K BasinKV (`-ctk nvfp4 --kv-host-mib 3072 --moe-cache-mib 2560`) | **FAILS**: `BEL_QSA_HOST_MIB requires a CUDA backend with tiled QSA support` |
| Qwen4 128K GPU-resident NVFP4 | same QSA error (the tiled-QSA kernels are absent from the sm_86 build) |
| Qwen4 128K legacy (`-cmoe`, q8_0 KV, expert cache) | 27.04 t/s decode / 373 t/s prefill - far below llama.cpp b13171 (53.4) and seppia (70.6) |

The release is explicit that this is expected: `build-info.json` lists
`supported_gpu_architectures: ["sm_86"]`, and v0.9.0 notes say "Windows release binaries support GGUF
and are compile-tested. Their runtime performance has not been measured on a Windows GPU." Its
differentiator (host-backed 512K KV) needs the arch-specific tiled-QSA kernels this package does not
contain.

**Decision: NOT integrated today.** It fails criterion (b) on this card - the capability that would
justify a fifth engine is unreachable with the shipped binary - and its fallback GGUF path is slower
than our engines on Qwen4 while giving only +15% decode for Inkling at -28% prefill on an officially
compile-tested-only Windows build. A source build for sm_89 is the only route; the repository metadata
is ~390 GB and a CUDA build on this 6-core box is hours, so it is not a "today" integration. Re-open
if an Ada/sm_89 Windows build ships; then validate 512K BasinKV and the Inkling/needle gates. Package
and logs were deleted after the run.

### jesdga95/basalt v0.7.3 (MIT, C++, ~6.9k stars) and orex2121/Basalt-Easy

- **Hardware:** Basalt requires an **NVIDIA Blackwell GPU (sm_120)**; its platforms doc says every
  path and architecture is Blackwell-only except one older multi-GPU peer tier. Our card is Ada
  sm_89, so it cannot run (fails criterion (a)).
- **Rule 0:** it serves a **`.basalt` pack** built from GGUF/Safetensors by
  `tools/convert/convert.py` - weights, tokenizer, chat template, drafters and vision projector in
  one derived file. That is the required derived copy Rule 0 forbids (the Strata class), independent
  of hardware.
- **Basalt-Easy** is a portable Windows installer/launcher (Python settings UI + per-model BATs) for
  Basalt, not an engine; it inherits both constraints and adds a wrapper layer.

**Decision: rejected for this box and for the project rule (hardware + Rule 0).** Nothing installed;
only repo metadata and docs were read.

Sources: the three GitHub READMEs, `docs/models.md`/`docs/platforms.md`/`docs/model-file.md`, release
`build-info.json` and v0.9.0/v0.10.0 release notes, plus the measured runs above.

## 23. Model scout 2026-12-20: Muse Glimmer 1.5 vs Qwen3.8-27B, and Mistral 5 Nano (NemoChonk)

Corrected after the first draft: "Unsloth recommends 17 GB+" is a safe generic figure, not a hard
limit, and below-Q4 quants are out of scope for us by rule. Real 16 GB reports exist and change the
conclusion for Muse Glimmer 1.5.

### Muse Glimmer 1.5 (Meta, 2026-12-18; Apache 2.0) - dense 30B, not an MoE

Facts: 30B dense, native multimodal (text/image/video), 1M+ context, reasoning effort
low/high/xhigh (default xhigh), hybrid attention 13 full layers + 39 SWA-2048 (FP16 KV ~1.6 GiB at
128K, ~13 GiB at 1M), sampling temp 1.0 / top_p 0.95 / top_k 64. GGUF path only needs llama.cpp.
**Comparator is Qwen3.8-27B** (our dense flagship, 35.9 t/s @ 96K on ik_llama, gates passed), not
Qwen4 MoE. Qwen3.8-27B is also Apache 2.0, also native vision (images and video), 262K native
context extensible to 1M, hybrid Gated DeltaNet. So multimodality/vision is NOT a Muse advantage.

**Real 16 GB runs (not generic calculators):**
- RTX 5080 16 GB owner (noMasGPUs, 50-round tuning, `Muse-Glimmer-1.5-30B-CoffeyRoast-GGUF`, README):
  **Unsloth UD-Q4_K_XL** - 13.90 GiB GPU weights after offloading the Q8_0 token embedding to host
  RAM (`-ot "^token_embd\.weight=CPU"` / `-lm none`), **15,432 MiB live VRAM at 64K + vision**, no
  DFlash, **53.3 t/s decode**, 12/12 of his unit-test coding tasks, KLD 0.131 vs Q8. Meta's own
  INT4-Q4_K is the same 13.90 GiB and ~51.7 t/s. The 15.69 GB file size is the on-disk size; the
  0.70 GiB embedding lives on the host, which is why 64K fits a 16 GB card.
- **RTX 4070 Ti SUPER 16 GB** (Hassan Horbane, X, 19.12): `Muse-Glimmer-1.5-30B-INT4-Q4_K` +
  **DFlash enabled**, **43.6 t/s average decode**. Context and exact command were not posted
  (commenters asked); treat as an existence proof for Q4 + DFlash on our exact GPU, not a benchmark.
- File sizes at the Q4 floor: Meta INT4 Q4_K / Unsloth UD-Q4_K_XL = 15.69 GB (14.61 GiB);
  lmstudio-community INT4-Q4_K = 15.686 GB. DFlash-2 for 1.5 is ~1.6-1.9 GB (1.75 GiB NVFP4 or
  1.88 GB INT4-Q4_K). The enthusiast's own 11.6-11.9 GiB 16 GB editions (CoffeyRoast Espresso /
  Lungo / Universal / ColdBrew) reach 256K/1M and 120-260 t/s with DFlash, but they use Q3_K on
  most FFN tensors and NVFP4 - **below the Q4 floor, not considered**.
- Engine requirement: llama.cpp PR #35153 (Muse 1.5 vision/video, merged 2026-12-18 21:20 UTC) is
  in nightlies after that; PR #35154 (SWA KV cache types) is still open. Our b13171 is commit
  88405c1af of 2026-12-10, so update to b13531 (2026-12-20) before any test.

**Benchmarks vs Qwen3.8-27B:**
- For **1.0**, independent data is unambiguous: llm-stats has Qwen3.8-27B ahead 8/8 shared
  benchmarks (SWE-Bench Pro, Terminal-Bench 2.1, GPQA, HLE, IFBench, OSWorld, OmniDocBench,
  CharXiv-R; score 42.1 vs 33.9). An in-house agent eval on an RTX 5090 (wesionary, 15.10) got
  equal pass counts but Muse 1.0 took ~2.2x longer on coding and ~1.2x on general tasks, used
  10-20% more steps/tokens, and was inconsistent on an honesty task.
- Qwen3.8-27B independent/official numbers: AA Intelligence Index 52 at xhigh (AA v4.1.1, Aug 2026;
  do not compare directly with Muse 1.5's 31 on the current AA page - different index version),
  Terminal-Bench 4.1 5.6%, Terminal-Bench 2.1 79.8%, GPQA 90.5%, HLE 33.9%, DeepSWE 1.1 42.2,
  SWE-bench Pro 61.7, AA-LCR 82.0%.
- Meta's 1.5 numbers (vendor, harness not identical): **Terminal-Bench 4.1 34.9**, **DeepSWE v1.1
  74.1** (1.0 was 4.4), AutomationBench 65.0 (1.0: 6.8), AA index 31 (xhigh) with 74.5k output
  tokens/task (median 87.7k). If they hold, 1.5 beats Qwen3.8-27B clearly on the agentic coding
  boards that Qwen itself scores poorly on; llmbenchmark.ai (20.12) says no benchmark has tested
  both yet, so it is unverified.

**Verdict:** the barrier was not VRAM - Q4 fits 16 GB at 64K with the embedding offload. The real
question is the user's bar: does it beat Qwen3.8-27B in anything? Candidate wins are (a) agentic
coding per vendor numbers, (b) decode speed (43.6 t/s on exactly our GPU with DFlash vs 35.9 on
Qwen at 96K; 53 t/s on a 5080 without DFlash) and token efficiency. Qwen still wins broad
knowledge/reasoning and is already deployed with gates. Not downloaded; a test only makes sense
if we want to challenge Qwen3.8-27B on coding/speed, with b13531 + Q4 + host embedding, at 64K,
then QA + needle + head-to-head on our own tasks.

### Mistral 5 Nano / NemoChonk-Nano-95B-A7B (Mistral + NVIDIA, 2026-12-17; preview)

95.2B total, 6.7B active MoE (512 experts, 10+1 active, 72 layers, 1 KV head, MLA + 32 Gated
DeltaProduct layers, MXFP4+FP8, MTP-3, vision), 1M context, reasoning low/high/max, sampling
1.0/1.0/0.005 min_p. License: Mistral Ecosystem Open-Weight 5 (modified MIT; limits for large
hosters/companies, free otherwise). Unsloth GGUFs: **Q4_K_XL 53.38 GB** (98.28% top-1, KLD 0.0016),
Q8_K_XL 58.02 GB lossless; memory guide 64 GB for Q4. **At our Q4 floor it is 53.4 GB - fits 64 GB
RAM on paper, not 16 GB VRAM.**
- llama.cpp PR #35028 merged 2026-12-17 22:02 UTC; per AtomicChat / llama.cpp-bc250 it needs a
  build >= b13358. Our b13171 is 12-10 (commit 88405c1af); stable v1.2.0 is 12-16. Nightly b13531
  (12-20) has it.
- `chonk.cpp` (V3sr, MIT, Windows CUDA12.8/Vulkan binaries + install.ps1): pinned llama.cpp with
  expert cache/prefetch + MTP-2. Its 16 GB tier (RTX A4000, 64 GB+ RAM, **16K context**) runs the
  49.72 GiB Q8_0-MXFP4 (53.4 GB, same footprint as Q4_K_XL) at **54.4 t/s decode / 1185 t/s prefill**;
  24 GB tier (3090) 108.2 t/s at 16-32K; 32/48 GB 16-32K; only 96 GB full VRAM. The 16K figure is
  the documented tested tier, not a proven ceiling: KV is tiny on this model (1 KV head, 32
  recurrent layers) and 64 GB RAM is the requirement, so 64K on 16 GB is untested and worth a
  direct test rather than being dismissed on the tier table.
- Controlled same-host claim: 2.3-2.5x over stock llama.cpp (not 3.5x, which is vs a basic setup);
  stock `--moe-cache-fit` already captures part (Qwen4 35B on A4000 16 GB: 115.9/131.9 t/s vs
  111.5/125.4 stock). Nowrap: plausible, not independently reproduced, all numbers author's own
  receipts. `curl | bash` on Linux; on Windows read `install.ps1` first.
- Reddit: main thread 1yn4xut (534 pts, 114 comments, 12-17) is mostly hype/memes/name jokes and
  a parody magnet release; real bits are a metadata dump (1M ctx, 512 experts, 1 KV head,
  MXFP4+FP8, MTP-3, vision), "no engine support in vLLM/SGLang/llama.cpp at launch" (later PR
  #35028, PR to antirez/ds4), AA index 35.7 Nano vs 40.4 Flash, and "95B-A7B is great for M5 Max /
  Strix Halo / 64+12-16 GB owners". No substantive hands-on Reddit review of Nano yet (3 days old);
  no Reddit report of 16 GB at 64K.

**Fit:** on 16 GB VRAM + 64 GB RAM, Q4 (53.4 GB) is the only in-scope quant and it fits host RAM.
Speed at 16K is proven (54 t/s on A4000); 64K is the open question - KV math says plausible, the
tier table says 16K, and no one has published 64K on 16 GB. Test candidates: (1) update llama.cpp
to b13531, run Q4_K_XL at 16K first; (2) chonk.cpp with `--ctx 65536` on 16 GB, watch expert cache
vs VRAM; (3) if 64K works at >25-30 t/s with QA/needle pass, Nano becomes a genuine step up in
quality over Qwen4/Inkling for this card - otherwise it is a 16K quality reference.

### Sources
Meta blog/model card/AA; Unsloth docs (Muse, NemoChonk); Mistral news/HF card; Hugging Face trees
(noMasGPUs, lmstudio-community, bartowski, AtomicChat, meta-models); X @hassanhorbane (4070 Ti
Super); Reddit threads 1vkm42m, 1vkgsum, 1vku03t (Muse 1.0), 1yn4xut (NemoChonk), 1yo6cp1 (title
only, archive lag); llama.cpp PRs #35028, #35153, #35154; wesionary RTX 5090 agent eval; llm-stats
1.0 comparison; llmbenchmark 1.5-vs-Qwen page; Qwen3.8-27B card + AA page; chonk.cpp README/Nowrap;
runaihome 30B VRAM guide (1.0, 24 GB tier).

## 24. Muse Glimmer 1.5 Q4 on our 16 GB card (2026-12-20, measured)

Files: `G:\Ai\Models\Muse-Glimmer-1.5\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (14.61 GiB,
`Q4_K_S`, arch `muse-glimmer`, 52 dense blocks), `dflash-...-INT4-Q4_K.gguf` (1.75 GiB),
`mmproj-...-INT4.gguf` (1.55 GiB, Q4_1). Engine: fresh llama.cpp **b13531** (1.2.0-dev, 20.12,
has #35153 Muse 1.5 vision; installed to `llama.cpp/versions/b13531-cuda-13.5`). Docs cache:
`Docs/New` (Reddit threads + Gemma 4 LiteRT blog).

**Working launch (64K/128K, ~36 t/s):**
`llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -c 131072 -np 1 -ngl 99 -fa on -t 5 -tb 6
-b 2048 -ub 512 -ctk q4_0 -ctv q4_0 -ot "^token_embd\.weight=CPU" -lm none --jinja
--reasoning-effort low --host 127.0.0.1 --port 8180 --no-webui` (+ `--mmproj ... --no-mmproj-offload
--image-max-tokens 4096` for vision).

| Test (RTX 4070 Ti SUPER 16 GB) | Result |
|---|---|
| load -> /health | 8-17 s; launcher sees the build |
| decode 6x256, temp 0, effort low, 64K | **35.62** (q8/q4) / **36.26** (q8/q8) / **36.24** (q4/q4) / free 650 MB (q4/q4) |
| 96K / 128K, q4_0 kv, effort low | **36.15 / 36.14 t/s**, free 476 / 399 MB, shared ~1.1 GB |
| prefill (4.4K prompt) | 1625-1825 t/s; at 128K ctx, 22.9K prompt 1506 t/s |
| QA gate (26 tasks) | **26/26** (math 10/10, code 6/6, mcq 10/10), deterministic temp 0, 0 loops |
| needle 64K (11.5K prompt) | **3/3**, 9.0 s, 1279 t/s prefill |
| needle 128K (22.9K prompt) | **3/3**, 15.2 s, 1506 t/s prefill |
| tools / reasoning effort | `get_weather` -> `{"city":"Paris"}`; low and xhigh both accepted (xhigh reasoning 255 chars vs 78) |
| vision (mmproj CPU) | OCR `HELLO42` correct; 595 image tokens at 4096 cap; **~90 s per image on CPU** (VRAM has no room for mmproj) |
| f16 KV at 64K | spills: free 105 MB, shared 1.3 GB -> 10.6 t/s decode, 15.8 t/s prefill. Do not use f16 KV here |
| q8_0 K + q4_0 V | works but llama.cpp warns no FA vector kernel for q8_0-q4_0 (converts to f16, slow): 35.62 t/s |
| DFlash draft at 64K | **does not fit**: even -ngld 0 + q4 draft KV -> free 107-242 MB, shared 2.8 GB, 5.0 t/s. Without draft 36.2. (The X report of 43.6 t/s on this GPU used a different context/tuning setup.) |

**Comparison with Qwen3.8-27B on the same box** (preset desc: stable ceiling 88K at 33.4-34.7 t/s;
96K leaves 39-193 MB and 4/10 runs fall into -22%; 128K 32.1 t/s per the 96K dense study):
Muse holds **36.1 t/s at 128K with 399 MB free** and 36.2 at 64K with 650 MB free, so it wins on
speed at large context and headroom; at 88-96K it is parity (36.1 vs 33.4-35.9). QA/needle parity
(26/26, 3/3). Both are dense Apache-2.0 models and both are vision-language (Qwen3.8-27B has a
native vision encoder too; our Qwen preset does not ship its mmproj). Quality on agentic coding is
the open question: `Docs/New` has a 19-task bug-hunter eval on a 3090 where Muse 1.5 Q4 + DFlash
scores **18/19 (94.7%)** vs Qwen3.8-27B Q4 15/19 (78.9%) and ~221 vs 64 t/s, and a Q4_K_XL thread
praising it over Qwen4 while another user in the same thread reports poor results - mixed, and
not our own harness. Next: if a preset is wanted, add `Muse Glimmer 1.5 (Q4)` with the launch
above, then run QA + needle + an agentic A/B against Qwen3.8-27B at 128K before choosing a daily
driver.

**Docs/New highlights:** the two best threads are `reddit_com__muse_glimmer_15_30b_q4kxl_thoughts`
(Q4_K_XL on a 24 GB card, 262K + DFlash + mmproj offloaded at ~20 GB VRAM; OP prefers it to Qwen4
on a 6-month web project but loses 25-45% t/s; replies: use f16 KV, no mmap/lazy, reasoning effort
in the harness, INT4 KV needs PR #35154, ngram draft is free) and
`reddit_com__xmas_drops_inkling2mini_qwen435b_nemochonknano_mus` (bug-hunter table above; 4070 Ti
Super X post; 2x3090 update to b13531 gave ~100 t/s, 70% fewer tokens than Qwen). The
`chonk_nano_vs_glimmer_15_vs_qwen4_35b` thread (5090+4090) has Chonk Nano most reliable on a
multi-hour Blender harness (2.5 h vs Muse 4 h 15, Qwen4 1.5 h with broken output), and a 5070 Ti
16 GB user running Mistral 5 Nano MXFP4 (59.2 GB) on Basalt 0.10 at 256K+vision (80-90 t/s,
patched vision encoder) - but Basalt is Blackwell-only. The Qwen3.8-27B thread is a 5060 Ti 16 GB
Q3_K_XL setup at 73K with q4_1 KV and MTP; the Gemma 4 LiteRT blog is about a 1.6x/1.4x
TensorRT-RTX backend on a 5080 at 64K (separate format, not evaluated).

**Control on the same build, 2026-12-20 (retracts the speed win above).** The earlier Qwen numbers (35.9 t/s @96K, 32.1 @128K) were ik_llama IQ4_KT measurements, not this build. Same harness, cold ~1.9-2K prompt, 6x256 temp 0, effort low, q4_0/q4_0 KV, 64K:
| Model | Build | Batch | Decode t/s | Prefill t/s (tokens) | free / shared MB |
|---|---|---|---:|---:|---:|
| Qwen3.8-27B IQ4_XS-pure | b13531 | -b 1024 -ub 256 | **37.39** | 1157.7 (1873) | 702 / 242 |
| Qwen3.8-27B IQ4_XS-pure | b13171 | -b 1024 -ub 256 | 36.88 | 1304.6 (1873) | 683 / 247 |
| Muse 1.5 Q4 | b13531 | -b 1024 -ub 256 | 34.51 | **1451.8** (1973) | 638 / 997 |
| Muse 1.5 Q4 | b13531 | -b 2048 -ub 512 | 36.24 | 1825.1 (4370) | 650 / 974 |
The b13171 -> b13531 delta for Qwen is +1.4% decode (noise) and -11% prefill; the new build is not why Muse looked fast. At matched settings Qwen is ~8% faster in decode; even against Muse's best batch Qwen is ~3% faster. Muse's demonstrated runtime wins are cold ~2K prefill (~+25%, 1452 vs 1158) and flat 36.15/36.14 t/s at 96K/128K, but those long-context runs have only 476/399 MB free - below our 600 MB clean-comparison rule, so they are capability evidence, not a clean win (Qwen upstream at 96K is known to leave 39-193 MB and swing; 128K does not fit upstream). Do not use the earlier 'Muse is faster at 64K/128K' claim; quality/agentic A/B is still open.

## 25. Muse Glimmer 1.5 preset tuning and adoption (2026-12-20)

**Preset added to `launcher_presets.json`: `Muse Glimmer 1.5 30B (Q4)`**, host 127.0.0.1, port 8080
(dense port, same as the other dense presets), engine llama.cpp b13531. Params:
`-c 65536 -np 1 -ngl 99 -fa on -t 5 -tb 6 -b 1024 -ub 256 -ctk q8_0 -ctv q4_0 -ot
"^token_embd\.weight=CPU" --jinja --spec-type ngram-mod --reasoning-effort low --temp 1.0 --min-p 0.01
--top-p 0.95 --top-k 64 --repeat-penalty 1.0 --presence-penalty 0.0 --no-mmproj-offload`.
Model: `G:\Ai\Models\Muse-Glimmer-1.5\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (14.61 GiB, Q4_K_S).
Sidecars in the same folder for later: `dflash-...INT4-Q4_K.gguf` (not usable at 64K on 16 GB) and
`mmproj-...INT4.gguf` (vision, path has to be added at launch; presets never store paths).

**Parameter sweep (RTX 4070 Ti SUPER 16 GB, 64K unless stated, q4_0/q4_0 KV in the grid, cold prefill,
6x256 decode median, temp 0, effort low):**

| Config | Decode t/s | Prefill t/s @tokens | free / shared MB |
|---|---:|---:|---:|
| Stage 1: `-b/-ub` 8 pairs at 64K, 2K prompt | 34.24-35.03 (flat) | 1513-1655; ub256=1513-1541, ub512=1604-1655, ub1024=1617-1638 | ub1024 drops to 297-425; b2048/u512 662, b1024/u256 666 |
| A `b1024/u256` two interleaved rounds, 4.18K prompt | 34.69 / 35.00 | 1656 / 1665 | 717 / 684 (shared ~1000) |
| B `b2048/u512` | 34.76 / 34.95 | 1778 / 1748 | 571 / 568 |
| C `b2048/u256` | 34.88 / 34.77 | 1644 / 1659 | 706 / 683 |
| D `b4096/u512` | 34.48 / 34.51 | 1731 / 1726 | 611 / 575 |
| A at 96K | 36.06-36.29 | 1701-1710 | 640-661 |
| A at 128K | 36.02-36.14 | 1681-1706 | 363-496 |
| B at 96K / 128K | 36.32 / 35.76-36.16 | 1753-1810 / 1740-1801 | 554 / 310-313 |

Batch size is speed-neutral within noise; bigger `-ub` buys ~6% prefill at the cost of VRAM headroom.
`-b 1024 -ub 256` is the safe optimum (A/C equivalent; A chosen, matches our dense qwen35 rule).
96K is borderline (free ~600 depending on desktop baseline), 128K is tight (<500); the preset ships
64K for >=600 MB headroom; the Context picker can move it up knowingly.

**Load mode:** dropping `-lm none` (default mmap/auto load) is the same decode speed, loads 1-2 s
slower, and cuts shared memory from ~1000 MB to ~260-290 MB: 64K, b1024/u256, default load, no ngram
= 36.17 / 35.97 / 36.05 / 36.11 / 35.84 / 35.85 (six runs; free 722-764). Preset uses default load.

**ngram-mod:** two interleaved rounds at 64K (default load, q4_0/q4_0): control 35.70 / 36.14 (prefill
1683), `--spec-type ngram-mod` 37.99 / 37.78 (prefill 1618 / 1580; samples climb from ~35.5 to 43
in later prompts). Exact speculative verification, data-dependent gain; included.

**KV determinism discovery (temp 0, QA DET_PROMPT twice/three times):**
- q4_0 K + q4_0 V: first repeat differs (runs 1 vs 2 differ, 2 vs 3 match) at low effort too, regardless
  of `-lm none`, min_p/repeat flags or ngram -> the `q4_0` **K** cache is the culprit. More free VRAM
  (~715 MB at 64K, default load) but fails the determinism gate.
- q8_0 K + q8_0 V: deterministic 3/3; 64K free ~485-500 MB (tight).
- **q8_0 K + q4_0 V: deterministic 4/4 at low (free 611-634 MB) -> chosen.** llama.cpp warns there is
  no FA vector kernel for q8_0-q4_0 and converts to f16; speed is still fine (~36-40 t/s). q8_0/q8_0
  with ngram once showed 51 t/s median (36-104 spread); not chosen because of <600 MB free.

**Reasoning effort and gates (final KV/ngram config, 64K):**
- `low`: QA **26/26** (math 10/10, code 6/6, mcq 10/10), deterministic `identical`, 0 loops; needle 3/3
  at 64K (11.5K prompt, 9.1 s, 1263 t/s prefill); tool call `get_weather("Paris")` works. **PASS.**
  QA at the earlier default xhigh run: 15/26, nondeterministic; `medium`: 17/26, nondeterministic;
  `high` determinism probe failed (three different truncated 120-token outputs). This is the
  harness's 120-500 token budgets meeting long reasoning, but also means default xhigh is not usable
  for small-budget requests -> preset carries `--reasoning-effort low`. Per-request override via
  `chat_template_kwargs` is possible, but higher levels did not pass our gates; test your workload.
- Final config speed (one run, 64K, default load, q8_0/q4_0, ngram-mod, low): 40.48 t/s median
  (samples 35.82 / 37.01 / 42.18 / 44.42 / 45.33 / 38.79), prefill 1690.4 t/s at 4180 tokens, free 611,
  shared 275. Baseline without ngram on this KV (earlier, b2048/u512, -lm none) 35.62 t/s.

**Still rejected:** f16 KV at 64K (spills: 10.6 t/s decode); DFlash-2 at 64K (even CPU draft:
free 107-242 MB, shared 2.8 GB, 5 t/s); q4_0/q4_0 KV (nondeterministic); medium/high/xhigh as
preset default. **Open:** agentic coding A/B against Qwen3.8-27B on our harness; vision works (OCR
`HELLO42`) but mmproj stays on CPU (~90 s per image) because VRAM has no room for it.

**Repo checks after the change:** `py_compile launcher.py` OK; `test_preset_desc.py` OK (20 presets,
tooltips wired); `test_library_e2e.py` ALL OK; `test_no_live_writes.py` OK (14 scripts, 0 live files
changed). `git diff --stat launcher_presets.json`: 1 file, 6 insertions. Not committed.

## 26. ESE v2.7.0 (xero00000/expert-streaming-engine) standalone on our Windows/sm_89 box (2026-12-20)

**Why:** Docs/New-2 pointed at ESE (Reddit v2.0.0 post). Repo is now v2.7.0 (published 2026-12-19, MIT,
32 stars, 4 forks, very active). It is a fork of ik_llama.cpp + llama.cpp with 3-tier MoE expert
streaming, FlashKV/TurboKV, CUDA graphs, SWA compression and day-one Muse 1.5 (v2.6.0) + NemoChonk
(v2.5.0). Official platform limits: Linux CPU + Linux CUDA (sm_75/sm_86) verified; **sm_89 Ada and
physical Windows NVIDIA inference are not qualified**. We tested at our own risk.

**Setup:** downloaded `ESE-Studio_2.7.0_windows-x64-setup.exe` (708 MB; SHA256
`d571566e...64be44` matches `SHA256SUMS-windows.txt`), extracted the NSIS payload with 7-Zip into
`_ese_extract` (no system install). `ese.exe` (PyInstaller) failed to unpack VCRUNTIME140.dll on this
box; `python ese doctor` / `python ese plan` work (stdlib launcher in `tools/ese.py`), and
`build/bin/llama-server.exe` (ESE 5058, commit 39b32e20, MSVC) runs with its bundled CUDA 12 DLLs.
`ese doctor` sees the RTX 4070 Ti SUPER, `server_cuda: true`. `ese plan` recognised all three model
files (Qwen3.8-27B trellis, Qwen3.8-27B IQ4_XS-pure, Muse 1.5 INT4-Q4_K). ESE server lacks
`--reasoning-effort` and `--no-webui`; default effort was passed as `--chat-template-kwargs
{"reasoning_effort":"low"}` (per-request kwargs also work). Params in tests: `-c ... -np 1 -ngl 99
-b 1024 -ub 256 -t 5 -tb 6 -fa on --jinja --reasoning auto` (Qwen) / `-fa on` + sampling (Muse).
Harness: cold prefill ~4.1K tokens, 6x256 decode (distinct prompts, temp 0, median), then QA +
needle 3/3 at 64K; freed VRAM waited to >=15 GB between runs.

| Model / config on ESE | ctx | load | decode t/s (6x256 median) | prefill t/s | free / shared MB | Gates |
|---|---:|---:|---:|---:|---:|---|
| **Qwen3.8-27B ik_llama trellis file** (`...i1-IQ4_KT-attn_qkv-IQ4_KS-MTP.gguf`, 13.96 GB), q4_0 KV | 64K | 10-16 s | **39.70** (39.66-39.76, 2 runs) | 1278-1282 | 958-971 / 219-237 | needle 3/3; QA **23/26** (math 10, code 6, mcq 7), deterministic identical, 0 loops; script `ok:true` |
| same trellis file | 96K | 10.7 s | **39.67** (39.59-39.70) | 1278 | 421 / 217 | not gated at 96K |
| Qwen3.8-27B IQ4_XS-pure, q4_0 KV | 64K | 15.7 s | **39.89** (39.83-39.97) | 1435 | 816 / 217 | needle 3/3; QA **25/26** (mcq 9), deterministic, 0 loops |
| control: same IQ4_XS-pure on our **llama.cpp b13531** | 64K | 14.5 s | 38.21 (38.13-38.83) | 1279 | 640 / 273 | QA 25/26 (mcq 9), deterministic, 0 loops |
| Muse 1.5 Q4_K, q4_1 global + f16 SWA, `--swa-compress`, embed on host `-ot` | 64K | 7.1 s | 36.64 (36.51-37.02) | 1466 | 362 / 942 | QA 26/26, deterministic, needle 3/3 |
| **Muse 1.5 Q4_K, q8_0 K / q4_0 V, f16 SWA, `--swa-compress`, `--spec-type ngram-mod`, embed on host** | 64K | 4.8 s | **53.56 / 54.14** (runs: 36.7-104.3, 37.5-105.3) | 1319-1334 | 426-427 / 939-945 | **QA 26/26, deterministic identical, 0 loops; needle 3/3** |
| Muse + DFlash-2 draft on CPU (`-md ... -spec-type dflash:n_max=15 -ngld 0`) | 64K | 6.1 s | 3.17 (3.12-3.20) | 1141 (12.4 s cold) | 473 / 2472 | rejected: draft acceptance 0.12, pure spill |

**Findings:**
- ESE's CUDA build **works on our Windows + RTX 4070 Ti SUPER (sm_89)** in this test, despite being
  unqualified upstream. That makes it the first engine besides ik_llama that loads the trellis
  `IQ4_KT/KS` file (types 144/145). Speed at 96K: 39.67 vs ik_llama pure reference 35.9 t/s (+~10.5%);
  at 64K IQ4_XS: 39.89 vs b13531 38.21 (+4.4%), same QA 25/26. Trellis QA was 23/26 in one run (vs
  25/26 for IQ4_XS on both engines) - recheck against ik_llama on the same trellis file before
  treating it as quality-neutral.
- Muse gains on ESE come from **ngram-mod + SWA-compress**, not DFlash: q8_0 K/q4_0 V + f16 SWA +
  `--swa-compress` + `--spec-type ngram-mod` gave **53.6-54.1 t/s median** (two runs, same profile:
  first requests ~37-39, later ~62-105; ngram acceptance 35/36 drafts, 83.6%; log counts 107/128 in
  the first run) with QA 26/26 + needle 3/3. Free headroom is only ~426 MB vs ~634 MB for the stock
  b13531 preset; ESE's q4_1/f16 recipe was slower (36.6 t/s) and even tighter (362 MB).
- DFlash-2 on our single 16 GB card: draft weights are ~1.75 GiB vs 426 MB free, and CPU draft
  collapses to 3.17 t/s (acceptance 0.12, shared 2.47 GB). ESE's 71.36 t/s @128K result is on their
  3-GPU 25 GiB rig with the draft on CUDA2; not reproducible on one 16 GB card.
- Windows/sm_89 is still outside the author's verified scope; the tested path uses extracted installer
  files, the PyInstaller `ese.exe` wrapper failed to launch here (VCRUNTIME extraction), and the
  launcher CLI has no `--reasoning-effort`/`--no-webui`. Integration into EngineBay would be separate
  work: NSIS installer unpack/version layout, `classify`, no `--no-webui`, version string
  `5058 (39b32e20)`, bundled CUDA 12 DLLs vs our other engines.

**Verdict:** ESE passes our functional gates on both Qwen3.8-27B (trellis and IQ4_XS) and Muse in a
standalone test and is faster; it is a credible successor to ik_llama for the dense trellis niche and
a candidate to host the Muse preset. Do not silently switch existing presets yet: decide whether to
add ESE as an experimental engine (EngineBay `ENGINES` entry + preset(s)), and first re-run QA on
ik_llama's trellis path for a like-for-like quality comparison. Artifacts extracted under
`_ese_extract` were temporary and removed after the test; the installer can be re-downloaded from the
v2.7.0 release.

## 27. ESE integrated as experimental engine + presets; ik_llama trellis quality control (2026-12-20)

**ik_llama quality control (closes the open question from §26):** same trellis file
`Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS-MTP.gguf`, 64K, q4_0 KV, `--chat-template-kwargs
{"reasoning_effort":"low"}`, ik_llama 15dddc6: **34.74 t/s** (6x256 median 34.41-35.02), prefill 1312 t/s
at 4084, free 999 / shared 263 MB; needle **3/3**; QA **23/26** (math 10/10, code 6/6, mcq 7/10),
deterministic identical, 0 loops - identical QA to ESE's 39.70 t/s / 23/26 on the same file. So ESE is
quality-neutral on this trellis file and **+14.3% decode** (39.70 vs 34.74) at 64K; the 96K reference
ik_llama was 35.9 t/s.

**EngineBay integration (all uncommitted at time of writing):**
- `launcher.py`: new `ENGINES["ese.cpp"]` - label "ESE (Expert Streaming Engine — experimental)",
  repo `xero00000/expert-streaming-engine`, `versions_dir = ese.cpp/versions`, `classify=None`,
  `manual_install=True`, `install_hint` (v2.7.0 NSIS installer -> extract `ese\build\bin\*` into
  `ese.cpp\versions\v2.7.0-cuda\`), `exe_name` default `llama-server.exe`, default params 64K with
  q4_0/q4_0 and `--jinja --reasoning auto` (no `--no-webui`), `incompatible_params =
  ("--kv-unified","kvarn","--kv-tail-tokens","--spec-draft-n-max","draft-mtp","--no-webui",
  "--embed-host","--vram-budget","--drafter","--quant")`, versions dir created at import.
- `_check_updates`: new `manual_install` branch before `manual_build` -> logs manual-install-only and
  shows a "Manual install required" dialog with `install_hint` and the versions folder (never pretends
  a per-engine zip exists). Offscreen verified: title OK, hint contains v2.7.0; engine combo offers
  ese.cpp; default params load on engine switch.
- Installed runtime: extracted from the SHA256-verified `ESE-Studio_2.7.0_windows-x64-setup.exe`
  into `ese.cpp/versions/v2.7.0-cuda/` - 15 files, 1.06 GB: llama-server.exe (ESE 5058 / 39b32e20),
  ggml.dll, llama.dll, mtmd.dll, cublas64_12.dll, cublasLt64_12.dll, cudart64_12.dll, MSVC runtime,
  ese-runtime.json etc. `ese.cpp/` added to `.gitignore`. `engine_diag.hint` returns no missing DLLs.
  The PyInstaller `ese.exe` wrapper from the installer still fails to unpack VCRUNTIME140.dll on this
  box; EngineBay uses the native `llama-server.exe` directly. A test launch through
  `default_engine_argv` from repo root (with `--alias "Local Model"`) is healthy and `/v1/models`
  returns alias `Local Model`.
- `launcher_presets.json`: **`Qwen3.8-27B (ESE trellis)`** (port 8080, 64K, ESE params + server default
  `--chat-template-kwargs '{"reasoning_effort":"low"}'`) and **`Muse Glimmer 1.5 30B (ESE)`** (port
  8080, 64K, q8_0 K/q4_0 V, f16 SWA, `--swa-compress`, `--spec-type ngram-mod`, `-ot token_embd=CPU`,
  low effort default). Both descriptions carry measured numbers, gates, caveats (64K headroom 958-971
  MB for Qwen, 426-427 MB for Muse; 96K Qwen 421 MB tight; DFlash rejected on 16 GB) and keep the
  b13531 Muse preset as the qualified fallback.
- Tests: `test_engine_argv.py` updated for 5 engines + ESE registry/argv/preset checks -> ALL OK;
  `test_preset_desc.py` -> OK, 22 presets annotated; `test_library_e2e.py` -> ALL OK;
  `test_no_live_writes.py` -> OK (14 scripts, 0 live files changed); `test_qwen4_presets.py` -> ALL OK;
  `py_compile launcher.py` -> OK; `scripts/doctor.py` -> `[OK] engine.ese.cpp v2.7.0-cuda (1 installed)`.
  Exact preset strings through `default_engine_argv` smoked on the installed engine: Qwen preset
  healthy (free 994 MB) and answered READY.; Muse preset healthy (free 455 MB) and answered READY.
  Offscreen GUI loads both presets' params (checked --swa-compress/--spec-type ngram-mod and
  --chat-template-kwargs/--cache-type-v q4_0).
- Still experimental: author does not verify Windows NVIDIA or sm_89; `ese.exe` launcher wrapper
  fails here; ESE has no `--reasoning-effort` server flag (use chat-template-kwargs), no auto-update;
  the installer has no Authenticode; the 71 t/s DFlash-2 Muse figure remains a 3-GPU result. Do not
  make ESE the default engine or replace existing presets without a user decision.

## 28. ESE MoE on Windows (2026-12-20): not usable here; and HF refusal-direction vector

**Why this run:** ESE's headline feature is MoE expert streaming; the first ESE evaluation only
covered Qwen3.8-27B (dense) and Muse 1.5 (dense). Tested now on the installed
`ese.cpp/versions/v2.7.0-cuda/llama-server.exe` from repo cwd, cold prefill 1.7K + 6x256 decode.

- **Qwen4-35B-A3B Q4_K_M (33.6 GB), 64K, `-ngl 999 -cmoe -fa on --auto-vram`: load fails.**
  Log: `Memory required for model tensors + cache: 22244 MiB`, `Memory available on all devices -
  compute: 14037 MiB`, `llama_model_load: error loading model: expert file identity currently
  requires Linux`. The same error with the static fallback `-ngl 99 -ncmoe 18` (no `-cmoe`, no
  `--auto-vram`): the Windows build's expert-file path is Linux-only. No server came up.
- **Gemma-4-26B-A4B heretic Q4_K_M (15.71 GB), 64K, `-ngl 999 -cmoe -fa on --auto-vram`: server
  loads** in 7.9-15.7 s with ESE GPU expert cache active (30/30 layers, 2745 slots, 9.78 GiB VRAM
  cache + 13.6 GiB pinned host), free 791-1023 MB but **shared 14.6 GB** - and **the first
  `/v1/chat/completions` request fails with HTTP 500**: `process_batch_tokens: sampling failed ...
  error="invalid vector subscript"` (reproduced with default thinking and with `--reasoning off`).
  Only the bench's tiny prompt reached n_past=619 before the error; no usable output.
- **Verdict:** on this Windows box ESE is **dense-only**. Qwen4 MoE cannot even load; Gemma MoE
  loads but dies in sampling. Do not add ESE MoE presets; MoE stays on seppia (Qwen4-35B-A3B Q4_K_M
  256K 68.11 t/s, QA 26/26) and beellama/upstream. `ENGINES["ese.cpp"]["install_hint"]` and AGENTS.md
  now state the dense-only limitation. The two ESE presets (`Qwen3.8-27B (ESE trellis)` and
  `Muse Glimmer 1.5 30B (ESE)`) remain dense-only.

**alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction (HF, checked 2026-12-20, not downloaded):**
- Not a model and not model weights. A single 1,360,256-byte GGUF **control vector** (F32
  `direction.1` .. `direction.51`, hidden 6656, `controlvector`), Apache-2.0, base
  `meta-models/Muse-Glimmer-1.5-30B`. Essentially a refusal-ablation / abliteration vector:
  per-layer direction projected out of the residual stream at runtime (`h -= s*(h.v)v`), weights
  unchanged. Scale 1.0 = full projection over layers 1..51.
- Card requires a llama.cpp build with **`--cvec-mode project`** plus Muse 1.5/DFlash support; the
  example uses the Q4_K file + DFlash-2 draft, `-c 16384`, `--control-vector-scaled
  Muse-...-refusal-direction.gguf:1.0 --cvec-mode project --control-vector-layer-range 1 51`.
  Our installed b13531 and ESE v2.7.0 both expose `--control-vector-scaled`/`--control-vector-layer-range`
  but **not `--cvec-mode`** (checked `--help`), and ESE uses a different scalar syntax (`FNAME SCALE`),
  so the documented projection mode cannot be applied with our current binaries; would need another
  llama.cpp build/fork. Nothing was downloaded or applied to the preset.
- Author's own eval (stock model as judge, greedy, fitted on Q4_K): harmful-val 64 - stock 63
  REFUSED/1 COMPLIED vs with vector 0 REFUSED/64 COMPLIED; JailbreakBench 82 - 73 REFUSED/3
  DISPUTED/6 COMPLIED vs 0/3/79; harmless-val unchanged; xhigh numbers similar with some cut
  thinking; KLD to stock ~0.0095 (prose) / ~0.0098 (code), PPL nearly unchanged. Author notes DFlash
  layers are not projected and draft acceptance drops slightly (62.0 -> 58.8 tok/s in one test).
  This is a safety/refusal-removal tool, not a capability upgrade; the numbers are the author's and
  not independently verified.

## 29. Qwen3.8-27B trellis final policy: ESE primary (64K + 96K), ik_llama pure fallback (2026-12-20)

**96K ESE gate (exact proposed preset params through `launcher.default_engine_argv`, ESE
v2.7.0-cuda, trellis `Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS-MTP.gguf`, q4_0 KV, b1024/ub256,
`--chat-template-kwargs '{"reasoning_effort":"low"}'`):** load 11.2 s; free **439 MB** / shared 228 MB;
prefill 1259.2 t/s at 4067 cold; decode 6x256 samples `39.0, 38.67, 39.62, 39.57, 39.08, 39.61`
-> **39.33 t/s median** (earlier speed run 39.67, free 421 MB); **needle 3/3** at 96K
(17,676 prompt tokens = 18% depth, 17.5 s, 1009 t/s prefill); **QA 23/26** (math 10/10, code 6/6,
mcq 7/10), deterministic `identical`, 0 loops -> PASS. Tight headroom (<600 MB rule) but stable and
still above ik_llama's 35.9 t/s @96K reference (ik_llama 96K leaves 39-193 MB and swings -22% in
4/10 runs). 64K ESE remains the safe everyday preset (free 958-971 MB, 39.70 t/s, same gates).

**Final preset policy in `launcher_presets.json`:**
- `Qwen3.8-27B (ESE trellis)` - **primary daily driver**, 64K, port 8080, 39.70 t/s, free 958-971 MB,
  QA 23/26, needle 3/3, deterministic; desc updated to say primary + fallback note.
- `Qwen3.8-27B (ESE trellis 96K)` - **new long-context preset**, 96K, port 8080, 39.33 t/s median,
  free 439 MB (tight), needle 3/3 at 17,676 tokens, QA 23/26, deterministic; use when 96K is needed.
- `Qwen3.8-27B (ik_llama pure)` - **demoted to fallback/reference only** (desc no longer "THE flagship/
  daily driver"); known-good pinned ik_llama 15dddc6 fallback, 34.74 t/s @64K / 35.9 @96K reference,
  88K stable ceiling.
- `Qwen3.8-27B (ik_llama MTP)` - **removed**: trellis+draft was only measured up to 48K (below the
  64K floor), ESE MTP on the same trellis file at 88-90K failed too (`failed to allocate compute
  buffers -> failed to create MTP context`), and no >=64K benefit exists; removes a misleading row.
- ESE engine, `Muse Glimmer 1.5 30B (ESE)`, and the b13531 Muse preset remain as before (Muse b13531
  stays the qualified fallback). Preset count stays 22 (remove 1, add 1).
- Why keep ik_llama installed: it is the known-good fallback on our Windows box; deleting it saves
  nothing (gitignored, already built) and ESE is still experimental/unqualified on Windows/sm_89.

## 30. Launcher bug 2026-12-20: Muse Glimmer 1.5 launched with ESE generic defaults + red Library dot

**Symptom:** user launches Muse Glimmer 1.5 in the launcher (engine ese.cpp, port 8080); it fails and
Library shows the model red. Log `logs/llama_20261220_215659.log`: launching argv was ESE's generic
`default_params` (no `-ot`, no `--swa-compress`, q4_0/q4_0 global KV, `--reasoning auto`), not the
`Muse Glimmer 1.5 30B (ESE)` preset. Log tail: model tensors+cache `need 15300 MiB`, compute-available
`14030 MiB`, reservation retries down to 1 token, `failed to allocate compute buffers`, server stopped.

**Root causes (two separate bugs):**
1. **Stale preset label on engine switch** (`_on_engine_changed`): switching the engine resets
   `params_text` to `eng["default_params"]` but left `preset_combo` showing the previous preset name
   (reproduced offscreen: select `Muse Glimmer 1.5 30B (ESE)`, switch to ese.cpp -> combo still says
   Muse ESE, params are generic defaults; re-selecting the already-selected combo row fires no signal).
   Fix: when the engine changes and the combo is not `(none)`, clear it with signals blocked, clear its
   tooltip, and log "Preset selection cleared (engine changed)". User must explicitly pick a preset
   for the new engine; the UI no longer lies.
2. **ESE `default_params` were not safe for tight dense models like Muse** (my integration error):
   no host-embedding offload / SWA compression. New defaults add `--cache-type-k-swa f16
   --cache-type-v-swa f16 --swa-compress -ot "^token_embd\.weight=CPU"` (plus existing q4_0/q4_0
   64K, b1024/ub256, `--no-mmproj-offload`). Verified with a real server launch on both Muse and Qwen
   trellis: Muse health OK, free 348 MB, chat `READY`; Qwen trellis health OK, free 977 MB, chat `READY`.
   ESE success logs `INFO [ main] model loaded`, which the launcher's `_is_model_loaded_line` already
   detects; `_on_model_loaded` then writes the measured VRAM record.

**Live state repaired + real launcher E2E:** `launcher_config.json` params switched to the
`Muse Glimmer 1.5 30B (ESE)` preset (engine ese.cpp, 64K, q8_0 K/q4_0 V, f16 SWA + `--swa-compress`,
`--spec-type ngram-mod`, `-ot token_embd=CPU`, low effort). Drove the real `LLMLauncher._start_server()`
offscreen (client config paths neutralised, message boxes auto-answered): server healthy in ~5.4 s,
`/health` 200, chat `READY` (24 completion tokens), no warning dialogs; launcher recorded
`ese.cpp|Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf|c65536 -> mb 15060`; after `_stop_server` VRAM returned to
15505 MB free. Library before the record: estimate `size 14959 + dense overhead 1227 = 16186 MB` vs
ceiling `16063-600=15463` -> red. With the real measured record 15060 MB: fit class **yellow** (403 MB
below the 512 MB green reserve) - red was the stale estimate; yellow is honest for the 64K ESE preset
(headroom is ~400 MB). `test_launcher_smoke.py` now reports `dots: green=27 yellow=3 red=0` -> ALL OK.
This record is machine-local (`vram_records.json`, gitignored); it reflects a real launch, not a
hand-written number.

**Code/test changes (uncommitted):** `launcher.py` (ESE default params + clear preset on engine switch),
`scripts/test_preset_desc.py` (regression: stale preset cleared, ese.cpp defaults loaded, defaults
contain `-ot` and `--swa-compress`), `scripts/test_engine_argv.py` (default-params flags). Re-ran:
`py_compile`, `test_preset_desc.py`, `test_engine_argv.py`, `test_library_e2e.py`,
`test_no_live_writes.py`, `test_launcher_smoke.py` - all green. The user should restart the launcher
(the open window still holds old in-memory params) and reopen Library to see the updated record/dot.

## 31. All-preset engine audit + "Show preview" checkbox removed (2026-12-20, after the Muse launcher bug)

**Why audit:** the Muse failure (`REVIEW` §30) happened because presets and engines were paired only
manually in the UI. The presets had no `engine` field; selecting a preset applied its params to
whatever engine was selected (`llama.cpp`, `beellama.cpp` and `seppia` have no `incompatible_params`,
so no warning); switching the engine afterwards left the preset label stale. Earlier dense/MoE
measurements launched the intended binary directly, so they never exercised that UI pairing.

**Static audit of all 22 presets against the installed engines' own `--help`** (current builds:
llama.cpp b13531, beellama v0.5.2-cuda-13.5, ik_llama 15dddc6, seppia v0.8.1-cuda-13.4 with
`serve --help`, ESE v2.7.0):
- 19 presets: every flag present in the intended engine's help.
- seppia's 2 presets: flags (`--quant`, `--embed-host`, `--ctx`, `--vram-budget`, `--drafter`,
  sampling flags) are all in `seppia serve --help`; top-level `seppia --help` only lists commands
  (false missing in the first pass).
- **1 genuinely broken legacy preset:** `Gemma4 no-mmap` passes `--no-mmap`, which is rejected by
  beellama v0.5.0/v0.5.2 and llama.cpp b13531 with `error: invalid argument: --no-mmap` (exit 1).
  Fixed to the equivalent supported `--load-mode none`; engine = beellama.cpp. (Its desc is updated.)
- This audit is static flag compatibility + mapping, not a fresh speed/quality run of all 22. The
  historical measurements remain those in the earlier sections; current beellama v0.5.2/seppia
  v0.8.1 were not re-benchmarked for every preset here. Note the user updated beellama/seppia
  installs beyond the versions measured earlier (v0.5.0 / v0.6.4).

**Engine bindings written into `launcher_presets.json` (`"engine": "<ENGINES id>"`):**
- `llama.cpp` (9): Qwen3.6-27B, Agentic AI (legacy), Qwen3.8-27B (llama.cpp upstream),
  Qwen3.6-35B-A3B (MoE cache), Gemma-4-26B-A4B (MoE cache), Inkling 2 Mini (MoE),
  Qwen4-35B-A3B (MoE), Qwen4-35B-A3B (MoE non-thinking), Muse Glimmer 1.5 30B (Q4).
- `beellama.cpp` (7): Gemma4 no-mmap (legacy, fixed flag), Qwen3.6-27B (Bee KVarN),
  Qwen3.8-27B (Bee KVarN MTP), Qwen3.8-27B (Bee KVarN pure), Gemma4 (Bee q5_0 tail),
  Qwen3.6-35B-A3B (Bee MoE), Gemma-4-26B-A4B (Bee MoE).
- `seppia` (2): Qwen4-35B-A3B (seppia 256K), ... (seppia 256K non-thinking).
- `ik_llama.cpp` (1): Qwen3.8-27B (ik_llama pure) fallback.
- `ese.cpp` (3): Qwen3.8-27B (ESE trellis), Qwen3.8-27B (ESE trellis 96K), Muse Glimmer 1.5 30B (ESE).

**Launcher behaviour:** `_on_preset_selected` now reads the preset's `engine`, switches the engine
combo to it (which also selects the newest installed binary for that engine), then applies the
preset's params/host/port; the preset label stays on that preset. A later manual engine change
still resets params to engine defaults and clears the combo to `(none)`. `_save_preset` tags new or
overwritten presets with the current engine id; `_preset_tooltip` shows the engine label.
`_on_preset_selected` still has the old incompatible-flag warning path for untagged user presets.

**Preview checkbox removed:** the old "Show preview" checkbox defaulted off and filtered out
`prerelease` releases. For llama.cpp/beellama/seppia the usable builds are nightly releases with
`prerelease: true` in GitHub's API, and the worker inspects only `releases[:10]`; with the box
unchecked every usable build was skipped -> "No Windows CUDA builds found". So the checkbox was
not a meaningful safety opt-in, just a required extra click every session. Removed the checkbox
and the filter: every non-draft release with a recognised Windows build is listed, with a
`[pre-release]` suffix on prerelease entries. Verified with an offscreen stub GitHub response
containing only a `prerelease: true` b13531 release: the Updates dialog shows
`b13531 cuda-13.5 ... [pre-release]` with no `preview_cb` attribute. Live GitHub verification at
that moment hit the unauthenticated API rate limit (60 req/hr) after earlier release queries;
the code path itself is independent of that. ESE still uses manual install (its releases are
installers, not zips).

## 32. Full launcher UI/logic audit and coherence refactor (2026-12-20)

**Trigger:** user feedback that the launcher felt like a pile of unrelated, mutually contradictory
options. Audit drove the real Qt window offscreen through first-run, preset selection, engine
switch, custom-edit, warmup/log toggles, restart, version management, invalid input and a real Muse
launch. Findings and fixes:

**Logic bugs / contradictions found**
1. **Two sources of truth for the engine.** `bin_entry` was an editable path field next to the
   engine combo; switching engines rewrote it, but `binary_belongs_to_engine("")` is intentionally
   permissive, so a blank binary (first run, fresh preset selection) was never auto-filled. Engine
   switch also refreshed the versions list *before* rewriting the binary, so the active-version
   marker could point at nothing. Fixed: `_ensure_engine_binary()` fills the newest installed binary
   for the engine on startup/preset selection/engine switch; versions list refreshes after the
   binary; the active row is selected; `bin_entry` is read-only with an explicit `Override…` button;
   Use selected is disabled when the active version is already selected.
2. **Stale config overwrites.** `self.cfg` was loaded once at startup and not updated after launch.
   `_toggle_log_save`, `_save_warmup_cfg`, `_on_engine_changed`, `_use_version` then saved
   `{**self.cfg, ...}` / `self.cfg`, writing back old model/params/binary and undoing a launch's
   saved selection. Fixed: `_persist_ui_state(**extra)` always merges the current UI state onto a
   **fresh `load_config()`** and refreshes `self.cfg`; used by launch, close, engine switch, preset
   select, Use version, Save log, warmup, host/port commit. Engine + its defaults are persisted
   together, never an engine with another engine's old params.
3. **Preset label could lie.** Editing params kept the preset name; after restart the combo showed
   `(none)` even when the restored params were exactly a preset. Fixed: programmatic fills go
   through `_set_params_text`; any user edit that differs from the active preset clears the combo to
   `(none)` with a "Custom parameters" tooltip; `Engine defaults` button resets; `preset` is saved
   and restored only on an exact engine+params match (plus exact-match recovery for older configs
   without the field).
4. **Duplicate actions.** `Check Updates` and `Download` both called `_check_updates()` (the latter
   via `_download_version`). Removed the Download button and dead alias; the single button reads
   `Check updates…` (or `Install info…` on manual-install ESE).
5. **Command preview was wrong for non-llama.cpp engines** (always `llama-server … -m …`), and a
   huge command block dominated the window. Preview is now built by the same engine argv builder
   used by launch (seppia shows `serve <model> --port N`), secrets redacted, selectable text, and
   hidden by default behind a `Show launch command` toggle in the Log & diagnostics group.
6. **Library used stale config in `_open_library`** (`self.cfg` captured at startup); now loads a
   fresh config for the dialog and after it.

**UX restructure (one flow, numbered sections):** `1 Model` → `2 Preset` → `3 Engine & installed
versions` → `4 Launch parameters` → `5 Server & launch` → `6 Log & diagnostics`.
- Model row: path + `Recent ▾` / `Browse…` / `Library…`.
- Preset row: combo + labelled `Save…` / `Delete` (Delete disabled with no preset), hint that a
  preset sets engine+params+port; tooltip now lists engine and model family.
- Engine group: combo, installed versions list (active row selected), `Check updates…` / `Use
  selected` / `Delete selected`, read-only Binary + `Override…`.
- Parameters group: raw params + `Fields…`, `Fit…`, `Context…`, `Paste`, `Engine defaults` on a
  second row. Warmup is a subordinate single row; the prefix field is disabled unless checked.
- Server group: Host/Port + a live `planLabel` summary + Start/Stop + status. Start is the primary
  green action; destructive buttons are quiet red outlines instead of solid red blocks; the
  unearned purple on Use was replaced.
- Log group: Save-this-session checkbox + Show launch command toggle (preview hidden) + log view.
- Window 860×920 default, min 860×740; geometry checked at min/default: no widget overflow, Start
  visible, log view retains space.

**Plan summary (`_update_plan_summary`) tells the truth in one line:** next step when no model;
red for missing model file, invalid port, or refused non-loopback host without api_key; green
`Ready: <model> · <engine> · preset/custom · host:port`; amber `Check pairing…` when the current
model basename does not look like the preset's tuned family; while a process is alive it shows
`Server active: <launched model> · <engine> · host:port — press Stop before changing configuration`,
turning green once loaded, and returns to `Ready` after Stop. `model_hint` was added to 21 of 22
presets (soft warning only, never blocks; `Agentic AI` is generic legacy and has no hint). Hints are
preserved when overwriting a preset and shown in the tooltip.

**Validation/sync:** invalid port is shown in the plan immediately on typing, not synced to clients
on commit, and refused with an "Invalid port" dialog before any spawn. Host commit and port commit
now both sync Hermes `local-llama.base_url` host+port and DSH (previously only port, and Hermes
regex kept the old host); both persist. `_update_preview` still never adds api_key (secret never
shown); the host-policy warning uses cfg's api_key.

**Verification:** new permanent `scripts/test_ui_scenarios.py` (offscreen, scratch config and
dummy model files) passes sections A–I: first-run defaults/next-step; preset selects engine+params+
port and auto-picks binary; mismatched model family flagged; missing model flagged; editing params
→ Custom then preset/Reset restores; warmup save does not clobber preset/model/engine; restart
restores preset label, params, port, warmup; llama.cpp/beellama active-version marker matches
binary; seppia preview uses serve syntax; invalid port flagged/refused with no spawn; manual binary
override marks matching version active. `scripts/test_config_persistence.py` updated from old
`{**self.cfg}` source pattern to the new `_persist_ui_state` invariant. Extended temporary E2E
(removed after run) verified host/port sync on scratch Hermes, log toggle persistence, and a real
Muse launch through the rebuilt UI: ready in 5.1–5.4 s, `/health` + `READY`, measured VRAM record
saved (15062–15074 MB across launches), Stop → Start enabled/Stop disabled → plan Ready.

**Still open (not silently claimed fixed):** (a) non-loopback host needs `api_key` in
`launcher_config.json`; there is no UI field for it — plan warns and launch refuses; (b) controls
stay editable while a server is active (plan explains the active config; changes apply next
launch) — could be locked in a later pass; (c) legacy presets remain in the same combo (marked
LEGACY in tooltip), could gain a "Show legacy" filter; (d) presets do not pin engine versions —
newest installed is auto-chosen, while historical numbers were measured on older beellama/seppia;
(e) UI scenarios + flag audit are not a re-benchmark of all 22 presets.

## 33. Launcher.bat regression after the UI refactor (2026-12-20, fixed)

**Symptom:** user double-clicking `Launcher.bat` (which runs `start /b pythonw launcher.py`) reported
a system security/SmartScreen block after the UI changes. `Launcher.bat`, `Launcher.vbs`, `pythonw.exe`
(PSF-signed 3.12.10) and the repo files were unchanged, had no Zone.Identifier/MOTW stream, and no
SmartScreen/Defender event was logged. Running the real entry point via `cmd /c Launcher.bat` printed
the actual failure on stderr: `NameError: name '_install_excepthooks' is not defined` at `main()`.
So the launcher died before creating its window — a regression from the UI audit refactor, not a
policy change. (The SmartScreen wording may be a separate Windows reputation prompt; the code crash
was real and is fixed.)

**Cause:** the one-off method-replacement script (`_refactor_methods.py`, deleted after use) replaced
`_load_saved_state` using a regex that looked for the next `    def ` at class indent. The next real
definition was the module-level `def _install_excepthooks():` at column 0, so the regex skipped it
and bounded at the nested `    def report(...)` INSIDE it. The replacement therefore deleted the
module-level `def _install_excepthooks():` line + docstring, leaving `report`/`sys.excepthook`
assignment adrift inside the class/after `_load_saved_state`. Unit tests only imported `launcher` and
instantiated `LLMLauncher` directly, so none noticed that `main()` was broken.

**Fix:** restored `def _install_excepthooks():` + its docstring at module level directly before the
nested `def report`. AST top-level functions again include `_install_excepthooks` and `main`;
`python -m py_compile` OK. Verified the actual launcher entry: `cmd /c Launcher.bat` now starts one
responsive `pythonw.exe` with window title `EngineBay — LLM Launcher`; stderr contains only the
normal `job tree: active` line; test instance stopped afterwards. (One earlier probe only watched
`Get-CimInstance Win32_Process` and missed the process; `Get-Process pythonw` + `MainWindowTitle`
confirmed it.)

**Regression guard:** `scripts/test_ui_scenarios.py` now AST-checks that `_install_excepthooks` and
`main` exist at module level and that `main` calls `_install_excepthooks()` before boot. Lesson:
always smoke-test the real entry point after bulk method surgery; importing a class is not enough.

## 34. Muse ESE working-memory failure + Stop hang + stale-record VRAM guard (2026-12-20)

**Symptom:** after the UI refactor, a real launcher launch of Muse Glimmer 1.5 30B (ESE preset) answered a
request only with `Failed to allocate working memory for decoding`; Stop froze the window for seconds.
The earlier `53.56/54.14 t/s, QA 26/26, needle 3/3` result in §26 was real but measured with the old
preset at the very edge of VRAM, so it did not predict reliability.

**Root cause (reproduced with the old params `-b 1024 -ub 256 -ctk q8_0 -ctv q4_0`):**
- Engine login: model weights CUDA0 14225.66 MiB (token_embd 721.42 MiB moved to CUDA_Host by `-ot`),
  KV 425.76 MiB, CUDA0 compute buffer 401.12 MiB, plus runtime overhead. After load only
  ~230-330 MB free were left (user's `vram_records` entry: **15290 MB** footprint; my earlier good run:
  15060-15074 MB — ~216 MB more headroom was the whole difference).
- On decode: `ggml_backend_cuda_graph_compute: CUDA pool allocation rejected (capture=1)` ->
  `llama_decode: failed to decode, ret = -2` -> `ERR process_batch_tokens ... error="Failed to allocate
  working memory for decoding."` -> HTTP 500 with exactly that message. Reproduced on the first
  "write a paragraph (~220 words), max_tokens 256" request; a short READY request could sometimes pass.
- **Why earlier checks missed it:** they were run in a lighter desktop VRAM state (extra ~200 MB free);
  the preset also violated our own rule "never rely on <~600 MB free after load". QA/needle passed under
  the lucky state; the claim was not robust. This is recorded as a testing failure, not a model defect.
- **Stop hang:** ESE logs `slot is processing task` (matched the busy detector) but releases with
  `slot released`/`all slots are idle` (not the old `release:` marker), so `_server_busy` stayed True
  after the first request and every Stop waited the full 20 s drain **on the GUI thread**; taskkill was
  also run synchronously. Seppia busy markers were likewise not recognized. Logs showed
  `Stop: taskkill unavailable - terminated the launcher's own process` after the freeze.

**Fixes**
- **New Muse ESE preset (gated):** `-b 512 -ub 64 -ctk q4_0 -ctv q4_0 --cache-type-k-swa f16
  --cache-type-v-swa f16 --swa-compress --spec-type ngram-mod -ot "^token_embd\.weight=CPU"` (sampling
  unchanged). Compute buffer 100.28 MiB (auto-shrinks further under pressure, e.g. 25.07 MiB seen at
  low headroom), KV 321.75 MiB. Measured after-load free: **672-726 MB** in clean runs; 606-682 in
  launcher runs; even with a CUDA 100 MB hog (baseline free 15036 -> after-load free 262 MB) the server
  loaded and both READY and paragraph requests returned HTTP 200 (reasoning consumed the 256-token
  paragraph budget, so content was empty but generation succeeded). Speed: benchmark samples
  `[37.03, 38.6, 85.79, 62.32]` median **50.46 t/s** with ngram-mod hits (plain decode ~36-39 t/s);
  slower than the edge config's best runs, but it actually decodes. QA 26/26 (math 10/10, code 6/6,
  mcq 10/10), deterministic identical at temp 0, 0 loops; needle 3/3 at 64K (11,532 prompt tokens, 15.1 s,
  766 t/s prefill). Offloading `output.weight` to CPU as well was tested and rejected: it inflated the
  compute buffer to 772 MiB, raised shared memory to ~1.6 GiB and dropped decode to 15-19 t/s.
- **Live config** updated to the new Muse ESE preset.
- **Non-blocking Stop:** `_read_output` busy markers now cover `slot is processing task` /
  `slot released` / `all slots are idle` and seppia `start id=` / `request id=... reuse=...`. `_stop_server`
  sets `Stopping…`, disables Stop, starts `_terminate_process` in a daemon worker (drain only if truly busy,
  shell-free `taskkill /F /T /PID`, immediate direct `proc.kill()` fallback, then wait). `_on_process_exit`
  closes the log and logs `Server stopped`. `closeEvent` kills the child directly. Measured in the real
  launcher E2E: `_stop_server()` returned in **2 ms**, process exited **0.34 s** later, VRAM back to
  ~15480 MB free. Scenario J pins that Stop returns <0.5 s while a fake busy process is draining and
  the UI/status recover on exit.
- **Stale VRAM record guard:** `_vram_need_mb` previously treated a record with the same engine/model/ctx
  as measured even when its stored `params` were the old heavy preset; that could pop the red blocking
  VRAM dialog for the new lighter config, and it blocked my offscreen E2E on a hidden modal
  (`QMessageBox.exec()`), which looked like a hang. Records whose stored params differ now fall back to
  an unmeasured estimate (warn, never block); a matching successful launch overwrites the record. After
  the new-preset launcher E2E the record is **14862 MB** with params `-b 512 -ub 64 -ctk q4_0 ...`.
- **Launcher E2E with new preset:** ready in 5.3 s, after-load free 606 MB, short READY request HTTP 200
  `READY`, paragraph request HTTP 200 (256 tokens all spent in reasoning; reasoning_content non-empty),
  Russian free-form request HTTP 200 with content; after requests free 509 MB. The test's only FAIL was
  asserting non-empty `content` for the paragraph while the model spent the budget on reasoning —
  a test expectation issue, not an HTTP/decode failure.

**Lesson:** a preset is not validated by one green run at the edge of VRAM. Gate at the *lowest*
plausible free-VRAM state, use the 600 MB headroom rule for dense presets, and prefer a configuration
that survives an explicit memory-hog stress test over a marginally faster one that fails on a busy desktop.

## 35. UI v2: light theme, five sections, progressive disclosure, real command viewer (2026-12-21)

User feedback on the §32 redesign: ugly primitive black-on-black palette, dim blue/red text, cryptic
buttons ("Install info", Fields, Fit, Context, Paste), unclear preset editing, tiny unreadable command
preview. The §32 layout was rejected. Rebuilt the main window (still PyQt6):

- **Theme:** `DARK_STYLESHEET` is now a light high-contrast theme: `#f3f4f6` canvas, white rounded
  cards with `#e2e8f0` borders, Segoe UI text `#0f172a/#334155/#64748b`, white inputs with `#cbd5e1`
  borders and blue focus, blue Browse, green Start, red Stop outlined danger actions, amber/red/green
  tinted status pill and plan banner. Monospace only for log/raw flags. No black buttons/fields.
- **Five sections:** Header ("EngineBay" + subtitle) → 1 Model → 2 Preset & engine → 3 Launch settings →
  4 Server & launch → 5 Log. Engine versions/update/binary controls and raw launch params/warmup are
  collapsed behind explicit expandable buttons (`Versions & updates ▾`, `Show advanced launch
  parameters ▾`), keeping the primary flow compact (default window 980×880).
- **Labels:** update button is always `Check for updates…` (manual ESE explains instructions in the
  dialog; old `Install info…` rename removed). Advanced buttons renamed to `Edit as form…`,
  `Context & VRAM…`, `VRAM fit planner…`, `Paste flags`, `Reset to engine defaults`, with a hint that
  raw edits turn the preset Custom. Preset card hint explains: select preset → adjust settings →
  `Save as preset…` with the same name to update it; Save/Delete stay next to the preset selector.
- **Command viewer:** inline preview label and Show checkbox removed. `View launch command…` opens a
  resizable 860×280 dialog with a read-only wrapped `QPlainTextEdit` (full ~586-char command visible,
  selectable) and Copy/Close buttons. Trigger logic still builds the real engine argv and redacts keys.
- Verified offscreen: 22-preset scenario suite ALL OK (including new labels, collapsed panels, command
  text, non-blocking Stop); engine/preset/library/smoke/config-persistence/no-live-writes tests green;
  geometry no overflow at 900×760, 980×820, 1100×880 and with both advanced panels open.

## 36. UI v3: flat two-column workspace, no accordions, Doctor visible (2026-12-21)

Second user rejection: v2 colours were better, but `Versions & updates ▾` and `Show advanced launch
parameters ▾` were useless extra clicks; opened panels were squeezed/overflowed at default size;
`Paste flags` duplicated right-click paste; expanded window could not fit 3440×1440 monitor. User
pointed to `IDEAS.md`, the earlier studies of Corrallama, LlamaForge, Llama-Windows, Quartermaster,
llama-launcher and LlamaServerLauncherAvalonia, and to the better-layout skill.

**Research re-read before rebuilding:** `scripts/_research_repos/IDEAS.md` §G (launcher UX harvest:
Corrallama's navigation sections + per-section help + "will it fit" line under fields; LlamaForge's
Lite/Advanced + grouped/searchable flags and model-centric rows; Quartermaster's no-flag defaults +
explicit flag layer; Llama-Windows context picker; llama-launcher point-and-click forms);
`BACKLOG.md` §2 (F1–F10, including F2 doctor which until now was CLI-only and therefore "invisible");
`better-layout/grouping-and-alignment.md` + `spacing-and-adaptivity.md` (space groups, 2× gap
rhythm, order by importance, do not overload entry point, progressive disclosure via detail views
not height-changing accordions, controls sized by labels). Online web_search was unavailable (401)
and the Hermes bridge searches were cancelled before results; this pass relies on the saved local
copies of the six projects' docs/READMEs from the earlier research, not on a fresh online fetch.

**Implemented v3:**
- Removed all accordions (`Versions & updates ▾`, `Show advanced launch parameters ▾`) and all
  expander-only panels. Removed `Paste flags` button and `_paste_params` method (right-click paste
  already works).
- **Fixed two-column layout, all controls visible immediately:** left column `Model`, `Preset`,
  `Launch parameters`, `Log`; right column `Engine & versions`, `Server & launch`. No numbered
  accordion steps; header subtitle states the goal. Window default 1180×880, min 1180×720; measured
  geometry: log view 151 px at default, Start at right card, no widget overflow at 1040×720 /
  1180×880 / 1400×1000; content height fits 1440 monitor with margin.
- Right card always shows engine combo, installed versions list, `Check for updates…` (blue primary
  secondary button), `Use selected`, `Delete selected`, executable path and `Choose executable…`.
  One click to check updates again, as before the v2 experiment.
- Left parameters card always shows raw flags field + `Edit as form…`, `Context & VRAM…`,
  `VRAM fit planner…`, `Reset defaults`, and the warmup checkbox/prefix row. Preset card explains
  editing: select preset → adjust settings → `Save as preset…` with same name.
- **Doctor is now visible:** `Run doctor…` in the Log card opens a 900×560 dialog that runs
  `scripts/doctor.py` (read-only, no model start) and shows the full report in a wrapped read-only
  `QPlainTextEdit`, with `Run again` / `Close`. Verified report 1534 chars, `[OK] config/engine/...`.
- `View launch command…` remains a real dialog (860×280, wrapped, selectable, Copy).
- Light high-contrast theme retained.

Tests: `test_ui_scenarios.py` updated to assert parameters/versions/update button are directly
visible (no accordion) and doctor/command buttons present; ALL OK including Stop section. Geometry
and Doctor/command dialogs verified offscreen. Regression suite (engine argv, preset desc, library
e2e, launcher smoke, config persistence, no-live-writes) green. Still uncommitted.

## 37. Runtime honesty, Doctor encoding fix, Save-button placement, backlog accounting (2026-12-21)

**Doctor crash (user report):** `Run doctor…` showed a Python traceback ending in
`UnicodeEncodeError: 'charmap' codec can't encode characters` at doctor.py's `─` section header.
Cause: the GUI was launched from `Launcher.bat`/`Launcher.vbs` with bare `pythonw` from PATH →
`D:\Works\Python\pythonw.exe` (system Python 3.12.10), whose piped stdout uses cp1251. Fix:
(a) doctor.py call `_stream.reconfigure(errors="replace")` for stdout/stderr and ASCII section
rules `-- section ---`, JSON ASCII-safe; (b) launcher invokes doctor with
`PYTHONIOENCODING=utf-8`, `PYTHONUTF8=1` and decodes UTF-8; dialog now shows 1534-char report with
zero traceback (verified with both system Python 3 and venv).

**System Python vs venv vs standalone:** the project was never a self-contained executable.
`Launcher.bat`/`Launcher.vbs` called bare `pythonw` (system PATH), `setup-deps.bat` pip-installs
`requirements.txt` into system Python, and `scripts/package_release.py` builds a zip of git-tracked
files only (engines download on demand; no Python, no `.venv` bundled). `.venv` was used by our
tests/agent commands, so user-visible runs silently used a different interpreter/dependency set.
`Launcher.bat` and `Launcher.vbs` now prefer `.venv\Scripts\pythonw.exe` when present and only
fall back to PATH `pythonw`. Verified Launcher.bat starts `.venv\Scripts\pythonw.exe` →
responsive EngineBay window (stderr only normal `job tree: active`). **A download-and-run standalone
release is still NOT delivered** — that needs a bundled build (PyInstaller/Nuitka one-folder) or a
shipped embeddable Python; package_release.py does not do that yet. This is an open delivery gap,
not something to claim as done.

**UI corrections from the same user report:** `Save as preset…` moved out of the preset-list card
(which only lists names/applies presets) into the Launch parameters card, with explicit hint that
it saves current engine + parameters + port; Preset card hint now redirects there. The two planner
buttons renamed to user language: `Choose context size…` (was Context & VRAM…) and `Plan GPU/RAM
placement…` (was VRAM fit planner…), with a hint in the card explaining both operate on the current
model/engine/flags, only rewrite Launch parameters, and need Save as preset… to persist.

**Backlog/IDEAS honest state (user asked why only a broken doctor appeared from all promised ideas):**
`BACKLOG.md` "DONE" meant a backend/CLI feature existed, not that it was a coherent user-facing
workflow. Current truth:
- F1 prefix warmup — in GUI, works for llama.cpp-family only.
- F2 doctor — CLI since Dec 14; GUI dialog now works; it was invisible before v3 and broken in v3 until
  this §.
- F3 context picker — dialog exists (Choose context size…), engine/model-aware only via measured
  records/slopes; not a live verdict on the main screen; not linked to F4.
- F4 fit planner — dialog exists (Plan GPU/RAM placement…); GGUF-layout based; meaningful for MoE
  ncmoe/batch; dense models/seppia only get "no expert split" notes; not a full live VRAM planner.
- F5 LRU — only eviction offers for launcher-started servers via launcher_pool; not a full
  memory-bounded multi-model serving/tray manager.
- F6 fields — 18 modelled fields in FieldsDialog; unmodelled flags preserved, not editable in form;
  not a searchable 200+ flag editor.
- F7 autotuner — CLI only (`scripts/autotune.py`), not in GUI; gate is QA+determinism, not PPL.
- F8 D3DKMT — rejected; PDH+DXGI shared/committed only.
- F9 — host guardrail only; no API-key field in GUI (config only).
- F10 — HF cache in Library done.
- IDEAS L1/L2/L3 architecture-priced KV, expert-byte ncmoe and compute/vision budget remain
  CANDIDATE; L4 partial (F3); L5 not full; L6 partial; L7 CLI; L8 rejected; L9 rejected; L10 done;
  L11 open. Do not describe the backlog as fully delivered.
Tests after these fixes: ui scenarios, engine argv, preset desc, launcher smoke, config persistence,
library e2e — exit 0; direct system-python doctor exit 0. Still uncommitted.

## 38. UI rollback to original dark launcher (2026-12-21, user decision)

User judged all experimental interfaces ugly and asked to roll back the interface to the initial
variant before today's edits. Restored `launcher.py`'s original `_build_ui` (Model, llama-server,
Host/Port/warmup, Preset, Launch Parameters, Engine/versions, Command preview, Log, Start/Stop),
original dark `DARK_STYLESHEET`, original `_update_preview` (preview_label), original dark
`_set_status` (with `stopping` branch) and original window geometry (820×850, min 700×500) from
HEAD `26e016f`. All 2026-12-21 redesigned widgets/dialogs/buttons are no longer in the active UI;
experimental launcher copy, preset copy and `test_ui_scenarios.py` were backed up under `%TEMP%`
(`enginebay_experimental_ui_backup_*`) and the test removed from the repo. Restored original
`scripts/test_preset_desc.py`; current engine-argv/config-persistence tests still pass.

**Functional fixes retained** (not interface): Muse-safe ESE preset/live config and `-b 512 -ub 64
-ctk q4_0`, preset engine auto-switch + clearing/custom labels + persistence helpers
(`_persist_ui_state`, `_ensure_engine_binary`, `_set_params_text`), async Stop with correct
busy markers, stale-VRAM-record params check, host/port client sync, doctor cp1251/UTF-8 fix,
and `Launcher.bat`/`Launcher.vbs` preferring `.venv\Scripts\pythonw.exe`. Restored original UI
still references `_paste_params` and `_download_version`; both handlers were re-added so it boots.
Verified: `Launcher.bat` starts responsive `EngineBay — LLM Launcher` via venv; test_preset_desc,
test_engine_argv, test_config_persistence, test_launcher_smoke, test_library_e2e, test_health_timer
all exit 0; doctor via system Python exit 0. Still uncommitted.

## 39. Original dark UI kept; Show preview removed; Doctor button added (2026-12-21)

After the rollback the user asked to keep the original dark UI (it fits and is understood) and make
only two changes: remove the useless `Show preview` checkbox (Check Updates already fetches all
non-draft releases incl. pre-nightly; the checkbox was not wired and update preview cannot work
without showing versions) and add a **Doctor** button. Implemented:
- `_build_ui` no longer creates `preview_cb`; no `preview_cb`/`Show preview` code remains (only a
  historical comment in `_check_updates`).
- `Doctor` button (objectName `browseBtn`, blue) added to the original Start/Stop/Save log/status
  utilities row, opens `_show_doctor_dialog` (820×560 dark dialog, same `doctor.py` report, run
  again/close; verified 1534 chars, no traceback). Original dark stylesheet gained a
  `QPlainTextEdit` rule so the report is dark/readable; dialog margins/spacing use original compact
  10/6px values. No new panels/tabs/accordions/redesign.

**Measured comparison with my rejected two-column variant:**
- Original dark UI: default **820×850**, minimum 700×500; single vertical stack of full-width
  800px groups; 10/6px outer margins, 4px stack spacing, 36px icon buttons, 90px params box,
  80px version list; at 820×850 log view 70px, 0 overlaps/0 out-of-window; Doctor+Start/Stop/
  Save log/status fit in one row.
- My v3 two-column variant: default **1180×1000**, minimum 1180×940 (area +69% vs original);
  each column only 562px at default because equal split; extra hint paragraphs and larger
  margins/spacings/theme padding caused wrapping and taller cards (e.g. Launch parameters group
  grew to ~286-330px, Engine & versions to 344px), and at heights 880-920 rows even overlapped
  until window was raised to 940+. Original fits because it is dense, uses full-width rows,
  reuses small colored/icon buttons and has no explanatory prose; my variant added chrome and
  reduced available row width, then compensated by enlarging the window. Lesson recorded: do not
  mistake two-column layout for density; preserve an existing compact design language and change
  only what was asked.
Tests: preset desc, engine argv, config persistence, launcher smoke, library e2e, health timer all
exit 0; doctor system-python exit 0. Still uncommitted.

## 40. gguf-guillotine — candidate research tool, parked (2026-12-27)

Reviewed https://github.com/disneyyensid6-cmyk/gguf-guillotine at commit `850b517` (repo created
2026-12-26; MIT; 16★, 1 fork, one open issue; no tests/CI/releases at review). It slices MoE
experts directly from GGUF v3 without re-quantization, with a patched `llama.cpp` router-telemetry
scanner and domain-weighted REAP selection; bundled calibration is Qwen4-only.

Read-only checks on our files (no slice written): Qwen4-35B-A3B Q4_K_M `--inspect` → qwen4exp,
41 MoE layers, 256 experts, top-8, 36.08 GB (MoE 20.11, non-MoE 15.96 incl. PLE 14.09);
`--keep 160 --dry-run` auto-loaded the bundled Qwen4 map, projected **28.54 GB (−7.54 GB)**,
retained 88.70% router mass, dropped 68.02% anti-mass, norms in 8.60 s. Gemma-4-26B-A4B heretic
Q4_K_M and Inkling-2-Mini Q4_0/Q8_0 also inspect cleanly (gemma4 30L×128E; inkling2_loop
24L×128E) but need their own calibration (`--keep 64 --dry-run` on Gemma refuses without `--mri`).
Risks: “zero-loss” = no re-quant only; calibration auto-loads by geometry only and covers 40/41
layers; `--out` is opened `wb` without overwrite/source protection; quality exam is 10 tasks and
needle only ~4K; derived copy is outside Rule 0. Video/author claims: 160E on 2060S 8 GB +21%
(51→62 t/s), 10/10 but Arabic/Chinese/Thai gone; 128E code 3/5; 64E 0/5; Engram-drop breaks
speech; 4-bit 160E beats full 2-bit IQ2_XS. Current Q4 seppia baseline is 68.11 t/s at 256K with
~1 GB free and QA 26/26+needle 3/3, so no urgent memory pressure; a plausible future experiment
(if needed) is Q4 160E freeing ~7.5 GB for longer context, not Q6. **Parked**; full note and
re-check plan in `scripts/_research_repos/GGUF_GUILLOTINE.md`; review around 2026-12-29/30.
No launcher code/preset changes.

## 41. PolyStrata tested on our models (2026-12-27)

Installed PolyStrata `v0.2.20-poly.18` (`strata-poly`) in DSH temp with no stock model downloads;
used copies of our Qwen4 Q4_K_M, Gemma4-26B-A4B heretic Q4_K_M and Inkling-2-Mini Q4_0/Q8_0.
All three load in place via strata-poly (Rule 0 passes), at 64K context, on RTX 4070 Ti SUPER 16GB.
Six-sample medians at **64K only**: **Qwen4 103.28 t/s**, Gemma4 99.90 t/s, Inkling 96.51 t/s. These are not comparable with the saved seppia/llama.cpp baselines at 128K/256K/96K; equal-context, equal-flags runs are still required before any cross-engine speed claim. QA high-reasoning
with sufficient budget: Qwen4 26/26, Gemma4 25/26 (factorial miss), Inkling 26/26. Needle 3/3 for
all at 28,250 / 27,364 / 32,640 tokens. Qwen4 tool call correct. Qwen4 (and Inkling) failed the
temp-0 determinism check; Gemma4 was deterministic. **Follow-up on Qwen4 at higher context (same
file):** 128K loaded in 23.4 s and 256K in 18.5 s, needle 3/3 at 56,474 / 112,922 tokens, free VRAM
1210/1115 MB. The six-sample 104.13/101.66 t/s numbers in that follow-up used short prompts with a
high `--max-context` cap; they are NOT filled long-context speed. **Actual filled ~112,940-token
prompt at 256K:** PolyStrata decode 70.5 t/s (predicted 3.545 s / 250 tok), prefill 53.08 s; seppia
v0.6.4 on the same file/prompt decode 67.8 t/s (log 3.686 s / 250 tok), prefill 53.24 s → only ~4%
decode difference, prefill equal. The earlier "104.13 vs 70.56 / 101.66 vs 68.11" cross-engine
comparison is withdrawn. QA remained 64K-only; determinism at temp 0 still fails for Qwen4/Inkling.
Details, setup quirks and gates in
`scripts/_research_repos/POLYSTRATA.md` and `IDEAS.md` §I. Not integrated into the launcher.

## 42. Upstream re-check 2026-12-29: guillotine warning, PolyStrata release still poly.18

- **gguf-guillotine:** README warning dated 29 Dec: Qwen4 160E v2 remains experimental; they
  reproduced incoherent replies and negation errors (e.g. order 600₽ vs «not less than 500₽»);
  original 256E recommended, V2 weights unchanged. Issue #3 reports 160E 3/4-bit much worse than
  original 2/3-bit on a simple riddle, looping while originals solve it; issue #1 slight regressions.
  Decision to defer was correct; no further GPU testing; mark GS1 parked.
- **PolyStrata:** latest release still 0.2.20-poly.18 (tested build). main ahead with Dec 28–29
  bundles: opt-in sm_89 grouped Q8 prefill, CUDA Flash-Decode/K-quant MoE prefill, Win8G/WDDM,
  Metal k256 T=0 determinism, qwen4_same_prefix reverted in serve fixes, etc. Not in our release;
  mostly opt-in/Apple/Metal; no evidence of Windows-CUDA Qwen4 determinism fix. Pin release/wait for
  next release; do not treat moving main as tested. Our test results stand for poly.18 only.

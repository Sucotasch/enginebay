# IDEAS — the register of what we know, tried, rejected and want next

One page to stop re-litigating. Statuses: **ADOPTED** (in presets/workflow), **TESTED**
(measured here, verdict given), **CANDIDATE** (worth an experiment), **REFERENCE** (another
project's mechanism we cannot use directly), **OPEN** (unknown, needs data).

Evidence lives in `RESEARCH.md`, `REVIEW.md` and the `.jsonl` logs next to the bench scripts.

## A. Memory and placement

| ID | Idea | Status | Evidence / verdict |
|---|---|---|---|
| M1 | Put the model's PLE / n-gram table on the CPU (`-ot per_layer_token_embd=CPU`, or a separate `--shard` file) | **ADOPTED** | Qwen4: PLE is 14.08 GB of 36.08; moving it is what makes 16 GB viable. `--fit off` is mandatory or the override is ignored (#33908). llama.cpp's `--ple/--shard` is the cleaner long-term form |
| M2 | Ladder `--n-cpu-moe` instead of guessing | **ADOPTED** | Qwen4 64K: 16 layers = 42.05 t/s at 1302 MB free; 14 = 45.61 at 440 MB (too thin). Dense 27B: eight FFN layers on CPU = 13.68 t/s, no offload at 64K = 34.95 |
| M3 | Never accept a config with < ~600 MB free after load | **ADOPTED** | 96K dense 27B: 39-193 MB free, same binary swung 25.85-33.43 t/s; 88K = 364-376 MB free, 5/5 fast; 92K = 1 dip in 8; 96K = 4/10 slow |
| M4 | Context ceiling per model class | **ADOPTED** | dense 27B: 88K (90112) safe, 92K transitional, 96K lottery. Qwen4: 192K with 20 CPU layers (34.59 t/s), 256K with 24 (29.23), both validated with real 185K/249K prompts |
| M5 | Fit planner: read the GGUF header, budget GPU/RAM/SSD + KV + buffers + sidecars before load, re-plan live | **CANDIDATE** | giga-strata does exactly this (its Windows server is RTX 50 only, so borrow the idea, not the app). We have `vram_records.json` + a guard; a preview panel turns the headroom law into UI |
| M6 | Per-expert adaptive residency driven by recorded routing | **CANDIDATE** | seppia (`kernels/moe/cache.cu`), magnitude (experts watcher: residency/horizon/overflow/resize/prefetch), SmallTide (routing priors). Our `--moe-cache-mib` is a plain LRU; a reachable experiment is recording routing and reordering warm-up |
| M7 | Elastic KV (`--kv-grow`) and 2-bit trellis KV (SealKV) | **REFERENCE** | kernel-level in seppia; llama.cpp has neither. Low priority for us: our KV is ~10 KiB/token at Q8_0 on Qwen4 and ~1.4 GB at 88K on the dense 27B |

## B. Speculation

| ID | Idea | Status | Evidence / verdict |
|---|---|---|---|
| S1 | MTP draft on our Qwen4 file | **TESTED - reject (file-specific); retest with the new head** | 34.34 vs 42.05 t/s and 385 vs 1302 MB free: our 4 Dec file has a 7 MB nextn stub the loader calls unused. The official MTP was updated twice (7 and 8 Dec) and GGUFs rebuilt (ggml-org 7 Dec, unsloth 9 Dec) - retest with a new-revision sidecar |
| S2 | DFlash drafter | **TESTED - reject on that file** | 4.11 vs 12.78 t/s on the dense 27B: the drafter's own 262144 context ate the headroom and the target spilled. Note unsloth now ships a 240 MB DFlash Q4_K_M for Qwen4 - the cost may be different there |
| S3 | Method ranking from a team that measured it | **CANDIDATE** | magnitude's doc: None -> MTP -> DFlash -> DSpark -> DFlash2 -> **LiLiCorr** (fastest). Our b13045 already advertises `draft-lilicorr` and `draft-dspark`; we never tried either |
| S4 | Suffix/ngram drafting corpus built from local agent history | **CANDIDATE** | seppia `suffix-build --from opencode --from claude --since 90d`; llama.cpp has `ngram-simple`, `ngram-map-k`, `ngram-map-k4v` |
| S6 | Copy the community llama.cpp recipe for Qwen4 on 16 GB (`-ub 1024`, `--moe-cache-mib` with `--n-cpu-moe`, `draft-mtp`) | **CANDIDATE (free)** | r/LocalLLaMA: 30-35 -> 60-70 tok/s and 500 -> 1000-1300 t/s prefill at 128K on a 16 GB card with only arg changes |
| S5 | Tuning draft depth/confidence beyond defaults | **TESTED - reject** | The Habr author swept it on seppia and concluded "the authors' defaults are best" |

## C. Serving and agent ergonomics

| ID | Idea | Status | Evidence / verdict |
|---|---|---|---|
| A1 | Warm and park the agent's system+tools prefix at startup | **CANDIDATE** | seppia `warmup --preset opencode --kv-disk auto`: 0.97 s -> 0.40 s TTFT. We have `--cache-ram` but nothing pre-builds the prefix |
| A2 | `doctor` that reports GPU, sidecars (MTP/draft/vision), KV cache, model files | **CANDIDATE** | seppia `doctor`; our `engine_diag` + per-engine preflights cover the parts, not the summary |
| A3 | Anthropic-compatible endpoint so Claude Code/Hermes tooling can attach | **REFERENCE** | seppia exposes `/v1/messages`; llama-server does too. Nothing to add |
| A4 | Server-side think-block guard (mask stop tokens while thinking) | **REFERENCE** | A fork fixed "empty diff" by masking stop tokens inside an open think block; if we ever see truncated reasoning, this is the class of bug |
| A5 | LoRA adapters on the serving engine (`--lora PATH[:SCALE]`) | **REFERENCE** | llama.cpp supports `--lora`; seppia needed a fork to add it. Worth remembering when a task wants a style/behaviour adapter |

## D. Engines (where we stand)

| Engine | Status | Gating fact |
|---|---|---|
| llama.cpp | **ADOPTED (primary)** | supports qwen4exp since #33626 (b13004+); nightlies lag commits (latest published b13171, Dec 11, while qwen4 fixes land daily) |
| beellama.cpp | **ADOPTED (KVarN + MoE)** | v0.5.1 added **Inkling 2 / Inkling 2 Mini with speculative drafting** and a looped-model KV-locality fix; still **no qwen4exp**; non-deterministic at temp 0 with host experts (both Gemma files) |
| ik_llama.cpp | **ADOPTED (dense trellis)** | the only reader of the IQ4_KT/KS file: 35.08 t/s / 1221 pp at 88K, 694 MB free - the only fast AND safe 88K dense config |
| Strata | **REMOVED for dense, RE-OPEN for big MoE** | v0.2.30 ships Qwen4 engines (0.1.79); **Unsloth** and **Quartermaster** both use Strata exactly for MoE bigger than VRAM. Quartermaster reports Qwen4 at **256K on 24 GB, ~100-130 tok/s** with measured defaults, and switches Strata's own scheduler and any quality-changing shortcuts off. Needs its own repack (`qwen4_split_gguf.py` + `iq_pack.py`, `q4_lite`) |
| NInfer | **WATCH** | still the only engine that made Inkling 64K usable (32.28 t/s, 1072 t/s at 49K); `.ninfer`-only; no qwen4; #357 closed |
| magnitude | **WATCH** | 18.7k stars, qwen4exp family in Rust, tiered prefetch, no drop-in binary (own server on :10100) |
| seppia (sfumato-ai) | **CANDIDATE** | GGUF-native, Windows sm_89 build, `--embed-host` PLE, `--vram-budget` 128K on 12/16 GiB; **community fork timoncool/seppia** is 21 commits ahead with Windows builds and IQ int8 fast paths (+22% on IQ4: 514 vs 421) |
| SmallTide | **CANDIDATE (2nd)** | our card listed by name, DXGI residency budget (the accounting lie we measured), but needs a 46.9 GB NVFP4 checkpoint + 16.9 GB expert store and is approximate (~96% top-1) |
| atomic-engine | **WATCH** | r5 binaries identical to r4; adds a manifest only |
| BasinKV, vllm-windows, 1Cat-vLLM, Lvllm | **REJECTED** | sparse KV for 24-80 GB / dormant / SM70-only / NUMA-cluster + safetensors |

## E. Measurement discipline (hard-won)

| ID | Rule | Why |
|---|---|---|
| P1 | One process per config; wait until the PID is gone AND free VRAM is back at baseline | Starting seconds after a kill spills from the first token: same config gave 16.03 t/s / 1096 pp vs 5.22 / 33.2 |
| P2 | `-c` is capacity, not live context; quote the context with every number | 96K vs 64K numbers are not comparable, and 96K was a lottery |
| P3 | Check determinism at temp 0 before trusting an A/B | beellama with host experts returns different text for the same prompt on two files |
| P4 | Vendor numbers do not survive a different OS/machine | seppia README 854 tok/s -> 421 on a 4090 under Windows; our own 40.8 -> 35.1 after a file change |
| P5 | Gates before praise: needle 3/3 at depth, QA pack (math/code/mcq/determinism/loops) | Qwen4 Q4_K_M 25/26; heretic Gemma 26/26; both clean of loops |

## F. Next experiments, ranked by cost/benefit

1. **seppia on our card** (~31 GB UD-IQ4_XS + 600 MB Windows build, or 240 MB DFlash drafter): the only candidate that documents 128K on 16 GiB, and the Habr data says 412-514 t/s on a 4090. Compare against our 42 t/s at 64K / 34.6 at 192K.
2. **`draft-lilicorr` + `draft-dspark` on b13171** for the dense 27B and Qwen4 (free: flags exist).
3. **New-revision Qwen4 MTP** (`unsloth` 9 Dec sidecars) with `-n 1`, then 3, watching #33673.
4. **Fit planner** in the launcher (no engine work, daily value).
5. **Prefix warmup** button.
6. **Routing-prior expert cache** experiment (record, reorder warm-up).
## G. Launcher architecture and UX (harvested from five launchers, 2026-12-13)

| ID | Idea | Status | Source / why |
|---|---|---|---|
| L1 | Price the KV cache per architecture (SWA / recurrent / hybrid / GQA / full-attention intervals), not one formula | **CANDIDATE** | Quartermaster does this; our per-preset measured numbers do not transfer to new models |
| L2 | Derive `--n-cpu-moe` from the model's expert byte fraction | **CANDIDATE** | Quartermaster; replaces our manual ladders as the starting point |
| L3 | Charge the compute buffer and the vision tower (largest image) in the load budget | **CANDIDATE** | Quartermaster calls the compute buffer "the one large-vocab models silently spill on" - our 600 MB rule is the empirical version of this |
| L4 | Context picker with a memory estimate per option, remembered per model | **CANDIDATE** | official `ggml-org/Llama-Windows` |
| L5 | Memory-bounded multi-model serving: keep what fits, 1 GiB safety margin, LRU eviction | **CANDIDATE** | official Llama-Windows; matches the admission/shed split we documented |
| L6 | Every computed value editable, argv two-way synced, unmodelled flags preserved verbatim | **CANDIDATE** | Quartermaster; the honest flag UI |
| L7 | Bayesian (Optuna TPE) auto-tuner over flags with `llama-perplexity` gating | **CANDIDATE (high value)** | llama-launcher: threads, batches, fit, KV types, draft settings; cache-changing trials validated by PPL; failures get finite penalties |
| L8 | Live VRAM from D3DKMT + PDH (NVIDIA/AMD/Intel) instead of vendor tools | **CANDIDATE** | Quartermaster; we have PDH+DXGI only |
| L9 | Key the router even on localhost; dashboard on 127.0.0.1 | **CANDIDATE** | LlamaForge |
| L10 | Recognise the Hugging Face cache as a model source | **CANDIDATE** | Llama-Windows stores models there and shares them with llama.cpp |
| L11 | Let `--fit` size ctx/ngl for models we have not measured | **OPEN (contradicts our data)** | LlamaForge relies on it; our measurements say fit under-reserves and ignores `-ot` (#33908). Maybe fit is fine when we do not pin anything and the model is not PLE/backbone-split |

## H. Model surgery — gguf-guillotine (experimental, parked 2026-12-27)

See `GGUF_GUILLOTINE.md` for our read-only checks, numbers, risks and the re-check plan.

| ID | Idea | Status | Evidence / verdict |
|---|---|---|---|
| GS1 | Physically prune low-salience MoE experts directly in GGUF v3 (no re-quantization), possibly freeing memory for longer context or higher quant | **PARKED — upstream 160E v2 quality warning (2026-12-29)** | Rule 0 still excludes it as a normal preset (derived copy). Upstream README now reproduces incoherent replies and negation errors on 160E v2; issue #3 says 160E 3/4-bit is much worse than original 2/3-bit and loops; original 256E recommended. No further GPU testing; do not use V2. |

## I. PolyStrata engine candidate (tested 2026-12-27)

Full results: `POLYSTRATA.md`.

| ID | Idea | Status | Evidence / verdict |
|---|---|---|---|
| P1 | Add PolyStrata `strata-poly` as another GGUF-in-place engine | **CANDIDATE — tested, not integrated; long-context speed gain not shown** | Rule 0 passes; 64K short-prompt medians: Qwen4 103.28, Gemma4 99.90, Inkling 96.51 t/s; QA 26/26 (Qwen4 high reasoning), Gemma4 25/26, Inkling 26/26; needle 3/3. Qwen4 loads at 128K/256K and passes needle 3/3 (56K/113K-prompt tokens), but the 6-sample medians 104.13/101.66 were short prompts at high capacity; with a **filled ~112,940-token prompt** PolyStrata 70.5 t/s vs seppia v0.6.4 67.8 t/s (~4%), prefill equal (~53.1/53.2 s). Open gates: Qwen4/Inkling nondeterministic at temp 0; QA at 128K/256K not run; Inkling small-card flags; longer contexts only on Qwen4. |

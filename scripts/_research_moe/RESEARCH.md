# MoE Offload Research — Qwen3.6-35B-A3B & Gemma-4-26B-A4B on RTX 4070 Ti SUPER 16GB

Collected 2026-09-10 via Hermes web-tools bridge. All claims cite their source.
Target hardware: RTX 4070 Ti SUPER 16GB VRAM, i7-5820K (6C/12T, DDR4 quad-channel),
64GB RAM, CUDA 13.x, engines: beellama v0.4.5-cuda-13.3 / llama.cpp upstream / ik_llama manual build.

## Sources (full texts in this dir)

| ID | Source | What it gave |
|----|--------|--------------|
| DS | gist.github.com/DocShotgun/a02a4c0c0a57e43ff4f038b46ca66ae0 ("Guide to optimizing inference performance of large MoE models across CPU+GPU using llama.cpp and its derivatives", by Doctor-Shotgun with Geechan's ik_llama section) — `ds_guide.txt` | Core MoE offload mechanics, -ot syntax, n-cpu-moe semantics, batch tuning, ik_llama flags |
| HF | huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide (HF mirror of the same guide) — `hf_blog_guide.txt` | Same content, published Jan 30 2026; ik_llama threshold formula |
| UB | gist.github.com/ubergarm/0f9663fd56fc181a00ec9f634635eb38 ("Qwen3 235B and 30B MoE Quant Benchmarking Roundup") — `ubergarm_bench.txt` | ik_llama -fmoe flag usage on Qwen3-30B-A3B; llama-sweep-bench methodology; layer importance data |
| QML | quantml.org/guides/gemma-4-gguf ("Gemma 4 GGUF — stack overview") — read via `w_quantml.json` | Gemma-4-26B-A4B architecture numbers (128 experts, 8 active + 1 shared, 3.8B active / 25.2B total), UD-Q4_K_XL ≈ 17.1 GB, KV q4_0 = 75% savings vs f16, --no-mmap for snapshot stability, L40S 50-60 t/s full-VRAM baseline |
| G3060 | github.com/julien9679/Gemma-4-26B-A4B-on-RTX-3060-12GB — read via `w_gemma3060.json` | 12GB-VRAM recipe: IQ2_M 9.97 GB full-fit + turboquant 3-bit KV (fork-only), -c 32768, ~40-55 t/s, 10.5/12 GB used. NOT our path (we have 16GB and no turboquant fork), but proves ctx 32K fits when weights+KV ≤ VRAM |
| ALT1 | aliteq.com/llama-cpp-moe-offloading-run-bigger-models-less-vram-2026 (S1 of w_moe1) | Background only |
| SMELT | smeltcore.com/recipes/qwen3-35b-moe-on-rtx-4070-80-tok-s-local-llm-guide/ (S1 of w_moe2) | RTX 4070 12GB + Qwen3-30B-A3B Q4_K_M via CPU-offload: ~12GB VRAM claim (unvalidated detail) |

## Extracted facts (each tied to source)

### MoE offload mechanics (DS)
1. MoE = Attention + Dense FFN (optional) + Shared expert FFN (optional) + Routed expert FFN. First three are "always active" per token → belong on GPU. Routed experts are the bulk of size but activate fractionally → offload to CPU.
2. Basic config: `-ngl 999 --cpu-moe` (or `-ot "exps=CPU"`). All attention+dense+shared+KV on GPU, routed experts on CPU.
3. Fill leftover VRAM with routed expert layers: `-ot "blk\.([0-9]|[1-2][0-9]|30)\.=CUDA0,exps=CPU"` = layers 0-30 fully on GPU (incl. their experts), rest experts → CPU. First pattern takes priority, comma-separated list.
4. `--n-cpu-moe N` is the built-in equivalent: N layers' routed experts to CPU, **counting from the HIGHEST layer number**. Off-by-few vs explicit -ot when dense-FFN layers sit at the model start.
5. llama.cpp mainline: disable auto-fit with `-fit off` while tuning (clear OOM signal).
6. Prompt processing (PP) with CPU+GPU split: llama.cpp "op offload" copies CPU weights to GPU for a batch; default trigger = 32 tokens (mainline) / `32 * total_experts / active_experts` (ik_llama). Qwen3.6-35B-A3B: 128/8 → threshold ≈ 512 tokens.
7. PP batch tuning: `-b` (logical, default 2048) and `-ub` (physical, default 512); ub ≤ b; **DS recommends -b 4096 -ub 4096** for CPU+GPU MoE. Higher ub = more VRAM for compute buffer → may need fewer GPU expert layers.
8. `GGML_OP_OFFLOAD_MIN_BATCH` env (mainline) / `-cuda offload-batch-size=32` (ik_llama) tune the trigger threshold.
9. ik_llama-specific: `--merge-qkv` (merge Q/K/V attention tensors, no penalty when attention on GPU, needs same quant type on Q/K/V), `-gr` graph reuse (small gain), `-smgs` split-mode graph scheduling (may crash with tensor overrides), `-mla 3`/`-amb 512` (DeepSeek-arch only, not Qwen/Gemma), `-sm graph` (multi-GPU only — not us).
10. `llama-sweep-bench` (ik_llama only) = THE benchmark tool, repeatable, substitute for llama-server. **Use it for our tests.**
11. NUMA advice is Linux-only (numactl etc.) — irrelevant on our single-socket Windows box.

### ik_llama -fmoe flag (UB)
12. ubergarm launches Qwen3-30B-A3B on ik_llama with `-fmoe` + `-fa -ctk f16 -ctv f16 -c 262144 -ngl 99 -t 1`. -fmoe is ik_llama's fused-MoE optimization.

### Gemma-4-26B-A4B specifics (QML)
13. Architecture: 128 experts, 8 active + 1 shared, 3.8B active of 25.2B total. Decode speed ∝ active params.
14. Weights sizes: UD-Q4_K_XL ≈ 17.1 GB (too big for full-fit on 16GB with KV; that's why offload). mmproj-F32 ≈ 2.0 GB (vision, optional).
15. KV cache f16 ≈ 3 GB at moderate ctx on 48GB card (scaled numbers); **q4_0 KV = 75% savings vs f16** (QML "Aggressive KV cache" lever).
16. --no-mmap: "treated as required, not optional" in QML's snapshot setup (restore semantics), DS uses it too for CPUmaxx; on Windows with 64GB RAM it also avoids double-buffering during load. Cost: slower startup, RAM spike while loading.
17. Concurrency levers: --parallel N splits ctx. We are np 1 (single user).

### Gemma-4 on 12GB (G3060)
18. Full-fit alternative: IQ2_M 9.97 GB + 3-bit KV (turboquant fork only) + -c 32768 = 10.5/12 GB, 40-55 t/s. Our Q4_K_M heretic file is 15.7 GB → cannot full-fit; must offload experts. (G3060 chose smaller quant instead of offload; both paths valid, offload keeps Q4 quality.)

### Qwen3.6-35B-A3B specifics (our GGUF header + UB/SMELT cross-ref)
19. Our file: Q6_K, 26.6 GB, arch qwen35moe, ctx 262144, 40 blocks, 733 tensors, 128 experts/8 active (A3B ⇒ ~3.3B active), mtp draft file available (mtp-Qwen_Qwen3.6-35B-A3B-Q8_0.gguf, 1.9 GB).
20. SMELT (RTX 4070 12GB, Qwen3-30B-A3B Q4_K_M 18.6 GB weights): "experts live in RAM, ~12 GB VRAM" — i.e. all routed experts off CPU-side, attention+shared on GPU. 80 t/s claimed in title (not independently verified).
21. MTP draft: llama.cpp speculative decoding with a draft model = -md <draft.gguf> --draft-max N. For Qwen3.6-35B-A3B the mtp-*.gguf is the official draft. Gains depend on acceptance rate; Qwen3-30B-A3B MTP acceptance reported high (~70-80% in Qwen3 Next announcements — TODO verify).

## Derived plan for OUR hardware (not yet benchmarked — to test)

Common base: `-ngl 999 --cpu-moe` (or -ot "exps=CPU") + `-fa on` + KV q4_0 both (AGENTS constraint: q4_0 KV on upstream; beellama → kvarn5/kvarn4 if supported for this arch — check beellama logs) + `-np 1` + `--jinja` + reasoning off (Gemma) / auto (Qwen3.6 per AGENTS: upstream Qwen3.6-27B uses off; 3.6-35B-A3B to be tested) + `-t 5 -tb 6` (our CPU) — DS says threads for CPU experts matter; our 6C/12T needs testing (t 5 leaves 1 for OS/GPU driver).

Qwen3.6-35B-A3B Q6_K (26.6 GB): weights total 26.6 GB, experts ≈ (26.6 × ~90% routed) — plan: attention+shared+first-K-layers' experts on GPU. Start `--n-cpu-moe 24` (of 40) ≈ 60% experts CPU; tune by VRAM. -b 2048 -ub 2048 (DS recommends 4096 but our i7-5820K DDR4 bandwidth is the constraint; sweep 1024/2048/4096).
Then: -md mtp draft test on top of the winner.

Gemma-4-26B-A4B Q4_K_M heretic (15.7 GB): 30 blocks, 128 experts/8+1 shared. `--n-cpu-moe 12` start (of 30) ≈ 40% experts CPU; tune. KV q4_0. Reasoning off. mmproj optional — skip for now (chat only).

Benchmark protocol (per DS #10): llama-sweep-bench where available (ik_llama build), else llama-server + /health + timing a fixed prompt via API with stream:false and reading "tokens per second" from server logs (eval metrics in response usage). Variants per model: n-cpu-moe sweep {baseline-999-all-CPU, n/2, n/4, 0-cpu-moe-if-fits} × ub {1024, 2048, 4096} — 9-12 runs, 3-5 min each on our CPU.

## Open questions to resolve in benchmarks
- beellama: does it accept --n-cpu-moe (it's upstream-based)? kvarn cache for qwen35moe/gemma4 arch? (log check)
- ik_llama build: qwen35moe arch support? (build is old-ish; check)
- Does -fmoe exist in current ik_llama release? (UB used it)
- MTP draft acceptance on Qwen3.6-35B-A3B: real speedup?

---

## BENCHMARK RESULTS (2026-09-10, live, port 8099, beellama v0.4.5-cuda-13.3)

Hardware as stated in header. Server protocol: load → /health → PDH VRAM snapshot →
tg (220-tok story gen) → pp (4.2k-tok summary prompt). Full log: `server_96k.jsonl`,
`upstream_96k.jsonl`, `qwen_results.txt`, `qwen_edge.txt`, `gemma_results.txt`,
`gemma_edge.txt`, `final_ctx_results.txt`.

### llama-bench screening (tiny ctx, pp512/tg128)
Qwen3.6-35B-A3B Q6_K: ncmoe 40→20.6 t/s, **20→35.4**, 10→6.3 (WDDM spill!), 5→4.9 (spill).
Gemma-4-26B Q4_K_M: ncmoe 30→17.0, 15→32.4, 8→48.7, **4→68.9**, 2→21.5 (spill), 0→13.9 (spill).
KEY INSIGHT: fewer CPU experts ≠ faster — once GPU part exceeds VRAM, the driver
silently spills to shared memory and t/s craters (6-9 t/s). The optimum is the LARGEST
GPU expert share that still fits, not the smallest CPU share.

### beellama server @ 96K ctx (the real preset budget)
Qwen (KV q4_0, -b 2048 -ub 512 -t 5 -tb 6):
| ncmoe | tg t/s (runs) | pp t/s | free MB |
|---|---|---|---|
| 20 | 33.0 / 26.1 | 432/413 | 83-150 ← blade edge, flaky |
| **21** | 26.0 / 30.2 / 30.8 | 418-421 | **~650 stable** |
| 22 | 28.4 / 28.8 / 29.3 | 396-398 | ~1280 |
| 24 | 28.6 | 352 | 2535 |
| 18 | 8.66 (kvarn) — SPILL | 34.6 | 102 |
MTP draft (+1.9 GB, ncmoe22/24/26): 24.0-27.5 t/s — NEVER beats pure; rejected.
KVarN (kvarn5/kvarn4): qw ncmoe20→28.0 (vs 33.0 q4_0); gm ncmoe4→34.0 (vs 54.3) — REJECTED for MoE.
ub1024 (ncmoe20): 10.9 t/s, free=91 — DS's big-batch advice inverts at the VRAM edge; keep ub 512.

Gemma (same base):
| ncmoe | tg t/s (runs) | pp t/s | free MB |
|---|---|---|---|
| 4 | 54.3 / 43.8 | 1826/1648 | 158-162 ← blade edge |
| 5 | 48.9 | 1635 | 238 |
| **6** | 48.2 / 46.6 / 47.2* | 1527/1511 | **~700 stable** |
| 8 | 40.3 | 1232 | 1635 |
| 10 | 39.4 | 1028 | 2536 |
(*t6 run 40.1 — threads 6 worse; keep t 5)

### Engine comparison (winner configs)
| config | beellama | upstream b10712 |
|---|---|---|
| Qwen ncmoe21 | ~29.5 t/s | 26.8 t/s |
| Gemma ncmoe6 | ~47 t/s | 42.7 t/s |
beellama v0.4.5 wins both → beellama is the engine for MoE presets.

### ik_llama 15dddc6 (manual build, MSVC 19.44, 2026-08-30) — `ikllama_96k.jsonl`
| config | tg t/s | pp t/s | free MB |
|---|---|---|---|
| qw ncmoe21 | 26.5 | 159 | 614 |
| qw ncmoe20 | 26.6 | 154 | 110 ← less headroom than beellama's same config |
| gm ncmoe6 | 24.0 | 131 | 110 |
| gm ncmoe4 | 27.1 | 138 | 127 |
| qw ncmoe21 + `-t 1` (ubergarm's advice) | 12.1 | 167 | — EPYC-rig advice, harmful on 6-core |
| qw ncmoe21 + `--no-fmoe` | server died rc=1 — flag incompatible with this build/arch combo |

ik_llama LOSES on both MoE models vs beellama (qw 26.5 vs 29.5; gm 24.0-27.1 vs 47.5) and
uses MORE VRAM for the same ncmoe (holder 14962 vs 14930; the -fmoe path adds buffers).
pp is dramatically worse (130-160 vs 420-1530 t/s) — the build's CUDA paths for the new
qwen35moe/gemma4 archs lag beellama's. Its fused-MoE optimizations target DeepSeek-class
rigs (big EPYC + 300 GB RAM), not ours. beellama v0.4.5 = THE MoE engine on this box,
unanimously across all three engines tested.

### FINAL WINNERS (measured, reproducible)
- **Qwen3.6-35B-A3B (agentic MoE)**: `--n-cpu-moe 21` + q4_0 KV + `-b 2048 -ub 512 -t 5 -tb 6` → ~29-31 t/s tg, ~420 t/s pp, 650 MB VRAM headroom, 96K ctx.
- **Gemma-4-26B-A4B (heretic)**: `--n-cpu-moe 6` + q4_0 KV + same base → ~47 t/s tg, ~1500 t/s pp, 700 MB headroom, 96K ctx.
- MTP draft: rejected (slower in all tested combos — 3B-active MoE leaves no VRAM for the draft and acceptance doesn't cover the cost).
- KVarN cache: rejected for MoE archs (it's a dense-qwen35 optimization; on qwen35moe/gemma4 it costs both VRAM and speed).
- Blade-edge configs (qw20 33 t/s, gm4 54 t/s) exist but live with <160 MB free — one dwm spike from WDDM spill; NOT preset material on a desktop system.

### Notes on sources vs measurements
- DS guide's `-b 4096 -ub 4096` recommendation: inverted at our VRAM edge (ub1024 already spilled) — the guide targets 300GB-CPU-weight rigs, not ours.
- DS `--n-cpu-moe counts from highest layers` (upstream): beellama counts from FIRST layers (verified in help text + probe logs: n_slots/n_gpu_layers behaviour identical, speed cliff symmetric).
- QML's q4_0-KV-75%-savings: confirmed directionally (our 96K q4_0 KV fits where f16 wouldn't).
- SMELT's "80 t/s on RTX 4070 Qwen3-30B-A3B Q4_K_M": their file is 18.6 GB vs our Q6_K 26.55 GB — different quant, not comparable; our Q6_K Qwen result (29.5) vs their Q4 (80 t/s claimed) is quant+claim, unmeasured by us.

## MoE EXPERT CACHE CAMPAIGN (2026-10-10, upstream b11541-cuda-13.4, port 8099)

Upstream merged PR #29887 (2026-10-07, port of the qvac-fabric MoE cache by ggml
maintainer am17an; multi-GPU in #30112 on 2026-10-08): `--moe-cache-mib N` — an
LRU cache of host-resident experts in VRAM; decode-batch MUL_MAT_ID runs on the
GPU, only misses upload over PCIe. Decode batches only (≤ 32 tokens); large
batches (prefill) keep the regular offload path.

### Measured (scripts: bench_moe_cache.py, bench_moe_cache_steady.py, bench_moe_hybrid.py; logs: moe_cache_b11541.jsonl, moe_cache_steady.jsonl, moe_cache_hybrid.jsonl, dense_b11541.jsonl)

All experts in RAM (`-cmoe`) + cache, 96K, q4_0 KV, -t 5 -tb 6, b 2048, ub 512:

| Model | cache MiB | cold tg (220-tok shot) | **steady tg** (warm LRU, 2×250-tok) | pp | free MB |
|---|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B Q6_K | 9000 | 25.7 | — | 216 | 3481 |
| Qwen3.6-35B-A3B Q6_K | 10500 | 28.8 | 36.0 | 228 | 1988 |
| Qwen3.6-35B-A3B Q6_K | 11500 | 27.8 | **40.8** (42.1/39.5) | 251 | 1043 |
| Gemma-4-26B-A4B Q4_K_M | 8500 | 44.4 | — | 707 | 2973 |
| Gemma-4-26B-A4B Q4_K_M | 9500 | 46.9 | 65.8 | 836 | 1979 |
| Gemma-4-26B-A4B Q4_K_M | 10500 | 46.0 | **72.2** (74.7/69.7) | 1101 | 1006 |

vs the beellama winners above: **qw +38% / gm +52% decode**, but pp drops
−40% / −28%. Cache benefit scales with size to the VRAM edge; steady state
needs a warmed LRU (first ~200 tokens run 25–47 t/s — cold-start is real).

### Winners → new presets (ADD-only)
- **Qwen3.6-35B-A3B (MoE cache)**: base + `-cmoe --moe-cache-mib 11500` → 40.8 t/s steady tg (engine needs the cache: upstream ≥ b11541 **or beellama ≥ v0.4.9** — see the 2026-11 campaign below).
- **Gemma-4-26B-A4B (MoE cache)**: base + `-cmoe --moe-cache-mib 10500` → 72.2 t/s steady tg.
- Chat/agentic presets: the cache pair. Prompt-heavy work: keep (Bee MoE) — 420/1530 pp vs 251/1101.

### Measured negatives (this campaign, do not retry)
- **`--fit` + `--moe-cache-mib`**: fit under-reserves for the cache (free ~200 MB
  after load) → WDDM spill → **qw 3.65 t/s**, gm 13.5 t/s. The VRAM-edge law hits
  the auto-planner too; with the cache as a VRAM consumer, place experts
  explicitly and size the cache by hand.
- **Cache beyond 11500/10500**: would breach the ~600 MB reserve (free 1043/1006
  already) — one dwm spike from spill.
- **Cold-start benchmarking**: single 220-token shots under-report the cache by
  ~30–45% (qw 27.8 cold vs 40.8 steady) — always warm up before measuring.
- **Dense Qwen3.8-27B on b11541**: the new GDN warp kernel (#30087) changed
  nothing here — IQ4_XS-pure + the upstream preset params: 12.08 t/s (b11541) vs
  12.29 t/s (beellama v0.4.7); that preset is CPU-FFN-bound
  (--override-tensor 8 ffn layers = ~1.1 GB per token on the i7-5820K). ik_llama
  IQ4_KT 35.9 t/s stays the dense reference. `--cpu-mtp`: NOT merged upstream
  (#29618/19/20 all closed). `--cache-ram` = RAM prompt-state cache (PR #16391),
  not a decode feature.

## ENGINE A/B AFTER llama.cpp v1.0.0 (2026-11-13/14)

Upstream shipped **v1.0.0** (2026-11-13, marker release, binaries in the nightlies) with
a reworked MoE cache (LRFU/ClassLRU replacement, `--moe-cache-cpu-share`, no CPU wait on
hits), FP8 KV, and CUDA decode work (few-row MMQ/MMVF, MoE layout linearization).
beellama rebased onto upstream master `d327bf1f0` (2026-10-25) in **v0.4.9**, so it now
carries `--moe-cache-mib` too (without `--moe-cache-cpu-share`).

Engines installed for this run (both CUDA 13.5, driver 610.62, DLL check clean):
`llama.cpp/versions/b12366-cuda-13.5/` (1.0.0-dev, build 12366),
`beellama.cpp/versions/preview-v0.5.0-cuda-13.5/` (0.5.0, build 13125).

### Cache path (`-cmoe --moe-cache-mib 11500/10500`), steady warm LRU
scripts: `bench_cache_engines.py` - log: `cache_engines_2026-11.jsonl`

| Model | b11541 (Oct control) | b12366 (ClassLRU) | beellama v0.5.0 |
|---|---:|---:|---:|
| Qwen3.6-35B-A3B | 40.82 (41.55/40.10) | 42.32 (44.35/40.30) **+3.7%** | **43.82** (45.68/41.95) **+7.3%** |
| Gemma-4-26B-A4B | 71.80 (74.76/68.83) | **74.48** (78.03/70.92) **+3.7%** | 73.28 (76.47/70.09) +2.1% |
| pp (qw/gm) | 251 / 1119 | 257 / 1121 | 249 / 1071 |

The control reproduces the October numbers exactly (40.82 vs 40.81; 71.80 vs 72.2), so the
protocol is comparable. Gains are real but small (+2...+7%), and the within-config spread
(first vs second measured gen) is +/-5-10% - treat them as "new engines are not slower and
are slightly faster", not as a step change.

### No-cache path (`--n-cpu-moe 21/6`), what the v1.0.0 CUDA work does to our (Bee MoE) presets
scripts: `bench_nocache_engines.py` - log: `nocache_engines_2026-11.jsonl`

| Model | bee v0.4.5 | b11541 | b12366 | bee v0.5.0 |
|---|---:|---:|---:|---:|
| Qwen3.6-35B-A3B | **31.37** | 30.62 | 30.48 | 30.29 |
| Gemma-4-26B-A4B | 47.62 | 46.42 | 47.89 | **48.89** |
| pp qw | 410 | 415 | **426** | 423 |
| pp gm | 1539 | 1513 | 1550 | **1576** |

**No measurable win**: all decode values sit inside the +/-5% run noise. The few-row
CUDA kernels and the MoE layout linearization do not move our expert-offload path
(the bottleneck there is PCIe/RAM reads of experts, not the MMQ shape).

### Verdict
Nothing must change: (Bee MoE) presets stay as they are; the (MoE cache) presets gain
only ~2-7% from newer engines, which is inside the noise band of a single evening.
b11541 stays a valid cache engine; b12366 is fine too and carries the newer code.
Do not churn preset numbers for single-digit noise.

### Dense (non-MoE) presets on the new engines
script: `bench_dense_engines.py` - log: `dense_engines_2026-11.jsonl`
Model: `qwen3.8-27b-IQ4_XS-pure.gguf` (the file `vram_records.json` pairs with the
beellama dense presets). Two independent sessions - the second exists because the
first one's numbers were depressed by machine state (free VRAM 227-295 MB, i.e. the
blade edge our own VRAM-edge law warns about):

| Config | Run | tg t/s | pp t/s | prompt-cache repeat |
|---|---|---:|---:|---:|
| beellama v0.4.7 (Bee KVarN pure) | 1 | 16.52 | **1032.9** | 0.81 s (5.1x) |
| beellama v0.5.0 (Bee KVarN pure) | 1 | 19.22 | 812.8 | 0.84 s (6.2x) |
| beellama v0.4.7 (Bee KVarN pure) | 2 | **23.03** | **1032.7** | 0.77 s (5.3x) |
| beellama v0.5.0 (Bee KVarN pure) | 2 | **23.29** | 836.5 | 0.76 s (6.6x) |
| b11541 (llama.cpp upstream) | 1 | 12.93 | 861.7 | 0.61 s (8.0x) |
| b12366 (llama.cpp upstream) | 1 | 13.42 | 926.8 | 0.62 s (7.3x) |

**What is real and what was noise:**
- **tg on KVarN is equal** (23.03 vs 23.29 in the clean session). The "+16%" of run 1 was
  machine-state noise, not an engine win: run 1's baseline was depressed to 16.5.
- **pp on beellama v0.5.0 is a reproducible regression: -19%** (1032.9 -> 812.8 in run 1,
  1032.7 -> 836.5 in run 2). Likely the KVarN rework for upstream's model-owned
  no-allocation mode. Do NOT upgrade the dense KVarN presets to v0.5.0 for prompt-heavy
  work; v0.4.7 keeps the prefill.
- **Prompt-cache repeat is unchanged** (0.76-0.84 s vs 0.77-0.81 s) - the checkpoint
  rework in v0.4.9 did not change the warm repeat latency we measured (5-7x).
- **Dense upstream preset**: b12366 +3.8% tg and +7.6% pp over b11541, both still ~13 t/s
  because that preset is CPU-FFN-bound (8 ffn layers on the 5820K) - the engine cannot
  fix it. ik_llama + IQ4_KT (whole model in VRAM, 35.9 t/s) stays the dense reference.

**Dense presets verdict:** no preset change. KVarN dense stays on beellama v0.4.7
(v0.5.0 trades 19% prefill for nothing measurable); the upstream dense preset can move to
b12366 (small gain, same class). `Qwen3.6-27B` cannot be tested at all - **the model file
is not on disk** (preset exists, model absent).

## INKLING 2 MINI on our box (2026-11-22)

Model: `KookiesXy/Inkling-2-Mini-Uncensored-Q4_0-Q8_0.gguf` (14.52 GiB on disk;
arch **`inkling2_loop`**, 704 tensors, 24 physical layers, 128 experts / 8 active,
ctx 1 048 576, experts Q4_0 13.76 GB, non-expert Q8_0 1.7 GB). Engine: **b12628**
(first nightly family with `inkling2` AND `inkling2-loop`), CUDA 13.5, driver 610.62.
KV per the r/LocalLLaMA thread started at f16 (32 KB/token).

### Measured at 96K (port 8099 protocol)
script: `bench_inkling_suite.py` - log: `inkling_2026-11.jsonl`

| Config | decode t/s | prefill t/s | free VRAM |
|---|---:|---:|---:|
| `--n-cpu-moe 24` (= `-cmoe`, all experts in RAM) + `--moe-cache-mib 10000` | **17.06** | 12.7 | 194 MB |
| `--n-cpu-moe 20` + cache 6000 | 12.43 | 44.8 | 204 MB |
| `--n-cpu-moe 16` + cache 3000 | 5.79 | 21.3 | 226 MB |
| `--n-cpu-moe 12`, no cache | 11.19 | **457.8** | 244 MB |
| `--fit on` (llama.cpp auto placement) | 8.40 | 18.0 | 230 MB |
| DSpark drafter (`draft-dspark`, n-max 3) | FAILED | - | - |

Earlier 32K runs for reference: `-cmoe` + cache 10 GB = 18.46 t/s / pp 44.9;
cache 12 GB + `-b 1024` = 22.32 t/s / pp 23.9.

### What this says
- **The MoE trick works: the model runs at 96K on a 16 GB card.** Nothing about the
  26B size blocks us - experts live in RAM, the cache holds the hot ones.
- **Our manual recipe beats `--fit` by 2x on decode** (17.06 vs 8.40), consistent with
  the earlier `--fit` + cache finding. So the "41 t/s llama.cpp on 16 GB" figure in the
  NInfer thread is not reproducible here - their CPU is far newer than our 2014
  6-core, and prefill here is CPU-bound (see below).
- **Prefill is the real bottleneck, and it is CPU-bound**: all-experts-in-RAM gives
  pp 12.7-44.9; moving 12 of 24 expert layers back to the GPU restores pp 457.8 (36x)
  but costs decode (11.19). So the trade is decode-vs-prefill, not fit-vs-no-fit.
- **Everything runs at the VRAM edge** (free 194-244 MB in every config), which makes
  the ladder noisy and non-monotonic (ncmoe16 landed at 5.79 t/s, almost certainly a
  partial WDDM spill). Any preset would need ~400+ MB more headroom to be stable.
- **DSpark is blocked for this GGUF**: `markov_w1.weight has wrong shape; expected
  256, 200058, got 256, 201024, 1, 1` - the Unsloth drafter assumes the model's
  truncated 200 058-row head, while the KookiesXy conversion kept the full 201 024.
  A mainline-shaped drafter would be needed.

### Verdict
Do NOT ship Inkling presets yet: at best 17 t/s decode with pp 13 (chat) or 11 t/s
with pp 458 (prompt-heavy), unstable at the VRAM edge, no working drafter, and the
model is 2 days old. The engine that does reach ~117 t/s on 16 GB (NInfer) hangs on
Windows in exactly the host-expert mode this card needs. Re-check when a
mainline-compatible DSpark drafter and a smaller quant variant exist, or when NInfer's
Windows host-expert path is fixed.

### Final placement sweep - the cache was the wrong tool for THIS model (2026-11-22)

More expert layers on the GPU improve BOTH metrics, so the right lever is
`--n-cpu-moe N` (our VRAM-edge law), not `--moe-cache-mib`. 96K, f16 KV, b 2048, ub 512,
b12628:

| `--n-cpu-moe` | expert layers on GPU | decode t/s | prefill t/s | free VRAM |
|---:|---:|---:|---:|---:|
| 24 (= `-cmoe`) + cache 10 GB | 0 | 17.06 | 12.7 | 194 MB |
| 12 | 12 | 11.19 | 457.8 | 244 MB |
| 10 | 14 | 18.52 | 524.4 | 209 MB |
| 8 | 16 | 23.55 | 572.7 | 259 MB |
| **6** | **18** | **32.29** | **621.5** | **232 MB** |
| 4 | 20 | 7.03 | 5.7 | 132 MB |

- **`--n-cpu-moe 6` is the optimum: 32.29 t/s decode and 621.5 t/s prefill at 96K.**
  That beats our Qwen3.6-35B-A3B (Bee MoE) preset on BOTH axes (29.6 / 420).
- **The cliff is one layer wide**, exactly as in the 2026-09 Qwen campaign:
  ncmoe 6 fits (232 MB free), ncmoe 4 spills (132 MB free, decode 7.03, prefill 5.7 -
  WDDM, not the model).
- **The MoE cache is not worth it here**: with a 13.76 GB expert pool, 16 GB of VRAM
  prefers holding experts outright (18 of 24 layers) over a 10 GB cache plus CPU
  prefill. The cache config (17.06 t/s, pp 12.7) is strictly worse.
- Smaller ubatch hurts (ncmoe12 ub256: 13.93/336 vs ub512 11.19/457; ncmoe8 ub1024:
  23.33/452 vs ub512 23.55/573) - keep b 2048 / ub 512.
- Blade-edge caveat from the Qwen campaign applies: 232 MB of headroom is thin, a
  desktop browser spike can flip it into spill. A shipped preset should use ncmoe 6-8
  and be re-measured with the usual background load.
- DSpark still blocked (`markov_w1` 200 058 vs 201 024 rows); varloop
  (`TML-d24-varloop-research`, 1-2 passes instead of 3) is the next lever for a slow
  CPU, provided llama.cpp honours `inkling2.num_loops`.

### Why the model belongs in the fleet (quality, not speed)
Official model-card numbers vs our current dense flagship (Qwen3.8-27B):
SWEBench Pro v2 Hard 77.9 vs 73.8, SWEBench Multilingual 73.7 vs 70.0,
DeepSWE v1.1 48.2 vs 42.2, FrontierCode v2.0 15.1 vs 14.9, Terminal Bench v4.0 tied
at 5.6; Qwen wins only Terminal Bench v2.1 (73.0 vs 71.6). Gemma 4 31B is far behind
on coding (SWEBench Pro 14.2). Hugging Face reports it leads 32 of 48 benchmarks
against Gemma 4 31B, Muse Glimmer, Qwen3.8-27B and Nemotron 3.5 Super VL, and calls it
SOTA in its class on the AA v5 index. Caveats: an independent live agentic test had it
loop for over an hour without finding a planted pricing bug, and HF itself asks for
more validation. So the fleet argument is "smarter at agentic coding at 32 t/s", not
"faster".

### Stability under the REAL desktop load (2026-11-22)

Every measurement in this campaign was taken with the user's normal desktop running
(100-tab browser + a playing video) - they never idle the machine for benchmarks, so
these are the numbers that have to hold in daily use. ABBA sequence, 3 reps each,
free VRAM sampled every second DURING generation:

| `--n-cpu-moe` | decode reps | decode mean / min | prefill mean / min | worst free VRAM |
|---|---|---:|---:|---:|
| **6** | 29.68, 29.82, 31.43 | **30.31 / 29.68** | 551 / **450** | 46 MB |
| 8 | 24.05, 21.34, 23.61 | 23.00 / 21.34 | 572 / 568 | 48 MB |

- **`--n-cpu-moe 6` is stable in real conditions**: three reps within 6% (29.7-31.4 t/s)
  and prefill 450-616 t/s, while free VRAM dipped to 46 MB at one point without any
  WDDM spill or decode collapse. That is the key difference from the Qwen blade-edge
  configs, which flaked when the desktop spiked - this model simply has a smaller
  expert pool to page in.
- `ncmoe 8` trades ~7 t/s of decode for a flatter prefill (568-577). If a run must never
  surprise, 8 is the conservative pick; 6 is the comfortable one.
- Practical read: **30 t/s decode + ~550 prefill at 96K, under a browser and a video**,
  versus our Qwen3.6-35B-A3B (Bee MoE) preset at 29.6 / 420 measured in the same
  conditions. Inkling wins on both axes and is the stronger coding/agentic model, so it
  earns a preset; the cost is a 2-day-old model, no DSpark, and ~50 MB of spare VRAM.

### Prefill collapses with depth - so 96K was a lie (2026-11-22)

The needle test (three codes at 20/55/90% depth) did not finish a 51.6K-token prompt
inside a 30-minute budget, which contradicts the 620 t/s measured on a 4.2K prompt.
Measured the curve instead of extrapolating, one server session, unique prefix per
prompt so the prompt cache could not help (`scripts/_research_moe/prefill_curve.py`):

| Prompt | Prefill |
|---:|---:|
| 3 527 tok | 470.5 t/s |
| 7 055 tok | 443.3 t/s |
| 14 111 tok | **207.6 t/s** (44% of the shallow rate) |

The decay is quadratic (2x tokens -> ~4.3x time between 7K and 14K), which is what the
attention term plus CPU-computed experts (6 of 24 layers at `--n-cpu-moe 6`) does on a
2014 6-core. Practical consequence: **a 96K prompt on this box would take hours**, so the
Inkling preset is set to **`-c 32768`** (which measured 31.4 t/s decode, the same as 96K
within noise) and its description says so plainly. The model is for tough short-context
work, not for huge documents; a 1M-token marketing context is unreachable here.

General rule added to the measurement protocol: **a context length is only real if a
needle at that depth is retrieved inside a sane time budget.** Speed at 4K says nothing.

### Gates now required before a preset is called good
- `scripts/test_longctx_needle.py` - three codes at 20/55/90% depth, exact match
  (default 25% of ctx, `--timeout` for slow prefill).
- `scripts/qa_modified_model.py` - math / code-compile / MCQ + determinism + loop
  detection, for any heretic/abliterated/uncensored file (the ingine release's protocol).
- `scripts/ceiling.py` - measured vs theoretical ceiling, so a number has a denominator.
  Ceilings need the offload share (`--offload-frac`) and the cache hit rate
  (`--cache-hit`); counting offloaded expert bytes at GPU bandwidth overstates the
  ceiling ~5x, which is how the first version of the script produced 108% "efficiency".

## Inkling 2 Mini follow-up: b13171 vs b12628, template and seppia (2026-12-14)

Same file (`KookiesXy/Inkling-2-Mini-Uncensored-Q4_0-Q8_0.gguf`, 14.52 GiB), same 64K preset
(`-c 65536 -np 1 -ngl 99 -fa on -t 5 -tb 6 -b 2048 -ub 512 --cache-type-k f16 --cache-type-v f16
--kv-unified --n-cpu-moe 6 --load-mode none --jinja --temp 1.0 --min-p 0.05 --top-p 0.95 --top-k 64`),
temp 0:

| Build | load | decode (6x256) | prefill (9.1K) | free / shared after load | QA |
|---|---:|---:|---:|---:|---|
| **b13171** | 15.8 s | **39.10 t/s** (38.45-39.25) | **806.6 t/s** | **1196 / 4092 MB** | 24/26 |
| b12628 | 23.1 s | 25.97 t/s (24.57-26.07) | 556.3 t/s | 164 / 8821 MB | 25/26 |

- **b13171 is the recommendation** (the preset desc now carries these numbers). Both deterministic,
  0 loops; the pre-#32807 corruption (expert weights in system RAM, fixed in b12642) did not
  reproduce on this file, but b12628 is the risky build for this preset by construction.
- **Template:** the GGUF ships a 6867-char Inkling template; `/props` exposes it. Verified plain
  chat, `chat_template_kwargs {"reasoning_effort": "none"|"high"}` and a real tool call
  (`get_weather`). No template file or extra launcher flag needed; `--jinja` uses the embedded one.
- **Needle:** 3/3 at 16K tokens (25% of the 64K preset) in about a minute; 64K prompts remain the
  20+ min prefill case from the November campaign.
- **Placement ladder on b13171** (utotune.py, 6 samples each, log
  _research_moe/inkling_ladder_2026-12.jsonl): --n-cpu-moe 6 **44.84 t/s** vs 8 **27.9 t/s** -
  the November optimum (6) holds on the newer build; 8 trades ~17 t/s for a flatter prefill.
- **seppia:** implements `inkling2_loop` but requires the official layout
  `blk.0.attn_sink.weight`; this GGUF has `blk.*.attn_sink_proj.weight` and exits with
  "missing tensor blk.0.attn_sink.weight" before serving. The launcher now refuses pre-spawn via
  `engine_core.engine_layout_problem()` (`LAYOUT_REQUIREMENTS`), tested in
  `scripts/test_layout_gate.py`. seppia's documented Inkling route (official Safetensors,
  `dense=int8`, `kv=seal2`, `--vram-budget`) is separate and untested on this 16 GB card; its docs
  target 24 GiB.

## THIRD-PARTY ENGINES, measured 2026-11-22 (Strata 0.1.65, NInfer-all 2026-11-22.5)

Both engines were installed and driven on this box. Neither gave a decode gain on the
same model and context, and both are recorded here so the work is not repeated if we
revisit them.

### Strata (Niko1221/Strata) — same-file A/B against llama.cpp

Model: `Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf` (32.61 GB, **with** the MTP layer), 64K, 16 GB card.
Strata loads a GGUF through `setup.py` (tokenizer extraction + run config, no weight pack)
and serves through `strata.py serve --config <json>`.

| Config | decode (median of 6) | prefill 2.3K / 4.5K / 9K | free VRAM |
|---|---:|---|---:|
| llama.cpp `--n-cpu-moe 21` | **9.15** (spill, 594 s load) | 36 / 39 / 44 | 171 MB |
| llama.cpp `--n-cpu-moe 24` | 25.36 | 267 / 304 / 313 | 1113 MB |
| llama.cpp `--n-cpu-moe 27` | 26.34 | 232 / 264 / 269 | 3185 MB |
| llama.cpp `-cmoe --moe-cache-mib 11000` | **35.12** | 198 / 228 / 233 | 1301 MB |
| **Strata** | 25.94 | **253 / 387 / 384** | 880 MB |

- Same bytes, same context: llama.cpp is **+35% on decode**, Strata is **+27..65% on prefill**.
- Long context on Strata: needle 3/3 at 11.8K and 23.5K tokens; prefill 253 / 387 / 384 at
  3K / 6K / 12K and 281 at 23.5K.
- **Strata needs its own model variants.** `setup.py` `SUPPORTED_GGUFS` accepts ISTA-DASLab
  GSQ-RCO and Unsloth `UD-*`/`Q8_0` only, and `strata.exe` on Qwen3.6 dies with
  `missing qwen35moe.nextn_predict_layers` unless the file carries the MTP layer
  (`...-MTP-GGUF` 32.61 GB vs `...-GGUF` 31.84 GB, zero nextn tensors). `strata-inkling`
  dies with `missing tensor loop_res_query.weight` on the mainline 24-block Inkling build;
  it wants Unsloth's fork layout (48 visits). No flag skips either requirement
  (`--mtp 0`, `--spec 0`, omitting `--mtp` all fail at load).
- The rework that makes it run at all here (all scripted): a `sitecustomize` shim turning
  `subprocess` pipes into files (without it GPU detection reports "no NVIDIA GPU found" on
  a working card), `STRATA_ACL_POLICY=inherit`, path relocation off the user profile, the
  engine component placed in `control/engine`, a manual pip bootstrap, and a
  `pip_cuda_libs` skip. In a normal user session the pipes and the ACL check work, so
  production needs only the path env + the pip bootstrap.
- Verdict: **not adopted**. Slower on decode, needs a second copy of every model.

### NInfer-all (iamwavecut/ninfer-all) — the only engine that made Inkling 64K usable

Artifact: `WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-v3` `.ninfer` (16.49 GB, ready-made; the
converter also reads both Inkling GGUF layouts, but NInfer **accepts only `.ninfer`
artifacts** — verified: `NInfer accepts only .ninfer artifacts`).
Server: `ninfer-serve <artifact> --model-id inkling-2-mini --max-context 65536
--expert-residency host --host 127.0.0.1 --port 8099`.

The Windows/WDDM host-expert hang we hit earlier is **fixed**: issue #357 documents it and
PR #366 turns CUDA graphs off for that case; with 2026-11-22.5 the server starts in 11.6 s
(`CUDA graphs ready | 2.7s`, `pinned host memory, cache 8598 MiB (1972 slots)`).

| Depth | NInfer prefill | needle | llama.cpp prefill | llama.cpp needle |
|---|---:|---|---:|---|
| 3.5K | 1032 | — | 470 | — |
| 7K | 1115 | — | 443 | — |
| 13.6K | 780 | 3/3 | 382 | 3/3 |
| 27.2K | 939 | 3/3 | — | — |
| **49K (75%)** | **1072** (45.7 s) | **3/3** | **34.6** (1413 s = 23.5 min) | **3/3** |

- decode: NInfer 32.28 t/s median (27.2-38.2) vs llama.cpp 31.4 — **parity**.
- KV: mxfp8, 1754 MiB at 64K; runtime 12.8 GiB; DSpark drafter active (3 layers, up to 3
  drafts a round).
- Verdict: **not adopted as an engine** — it needs its own artifact format, and the
  advantage is one model's prefill on a two-day-old llama.cpp implementation
  (llama.cpp Inkling support landed 2026-11-20; 53 inkling issues/PRs in two days, among
  them #32752 "build mask in chunks" (prefill), #32755 "garbage output when loop-layer
  experts run on CPU with long prompts", #32773 "DSpark: measured fixes for 16 GB cards").
- **Re-test trigger:** when #32752/#32755 close, repeat the 49K needle on the newest
  llama.cpp build; if prefill reaches ~1000 t/s, NInfer has nothing left to offer.

### Correction to earlier numbers
The 208 t/s "prefill at 14K" in the section above was measured with `-c 98304` (96K KV) in
a ladder that ran several prompts first; at `-c 65536` the same model does **382 t/s at
13.6K** with a correct answer (3/3). Depth and KV size both matter, so quote the context.

**The 49K measurement, in full (2026-11-22, 64K context, both correct):**
llama.cpp b12628 prefilled 48,957 tokens in **1413 s (34.6 t/s)** and answered 3/3;
NInfer prefilled the same text in **45.7 s (1072 t/s)**, also 3/3. So llama.cpp is not
incapable at 64K on this model - it is **31x slower**, and the collapse with depth is real
(382 t/s at 13.6K -> 34.6 t/s at 49K, an 11x drop over 3.6x tokens). An earlier run at
-c 98304 did not finish a 51K prompt in 30 minutes at all, which is why the 96K number
must not be quoted as if it were 64K.

### The MTP layer is embedded but buys nothing (2026-11-22)
UD-Q6_K_XL from unsloth/Qwen3.6-35B-A3B-MTP-GGUF carries 
extn_predict_layers, so
llama.cpp b12628 can use it as its own drafter (--spec-type draft-mtp). Measured on the
same file and cache: baseline **36.42 t/s** median of 4, with draft-mtp --spec-draft-n-max 2
**37.21 t/s** - +2%, inside the noise. So the bigger file's decode cost (~36 vs 40.8 on the
old 26.6 GB Q6_K) is NOT recoverable through MTP speculation; it is the price of one file
that works in llama.cpp, beellama and Strata alike.

### MTP sweep, done properly (2026-11-22)
Same file (`UD-Q6_K_XL` with the inline MTP layer), same cache, 5 reps of 256 tokens per
config, baseline measured twice to expose drift:

| Config | median t/s | vs baseline |
|---|---:|---:|
| baseline | 36.32 | — |
| `draft-mtp --spec-draft-n-max 1` | 32.71 | **-9.9%** |
| `draft-mtp --spec-draft-n-max 2` | 36.94 | +1.7% |
| `draft-mtp --spec-draft-n-max 3` | 36.83 | +1.4% |
| baseline again | 36.06 | -0.7% (drift) |

The two baselines differ by 0.7%, so the +1.4..1.7% of n=2/3 is inside the noise: **the
inline MTP layer buys nothing on this box**, and n=1 costs 10%. The old "24-27 t/s with MTP"
was an *external* drafter (`mtp-*.gguf`) on a different file. Presets stay without
`--spec-type draft-mtp`; the layer is in the file only because Unsloth's `...-MTP-GGUF` is
where this quant lives (and Strata refuses a Qwen3.6 file without it).

### beellama has lost its niche on this card (2026-11-22)
Dense Qwen3.8-27B IQ4_XS, the SAME file, beellama v0.4.7 (KVarN5/KVarN4 + 1024-token tail)
against upstream b12628 (q4_0 KV):

| Engine (32K, same file) | decode | prefill | free |
|---|---:|---:|---:|
| beellama v0.4.7 KVarN (what we had) | 33.14 | 1159.0 | 1251 MB |
| beellama preview-v0.5.0 KVarN | 33.77 | 1285.9 | 1229 MB |
| beellama **v0.5.0 stable** KVarN | 33.74 | **1307.4** | 1220 MB |
| **upstream b12628 q4_0** | **36.18** | **1626.7** | 1275 MB |

At 96K both engines sit at the VRAM edge and beellama collapses (v0.4.7: 6.77 tg /
27.4 pp / 153 MB free vs upstream 12.99 / 173.7 / 80 MB), so KVarN does not rescue long
context either.

**The v0.5.0 prefill regression was in the PREVIEW, not the release.** Stable v0.5.0
(2026-11-18) prefills **+12.8%** faster than v0.4.7 (1307.4 vs 1159.0) and decodes +1.8%,
so the historical pattern repeated: the preview was slower than the release, and the release
fixed it. Updating the beellama binary is therefore worthwhile IF the engine stays in use -
but it still loses to upstream by +7.2% decode and +24.4% prefill on this card, and KVarN
saves almost no VRAM at 32K (1220 vs 1275 MB free).

At 32K, where neither engine is against the wall, upstream wins outright: **-6.9% decode
and -25.9% prefill for beellama**. At 96K both are at the VRAM edge and beellama is far
worse, so KVarN does not rescue long context either. Our dense 96K reference stays
ik_llama with IQ4_KT/KS at **35.9 t/s**, which is a different (trellis) quant only ik_llama
can read. Consequence: keep the beellama binary, but its presets are **legacy** - do not
extend them, and point dense 96K work at ik_llama.

### L0xRE's portable ideas, measured on our box (2026-11-22, 96K, validated protocol)

Same model (`qwen3.8-27b-IQ4_XS-pure.gguf`), same harness protocol (2x250 tokens + 4.2K
prefill, clean GPU before every start, teardown verified), baseline = upstream b12628 with
our shipped preset (8 FFN layers on the CPU): **12.78 t/s / 890.1 pp / 1052 MB free**.

| Change | decode | prefill | free | verdict |
|---|---:|---:|---:|---|
| baseline (shipped preset) | 12.78 | 890.1 | 1052 MB | reference |
| `+ --spec-type draft-dflash` (DFlash2 drafter) | **4.11** | 417.2 | 181 MB | **rejected**: the 1.9B drafter with its own 262144-token context eats the headroom the CPU-offloaded FFN layers had created, so the target spills |
| `+ -ot token_embd.*=CPU` | 13.31 | 922.0 | 1115 MB | marginal: +4.1% decode, +3.6% prefill, +63 MB - inside the noise band, harmless |
| `+ -t 2 -tb 6` | **7.44** | 909.6 | 1113 MB | **rejected**: -42% decode. With 8 FFN layers on the CPU, generation needs the CPU threads; two are not enough |

Notes:
- **The DFlash2 drafter does not load in beellama v0.4.7** (`llama_model_load: error loading
  model: invalid vector subscript`) even though the fork advertises `draft-dflash`; the file
  itself is valid (`arch = dflash`, 5 blocks, 1.9B, 81 tensors, ctx 262144). b12628 loads it
  (`adding speculative implementation 'draft-dflash2'`, n_max=7, block_size=8) - and then it
  is too expensive for this card. So the idea is dead for us on two counts.
- Their `-c 81920` and `kvarn4` + tail-128 settings belong to the beellama KVarN path; that
  path already runs at 25.37 t/s / 1025.7 pp at 96K here, so the remaining difference is
  small and was not measured.
- Consequence: **none of L0xRE's portable flag changes are adopted.** Their speed comes from
  the custom kernels (ESCHA/INT8 prefill) that we would have to build as a pinned fork.

### REPRODUCTION RUN, 2026-11-22 late evening - the reference numbers hold

The whole dense table above was re-run with the SAME harness (`bench_dense_engines.py`),
the SAME model (`qwen3.8-27b-IQ4_XS-pure.gguf`), 96K, and the harness's own 23-second gap
between configs. Result: the recorded numbers reproduce, and one row does not.

| Config | tg | pp | recorded |
|---|---:|---:|---|
| beellama v0.4.7 KVarN | **25.37** | **1025.7** | 23.03 / 1032.7 -> reproduces |
| beellama preview-v0.5.0 KVarN | 12.58 | 726.9 | 23.29 / 836.5 -> **does NOT reproduce** |
| beellama v0.5.0 stable KVarN | 22.59 | 1004.3 | not measured before |
| upstream b11541 | 12.66 | 823.3 | 12.93 / 861.7 -> reproduces |
| upstream b12366 | 13.00 | 923.8 | 13.42 / 926.8 -> reproduces (pp exact) |
| upstream b12628 | 12.78 | 890.1 | new |

- **v0.4.7 stays the dense KVarN build.** v0.5.0 stable is -11% decode at parity prefill;
  the preview collapses to half speed. The old "preview 23.29" row was wrong (either
  mislabelled or measured on a dirty start) - treat it as withdrawn.
- **beellama's dense niche is real**: ~2x upstream decode (25.37 vs 12.78) at 96K on the
  same file and params. This is the KVarN KV win, and it is why the preset exists.
- The earlier "collapsed" numbers in this file (5.2 t/s / 33 pp) were dirty starts after a
  kill, not the machine: see the AGENTS.md gotcha. Do not quote them.

### Dense 27B at 96K, with each engine's SHIPPED preset params (2026-11-22)

A like-for-like argv is not a like-for-like comparison here: the upstream preset offloads
8 FFN layers to the CPU (`--override-tensor "blk\.(6|14|22|30|38|46|54|62)\.ffn_.*=CPU"`)
because 96K does not otherwise fit, while beellama's KVarN preset keeps the whole model in
VRAM. Measured on the same file (`qwen3.8-27b-IQ4_XS-pure.gguf`, 13.54 GB), 96K, 4 decode
reps of 256 tokens, then one 10.9K-token prefill:

| Config | decode | prefill (10.9K) | free VRAM |
|---|---:|---:|---:|
| beellama v0.4.7 KVarN | 6.40 | 28.3 | 237 MB |
| **beellama v0.5.0 stable KVarN** | **8.38** | **71.9** | 208 MB |
| **upstream b12628, 8 FFN on CPU** | **16.03** | **1096.5** | 883 MB |

- **The v0.5.0 upgrade is worth it at our real context too**: +31% decode and +154% prefill
  over v0.4.7 at 96K, so the preview regression conclusion holds at 64K/96K.
- **KVarN is no longer a win at 96K**: 71.9 t/s prefill against upstream's 1096 is a 15x
  gap, which disqualifies it for agent prompts. Upstream with 8 CPU FFN layers also decodes
  twice as fast (16.03 vs 8.38).
- **The low absolute numbers were a HARNESS bug, not the machine** (corrected 2026-11-22,
  later the same evening). Every collapsed run had started 5-6 seconds after the previous
  server was killed: 	erminate() removes the process, WDDM releases the VRAM later, and the
  next server then spills from the first token. The same config measured 16.03 t/s / 1096 pp
  with 883 MB free and 5.22 / 33.2 with 174 MB free - the difference was the start, not the
  engine. Hardware, environment and models did not change. Rule now in AGENTS.md: before a
  launch wait until the PID is gone AND free VRAM is back to its baseline.
  The 10.9K-vs-4.2K prefill prompt difference is still real and must be quoted with the number.

**Dense verdict update:** `Bee KVarN` presets stay legacy - at 96K they lose to upstream
with 8 CPU FFN layers, and ik_llama + IQ4_KT (35.9 t/s, whole model in VRAM) remains the
dense reference.

### Next session checklist (written 2026-11-22, for a few days later)

Stable engines are being retuned for the new `UD-Q6_K_XL` file; these are the open questions
worth re-running, each with the exact command. Nothing here has to be re-derived.

1. **Inkling on llama.cpp at 64K** - prefill collapses with depth (382 t/s at 13.6K, 34.6 at
   49K = 23.5 minutes, output still correct 3/3). Upstream issues to watch:
   #32707 "prefill is abominably slow and crashes", #32752 "build mask in chunks",
   #32755 "garbage output when loop-layer experts run on CPU with long prompts".
   Re-test: `python scripts/test_longctx_needle.py --server
   llama.cppersions\<newest>\llama-server.exe --model <Inkling gguf> --params "-c 65536
   -np 1 -ngl 99 -fa on -t 5 -tb 6 -b 2048 -ub 512 --n-cpu-moe 6 --load-mode none --jinja"
   --ctx 65536 --frac 0.9 --max-tokens 600`. If prefill reaches ~1000 t/s, NInfer has no case.
2. **beellama v0.4.7 vs v0.5.0** - v0.4.7 wins on dense (25.37 vs 22.59 t/s at 96K), preview
   is broken (12.58). Re-test only when a v0.6.x appears:
   `python scripts/_research_moe/bench_dense_engines.py --only kvarn-pure`.
3. **Qwen3.6-35B-A3B on the MTP file** - `(Bee MoE)` is `--n-cpu-moe 27` at 64K (26.3 t/s) and
   `(MoE cache)` is `-cmoe` + 11 GB cache (35.1 t/s). The old `--n-cpu-moe 21` spills on this
   bigger file. If a new engine build changes expert placement, re-run
   `python scripts/_research_moe/bench_llamacpp_ab.py --model <UD-Q6_K_XL> --ctx 65536`.
4. **L0xRE portable ideas** - all measured and rejected/marginal: dflash 4.11 t/s (drafter
   eats the headroom, and does not even load in beellama v0.4.7), `-t 2` 7.44 t/s,
   `-ot token_embd.*=CPU` 13.31 vs 12.78 baseline. Do not re-test without a new reason.
5. **Harness rule** - never start a server within seconds of killing the previous one; wait
   for free VRAM to return to its baseline, or the numbers are garbage (see AGENTS.md).

### Reported upstream (2026-11-22)

- llama.cpp #32707 comment: our Inkling prefill depth curve (470/443/382/34.6 t/s at
  3.5K/7K/13.6K/49K on b12628, correct 3/3 output) plus the NInfer comparison at the same
  depth (1072 t/s, 45.7 s for the identical 48,957-token prompt).
  https://github.com/ggml-org/llama.cpp/issues/32707#issuecomment-7084608129
- NInfer #357 comment: confirmation that the WDDM host-expert hang is fixed in build
  2026-11-22.5 (11.6 s start, 32.28 t/s decode, 1032-1326 t/s prefill, mxfp8 KV, 3/3 at
  49K on Windows 11 + 4070 Ti SUPER).
  https://github.com/iamwavecut/ninfer-all/issues/357#issuecomment-7084608464
- beellama #207 (new): v0.5.0 stable decodes 11% slower than v0.4.7 on dense qwen35 at 96K,
  and preview-v0.5.0 is half speed - with the full table.
  https://github.com/Anbeeld/beellama.cpp/issues/207

### ROOT CAUSE of the variance, and the corrected ordering (2026-11-26)

The same binary giving 6 and 33 t/s was **not** the machine and **not** a dirty start: it is
the VRAM edge at 96K. Three identical runs of `v0.5.0 stable` at `-c 98304`, one process
each, GPU verified at baseline before every start:

| run | free after load | decode |
|---:|---:|---:|
| 1 | 162 MB | 25.85 t/s |
| 2 | 162 MB | 26.20 t/s |
| 3 | 146 MB | 33.43 t/s |

Server logs show identical graph behaviour (`graphs reused = 247`, one realloc) but
**39.83 vs 29.02 ms per token** - i.e. the work per token differs, which points at part of
the weights living in shared memory instead of dedicated VRAM. At `-c 65536` (~700-800 MB
free) the same three runs gave 33.19 / 33.18 / 32.36 (1.02x) and the logs are identical.

**Corrected comparison, 64K, two runs per build, same model, same session:**

| build | runs, t/s | median | vs v0.4.7 | prefill |
|---|---|---:|---:|---:|
| beellama v0.4.7 KVarN | 32.22 / 32.28 | 32.25 | - | 1125 |
| beellama preview-v0.5.0 KVarN | 35.03 / 34.30 | 34.66 | **+7.5%** | 1310 |
| beellama v0.5.0 stable KVarN | 33.78 / 34.09 | 33.94 | **+5.2%** | 1269 |
| upstream b12628 (q4_0) | 34.97 / 34.93 | 34.95 | **+8.4%** | **1652** |

Consequences, which reverse three earlier conclusions:
- **v0.4.7 is the slowest of the four**, so "stay on v0.4.7" and the beellama issue #207
  ("v0.5.0 is 11% slower") are withdrawn - both were artefacts of the 96K edge.
- **beellama's dense advantage over upstream does not survive at 64K**: upstream decodes
  faster (34.95 vs 33.94) and prefills much faster (1652 vs 1269). The claimed ~2x was
  measured against an upstream config that had 8 FFN layers on the CPU to fit 96K.
- **At 96K nothing on this model is comparable** - the card has no headroom. The only valid
  96K dense reference remains ik_llama with IQ4_KT (35.9 t/s), whose file+KV does fit.

### Where the stable context ceiling actually is (measured 2026-11-26)

64K was picked earlier because it is our floor, not because it was measured. Ladder on the
dense 27B (`qwen3.8-27b-IQ4_XS-pure.gguf`) with beellama v0.5.0 stable + KVarN, one process
per point, GPU verified back at baseline before every start, two 250-token generations per
point (their difference is the within-run stability probe):

| ctx | free after load | decode t/s | slow draws |
|---:|---:|---|---:|
| 65536 | 837 MB | 33.55 | 0/1 |
| 73728 | 648-669 MB | 33.81 / 33.50 / 34.16 | **0/3** |
| 81920 | 417-527 MB | 34.56 / 34.56 / 34.27 | **0/3** |
| 90112 | 364-376 MB | 34.08 / 33.81 / 34.73 | **0/3** |
| 90112 | 222-376 MB | 33.39 / 33.89 (5 draws total: 33.39-34.73) | **0/5** |
| 94208 | 121-217 MB | 30.57 / 33.33 / 33.46 / 33.03 / 33.12 / 33.27 / 33.16 / 32.77 | **1/8 (-8%)** |
| 98304 | **39-193 MB** | 34.25 / 34.50 / 33.92 / 32.88 / 33.76 // 25.85 / 26.20 / 26.48 / 27.36 | **4/10 (-22%)** |

- **The ceiling is 88K (90112)**, and 92K (94208) is the transition: 8 draws gave 30.57-33.46, i.e. one -8% dip but no slow mode. 88K stayed clean in 5 draws (33.39-34.73, spread 0.16-1.15). At 96K the free-VRAM margin itself is a lottery
  (39-193 MB across identical launches), and 4 of 10 runs fell into a "slow mode" at
  ~26 t/s (-22%) while the other 6 ran at 33-34.5. Below 88K, 10 of 10 runs were fast, with
  spreads of 0.2-1.6 t/s.
- **Context costs nothing up to 88K**: 33.5-34.2 at 64K versus 33.8-34.7 at 88K. KVarN is
  compact enough that the extra 24K tokens are free, so there is no reason to ship 64K for
  this model.
- At 96K the numbers are not "slightly worse", they are bimodal - which is exactly what
  produced the withdrawn #207 report (two slow draws against a lucky baseline).
- The presets now use `-c 90112` for the dense KVarN pair. If a task genuinely needs more
  than 88K on this card, the honest answer is a smaller model or a different engine, not a
  bigger `-c`.

### Gemma-4-26B-A4B: heretic Q4_K_M vs google Q6_K_L (2026-12-07, 96K, beellama v0.5.0)

Two quants of the same 30-block / 128-expert architecture differ by 5.75 GB of file size,
which on a 16 GB card has to come out of VRAM as expert layers on the CPU. Same engine, same
flags (`-fa on -ctk q4_0 -ctv q4_0 -b 2048 -ub 512 --kv-unified --load-mode none --jinja
--warmup --reasoning off`), ctx 98304, 3,919-token prefill + two 250-token generations:

| Variant | layers on CPU | free VRAM | prefill | decode |
|---|---:|---:|---:|---:|
| **heretic Q4_K_M (15.71 GB)** | **6** | **803 MB** | **1074.6** | **51.96** |
| google Q6_K_L (21.46 GB) | 6 | 208 MB | 73.0 | 8.23 (spill) |
| google Q6_K_L | 12 | 166 MB | 564.6 | 30.11 (at the edge) |
| google Q6_K_L | 18 | 3941 MB | 378.8 | 21.45 |
| google Q6_K_L | 24 | 7837 MB | 282.3 | 17.06 |

At a safe headroom the heretic is **2.4x faster on decode and 2.8x on prefill**. Quality is
equal on our gate: both scored **26/26** (math 10/10, code 6/6, mcq 10/10) with zero looping
answers, and both were **non-deterministic at temperature 0**.

**Decision: keep the heretic Q4_K_M, delete Q6_K_L** (done by the user 2026-12-07). The only
argument to bring the Q6_K_L back would be a need for the unmodified Google model.

**Separate finding: beellama v0.5.0 + expert offload is non-deterministic at temp 0** (same
prompt twice, same server, different output) on BOTH variants. Since it hits two independent
model files, it is the engine/server path (MoE reduction order with host experts, plus
`--warmup`), not model damage. Any A/B that needs bit-exact repeats must not rely on temp 0
alone - or must confirm determinism on the engine under test first.

### Qwen3.8-27B: which of the four files survives (2026-12-07)

Four 27B dense files on disk, 65 blocks each, all `qwen35`. The tensor mix decides most of it:

| File | On disk | Content | Verdict |
|---|---:|---|---|
| `Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS-MTP` | 14.99 GB | trellis `ft145` (ggml 144/145) | **keep** - the only file ik_llama can read |
| `qwen3.8-27b-IQ4_XS-pure` | 14.53 GB | 14.51 GB of **pure IQ4_XS** | **keep** - the llama.cpp/beellama file |
| `Qwen3.8-27B-i1-IQ4_XS-GGUF-Smaller` | 13.54 GB | **IQ3_S 7.47 GB** + IQ4_XS 3.22 + Q6_K 1.04 | **drop** - more than half the model below Q4 |
| `Qwen3.8-27B-ZB4.00-MIN-v5.1-IQ4_XS` | 13.68 GB | IQ4_XS 5.96 + **IQ3_S 3.04** + IQ4_NL 1.57 + **IQ3_XXS 1.33** | **drop** - ~4.4 GB below Q4 |

The two "mix" quants are size-targeted recipes, not different models; they violate our floor
(never below Q4 / Q4XS), so they go without benchmarking.

Measured at our dense ceiling (88K = 90112, 4.2K prefill, two 250-token generations):

| Config | free VRAM | prefill | decode |
|---|---:|---:|---:|
| ik_llama + trellis (`-b 1024 -ub 256`, q4_0 KV) | 694 MB | 1221 | **35.08** |
| llama.cpp b13045 + pure, no FFN offload | 263 MB | **1609** | 36.10 (too thin) |
| llama.cpp b13045 + pure, 8 FFN on CPU | 1331 MB | 773 | **13.68** |

Consequences:
- **At 88K only ik_llama + trellis is both fast and safe** (694 MB free, 35.08 t/s, 1221 pp).
  llama.cpp on the pure file is quicker on paper (36.1 / 1609) but leaves 263 MB, i.e. inside
  the bimodal zone we documented, so it is not usable as a preset at that context.
- **The `(llama.cpp upstream)` preset was the worst of the three**: 88K + eight CPU FFN layers
  = 13.68 t/s. At 64K the same file with no offload gives **34.95 t/s / 1652 pp at 609 MB
  free** (measured 2026-11-26), so the preset moves to 64K without `--override-tensor`.
- Keeping both files costs 29.5 GB but buys two real roles: pure IQ4_XS at 64K on
  llama.cpp/beellama (best prefill, 1652 t/s) and trellis at 88K on ik_llama (best safe
  long-context decode). Dropping either one loses that role.

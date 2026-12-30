# gguf-guillotine — research note (parked after upstream quality warning)

- **Upstream:** https://github.com/disneyyensid6-cmyk/gguf-guillotine (MIT)
- **Reviewed snapshot:** commit `850b517` (2026-12-27), cloned to `%TEMP%` only; upstream had 6 commits, 16 stars, 1 fork, 1 open issue, no releases, no tests/CI at review time.
  - **Status (2026-12-29):** **PARKED — upstream warning.** Upstream README now says Qwen4 160E v2 remains experimental: they reproduced incoherent replies and negation errors (e.g. order 600₽ misreading «not less than 500₽»), recommend the original 256E for everyday work, and say the published V2 weights are unchanged. Issue #3 (user report) says 160E in 3/4-bit is much worse than original 2/3-bit on a simple riddle and loops while originals solve it; issue #1 still shows slight regressions. **Do not use 160E V2.** Upstream also notes PolyStrata uses the V2 .prof and --tail-skip off; the original 256E is the safer default. No launcher integration; no further GPU time.
- **Rule 0:** output is a physically pruned GGUF, i.e. a derived copy of a model. That is outside the launcher's "standard GGUF in place" rule; use only as a standalone experiment on a copy, never as a normal preset.

## What it does

`gguf_guillotine.py` removes whole routed experts directly from GGUF v3 files: expert tensors
(`blk.*.ffn_*_exps.*`) are contiguous along their last dimension, so surviving slices are copied
byte-for-byte (no dequantization/re-quantization), router rows are selected in the same order,
`expert_count` (and group metadata where applicable) is updated, and a new PolyStrata `.prof` +
`.guillotine.json` manifest are written. Non-MoE companion shards can be hardlinked. It supports
single- and multi-shard GGUF, dense layers mixed with MoE, and simple expert-group preservation.

Selection is a domain-weighted REAP-style score: router telemetry from a patched `llama.cpp`
(`LLAMA_MOE_MRI=1`, `scanner/llama_cpp_mri_patch/`), optional per-expert down-projection RMS,
foreign-language anti-domain penalty and optional PolyStrata `.prof`. A bundled calibration map
exists **only for Qwen4** (`calib_ru_code_math.json`, v2: 34,458 tokens, 7 domains incl.
`tool_calling` and `web_html_css`). Other models need their own patched scanner + calibration.

## Our read-only checks (2026-12-27)

No pruning output was written; only `--inspect` and `--dry-run`.

| Local model | Inspect result | Dry-run / projection |
|---|---|---|
| `Qwen4-35B-A3B-Q4_K_M.gguf` (36.08 GB) | qwen4exp, 41 MoE layers, 256 experts, top-8; MoE 20.11 GB; non-MoE 15.96 GB incl. Engram/PLE 14.09 GB | `--keep 160 --dry-run`: bundled Qwen4 map auto-loaded; REAP norms 8.60 s; **28.54 GB projected** (−7.54 GB); MRI mass retained 88.70%; anti-mass dropped 68.02% |
| `gemma-4-26b-a4b-it-heretic.q4_k_m.gguf` (16.87 GB) | gemma4, 30 MoE layers, 128 experts, top-8; MoE 14.32 GB; non-MoE 2.54 GB | `--keep 80` projected 11.50 GB; `--keep 64 --dry-run` without own calibration fails: “No matching --mri calibration JSON provided for this model!” |
| `Inkling-2-Mini-Uncensored-Q4_0-Q8_0.gguf` (15.59 GB) | inkling2_loop, 24 MoE layers, 128 experts, top-8; MoE 13.79 GB; non-MoE 1.79 GB | `--keep 80` projected 10.42 GB; no calibration attempted |

Relevant saved baselines on this box (not directly comparable across engines/contexts):

- Qwen4 Q4_K_M, seppia v0.6.4, 256K: 68.11 t/s decode (64.77/71.45); 1002–1118 MB free VRAM;
  QA 26/26; needle 3/3 at 37.7K/103.5K/169.4K; `vram_records.json` 13,688 MB.
- Qwen4 Q4_K_M, seppia, 128K: 70.56 t/s (67.14/73.99); 1006–1122 MB free.
- Gemma-4-26B-A4B heretic Q4_K_M: beellama `--n-cpu-moe 6`, 96K → 47.5 t/s / 1530 t/s pp,
  ~660 MB free; llama.cpp `-cmoe --moe-cache-mib 10500`, 96K → 72.2 t/s, ~1006 MB free.
- Qwen4 Q4_K_M, llama.cpp b13171, 128K → 40.17 t/s, 745 MB free.

## Author/video claims (unverified by us)

From the repository README and the author's video comment/transcript: on an RTX 2060 Super 8 GB,
Qwen4 IQ4_XS core 20.5 GB → 13.7 GB at `--keep 160` (−37.5%); RAM 15 → 8 GB; decode 51 → 62 t/s
(+21%); 10/10 on a 10-task exam (5 Python + 5 logic), but Arabic/Chinese/Thai are gone. At 50%
(`128E`) Python falls to 3/5; at 62.5% (`96E`) 2/5; at 75% (`64E`) 0/5 and code dies; dropping the
Engram/PLE table destroys coherent speech. 4-bit 160E beat full 2-bit IQ2_XS (10/10 vs 9/10, faster,
lighter load). The video describes an earlier 16.7K-token calibration; current README v2 reports
34,458 tokens and adds tool_calling + web_html_css to fix HTML/CSS looping and restore 2–3-step
tool calling.

Independent report: upstream [issue #1](https://github.com/disneyyensid6-cmyk/gguf-guillotine/issues/1)
(Heretic IQ3_S, M1 Pro 16 GB, 160E): 42.5/50 vs stock 43/50 with think off; 41/50 vs 42/50 think on;
tool calling matched; CSS/UI was the weak spot (pre-v2 calibration).

## Risks / open questions found in code review

- “Zero-loss” means **no re-quantization**, not no quality loss. Expert pruning is a
  memory/speed ↔ capability trade, strongly domain-dependent; the author's own data show
  Eastern-language loss at 160E and code loss at ≥50%.
- Bundled calibration auto-loads by geometry only (`n_experts` and `n_layers`; allows
  `n_blocks - 1`) — no model/architecture/hash check. Our Qwen4 dry-run auto-loaded a map built
  on `UD-IQ4_XS` for our `Q4_K_M` file. Calibration JSON covers layers 0–39 (`n_layers=40`);
  our model has 41 MoE layers → the last layer falls back to REAP norms only.
- `slice_single_shard()` opens `--out` with `"wb"` without checking that it differs from the
  source or that the target exists. Never point `--out` at an existing/source file; fix upstream
  or gate this before daily use.
- Non-Qwen support is generic in code (common MoE suffixes, dense layers, groups, multiple shards)
  but not validated end-to-end by us; own scanner/calibration is mandatory. Fixed tensor-type
  table and suffix list, ≤256 layers/1024 experts/32 top-k, and the runtime `llama.cpp` patch
  are extra assumptions. `--flatten-groups` changes group routing math.
- No tests/CI; project was <2 days old at review time; one independent issue report; benchmark
  exam is small and needle is only ~4K tokens (our mandatory gate is ≥64K).
- One-line `irm ... | iex` installer downloads PolyStrata/CUDA runtime + ~25 GB models; do not
  run without review. Not installed here.

## Why parked / what would trigger an experiment

Our current Qwen4 Q4 seppia baseline already has 256K context, 68 t/s and ~1 GB free VRAM; Q6 at
the same footprint would require cutting to ~112E (or 176E if only MoE weights are Q6), and decode
active bytes would rise (~1.46× for Q6_K vs Q4_K). That is not a priority. A more plausible
experiment if we need it: **Q4 at 160E to free ~7.5 GB and spend it on context (512K/1M) or
headroom**, accepting the loss of languages we do not use; test 160E Q4 vs full Q4 with our QA,
needle ≥64K, tool calling, Russian, and ≥6-sample medians. Do not use `--drop-engram`.

**Re-check 2026-12-29/30:** new commits/README calibration version, issues, releases, any
proofreader review that shows 160E keeps tool calling/long context; then decide. Possible fork /
local snapshot if upstream history changes; no fork created as of this note (not requested yet).

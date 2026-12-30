# PolyStrata — engine candidate test on our models (2026-12-27)

- Upstream: https://github.com/simplexai-labs/PolyStrata — MIT, 3,227★, 446 forks, 105 open issues at review; installed release tag `v0.2.20-poly.18` (commit `1d358f5`), Windows `strata-poly.exe` 310 MB + CUDA 13 wheels.
- Installed only into `%TEMP%\\dsh-4xaSgx\\polystrata_research` (inside DSH temp; not part of EngineBay, no launcher changes). No upstream/standard models were downloaded.
- Our model files were copied to `%TEMP%\\dsh-4xaSgx\\polystrata_models` staging (originals untouched); only the copies were passed to setup.
- **Upstream re-check 2026-12-29:** latest release is still 0.2.20-poly.18 (the build tested here); main has new commits on Dec 28–29 (bundles 5A–6E) not in that release: opt-in sm_89 grouped Q8 prefill, CUDA Flash-Decode/K-quant MoE prefill, Win8G/WDDM profiles, Metal k256 T=0 determinism, qwen4_same_prefix reverted in serve fixes, etc. These are mostly opt-in or Apple/Metal-specific; no new Windows-CUDA release yet, and no evidence they fix our Qwen4 temp-0 nondeterminism. Pin the tested release (or wait for a new release and re-test) — do not integrate from moving main blindly.
- Rule 0: **passes**. `strata-poly` reads our standard GGUF in place with mmap; no `iq_pack.py` conversion. The older `strata` engine for Qwen3.8-Flash-Next is a different route (packs); this test used only `strata-poly`.

## Setup notes (for reproducibility)

- Our first run used `main`, newer than the latest release, so setup could not find a matching prebuilt engine and tried a local MSVC build (failed in this environment). Checking out the release tag fixed this; setup downloaded its ready-made engine.
- In the DSH workspace-write sandbox, setup's `nvidia-smi`/pip steps hit `WinError 5` (CreatePipe/venv/TEMP); the install and server launch were run with full-access escalation. A venv with `--system-site-packages` + the existing Python packages let setup skip a pinned pip step that spun for >10 min on the pinned requirements.
- Qwen4 single-file: `--custom-gguf <our Qwen4-35B-A3B-Q4_K_M.gguf>` accepted; setup reported embedded MTP and 65,536 context. No model download.
- Gemma4 heretic: `--gguf-dir <staged folder> --family gemma4 --model UD-Q4_K_M --no-draft`; our heretic file was renamed only in staging to the family's expected filename. Setup warned it is our own Gemma4 GGUF (not the offered size); ran in place. No draft/vision download.
- Inkling: `--custom-gguf <our Inkling-2-Mini-...gguf> --no-draft`; setup installed it as a custom `Q8_0` size and enabled its 16GB-card profile: `--attn-requant q5_k --loop-bf16 --tail-skip 4` (changes answers slightly; `--inkling-small-card off` gives the high-accuracy mode).
- All runs: port 8098, context 65536, `--vram-reserve-mib 1024`, no vision, no draft model download. Gemma/Inkling were run with `--no-draft`; Qwen4 used the embedded MTP (no external drafter).

## Results at context 65536

| Model (our file) | Load | Experts in VRAM | Free VRAM after test (shared) | Decode, 6-sample median (wall, tokens from usage) | Prefill | QA (high reasoning, big budget) | Needle | Determinism at temp 0 |
|---|---:|---:|---:|---:|---:|---|---|---|
| Qwen4-35B-A3B **Q4_K_M** (36.08 GB) | 28.8 s | 6529/10496 (11.6 GiB); 4587 outside (8.3 GiB pinned) | 1360 MB (8886 MB shared after load) | **103.28 t/s** `[91.62, 102.36, 104.26, 104.20, 109.07, 97.75]` | 4243 tok = 1085 t/s; 12265 tok = 1738 t/s | **26/26** (math 10/10, code 6/6, mcq 10/10; 0 loops) | **3/3** at 28,250 tok (15.1 s, 1873 t/s; ctx 65536, frac .6) | **DIFFERENT** (observed with reasoning high and none; cache_prompt false also differs) |
| Gemma-4-26B-A4B **heretic Q4_K_M** (16.87 GB/15.71 GiB) | 13.2 s | 2960/3840 (10.2 GiB); 1075 outside (3.9 GiB pinned) | 1156 MB (4590 MB shared) | **99.90 t/s** `[67.81, 94.68, 104.12, 99.07, 100.73, 101.02]` | needle prompt 27364 tok = 2090 t/s | 25/26 (math 10/10, code 5/6 — factorial missed, mcq 10/10; 0 loops) | **3/3** at 27,364 tok (13.1 s) | identical |
| **Inkling-2-Mini** Q4_0/Q8_0 (15.59 GB) | 23.1 s | 2891/3072 (12.1 GiB); 489 outside (2.3 GiB pinned) | 1166 MB (2879 MB shared) | **96.51 t/s** `[75.74, 91.61, 96.26, 96.75, 97.86, 97.23]` | needle prompt 32640 tok = 1888 t/s | **26/26** (math 10/10, code 6/6, mcq 10/10; 0 loops) | **3/3** at 32,640 tok (17.3 s) | **DIFFERENT** |

All speeds are at **64K context** on our RTX 4070 Ti SUPER 16 GB / 64 GB RAM. **Do not compare these numbers with our saved Qwen4 seppia 128K/256K (68.11/70.56 t/s) or Gemma4 96K (47.5/72.2 t/s) baselines: different context lengths are not an equal-context benchmark.** Only a same-model, same-context, same-flags run can answer which engine is faster. The only same-context old data point is Inkling at 64K (39.10 t/s, llama.cpp), but its engine/flags differ and it still needs a controlled re-run.

## Higher-context follow-up — Qwen4 Q4_K_M (same file, PolyStrata)

After the initial 64K-only test, the same installed engine and the original Qwen4 GGUF were run at
**131,072 (128K)** and **262,144 (256K)** context (configs in temp, `--vram-reserve-mib 1024`,
MTP default, same file as the 64K test). No model copies were needed: configs point at the original
`G:\Ai\...\Qwen4-35B-A3B-Q4_K_M.gguf`; model folder was not written.

| Context | Load | Experts in VRAM | Free VRAM after bench | Decode median, 6 samples (wall) | Needle (frac .6) |
|---|---:|---|---:|---:|---|
| 131,072 (128K) | 23.4 s | 6539/10496 (11.6 GiB); 4583 outside (8.3 GiB pinned) | 1210 MB (shared 8918 MB) | **104.13 t/s** `[68.6, 89.13, 108.12, 100.56, 111.46, 107.71]` | **3/3** at 56,474 tok, 28.0 s, 2014 t/s prefill |
| 262,144 (256K) | 18.5 s | 6537/10496 (11.6 GiB); 4581 outside (8.3 GiB pinned) | 1115 MB (shared 8924 MB) | **101.66 t/s** `[65.42, 82.06, 105.74, 104.62, 106.87, 98.71]` | **3/3** at 112,922 tok, 54.5 s, 2071 t/s prefill |

**These 6-sample medians were measured with short prompts after setting `--max-context` to
128K/256K; they are short-prompt decode at a larger context *capacity*, not filled long-context
decode. Do not compare them with seppia's 128K/256K baselines.** Needle 3/3 at 56,474 / 112,922
tokens verifies retrieval with a filled context; it does not measure decode speed. QA 26/26 was
run at 64K only; nondeterminism at temp 0 remains unresolved; no-draft not tested.

### Actual long-context decode correction (same prompt, same file)

After a user review, the same seeded ~112,940-token prompt (seed 20261227 + an instruction to
write about 200 words, `max_tokens=250`, temperature 0, `reasoning_effort=none`) was sent to both
engines configured for 256K:

- **PolyStrata** (`strata-poly`, Qwen4 Q4_K_M, MTP on): `prompt_tokens=112940`, generated 250;
  server `timings.predicted_per_second` **70.5 t/s** (`predicted_ms=3545.0`); prompt time
  **53.08 s** cold (the follow-up used 106,496 cached prefix tokens, prompt_ms 5377.9 for 6444
  uncached tokens). Free VRAM after the 256K short-prompt bench was 1115 MB.
- **seppia v0.6.4** (same file, `--quant kv=seal2 --embed-host on --ctx 262144 --vram-budget 16gb
  --drafter none`): `prompt_tokens=112940`, generated 250; server log `prefill=53.242s
  decode=3.686s` = **67.8 t/s** decode, TTFT 53.242 s, wall 57.08 s (API `timings` was `{}`).
- PolyStrata at smaller *active* contexts with the same 250-token instruction: ~28K → 93.8 t/s;
  ~56K → 113.9 t/s; ~112K → 70.5 t/s (one or two samples each, warm-up/frequency noise; not a
  monotonic sweep).

So at ~113K **actual active** context PolyStrata is only ~4% faster in decode (70.5 vs 67.8 t/s),
with essentially equal prefill (53.08 vs 53.24 s). **The earlier 101.66 vs 68.11 and 104.13 vs 70.56
claims were short prompts at a high capacity cap, not filled-context speed; the long-context
speed advantage is not demonstrated.** The long-context *retrieval* claim (needle 3/3 at 128K and
256K) still holds; speed must be compared only with the same active-token prompt.

## Quality/test notes

- PolyStrata Qwen4 defaults to high reasoning. Our standard `qa_modified_model.py` (budgets 300/500/120) got **25/26**: all math 10/10 and mcq 10/10, code chunk hit the 500-token budget inside reasoning and returned no final code; determinism test was truncated reasoning. Raising all `ask()` budgets to >=1800 with default high reasoning gave **26/26** and 0 loops. With `reasoning_effort=none`, the same worst-case QA got 25/26 (sequence 10th term gave 37 instead of 41), code 6/6 and mcq 10/10. So capability passes our QA gate with enough reasoning budget; default budgets in the generic script are too small for PolyStrata Qwen4.
- Qwen4 tool calling works: a weather-tool request returned `tool_calls=[get_weather({"city":"Moscow"})]`, 27 completion tokens, HTTP 200 in 1.41 s.
- Nondeterminism: at temperature 0 with reasoning none, the same prompt produced different sentences on repeated calls; `cache_prompt:false` did not change that. We did not yet isolate whether `--no-draft` (MTP off) fixes it; this is a real gate concern because our saved seppia QA run was deterministic. Treat PolyStrata Qwen4 as not deterministic on this file/engine build until checked.
- Qwen4 QA with `reasoning_effort=none` gives a wrong sequence answer (37); default high reasoning gets it right. Use high reasoning for math; budget for ~700–1,000 completion tokens.
- Gemma4 25/26: factorial code miss (needs a look; deterministic). Inkling 26/26 but nondeterministic at temp 0 in the default small-card profile (`--attn-requant q5_k --loop-bf16 --tail-skip 4`); high-accuracy mode not tested.

## Verdict

**Rule 0 passes; PolyStrata is a candidate, but its long-context speed advantage is not demonstrated on our box.** All three models load/run at 64K (short-prompt medians 96–103 t/s) with good QA/needle/tool-calling results. Qwen4 loads at 128K/256K and passes needle 3/3 there, but with a *filled* ~112,940-token prompt at 256K, decode is 70.5 t/s vs seppia 67.8 t/s (~4% difference) and prefill is equal (~53.1 vs ~53.2 s). Before any EngineBay integration, resolve nondeterminism (Qwen4/Inkling at temp 0), run QA at 128K/256K, and decide about Inkling small-card flags. Do not add as a launcher preset yet; this is a research result, not a shipped engine.

Temporary test installation: `%TEMP%\\dsh-4xaSgx\\polystrata_research`; model copies were removed after the test; originals untouched.

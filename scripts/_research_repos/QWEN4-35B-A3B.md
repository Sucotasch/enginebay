# Qwen4-35B-A3B — everything measured and researched, 2026-12-07

Local file: `G:\Ai\lmstudio-community\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-Q4_K_M.gguf`
(36.08 GB = 33.6 GiB), plus `mmproj-Qwen4-35B-A3B-BF16.gguf` (0.84 GiB) for vision.

## 1. What the model is (from the files and the official sources)

| Property | Value | Source |
|---|---|---|
| Architecture tag in GGUF | **`qwen4exp`** (llama.cpp PR #33626 calls it "qwen4") | our file metadata |
| Blocks / tensors | 41 / 912 | our file |
| Experts | **256 routed + 1 shared per layer**, 8 routed active per token | model card, Raschka |
| Params | 35B total, ~3B active (8.6%), **plus 20B n-gram PLE**, **plus ~2B MTP** | card |
| Context | **1,048,576 native** | card + our file |
| Vocabulary | 248,320 (padded) | Raschka |
| Layer mix | 3x Gated DeltaNet + 1x Qwen Sparse Attention, repeated 10 times | card, blog |
| QSA | 16 query heads / 2 KV heads; indexer averages keys in groups of 4, picks up to 512 groups -> <=2048 tokens + tail | HF blog |
| KV cache | **20.625 KiB/token bf16** (main K/V + pooled indexer keys) | Raschka |
| Modality | text + image + video in, text out | card |
| License | Apache-2.0 | card |
| Thinking | `reasoning_effort` = `xhigh` / `high` (default) / `low` / `off`; `preserve_thinking` on by default | card |

## 2. Anatomy of OUR file — this drives every launch decision

Measured by parsing the GGUF tensor block (`_qwen4_tensors.py`):

| Group | Size | Share |
|---|---:|---:|
| MoE experts (`ffn_*_exps`) | **20.03 GB** | 55.5% |
| **PLE (`per_layer_token_embd.weight`, 20,480,458,752 elements, Q5_0)** | **14.08 GB** | 39.0% |
| attention (QSA) | 0.78 GB | 2.2% |
| token_embd / output | 0.71 GB | 2.0% |
| other dense | 0.32 GB | 0.9% |
| GDN / SSM paths | 0.15 GB | 0.4% |
| MTP head (blk.40.nextn.*) | **0.01 GB** | 0.0% |

Two consequences:

1. **The PLE table alone is 14.08 GB.** Without moving it off the GPU, a 16 GB card is
   hopeless: 36 GB file, 22 GB without PLE, 20 GB of that is experts.
2. **Our file carries only a 7 MB nextn head**, not the real MTP drafter. The official
   `ggml-org/Qwen4-35B-A3B-GGUF` repo ships separate sidecars `mtp-Qwen4-35B-A3B-Q4_0.gguf`
   (1.09 GB), `-Q8_0` (2.01 GB), `-BF16` (3.76 GB). lmstudio-community ships none. So
   speculative decoding here is either the embedded 7 MB head (quality unknown) or a sidecar
   we would have to download.

## 3. Which engines can run it today (2026-12-07)

| Engine | Support | Evidence |
|---|---|---|
| **llama.cpp** | **yes**, since PR #33626 merged 2026-12-03; MTP/PLE fixes on 12-05 (b13004+), today's build b13045 | `src/models/qwen4exp.cpp`, `conversion/qwen4exp.py`, `docs/models.md` |
| **magnitude** | **yes**, own Rust family `inference/engine/families/qwen4exp/` (77 code hits) | GitHub code search |
| vLLM / SGLang | yes, day-0, but recipes target H200 141 GB | HF blog, vLLM recipes |
| Ollama / Llama App | yes (blog "day-0") | HF blog |
| **beellama.cpp** | **no** (0 hits; its latest v0.5.0 predates qwen4) | code search |
| **NInfer** | **no** (0 hits; converter does not know qwen4exp) | code search |
| ik_llama | unknown / almost certainly no (older fork, own quants) | - |

## 4. Known open bugs that shape the launch recipe

| Issue | Symptom | Workaround |
|---|---|---|
| **#33871** (open, 2026-12-06) | **CUDA illegal memory access on ~20K-token prefill** with `-fa on`; reporter runs **RTX 4080 SUPER 16 GB, sm_89, b13024** — our exact class | `-fa off` (confirmed OK in the issue) |
| **#33673** (open) | CUDA illegal memory access with **`draft-mtp` depth >= 2** | `--spec-draft-n-max 1` or no MTP |
| **#33789** (open, 2026-12-05) | Windows: silent crash (exit 1) on **longer Chinese prompts** with `-ot per_layer_token_embd=CPU`, b13002/b13004 | avoid long CJK prompts until fixed; watch the issue |
| **#33908** (open) | **`-ot per_layer_token_embd=CPU` silently fails to apply when `--fit` is on** | `--fit off` |
| #33943 / #33969 | image processing 20+ minutes; dense-table OCR regression | text-only for now |
| #33774, #33826, #33912 | zero-copy host-mapped KV offload, NVFP4 KV, FP8 KV — feature PRs, not blockers | - |

## 5. Official parameters (model card, HF blog)

Sampling:

- **Thinking mode**: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`,
  `presence_penalty=0.0`, `repetition_penalty=1.0`
- **Non-thinking mode**: `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`,
  `presence_penalty=1.5`, `repetition_penalty=1.0`

Speculative decoding (llama.cpp, official):

```bash
llama serve -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M --spec-type draft-mtp --spec-draft-n-max 3
```

The blog reports **+22% generation speed with 3 drafts on Apple M5 / Q4** — but that is Metal,
and on CUDA `n>=2` currently hits #33673, so start with 1 and test 2 carefully.

PLE handling (llama.cpp `docs/models.md`, official):

```bash
# split the table into its own file, then attach it as a shard
python3 convert_hf_to_gguf.py <hf-model> --no-ple  --outfile model-no-ple.gguf
python3 convert_hf_to_gguf.py <hf-model> --ple-only --outfile model-ple.gguf
llama-cli -m model-no-ple.gguf --shard model-ple.gguf
```

`--ple` is an alias for `--shard`; extra shards may be comma-separated or repeated, and a
shard holding only `per_layer_token_embd.weight` replaces the model's own table. This is the
clean way to keep the 14 GB table on a fast disk instead of RAM. For our single-file GGUF the
equivalent lever without reconverting is `-ot per_layer_token_embd=CPU` (+ `--fit off`).

## 6. Our recommended launch (16 GB sm_89) — a starting point to measure, not a claim

```bash
llama-server -m "G:\Ai\...\Qwen4-35B-A3B-Q4_K_M.gguf" \
  -c 65536 -np 1 -ngl 99 \
  -fa off                      `# #33871: -fa on dies at ~20K prefill on sm_89` \
  --fit off                    `# #33908: otherwise the PLE override is ignored` \
  -ot per_layer_token_embd=CPU  `# frees 14.08 GB` \
  --n-cpu-moe 18               `# experts are 20 GB; start 18 and move by 2` \
  -b 2048 -ub 512 -t 5 -tb 6 \
  --jinja \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0 \
  --host 127.0.0.1 --port 8080
```

Budget at 64K: GPU holds ~2 GB dense + (20 - 18*0.49) ≈ 11.2 GB of experts + 1.32 GB KV
(20.625 KiB/token) + buffers -> ~15 GB, i.e. ~1 GB headroom. Our rule from earlier work:
**never accept a config with < 600 MB free after load**, so `--n-cpu-moe` is the knob to turn
until the free figure is comfortable; the model is 3B-active, so host-side expert traffic is
what decides decode speed.

Context note: KV is unusually cheap here (1.32 GB at 64K, 2.6 GB at 128K, 20 GB at 1M), so the
1M window is reachable in principle; what limits us is experts + PLE, not KV.

## 7. Open questions to test on this box

1. Does b13045 load our lmstudio-community file at all (arch `qwen4exp`, 912 tensors, 36 GB)?
2. Real free VRAM with `-ot per_layer_token_embd=CPU --n-cpu-moe 18 --fit off -fa off`.
3. Prefill at 13.6K and 49K with `-fa off`: does #33871 stay away, and what is the speed?
4. MTP: embedded 7 MB head vs the official `mtp-Q4_0` sidecar — does either beat no-speculation
   without hitting #33673?
5. Quality gate: needle test at 13.6K/49K + QA pack, because `qwen4exp` support is four days old.

## 8. Measured on this box, 2026-12-07 (llama.cpp b13045, commit 330e9e899)

Model `Qwen4-35B-A3B-Q4_K_M.gguf` (36.08 GB), ctx 65536, Q8_0 K/V, `--fit off`, one process
per run, GPU verified clean before each start. Prefill is a 4,229-token prompt; decode is two
250-token generations.

| Config | free VRAM | prefill | decode |
|---|---:|---:|---:|
| `-ngl 0 -t 4` (LM Studio ratio 0: **still GPU-assisted**, see below) | 15020 MB | 178 t/s | 6.87 |
| `-ngl 0 --no-op-offload --no-kv-offload` (a true CPU run) | 15441 MB | **20.6** | 7.74 |
| `-ngl 99 -fa off -ctk f16 --n-cpu-moe 18` + PLE CPU | 157 MB | 575 | 35.55 |
| same, `--n-cpu-moe 20` | 578 MB | 530 | 36.31 |
| same, `--n-cpu-moe 22` | 1436 MB | 481 | 33.61 |
| `-fa on -ctk q8_0 --n-cpu-moe 20` + PLE CPU | 3162 MB | 537 | 35.62 |
| same, `--n-cpu-moe 18` | 1302 MB | 670 | **42.05** |
| same, `--n-cpu-moe 16` | 1302 MB | 670 | 42.05 |
| same, `--n-cpu-moe 14` | 440 MB | 754 | **45.61** |
| `--n-cpu-moe 16` + `--spec-type draft-mtp -n 3` | 385 MB | 660 | 34.34 (worse) |

Notes:
- **`-fa off` cannot use a quantized V cache** ("quantized V cache requires flash_attn"), so
  the #33871 workaround costs f16 KV and with it ~2.6 GB of headroom. `-fa on` + Q8_0 is both
  faster and roomier on this build.
- **`--n-cpu-moe 14` is the fastest (45.6 t/s) but leaves 440 MB**, below our 600 MB rule;
  **16 is the sweet spot** (1.3 GB free, 42.05 t/s).
- **MTP from our file is a loss**: 34.34 t/s vs 42.05 and 385 MB free vs 1302. The GGUF carries
  only a 7 MB `blk.40.nextn.*` head (the loader logs it as unused), not the 1-2 GB drafter the
  official repo ships as `mtp-*-Q4_0.gguf`; do not enable `draft-mtp` on this file.

### Long context and quality (same config: 16 layers, `-fa on`, Q8_0)

| Test | Result |
|---|---|
| prefill 17,444 tokens | 861 t/s |
| prefill 30,764 tokens | 939 t/s |
| prefill 62,756 tokens | **935 t/s (67 s)**, server alive |
| decode after 62.7K context filled | **36.63 t/s** (145 tokens) |
| needle 25% (11,770 tokens) | **3/3** codes exact |
| needle 90% (42,362 tokens) | **3/3** codes exact, prefill 855 t/s |
| VRAM with 42K context filled | 14,419 MB held, 1,227 MB free |

So issue **#33871 (illegal access at ~20K prefill) did not reproduce** on b13045 with this
quant and placement, and 64K context is usable end to end: ~70 s to ingest 64K, then 36.6 t/s
decode. Compare with our Inkling experience on llama.cpp (49K prefill = 23.5 min).

## 9. Shipped preset

`Qwen4-35B-A3B (MoE)` on port 8888:

```
-c 65536 -np 1 -ngl 99 -fa on -t 5 -tb 6 -b 2048 -ub 512 --kv-unified
-ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU --n-cpu-moe 16 --fit off
--jinja --reasoning auto --reasoning-effort high
--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0
```
Requires a llama.cpp build with `qwen4exp` (b13004 minimum, tested **b13045**).

### 'GPU offload 0' is not 'everything on the CPU' (measured 2026-12-07)

LM Studio's control is a **ratio**, not a layer count: its SDK takes `gpu: { ratio: 0.5 }`,
its CLI `--gpu` accepts `0-1 | off | max` ("0.5 = offload 50% of layers", `off` = disable,
unspecified = the app decides), and it exposes `offload_kv_cache_to_gpu` as a **separate**
toggle. In llama.cpp, `--op-offload` ("offload host tensor operations to device") is on by
default and `--kv-offload` is on by default too, so a zero ratio still uses the GPU.

Measured here, same model, ctx 64K, 4 threads, Q8_0 KV:

| Flags | prefill | decode | VRAM held |
|---|---:|---:|---:|
| `-ngl 0` (defaults: op- and kv-offload on) | **178 t/s** | 6.87 | ~630 MB |
| `-ngl 0 --no-op-offload --no-kv-offload` | **20.6 t/s** | 7.74 | ~170 MB |

Prefill drops **8.6x** when the GPU is really excluded; decode is slightly *faster* without
op-offload because the weights are in RAM anyway and per-token device ops only add overhead.
So an earlier line in this file that called the ratio-0 run "CPU only" was wrong.

### Context ceiling for Qwen4 on 16 GB (measured 2026-12-07, b13045)

The model has a 1M native window, but on this card the limit is VRAM for experts plus KV.
KV is unusually cheap here (QSA + Gated DeltaNet hybrid: ~20.6 KiB/token bf16, ~10 KiB at
Q8_0), so context costs roughly 0.6 GB per 32K. Ladder, ctx fixed per row, 4,229-token
prefill, two 250-token generations:

| ctx | layers on CPU | free VRAM | prefill | decode |
|---:|---:|---:|---:|---:|
| 64K | 16 | 1302 MB | 670 | **42.05** |
| 64K | 14 | 440 MB | 754 | 45.61 (thin) |
| 96K | 16 | 809 MB | 673 | 39.72 |
| 128K | 16 | 166 MB | 661 | 39.84 (too thin) |
| 128K | 18 | 1175 MB | 602 | 31.45 |
| 128K | 20 | 2107 MB | 537 | **35.68** |
| 160K | 20 | 1571 MB | 539 | 29.99 |
| **192K** | **20** | **996 MB** | **542** | **34.59** |
| 192K | 22 | 1933 MB | 482 | 31.19 |
| 256K | 22 | 884 MB | 475 | 31.00 |
| 256K | 24 | 1790 MB | 442 | 29.23 |

Long-context validation (real prompts, one server per row):

| ctx | prompt tokens | prefill | decode after fill | alive |
|---:|---:|---:|---:|---|
| 65,536 | 62,756 | 935 t/s | 36.63 t/s | yes |
| 131,072 | 42,362 (needle) | 855 t/s | - | yes |
| 196,608 | 64,028 | 734 t/s | - | yes |
| 196,608 | 128,036 | 747 t/s | - | yes |
| 196,608 | **185,636 (96.7%)** | 735 t/s (252 s) | 28.41 t/s | yes |
| 262,144 | **249,644 (95.2%)** | 605 t/s (413 s) | 24.70 t/s | yes |

So the practical ceiling is **256K** (24.7 t/s after a 250K fill, 1.8 GB free at 24 CPU
layers), and **192K at 20 CPU layers is the sweet spot** - only 1 t/s slower than 128K while
doubling the window. 1M is out of reach on 16 GB: that much KV alone would be ~10 GB.

An earlier run that "failed at 180K" was my own prompt generator overshooting the window
(~230K tokens through a 192K slot); the same slot accepted 185,636 tokens fine.

## 10. File revision status (checked 2026-12-07 19:40 local)

The official checkpoint got a new commit **`e45bb9529f2e` "Update MTP weights (1207)"** at
2026-12-07 12:22 UTC - about three hours before this check. Only the **MTP module** changed;
the base weights did not, so every measurement in sections 8 and 9 still applies (they were
taken without usable MTP anyway).

GGUF conversions are behind:

| Repo | lastModified | vs the MTP commit |
|---|---|---|
| `ggml-org/Qwen4-35B-A3B-GGUF` | 2026-12-05 | older |
| `lmstudio-community/Qwen4-35B-A3B-GGUF` (our file) | 2026-12-04 | older - has the 7 MB nextn stub |
| **`unsloth/Qwen4-35B-A3B-GGUF`** | **2026-12-07 14:07** | **newer than the commit** - likely carries the new MTP |

So:
- Our `Q4_K_M` is the **4 December revision**; its nextn head is the stub that costs ~8 t/s.
- The "do not enable draft-mtp" note is **file-specific**. When a GGUF from >= 2026-12-07 12:22
  is available (unsloth already is; ggml-org and lmstudio-community are not), retest
  `--spec-type draft-mtp` with `--spec-draft-n-max 1` and then 3 (issue #33673 crashes at
  depth >= 2 on CUDA). Only then decide whether the MTP path belongs in the preset.
- Variants for third-party engines (seppia's `UD-IQ4_XS`, SmallTide's `NVFP4` checkpoint) are
  built from pre-update revisions; do not download them until the ecosystem re-converts.

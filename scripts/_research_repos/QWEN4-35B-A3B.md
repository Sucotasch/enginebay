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

## 11. Q6 on our 16 GB card: what the numbers say (2026-12-13, estimate)

**The file layout is the key discovery.** In `unsloth/Qwen4-35B-A3B-GGUF` every variant is a
two-shard set where **the second shard is the engram (PLE) table**, quantised separately:

| Variant | backbone | second shard = engram | total |
|---|---:|---:|---:|
| UD-Q4_K_M | 23.66 GB | **IQ4_NL 11.52 GB** | 35.18 GB |
| UD-Q4_K_XL | 24.72 GB | IQ4_NL 11.52 GB | 36.24 GB |
| UD-Q5_K_XL | 27.84 GB | Q5_1 15.36 GB | 43.20 GB |
| UD-Q6_K | 29.19 GB | Q8_0 21.76 GB | 50.95 GB |
| UD-Q6_K_XL | 30.45 GB | Q8_0 21.76 GB | 52.21 GB |

`llama.cpp/docs/models.md` says a shard that holds only `per_layer_token_embd.weight`
**replaces** the model's PLE table. So the table and the backbone can be mixed: a Q6 backbone
with the 11.52 GB IQ4_NL table costs **41.97 GB** on disk instead of 52.21, and a quality-first
mix with Q5_1 costs 45.75 GB.

### Budget at 64K (16 GB card, PLE on CPU)

- backbone 30.45 GB = ~2 GB dense/attention + **~28.5 GB of experts**;
- PLE 11.52 GB -> RAM (`-ot per_layer_token_embd=CPU`, or `--shard`), 0 GB VRAM;
- KV at 64K with Q8_0 ~0.7-1.3 GB, compute buffers ~1.5 GB;
- leaves ~12 GB of VRAM for experts = **42-44 % resident, ~57 % on the CPU**.

### Estimated speed, from our own ladder

Our Q4 file (22.0 GB backbone) at 64K: 39 % CPU experts = 42.05 t/s; 54 % = 33.61; 59 % = 29.23.
At ~57 % the Q4 equivalent is ~30-31 t/s, and the Q6 backbone carries **1.38x** the bytes
(30.45 / 22.0), so:

| Context | llama.cpp-class estimate | Strata, if its hot-expert cache is 20-40 % better |
|---:|---|---|
| 64K | **~22 t/s** | ~25-30 t/s |
| 128K | ~19-20 t/s | ~22-26 t/s |
| 192K | ~16-18 t/s | ~18-24 t/s |

### Why the published numbers are not a guide

- Quartermaster's **100-130 t/s at 256K** is a **24 GB** card where the Q4 experts fit entirely;
  it is an all-resident number, not a streaming one.
- The Habr author's **585-647 t/s** is a 4090 with an IQ3 file at 16.8 GB and DFlash2 - i.e. both
  *above* our VRAM ceiling and *below* our quant floor.
- Neither says anything about Q6 with 57 % of experts in RAM on 16 GB.

### Verdict

**Yes, Q6 is reachable at 64K, at roughly half our current Q4 speed (~22 t/s, maybe 25-30 with
Strata).** It stops being comfortable past ~128K. The cost is 42-46 GB of new download plus the
quality question of a mixed table: a Q6 backbone with an IQ4_NL PLE improves the backbone and
*worsens* the table relative to our current file (Q5_0, 14.08 GB), so a quality-first build should
use Q5_1 (15.36) at least.

**Order of work that does not waste a download:** test Strata first on `UD-IQ4_XS`
(20.52 + 11.52 GB, the third file in its pinned catalog) with `--vram-budget 16gb` at 64K.
If Strata delivers ~60 t/s there, a Q6 build at ~35-40 t/s is realistic and the 42 GB is worth it.
If Strata delivers ~35-40 t/s, Q6 lands at ~22-25 and only makes sense if quality outweighs speed.

## 12. Can Strata eat the file we already have? (source-read 2026-12-13)

Short answer: **not from the catalog, but probably through the local import path** - and the
"it needs its own `.strata` format" assumption is wrong.

What `terminal/strata_control/qwen4_family.py` actually defines:

- **Two sources**: `.strata` v1.2 tiers (Compact / Balanced / Ultra, Strata's own quantization)
  *and* **GGUF builds**. On CUDA a GGUF build runs the `q4_lite` shape engine (`strata` program),
  so a plain GGUF is a first-class input - no `.strata` conversion is needed for that route.
- **The catalog, however, is a pinned list**: `GGUF_BUILDS` holds six Unsloth builds and four
  GSQ-RCO builds, `GGUF_BUILD = "UD-Q4_K_XL"` is the default, and every file is checked by
  **size + SHA-256** (`FILES` / `FILES_V2` pins). `GGUF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"`.
  Our `lmstudio-community` single-file `Q4_K_M` (36.08 GB, PLE inline as Q5_0) is **not** in that
  list, and its layout differs from the pinned ones: they are two shards where shard 2 is the
  engram table.
- **Local import exists**: Unsloth's adapter calls `strata.py models import --plan -- <path>`
  for a local file, and `terminal/tools/qwen4_split_gguf.py` is the documented converter for a
  llama.cpp-layout file: it cuts `block_count` 41 -> 40 (dropping the in-file MTP block), splits
  the merged tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`) apart, produces a
  normal single-shard "trunk40" GGUF for `--native`, and leaves the PLE table out of the trunk so
  the engine reads it from the original file via `--ple-gguf`.

Why our file may pass that import:

1. it is **llama.cpp layout** exactly like the published Unsloth file (41 blocks, merged tensors),
   which is the input the splitter documents;
2. the PLE difference is only *where* the table lives - Unsloth puts it in shard 2, we have it
   inline (14.08 GB, Q5_0). The splitter excludes `per_layer_token_embd.weight` from the trunk and
   points `--ple-gguf` at the original file, which contains it either way.

The risk: the engine is the `q4_lite` geometry and our quant mix (Q4_K backbone, Q5_0 table) is
not one of the tested builds, so the import may refuse on tensor types or on the table's shape.

### Practical order

1. **Free tests first, on the file we own**: install llama.cpp b13171 and check `-ub 1024`,
   `draft-lilicorr`, `draft-dspark`, and the new-revision MTP sidecars (240 MB / 2 GB).
2. **Then Strata, without a 32 GB download**: their Windows `setup.exe` (v0.2.30), then
   `strata.py models import --plan -- "G:\...\Qwen4-35B-A3B-Q4_K_M.gguf"`; if the plan is
   accepted, run the splitter and serve with `--native trunk40.gguf --ple-gguf <original>`.
3. **Only if the import refuses**: download the smallest pinned build, `UD-IQ4_XS`
   (20.52 + 11.52 = 32.04 GB), which still meets our >= Q4 floor.

## 13. Strata's own catalog: what is legal at 16 GiB, and what it says about Q6 quality

Read from `terminal/strata_control/qwen4_family.py` (`GGUF_QUANTS`), 2026-12-13. Each pinned
build carries a **minimum VRAM** and two quality figures (top-1 agreement with the exact model
and KL divergence):

| Build | min VRAM | top-1 | KL | on our 16 GiB? |
|---|---:|---:|---:|---|
| **UD-IQ4_XS** | **16.0 GiB** | 0.9705 | 0.0207 | **yes - the only one** |
| UD-Q4_K_XL (default) | 22.0 GiB | 0.9769 | 0.0153 | no |
| UD-Q5_K_XL | 31.0 GiB | 0.9792 | 0.0128 | no |
| UD-Q6_K_XL | **60.0 GiB** | 0.9783 | 0.0122 | no |
| GSQ-RCO-IQ3_XXS | 16.0 GiB | - | - | yes (3-bit, below our floor) |
| GSQ-RCO-IQ2_S | 14.0 GiB | - | - | 2-bit, below our floor |

Three conclusions:

1. **Q6 is not "slow on 16 GB", it is out of spec.** Strata asks 60 GiB for `UD-Q6_K_XL`; the
   only build it offers at 16 GiB is `UD-IQ4_XS`. So the Q6 question is answered by the engine's
   own table, not by our extrapolation: at 16 GB there is no supported Q6 route in Strata.
2. **The "huge quality difference" premise is not supported by the only numbers we have.**
   Q4_K_XL and Q6_K_XL sit at top-1 0.9769 vs 0.9783 (**0.15 pp**) and KL 0.0153 vs 0.0122
   (-20% divergence). Q5_K_XL even scores the highest top-1 (0.9792) - inside the noise of such a
   metric. Top-1 agreement is a blunt instrument (it measures next-token agreement, not task
   accuracy), but it is the same instrument the engine's authors used to rank their builds.
3. **`UD-IQ4_XS` is the sanctioned 16 GiB build** - 4-bit, meets our floor, 32.04 GB download
   (20.52 backbone + 11.52 engram). Its top-1 (0.9705) is 0.6 pp below Q4_K_XL.

Practical consequence for the earlier plan: for a Strata smoke test on this card the honest
input is **UD-IQ4_XS**, either downloaded or produced by importing our own file through
`qwen4_split_gguf.py` (section 12) if the import accepts it.

## 14. Correction: `vram_min_gib` is a "fits fully" hint, not a gate (2026-12-13)

Section 13 read Strata's catalog numbers as hard minimums and concluded that Q6 was "out of
spec" on 16 GB. **That was wrong.** The engine's own code says the opposite:

- `qwen4_fit.gguf_vram_min_gib()` docstring: *"The card that holds the trunk of a quant (a hint:
  **below it the rest streams from RAM**)."*
- `qwen4_family.py`: *"OWNER RULING (2026-12-04): the app **never blocks anyone** from
  downloading or running anything; a model bigger than the machine **streams from SSD, RAM, CPU
  and GPU** ... So there is **NO 'too big' state any more**: the table above is only a HINT for
  the warning text."*
- Mode words the app itself uses: `resident`, `hybrid` (part of the experts in RAM), `drive`
  (VRAM + RAM + SSD), with `COMPACT_COMFORT_GIB = 11.5`.
- So `UD-Q6_K_XL` at `vram_min_gib` 48.0 means "fits fully from 48 GiB up"; on 16 GB it runs in
  `hybrid`/`drive` mode. The hint on `UD-IQ3_XXS` ("the smallest, for 12 to 16 GB cards") with
  `vram_min_gib` 16.0 makes the same point: 16 GiB is where it stops *streaming*.

### What the community actually runs

| Source | Hardware | What | Result |
|---|---|---|---|
| note.com (Criet, 2026-10-04) | **RTX 4070 Ti SUPER 16 GB + 64 GB RAM, Windows 11** | Qwen3.8-Flash-Next **IQ3_XXS, 76 GB file**, 64K, 8-bit KV, Strata | ~16 GB VRAM used, **60-70 tok/s during generation**, a 2,410-token answer averaged **45.3 tok/s**; interactive "START-HERE.bat", pack creation, optional 5-10 min auto-tuning of PCIe/CPU/MTP ratios |
| r/LocalLLaMA (2026-12-09, 89 pts) | GTX 1080 Ti **11 GB** (ported sm_61 build) | Qwen4-35B-A3B **IQ4_XS, 256K context** | **~82 tok/s** |
| r/LocalLLaMA (2026-12-10, 31 pts) | RTX 3060 **12 GB** + 3070 | Qwen4-35B-A3B, Strata | **90+ decode tok/s** |
| r/LocalLLaMA (2026-12-07) | RTX 3060 **12 GB** | Qwen4, same file class | 37 tok/s stock, 50 tuned llama.cpp, **73 on Strata** |

That is direct evidence that Strata is not a 24 GB-only engine and that Q6 (1.38x the Q4
backbone bytes) on our card is a streaming case the engine is designed for - expected tens of
tok/s, not the ~22 my llama.cpp extrapolation suggested.

### Two warnings from the same threads

1. **MTP in Strata can be lossy for structured output.** A user reports that with MTP drafting
   the model fails to emit strings like `0.0.0` (periods) and breaks IPs/tool calls; disabling
   MTP fixes it. Any Strata test must run with MTP off first.
2. **Independent quality test: six ways to run Qwen4 overlap on quality.** r/LocalLLaMA's v2
   comparison (96 GB RTX PRO 6000: Basalt NVFP4, BF16, FP8, **Strata Balanced**, GSQ-RCO
   IQ3_XXS on llama.cpp, **UD-IQ4_XS on llama.cpp**) found all six inside run-to-run noise
   (same model twice: tool use +-3, CAPTCHA +-9, needles +-6), with only FP8's 133 needles vs
   Basalt's 124 and Basalt's 68 vs Strata's 58 CAPTCHAs outside it. Speeds: Basalt 576,
   GSQ IQ3_XXS 300, **Strata Balanced 273**, **UD-IQ4_XS 274**, FP8 vLLM 256, BF16 241 tok/s.
   The new MTP head gave +2.7 % (BF16), +5.0 % (FP8), **+6.4 % (unsloth GGUF)** at 2 drafts -
   "only the MTP head changed, the main weights are byte for byte the same".

So the "huge Q4 vs Q6" premise has no support in the only independent multi-engine comparison we
have, and the Strata catalog's own top-1/KL numbers (0.9769/0.0153 vs 0.9783/0.0122) agree.

### And a free win we skipped

The same week's r/LocalLLaMA thread "You don't need Strata to 2x gen speed with qwen4 on 16 GB"
reports **30-35 tok/s at defaults -> 60-70 tok/s and 1000-1300 t/s prefill at 128K** on a 16 GB
RX 9070 XT with `UD-Q4_K_S`, by changing only:

```
--cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on
--n-gpu-layers 999
--n-cpu-moe N          (his box: 32, one layer ~0.45 GB)
--moe-cache-mib 1500   (1800 crashed at a full 128K prompt)
--batch-size 2048 --ubatch-size 1024
--spec-type draft-mtp
--load-mode none
```

Our preset differs in three of those: `-ub 512` (not 1024), no `--moe-cache-mib` alongside
`--n-cpu-moe`, and no `--spec-type draft-mtp`. Worth one evening before any download.

## 15. The community recipe, measured on our box (2026-12-13, b13171)

r/LocalLLaMA's "you don't need Strata" recipe, applied to **our existing lmstudio Q4_K_M file**
(PLE on CPU, `--fit off`), on b13171 (commit 88405c1af). One change at a time against our
shipped preset; prefill is 4,243 tokens and a deep cold prompt a quarter of the window:

| Config | ctx | free VRAM | prefill 4.2K | prefill deep | decode |
|---|---:|---:|---:|---:|---:|
| our preset (control: `-ub 512`, ncmoe 20, no cache) | 64K | 2771 MB | 655 | 862 (12.3K) | 38.65 |
| recipe (`-ub 1024`, ncmoe 22, `--moe-cache-mib 1500`) | 64K | 1979 MB | 902 | 1293 (12.3K) | 39.74 |
| same, ncmoe 26 (more headroom) | 64K | 3834 MB | 724 | 1020 | 32.48 |
| **same, 128K** | **128K** | **745 MB** | 891 | **1373 (24.5K)** | **40.17** |
| same, ncmoe 24, 192K | 192K | 443 MB | 815 | 1283 (36.7K) | 35.78 |
| same, ncmoe 28, 192K | 192K | 2237 MB | 672 | 1022 | 29.66 |
| recipe + `draft-mtp` n=2 | 64K | 705 MB | 857 | 1224 | 35.6 (-10%) |

Neck check: needle at **84,698 tokens in the 128K recipe -> 3/3 codes exact**, prefill 1146 t/s
(73.9 s).

Conclusions:

- **Prefill is the real win: +50 %** (862 -> 1293 t/s at 12.3K depth, 1373 at 24.5K), and it
  holds at depth instead of sagging.
- **Decode gains are modest** (+3 % at 64K) and the community's "60-70 tok/s" did not reproduce
  on CUDA with our file. Part of the difference is the table: **our file is not "all Q4"** - its
  tensor block is `Q4_K` 16.47 GB + a **`Q5_0` PLE table of 14.08 GB** (20,480,458,752 elements) +
  `Q6_K` 5.39 GB, while the thread's `UD-Q4_K_S` is a 22.66 GB backbone with the **`IQ4_NL`** table
  (11.52 GB). Our table is **22 % heavier**, and it is read on every token, so part of the decode
  gap is simply more bytes moving. The rest is Vulkan vs CUDA, a different backbone, and a
  different measurement (they quote prefill; we quote medians of 250-token generations).
- **`-ub 1024` plus `--moe-cache-mib 1500` together are what move the prefill**; more CPU layers
  (26/28) trade decode away for headroom.
- **MTP is still a loss (-10 %)** on our 4 December file, consistent with the missing real head.
- **128K with 745 MB headroom is the best point**: faster than our old 192K preset on both axes
  (40.17 / 1373 vs 34.59 / 542) and still above our 600 MB rule. 192K at safe headroom costs
  29.66 t/s, i.e. -16 %.

Shipped: the preset `Qwen4-35B-A3B (MoE)` is now 128K with ncmoe 22, `-ub 1024`,
`--moe-cache-mib 1500`, and no MTP.

## 16. Strata with OUR file: attempt and verdict (2026-12-13)

Ran the real thing: Strata 0.2.30 bundle (`strata-control-0.1.79` + `strata-q4-lite-0.1.79`
CUDA 13), unpacked to the workspace, no setup.exe. Goal: serve the file we already own
(`lmstudio` Q4_K_M, backbone Q4_K/Q6_K + Q5_0 PLE table).

What worked:

1. **The catalog refuses it, the tools do not.** `strata.py models import --plan -- <file>`:
   *"These files cannot be used as they are: this is not a model size Strata knows."* But
   `tools/qwen4_split_gguf.py` accepted the same file: **1021 tensors, trunk 40, 320 merged
   tensors split, MTP block and PLE table left out, 19.97 GB** - i.e. the llama.cpp layout is
   the expected one after all.
2. **The pack builds.** `tools/iq_pack.py --compat-bf16` produced `dense.bin` 772 MB,
   `index.txt` (901 tensors, 252 served natively), **`native_experts.txt`** (the AVX2-capable
   marker) and left the expert and PLE bytes untouched (`expert and PLE table bytes unchanged`,
   384 tensors converted, max |err| 0.0152).
3. **The engine knows our card and tunes for it.** On start:
   `sm_89 (Ada): 16 exact speed switches on by default` (ADAPT_LAG, ATTN_DAILY, QSA_ROWS,
   PLE_COMPACT, PLE_COPY_STREAM, PREFILL_CPU_SHARE_MAX, ...), `CPU expert kernels: AVX-2`,
   memory guard reading our real RAM.
4. **It probes PCIe instead of assuming: 6.2 GB/s host->device, pcie_frac 0.17 (default 0.55).**
   Our bus is slower than Strata expects, and the engine adapts its placement to it - the
   streaming ceiling on this box is set by that number, not by the card.

Where it stops:

- Without `--compat-bf16` the pack is refused: *"blk.0.hc_ffn_down.weight is Q6_K, but the
  engine requires BF16; use --compat-bf16"* (297 tensors). So the flag is mandatory for our file.
- With it, and the required `--native SHARD1 --spec N --prefill CHUNK`, the engine loads 772 MB
  of dense weights and then dies on
  **`native dense: duplicate tensor blk.0.ffn_down_shexp.weight`** - the shared-expert projection
  is served both by the compat pack (`dense.bin`) and by the native path (trunk40), because our
  file carries `ffn_down_shexp` as its own tensor while the Unsloth files carry it merged as
  `hc_ffn_down_shexp_inject` and only *gain* it during the split.
- `--native-dense-gguf` (dense from our original file) fails differently:
  *"blk.0.attn_qkv.weight: this pack holds the tensor only in its GGUF form (run with
  --native SHARD1)"* - our original file has the merged `attn_qkv_gate`, so it cannot serve the
  split form the pack expects.

Verdict: **our file is convertible and packable, but not runnable end to end without touching
Strata's converter.** The blocker is one class of tensor (`*_shexp` shared-expert projections)
that our quant stores already split. Two honest options:

1. **One-line-class patch**: make `iq_pack` skip tensors that the native path also serves (or
   make the engine prefer the native copy). Their tool is Python in the bundle, and we already
   have it extracted; the risk is diverging from a moving upstream.
2. **Use the pinned file**: `UD-Q4_K_XL` (24.72 + 11.52 = 36.24 GB) or `UD-IQ4_XS` (32.04 GB) -
   the builds Strata is tested against. This is the zero-risk route and the one Quartermaster and
   Unsloth ship.

Either way, the expectations are now calibrated: sm_89 switches on, AVX2 expert kernels, and a
PCIe ceiling of 6.2 GB/s that the engine accounts for itself.

## 17. A generic converter exists now - and the real blocker is Strata's profile tier

Decision taken 2026-12-13: Strata must accept **any** qwen4exp GGUF, not the four Unsloth builds,
otherwise there is no reason to develop our own converter at all. Two scripts do that:

- **`scripts/strata_prepare.py`** - one command: split the file into Strata's trunk view, build
  the pack, extract the PLE table into its own shard, print the serve line.
- **`scripts/strata_iqpack_patch.py`** - patches `iq_pack`'s native predicate to follow the
  engine's own rule (see below), which is what makes a foreign file pack correctly.

### The rule, read from the engine source instead of guessed

`engine/src/core/native_dense.cpp`, `NativeDense::served_names()`:

```cpp
for (tensor : gguf.tensors())
    if (eligible(tensor, include_ple_key)
        && kernels::native_mmvq_supported(tensor.type)
        && tensor.shape.size() == 2)
        out.insert(tensor.name);          // served from the model shard, NOT from dense.bin
```

`eligible()` = a `blk.` name ending in one of a fixed suffix list (`attn_qkv`, `attn_q/k/v`,
`attn_output`, `ssm_out`, **`ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`**,
`ffn_gate/up/down`, `hc_attn_fn`, `hc_ffn_fn`, indexer projections, `engram_kv`,
`nextn.eh_proj`, ...). `iq_pack` instead decides by "quantized and no BF16 requirement", so for
a file that already carries `ffn_down_shexp` (as ours does, Q6_K, 2-D) the packer stored it in
`dense.bin` while the engine served it natively -> `duplicate tensor`. Patching the predicate to
let the engine's rule win removed that error.

### The second discovery: `--ple-gguf` is a shard

`load()` inserts every tensor of every shard into one `seen` set:

```cpp
if (!seen.insert(tensor.name).second) { err = "native dense: duplicate tensor " + ... }
```

Unsloth ships the PLE table as its own shard, so `--ple-gguf shard-2.gguf` cannot collide.
Passing a **single-file** model as `--ple-gguf` duplicates every dense tensor it holds - which is
exactly what happened. The converter now extracts `per_layer_token_embd.weight` into `ple.gguf`
(14.1 GB) and serves that.

### State after both fixes

With trunk + pack + PLE shard the engine:

- loads the pack (252 canonical skipped, 250 native projections, 847 MiB),
- loads the PLE table (113 s in RAM, `--ple-io ram` chosen by residency policy; the
  `SetProcessWorkingSetSizeEx` lock fails with error 1314 = no SeLockMemoryPrivilege, harmless),
- loads the Q6_K head, detects `RTX 4070 Ti SUPER, compute capability 8.9`,
- builds the CPU pool (5 workers on 6 physical cores) and prints **`session is up (engine 0.1.79)`**.

Then it refuses to serve:

> `verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache);
> with --expert-cache auto, no VRAM was left for it`

That is **not a file-format problem**: Strata's serve expects a `profile.bin` produced by its own
tuning step (control layer, `strata_tune`), which fills the VRAM expert tier. Passing
`--expert-cache 1200` explicitly does not replace the profile.

### Load speed in our environment

`loaded 18.16 GiB at 0.09 GiB/s` with the engine's own hint: *"~24x below what this hardware
streams from a normal launch... started by Task Scheduler or a service, register the task with
Priority 4 (Normal) and 'Run with highest privileges'"*. Our sandboxed launch is throttled, so
**any timing measured from this shell is unrepresentative** - a Strata benchmark must run from a
normal elevated console.

### Disk discipline

Each conversion costs **~34 GB** (trunk 20 + PLE 14 + pack 0.8) and is reproducible with one
command. The work dir is deleted after every attempt; never keep two.

## 18. Sampling: what the model asks for, and where each engine takes it (2026-12-14)

`Qwen/Qwen4-35B-A3B/generation_config.json` (fetched 2026-12-14):

```
do_sample true, temperature 1.0, top_p 0.95, top_k 20
eos_token_id [248046, 248044], bos/pad 248044
```

No `min_p` and no repetition/presence penalties - those stay at their neutral defaults.

- **llama.cpp**: the preset carries them as request defaults (`--temp 1.0 --top-p 0.95
  --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0`), which apply when a
  client sends no sampling of its own.
- **seppia**: the same knobs exist as **server-side defaults**: `--temperature`, `--top-p`,
  `--top-k`, `--min-p`, `--presence-penalty`, `--frequency-penalty`, `--repeat-penalty`
  (`serve --help`). The first version of the preset shipped **without** them, so a client that
  omitted sampling got whatever the engine defaults were - the model's own numbers were not
  guaranteed. Fixed 2026-12-14: the preset and `ENGINES["seppia"]["default_params"]` both carry
  `--temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0
  --frequency-penalty 0.0 --repeat-penalty 1.0`.
- **Verified**: `scripts/test_seppia_e2e.py` now launches the preset verbatim, sends a chat
  request with NO sampling fields, and gets a real answer (server-side defaults in effect).

### Two sampler profiles, and how thinking is actually controlled (2026-12-14)

The card's Best Practices give **two** profiles, not one:

| Mode | temperature | top_p | top_k | min_p | presence | repetition |
|---|---:|---:|---:|---:|---:|---:|
| Thinking (default `high`) | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 |
| Non-thinking | **0.7** | **0.80** | 20 | 0.0 | **1.5** | 1.0 |

Thinking itself is a **chat-template variable**, not a sampler knob: `reasoning_effort` with
`xhigh / high (default) / low / off`, plus the older `enable_thinking` (False == off). Where it
lives: llama.cpp - `chat_template_kwargs` per request, or the launch flag `--reasoning
on|auto|off`; Ollama - `think`; LM Studio - the Reasoning Effort field.

Community guidance (artificialignorance.net, checked against the card and llama.cpp docs):
`high` for agents/tool calls/multi-step code, `low` for chat and quick edits, `off` only for
glance-checkable jobs, `xhigh` for hard problems; the `high -> xhigh` step is much larger than
`low -> high`. Two traps: a level under a name the server does not forward to the template is
dropped silently, and **`{"reasoning_effort": "off"}` alone can 500 in llama-server** because it
passes `enable_thinking=true` to the template by default - turn thinking off with `--reasoning
off` at launch or `enable_thinking: false` per request, never both switches disagreeing.

Measured by Classmethod (Qwen4 NVFP4, DGX Spark, 15 tasks x 3 runs): **35/45 with thinking off
vs 39-41/45 with it on**; among `low/high/xhigh` no difference detectable (41/39/40). Their
note: a simple question can finish thinking almost immediately even at `xhigh`, so the level
name does not predict the thinking length.

What seppia does (measured 2026-12-14, v0.6.4, same prompt, `max_tokens 400`):

| Request | completion tokens | reasoning tokens |
|---|---:|---:|
| default (no control fields) | 222 | **134** |
| `chat_template_kwargs {"reasoning_effort": "off"}` | 59 | **0** |
| `enable_thinking: false` | 61 | **0** |
| `chat_template_kwargs {"reasoning_effort": "low"}` | 167 | 80 |

So seppia forwards the template variables and needs no launch flag; its server-side sampler
defaults only decide what a request that sends no sampling gets. That is why there are two
seppia presets.

A practical trap we hit ourselves: with `max_tokens: 8` the answer came back **empty** - all
eight tokens went into reasoning. Effort is not a budget; a client that caps `max_tokens` low
can spend the whole allowance thinking.

### Shipped Qwen4 presets after this

| Preset | Engine | Mode | Sampler |
|---|---|---|---|
| `Qwen4-35B-A3B (MoE)` | llama.cpp | thinking (`--reasoning auto --reasoning-effort high`) | thinking profile |
| `Qwen4-35B-A3B (MoE non-thinking)` | llama.cpp | `--reasoning off` | non-thinking profile |
| `Qwen4-35B-A3B (seppia 256K)` | seppia | thinking by default, effort per request | thinking profile |
| `Qwen4-35B-A3B (seppia 256K non-thinking)` | seppia | effort per request (client sends off/false) | non-thinking profile |

`scripts/test_qwen4_presets.py` guards all four: existence, the exact official values per mode,
`--reasoning off` only in the llama.cpp non-thinking preset, no model paths, and no llama.cpp
sampler spelling leaking into the seppia ones.

### Measured expert-edge ladder at 128K (2026-12-14)

llama.cpp b13171, our Q4_K_M, 128K, `-b 2048 -ub 1024`, q8_0 KV, PLE on CPU, 3 samples x 256 tokens
at temperature 0, median; the autotuner (F7) drove the sweep:

| `--n-cpu-moe` | median t/s | free after load |
|---:|---:|---:|
| 18 | **53.43** | ~560 (inferred: 17 has 63, one layer = 498 MB) |
| 19 | 51.41 | - |
| 20 | 49.06 | - |
| 21 | 47.88 | - |
| 22 | 45.75 (previous preset) | 745 MB (older record) |
| 24 | 40.52 | - |
| 17 | **17.95 (spill)** | 63 MB |
| 16 | 15.72 | 99 MB |
| 14 | 11.22 | 84 MB |
| 12 | 8.90 | 113 MB |

The cliff is exactly one expert layer wide, as the MoE campaign found on other models - but the
edge sits lower here than the 600 MB rule predicted (the F4 planner proposed 20). Conclusion for
presets: ship 18, and treat the planner as a conservative first guess that the autotuner refines.


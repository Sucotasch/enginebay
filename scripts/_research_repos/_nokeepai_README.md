---
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model: nokeepai/Qwen4-35B-A3B-Unbound
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
tags:
- gguf
- llama.cpp
- qwen4
- qwen4_moe
- abliterated
- uncensored
- roleplay
- unbound
- nokeep-labs
- multilingual
- tool-calling
- coding
- creative-writing
---

![Qwen4 Unbound 1.4 for GGUF. File information and verification below.](assets/qwen4-unbound-v1.4.png)

# Qwen4 Unbound 1.4 · GGUF

**Start with [`Q4_K_M`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/Q4_K_M) for llama.cpp.** Download both files in that folder (**37.31 GB** total). Open part `00001` and leave `00002` next to it. The second file holds the embedding table, which you can keep in system RAM.

[Unbound v1.4](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound) is Qwen4-35B-A3B, uncensored, with the stock model's rough edges fixed: fewer wrong-language replies, steadier tool calls and room to answer after thinking. [What it fixes](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound#what-unbound-fixes) · [What's new in 1.4](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound#whats-new-in-14)

[Choose a size](#choose-a-size) · [Matched gate and up types](#matched-gate-and-up-types) · [Swap the table](engram/README.md) · [Imatrix and layouts](docs/QUANTIZATION.md)

**Already on 1.3?** All 13 standard second parts match their 1.3 checksums. For Q4_K_M, you can [reuse the 14.08 GB table](docs/UPGRADE.md) and download just the new 23.23 GB first part.

## Run Q4_K_M

Use a Qwen4-compatible llama.cpp build. This downloads only the two required files. The command starts a local server with an 8K context.

```bash
hf download nokeepai/Qwen4-35B-A3B-Unbound-GGUF --revision v1.4 \
  --include "Q4_K_M/*.gguf" --local-dir ./unbound-gguf
llama-server \
  -m ./unbound-gguf/Q4_K_M/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf \
  -ot per_layer_token_embd=CPU --jinja --ctx-size 8192 \
  --temp 0.7 --top-p 0.95 --top-k 20 --repeat-penalty 1.0 \
  --host 127.0.0.1 --port 8080
```

For chat and writing, try low thinking and the [SillyTavern preset](sillytavern_qwen4_unbound_v1_4.json). If you want a short response, ask for a specific length. For longer coding tasks, leave room for the final answer after thinking.

## Choose a size

* **Start here** — [`Q4_K_M`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/Q4_K_M) totals 37.31 GB, with a 23.23 GB main file.
* **Smaller downloads** — [`IQ4_XS`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/IQ4_XS) is 32.23 GB. The smallest pair is [`IQ2_M`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/IQ2_M) at 25.52 GB.
* **Higher precision** — [`Q6_K`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/Q6_K) totals 53.34 GB. [`Q8_0`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/Q8_0) is 59.99 GB.

![Thirteen GGUF downloads by main and embedding file size. The table below lists the values.](charts/v1_4_gguf.png)

<details>
<summary><b>All 13 standard downloads and embedding types</b></summary>

Sizes use decimal GB. Allow extra memory for the context, cache and runtime. The embedding precision comes from the actual tensor header. The folder name describes the main model.

| Folder | Both files | Main | Table | Table type |
|---|---:|---:|---:|---|
| [`Q8_0`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/Q8_0) | 59.99 | 38.23 | 21.76 | `Q8_0` |
| [`Q6_K`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/Q6_K) | 53.34 | 31.58 | 21.76 | `Q8_0` |
| [`Q5_K_M`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/Q5_K_M) | 43.15 | 27.79 | 15.36 | `Q5_1` |
| **[`Q4_K_M`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/Q4_K_M)** | 37.31 | 23.23 | 14.08 | `Q5_0` |
| [`Q4_K_S`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/Q4_K_S) | 35.79 | 21.71 | 14.08 | `Q5_0` |
| [`IQ4_XS`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/IQ4_XS) | 32.23 | 20.71 | 11.52 | `IQ4_NL` |
| [`IQ3_M`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/IQ3_M) | 31.46 | 19.94 | 11.52 | `IQ4_NL` |
| [`Q3_K_M`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/Q3_K_M) | 29.72 | 18.20 | 11.52 | `Q4_0` |
| [`Q3_K_S`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/Q3_K_S) | 28.62 | 17.10 | 11.52 | `Q4_0` |
| [`RCO-IQ3_S`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/RCO-IQ3_S) | 28.13 | 16.61 | 11.52 | `IQ4_NL` |
| [`IQ3_XXS`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/IQ3_XXS) | 27.92 | 16.40 | 11.52 | `IQ4_NL` |
| [`RCO-IQ3_XXS`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/RCO-IQ3_XXS) | 27.06 | 15.54 | 11.52 | `IQ4_NL` |
| [`IQ2_M`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/IQ2_M) | 25.52 | 14.00 | 11.52 | `IQ4_NL` |

</details>

## Matched gate and up types

**Use these if your runner rejects a mixed gate/up layer.** Some fused expert kernels need the two tensors in each pair to have the same precision. These variants raise the lower-precision gate where necessary. The regular variants keep the 1.3 layout. Both use the same weights from 1.4.

| Matching gate and up types | Both files | Extra vs standard | Gates changed |
|---|---:|---:|---:|
| [`Q4_K_M-Paired`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/Q4_K_M-Paired) | 38.07 GB | +0.76 GB | 11 |
| [`Q5_K_M-Paired`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/Q5_K_M-Paired) | 44.16 GB | +1.01 GB | 10 |
| [`Q6_K-Paired`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/Q6_K-Paired) | 53.99 GB | +0.65 GB | 10 |
| [`IQ3_M-Paired`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/IQ3_M-Paired) | 32.47 GB | +1.01 GB | 19 |
| [`Q3_K_M-Paired`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/Q3_K_M-Paired) | 30.14 GB | +0.42 GB | 10 |
| [`IQ3_XXS-Paired`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/IQ3_XXS-Paired) | 28.33 GB | +0.41 GB | 11 |
| [`IQ2_M-Paired`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/v1.4/IQ2_M-Paired) | 25.84 GB | +0.32 GB | 11 |

Get both numbered files from your chosen folder. The second part is byte-identical to its standard counterpart. We verified all 41 gate/up pairs in each variant and tested llama.cpp. Compatibility with Basalt-Ada still needs confirmation. [See every tensor type](docs/TENSOR_TYPES.tsv)

## Optional files

* **Different embedding precision** — [Five standalone tables and a tested `--ple` command](engram/README.md). The normal split already includes a table.
* **Vision** — Download either [BF16](mmproj-BF16.gguf) or [Q8_0](mmproj-Q8_0.gguf) and add `--mmproj` followed by its local path. Both projectors match 1.3. We have not tested image input on these GGUF builds.
* **Multi-token prediction** — The `1207` head is in part one of each pair. The [standalone Q8_0 drafter](MTP/mtp-Qwen4-35B-A3B-Unbound-Q8_0.gguf) is for runners that request it separately. We have not measured speculative decoding speed here.
* **Custom quantization** — [Importance matrix](imatrix/Qwen4-35B-A3B-Unbound-v1.4.imatrix.gguf_file) · [Per-tensor layouts and conversion notes](docs/QUANTIZATION.md).

## File checks

Your file manager may show an earlier date for part two. Check the SHA-256 before reusing it. If a runner cannot open the pair, check that both filenames share the same prefix, that both hashes match and that the runner supports Qwen4. A standalone embedding needs `--ple`.

We ran all **20 pairs** through llama.cpp, then tested the Q4_K_M first part with a standalone Q8_0 table. All **84 short requests** returned the expected answer across arithmetic, German, Russian and chat. These checks establish basic decoding. We ran the full benchmarks on BF16.

[Input hashes and replies](docs/SERVER_CHECKS.tsv) · [File sizes and SHA-256](MANIFEST.tsv) · [Build details](docs/QUANTIZATION.md)

## Updating from 1.3

Check the hashes of both parts before downloading again. [Check your files](docs/UPGRADE.md) · [SHA-256 list](SHA256SUMS.txt) · [Changelog](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound/blob/v1.4/docs/CHANGELOG.md)

On the reference BF16 checkpoint, Tool-Eval-Bench rose from 87.0% to 91.7% over three matched runs. MMLU improved from 233 to 244 correct answers out of 300. The [benchmark report](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound/blob/v1.4/docs/BENCHMARKS.md) separates BF16 results from runtime checks.

## Other downloads

[BF16](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound) · [FP8](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-FP8) · [NVFP4](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4) · [MLX-4bit](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit) · [MLX-6bit](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-MLX-6bit) · [MLX-8bit](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-MLX-8bit) · [Basalt](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt) · [Strata](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Strata) · [LoRA](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-LoRA)

> **Safety notice** — Unbound can answer harmful requests. Add independent moderation and enforce approval for side effects outside the model.

Built by [nokeep labs](https://nokeep.ai/labs/models/qwen4-unbound/). See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the upstream license and hosted-use attribution term.

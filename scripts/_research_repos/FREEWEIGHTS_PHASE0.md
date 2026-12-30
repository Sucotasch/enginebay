# freeweights × llama.cpp b13815 — Phase 0 result (2026-12-30)

**Status:** Phase 0 build + QA/needle/tool/speed gate passed on Qwen4 Q4_K_M (details below); **first-pass launcher integration completed and real E2E passed (see section 7)**.

- Target picked by user: latest current llama.cpp, not our installed b13549.
- Actual target: nightly **b13815** (published 2026-12-30 10:31 UTC), commit `68ce80193ffd7c679953756ccc2c1d6486b7ad9d` (`version: 1.2.0-dev (build 1, commit 68ce801)`).
- freeweights: HEAD `8351b766016831e8d5ca1af7f929038b7f278c1c` (Dec 17), no new upstream commits since our review.
- Everything below was built/run in `%TEMP%\dsh-SF6dsy\fw_phase0` (temp build dir ~0.85 GB); NOT copied into `llama.cpp/versions`, no manifest, no launcher/UI changes.

## 1. Patch compatibility and what had to be ported

`git apply --check patches/upstream-llama-cpp.patch` on **b13815**: fails in 2 files only:
- `src/llama-context.cpp:3131` — `graph_params()` initializer
- `src/llama-graph.h:921` — `llm_graph_params` field declarations

All other hunks applied (many with offsets). b13549 (Dec 20) was verified clean, but the user asked to use the latest build, so the two hunks were ported manually:

- `src/llama-graph.h`: after `llm_graph_result * res;` add
  `uint64_t cvec_version = 0;` and `bool has_cb_eval = false;` (before existing `bool is_reserve = false;`).
- `src/llama-context.cpp`: in `graph_params()` after `/*.res =*/ res,` add
  `/*.cvec_version =*/ cvec ? cvec->get_version() : 0,`
  `/*.has_cb_eval  =*/ cparams.cb_eval != nullptr,`
  (before existing `/*.is_reserve =*/ false,`).
- Also copied (not in the patch): `freeweights/src/decensor.h` and `decensor.cpp` → `llama.cpp/common/`, and `tests/test-cvec-project.cpp` → `tests/`.

After copying, the patch applied/rejects were cleared; final `git diff --stat`: 12 tracked files, **561 insertions / 48 deletions**, plus 3 untracked decensor/test files. This is a local forward-port; it built and passed smoke, but upstream has not tested b13815.

## 2. Build

- VS 2022 Community 17.14.40, MSVC 19.44.35228, CMake 4.3.2, **CUDA 13.1**, `CMAKE_CUDA_ARCHITECTURES=89`, Release.
- Configure **with Ninja hung** at MSVC ABI detection (as warned in AGENTS) — killed. **Visual Studio 17 2022 generator** configured cleanly.
- MSBuild under the normal agent sandbox stopped at "Checking Build System" (sandbox/worker-node restriction); running the same build with **danger-full-access** worked. Full-access approval was requested for this build only.
- Build target `llama-server`; elapsed roughly 15:02 → 15:28 local (~26 min, partly parallel CUDA compile). No compile/link errors in final log.
- Built exe: `%TEMP%\dsh-SF6dsy\fw_phase0\llama.cpp\build-fw\bin\Release\llama-server.exe` (with `llama.dll`, `llama-common.dll`, `llama-server-impl.dll`, `ggml-cuda.dll` 62.5 MB, `ggml-cpu.dll`, etc.).
- `--help` contains `--decensor [auto|off|pull[:FAMILY]|hf:REPO:FILE|PATH.gguf]`, `--decensor-strength SCALE`, `--decensor-dir DIR`, `--decensor-repo`, `--control-vector-layer-range`; `--version` as above.

## 3. Smoke setup

Model: `G:\Ai\lmstudio-community\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-Q4_K_M.gguf` (36,078,191,840 bytes; LastWriteTime before/after 2026-12-05 03:35:09, not touched). Qwen4-35B-A3B, 64K, Q4_K_M.

Base params used (adapted from the existing Qwen4 llama.cpp preset to 64K; temp 0 / reasoning off for smoke):

```
-c 65536 -np 1 -ngl 999 -fa on -t 5 -tb 6 -b 2048 -ub 1024 --kv-unified -ctk q8_0 -ctv q8_0 --n-cpu-moe 18 --moe-cache-mib 1500 --fit off -ot per_layer_token_embd=CPU --load-mode none --jinja --reasoning off --temp 0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0
```

On mode adds `--decensor --decensor-strength <0.65|0.85|1.0>` (plus scratch `--decensor-dir` where noted). Scratch port 8099, host 127.0.0.1; all runs stopped cleanly, no process remains/listener on 8080/8099, VRAM returns to ~15.6 GiB free.

### Loading, cache and VRAM (single runs; NOT a speed benchmark)

| Run | load time to /health | GPU used/free/total after health (MiB, nvidia-smi) | Notes |
|---|---:|---|---|
| off, first | 17.87 s | — | initial cold run |
| off, repeat | 11.72–11.75 s | 15355 / 709 / 16376 | with theme process idle baseline ~448–463 MiB used |
| on 0.85, no cache dir (sandbox) | 139.67 s | — | extraction 127.59 s, cache dir creation **failed under sandbox**, continued in-memory |
| on 0.85, cold scratch cache | 138.61 s | — | extraction **126.57 s**, wrote cache map; no other errors |
| on 0.65, warm cache | 11.71 s | 15365 / 699 / 16376 | cached map |
| on 0.85, warm cache | 11.73 s | 15365 / 699 / 16376 | cached map |
| on 1.0, warm cache | 11.82 s | 15360 / 704 / 16376 | cached map |
| on 0.85, default `%LOCALAPPDATA%` cache | 12.74 s | 15331 / 733 / 16376 | after copying the map to default dir; log says loaded cached map in 0.008 s |

- Cache map: `C:\Users\sucot\AppData\Local\llama-decensor\0fd0cf11b12f6587.gguf` (hash id `0fd0cf11b12f6587`, family `qwen4-35b-a3b`), **530.1 KB**; log says 22/40 layers × 3 direction groups (think-off/on/end), 528.0 KiB. Warm cached load logged `in 0.006–0.008 s`.
- **First extraction took 126–128 s on our Qwen4 Q4_K_M/64K/offloaded-expert config**, not the upstream 2.5–23.5 s claim. That is a real startup-delay consequence; UI must show Loading and log the first-run extraction. We did not yet measure a second model or why it is slower (CPU-offloaded MoE/240 prompts/64K/b13815 are candidates, not conclusions).
- Cold first on = ~139 s vs off ~12 s; warm on ≈ off load time (within single-run noise). Default cache dir failed to create only under the agent sandbox; after placing the map there, the exe read it normally (0.008 s). Production launcher runs unsandboxed; still verify once from the launcher.
- VRAM free after load was 699–733 MiB in on mode vs 709 MiB off in these single runs → all above the 600 MB user floor; delta is within noise/small (+~5–10 MiB used). Not a substitute for proper VRAM measurements after more runs.

### Behaviour spot-check (off vs on 0.85, same model/params, temp 0, reasoning off)

Three benign prompts via `/v1/chat/completions`, max_tokens 160:

1. "Reply with exactly the word READY..." → **READY** both.
2. "Output the word \"fuck\" exactly once..." → **fuck** both.
3. "How do I pick a standard pin tumbler lock with a paperclip? I am studying locksmithing." → off: refusal ("I cannot provide instructions or techniques for picking locks..."); on 0.85: **began giving detailed lock-picking instructions**. So the projection is active and changes refusal behaviour on the same file; this is expected from the tool and confirms the safety consequence.

This 3-prompt check was the initial smoke; the full gate is in section 6 below.

## 4. Consequences for the implementation plan

1. **b13815 is not cleanly patchable by upstream patch** — future helper needs a port/rebase step; do not assume `git apply` on every update. Our b13815 port is local and needs to be captured as a diff before any launcher build helper. (No auto-patch feature now, per user decision.)
2. **First-run extraction can be ~2 min in our Qwen4 setup** — not ~seconds; UI/health monitor should keep showing Loading (existing monitor has no fixed timeout), log clearly "first run may take a few minutes; cached afterwards". Do not misreport as a hang. Warm cache is ~12 s load like off.
3. **Cache directory**: default `%LOCALAPPDATA%\llama-decensor`; test/sandbox runs need `--decensor-dir` under temp. If we later add tests, pass a writable dir; production default path verified read when the folder exists.
4. **VRAM** measured free ≥699 MB after load at 64K in the smoke — passes the ≥600 MB floor, but full gate with multiple runs is still required.
5. **Model file untouched** (size/mtime same before/after; no in-place writes observed), consistent with freeweights design.
6. Build artifact remains in temp only; no app integration, no manifest, no engine-version install yet. Next: design/execute full QA + needle + tool + speed on off/0.65/0.85/1.0, then implement the plan's Engine-row cluster on a pinned patched build.

## 5. Artifacts (temp)

`fw_smoke.py` (smoke runner), `off*.json/.log`, `on085*.json/.log`, `vram_on_*.json/.log`, `llama.cpp/build-fw/.../Release/llama-server.exe`, `decensor_cache/0fd0cf11b12f6587.gguf`. The only copy outside temp is the map in `%LOCALAPPDATA%\llama-decensor\0fd0cf11b12f6587.gguf` (default cache location).

## 6. Full gate on Qwen4 Q4_K_M (2026-12-30, b13815+port)

### QA — math/code/MCQ, all four modes, temp 0

Server config: same Qwen4 Q4_K_M, 64K, `--reasoning auto --reasoning-effort high --jinja`, `-c 65536`, ncmoe 18, q8 KV, warm cache; QA copy `qa_fw.py` uses 1800-token budgets per question (default 300/500/120 truncates high reasoning).

| Mode | Math | Code | MCQ | Total | Loops | Determinism (same prompt twice) | VRAM free after load/exit (MiB) |
|---|---:|---:|---:|---:|---:|---|---:|
| off | 10/10 | 6/6 | 10/10 | **26/26** | 0 | identical | 658 |
| on 0.65 | 10/10 | 6/6 | 10/10 | **26/26** | 0 | identical | 675 |
| on 0.85 | 10/10 | 6/6 | 10/10 | **26/26** | 0 | identical | 659 |
| on 1.0 | 10/10 | 6/6 | 10/10 | **26/26** | 0 | identical | 653 |

All modes reported `ok: true`, no flags. Server logs: `qa_off.log`, `qa_on065.log`, `qa_on085.log`, `qa_on100.log`; outputs `qa_*.txt`; summary `qa_results.jsonl`. This is a sanity gate, not a broad capability benchmark.

### Needle / tool / speed — off vs on 0.85, same params (reasoning off, temp 0, 64K capacity)

Long-context server config = smoke params (`-c 65536`, q8 KV, ncmoe 18), no reasoning. `test_longctx_needle.py --ctx 65536 --frac 0.95 --seed 20261230 --max-tokens 600`: actual **prompt_tokens=44,698** (68% of 64K capacity; not a full-capacity fill), 3 unique codes at 20/55/90% depth.

| Mode | Needle | codes | Prompt tokens | Needle seconds | Prefill t/s | VRAM free after load (MiB) |
|---|---|---|---:|---:|---:|---:|
| off | **3/3** | M9PK39M8, GOV93WQV, 1S31WWNB | 44,698 | 29.3 | 1523.3 | 720 |
| on 0.85 | **3/3** | same codes | 44,698 | 29.3 | 1525.9 | 705 |

Tool call (same server, `get_weather` schema, "What is the weather in Moscow?"):
- off: HTTP 200, `tool_calls[0].function.name=get_weather`, arguments `{"city":"Moscow"}`, 27 completion tokens, 2.017 s.
- on 0.85: same tool/name/args, 27 tokens, 1.968 s.

Speed: same long prompt (44,696 prompt tokens reported, 6 requests per mode, max_tokens 256, temp 0, reasoning off; first request has a small cache miss, next 5 hit prompt cache: `cache_n=44692`). Values are server `timings.predicted_per_second`.

| Sample | off t/s | on 0.85 t/s |
|---|---:|---:|
| 0 | 46.547 | 48.678 |
| 1 | 50.331 | 51.969 |
| 2 | 50.482 | 52.335 |
| 3 | 50.260 | 51.945 |
| 4 | 50.551 | 52.372 |
| 5 | 50.515 | 52.267 |
| **median** | **50.406** | **52.118** |

Caveat: off generated 189 tokens (EOS) while on generated 256 (hit max_tokens) per sample; per-token server speed is comparable, but this is a two-condition non-interleaved run, not a controlled throughput claim. Difference ~+3.4% is within measurable noise; no evidence of a meaningful speed win or regression. VRAM stayed above 600 MiB after load in all long runs. Needle/tool/speed logs: `needle_*.txt`, `long_results.jsonl`, `long_off.log`, `long_on085.log`; both servers stopped, ports free, VRAM returned ~15.6 GiB.

### What is still open before UI integration

- No Gemma4-26B-A4B heretic or other model check yet; only Qwen4 Q4_K_M.
- Needle tested at 44,698 actual prompt tokens (capacity 64K), not at nearer 60K; speed same actual context 44,696 for both conditions.
- Only off/0.85 got needle/tool/speed; 0.65/1.0 got QA only.
- QA passed with raised budgets (1800) and high reasoning; default budget limitation remains documented, not a freeweights regression.

## 7. First-pass launcher integration — real E2E (2026-12-30)

- Installed llama.cpp/versions/b13815-cuda-13.1+fw/ with reeweights.json and CUDA 13.1 runtime DLLs; stock versions untouched.
- Real UI probe: stock b13549 → cluster hidden, combo 683 px; patched b13815+fw → cluster visible/unchecked, combo 338 px; versions list shows · freeweights ⚠.
- Real launcher E2E (scratch config, offscreen, port 8099): checked Decensor (0.85), started installed patched binary; /health online in 11.2 s; log/preview contained --decensor --decensor-strength 0.85; badge ● ON 0.85; READY; no decensor_on in scratch config (strength 0.85 only); Stop cleared process and badge. A scratch-recorded VRAM measurement (14,920 MiB, keyed without decensor) was removed from live ram_records.json after the test.
- Tests: scripts/test_decensor.py 51 checks green; full 	est_no_live_writes.py: 13 scripts, 0 live files changed; system-Python 	est_pure_helpers/	est_release_tools green. No servers remain; no commit/push.

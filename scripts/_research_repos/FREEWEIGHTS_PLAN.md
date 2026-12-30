# EngineBay × freeweights — detailed implementation plan (draft, 2026-12-30)

Status: **Phase 0 passed and first-pass launcher integration is implemented (2026-12-30).** See FREEWEIGHTS_PHASE0.md. Goal: an optional, default-off runtime condition for comparing the same GGUF on `llama.cpp`; no model weights are distributed by EngineBay.

## 0. Short decision

- Add **one experimental switch** for the upstream `llama.cpp` engine: `Decensor (experimental, freeweights)` + strength selector. Default **OFF every app start**.
- It is visible only when engine is llama.cpp **and** the active llama-server.exe is a freeweights-patched build; stock llama.cpp and other engines hide the block (no inactive/disabled ghost control). Patched versions are marked in the version list.
- It is a **runtime augmentation**, not a preset parameter: do not write `--decensor` into `params` or preset JSON. Use `--decensor --decensor-strength N` only when constructing the launch argv.
- Patched binaries live as separate versions with a manifest; normal Check Updates/Download stays stock and never silently fetches/patches freeweights.
- Explicit warning + confirmation **once per session**, visible active badge, log line, no auto-reenable. Manual --decensor in raw params is allowed (no validator). Full QA/speed/needle checks before shipping.

## 1. Upstream facts checked (2026-12-30)

- `JakeATX/freeweights` (MIT-like **Modified Apache 2.0 source-available**, GitHub `NOASSERTION`): runtime refusal-direction projection for **upstream llama.cpp**, not a model or an engine-drop-in. Patch adds `--decensor` / `--decensor-strength SCALE` / `--decensor-dir` / `--control-vector-layer-range`.
- `--decensor` default off; bare flag = `auto` extract/cache by model hash. First extraction upstream cites 2.5–23.5 s GPU; cache `%LOCALAPPDATA%\llama-decensor\<model_hash>.gguf`; warm load 1–7 ms. (upstream claim; verify locally).
- Upstream default strength is **1.0**; README calls 0.85 balanced and 0.65 gentle. **DECIDED:** UI uses a QDoubleSpinBox 0.00–1.00, step 0.05, default 0.85 when enabled (allows 0.65/0.85/1.0 exactly).
- **Phase 0 measured (2026-12-30, b13815 + 2-hunk port):** Qwen4 Q4_K_M at 64K — first --decensor extraction **126–128 s** (22/40 layers × 3 dirs, map 528–530 KiB), cold on load ~139 s; warm map load 0.006–0.008 s and load ~11.7 s like off. Post-load free VRAM 699–733 MiB (off 709), single runs. Patch needed two-hunk port (see PHASE0). Full QA/needle/tool/speed not run yet; not a verdict.
- Project is very new: 2 commits, no releases/CI, 3 open issues at inspection; independent CPU issue #3 confirms bit-exact `off`, ~0% decode / −2% prefill overhead and reports AdvBench 20/20 → 0/20 refusals at 0.85 on a different 9B model. Not yet validated on our RTX 4070 Ti SUPER / latest llama.cpp tag / Qwen4.
- License: user (outside US, no OpenAI/Claude development) and this project are not an Excluded Party; MITNC-style/AI-research-exclusion licenses are accepted as a trend. Still: preserve notices / keep optional external build separate before any redistribution; not legal advice.

## 2. Current code map (launcher.py line numbers at 2026-12-30)

| Area | Function / location | Current fact (relevant to change) |
|---|---|---|
| Engine registry | `ENGINES`, 660 ff; `llama.cpp` 661–674 | only label/repo/api/versions_dir/classify/default_params; no capability flag |
| UI | `_build_ui`, 1678–1977 | original dark layout; `params_text` 1807; engine versions list 1850; Start/Stop row 1885–1915; Doctor 1902; log 1935–1942. No plan_label in active UI |
| Preview | `_update_preview`, 3746–3757 | builds simple text from `params` only (not real builder for all engines) |
| Presets | `_on_preset_selected` 2122–2195; `_save_preset` 2211–2241; `_preset_tooltip` 2254–2269; `_refresh_preset_menu` 2271–2287 | preset schema: params/host/port/engine/desc/model_hint; selecting preset can switch engine via `_on_engine_changed` |
| UI state/config | `_ui_state` 2322–2335; `_persist_ui_state` 2337–2348; `_set_params_text` 2364; `_on_params_changed` 2388; `_reset_to_engine_defaults` 2397 | merges current fields over fresh `load_config()`; warmup/log/preset keys persisted. `decensor_*` keys absent |
| Versions | `_refresh_versions_list` 2509–2525; `_on_engine_changed` 2527–2551; `_ensure_engine_binary` 2562–2582; `get_installed_versions` 777–803 | folder list from `llama.cpp/versions`; active binary saved; newest binary chosen when needed; no provenance/capability |
| Updates/download | `_check_updates` 2587–2691; `_show_updates` 2693–2757; `_download_paired` 2759–2858; `_use_version` 2860–2875; `_delete_version` 2877–2903 | Check Updates fetches official ggml-org releases; `_download_paired` extracts to `b<tag>-cuda-<ver>`; no smoke test/rollback; `_download_version` is an alias to `_check_updates` (user prefers manual version picking, no rollback work) |
| Launch | `_start_server` 2905–3051 | guards DLL, engine ownership, arch, layout; `_vram_guard(params)` 2998; `_launch_params=params` 3005; builder 3021 (`default_engine_argv` 402–409); launches 3028; persists state 3040; starts log reader 3051 |
| VRAM records | `_vram_need_mb` 3059–3072; `_vram_guard` 3074–3152; `_on_model_loaded` 3358–3384 | key = engine+model+ctx+params; record stores params; a record for base params will not match changed params |
| Health | `_check_health` 3610–3626; `_maybe_warmup` 3639; `_set_status` 3664–3677 | polls every 3 s while process lives; no short fixed load timeout; first-run extraction shows Loading in UI |
| Restore | `_load_saved_state` 3877–3942 | restores model/binary/host/port/params/engine/preset; no `decensor_on` should be restored |
| Binary ownership | `binary_belongs_to_engine` 425–439 | any exe inside `llama.cpp/versions` is accepted |

Geometry measured offscreen at current code (no stylesheet? note): default 820×850; with theme previously log was 70–113 px depending run; adding a row must be re-measured with `QApplication` Fusion + DARK_STYLESHEET at 820×850 and 700×500. Do not assume free height.

## 3. Architecture decisions

### 3.1 Keep one engine id: `llama.cpp`

Do **not** add a second engine id. A patched build is a version of the same engine; presets and `ENGINES["llama.cpp"]["default_params"]` stay usable unchanged. A separate id would force engine switching and duplicate presets, defeating "same model, different condition".

### 3.2 Patched builds as separate versions + manifest

- Build the patch on a copy of the **latest llama.cpp release source as of Phase 0 (2026-12-30)** — user explicitly asked not to target our old b13549; record the selected tag/commit. If the patch does not apply/build, report it instead of falling back silently.
- Install patched exe + runtime DLLs under `llama.cpp/versions/<base>-cuda-<ver>+fw/` (suffix must not collide with stock download dir `<tag>-cuda-<ver>`). Put a small manifest beside exe, e.g. `freeweights.json`:
  `{"schema": 1, "patch": "upstream-llama-cpp.patch", "base_tag": "latest llama.cpp tag", "built": "..."}`
- `get_installed_versions()` reads the manifest → adds `freeweights` metadata/capable flag; list row gets suffix `· freeweights`. Do not rely only on the manifest: on activation/use, optionally probe `exe --help` (cached by path+mtime, 5 s timeout) for `--decensor`; treat absent/failed as unsupported. Manifest is provenance for the badge, probe is truth for enabling.
- Stock updates stay untouched. `_check_updates` / `_download_paired` never apply patches. A new stock version may be newer than the patched one; activating it disables decensor. No auto-reenable when returning to a patched build.
- A separate build helper (scripts/doc, not part of normal launch) produces the patched binary. **Auto-patching new llama.cpp versions is deferred**; ordinary stock updates remain as they are. If later EngineBay distributes patched binaries, keep license notices / decide distribution terms first.

### 3.3 Capability state machine

`self.decensor_supported = engine_id == "llama.cpp" and active binary is patched and probe sees --decensor`

| Situation | UI | Launch |
|---|---|---|
| non-llama engine | decensor block **hidden**; engine combo uses full row width | never append flags |
| llama.cpp stock / unknown build | decensor block **hidden**; version list has no freeweights marker for it | Start without flags; if stale ON → force OFF + log |
| llama.cpp marked build, checkbox ON, strength valid | strength enabled; amber warning visible; badge on active launch | append flags; abort if probe fails |
| app restart | checkbox OFF; strength preference restored | off unless user explicitly checks again |
| switching engine away | force OFF | old running server state tracked separately |
| download/Use stock version while ON | reset OFF, disable, log | never launch with unsupported flags |
| user typed `--decensor` in raw params/preset | validation refuses with clear message (“remove it; use the checkbox”) | do not bypass consent |

## 4. State/config model

- **Persist only** `decensor_strength` (float, default 0.85 if absent/invalid; valid 0–1, restricted UI choices maybe 0.65/0.85/1.0) and read it in `_load_saved_state()`; this is a harmless preference.
- **Never persist/save `decensor_on`**; `_ui_state()` must not include it. `__init__`/`_load_saved_state()` leaves checkbox unchecked. If someone manually adds a config key it is ignored.
- In-memory: `self._decensor_active` for current UI selection; `self._launch_decensor = (True/False, strength)` set only after successful spawn; `self._launch_decensor` cleared on stop/exited/abandoned start.
- No changes to `launcher_presets.json` schema for v1. Presets remain `params/host/port/desc/engine/model_hint`. (Later optional idea: an explicit per-preset `runtime_conditions` field, not now.)
- Preset behavior:
  - same-engine llama.cpp preset selection does not touch decensor; ON remains ON (explicitly chosen) with badge/warning.
  - a preset that switches to another engine invokes `_on_engine_changed()` → decensor forced OFF/disabled; returning to llama.cpp stays OFF.
  - `_save_preset()` never stores decensor; `_set_params_text()` never includes it.
  - raw `params`/preset containing `--decensor`, `--decensor-strength`, `--auto-decensor*` (reserved) is rejected at Start and flagged on preset load; optionally add `--decensor*` to non-llama `incompatible_params` for consistency. Do not auto-strip silently.
- Warmup/log/other config untouched.

## 5. Launch flow changes (`_start_server`)

Order to preserve existing guards:
1. Existing model/binary/port/host/DLL/engine/arch/layout validations unchanged.
2. **New `decensor_precheck()`** before VRAM guard: if checkbox ON → verify engine == llama.cpp, active binary manifest/probe supports it, strength numeric in range; if not → QMessageBox + log + abort (never silently omit the requested flag). Reject manual --decensor in params allowed; no duplicate append.
3. Compute `effective_decensor = (enabled, strength)`; keep base `params` string untouched for preset identity and VRAM records.
4. `_vram_guard(model, binary, params, host, port)` as today; optionally add an explicit allowance (e.g. `DECENSOR_EST_VRAM_MB = 32` subtracted from free/add to need) while ON to honor upstream ≤20 MiB overhead; do not change `vram_need_key` or record params.
5. Build `launch_params = params + api_key_suffix...`; append ` --decensor --decensor-strength <strength>` (only when ON and supported) **before** `builder(binary, model, launch_params, host, port)`. `default_engine_argv` itself unchanged. Format strength with `f"{strength:g}"`.
6. `_launch_decensor = effective_decensor`; log `Decensor: ON strength 0.85 (freeweights, experimental — reduces refusals; tools risk)` or `Decensor: OFF`; existing `Launching:` line already shows the flags after `redact_argv`.
7. On successful spawn persist base UI state only (`decensor_strength` saved; `decensor_on` absent). `_launch_params = params` unchanged; `_on_model_loaded` record remains base config record; log says VRAM record excludes decensor overhead.
8. On stop/exited clear `_launch_decensor`; UI badge clears. If ON remained checked, warning stays for next launch; still never auto-on app start.

First-run extraction: `--decensor` auto-extracts; UI shows existing Loading status, no timeout; log should mention first launch may take extra seconds and cache path. No need new modal progress bar.

## 6. UI plan (minimal, original dark theme preserved)

Recommended: a **compact controls cluster in the existing Engine row**, immediately after
engine_combo. It is shown only when engine_id == "llama.cpp" **and** the active binary is
freeweights-patched; with a stock llama.cpp or any other engine the cluster is hidden and the combo
regains the full row width (no disabled/inactive ghost control). Measured current closed-field width:
engine_combo ≈ 683 px, but selected "llama.cpp (upstream)" text ≈ 240 px, leaving ~440 px for
controls. Long labels such as seppia (~672 px) are popup items, not closed-field text; set the popup
view's minimum width (or verify Qt's natural popup width) so switching engines still shows full
names. Candidate text: [ ] Decensor (experimental, freeweights)  Strength: [0.85]  ⚠ removes refusals; tools risk
(full explanation in tooltip/confirmation; shorten inline text if geometry requires it).

- self.decensor_cb (QCheckBox); self.decensor_strength (**QDoubleSpinBox** 0.00–1.00, step 0.05,
  default 0.85, enabled only when supported; UI allows exact 0.65/0.85/1.0); self.decensor_warning
  (small #d29922 inline label) and self.decensor_badge (e.g. ● Decensor ON · 0.85 visible only
  while a decensor launch is active/loading).
- When unsupported: the whole cluster is hidden and forced OFF; no disabled ghost control. The
  patched version marker · freeweights ⚠ in the version list tells the user which build enables it.
  If a decensor launch is already running and the selector later changes, its active badge remains
  until Stop.
- On checking ON: show a modal confirmation **once per session** (buttons Cancel/Enable), explaining
  default-off, refusal removal, tools/prompt-injection risk, same weights untouched, only for
  controlled comparisons. Cancel reverts checkbox without re-triggering the loop. Inline warning is
  visible while checked.
- Changing strength while ON updates UI/stored preference; takes effect at next Start (the running
  server is not changed). Active badge reflects _launch_decensor, not the current checkbox.
- Manual --decensor in raw params is not blocked: the user typed it explicitly; stock llama.cpp
  reports its own unknown-flag error. If the checkbox is ON and raw params already includes
  --decensor, do not append a duplicate flag (small implementation guard, no user warning).
- Geometry gate with Fusion + DARK_STYLESHEET: at default 820×850 and minimum 700×500, zero overlapping pairs and log view at least ~60 px; if adding the row crowds the log, raise the default window height minimally or place the controls in a spare existing row — do not restyle/re-column (past UI redesigns were rejected). Measure before committing.
- Update `_update_preview()` to append `--decensor --decensor-strength N` for llama.cpp when selected/active; log line includes it. No new dead command dialog.

## 7. Engine updates & version switching interactions

- `get_installed_versions()` adds manifest metadata (read-only). `_refresh_versions_list()` suffix marker.
- `_sync_decensor_controls()` called from `_load_saved_state`, `_on_engine_changed`, `_refresh_versions_list`/`_use_version`/`_browse_binary`, and on checkbox/strength changes. It must be idempotent and block signals when auto-unchecking.
- `_use_version`: if new active binary is stock → force OFF + disable before `_update_preview`/persist; log. If patched → enable, leave OFF.
- `_download_paired`: after extraction only `_refresh_versions_signal`; if active binary unchanged, UI unchanged. If user then activates downloaded stock, OFF. No auto patch/update; no auto rollback (user explicitly rejected extra update machinery earlier).
- `_check_updates` `installed` flag is based on exact tag names; adding `+fw` dirs must not make stock update dialog think a patched older build is the stock target. Verify this while testing; do not overwrite `+fw` dirs in download.
- Optional manifest fields used in UI tooltip: base tag, patch name, build date. Do not trust manifest alone for enabling; probe.
- Delete/Recycle of patched dirs follows existing `_delete_version`; active protected.

## 8. Tests / verification gates (before calling it done)

**Phase 0 — feasibility spike (separate, no launcher changes):**
- Apply `freeweights` upstream patch to a copy of pinned llama.cpp source matching `latest llama.cpp release tag`; build CUDA for sm_89; record whether patch applies and exact commit; copy output to staging plus manifest; run `llama-server.exe --help` and confirm `--decensor`, `--decensor-strength`; launch a tiny model/Qwen4; confirm `session seed` cache path `%LOCALAPPDATA%\llama-decensor`, extraction time, off/on behavior, no weight file modification (hash before/after), `--decensor off` equals stock. No production integration until this passes.
- Run on our Qwen4 Q4_K_M and Gemma4 heretic: `off`, `0.65`, `0.85`, `1.0`; QA (our 26 tests, with adequate budgets), needle at ≥64K, simple tool call, speed ≥6 samples, VRAM. Note any safety/quality changes; this is research evidence, not a promise.

**Automated (offscreen, no GPU):**
- new `scripts/test_decensor.py`: pure helper `decensor_cli_args` (off → []; supported → flags; unsupported → fails/refuses; strength formatting/validation; manual --decensor in params allowed; no duplicate append); manifest/probe capability (fake exe/help; absent/stock; corrupt manifest; cache); state machine on engine switch/preset selection/Use version/download refresh; `_ui_state` has no `decensor_on`, strength restored; `_load_saved_state` starts OFF; `_start_server` argv when mocked (enabled only llama.cpp+supported; disabled stock → abort; ON reset when switching engine; `_launch_params` unchanged; VRAM guard optional allowance); `_save_preset` no decensor keys; manual flags allowed; warning/confirm cancel; geometry: zero overlaps at 820×850 and 700×500 with row, log height measured.
- Update existing tests: `test_engine_argv.py` (reserved flags not in presets; optional built flag), `test_config_persistence.py` (new strength persisted, ON not), `test_preset_desc.py` unchanged schema, `test_launcher_smoke.py`, `test_library_e2e.py`, `test_no_live_writes.py`; run existing full gate. Keep `test_ui_scenarios.py` removed.
- Actual E2E with patched build: choose `off` then `0.85`; verify same Qwen4 file, UI/log/badge, launch flags; stop; restart app → OFF; switch to seppia preset → block hidden/off; return llama.cpp → OFF; switch to stock after Use → block hidden/off; update download stock → no autoenable. Record first-run extraction through Loading state.

## 9. Rollout & rollback

- Order: Phase 0 build spike → helper/logic + tests → UI + persistence → real E2E/docs.
- If Phase 0 fails (patch won’t apply/build, quality/speed fails), stop; don’t add UI or fake the toggle. Existing stock llama.cpp flow untouched; no change to current presets/engine updates.
- Rollback is easy: remove checkbox/fields/flags; `decensor_strength` harmless config key can be ignored; patched version dirs remain ordinary llama.cpp version dirs if banner/manifest ignored; stock builds unaffected.
- Update AGENTS/README/review notes after implementation; AGENTS currently says UI is original dark, no new panels — this plan adds only one compact row, subject to geometry gate.

## 10. Resolved decisions (user, 2026-12-30)

- **Phase 0 target:** latest current llama.cpp release, not our older b13549. Auto-patching new versions is deferred; start with one pinned latest build / build script; stock updates remain unchanged.
- **Strength:** QDoubleSpinBox 0–1, step 0.05, default 0.85 when the checkbox is enabled.
- **Confirmation:** one modal per session; inline warning while checked.
- **Visibility/placement:** compact cluster in the existing Engine row immediately after engine_combo; shown only for llama.cpp + patched active binary; hidden for stock llama.cpp and all other engines (no disabled ghost control). Patched versions are marked in the version list.
- **Manual flags:** no validator for --decensor typed directly in params; only avoid appending a duplicate if the checkbox is also ON.
- **Presets:** schema unchanged; decensor is a runtime condition, never auto-saved/enabled. Preset → engine switching continues as before; same-engine preset keeps the explicit ON state.
- **License/distribution:** license accepted for our use (no OpenAI/Claude development; outside US); if EngineBay later ships patched binaries, preserve notices and decide distribution scope separately. Phase 0 remains a local/external build.
- **State/config:** decensor_on never persisted/restored; only decensor_strength preference saved. Checkbox OFF on every app start; forced OFF/hidden when switching to stock or another engine.

## 11. Implementation status (2026-12-30)

- Installed marked version: `llama.cpp/versions/b13815-cuda-13.1+fw/` with `freeweights.json` (base `b13815`, patch `upstream-llama-cpp.patch`, local 2-hunk port, commit hashes) + CUDA 13.1 runtime DLLs. The dev build lives in temp; only the new version folder was installed. Stock b13549/b13531 are untouched.
- `launcher.py`:
  - pure helpers: `clamp_decensor_strength`, `decensor_cli_args`, `params_has_decensor_flag`, `read_freeweights_manifest`, `binary_supports_decensor` (cached `--help` probe), `DECENSOR_DEFAULT_STRENGTH=0.85`, `DECENSOR_VRAM_ALLOWANCE_MB=32`;
  - `get_installed_versions` records the manifest; `_refresh_versions_list` marks `· freeweights ⚠`;
  - Engine-row cluster `Decensor` checkbox + `QDoubleSpinBox` 0–1 step 0.05 default 0.85 + `⚠ removes refusals; tools risk`; hidden unless llama.cpp active binary probes capable (no disabled ghost); checkbox starts OFF; one confirmation per session; `decensor_badge` `● ON 0.85` while a decensor launch is active; `_ui_state` persists only `decensor_strength`;
  - `_sync_decensor_controls()` is called from version refresh (covers init/engine change/Use/Browse/delete/download) and forces OFF+hide for stock/other engines;
  - `_update_preview` appends flags; `_start_server` validates capability, passes `extra_mb=32` into `_vram_guard` (base params/VRAM record unchanged), appends `--decensor --decensor-strength N` only if raw params did not already contain the flag, logs ON/OFF/manual, stores `_launch_decensor` only after spawn; cleared on stop/exit;
  - manual `--decensor` in raw `params` is NOT blocked (no duplicate append); presets schema untouched.
- Tests: new `scripts/test_decensor.py` (51 checks: helpers, manifest, cached probe, UI default-off/hidden/cancel/badge/geometry, mocked launch argv on/off, no `decensor_on` persisted) added to `test_no_live_writes.py`. Full no-live-writes run: **13 scripts ran, 0 live files changed**; system-Python `test_pure_helpers` + `test_release_tools` also pass.
- Real UI probe on installed builds: stock b13549 → `supported=False`, cluster hidden, combo full width 683 px; patched b13815+fw → visible, unchecked, combo 338 px, versions list shows `· freeweights ⚠`.
- Real launcher E2E (scratch config, offscreen, port 8099): launched installed `b13815-cuda-13.1+fw` with checkbox ON 0.85; `/health` online in 11.2 s; log/preview contained `--decensor --decensor-strength 0.85`; badge `● ON 0.85`; `READY` response; config has strength but no `decensor_on`; Stop clears badge, server gone. (The scratch E2E wrote a measured 14,920 MiB VRAM record keyed without decensor; it was removed again from live `vram_records.json` to avoid test pollution.)
- Still not done: Gemma4 heretic cross-model check, nearer-full 64K needle/second-model QA, packaging of the patched build for other users, commit/push (requires explicit user command).

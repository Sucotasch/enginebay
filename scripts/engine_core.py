"""Pure engine/launcher logic, extracted from launcher.py (2026-12-14 audit).

No Qt: params parsing, context/KV planning, the VRAM-record key, the server pool registry, the HF
cache scan, host binding policy and the warmup payload. launcher.py re-exports every name, so the
GUI and the tests keep the same API; the tests can also import this module directly without a Qt
application.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

# engine_diag lives next to this file; keep the import independent of the launcher's sys.path setup.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import engine_diag as diag  # noqa: E402

# The repository root (launcher_config.json, logs/, pool and vram records live there).
ROOT = Path(__file__).resolve().parents[1]


POOL_FILE = ROOT / "launcher_pool.json"


POOL_EVICT_MARGIN_MB = 1024     # F5: one GiB of slack over the new model's need


CTX_CHOICES = (65536, 98304, 131072, 196608, 262144)


CTX_FIT_MARGIN_MB = 600      # our measured VRAM-edge law: below this the same config swings


CTX_TIGHT_MARGIN_MB = 200    # below this the driver already spills


KV_BITS = {"f16": 16.0, "bf16": 16.0, "q8_0": 8.5, "q5_1": 6.0, "q5_0": 5.5,
           "q4_1": 5.0, "q4_0": 4.5, "iq4_nl": 4.5, "q2_k": 2.5, "seal2": 2.5, "seal": 2.5}


FIT_RESERVE_MB = 600        # the VRAM-edge law: under this the same config swings in speed


FIT_BUFFER_MB = 512         # compute/scratch slack on top of weights + KV


FIT_UB_BY_ARCH = {          # measured on this box; anything else keeps the engine default
    "qwen4exp": ("-b 2048", "-ub 1024"),
    "qwen35moe": ("-b 2048", "-ub 512"),
    "gemma4": ("-b 2048", "-ub 512"),
    "gemma4moe": ("-b 2048", "-ub 512"),
    "inkling2_loop": ("-b 1024", "-ub 256"),
    "qwen35": ("-b 1024", "-ub 256"),
}


PARAM_FIELDS = (
    # key,            spellings (first one is used when the flag is added), label
    ("ctx",           ("-c", "--ctx", "--ctx-size"),            "Context tokens"),
    ("ncmoe",         ("--n-cpu-moe",),                          "Expert layers on CPU"),
    ("ngl",           ("-ngl", "--n-gpu-layers"),                "GPU layers"),
    ("np",            ("-np", "--parallel"),                     "Parallel slots"),
    ("batch",         ("-b", "--batch-size"),                    "Batch -b"),
    ("ubatch",        ("-ub", "--ubatch-size"),                  "Micro-batch -ub"),
    ("threads",       ("-t", "--threads"),                       "Threads"),
    ("threads_batch", ("-tb", "--threads-batch"),                "Threads (batch)"),
    ("kv_k",          ("-ctk", "--cache-type-k"),                "KV type K"),
    ("kv_v",          ("-ctv", "--cache-type-v"),                "KV type V"),
    ("flash",         ("-fa", "--flash-attn"),                   "Flash attention"),
    ("reasoning",     ("--reasoning",),                          "Reasoning mode"),
    ("temperature",   ("--temp", "--temperature"),               "Temperature"),
    ("top_p",         ("--top-p",),                              "top_p"),
    ("top_k",         ("--top-k",),                              "top_k"),
    ("min_p",         ("--min-p",),                              "min_p"),
    ("presence",      ("--presence-penalty",),                   "Presence penalty"),
    ("repeat",        ("--repeat-penalty",),                     "Repeat penalty"),
)


PARAM_FLAG_TO_KEY = {sp: key for key, spellings, _ in PARAM_FIELDS for sp in spellings}


VRAM_RECORDS_FILE = ROOT / "vram_records.json"


_CTX_RE = re.compile(r"(?:^|\s)(?:-c|--ctx|--ctx-size)(?:[\s=]+)(\d+)")


_CTX_RE_SUB = re.compile(r"(^|\s)(?:-c|--ctx|--ctx-size)([\s=]+)(\d+)")


def is_loopback(host: str) -> bool:
    """127.0.0.0/8, ::1 and localhost - the only addresses our local setups ever use."""
    h = (host or "").strip().strip("[]").lower()
    if not h:
        return True        # the launcher falls back to HOST (loopback) for an empty field
    if h in ("localhost", "::1", "0:0:0:0:0:0:0:1"):
        return True
    return bool(re.match(r"^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$", h))


def api_key_suffix(params: str, host: str, api_key: str) -> str:
    """`--api-key K` only when the bind is exposed and the string does not already carry one.

    Loopback never gets a key (local agents are the whole point), and a second `--api-key` in the
    same command line would accumulate across launches.
    """
    key = (api_key or "").strip()
    if not key or is_loopback(host) or "--api-key" in (params or ""):
        return ""
    return f"--api-key {key}"


def host_policy_problem(host: str, api_key: str = "") -> str | None:
    """Why this host must not be used, or None when it is fine.

    Loopback is always fine (no key needed). A non-loopback bind without a key would expose the
    model to the network with no auth, which is the one case worth blocking.
    """
    if is_loopback(host):
        return None
    if str(api_key or "").strip():
        return None
    return (f"Host {host!r} is not loopback. Binding beyond 127.0.0.1 exposes the model to the "
            f"network, so an api_key is required: set \"api_key\" in launcher_config.json "
            f"(or keep the host at 127.0.0.1 - our local setups need no key at all).")


def _pid_alive(pid: int) -> bool:
    """Windows: process still running (OpenProcess + GetExitCodeProcess == STILL_ACTIVE)."""
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = wintypes.HANDLE
        h = k32.OpenProcess(0x1000, False, int(pid))     # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = wintypes.DWORD()
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            return bool(ok) and code.value == 259        # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    except Exception:  # noqa: BLE001
        return False


def _pid_name(pid: int) -> str:
    """Executable image name of a pid, or '' when it cannot be read."""
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = wintypes.HANDLE
        h = k32.OpenProcess(0x1000, False, int(pid))
        if not h:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(32768)
            size = wintypes.DWORD(len(buf))
            if not k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                return ""
            return str(buf.value).replace("/", "\\").split("\\")[-1].lower()
        finally:
            k32.CloseHandle(h)
    except Exception:  # noqa: BLE001
        return ""


def load_pool(path: Path | None = None) -> dict:
    """The registry, pruned of dead PIDs. Never raises."""
    path = path or POOL_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"servers": {}}
    if not isinstance(data, dict) or not isinstance(data.get("servers"), dict):
        return {"servers": {}}
    return prune_pool(data)


def prune_pool(pool: dict, alive=_pid_alive) -> dict:
    servers = {}
    for key, entry in (pool.get("servers") or {}).items():
        try:
            pid = int(entry.get("pid", key))
        except Exception:  # noqa: BLE001
            continue
        if alive(pid):
            servers[str(pid)] = dict(entry, pid=pid)
    return {"servers": servers}


def save_pool(pool: dict, path: Path | None = None) -> None:
    path = path or POOL_FILE
    try:
        path.write_text(json.dumps(pool, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception:  # noqa: BLE001 - a pool write must never break a launch
        pass


def pool_register(entry: dict, path: Path | None = None) -> dict:
    pool = load_pool(path)
    pool["servers"][str(entry["pid"])] = entry
    save_pool(pool, path)
    return pool


def pool_unregister(pid: int, path: Path | None = None) -> dict:
    pool = load_pool(path)
    pool["servers"].pop(str(pid), None)
    save_pool(pool, path)
    return pool


def plan_evictions(need_mb: int, free_mb: int, servers: list[dict],
                   margin_mb: int | None = None) -> list[dict]:
    """Oldest-first servers to stop so that `free + freed >= need + margin`.

    Returns [] when the current free VRAM already suffices, and the whole list when even stopping
    everything cannot reach the target (the caller then says so instead of stopping for nothing).
    """
    target = int(need_mb) + int(POOL_EVICT_MARGIN_MB if margin_mb is None else margin_mb)
    if free_mb >= target:
        return []
    ordered = sorted(servers, key=lambda s: str(s.get("started") or ""))
    chosen, total = [], int(free_mb)
    for s in ordered:
        chosen.append(s)
        total += int(s.get("need_mb") or 0)
        if total >= target:
            return chosen
    return chosen


def terminate_engine_pid(pid: int, allowed_names, name_lookup=_pid_name, kill=None) -> tuple[bool, str]:
    """Stop a PID only when its image is one of our engines. Returns (ok, detail)."""
    name = str(name_lookup(pid) or "").lower()
    allowed = {str(n).lower() for n in allowed_names}
    if not name:
        return False, "cannot read the process image"
    if name not in allowed:
        return False, f"refusing: {name} is not an engine binary"
    try:
        import os
        (kill or (lambda p: os.kill(p, 9)))(pid)
        return True, f"stopped {name} (pid {pid})"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {str(e)[:60]}"


def load_vram_records() -> dict:
    if VRAM_RECORDS_FILE.exists():
        try:
            return json.loads(VRAM_RECORDS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_vram_record(key: str, mb: int, meta: dict):
    recs = load_vram_records()
    recs[key] = {"mb": int(mb), "at": time.strftime("%Y-%m-%d %H:%M:%S"), **meta}
    try:
        VRAM_RECORDS_FILE.write_text(
            json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def vram_need_key(model: str, engine_id: str, params: str) -> str:
    """Stable key: engine|basename|ctx (ctx matters a lot for KV VRAM)."""
    return f"{engine_id}|{os.path.basename(model)}|c{_ctx_from_params(params)}"


def _ctx_from_params(params: str) -> str:
    """Context size from a params string, or '?' when absent.

    Every engine spelling counts: llama.cpp -c, seppia --ctx, and --ctx-size/= forms.
    Before 2026-12-14 --ctx was missing, so every seppia record collapsed into c? and the
    guard could hand a 256K measurement to a 64K launch.
    """
    m = _CTX_RE.search(params or "")
    return m.group(1) if m else "?"


def warmup_payload(text: str, max_tokens: int = 1) -> dict | None:
    """The request that parks an agent prefix in the engine's prompt cache.

    llama.cpp's `cache_prompt` reuses a matching prefix from `--cache-ram` (measured elsewhere:
    26.5 s cold -> 0.86 s repeat). Engines that do not know the field answer normally. Empty or
    whitespace-only text disables the warmup, so nothing is sent by accident.
    """
    text = (text or "").strip()
    if not text:
        return None
    return {
        "messages": [{"role": "system", "content": text},
                     {"role": "user", "content": "warmup"}],
        "max_tokens": max(1, int(max_tokens)),
        "temperature": 0.0,
        "cache_prompt": True,
        "stream": False,
    }


def post_warmup(url: str, payload: dict, timeout: float = 900.0) -> tuple[bool, str, float]:
    """POST the warmup request. Never raises: (ok, detail, seconds)."""
    t0 = time.time()
    try:
        req = urllib.request.Request(url + "/v1/chat/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read())
        usage = body.get("usage") or {}
        return True, f"prompt {usage.get('prompt_tokens')} tok", time.time() - t0
    except Exception as e:  # noqa: BLE001 - a warmup must never break a launch
        return False, f"{type(e).__name__}: {str(e)[:80]}", time.time() - t0


def ctx_flag(engine_id: str) -> str:
    """The context flag of that engine: seppia takes --ctx, the llama.cpp family takes -c."""
    return "--ctx" if engine_id == "seppia" else "-c"


def ctx_from_params(params: str) -> int | None:
    m = _CTX_RE.search(params or "")
    return int(m.group(1)) if m else None


def rewrite_ctx(params: str, ctx: int, engine_id: str) -> str:
    """Set the context in an argv string, keeping every other flag byte-identical."""
    flag = ctx_flag(engine_id)
    text = params or ""
    if _CTX_RE_SUB.search(text):
        return _CTX_RE_SUB.sub(lambda m: f"{m.group(1)}{flag}{m.group(2)}{ctx}", text, count=1)
    return (text.rstrip() + f" {flag} {ctx}").strip()


def kv_kind(params: str, engine_id: str) -> str:
    p = params or ""
    m = re.search(r"(?:-ctk|--cache-type-k)[\s=]+([a-z0-9_]+)", p)
    if m:
        return m.group(1)
    m = re.search(r"kv=([a-z0-9_]+)", p)
    if m:
        return m.group(1)
    return "f16"


def kv_mib_per_1k(meta: dict, kind: str) -> float | None:
    """Upper bound of KV growth per 1024 tokens from the GGUF shape.

    blocks is an upper bound on attention layers: hybrid models (qwen4exp: GDN layers plus a
    few attention layers) hold KV only for the attention subset, so real growth is smaller.
    """
    blocks, hkv = meta.get("blocks"), meta.get("heads_kv")
    kl, vl = meta.get("k_len"), meta.get("v_len")
    if not all(isinstance(v, int) and v > 0 for v in (blocks, hkv, kl, vl)):
        return None
    bits = KV_BITS.get(kind, 16.0)
    return blocks * hkv * (kl + vl) * (bits / 8.0) * 1024 / 2**20


def log_kv_mib_per_1k(text: str) -> float | None:
    """KV growth from an engine's own log line.

    seppia: `qwen4: kv-grow VMM 16384/262144 tokens mapped (120/850 MiB)` -> 850 MiB at 262144.
    llama.cpp: `llama_kv_cache: CUDA0 KV buffer size = 1234.56 MiB` needs the context, which the
    caller knows, so only seppia's self-contained form is parsed here.
    """
    m = re.search(r"kv-grow[^\n]*?/(\d+) tokens mapped \(\d+/(\d+) MiB\)", text or "")
    if not m:
        return None
    tokens, mapped = int(m.group(1)), int(m.group(2))
    if tokens <= 0 or mapped <= 0:
        return None
    return mapped * 1024 / tokens


def measured_points(records: dict, model: str, engine_id: str, params: str) -> dict[int, int]:
    """Contexts we have a real launch for, with their measured delta."""
    points: dict[int, int] = {}
    for ctx in CTX_CHOICES:
        rec = records.get(vram_need_key(model, engine_id, rewrite_ctx(params, ctx, engine_id)))
        if isinstance(rec, dict) and isinstance(rec.get("mb"), int):
            points[ctx] = int(rec["mb"])
    return points


def kv_slope(points: dict[int, int], meta: dict | None, params: str, engine_id: str,
             log_text: str = "") -> tuple[float | None, str]:
    """MiB per token, from the strongest available evidence, plus where it came from.

    Two or more measurements give the real slope; one measurement plus the engine's own KV log
    line works too; the GGUF shape is the last resort and an over-estimate for hybrid models.
    """
    if len(points) >= 2:
        xs = sorted(points)
        return (points[xs[-1]] - points[xs[0]]) / (xs[-1] - xs[0]), f"{len(points)} measured launches"
    per1k = log_kv_mib_per_1k(log_text)
    if per1k:
        return per1k / 1024, "the engine's log line"
    per1k = kv_mib_per_1k(meta or {}, kv_kind(params, engine_id))
    if per1k:
        return per1k / 1024, "the GGUF shape (upper bound)"
    return None, ""


def context_options(model: str, engine_id: str, params: str, total_mb: int,
                    records: dict | None = None, meta: dict | None = None,
                    log_text: str = "") -> list[dict]:
    """One row per candidate context: need, free after it, verdict, and where the number came from."""
    records = records if records is not None else load_vram_records()
    points = measured_points(records, model, engine_id, params)
    slope_mib_per_token, _src = kv_slope(points, meta, params, engine_id, log_text)

    rows: list[dict] = []
    for ctx in CTX_CHOICES:
        if ctx in points:
            need, source = points[ctx], "measured"
        elif points and slope_mib_per_token is not None:
            anchor = min(points, key=lambda c: abs(c - ctx))
            need = int(round(points[anchor] + slope_mib_per_token * (ctx - anchor)))
            need = max(need, 0)
            source = "estimate"
        else:
            need, source = None, "unknown"
        free = (total_mb - need) if (need is not None and total_mb) else None
        if free is None:
            verdict = "unknown"
        elif free >= CTX_FIT_MARGIN_MB:
            verdict = "fits"
        elif free >= CTX_TIGHT_MARGIN_MB:
            verdict = "tight"
        else:
            verdict = "spill"
        rows.append({"ctx": ctx, "need_mb": need, "free_mb": free,
                     "verdict": verdict, "source": source})
    return rows


def fit_plan(model: str, engine_id: str, params: str, ctx: int, total_mb: int,
             records: dict | None = None, meta: dict | None = None,
             layout: dict | None = None, log_text: str = "") -> dict:
    """A concrete llama.cpp-family plan plus the reasoning behind every number.

    Honest limits: seppia places experts itself, so for it the plan only reports context/KV and
    keeps its params untouched; an unknown tensor type or missing metadata makes the plan say so
    instead of inventing a layer count.
    """
    records = records if records is not None else load_vram_records()
    meta = meta if meta is not None else (diag.gguf_metadata(model) or {} if diag else {})
    layout = layout if layout is not None else (diag.gguf_layout(model) or {} if diag else {})
    plan: dict = {"engine": engine_id, "ctx": ctx, "notes": [], "params": params,
                  "ncmoe": None, "predicted_need_mb": None, "predicted_free_mb": None,
                  "measured_need_mb": None, "applies": engine_id != "seppia"}
    if not layout.get("ok"):
        plan["notes"].append("tensor layout unreadable - cannot size the expert split")
        return plan
    if not plan["applies"]:
        # seppia places experts itself and has no --n-cpu-moe; only the context is meaningful.
        plan["notes"].append("this engine places experts itself - only the context matters here")
        return plan

    # KV at the target context: a measured launch pins it; otherwise the shared slope policy.
    points = measured_points(records, model, engine_id, params)
    plan["measured_need_mb"] = points.get(ctx)
    kv_mib_per_token, slope_src = kv_slope(points, meta, params, engine_id, log_text)
    if slope_src:
        plan["notes"].append(f"KV slope from {slope_src}")
    cur_ncmoe_m = re.search(r"--n-cpu-moe[\s=]+(\d+)", params or "")
    cur_ncmoe = int(cur_ncmoe_m.group(1)) if cur_ncmoe_m else None

    # Non-expert weights that must stay resident; the PLE table is offloaded with -ot on qwen4exp.
    nonexpert = float(layout.get("nonexpert_mb") or 0)
    ple = float(layout.get("ple_mb") or meta.get("ple_mb") or 0)
    if ple and ("per_layer" in (params or "")) and ("CPU" in (params or "").upper()):
        nonexpert = max(0.0, nonexpert - ple)
        plan["notes"].append(f"non-expert excludes the {ple:.0f} MB PLE table (offloaded to CPU)")
    plan["nonexpert_mb"] = int(round(nonexpert))
    expert_layers = [v for v in (layout.get("expert_per_block_mb") or {}).values() if v > 0]
    if not expert_layers:
        plan["notes"].append("no expert tensors found - dense model, no --n-cpu-moe needed")
        plan["ncmoe"] = None
        return plan
    expert_layers.sort()
    per_layer = expert_layers[len(expert_layers) // 2]
    n_expert = len(expert_layers)
    plan["expert_layers"] = n_expert
    plan["per_layer_mb"] = int(round(per_layer))

    # KV: a measured launch at this context pins it exactly (back-out); otherwise the slope;
    # otherwise there is no honest way to size the split, so say so instead of assuming zero.
    kv_mb: int | None = None
    if plan.get("measured_need_mb") is not None and cur_ncmoe is not None:
        gpu_measured = max(0, n_expert - cur_ncmoe)
        kv_backed = plan["measured_need_mb"] - nonexpert - gpu_measured * per_layer - FIT_BUFFER_MB
        if kv_backed > 0:
            kv_mb = int(round(kv_backed))
            plan["notes"].append(
                f"KV backed out from the measured launch at this context "
                f"({plan['measured_need_mb']} MB with --n-cpu-moe {cur_ncmoe}): {kv_mb} MB")
    if kv_mb is None and kv_mib_per_token is not None:
        kv_mb = int(round(kv_mib_per_token * ctx))
    if kv_mb is None:
        plan["notes"].append("KV size unknown (no measurement, no engine log, no GGUF shape) - "
                             "refusing to size the expert split")
        plan["ncmoe"] = None
        plan["params"] = ""
        return plan
    plan["kv_mb"] = kv_mb

    budget = total_mb - FIT_RESERVE_MB - kv_mb - FIT_BUFFER_MB - nonexpert
    if budget <= 0:
        plan["notes"].append("no VRAM left for experts - run at a smaller context or use a smaller quant")
        plan["ncmoe"] = n_expert
        plan["params"] = ""
        return plan
    gpu_layers = min(n_expert, int(budget // per_layer))
    ncmoe = n_expert - gpu_layers
    plan["ncmoe"] = ncmoe
    need = nonexpert + gpu_layers * per_layer + kv_mb + FIT_BUFFER_MB
    plan["predicted_need_mb"] = int(round(need))
    plan["predicted_free_mb"] = int(round(total_mb - need))

    flag_ncmoe = f"--n-cpu-moe {ncmoe}"
    out = rewrite_ctx(params, ctx, engine_id)
    out = re.sub(r"--n-cpu-moe[\s=]+\d+", flag_ncmoe, out) if "--n-cpu-moe" in out \
        else (out.rstrip() + " " + flag_ncmoe)
    b_opt, ub_opt = FIT_UB_BY_ARCH.get(str(meta.get("arch") or ""), (None, None))
    if b_opt:
        out = re.sub(r"(^|\s)-b[\s=]+\d+", lambda m: f"{m.group(1)}{b_opt}", out)
        if "-b " not in out:
            out = out.rstrip() + " " + b_opt
        out = re.sub(r"(^|\s)-ub[\s=]+\d+", lambda m: f"{m.group(1)}{ub_opt}", out)
        if "-ub " not in out:
            out = out.rstrip() + " " + ub_opt
    plan["params"] = " ".join(out.split())
    plan["notes"].append(
        f"{n_expert} expert layers x {per_layer:.0f} MB, {gpu_layers} on the GPU -> "
        f"--n-cpu-moe {ncmoe}; KV {kv_mb} MB, non-expert {nonexpert:.0f} MB, buffer {FIT_BUFFER_MB} MB")
    if plan["predicted_free_mb"] is not None:
        plan["notes"].append(f"predicted free VRAM after load: {plan['predicted_free_mb']} MB "
                             f"(target >= {FIT_RESERVE_MB} MB)")
    if plan["measured_need_mb"] is not None:
        delta = plan["predicted_need_mb"] - plan["measured_need_mb"]
        plan["notes"].append(f"measured at this context: {plan['measured_need_mb']} MB - "
                             f"prediction differs by {delta:+d} MB")
        if cur_ncmoe is not None and cur_ncmoe != ncmoe:
            plan["notes"].append(
                f"current --n-cpu-moe {cur_ncmoe} was measured here; {ncmoe} uses more GPU "
                f"and is UNMEASURED - verify with one run before keeping it")
    return plan


def redact_argv(argv: list[str]) -> list[str]:
    """Hide api-key values before a command line reaches a log or the GUI."""
    out: list[str] = []
    hide = False
    for tok in argv:
        if hide:
            out.append("***")
            hide = False
            continue
        if tok == "--api-key":
            out.append(tok)
            hide = True
            continue
        if tok.startswith("--api-key="):
            out.append("--api-key=***")
            continue
        out.append(tok)
    return out


# Some engines implement an architecture but only one file layout of it. seppia's inkling2_loop
# loader requires the official attention-sink parameter; Unsloth-style conversions carry
# `attn_sink_proj.weight` instead and fail at load with "missing tensor blk.0.attn_sink.weight".
LAYOUT_REQUIREMENTS = {
    ("seppia", "inkling2_loop"): ("blk.0.attn_sink.weight",),
}


def engine_layout_problem(engine_id: str, arch: str, model: str,
                          layout: dict | None = None) -> str | None:
    """A readable refusal when the installed engine cannot load this file's layout.

    Returns None when the requirement is met or the layout cannot be read (then the engine is the
    authority). Never guesses: only names actually present in the GGUF tensor table are checked.
    """
    required = LAYOUT_REQUIREMENTS.get((engine_id, arch or ""))
    if not required:
        return None
    lay = layout
    if lay is None:
        if diag is None:
            return None
        lay = diag.gguf_layout(model) or {}
    names = set(lay.get("names") or [])
    if not lay.get("ok") or not names:
        return None
    if all(n in names for n in required):
        return None
    missing = next(n for n in required if n not in names)
    alt = next((n for n in sorted(names) if n.endswith("attn_sink_proj.weight")), None)
    hint = f" This file carries {alt} (an Unsloth-style layout)." if alt else ""
    return (f"{engine_id} cannot load this {arch} GGUF: missing tensor {missing}."
            f"{hint} Use llama.cpp for this file, or a GGUF with the official layout.")


def recent_log_text(max_chars: int = 200_000) -> str:
    """Tail of the newest engine log, for the KV-slope evidence in F3/F4. Never raises."""
    try:
        logs = sorted((ROOT / "logs").glob("*.log"),
                      key=lambda q: q.stat().st_mtime, reverse=True)
        if logs:
            return logs[0].read_text(encoding="utf-8", errors="replace")[-max_chars:]
    except Exception:  # noqa: BLE001
        pass
    return ""


def parse_params(params: str) -> dict:
    """Fields, the exact token index of each value, and everything we do not model.

    Accepts both `--flag value` and `--flag=value`; the flag token itself is never rewritten, so
    engine-specific spellings (`-c` vs `--ctx`) survive an edit.
    """
    tokens = _argv_tokens(params)
    fields: dict[str, str] = {}
    spans: dict[str, int] = {}
    flags: dict[str, int] = {}
    consumed: set[int] = set()
    for i, tok in enumerate(tokens):
        if i in consumed:
            continue
        flag, eq, val = tok.partition("=")
        key = PARAM_FLAG_TO_KEY.get(flag)
        if not key:
            continue
        flags[key] = i
        if eq:
            fields[key], spans[key] = val, i
            continue
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if nxt is not None and nxt.partition("=")[0] not in PARAM_FLAG_TO_KEY:
            fields[key], spans[key] = nxt, i + 1
            consumed.add(i + 1)
        else:
            fields[key], spans[key] = "", i
    unknown = [tok for i, tok in enumerate(tokens) if i not in consumed
               and tok.partition("=")[0] not in PARAM_FLAG_TO_KEY]
    return {"fields": fields, "spans": spans, "flags": flags, "tokens": tokens,
            "known_keys": [k for k, _, _ in PARAM_FIELDS if k in fields],
            "unknown": unknown}


def apply_fields(params: str, changes: dict) -> str:
    """Rewrite only the changed flags' values; every other token stays byte-identical.

    An absent field is appended with its first spelling; an empty value removes the flag (and its
    separate value token when there is one). With no changes the original string is returned as-is.
    """
    if not changes:
        return params
    parsed = parse_params(params)
    tokens = list(parsed["tokens"])
    spans, flags = dict(parsed["spans"]), dict(parsed["flags"])
    drop: set[int] = set()

    for key, value in changes.items():
        if key not in spans:
            continue
        if value in ("", None):
            drop.add(flags[key])
            if spans[key] != flags[key]:
                drop.add(spans[key])
        else:
            idx = spans[key]
            if "=" in tokens[idx]:
                tokens[idx] = tokens[idx].partition("=")[0] + "=" + str(value)
            else:
                tokens[idx] = str(value)

    kept = [tok for i, tok in enumerate(tokens) if i not in drop]
    additions: list[str] = []
    for key, value in changes.items():
        if value in ("", None) or key in spans:
            continue
        spellings = next(s for k, s, _ in PARAM_FIELDS if k == key)
        additions.extend([spellings[0], str(value)])
    return " ".join(kept + additions)


def _argv_tokens(text: str) -> list[str]:
    """Split on whitespace outside quotes; tokens keep their quotes verbatim.

    Backslash is NOT special: Windows paths (G:\\Ai\\...) must survive untouched.
    """
    tokens, buf, quote = [], [], None
    for ch in text or "":
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
        elif ch in ('"', "'"):
            quote = ch
            buf.append(ch)
        elif ch.isspace():
            if buf:
                tokens.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    return tokens


def _norm_path(p) -> str:
    """Case- and separator-normalised absolute form for path comparisons."""
    return os.path.normcase(os.path.abspath(str(p)))


def scan_library(root: Path) -> list[dict]:
    """Recursive *.gguf walk under root (case-insensitive). Never raises."""
    out: list[dict] = []
    try:
        for p in sorted(root.rglob("*.gguf")):
            try:
                st = p.stat()
            except OSError:
                continue
            out.append({"path": str(p), "size": st.st_size, "mtime": int(st.st_mtime)})
    except Exception:
        pass
    return out


def library_entries(root: Path | None, include_hf: bool = True,
                    hf_roots: list[Path] | None = None) -> list[dict]:
    """Model-root files plus (optionally) HF cache files, de-duplicated by normalised path."""
    entries = scan_library(root) if root else []
    for e in entries:
        e["source"] = "root"
    if not include_hf:
        return entries
    known = {_norm_path(e["path"]) for e in entries}
    for e in scan_hf_cache(hf_roots):
        if _norm_path(e["path"]) not in known:
            entries.append(e)
    return entries


def hf_cache_roots(env: dict | None = None) -> list[Path]:
    """Existing HF hub cache directories, in precedence order (deduplicated).

    Honours HF_HUB_CACHE and HF_HOME, then the default `~/.cache/huggingface/hub`. Only real
    directories are returned, so a scan never invents a path. The list is **additive on purpose**:
    this is read-only discovery of model files, so a default cache stays visible even when HF_HOME
    points elsewhere - unlike HF's own download location, which is exclusive.
    """
    env = env if env is not None else os.environ

    def norm(x) -> str:
        return os.path.normcase(os.path.abspath(str(x)))

    cands: list[Path] = []
    if env.get("HF_HUB_CACHE"):
        cands.append(Path(env["HF_HUB_CACHE"]))
    if env.get("HF_HOME"):
        cands.append(Path(env["HF_HOME"]) / "hub")
    cands.append(Path.home() / ".cache" / "huggingface" / "hub")
    out, seen = [], set()
    for c in cands:
        key = norm(c)
        if key in seen:
            continue
        seen.add(key)
        try:
            if c.is_dir():
                out.append(c)
        except OSError:
            continue
    return out


def scan_hf_cache(roots: list[Path] | None = None, max_files: int = 1000) -> list[dict]:
    """GGUF files inside HF hub snapshots, tagged with their repo.

    `blobs/` is deliberately not walked: those are content-addressed copies without names, and the
    snapshot entries are the real files. Never raises.
    """
    out: list[dict] = []
    for root in (roots if roots is not None else hf_cache_roots()):
        try:
            repo_dirs = sorted(Path(root).glob("models--*"))
        except Exception:  # noqa: BLE001
            continue
        for repo_dir in repo_dirs:
            repo = repo_dir.name[len("models--"):].replace("--", "/")
            snapshots = repo_dir / "snapshots"
            if not snapshots.is_dir():
                continue
            try:
                files = sorted(snapshots.rglob("*.gguf"))
            except Exception:  # noqa: BLE001
                continue
            for f in files:
                try:
                    st = f.stat()
                except OSError:
                    continue
                out.append({"path": str(f), "size": st.st_size, "mtime": int(st.st_mtime),
                            "repo": repo, "source": "hf"})
                if len(out) >= max_files:
                    return out
    return out


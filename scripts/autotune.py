"""F7: TPE-lite autotuner for the launch knobs, with a quality gate before a winner is accepted.

Why TPE-lite and not a library: the search space is a handful of discrete flags on one machine, the
budget is a few server launches, and our protocol already prescribes the statistics - >= 3 samples
per config, median, control interleaved. A Parzen/TPE sampler over the discrete grid is ~60 lines
and dependency-free.

Why not PPL: no engine here exposes logits/PPL over the OpenAI API, and building one would mean a
second inference path. The gate is therefore QA + determinism at temperature 0 (the same spirit as
`qa_modified_model.py`), and that full script stays the gate for adopting a preset. The autotuner
only ranks speed and refuses a winner that fails the quick gate.

Usage:
  python scripts/autotune.py --model G:/.../model.gguf --engine llama.cpp \
      --base-params "-c 131072 --n-cpu-moe 22 -b 2048 -ub 1024 -ctk q4_0 -ctv q4_0" \
      --space '{"ncmoe": [18,20,22,24], "ubatch": [512,1024]}' --trials 8 --samples 3
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import launcher  # noqa: E402

# autotune field -> PARAM_FIELDS key
FIELD_MAP = {"ncmoe": "ncmoe", "ubatch": "ubatch", "batch": "batch", "ctx": "ctx",
             "ngl": "ngl", "threads": "threads", "kv_k": "kv_k", "kv_v": "kv_v"}

PROMPT = "Write a Python function that merges two sorted lists efficiently, with tests."
GATE_TASKS = (
    ("17*23", "Answer with the number only: 17*23 =", "391"),
    ("sum of squares", "Answer with the number only: the sum of squares of 1..10 =", "385"),
    ("instruction", "Reply with exactly one word: READY", "READY"),
)


# ── pure parts ────────────────────────────────────────────────────────────────────────
def parse_space(spec: str) -> dict[str, list[str]]:
    data = json.loads(spec or "{}")
    if not isinstance(data, dict) or not data:
        raise ValueError("space must be a non-empty JSON object of field -> list of values")
    out: dict[str, list[str]] = {}
    for key, values in data.items():
        if key not in FIELD_MAP:
            raise ValueError(f"unknown search field {key!r}; known: {sorted(FIELD_MAP)}")
        if not isinstance(values, list) or not values:
            raise ValueError(f"{key}: need a non-empty list of values")
        out[key] = [str(v) for v in values]
    return out


def grid(space: dict[str, list[str]]) -> list[dict]:
    keys = list(space)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(space[k] for k in keys))]


def param_changes(cfg: dict) -> dict:
    return {FIELD_MAP[k]: v for k, v in cfg.items()}


def apply_cfg(base_params: str, cfg: dict) -> str:
    return launcher.apply_fields(base_params, param_changes(cfg))


def looping(text: str, n: int = 8) -> bool:
    words = re.findall(r"\w+", (text or "").lower())
    if len(words) < n * 2:
        return False
    shingles = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    return len(shingles) - len(set(shingles)) >= 3


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0


def record_result(evaluated: list[tuple[dict, float]], cfg: dict, res: dict) -> None:
    """Consume the trial even when it failed.

    A failing config (server would not start, empty output) used to be left out of evaluated, so
    the sampler proposed it again and burned the remaining budget. Recording it with score -1 keeps
    it out of the good set and out of future proposals.
    """
    evaluated.append((dict(cfg), float(res.get("median") or 0.0) if res.get("ok") else -1.0))


def _distance(a: dict, b: dict) -> float:
    keys = set(a) | set(b)
    if not keys:
        return 0.0
    return sum(1.0 for k in keys if str(a.get(k)) != str(b.get(k))) / len(keys)


class TpeLite:
    """Parzen/TPE lite over a discrete grid: explore first, then sample near good configs."""

    def __init__(self, candidates: list[dict], startup: int = 3,
                 good_ratio: float = 0.25, scale: float = 0.5):
        self.candidates = [dict(c) for c in candidates]
        self.startup = max(1, int(startup))
        self.good_ratio = good_ratio
        self.scale = scale

    def suggest(self, evaluated: list[tuple[dict, float]]) -> dict | None:
        done = [tuple(sorted((k, str(v)) for k, v in c.items())) for c, _ in evaluated]
        left = [c for c in self.candidates
                if tuple(sorted((k, str(v)) for k, v in c.items())) not in done]
        if not left:
            return None
        if len(evaluated) < self.startup:
            # deterministic spread: first, last, middle, ... so the space is seen before modelling
            order = [0, len(left) - 1] + list(range(1, len(left) - 1))
            return left[order[min(len(evaluated), len(order) - 1)]]
        ranked = sorted(evaluated, key=lambda kv: kv[1], reverse=True)
        n_good = max(1, int(math.ceil(len(ranked) * self.good_ratio)))
        good = [c for c, _ in ranked[:n_good]]
        bad = [c for c, _ in ranked[n_good:]] or [c for c, _ in ranked[-1:]]
        best, best_score = None, -1e9
        for cand in left:
            lg = sum(math.exp(-_distance(cand, g) / self.scale) for g in good) / len(good)
            lb = sum(math.exp(-_distance(cand, b) / self.scale) for b in bad) / len(bad)
            score = lg / (lb + 1e-9)
            if score > best_score:
                best, best_score = cand, score
        return best


# ── live parts ───────────────────────────────────────────────────────────────────────
def _post(url: str, payload: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _wait_health(url: str, proc, timeout: float) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1.5)
    return False


def _free_mb() -> int:
    try:
        import engine_diag as diag
        return int((diag.vram_snapshot() or {}).get("free_mb") or 0)
    except Exception:  # noqa: BLE001
        return 0


def run_trial(model: str, engine_id: str, binary: str, params: str, port: str,
              samples: int, max_tokens: int, load_timeout: float = 300) -> dict:
    if engine_id == "seppia":
        argv = launcher.seppia_argv(binary, model, params, "127.0.0.1", port)
    else:
        argv = launcher.default_engine_argv(binary, model, params, "127.0.0.1", port)
    base = f"http://127.0.0.1:{port}"
    baseline = _free_mb()
    proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
                            | subprocess.CREATE_NO_WINDOW)
    out = {"ok": False, "ts": [], "error": ""}
    try:
        if not _wait_health(base, proc, load_timeout):
            out["error"] = "server did not become healthy"
            return out
        # Free VRAM with the model loaded: the number that decides whether a config is at the edge.
        out["free_mb_after_load"] = _free_mb()
        _post(base, {"messages": [{"role": "user", "content": "warmup"}], "max_tokens": 4,
                     "temperature": 0.0})
        texts = []
        for _ in range(max(1, samples)):
            payload = {"messages": [{"role": "user", "content": PROMPT}],
                       "max_tokens": max_tokens, "temperature": 0.0}
            t0 = time.time()
            res = _post(base, payload)
            dt = max(time.time() - t0, 1e-6)
            usage = res.get("usage") or {}
            n = int(usage.get("completion_tokens") or 0)
            text = ((res.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            texts.append(text)
            if n > 0:
                out["ts"].append(n / dt)
        # A thinking model can spend the whole max_tokens on reasoning and return empty content
        # (measured: 32 tokens -> empty). That is not a failed trial; the speed is in usage.
        out["empty_content"] = sum(1 for t in texts if not (t or "").strip())
        out["looped"] = any(looping(t) for t in texts)
        out["ok"] = bool(out["ts"]) and not out["looped"]
        out["median"] = median(out["ts"])
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                proc.kill()
        # WDDM releases VRAM late; never start the next trial inside that window.
        end = time.time() + 60
        while time.time() < end and _free_mb() < max(baseline - 512, 1024):
            time.sleep(1.0)
    return out


def quality_gate(model: str, engine_id: str, binary: str, params: str, port: str) -> dict:
    """QA + determinism at temperature 0. The full `qa_modified_model.py` stays the adoption gate."""
    if engine_id == "seppia":
        argv = launcher.seppia_argv(binary, model, params, "127.0.0.1", port)
    else:
        argv = launcher.default_engine_argv(binary, model, params, "127.0.0.1", port)
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
                            | subprocess.CREATE_NO_WINDOW)
    results = {"pass": False, "checked": 0, "failed": [], "deterministic": None}
    try:
        if not _wait_health(base, proc, 300):
            results["failed"].append("server did not become healthy")
            return results
        answers = []
        for name, question, want in GATE_TASKS:
            res = _post(base, {"messages": [{"role": "user", "content": question}],
                               "max_tokens": 64, "temperature": 0.0})
            text = ((res.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            answers.append(text)
            results["checked"] += 1
            if want not in text:
                results["failed"].append(f"{name}: expected {want!r}, got {text.strip()[:60]!r}")
        first = _post(base, {"messages": [{"role": "user", "content": GATE_TASKS[0][1]}],
                             "max_tokens": 64, "temperature": 0.0})
        again = ((first.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        results["deterministic"] = again == answers[0]
        results["pass"] = not results["failed"] and results["deterministic"] is True
    except Exception as e:  # noqa: BLE001
        results["failed"].append(f"{type(e).__name__}: {str(e)[:100]}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                proc.kill()
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="TPE-lite autotuner for launch knobs")
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", default="llama.cpp")
    ap.add_argument("--base-params", required=True)
    ap.add_argument("--space", required=True,
                    help='JSON, e.g. {"ncmoe": [18,20,22], "ubatch": [512,1024]}')
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--port", default="8130")
    ap.add_argument("--gate", action="store_true", default=True)
    ap.add_argument("--no-gate", dest="gate", action="store_false")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    space = parse_space(a.space)
    candidates = grid(space)
    eng = launcher.ENGINES[a.engine]
    versions = launcher.get_installed_versions(eng["versions_dir"], None,
                                               eng.get("exe_name", "llama-server.exe"))
    if not versions or not versions[0].get("path"):
        print(f"no installed build for engine {a.engine}")
        return 2
    binary = versions[0]["path"]

    tpe = TpeLite(candidates, startup=min(3, len(candidates)))
    evaluated: list[tuple[dict, float]] = []
    log_path = Path(a.out) if a.out else REPO / f"autotune_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    print(f"engine={a.engine} binary={Path(binary).name} candidates={len(candidates)} "
          f"trials={a.trials} samples={a.samples}")

    for trial in range(a.trials):
        cfg = tpe.suggest(evaluated)
        if cfg is None:
            print("grid exhausted")
            break
        params = apply_cfg(a.base_params, cfg)
        res = run_trial(a.model, a.engine, binary, params, a.port, a.samples, a.max_tokens)
        row = {"trial": trial + 1, "cfg": cfg, "params": params,
               "ok": res.get("ok"), "median_ts": round(res.get("median", 0.0), 2),
               "samples": [round(t, 2) for t in res.get("ts", [])],
               "looped": res.get("looped"), "error": res.get("error", ""),
               "free_mb_after_load": res.get("free_mb_after_load")}
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  trial {trial + 1}: {cfg} -> "
              + (f"{row['median_ts']} t/s" if res.get("ok") else f"FAILED ({row['error']})"))
        record_result(evaluated, cfg, res)

    if not evaluated:
        print("no successful trial")
        return 1
    best_cfg, best_ts = max(evaluated, key=lambda kv: kv[1])
    best_params = apply_cfg(a.base_params, best_cfg)
    print(f"\nbest: {best_cfg} -> {best_ts:.2f} t/s")
    print("params:", best_params)

    if a.gate:
        gate = quality_gate(a.model, a.engine, binary, best_params, a.port)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"gate": gate, "cfg": best_cfg}, ensure_ascii=False) + "\n")
        print("quality gate:", "PASS" if gate["pass"] else "FAIL", gate)
        if not gate["pass"]:
            print("winner rejected by the gate - do not adopt these params")
            return 1

    print(f"log: {log_path}")
    print("note: full adoption still needs scripts/qa_modified_model.py and the long-context needle")
    return 0


if __name__ == "__main__":
    sys.exit(main())

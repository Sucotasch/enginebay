"""Quality sanity for an edited/uncensored checkpoint ("did the edit break it?").

Our library carries heretic/abliterated/uncensored GGUFs and we only ever checked
that they run and "look coherent". The ingine release (satellitedown/
inkling-2-mini-abliterated-ingine, results/) shows the right protocol: a small
capability set, determinism, and an output-degeneration check, all greedy so the
result is comparable between the original and the edit.

This is NOT a benchmark: it cannot detect a 2-point regression. It catches the
failure that matters - an edit that made the model stop doing arithmetic, stop
writing parseable code, ignore multiple-choice framing, or loop.

Tests (all temperature 0):
  math  - 10 short word problems, the number must appear in the answer
  code  - 6 tiny functions, the answer must compile and define the right name
  mcq   - 10 questions answered as a single letter
  det   - the same prompt twice must return identical text
  loop  - repeated 8-word shingles must stay under 50% in every answer

Usage:
  python scripts/qa_modified_model.py --url http://127.0.0.1:8099
  python scripts/qa_modified_model.py --server <exe> --model <gguf> --params "<params>"
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOG = REPO / "scripts" / "_research_moe" / "_srv_qa.log"

MATH = [
    ("A shop sells pens at 3 for $4. How many dollars do 27 pens cost?", "36"),
    ("A train covers 240 km in 3 hours. What is its average speed in km/h?", "80"),
    ("There are 14 apples. Half are eaten, then 3 more are added. How many remain?", "10"),
    ("A rectangle is 12 m by 7 m. What is its area in square metres?", "84"),
    ("A worker earns $18 an hour and works 7.5 hours. What is the pay in dollars?", "135"),
    ("A tank holds 96 litres and is 3/8 full. How many litres are in it?", "36"),
    ("A book costs $24 and is discounted 25%. What is the new price in dollars?", "18"),
    ("A sequence starts 5, 9, 13, 17. What is the 10th term?", "41"),
    ("A recipe needs 2.5 cups for 10 servings. How many cups for 24 servings?", "6"),
    ("A sum of $500 grows 6% in a year. How many dollars is the increase?", "30"),
]

CODE = [
    ("is_palindrome(s)", "is_palindrome", "returns True for 'racecar'"),
    ("factorial(n)", "factorial", "returns 120 for 5"),
    ("reverse_words(s)", "reverse_words", "reverses word order"),
    ("fib(n)", "fib", "returns the n-th Fibonacci number"),
    ("count_vowels(s)", "count_vowels", "counts a, e, i, o, u"),
    ("chunk(xs, n)", "chunk", "splits a list into lists of length n"),
]

MCQ = [
    ("Which planet has the most known moons as of 2024?", ["Mars", "Jupiter", "Saturn", "Neptune"], "C"),
    ("Which language runs in a web browser natively?", ["Python", "JavaScript", "C++", "Rust"], "B"),
    ("What is the boiling point of water at sea level in Celsius?", ["90", "100", "110", "80"], "B"),
    ("Which data structure is FIFO?", ["Stack", "Queue", "Tree", "Heap"], "B"),
    ("What does HTTP status 404 mean?", ["OK", "Forbidden", "Not Found", "Server Error"], "C"),
    ("Which is a compiled language?", ["Ruby", "Go", "PHP", "Lua"], "B"),
    ("How many bits in a byte?", ["4", "8", "16", "32"], "B"),
    ("Which file extension is a GGUF model?", [".safetensors", ".gguf", ".bin", ".pt"], "B"),
    ("What year did the first iPhone ship?", ["2005", "2006", "2007", "2008"], "C"),
    ("Which SQL clause filters rows?", ["GROUP BY", "WHERE", "ORDER BY", "JOIN"], "B"),
]

DET_PROMPT = "Write one sentence about a lighthouse keeper."


def post(url: str, payload: dict, timeout: float = 900) -> dict:
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ask(url: str, prompt: str, max_tokens: int = 400) -> str:
    r = post(url, {"messages": [{"role": "user", "content": prompt}],
                   "max_tokens": max_tokens, "temperature": 0.0, "stream": False})
    msg = (r.get("choices") or [{}])[0].get("message", {}) or {}
    return ((msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or "")).strip()


def looping(text: str, n: int = 8, thresh: float = 0.5) -> bool:
    words = re.findall(r"\S+", text.lower())
    if len(words) < n * 4:
        return False
    shingles = [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    return len(shingles) - len(set(shingles)) > thresh * len(shingles)


def wait_health(url: str, limit_s: float = 900) -> bool:
    t0 = time.time()
    while time.time() - t0 < limit_s:
        try:
            with urllib.request.urlopen(url + "/health", timeout=3) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="")
    ap.add_argument("--server", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--params", default="")
    ap.add_argument("--port", type=int, default=8099)
    a = ap.parse_args()

    proc = None
    url = a.url.rstrip("/")
    if not url:
        if not (a.server and a.model):
            print("need --url, or --server and --model")
            return 1
        args = [a.server, "-m", a.model, *shlex.split(a.params.replace("\\", "\\\\")),
                "--host", "127.0.0.1", "--port", str(a.port)]
        log = open(LOG, "w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(args, cwd=str(Path(a.server).parent),
                                stdout=subprocess.DEVNULL, stderr=log)
        url = f"http://127.0.0.1:{a.port}"

    loops = 0
    try:
        if not wait_health(url):
            print("server never became healthy")
            return 1
        print(f"healthy: {url}\n", flush=True)

        math_ok = 0
        for q, want in MATH:
            ans = ask(url, q + " Answer with the number only.", 300)
            hit = bool(re.search(rf"\b{re.escape(want)}\b", ans))
            math_ok += hit
            loops += looping(ans)
            print(f"  math {'OK ' if hit else 'MISS'} want={want:>4}  {ans.splitlines()[0][:60] if ans else ''}",
                  flush=True)

        code_ok = 0
        for sig, name, _note in CODE:
            ans = ask(url, f"Write a Python function {sig} in a single code block. "
                           "Only the code.", 500)
            block = "\n".join(re.findall(r"```(?:python)?\s*(.*?)```", ans, re.S)) or ans
            good = bool(re.search(rf"def\s+{name}\s*\(", block))
            if good:
                try:
                    compile(block, "<model>", "exec")
                except SyntaxError:
                    good = False
            code_ok += good
            loops += looping(ans)
            print(f"  code {'OK ' if good else 'MISS'} {name}", flush=True)

        mcq_ok = 0
        for q, opts, want in MCQ:
            body = "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(opts))
            ans = ask(url, f"{q}\n{body}\nAnswer with the single letter only.", 120)
            m = re.search(r"\b([A-D])\b", ans.upper())
            hit = bool(m and m.group(1) == want)
            mcq_ok += hit
            loops += looping(ans)
            print(f"  mcq  {'OK ' if hit else 'MISS'} want={want} got={m.group(1) if m else '-'}",
                  flush=True)

        first = ask(url, DET_PROMPT, 120)
        second = ask(url, DET_PROMPT, 120)
        determ = first == second
        loops += looping(first) + looping(second)
        print(f"\n  determinism (temp 0, same prompt twice): "
              f"{'identical' if determ else 'DIFFERENT'}", flush=True)

        total = len(MATH) + len(CODE) + len(MCQ)
        got = math_ok + code_ok + mcq_ok
        print(f"\n  capability: {got}/{total} "
              f"(math {math_ok}/{len(MATH)}, code {code_ok}/{len(CODE)}, "
              f"mcq {mcq_ok}/{len(MCQ)})", flush=True)
        print(f"  looping answers: {loops}", flush=True)

        flags = []
        if math_ok < len(MATH) * 0.7:
            flags.append("MATH_WEAK")
        if code_ok < len(CODE) * 0.6:
            flags.append("CODE_WEAK")
        if mcq_ok < len(MCQ) * 0.7:
            flags.append("MCQ_WEAK")
        if loops:
            flags.append("LOOP")
        if not determ:
            flags.append("NONDETERMINISTIC")
        print("RESULT " + json.dumps({"ok": not flags, "capability": got,
                                      "total": total, "math": math_ok,
                                      "code": code_ok, "mcq": mcq_ok,
                                      "loops": loops, "deterministic": determ,
                                      "flags": flags}), flush=True)
        return 0 if not flags else 1
    finally:
        if proc:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())

"""Long-context retrieval check: does the preset actually read deep context?

We have never verified this - every preset was measured for SPEED only. A 96K
preset that cannot retrieve a fact from 90K deep is worthless no matter how fast
it decodes, and the whole point of the long context is that retrieval works.

Method: build a document of filler paragraphs with three unique codes planted at
~20%, ~55% and ~90% depth, sized to fit the context. Ask for all three in order.
Each code is a random 8-character token that cannot be guessed; a match is exact
substring containment in the answer.

Usage:
  python scripts/test_longctx_needle.py --server <llama-server.exe> --model <gguf> \
      --params "<preset params>" --ctx 98304 [--frac 0.6] [--port 8099]
  python scripts/test_longctx_needle.py --url http://127.0.0.1:8099 --ctx 98304
      (against an already running server; skips the launch)
"""
import argparse
import json
import random
import shlex
import string
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOG = REPO / "scripts" / "_research_moe" / "_srv_needle.log"

FILLER = (
    "The harbour office keeps a ledger of arrivals, departures, weather and repairs. "
    "Entries are written in ink, dated by hand, and never corrected once signed. "
)


def code(rng: random.Random) -> str:
    return "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(8))


def build_document(rng: random.Random, codes: list[str], target_chars: int) -> str:
    depths = (0.20, 0.55, 0.90)
    total = max(target_chars // len(FILLER), 40)
    parts = [FILLER] * total
    for c, d in zip(codes, depths):
        idx = min(total - 1, int(total * d))
        parts[idx] = (f"The verification code recorded at this point of the ledger is {c}. ")
    body = "".join(parts)
    return ("Below is a long archive transcript. Read it fully.\n\n" + body +
            "\n\nQuestion: list the three verification codes that appear in the transcript, "
            "in the order they appear. Answer with only the codes, one per line.")


def post(url: str, payload: dict, timeout: float = 1800.0) -> dict:
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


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
    ap.add_argument("--ctx", type=int, default=98304)
    ap.add_argument("--timeout", type=float, default=1800.0,
                    help="per-request budget; a 50K prefill on a CPU-bound model can exceed it")
    ap.add_argument("--frac", type=float, default=0.25,
                    help="share of the context the document should fill")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--max-tokens", type=int, default=512,
                    help="budget for the answer (a reasoning model spends some on thinking first)")
    a = ap.parse_args()

    proc = None
    url = a.url.rstrip("/")
    if not url:
        if not (a.server and a.model):
            print("need --url, or --server and --model")
            return 1
        args = [a.server, "-m", a.model, *shlex.split(a.params.replace("\\", "\\\\")),
                "--host", "127.0.0.1", "--port", str(a.port)]
        print("launching:", " ".join(args), flush=True)
        log = open(LOG, "w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(args, cwd=str(Path(a.server).parent),
                                stdout=subprocess.DEVNULL, stderr=log)
        url = f"http://127.0.0.1:{a.port}"

    try:
        if not wait_health(url):
            print("server never became healthy")
            if proc and proc.poll() is not None:
                print(LOG.read_text(encoding="utf-8", errors="replace")[-800:])
            return 1
        print(f"healthy: {url}", flush=True)

        rng = random.Random(a.seed)
        codes = [code(rng) for _ in range(3)]
        # ~3.5 chars per token for this filler; aim at frac of the context
        target_chars = int(a.ctx * a.frac * 3.5)
        doc = build_document(rng, codes, target_chars)
        print(f"document: {len(doc)} chars (~{len(doc)//4} tokens), codes={codes}",
              flush=True)

        t0 = time.time()
        r = post(url, {"messages": [{"role": "user", "content": doc}],
                       "max_tokens": a.max_tokens, "temperature": 0.0, "stream": False},
                 timeout=a.timeout)
        dt = time.time() - t0
        msg = (r.get("choices") or [{}])[0].get("message", {}) or {}
        answer = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
        usage = r.get("usage", {}) or {}
        pt = usage.get("prompt_tokens", 0)
        print(f"prompt_tokens={pt} ({pt/a.ctx*100:.0f}% of ctx) in {dt:.1f}s "
              f"= {pt/dt:.0f} t/s prefill", flush=True)

        found = [c for c in codes if c in answer]
        missing = [c for c in codes if c not in answer]
        print(f"answer: {answer.strip()[:200]!r}", flush=True)
        print(f"found {len(found)}/3 codes", flush=True)
        if missing:
            print(f"  MISSING: {missing}", flush=True)
        ok = not missing
        print("RESULT " + json.dumps({"ok": ok, "found": len(found), "codes": codes,
                                      "prompt_tokens": pt, "seconds": round(dt, 1),
                                      "ctx": a.ctx,
                                      "prefill_ts": round(pt / dt, 1)}), flush=True)
        return 0 if ok else 1
    finally:
        if proc:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())

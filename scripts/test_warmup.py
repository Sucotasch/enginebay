"""F1 test: the warmup payload builder and the HTTP post, against a stub server.

No GPU, no engine. The stub answers like an OpenAI server and records what it received, so the
test proves the request shape (system prefix, cache_prompt, tiny max_tokens) and that a failing
server is reported, never raised.

Run: python scripts/test_warmup.py
"""
from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import launcher  # noqa: E402

fails: list[str] = []
seen: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        seen.append({"path": self.path, "body": body})
        if body.get("messages") and body["messages"][0].get("content") == "boom":
            self.send_response(500)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")
            return
        payload = json.dumps({"usage": {"prompt_tokens": 1234, "completion_tokens": 1}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def check(name: str, ok: bool, detail="") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""))
    if not ok:
        fails.append(name)


def main() -> int:
    # ---- payload builder ---------------------------------------------------------
    check("empty text disables the warmup", launcher.warmup_payload("") is None)
    check("whitespace-only text disables it", launcher.warmup_payload("   \n\t ") is None)

    p = launcher.warmup_payload("You are a coding agent. Tools: read, write.", max_tokens=1)
    check("payload built for real text", p is not None)
    if p:
        check("prefix goes in as the system message",
              p["messages"][0] == {"role": "system",
                                   "content": "You are a coding agent. Tools: read, write."})
        check("cache_prompt is set (llama.cpp extension)", p.get("cache_prompt") is True)
        check("generation is one token", p.get("max_tokens") == 1)
        check("temperature 0", p.get("temperature") == 0.0)
        check("stream off", p.get("stream") is False)
        check("no model path in the payload", ".gguf" not in json.dumps(p))

    check("max_tokens floor is 1", (launcher.warmup_payload("x", max_tokens=0) or {}).get("max_tokens") == 1)

    # ---- HTTP post against a stub -----------------------------------------------
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        ok, detail, secs = launcher.post_warmup(base, p or {})
        check("post_warmup succeeds", ok is True, detail)
        check("detail reports the prompt tokens", "1234" in detail, detail)
        check("timing is reported", secs >= 0)
        check("server received /v1/chat/completions",
              bool(seen) and seen[-1]["path"] == "/v1/chat/completions",
              seen[-1]["path"] if seen else "nothing")

        bad = launcher.warmup_payload("boom")
        ok2, detail2, _ = launcher.post_warmup(base, bad or {})
        check("a 500 is reported, not raised", ok2 is False and "500" in detail2, detail2)

        ok3, detail3, _ = launcher.post_warmup("http://127.0.0.1:1", p or {}, timeout=2)
        check("an unreachable server is reported, not raised", ok3 is False, detail3)
    finally:
        srv.shutdown()

    print("\n" + ("ALL OK" if not fails else f"FAILURES ({len(fails)}): {fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

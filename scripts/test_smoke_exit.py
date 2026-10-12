"""N-07 / F-19: smoke_test.py must fail loudly, and never hang.

Drives the real `scripts/smoke_test.py` against a stub OpenAI-compatible server
(no GPU, no llama-server, no network) in two modes:

  broken stream — tests 1 and 2 pass, the streaming test fails => the script must
                  print "FAILED" and exit 1. Before N-07 it printed
                  "All smoke tests passed!" and exited 0, so a broken streaming
                  path was invisible in the gate.
  healthy       — all three pass => exit 0. This is the control that shows the
                  test is not just asserting "everything fails".

The stub answers /v1/models and /v1/chat/completions (JSON + SSE), so it also
exercises the bounded client (timeout=30, no retries) and the `with stream:` form
from F-19: the request completes, where a stalled/uncapped client would hang.
"""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SMOKE = REPO / "scripts" / "smoke_test.py"

MODE = "healthy"          # flipped by the runner between the two phases


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):        # keep the test output clean
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            body = json.dumps({"object": "list", "data": [
                {"id": "stub-model", "object": "model"}]}).encode()
            self._send(200, body, "application/json")
        else:
            self._send(404, b"{}", "application/json")

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(length) or b"{}")
        if req.get("stream"):
            if MODE == "broken":
                # A server that dies mid-stream: the client raises instead of
                # silently returning a short answer.
                self._send(500, b'{"error":{"message":"stub stream failure"}}',
                           "application/json")
                return
            chunks = [{"id": "c", "object": "chat.completion.chunk", "created": 0,
                       "model": "stub-model",
                       "choices": [{"index": 0, "delta": {"content": t},
                                    "finish_reason": None}]}
                      for t in ("1\n", "2\n", "3\n")]
            payload = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n"
                               for c in chunks) + b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        body = json.dumps({
            "id": "c", "object": "chat.completion", "created": 0, "model": "stub-model",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "4"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }).encode()
        self._send(200, body, "application/json")


def run_smoke(base_url: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, OPENAI_BASE_URL=base_url, MODEL_NAME="stub-model",
               OPENAI_API_KEY="not-needed")
    return subprocess.run([sys.executable, str(SMOKE)], cwd=str(REPO), env=env,
                          capture_output=True, text=True, timeout=120)


def main() -> int:
    global MODE
    try:
        import openai  # noqa: F401
    except ImportError:
        print("SKIP: `openai` not installed for this interpreter — "
              f"{sys.executable}; run with the project venv to exercise this test")
        return 0

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}/v1"
    print(f"stub server on {base}")

    fails: list[str] = []
    try:
        # ── phase 1: the streaming test fails, the exit code must say so ──
        MODE = "broken"
        r = run_smoke(base)
        print("--- broken stream ---")
        print(f"  exit={r.returncode}  FAILED printed={'FAILED' in r.stdout}  "
              f"passed-claim={'All smoke tests passed!' in r.stdout}")
        if r.returncode != 1:
            fails.append(f"broken stream exited {r.returncode}, expected 1")
        if "FAILED" not in r.stdout:
            fails.append("broken stream did not report a failure")
        if "All smoke tests passed!" in r.stdout:
            fails.append("broken stream still claimed success (N-07 regression)")
        # Tests 1 and 2 must have reached the stub, or the phase proves nothing
        # about test 3's failure being counted.
        if "Test 3" not in r.stdout:
            fails.append("the run never reached the streaming test")

        # ── phase 2: control — a healthy run must stay green ──
        MODE = "healthy"
        r = run_smoke(base)
        print("--- healthy ---")
        print(f"  exit={r.returncode}  passed-claim={'All smoke tests passed!' in r.stdout}")
        if r.returncode != 0:
            fails.append(f"healthy run exited {r.returncode}, expected 0: {r.stdout[-400:]}")
        if "All smoke tests passed!" not in r.stdout:
            fails.append("healthy run did not report success")
    finally:
        srv.shutdown()

    if fails:
        print("FAIL:")
        for f in fails:
            print("  -", f)
        return 1
    print("OK: smoke_test fails loudly on a broken stream and stays green when healthy")
    return 0


if __name__ == "__main__":
    sys.exit(main())

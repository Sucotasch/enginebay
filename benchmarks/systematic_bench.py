#!/usr/bin/env python3
r"""
Systematic benchmark for Qwen3.8-27B IQ4_KT/KS on RTX 4070 Ti SUPER (ik_llama.cpp).
Tests different configurations to find optimal speed/quality tradeoff.

Portability: LLAMA_SERVER and MODEL come from env vars (no hardcoded paths):
    set LLAMA_SERVER=D:\path\to\ik_llama\llama-server.exe
    set MODEL=G:\Ai\Models\Qwen3.8-27B_qkv-IQ4_KS-MTP\Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS-MTP.gguf
"""
import subprocess
import time
import json
import sys
import os
import shlex
import signal

LLAMA_SERVER = os.environ.get("LLAMA_SERVER", r"C:\path\to\llama-server.exe")
MODEL = os.environ.get(
    "MODEL",
    r"G:\Ai\Models\Qwen3.8-27B_qkv-IQ4_KS-MTP\Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS-MTP.gguf",
)
PORT = 8099  # Use different port to avoid conflicts

TEST_PROMPT = "Write a detailed 500-word essay about the history of artificial intelligence."
TEST_MAX_TOKENS = 1024


def start_server(extra_args: str) -> subprocess.Popen:
    """Start llama-server with given extra arguments."""
    # shlex, not str.split(): a quoted argument (e.g. --chat-template-file with a
    # path containing spaces) must survive as one token. posix=True matches the
    # launcher's convention — Windows paths in params must use forward slashes.
    cmd = [LLAMA_SERVER, "-m", MODEL, "--port", str(PORT), "--host", "127.0.0.1"] \
        + shlex.split(extra_args, posix=True)
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
    )
    return proc


def port_answering() -> bool:
    """True when something already serves /health on PORT.

    Without this pre-flight check a leaked server from an earlier config makes
    every later config "succeed": the new child dies on the busy port, the probe
    sees the old process, and its speed is recorded under the new config's name
    (Audit.md F-13 / N-05).
    """
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def wait_for_server(proc: subprocess.Popen, timeout=60) -> bool:
    """Wait until THIS server is healthy.

    The old version polled the port only: a child that died immediately was
    waited out for the full 90 s (Audit.md F-13, the 2026-07 audit's #5 half
    fixed).
    """
    import urllib.request
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            print(f"  server exited early with code {proc.returncode}")
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def run_test() -> dict:
    """Run a single benchmark test and return results."""
    import urllib.request
    payload = json.dumps({
        "model": os.path.basename(MODEL),
        "messages": [{"role": "user", "content": TEST_PROMPT}],
        "max_tokens": TEST_MAX_TOKENS,
        "temperature": 1.0,
    }).encode()
    
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"}
    )
    
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read())
    elapsed = time.time() - t0
    
    timings = data.get("timings", {})
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"no choices in the response: {str(data)[:200]}")
    content = (choices[0].get("message") or {}).get("content", "")
    
    return {
        "prefill_tok_s": timings.get("prompt_per_second", 0),
        "decode_tok_s": timings.get("predicted_per_second", 0),
        "latency_ms": timings.get("predicted_per_token_ms", 0),
        "prompt_tokens": timings.get("prompt_n", 0),
        "generated_tokens": timings.get("predicted_n", 0),
        "total_time_s": elapsed,
        "content_len": len(content),
    }


def get_vram() -> str:
    """Get VRAM usage."""
    r = subprocess.run(
        "nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader",
        capture_output=True, text=True, shell=True
    )
    return r.stdout.strip()


def stop_server(proc: subprocess.Popen):
    """Stop the server process (and never raise from the cleanup path)."""
    try:
        if proc.poll() is None:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
            proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=10)
        except Exception:
            pass
    time.sleep(3)


def run_config(name: str, args: str) -> dict:
    """Run a full test with given config."""
    print(f"\n{'='*60}")
    print(f"TEST: {name}")
    print(f"Args: {args}")
    print(f"{'='*60}")
    
    if port_answering():
        print(f"  ABORT: port {PORT} already answers /health — a stale server would "
              f"be measured under this config's name")
        return {"name": name, "status": "BLOCKED"}

    proc = start_server(args)
    try:
        if not wait_for_server(proc, timeout=90):
            print(f"  FAILED: Server did not start")
            return {"name": name, "status": "FAILED"}

        vram = get_vram()
        print(f"  VRAM: {vram}")

        result = run_test()
        result["name"] = name
        result["status"] = "OK"
        result["vram"] = vram

        print(f"  Prefill:  {result['prefill_tok_s']:.1f} tok/s")
        print(f"  Decode:   {result['decode_tok_s']:.1f} tok/s")
        print(f"  Latency:  {result['latency_ms']:.1f} ms/token")
        print(f"  Generated: {result['generated_tokens']} tokens in {result['total_time_s']:.1f}s")
        return result
    finally:
        # A raise inside run_test() (dead server, malformed response) used to leak
        # a running llama-server with the whole model in VRAM.
        stop_server(proc)


def main():
    if not os.path.exists(MODEL):
        print(f"CRITICAL ERROR: Model not found at {MODEL}")
        sys.exit(1)

    # NOTE: this is deliberately a SWEEP, not a menu of recommendations. The 128K
    # and q8_0 entries are the measured negatives AGENTS.md rules out; they are
    # here to be re-measured, and the "best" picker below is not a preset.
    configs = [
        # Config 1: Baseline (user's command without --n-cpu-moe)
        ("baseline_no_moe", 
         "-c 131072 -np 1 -fa on -t 5 -ctk q4_0 -ctv q4_0 -b 512 -ub 512 --kv-unified -ngl 99 --jinja --reasoning off"),
        
        # Config 2: q8_0 KV cache (better quality, tiny KV anyway)
        ("kv_q8_0",
         "-c 131072 -np 1 -fa on -t 5 -ctk q8_0 -ctv q8_0 -b 512 -ub 512 --kv-unified -ngl 99 --jinja --reasoning off"),
        
        # Config 3: Larger batch for faster prefill
        ("batch_2048",
         "-c 131072 -np 1 -fa on -t 5 -ctk q4_0 -ctv q4_0 -b 2048 -ub 512 --kv-unified -ngl 99 --jinja --reasoning off"),
        
        # Config 4: 64K context (minimum requirement)
        ("ctx_64k",
         "-c 65536 -np 1 -fa on -t 5 -ctk q4_0 -ctv q4_0 -b 512 -ub 512 --kv-unified -ngl 99 --jinja --reasoning off"),
        
        # Config 5: More threads (8 instead of 5)
        ("threads_8",
         "-c 131072 -np 1 -fa on -t 8 -ctk q4_0 -ctv q4_0 -b 512 -ub 512 --kv-unified -ngl 99 --jinja --reasoning off"),
        
        # Config 6: 64K + q8_0 KV + batch 2048 (optimal combo?)
        ("ctx_64k_kv_q8_batch",
         "-c 65536 -np 1 -fa on -t 5 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --kv-unified -ngl 99 --jinja --reasoning off"),
        
        # Config 7: 128K + q8_0 KV (best quality at 128K)
        ("ctx_128k_kv_q8",
         "-c 131072 -np 1 -fa on -t 5 -ctk q8_0 -ctv q8_0 -b 512 -ub 512 --kv-unified -ngl 99 --jinja --reasoning off"),
    ]
    
    results = []
    for name, args in configs:
        result = run_config(name, args)
        results.append(result)
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Config':<30} {'Status':<8} {'Decode':<10} {'Prefill':<10} {'VRAM'}")
    print("-" * 80)
    for r in results:
        if r["status"] == "OK":
            print(f"{r['name']:<30} {r['status']:<8} {r['decode_tok_s']:<10.1f} {r['prefill_tok_s']:<10.1f} {r['vram']}")
        else:
            print(f"{r['name']:<30} {r['status']:<8}")
    
    # Find best
    ok_results = [r for r in results if r["status"] == "OK"]
    if ok_results:
        best_decode = max(ok_results, key=lambda x: x["decode_tok_s"])
        print(f"\nBest decode speed: {best_decode['name']} — {best_decode['decode_tok_s']:.1f} tok/s")
        
        # Best with 64K+ context
        ctx_64k_plus = [r for r in ok_results if "64k" in r["name"] or "128k" in r["name"]]
        if ctx_64k_plus:
            best_64k = max(ctx_64k_plus, key=lambda x: x["decode_tok_s"])
            print(f"Best 64K+ decode:  {best_64k['name']} — {best_64k['decode_tok_s']:.1f} tok/s")


if __name__ == "__main__":
    main()

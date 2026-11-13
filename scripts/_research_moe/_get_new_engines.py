"""Download the two fresh engines (CUDA 13.5) into the launcher's versions layout.

Targets:
  llama.cpp/versions/b12366-cuda-13.5/            (upstream: v1.0.0-era, ClassLRU cache)
  beellama.cpp/versions/preview-v0.5.0-cuda-13.5/ (beellama: cache merged 2026-10-25)

urllib only — curl.exe fails in this sandbox (schannel SEC_E_NO_CREDENTIALS).
Chunked 256 KB reads, live progress, stall timeout, 3 retries, size check.
"""
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

JOBS = [
    {
        "dest": REPO / "llama.cpp" / "versions" / "b12366-cuda-13.5",
        "base": "https://github.com/ggml-org/llama.cpp/releases/download/b12366",
        "assets": [
            "llama-b12366-bin-win-cuda-13.5-x64.zip",
            "cudart-llama-bin-win-cuda-13.5-x64.zip",
        ],
    },
    {
        "dest": REPO / "beellama.cpp" / "versions" / "preview-v0.5.0-cuda-13.5",
        "base": "https://github.com/Anbeeld/beellama.cpp/releases/download/preview-v0.5.0",
        "assets": [
            "beellama-preview-v0.5.0-bin-win-cuda-13.5-x64.zip",
            "beellama-preview-v0.5.0-cudart-win-cuda-13.5-x64.zip",
        ],
    },
]

CHUNK = 256 * 1024
STALL_S = 30.0


def fetch(url: str, dst: Path, min_bytes: int = 1024 * 1024) -> bool:
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=STALL_S) as r:
                total = int(r.headers.get("Content-Length") or 0)
                got = 0
                last = time.time()
                with open(dst, "wb") as f:
                    while True:
                        chunk = r.read(CHUNK)
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
                        if time.time() - last > 15:
                            print(f"    {dst.name}: {got/1024/1024:.0f}"
                                  + (f"/{total/1024/1024:.0f}" if total else "") + " MB",
                                  flush=True)
                            last = time.time()
            if got < min_bytes:
                print(f"    too small ({got}) — retry", flush=True)
                continue
            if total and got != total:
                print(f"    size mismatch {got}!={total} — retry", flush=True)
                continue
            print(f"    fetched {dst.name}: {got/1024/1024:.0f} MB", flush=True)
            return True
        except Exception as e:
            print(f"    attempt {attempt+1} failed: {e}", flush=True)
            time.sleep(3 * (attempt + 1))
    return False


def main() -> int:
    for job in JOBS:
        dest: Path = job["dest"]
        dest.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / f"_dl_{dest.name}"
        tmp.mkdir(exist_ok=True)
        print(f"\n=== {dest.name} ===", flush=True)
        for name in job["assets"]:
            z = tmp / name
            if z.exists() and z.stat().st_size > 1024 * 1024:
                print(f"    {name}: already downloaded", flush=True)
            elif not fetch(f"{job['base']}/{name}", z):
                print(f"FAILED: {name}", flush=True)
                return 1
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dest)
            print(f"    extracted {name}", flush=True)
            z.unlink()
        try:
            tmp.rmdir()
        except OSError:
            pass
        files = sorted(p.name for p in dest.iterdir())
        missing = [f for f in ("llama-server.exe", "ggml-base.dll", "ggml-cuda.dll")
                   if f not in files]
        print(f"    installed {len(files)} files"
              + (f"  MISSING: {missing}" if missing else "  OK"), flush=True)
        if missing:
            return 1
    print("\nALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

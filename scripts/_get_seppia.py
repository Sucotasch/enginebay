"""Fetch a seppia Windows release into seppia/versions/<tag>/ and unpack it."""
from __future__ import annotations

import sys
import time
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TAG = sys.argv[1] if len(sys.argv) > 1 else "v0.6.4"
ASSET = sys.argv[2] if len(sys.argv) > 2 else "seppia-windows-x86_64-cu134.zip"
URL = f"https://github.com/sfumato-ai/seppia/releases/download/{TAG}/{ASSET}"
DEST = REPO / "seppia" / "versions" / TAG
DL = REPO / "seppia" / "_dl"
CHUNK = 512 * 1024


def fetch() -> Path:
    DL.mkdir(parents=True, exist_ok=True)
    dst = DL / ASSET
    if dst.exists() and dst.stat().st_size > 100_000_000:
        print(f"  present: {dst.name} ({dst.stat().st_size/1e6:.0f} MB)")
        return dst
    part = dst.with_suffix(".part")
    for attempt in range(3):
        try:
            req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as r, open(part, "wb") as f:
                got, t0 = 0, time.time()
                while True:
                    c = r.read(CHUNK)
                    if not c:
                        break
                    f.write(c)
                    got += len(c)
                    if got % (100 * 1024 * 1024) < CHUNK:
                        print(f"    {got/1e6:5.0f} MB ({got/1e6/max(time.time()-t0, .1):.1f} MB/s)",
                              flush=True)
            part.replace(dst)
            print(f"  fetched {dst.name}: {got/1e6:.0f} MB")
            return dst
        except Exception as e:  # noqa: BLE001
            print(f"  attempt {attempt+1}: {e}")
            time.sleep(3)
    raise SystemExit("download failed")


def main() -> int:
    zp = fetch()
    DEST.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp) as zf:
        names = zf.namelist()
        zf.extractall(DEST)
    print(f"  extracted {len(names)} entries into {DEST}")
    exe = list(DEST.rglob("seppia.exe"))
    print(f"  seppia.exe: {exe[0] if exe else 'NOT FOUND'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

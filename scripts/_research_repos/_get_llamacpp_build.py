"""Install a llama.cpp nightly build (bin + cudart) next to the others.

llama.cpp nightlies publish no SHA256SUMS asset, so the integrity check here is the HTTP
download itself plus the PE import walk afterwards (engine_diag.hint), which catches a
truncated or partially extracted archive.

Usage: python _get_llamacpp_build.py b13045
"""
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VERS = REPO / "llama.cpp" / "versions"
DL = REPO / "scripts" / "_research_repos" / "_dl"
CHUNK = 512 * 1024


def fetch(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"  present: {dst.name} ({dst.stat().st_size/1e6:.0f} MB)")
        return dst
    part = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as r, open(part, "wb") as f:
                got, t0 = 0, time.time()
                while True:
                    c = r.read(CHUNK)
                    if not c:
                        break
                    f.write(c)
                    got += len(c)
                    if got % (128 * 1024 * 1024) < CHUNK:
                        print(f"    {got/1e6:5.0f} MB "
                              f"({got/1e6/max(time.time()-t0, .1):.1f} MB/s)", flush=True)
            part.replace(dst)
            print(f"  fetched {dst.name}: {got/1e6:.0f} MB")
            return dst
        except Exception as e:
            print(f"  attempt {attempt+1} failed: {e}")
            time.sleep(3)
    raise SystemExit(f"could not fetch {url}")


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "b13045"
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/"
    files = [f"llama-{tag}-bin-win-cuda-13.5-x64.zip",
             "cudart-llama-bin-win-cuda-13.5-x64.zip"]
    dest = VERS / f"{tag}-cuda-13.5"
    dest.mkdir(parents=True, exist_ok=True)

    for name in files:
        z = fetch(base + name, DL / name)
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
            zf.extractall(dest)
        print(f"  extracted {len(names)} entries")

    exe = dest / "llama-server.exe"
    print(f"\n  {exe.is_file()}: {exe}")
    if exe.is_file():
        import subprocess
        sys.path.insert(0, str(REPO / "scripts"))
        import engine_diag as diag
        print("  DLL check:", diag.hint(str(exe)) or "OK - no missing load-time DLLs")
        r = subprocess.run([str(exe), "--version"], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, errors="replace", timeout=120)
        for line in (r.stdout or r.stderr or "").splitlines()[:3]:
            print("  ", line.strip())
    for z in DL.glob("*.zip"):
        if z.name.startswith(("llama-", "cudart-")):
            z.unlink()
            print(f"  removed {z.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

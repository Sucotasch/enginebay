"""List GGUF tensor names matching a pattern (bounded header read).

We need to know whether the main file embeds MTP tensors or relies on the separate
mtp-*.gguf companion, before deciding whether Strata can use our existing files.
"""
import sys
from pathlib import Path

_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 8: 0, 9: 0, 10: 8, 11: 8, 12: 8}


def parse(path: str, limit_mb: int = 64):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", magic
        import struct
        version, = struct.unpack("<I", f.read(4))
        n_tensors, = struct.unpack("<Q", f.read(8))
        n_kv, = struct.unpack("<Q", f.read(8))
        print(f"  v{version}: {n_tensors} tensors, {n_kv} kv (header capped at {limit_mb} MB)")
        budget = limit_mb * 1024 * 1024
        read = 0

        def u(fmt, size):
            nonlocal read
            b = f.read(size)
            read += size
            return struct.unpack(fmt, b)[0]

        def s():
            nonlocal read
            ln, = struct.unpack("<Q", f.read(8))
            read += 8 + ln
            return f.read(ln).decode("utf-8", "replace")

        for _ in range(n_kv):
            s()
            vt, = struct.unpack("<I", f.read(4))
            read += 4
            if vt == 9:
                et, = struct.unpack("<I", f.read(4))
                cnt, = struct.unpack("<Q", f.read(8))
                read += 12
                if et == 8:
                    for _ in range(cnt):
                        s()
                else:
                    step = _SIZES.get(et, 0) * cnt
                    f.read(step)
                    read += step
            elif vt == 8:
                s()
            elif vt in _SIZES:
                f.read(_SIZES[vt])
                read += _SIZES[vt]
            if read > budget:
                print("  (kv section exceeded the cap, stopping)")
                return []

        names = []
        for _ in range(n_tensors):
            name = s()
            nd, = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            f.read(4)   # type
            f.read(8)   # offset
            read += 4 + 8 * nd + 12
            names.append((name, dims))
            if read > budget:
                break
        return names


def main() -> int:
    for path in sys.argv[1:]:
        print(f"\n=== {Path(path).name} ===")
        try:
            names = parse(path)
        except Exception as e:
            print("  FAILED:", e)
            continue
        print(f"  parsed {len(names)} tensor names")
        pats = ("mtp", "nextn", "draft", "eh_proj", "shared_head")
        hits = [(n, d) for n, d in names if any(p in n.lower() for p in pats)]
        print(f"  MTP-like tensors: {len(hits)}")
        for n, d in hits[:12]:
            print(f"    {n}  {d}")
        print("  first 6 names:", [n for n, _ in names[:6]])
    return 0


if __name__ == "__main__":
    sys.exit(main())

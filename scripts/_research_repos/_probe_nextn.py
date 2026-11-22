"""Is the MTP layer really absent from this GGUF? Parse the header properly.

Three checks:
  1. every KV key containing nextn/mtp (a real GGUF parse, not a byte grep);
  2. every tensor whose name contains nextn/mtp;
  3. the block count vs the MTP layer index (nextn usually lives at blk.<n_base>).
"""
import struct
import sys
from pathlib import Path

_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 8: 0, 9: 0, 10: 8, 11: 8, 12: 8}


def parse(path: Path):
    with path.open("rb") as f:
        assert f.read(4) == b"GGUF"
        version, = struct.unpack("<I", f.read(4))
        n_tensors, = struct.unpack("<Q", f.read(8))
        n_kv, = struct.unpack("<Q", f.read(8))
        print(f"  v{version}: {n_tensors} tensors, {n_kv} kv")

        def s():
            ln, = struct.unpack("<Q", f.read(8))
            return f.read(ln).decode("utf-8", "replace")

        kv = {}
        for _ in range(n_kv):
            key = s()
            vt, = struct.unpack("<I", f.read(4))
            if vt == 9:                                    # array: type + count + payload
                et, = struct.unpack("<I", f.read(4))
                cnt, = struct.unpack("<Q", f.read(8))
                if et == 8:
                    for _ in range(cnt):
                        s()
                    val = f"<array of {cnt} strings>"
                else:
                    f.read(_SIZES.get(et, 4) * cnt)
                    val = f"<array of {cnt} numbers>"
            elif vt == 8:
                val = s()
            elif vt in _SIZES:
                raw = f.read(_SIZES[vt])
                val = int.from_bytes(raw, "little", signed=(vt in (5, 11))) if _SIZES[vt] else None
            else:
                print(f"  ! unknown value type {vt} at key {key}")
                return kv, []
            kv[key] = val

        names = []
        for _ in range(n_tensors):
            name = s()
            nd, = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            f.read(4)                                      # type
            f.read(8)                                      # offset
            names.append((name, dims))
        return kv, names


def main() -> int:
    path = Path(sys.argv[1])
    kv, names = parse(path)
    print(f"  file: {path.name}  ({path.stat().st_size/1e9:.2f} GB)")

    hits = {k: v for k, v in kv.items() if "nextn" in k.lower() or "mtp" in k.lower()}
    print(f"  KV keys mentioning nextn/mtp: {hits if hits else 'NONE'}")
    for k in ("qwen35moe.block_count", "qwen35moe.expert_count", "qwen35moe.nextn_predict_layers",
              "general.architecture", "general.size_label"):
        print(f"    {k} = {kv.get(k)}")

    ten = [(n, d) for n, d in names if "nextn" in n.lower() or "mtp" in n.lower()]
    print(f"  tensors mentioning nextn/mtp: {len(ten)}")
    for n, d in ten[:6]:
        print(f"    {n} {d}")

    blocks = sorted({int(n.split(".")[1]) for n, _ in names
                     if n.startswith("blk.") and n.split(".")[1].isdigit()})
    print(f"  block indices present: {blocks[0]}..{blocks[-1]} ({len(blocks)} blocks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

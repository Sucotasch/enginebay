"""List a GGUF's tensors by group with byte sizes, to plan what goes to CPU.

engine_diag only reads the metadata KV block; this walks the tensor info block too.
Useful for qwen4exp, where the 20B n-gram PLE table lives in `per_layer_token_embd`
and is the difference between "fits 16 GB" and "does not".

Usage: python _qwen4_tensors.py <model.gguf>
"""
import sys
from collections import defaultdict
from pathlib import Path

# ggml type -> (block_size, bytes_per_block); only what a GGUF of this family uses
TYPES = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2),
}
NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
         9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
         15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
         20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16"}


class R:
    def __init__(self, f):
        self.f = f

    def u(self, n):
        b = self.f.read(n)
        return int.from_bytes(b, "little") if len(b) == n else None

    def s(self):
        n = self.u(8)
        return self.f.read(n).decode("utf-8", "replace") if n is not None else None


def skip_value(r, t):
    if t in (0, 1, 7):
        r.f.read(1)
    elif t in (2, 3):
        r.f.read(2)
    elif t in (4, 5, 6):
        r.f.read(4)
    elif t in (10, 11, 12):
        r.f.read(8)
    elif t == 8:
        r.s()
    elif t == 9:
        et = r.u(4)
        cnt = r.u(8)
        for _ in range(cnt or 0):
            skip_value(r, et)


def main() -> int:
    path = Path(sys.argv[1])
    with path.open("rb") as f:
        r = R(f)
        if f.read(4) != b"GGUF":
            print("not a GGUF")
            return 1
        r.u(4)
        n_tensors = r.u(8)
        n_kv = r.u(8)
        for _ in range(n_kv):
            r.s()
            skip_value(r, r.u(4))

        groups = defaultdict(lambda: [0, 0])          # -> [tensor count, bytes]
        per_type = defaultdict(int)
        for _ in range(n_tensors):
            name = r.s()
            nd = r.u(4)
            nelem = 1
            for _ in range(nd):
                nelem *= r.u(8)
            ttype = r.u(4)
            r.u(8)                                      # offset
            blk, size = TYPES.get(ttype, (1, 4))
            nbytes = nelem // max(blk, 1) * size
            per_type[NAMES.get(ttype, str(ttype))] += nbytes

            if "per_layer_token_embd" in name:
                g = "PLE (per_layer_token_embd)"
            elif "token_embd" in name or name.startswith("output"):
                g = "token_embd / output"
            elif "_exps" in name:
                g = "MoE experts (ffn_*_exps)"
            elif "nextn" in name or "eh_proj" in name or "shared_head" in name:
                g = "MTP / nextn head"
            elif "attn" in name or "qkv" in name:
                g = "attention (QSA)"
            elif "ssm" in name or "gdn" in name or "conv" in name or "delta" in name:
                g = "GDN / SSM state paths"
            else:
                g = "other dense"
            groups[g][0] += 1
            groups[g][1] += nbytes

    total = sum(v[1] for v in groups.values())
    print(f"  file: {path.name}  ({path.stat().st_size/1e9:.2f} GB on disk)")
    print(f"  tensors: {n_tensors}   counted: {total/1e9:.2f} GB")
    print()
    print(f"  {'group':<32} {'tensors':>8} {'GB':>7}  {'share':>6}")
    for g, (cnt, nbytes) in sorted(groups.items(), key=lambda kv: -kv[1][1]):
        print(f"  {g:<32} {cnt:>8} {nbytes/1e9:>7.2f}  {nbytes/total*100:>5.1f}%")
    print()
    print("  by quant type:")
    for t, nbytes in sorted(per_type.items(), key=lambda kv: -kv[1]):
        print(f"    {t:<10} {nbytes/1e9:>7.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())

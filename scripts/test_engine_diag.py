"""pe_imports must read through mmap: same answer, no 458 MiB allocation.

Audit.md F-04. `pe_imports` used `read_bytes()`, so a DLL-check walk over an
engine whose import graph reaches the CUDA runtime allocated 458 MiB and froze
the GUI for seconds. The parser is unchanged; only the input source is bounded.

Checks:
  1. `pe_imports` (mmap) == `_pe_imports_impl(read_bytes())` on every installed
     llama-server.exe — the fix must not change a single import name;
  2. a full `hint()` graph walk stays under a few MiB of Python allocations.

Both are skipped with a message when no engine binary is installed.
"""
import sys
import tracemalloc
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import engine_diag as diag  # noqa: E402

PEAK_LIMIT_MB = 4      # measured after the fix: 0.0 MiB (was 458.4 MiB)


def installed_binaries() -> list[Path]:
    out: list[Path] = []
    for engine in ("llama.cpp", "beellama.cpp", "ik_llama.cpp"):
        versions = REPO / engine / "versions"
        if not versions.is_dir():
            continue
        for d in sorted(versions.iterdir()):
            for candidate in (d / "llama-server.exe", *d.glob("*/llama-server.exe")):
                if candidate.is_file():
                    out.append(candidate)
                    break
    return out


def main() -> int:
    bins = installed_binaries()
    if not bins:
        print("SKIP: no llama-server.exe installed under */versions/")
        return 0

    failures: list[str] = []
    for exe in bins:
        reference = diag._pe_imports_impl(exe.read_bytes())
        got = diag.pe_imports(str(exe))
        tag = f"{exe.parent.name}/{exe.name}"
        if got != reference:
            failures.append(f"{tag}: mmap parse differs from read_bytes "
                            f"({len(got)} vs {len(reference)} names)")
            continue
        print(f"  {tag}: {len(got)} imports, identical to the read_bytes reference")

    # Allocation bound, on the binary that used to blow up (monolithic ik_llama
    # build importing cublasLt64_13.dll, 458 MiB).
    targets = [b for b in bins if b.stat().st_size > 1024 * 1024] or bins
    for exe in targets:
        tracemalloc.start()
        diag.hint(str(exe))
        _cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = peak / 1024 ** 2
        print(f"  hint() on {exe.parent.name}: peak {peak_mb:.2f} MiB")
        if peak_mb > PEAK_LIMIT_MB:
            failures.append(f"{exe.parent.name}: hint() peaked at {peak_mb:.1f} MiB "
                            f"(limit {PEAK_LIMIT_MB}) — back to reading whole files?")

    if failures:
        print("FAIL:")
        for f in failures:
            print("  -", f)
        return 1
    print(f"OK: {len(bins)} binaries parsed identically via mmap, peak < {PEAK_LIMIT_MB} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())

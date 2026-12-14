"""The wave-E script fixes (no GUI, no GPU, no network):

  F-11  probe_hardware.py: drive/anchor from the file's own location, and no
        `where ... 2>/dev/null` (on Windows the redirection leaves a file named
        `nul` behind on every run).
  F-16  update_opencode_models.py: validation that cannot silently no-op,
        atomic write, and no "assume available" default in the verifier.
  F-18  package_release.py: the ik_llama build is discovered, not hardcoded
        to a commit that a rebuild invalidates.

Structural assertions are labelled as such; the behavioural ones run the real
script or the real parser.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TMP = REPO / "scripts" / "_releasetools_tmp"
sys.path.insert(0, str(REPO / "scripts"))

import package_release  # noqa: E402
import update_opencode_models as ocm  # noqa: E402
import yaml  # noqa: E402

fails: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name + (f" — {detail}" if detail else ""))
    if not cond:
        fails.append(name)


def main() -> int:
    TMP.mkdir(exist_ok=True)
    real_repo = package_release.REPO
    try:
        # ── F-18: discovery, not a hardcoded commit ──────────────────────
        fake = TMP / "repo"
        (fake / "ik_llama.cpp" / "versions").mkdir(parents=True, exist_ok=True)
        package_release.REPO = fake
        check("no built ik_llama -> None (was a hardcoded path)",
              package_release.find_ik_build() is None)
        for name in ("aaaaaaa", "bbbbbbb"):
            d = fake / "ik_llama.cpp" / "versions" / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "llama-server.exe").write_bytes(b"stub")
        stale = fake / "ik_llama.cpp" / "versions" / "stale-only-dlls"
        stale.mkdir(exist_ok=True)          # no llama-server.exe -> not a build
        os.utime(fake / "ik_llama.cpp" / "versions" / "aaaaaaa", (1, 1))
        os.utime(fake / "ik_llama.cpp" / "versions" / "bbbbbbb", (2, 2))
        check("newest build wins", package_release.find_ik_build().name == "bbbbbbb",
              str(package_release.find_ik_build()))
        check("a dir without llama-server.exe is not a build",
              package_release.find_ik_build() != stale)

        (fake / "start-llama.bat").write_text(
            'set "LLAMA_SERVER=%SCRIPT_DIR%ik_llama.cpp\\versions\\bbbbbbb\\llama-server.exe"\n',
            encoding="utf-8")
        check("start-llama.bat default parsed", package_release.bat_ik_version() == "bbbbbbb",
              str(package_release.bat_ik_version()))
        (fake / "start-llama.bat").unlink()
        check("missing .bat -> None, no crash", package_release.bat_ik_version() is None)

        package_release.REPO = real_repo
        real_build = package_release.find_ik_build()
        print(f"  (real tree: build={real_build.name if real_build else None}, "
              f"start-llama.bat={package_release.bat_ik_version()})")
        src_pr = (REPO / "scripts" / "package_release.py").read_text(encoding="utf-8")
        check("[structural] the commit literal is gone from package_release.py",
              "versions\" / \"15dddc6" not in src_pr)

        # ── F-16: opencode profile writer (patch-array format) ───────────────
        patch_sample = (
            "- id: llm-pi-ai\n"
            '  name: "@deepseek-ai/dsh-llm-pi-ai"\n'
            "  config:\n"
            "    providers:\n"
            "      opencode_free:\n"
            "        displayName: OpenCode Free\n"
            "        api: openai-completions\n"
            "        baseURL: https://opencode.ai/zen/v1\n"
            "        models:\n"
            "          - id: old-free\n"
            "      zyloo:\n"
            "        displayName: zyloo\n"
            "        models:\n"
            "          - id: zyloo/gpt-4o-mini-free\n"
            "- id: other\n"
            "  name: other-plugin\n"
        )
        old_doc = yaml.safe_load(patch_sample)
        new, changed = ocm.upsert_opencode_free(patch_sample, ["a-free", "b-free"])
        check("opencode_free models replaced", changed and "a-free" in new and "old-free" not in new)
        check("neighbour provider untouched", "zyloo/gpt-4o-mini-free" in new)
        check("other patch entry untouched", "other-plugin" in new)
        ocm.validate_patch(old_doc, new, ["a-free", "b-free"])
        print("PASS validate_patch accepted the rewritten profile")
        check("idempotent second pass", ocm.upsert_opencode_free(new, ["a-free", "b-free"])[1] is False)

        try:
            tampered = new.replace("zyloo/gpt-4o-mini-free", "zyloo/OTHER")
            ocm.validate_patch(old_doc, tampered, ["a-free", "b-free"])
            check("tampering outside the model list rejected", False, "no exception")
        except RuntimeError as e:
            check("tampering outside the model list rejected", "outside" in str(e), str(e))

        try:
            ocm.validate_patch(old_doc, new, ["only-one-free"])
            check("model-list mismatch rejected", False, "no exception")
        except RuntimeError as e:
            check("model-list mismatch rejected", "mismatch" in str(e), str(e))

        saved = sys.modules.get("yaml", "<absent>")
        try:
            sys.modules["yaml"] = None          # makes `import yaml` raise ImportError
            try:
                ocm._require_yaml()
                check("missing PyYAML is a hard error, not a silent skip", False,
                      "_require_yaml returned normally")
            except RuntimeError as e:
                check("missing PyYAML is a hard error, not a silent skip",
                      "pyyaml" in str(e).lower(), str(e))
            saved_cc = sys.modules.get("curl_cffi", "<absent>")
            try:
                sys.modules["curl_cffi"] = None
                try:
                    ocm._verify_model("m", "k")
                    check("verifier without curl_cffi raises", False, "returned normally")
                except RuntimeError as e:
                    check("verifier without curl_cffi raises", "curl_cffi" in str(e), str(e))
            finally:
                if saved_cc == "<absent>":
                    sys.modules.pop("curl_cffi", None)
                else:
                    sys.modules["curl_cffi"] = saved_cc
        finally:
            if saved == "<absent>":
                sys.modules.pop("yaml", None)
            else:
                sys.modules["yaml"] = saved

        check("[structural] the settings write is atomic (sibling + os.replace)",
              "os.replace(tmp, args.settings)" in
              (REPO / "scripts" / "update_opencode_models.py").read_text(encoding="utf-8")
              and "args.settings.write_text" not in
              (REPO / "scripts" / "update_opencode_models.py").read_text(encoding="utf-8"))

        # ── F-11: probe_hardware.py runs from its own location ──────────
        src_ph = (REPO / "scripts" / "probe_hardware.py").read_text(encoding="utf-8")
        # Comments may name the trap; only executable lines matter.
        ph_code = "\n".join(l for l in src_ph.splitlines()
                            if not l.lstrip().startswith("#"))
        check("[structural] no Windows `2>/dev/null` redirection in code",
              "2>/dev/null" not in ph_code)
        check("[structural] no hardcoded disk_usage(\"D:/\")",
              'disk_usage("D:/")' not in src_ph)

        cwd = TMP / "probe_cwd"
        cwd.mkdir(exist_ok=True)
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "probe_hardware.py")],
                           cwd=str(cwd), capture_output=True, text=True, timeout=120)
        check("[run] probe_hardware exits 0", r.returncode == 0, r.stderr[-200:])
        anchor = str(Path(REPO / "scripts" / "probe_hardware.py").resolve().anchor)
        out = r.stdout.splitlines()
        i = next((n for n, l in enumerate(out) if l.strip() == "--- Disk ---"), None)
        line = out[i + 1] if i is not None else ""
        check("[run] disk row reports the script's own drive", anchor in line, line)
        # listdir, not Path.exists: on Windows `Path("nul").exists()` is always
        # True — `nul` is a reserved device name, not necessarily a file.
        check("[run] no stray `nul` entry left in the CWD",
              "nul" not in os.listdir(cwd), str(os.listdir(cwd)))
        check("[run] llama-server line resolved or explicitly NOT_FOUND",
              "llama-server" in r.stdout and
              (".exe" in r.stdout or "NOT_FOUND" in r.stdout))
    finally:
        package_release.REPO = real_repo
        shutil.rmtree(TMP, ignore_errors=True)

    if fails:
        print("FAIL:")
        for f in fails:
            print("  -", f)
        return 1
    print("OK: release tools behave (F-11, F-16, F-18)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

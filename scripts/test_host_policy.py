"""F9 tests: the host-binding guardrail (and that loopback never needs a key).

The point of F9 is negative: a local setup must not acquire auth friction. Loopback is always fine
with no key; only an exposed bind without a key is refused.

Run: python scripts/test_host_policy.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import doctor  # noqa: E402
import launcher  # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, detail="") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""))
    if not ok:
        fails.append(name)


def main() -> int:
    # ---- loopback detection ---------------------------------------------------------
    for host in ("127.0.0.1", "127.0.0.2", "127.255.255.254", "localhost", "LOCALHOST",
                 "::1", "[::1]", "", "  "):
        check(f"{host!r} is loopback", launcher.is_loopback(host) is True)
    for host in ("0.0.0.0", "192.168.1.10", "10.0.0.5", "example.com", "::", "8.8.8.8"):
        check(f"{host!r} is NOT loopback", launcher.is_loopback(host) is False)

    # ---- the policy: loopback needs nothing ------------------------------------------
    for host in ("127.0.0.1", "localhost", "::1", ""):
        check(f"{host!r} with no key is allowed", launcher.host_policy_problem(host, "") is None,
              "a local setup must never need auth")
    check("loopback with a key stays allowed", launcher.host_policy_problem("127.0.0.1", "k") is None)

    # ---- only an exposed bind needs a key --------------------------------------------
    for host in ("0.0.0.0", "192.168.1.10", "example.com"):
        p = launcher.host_policy_problem(host, "")
        check(f"{host!r} without a key is refused", bool(p) and "api_key" in p, p)
        check(f"{host!r} with a key is allowed", launcher.host_policy_problem(host, "secret") is None)
    check("a whitespace key counts as missing",
          launcher.host_policy_problem("0.0.0.0", "   ") is not None)

    # ---- doctor surfaces the same rule ------------------------------------------------
    def host_status(cfg):
        return {c.name: c.status for c in doctor.check_config(cfg)}

    st = host_status({"engine_id": "seppia", "model_root": str(REPO), "host": "127.0.0.1",
                      "port": "8888"})
    check("doctor: loopback is OK and says no key is needed",
          st.get("config.host") == doctor.OK, st)

    st = host_status({"engine_id": "seppia", "model_root": str(REPO), "host": "0.0.0.0",
                      "port": "8888"})
    check("doctor: exposed without a key FAILS", st.get("config.host") == doctor.FAIL, st)

    st = host_status({"engine_id": "seppia", "model_root": str(REPO), "host": "0.0.0.0",
                      "port": "8888", "api_key": "secret"})
    check("doctor: exposed with a key warns (clients must carry it)",
          st.get("config.host") == doctor.WARN, st)

    # ---- the api-key suffix: one key, exposed binds only, redacted in logs ----------
    check("loopback gets no api-key suffix", launcher.api_key_suffix("-c 1", "127.0.0.1", "k") == "")
    check("an exposed bind gets exactly one suffix",
          launcher.api_key_suffix("-c 1", "0.0.0.0", "k") == "--api-key k")
    check("an existing api-key is never duplicated",
          launcher.api_key_suffix("-c 1 --api-key old", "0.0.0.0", "k") == "")
    check("an empty key adds nothing", launcher.api_key_suffix("-c 1", "0.0.0.0", "  ") == "")
    check("the launch log hides the key value",
          launcher.redact_argv(["srv", "--api-key", "secret", "-c", "1"])
          == ["srv", "--api-key", "***", "-c", "1"])
    check("an inline api-key is hidden too",
          launcher.redact_argv(["srv", "--api-key=secret"]) == ["srv", "--api-key=***"])

    print("\n" + ("ALL OK" if not fails else f"FAILURES ({len(fails)}): {fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

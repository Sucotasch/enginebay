"""DSH client sync: the upsert must follow whatever indent the live config uses.

Regression for the bug doctor found (2026-12-14): DSH NEXT keeps `local_llama` at SIX spaces in
`~/.dsh/profiles/desktop/cordis.patch.yml`; the old regex required four, the launcher looked only
for `~/.dsh/settings.yaml`, and DSH sync silently did nothing.

Run: python scripts/test_dsh_sync.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import launcher  # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, detail="") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""))
    if not ok:
        fails.append(name)


LIVE_SHAPE = """\
providers:
  local_llama:
    displayName: local-llama
    api: openai-completions
    baseURL: http://127.0.0.1:8888/v1
    models:
      - id: Local Model
  zyloo:
    baseURL: https://api.zyloo.io/v1
llm-pi-ai:
  providers:
      local_llama:
        displayName: local-llama
        apiKeyEnv: LOCAL_LLAMA_API_KEY
        api: openai-completions
        baseURL: http://127.0.0.1:8888/v1
        models:
          - id: Local Model
      zyloo:
        baseURL: https://api.zyloo.io/v1
"""

LEGACY_SHAPE = """\
llm-pi-ai:
  providers:
    local_llama:
      displayName: local-llama
      baseURL: http://127.0.0.1:8888/v1
    other:
      baseURL: https://example.invalid/v1
"""

EMPTY_PROVIDERS = """\
llm-pi-ai:
  providers:
    zyloo:
      baseURL: https://api.zyloo.io/v1
"""

NO_ANCHOR = "some: yaml\nother: 1\n"


def main() -> int:
    # six-space block (the live DSH NEXT layout)
    new, created = launcher._dsh_upsert_local_llama(LIVE_SHAPE, "127.0.0.1", "9999")
    check("6-space block: not 'created'", created is False)
    changed = [(a, b) for a, b in zip(LIVE_SHAPE.splitlines(), new.splitlines()) if a != b]
    check("6-space block: exactly one line changed", len(changed) == 1, changed)
    check("6-space block: only the local_llama port",
          len(changed) == 1 and "9999" in changed[0][1] and "baseURL" in changed[0][1], changed)
    check("6-space block: other providers untouched",
          "https://api.zyloo.io/v1" in new and "8888" not in new.split("local_llama")[1].split("zyloo")[0])
    check("6-space block: idempotent on repeat", launcher._dsh_upsert_local_llama(new, "127.0.0.1", "9999")[0] == new)

    # legacy four-space layout still works
    new2, created2 = launcher._dsh_upsert_local_llama(LEGACY_SHAPE, "127.0.0.1", "8080")
    check("4-space legacy block: updated", created2 is False and "8080" in new2 and "8888" not in new2)
    check("4-space legacy block: neighbour untouched", "https://example.invalid/v1" in new2)

    # create path derives its indent from `providers:`
    new3, created3 = launcher._dsh_upsert_local_llama(EMPTY_PROVIDERS, "127.0.0.1", "7777")
    check("missing block: created", created3 is True)
    check("missing block: inserted under providers", "    local_llama:\n" in new3, repr(new3[:80]))
    check("missing block: carries host and port", "http://127.0.0.1:7777/v1" in new3)
    check("missing block: keeps the existing provider", "zyloo:" in new3)

    # no anchor: never corrupt
    unchanged, created4 = launcher._dsh_upsert_local_llama(NO_ANCHOR, "127.0.0.1", "1")
    check("no llm-pi-ai anchor: untouched", unchanged == NO_ANCHOR and created4 is False)

    # discovery finds an existing file, or nothing at all - never a phantom path
    found = launcher.find_dsh_settings()
    check("find_dsh_settings returns None or an existing file",
          found is None or found.is_file(), str(found))

    print("\n" + ("ALL OK" if not fails else f"FAILURES ({len(fails)}): {fails}"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

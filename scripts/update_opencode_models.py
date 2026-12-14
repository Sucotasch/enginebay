#!/usr/bin/env python3
"""Update the `opencode_free` models list in the DSH desktop profile patch.

Since the 2026-09-24 DSH update the live provider config is
`~/.dsh/profiles/desktop/cordis.patch.yml` — a top-level YAML **array** of
`{id, name, config}` loader-patch entries. Providers are `config.providers`
of the entry with `id: llm-pi-ai` (6-space keys, 8-space fields, 10-space
`- id:` model items). The old `~/.dsh/settings.yaml` is an import archive:
never write it.

What this does:
1. Fetches the live model catalog from the OpenCode Zen relay (no auth).
2. Keeps the free-tier models (id ends with `-free`), sorted. An empty result
   aborts — a broken catalog must never empty the config.
3. Does NOT chat-verify by default: since the 2026-10-22 post-breach change
   the free lane is CLI-gated (any third-party client gets 403
   FreeTierError "…can only be used from within OpenCode"), so verification
   would keep zero models. `--verify` tries anyway and keeps 200s only —
   use it if/when the gate is lifted.
4. Rewrites ONLY the `          - id:` items between `        models:` and
   the next field/item of the `opencode_free` block — every other byte stays
   identical. Create path (no block yet) inserts a full block right after
   `    providers:` inside the llm-pi-ai entry.
5. Guards before writing:
   - the original file must already parse (`yaml.safe_load`);
   - the patched text must parse;
   - entry count, entry ids, and every entry's content except
     `opencode_free.models` must be semantically unchanged;
   - `opencode_free.models` must equal the fetched list.
   Then a timestamped backup + atomic tmp->replace write.

Usage:
    python scripts/update_opencode_models.py            # catalog -> apply
    python scripts/update_opencode_models.py --dry-run   # show change, no write
    python scripts/update_opencode_models.py --print     # print free ids, exit
    python scripts/update_opencode_models.py --verify     # +chat-check (see 3)
    python scripts/update_opencode_models.py --settings <path>

Endpoint (OpenCode Zen relay, anonymous catalog):
    https://opencode.ai/zen/v1/models
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

MODELS_URL = "https://opencode.ai/zen/v1/models"
API_BASE = "https://opencode.ai/zen/v1"
ENTRY_ID = "llm-pi-ai"
PROVIDER_NAME = "opencode_free"
DISPLAY_NAME = "OpenCode Free"
API_KEY_ENV = "OPENCODE_ZEN_API_KEY"
SETTINGS_DEFAULT = Path.home() / ".dsh" / "profiles" / "desktop" / "cordis.patch.yml"
UA = "Mozilla/5.0"

ENTRY_LINE = f"- id: {ENTRY_ID}"          # array item at indent 0
PROVIDERS_LINE = "    providers:"          # 4 spaces, inside the entry
PROVIDER_LINE = f"      {PROVIDER_NAME}:"  # 6 spaces: provider map key
MODELS_LINE = "        models:"            # 8 spaces: provider field
MODEL_ITEM_RE = re.compile(r"^          - id: .*$")  # 10 spaces: list item


def _require_yaml():
    try:
        import yaml
    except ImportError:
        raise RuntimeError(
            "PyYAML is required to patch the profile safely — pip install pyyaml"
        )
    return yaml


def fetch_free_models(timeout: int = 20) -> list[str]:
    """Sorted free-tier model ids from the OpenCode Zen relay."""
    req = urllib.request.Request(
        MODELS_URL, headers={"User-Agent": UA, "Accept": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.load(resp)
    ids = [m.get("id") for m in payload.get("data", []) if isinstance(m, dict)]
    free = sorted(i for i in ids if i and i.endswith("-free"))
    if not free:
        raise RuntimeError(
            f"No `-free` models found in {MODELS_URL} — refusing to touch the config"
        )
    return free


def _read_api_key() -> str:
    """Read OPENCODE_ZEN_API_KEY from ~/.dsh/.env, fallback 'public'."""
    env_path = Path.home() / ".dsh" / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENCODE_ZEN_API_KEY="):
                return line.strip().split("=", 1)[1]
    return "public"


def _verify_model(model: str, api_key: str, timeout: int = 25) -> bool:
    """True if a minimal chat completion returns HTTP 200."""
    try:
        from curl_cffi import requests
    except ImportError:
        raise RuntimeError(
            "curl_cffi is required for --verify — pip install curl_cffi "
            "(or run without --verify)"
        )
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
    }
    try:
        r = requests.post(
            f"{API_BASE}/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {api_key}"},
            impersonate="chrome",
            timeout=timeout,
        )
        return r.status_code == 200
    except Exception:
        return False


def verify_models(models: list[str], timeout: int = 90) -> list[str]:
    """Keep only models answering 200 to a real chat request."""
    api_key = _read_api_key()
    print(
        f"[opencode] verifying {len(models)} models via chat request ...",
        file=sys.stderr,
    )
    verified: list[str] = []
    for model in models:
        print(f"  {model} ... ", end="", file=sys.stderr, flush=True)
        if _verify_model(model, api_key):
            verified.append(model)
            print("200 OK", file=sys.stderr)
        else:
            print("no", file=sys.stderr)
    if not verified:
        raise RuntimeError(
            "No model answered 200 — since 2026-10-22 the free lane is CLI-gated "
            "(403 FreeTierError from any third-party client), so verification "
            "cannot work from here. Run without --verify."
        )
    return verified


def _find_entry_range(lines: list[str]) -> tuple[int, int]:
    """Line range [start, end) of the llm-pi-ai entry in the patch array."""
    start = None
    for i, ln in enumerate(lines):
        if ln == ENTRY_LINE:
            start = i
            break
    if start is None:
        raise RuntimeError(f"no `{ENTRY_LINE}` entry in the profile patch")
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if lines[i].startswith("- id:"):
            end = i
            break
    return start, end


def _find_provider_block(
    lines: list[str], entry_start: int, entry_end: int
) -> tuple[int, int, int, int] | None:
    """Locate opencode_free inside the entry.

    Returns (provider_line, models_line, items_end, block_end) where
    [models_line + 1, items_end) is the exact range of current model items,
    or None when the provider block does not exist yet.
    """
    prov = None
    for i in range(entry_start, entry_end):
        if lines[i] == PROVIDER_LINE:
            prov = i
            break
    if prov is None:
        return None
    # Block fields sit at indent >= 8; the first non-empty line with a smaller
    # indent (the next 6-space provider key, or the entry's next item) ends it.
    block_end = prov + 1
    while block_end < entry_end:
        ln = lines[block_end]
        if ln.strip() and (len(ln) - len(ln.lstrip())) < 8:
            break
        block_end += 1
    models_line = None
    for i in range(prov + 1, block_end):
        if lines[i] == MODELS_LINE:
            models_line = i
            break
    if models_line is None:
        raise RuntimeError(
            f"`{PROVIDER_NAME}` block exists but has no `models:` field — "
            "edit it by hand before running this script"
        )
    # Items are exactly the `- id:` lines at indent 10; stop at the first
    # non-item line so any provider fields that might follow `models:` stay.
    items_end = models_line + 1
    while items_end < block_end and MODEL_ITEM_RE.match(lines[items_end]):
        items_end += 1
    return prov, models_line, items_end, block_end


def _build_provider_block(models: list[str]) -> list[str]:
    """Full opencode_free block for the create path (6/8/10-space indents)."""
    lines = [
        PROVIDER_LINE,
        f"        displayName: {DISPLAY_NAME}",
        f"        apiKeyEnv: {API_KEY_ENV}",
        "        api: openai-completions",
        f"        baseURL: {API_BASE}",
        MODELS_LINE,
    ]
    lines += [f"          - id: {m}" for m in models]
    return lines


def upsert_opencode_free(text: str, models: list[str]) -> tuple[str, bool]:
    """Replace opencode_free's model items; everything else stays identical.

    Returns (new_text, changed). Creates the block after `    providers:`
    when missing. Raises RuntimeError on any structural surprise.
    """
    lines = text.split("\n")
    entry_start, entry_end = _find_entry_range(lines)
    found = _find_provider_block(lines, entry_start, entry_end)

    if found is None:
        insert_at = None
        for i in range(entry_start, entry_end):
            if lines[i] == PROVIDERS_LINE:
                insert_at = i + 1
                break
        if insert_at is None:
            raise RuntimeError(
                f"entry `{ENTRY_ID}` has no `{PROVIDERS_LINE.strip()}` line — "
                "edit it by hand before running this script"
            )
        new_lines = (
            lines[:insert_at] + _build_provider_block(models) + lines[insert_at:]
        )
        return "\n".join(new_lines), True

    _, models_line, items_end, _ = found
    old_items = lines[models_line + 1 : items_end]
    new_items = [f"          - id: {m}" for m in models]
    if old_items == new_items:
        return text, False
    new_lines = lines[: models_line + 1] + new_items + lines[items_end:]
    return "\n".join(new_lines), True


def _entry_of(doc: list, entry_id: str):
    for e in doc:
        if isinstance(e, dict) and e.get("id") == entry_id:
            return e
    raise RuntimeError(f"entry `{entry_id}` lost after patch")


def validate_patch(old_doc: list, new_text: str, models: list[str]) -> None:
    """Refuse the write unless the patch is provably safe.

    - new text must parse to a YAML array of the same length;
    - entry ids must be unchanged and in the same order;
    - update path (block exists): only opencode_free.models may differ;
    - create path (block absent): nothing except the new provider block may
      differ, and the inserted block must be exactly the expected one;
    - opencode_free.models must equal the fetched list.
    """
    yaml = _require_yaml()
    new_doc = yaml.safe_load(new_text)
    if not isinstance(new_doc, list) or len(new_doc) != len(old_doc):
        raise RuntimeError("refusing to write: entry count changed")
    for old_e, new_e in zip(old_doc, new_doc):
        if not isinstance(new_e, dict) or old_e.get("id") != new_e.get("id"):
            raise RuntimeError("refusing to write: entry ids changed")

    old_entry = _entry_of(old_doc, ENTRY_ID)
    new_entry = _entry_of(new_doc, ENTRY_ID)
    old_prov = old_entry["config"]["providers"]
    new_prov = new_entry["config"]["providers"]

    if PROVIDER_NAME in old_prov:
        # Update: compare deep copies with opencode_free.models masked out.
        a, b = copy.deepcopy(old_doc), copy.deepcopy(new_doc)
        for d in (a, b):
            _entry_of(d, ENTRY_ID)["config"]["providers"][PROVIDER_NAME]["models"] = "<stripped>"
        if a != b:
            raise RuntimeError(
                "refusing to write: something outside opencode_free.models changed"
            )
    else:
        # Create: the new document minus the inserted provider must equal the
        # old one, and the inserted block must match the expected shape.
        b = copy.deepcopy(new_doc)
        _entry_of(b, ENTRY_ID)["config"]["providers"].pop(PROVIDER_NAME)
        if old_doc != b:
            raise RuntimeError(
                "refusing to write: something besides the new provider changed"
            )
        expected_provider = {
            "displayName": DISPLAY_NAME,
            "apiKeyEnv": API_KEY_ENV,
            "api": "openai-completions",
            "baseURL": API_BASE,
            "models": [{"id": m} for m in models],
        }
        if new_prov[PROVIDER_NAME] != expected_provider:
            raise RuntimeError(
                "refusing to write: inserted provider block mismatch"
            )

    got = [m["id"] for m in new_prov[PROVIDER_NAME]["models"]]
    if got != models:
        raise RuntimeError(
            f"refusing to write: models mismatch (got {got}, expected {models})"
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
    )
    ap.add_argument("--dry-run", action="store_true", help="show what would change")
    ap.add_argument("--print", dest="print_only", action="store_true",
                    help="print free model ids and exit")
    ap.add_argument("--verify", action="store_true",
                    help="chat-verify each model (200 only). Since the free "
                         "lane is CLI-gated this yields an empty list — "
                         "only use it if the gate is lifted")
    ap.add_argument("--settings", type=Path, default=SETTINGS_DEFAULT,
                    help=f"path to cordis.patch.yml (default: {SETTINGS_DEFAULT})")
    args = ap.parse_args()

    print(f"[opencode] fetching {MODELS_URL} ...", file=sys.stderr)
    models = fetch_free_models()
    if args.verify:
        models = verify_models(models)
    print(f"[opencode] {len(models)} free models: {', '.join(models)}")

    if args.print_only:
        return 0

    if not args.settings.exists():
        print(f"[opencode] ERROR: {args.settings} not found", file=sys.stderr)
        return 1

    # Read bytes to preserve CRLF/BOM exactly; work on \n internally.
    raw = args.settings.read_bytes()
    has_crlf = b"\r\n" in raw
    text = raw.decode("utf-8")
    if has_crlf:
        text = text.replace("\r\n", "\n")

    yaml = _require_yaml()
    old_doc = yaml.safe_load(text)  # original must already be valid
    if not isinstance(old_doc, list):
        raise RuntimeError(f"{args.settings} is not a patch array — wrong file?")

    new_text, changed = upsert_opencode_free(text, models)
    if not changed:
        print("[opencode] opencode_free models already up to date — nothing to do.")
        return 0

    validate_patch(old_doc, new_text, models)

    if args.dry_run:
        print("[opencode] DRY RUN — would set opencode_free.models to:")
        for m in models:
            print(f"  - {m}")
        return 0

    out_bytes = new_text.encode("utf-8")
    if has_crlf:
        out_bytes = new_text.replace("\n", "\r\n").encode("utf-8")

    backup = args.settings.with_name(
        args.settings.name + f".pre-opencode-{datetime.now():%Y%m%d-%H%M%S}"
    )
    shutil.copy2(args.settings, backup)
    # Sibling temp file + os.replace: atomic on Windows, so a crash mid-write
    # cannot leave the profile truncated.
    tmp = args.settings.with_name(args.settings.name + ".tmp")
    tmp.write_bytes(out_bytes)
    os.replace(tmp, args.settings)
    print(f"[opencode] backup: {backup}")
    print(f"[opencode] wrote {len(models)} models into {PROVIDER_NAME}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

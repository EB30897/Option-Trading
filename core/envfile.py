"""
Minimal `.env` loader (no dependency): KEY=VALUE lines, # comments, optional quotes,
optional leading `export`. Values already set in the real environment always win,
so a key typed in the terminal overrides the file.

The project's `.env` is git-ignored: keys stay on your machine.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def parse_env(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        key, val = m.group(1), m.group(2)
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()  # trailing comment on an unquoted value
        out[key] = val
    return out


def load_env_file(path: Path) -> list[str]:
    """Load ``path`` into os.environ without overriding existing values. Returns keys set."""
    if not path.is_file():
        return []
    loaded = []
    for key, val in parse_env(path.read_text(encoding="utf-8-sig")).items():
        if key not in os.environ and val:
            os.environ[key] = val
            loaded.append(key)
    return loaded

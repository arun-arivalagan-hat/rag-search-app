"""Step 13f: read ``data/sources.json``, the list of external sources to sync.

The file holds no secrets (a token is named by an environment variable, never written here), so
it is safe to keep in git. Example: ``data/sources.example.json``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag_lab.sources.base import NAME_PATTERN


class ConfigError(ValueError):
    """The sources file is wrong; the message says which entry and why."""


@dataclass(frozen=True)
class SourceSpec:
    name: str
    type: str
    options: dict[str, Any] = field(default_factory=dict)       # everything else in the entry


def read_specs(path: Path) -> list[SourceSpec]:
    """Parse the file. A missing file means "no external sources", not an error."""
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path.name} is not valid JSON: {exc}") from exc
    entries = raw.get("sources") if isinstance(raw, dict) else None
    if not isinstance(entries, list):
        raise ConfigError(f'{path.name} must look like {{"sources": [ ... ]}}')
    specs: list[SourceSpec] = []
    for position, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise ConfigError(f"source #{position} must be an object")
        name, kind = entry.get("name"), entry.get("type")
        if not isinstance(name, str) or not NAME_PATTERN.match(name):
            raise ConfigError(f"source #{position}: name must be 1-40 characters of a-z, 0-9, _ or - (got {name!r})")
        if not isinstance(kind, str):
            raise ConfigError(f"source '{name}': type is required")
        if any(s.name == name for s in specs):
            raise ConfigError(f"source name '{name}' is used twice")
        specs.append(SourceSpec(name, kind, {k: v for k, v in entry.items() if k not in ("name", "type")}))
    return specs

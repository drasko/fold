"""Configuration helpers shared by the trainers and the run queue; no torch import."""

from __future__ import annotations

from typing import Any

import yaml


def apply_overrides(cfg: dict[str, Any], sets: list[str]) -> dict[str, Any]:
    """Apply `a.b.c=value` overrides in place; values are parsed as YAML."""
    for s in sets:
        key, val = s.split("=", 1)
        node = cfg
        *path, last = key.split(".")
        for p in path:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(val)
    return cfg

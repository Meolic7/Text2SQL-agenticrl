"""YAML config loading with `inherit`, `${a.b}` interpolation and CLI dot-overrides.

Example:
    cfg = load_config("configs/grpo_3b.yaml", ["grpo.learning_rate=5e-6", "max_steps=10"])
    cfg["grpo"]["learning_rate"]  # 5e-06
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

from text2sql_rl.utils.paths import default_root

_VAR = re.compile(r"\$\{([^}]+)\}")


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _get(cfg: dict, dotted: str) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(f"config key not found: {dotted}")
        cur = cur[part]
    return cur


def _set(cfg: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = cfg
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


_SCI_FLOAT = re.compile(r"^[+-]?\d+(?:\.\d+)?[eE][+-]?\d+$")


def _parse_scalar(s: str) -> Any:
    if s == "":
        return ""
    if _SCI_FLOAT.match(s):
        return float(s)
    return yaml.safe_load(s)


def _interpolate(cfg: dict) -> dict:
    """Resolve ${dotted.key} and ${env:VAR} references (iteratively, max 10 passes)."""

    def resolve(node: Any, root: dict) -> Any:
        if isinstance(node, dict):
            return {k: resolve(v, root) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(v, root) for v in node]
        if isinstance(node, str):
            full = _VAR.fullmatch(node)
            if full and not full.group(1).startswith("env:"):
                return _get(root, full.group(1))  # keep the original type

            def sub(m: re.Match) -> str:
                key = m.group(1)
                if key.startswith("env:"):
                    return os.environ.get(key[4:], "")
                return str(_get(root, key))

            return _VAR.sub(sub, node)
        return node

    for _ in range(10):
        new = resolve(cfg, cfg)
        if new == cfg:
            return new
        cfg = new
    return cfg


def _load_raw(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    parent = raw.pop("inherit", None)
    if parent:
        base = _load_raw((path.parent / parent).resolve())
        raw = deep_merge(base, raw)
    return raw


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = _load_raw(Path(path))
    cfg.setdefault("root", str(default_root()))
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override must look like key=value, got {ov!r}")
        k, v = ov.split("=", 1)
        _set(cfg, k.strip(), _parse_scalar(v.strip()))
    return _interpolate(cfg)

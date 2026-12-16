"""Environment detection: Colab (Drive-backed) vs local."""

from __future__ import annotations

import os
from pathlib import Path

DRIVE_ROOT = Path("/content/drive/MyDrive/text2sql_rl")


def in_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or Path("/content").exists() and Path("/opt/colab").exists()


def default_root() -> Path:
    """Root for data/ckpt/runs/synth. Override with T2S_ROOT."""
    if env := os.environ.get("T2S_ROOT"):
        return Path(env)
    if in_colab() and DRIVE_ROOT.parent.exists():
        return DRIVE_ROOT
    return Path.cwd() / "workdir"


def ensure_dirs(root: str | Path) -> dict[str, Path]:
    root = Path(root)
    dirs = {name: root / name for name in ("data", "ckpt", "runs", "synth")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs

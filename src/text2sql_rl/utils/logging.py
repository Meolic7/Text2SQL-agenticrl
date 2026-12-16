"""Minimal logging: always write jsonl locally, optionally mirror to wandb."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any


def get_logger(name: str = "text2sql_rl") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("[%(asctime)s %(levelname)s %(name)s] %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


class JsonlLogger:
    def __init__(self, path: str | Path, use_wandb: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.use_wandb = use_wandb

    def log(self, record: dict[str, Any], step: int | None = None) -> None:
        rec = {"time": time.time(), "step": step, **record}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        if self.use_wandb:
            try:
                import wandb

                if wandb.run is not None:
                    wandb.log({k: v for k, v in record.items() if isinstance(v, (int, float))}, step=step)
            except ImportError:
                pass


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

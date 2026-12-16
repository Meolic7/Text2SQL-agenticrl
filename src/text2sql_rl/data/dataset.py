"""Unified Sample format for Spider / BIRD."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from text2sql_rl.data.download import MARKERS, find_dir_with


@dataclass
class Sample:
    id: str
    question: str
    db_id: str
    db_path: str
    gold_sql: str
    source: Literal["spider", "bird", "custom"] = "custom"
    evidence: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Sample:
        keys = cls.__dataclass_fields__.keys()
        return cls(**{k: d[k] for k in keys if k in d})


def _read_json(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_spider(data_root: str | Path, split: Literal["train", "dev"]) -> list[Sample]:
    root = find_dir_with(Path(data_root) / "spider", MARKERS["spider"], "database")
    if root is None:
        raise FileNotFoundError(f"Spider not found under {data_root}/spider; run data.download first")
    files = ["train_spider.json", "train_others.json"] if split == "train" else ["dev.json"]
    out: list[Sample] = []
    for fn in files:
        p = root / fn
        if not p.exists():
            continue
        for i, ex in enumerate(_read_json(p)):
            db_id = ex["db_id"]
            db_path = root / "database" / db_id / f"{db_id}.sqlite"
            if not db_path.exists():
                # newer spider_data.zip keeps dev/test dbs in test_database/
                alt = root / "test_database" / db_id / f"{db_id}.sqlite"
                db_path = alt if alt.exists() else db_path
            out.append(Sample(
                id=f"spider_{split}_{Path(fn).stem}_{i}",
                question=ex["question"].strip(),
                db_id=db_id,
                db_path=str(db_path),
                gold_sql=ex["query"].strip(),
                source="spider",
            ))
    return out


def load_bird(data_root: str | Path, split: Literal["train", "dev"]) -> list[Sample]:
    key = "bird_dev" if split == "dev" else "bird_train"
    db_dir_name = f"{split}_databases"
    root = find_dir_with(Path(data_root) / key, MARKERS[key], db_dir_name)
    if root is None:
        raise FileNotFoundError(f"BIRD {split} not found under {data_root}/{key}; run data.download first")
    p = root / ("dev.json" if split == "dev" else "train.json")
    out: list[Sample] = []
    for i, ex in enumerate(_read_json(p)):
        db_id = ex["db_id"]
        out.append(Sample(
            id=f"bird_{split}_{ex.get('question_id', i)}",
            question=ex["question"].strip(),
            evidence=(ex.get("evidence") or "").strip() or None,
            db_id=db_id,
            db_path=str(root / db_dir_name / db_id / f"{db_id}.sqlite"),
            gold_sql=ex["SQL"].strip(),
            source="bird",
        ))
    return out


def load_split(data_root: str | Path, name: str) -> list[Sample]:
    """name in {spider_train, spider_dev, bird_train, bird_dev} or a path to a jsonl of Sample dicts."""
    if name.endswith(".jsonl"):
        with open(name, encoding="utf-8") as f:
            return [Sample.from_dict(json.loads(line)) for line in f if line.strip()]
    ds, split = name.split("_", 1)
    if ds == "spider":
        return load_spider(data_root, split)  # type: ignore[arg-type]
    if ds == "bird":
        return load_bird(data_root, split)  # type: ignore[arg-type]
    raise ValueError(f"unknown split {name}")


def filter_existing(samples: list[Sample]) -> list[Sample]:
    return [s for s in samples if Path(s.db_path).exists()]

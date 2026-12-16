"""Execution-accuracy (EX) matching."""

from __future__ import annotations

import re
import threading
from collections import Counter
from typing import Literal

from text2sql_rl.env.executor import ExecResult, SQLiteExecutor, strip_sql

MatchMode = Literal["multiset", "set"]


def normalize_value(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        f = float(v)
        return round(f, 4) if f == f else "NaN"  # NaN-safe
    if isinstance(v, bytes):
        v = v.decode("utf-8", errors="replace")
    s = str(v).strip()
    return s


def normalize_rows(rows: list[tuple]) -> list[tuple]:
    return [tuple(normalize_value(v) for v in r) for r in rows]


def has_order_by(sql: str) -> bool:
    s = strip_sql(sql)
    # ignore ORDER BY that only appears inside a sub-query used with LIMIT? keep it simple: any top-level text
    return re.search(r"\border\s+by\b", s, re.I) is not None


def results_match(pred: list[tuple], gold: list[tuple], ordered: bool, mode: MatchMode = "multiset") -> bool:
    p, g = normalize_rows(pred), normalize_rows(gold)
    if ordered:
        return p == g
    if mode == "set":
        return set(p) == set(g)
    return Counter(p) == Counter(g)


class ExecutionMatcher:
    """Computes EX with a cache for gold results (gold SQL is executed many times during GRPO)."""

    def __init__(self, executor: SQLiteExecutor, mode: MatchMode = "multiset", respect_order: bool = True,
                 cache_size: int = 50_000):
        self.executor = executor
        self.mode = mode
        self.respect_order = respect_order
        self._cache: dict[tuple[str, str], ExecResult] = {}
        self._lock = threading.Lock()
        self.cache_size = cache_size

    def gold_result(self, db_path: str, gold_sql: str) -> ExecResult:
        key = (db_path, gold_sql)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        res = self.executor.execute(db_path, gold_sql, max_rows=None, check=False)
        with self._lock:
            if len(self._cache) >= self.cache_size:
                self._cache.clear()
            self._cache[key] = res
        return res

    def match(self, db_path: str, pred_sql: str | None, gold_sql: str) -> tuple[bool, dict]:
        if not pred_sql or not pred_sql.strip():
            return False, {"pred_error": "no prediction"}
        gold = self.gold_result(db_path, gold_sql)
        if not gold.ok:
            return False, {"gold_error": gold.error}
        pred = self.executor.execute(db_path, pred_sql, max_rows=None)
        if not pred.ok:
            return False, {"pred_error": pred.error}
        ordered = self.respect_order and has_order_by(gold_sql)
        return results_match(pred.rows, gold.rows, ordered, self.mode), {"ordered": ordered}

"""Safe, bounded SQLite execution used by both tools and the reward."""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from text2sql_rl.data.schema import open_readonly

_COMMENT = re.compile(r"(--[^\n]*)|(/\*.*?\*/)", re.S)
_ALLOWED_START = re.compile(r"^\s*(select|with)\b", re.I)
# The connection is opened with mode=ro, which is the real guard against writes. This list only blocks
# statements that could escape the sandbox or are pointless (REPLACE() / column names like "update_time"
# must keep working, so DML keywords are intentionally not listed).
_FORBIDDEN = re.compile(r"\b(attach|detach|pragma|vacuum|load_extension)\b", re.I)


@dataclass
class ExecResult:
    ok: bool
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    total_rows: int = 0
    truncated: bool = False
    error: str | None = None
    timed_out: bool = False
    elapsed_s: float = 0.0


def strip_sql(sql: str) -> str:
    sql = _COMMENT.sub(" ", sql).strip()
    # strip markdown fences and a trailing semicolon
    sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql, flags=re.I).strip()
    return sql.rstrip(";").strip()


def check_readonly(sql: str) -> str | None:
    """Return an error message if the statement is not a single read-only query."""
    s = strip_sql(sql)
    if not s:
        return "empty SQL"
    if not _ALLOWED_START.match(s):
        return "only SELECT / WITH queries are allowed"
    # Remove string literals before keyword scanning so 'drop' inside a string is fine.
    no_str = re.sub(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"", "''", s)
    if ";" in no_str:
        return "only a single statement is allowed"
    if m := _FORBIDDEN.search(no_str):
        return f"forbidden keyword: {m.group(1).upper()}"
    return None


class SQLiteExecutor:
    """Thread-safe (one connection per thread per db) read-only executor with timeout."""

    def __init__(self, timeout_s: float = 2.0, max_rows: int = 20, max_cell_chars: int = 100,
                 max_fetch_rows: int = 100_000):
        self.timeout_s = timeout_s
        self.max_rows = max_rows
        self.max_cell_chars = max_cell_chars
        self.max_fetch_rows = max_fetch_rows
        self._local = threading.local()

    def _conn(self, db_path: str) -> sqlite3.Connection:
        cache: dict[str, sqlite3.Connection] = getattr(self._local, "conns", None) or {}
        self._local.conns = cache
        if db_path not in cache:
            cache[db_path] = open_readonly(db_path)
        return cache[db_path]

    def close(self) -> None:
        for c in (getattr(self._local, "conns", None) or {}).values():
            c.close()
        self._local.conns = {}

    def execute(self, db_path: str, sql: str, max_rows: int | None = None, check: bool = True) -> ExecResult:
        """Execute and fetch at most `max_rows` rows (None -> self.max_fetch_rows, for reward)."""
        if check and (err := check_readonly(sql)):
            return ExecResult(ok=False, error=err)
        limit = self.max_fetch_rows if max_rows is None else max_rows
        conn = self._conn(db_path)
        deadline = time.monotonic() + self.timeout_s
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        t0 = time.monotonic()
        try:
            cur = conn.execute(strip_sql(sql))
            cols = [d[0] for d in (cur.description or [])]
            rows: list[tuple] = []
            total = 0
            for r in cur:
                total += 1
                if total <= limit:
                    rows.append(tuple(r))
                if total >= self.max_fetch_rows:
                    break
            return ExecResult(ok=True, columns=cols, rows=rows, total_rows=total,
                              truncated=total > len(rows), elapsed_s=time.monotonic() - t0)
        except sqlite3.OperationalError as e:
            timed_out = "interrupted" in str(e).lower()
            msg = f"query timed out after {self.timeout_s}s" if timed_out else str(e)
            return ExecResult(ok=False, error=msg, timed_out=timed_out, elapsed_s=time.monotonic() - t0)
        except (sqlite3.Error, ValueError, OverflowError) as e:
            return ExecResult(ok=False, error=f"{type(e).__name__}: {e}", elapsed_s=time.monotonic() - t0)
        finally:
            conn.set_progress_handler(None, 0)

    # ---------- formatting for the model ----------
    def _cell(self, v: Any) -> str:
        s = "NULL" if v is None else str(v)
        n = self.max_cell_chars
        return s if len(s) <= n else s[: n - 3] + "..."

    def format_result(self, res: ExecResult) -> str:
        if not res.ok:
            return f"Error: {res.error}"
        if not res.columns:
            return "Query executed. (no result columns)"
        header = " | ".join(res.columns)
        body = "\n".join(" | ".join(self._cell(v) for v in r) for r in res.rows)
        more = f"\n... ({res.total_rows} rows total, showing first {len(res.rows)})" if res.truncated else ""
        n = f"{res.total_rows}{'+' if res.total_rows >= self.max_fetch_rows else ''}"
        return f"{n} row(s)\n{header}\n{body}{more}".rstrip()

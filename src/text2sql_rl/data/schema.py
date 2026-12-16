"""Read SQLite schemas and serialize them for prompts / tool observations."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


@dataclass
class Column:
    name: str
    type: str
    pk: bool = False


@dataclass
class Table:
    name: str
    columns: list[Column] = field(default_factory=list)
    # (column, ref_table, ref_column)
    foreign_keys: list[tuple[str, str, str]] = field(default_factory=list)


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def open_readonly(db_path: str | Path) -> sqlite3.Connection:
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return conn


@lru_cache(maxsize=512)
def load_schema(db_path: str) -> tuple[Table, ...]:
    conn = open_readonly(db_path)
    try:
        names = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
            )
        ]
        tables = []
        for t in names:
            cols = [Column(name=r[1], type=(r[2] or "").upper(), pk=bool(r[5]))
                    for r in conn.execute(f"PRAGMA table_info({_q(t)})")]
            fks = [(r[3], r[2], r[4]) for r in conn.execute(f"PRAGMA foreign_key_list({_q(t)})")]
            tables.append(Table(name=t, columns=cols, foreign_keys=fks))
        return tuple(tables)
    finally:
        conn.close()


def table_names(db_path: str) -> list[str]:
    return [t.name for t in load_schema(str(db_path))]


def find_table(db_path: str, name: str) -> Table | None:
    lname = name.strip().strip('"`[]').lower()
    for t in load_schema(str(db_path)):
        if t.name.lower() == lname:
            return t
    return None


def compact_schema(db_path: str) -> str:
    """One line per table: `table(col1, col2, ...)`. Used in the initial prompt."""
    return "\n".join(f"{t.name}({', '.join(c.name for c in t.columns)})" for t in load_schema(str(db_path)))


def full_schema(db_path: str) -> str:
    """CREATE-like listing with types/PK/FK (used for SFT teacher prompts / single-turn baseline)."""
    return "\n\n".join(describe_table_text(db_path, t.name, sample_rows=0) for t in load_schema(str(db_path)))


def describe_table_text(db_path: str, name: str, sample_rows: int = 3, max_cell_chars: int = 50) -> str:
    t = find_table(db_path, name)
    if t is None:
        avail = ", ".join(table_names(db_path))
        return f"Error: table '{name}' does not exist. Available tables: {avail}"
    lines = [f"Table {t.name}:"]
    for c in t.columns:
        flag = " PRIMARY KEY" if c.pk else ""
        lines.append(f"  - {c.name} {c.type or 'ANY'}{flag}")
    for col, rt, rc in t.foreign_keys:
        lines.append(f"  FOREIGN KEY ({col}) REFERENCES {rt}({rc})")
    if sample_rows > 0:
        conn = open_readonly(db_path)
        try:
            rows = conn.execute(f"SELECT * FROM {_q(t.name)} LIMIT {int(sample_rows)}").fetchall()
        except sqlite3.Error as e:
            rows, lines = [], lines + [f"  (sample rows unavailable: {e})"]
        finally:
            conn.close()
        if rows:
            lines.append(f"  Sample rows ({' | '.join(c.name for c in t.columns)}):")
            for r in rows:
                lines.append("    " + " | ".join(_cell(v, max_cell_chars) for v in r))
    return "\n".join(lines)


def _cell(v, limit: int) -> str:
    s = "NULL" if v is None else str(v)
    return s if len(s) <= limit else s[: limit - 3] + "..."

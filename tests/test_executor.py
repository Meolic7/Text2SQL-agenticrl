"""Tests for SQLiteExecutor: readonly guard, timeout, truncation, formatting, and schema."""

from __future__ import annotations

from pathlib import Path

from text2sql_rl.data.schema import compact_schema, describe_table_text, full_schema, table_names
from text2sql_rl.env.executor import SQLiteExecutor, check_readonly


def test_schema_serialization(tiny_db: Path) -> None:
    assert table_names(str(tiny_db)) == ["singer", "concert"]
    cs = compact_schema(str(tiny_db))
    assert "singer(singer_id, name, country, age, update_time)" in cs
    assert "concert(concert_id, singer_id, title, revenue, year)" in cs

    desc = describe_table_text(str(tiny_db), "concert", sample_rows=2)
    assert "FOREIGN KEY (singer_id) REFERENCES singer(singer_id)" in desc
    assert "Sample rows" in desc
    assert "Summer Live" in desc

    assert "does not exist" in describe_table_text(str(tiny_db), "nonexistent")
    assert "Table singer:" in full_schema(str(tiny_db))


def test_readonly_checks(tiny_db: Path, executor: SQLiteExecutor) -> None:
    # Non-SELECT and forbidden commands must be blocked
    for bad in [
        "",
        "   ",
        "DELETE FROM singer",
        "INSERT INTO singer VALUES (9, 'X', 'US', 20, NULL)",
        "DROP TABLE singer",
        "PRAGMA table_info(singer)",
        "SELECT * FROM singer; DROP TABLE singer",
        "SELECT 1; SELECT 2",
        "ATTACH DATABASE ':memory:' AS m",
    ]:
        res = executor.execute(str(tiny_db), bad)
        assert not res.ok, f"expected blocked: {bad}"

    # Allowed: WITH CTE, markdown code fences, comments, column named update_time, REPLACE()
    for good in [
        "SELECT update_time, REPLACE(name, 'A', 'a') FROM singer WHERE name = 'Alice';",
        "```sql\n-- comment\nWITH s AS (SELECT * FROM singer) SELECT name FROM s WHERE age = 25\n```",
        "SELECT 'DROP TABLE singer' AS literal",
    ]:
        assert check_readonly(good) is None
        res = executor.execute(str(tiny_db), good)
        assert res.ok, f"expected ok for {good}, got {res.error}"


def test_truncation_and_formatting(tiny_db: Path) -> None:
    ex = SQLiteExecutor(timeout_s=1.0, max_rows=2, max_cell_chars=8)
    try:
        res = ex.execute(str(tiny_db), "SELECT title FROM concert ORDER BY concert_id", max_rows=2)
        assert res.ok
        assert res.total_rows == 4
        assert len(res.rows) == 2
        assert res.truncated
        text = ex.format_result(res)
        assert "4 row(s)" in text
        assert "showing first 2" in text
        assert "Summe..." in text  # cell truncated to 8 chars (5 + '...')
    finally:
        ex.close()


def test_timeout_triggers(tiny_db: Path) -> None:
    ex = SQLiteExecutor(timeout_s=0.05)
    try:
        # Heavy recursive CTE guaranteed to exceed 50ms
        slow_sql = """
        WITH RECURSIVE cnt(x) AS (
            SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 5000000
        )
        SELECT sum(x) FROM cnt
        """
        res = ex.execute(str(tiny_db), slow_sql)
        assert not res.ok
        assert res.timed_out
        assert "timed out" in (res.error or "").lower()
    finally:
        ex.close()

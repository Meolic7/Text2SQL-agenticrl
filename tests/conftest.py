"""Shared fixtures for local CPU unit tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from text2sql_rl.data.dataset import Sample
from text2sql_rl.env.executor import SQLiteExecutor

FIXTURE_DB = Path(__file__).parent / "fixtures" / "tiny.sqlite"


def build_tiny_db(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE singer (
            singer_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            country TEXT,
            age INTEGER,
            update_time TEXT
        );
        CREATE TABLE concert (
            concert_id INTEGER PRIMARY KEY,
            singer_id INTEGER,
            title TEXT,
            revenue REAL,
            year INTEGER,
            FOREIGN KEY (singer_id) REFERENCES singer(singer_id)
        );
        INSERT INTO singer VALUES
            (1, 'Alice', 'USA', 30, '2024-01-01'),
            (2, 'Bob', 'UK', 25, '2024-01-02'),
            (3, 'Chen', 'China', 30, NULL),
            (4, 'Dora', 'USA', 40, '2024-01-04');
        INSERT INTO concert VALUES
            (10, 1, 'Summer Live', 100.12345, 2023),
            (11, 1, 'Winter Live', 200.5, 2024),
            (12, 2, 'London Night', 150.0, 2024),
            (13, 3, 'Spring Gala', NULL, 2023);
        """
    )
    conn.commit()
    conn.close()
    return path


@pytest.fixture(scope="session")
def tiny_db() -> Path:
    if not FIXTURE_DB.exists():
        build_tiny_db(FIXTURE_DB)
    return FIXTURE_DB


@pytest.fixture
def executor() -> SQLiteExecutor:
    ex = SQLiteExecutor(timeout_s=1.0, max_rows=3, max_cell_chars=12)
    yield ex
    ex.close()


@pytest.fixture
def sample(tiny_db: Path) -> Sample:
    return Sample(
        id="tiny_0",
        question="What are the names of singers from USA?",
        db_id="tiny",
        db_path=str(tiny_db),
        gold_sql="SELECT name FROM singer WHERE country = 'USA'",
        source="custom",
    )

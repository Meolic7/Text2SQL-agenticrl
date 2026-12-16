"""Tests for ExecutionMatcher and composite reward."""

from __future__ import annotations

from pathlib import Path

import pytest

from text2sql_rl.env.executor import SQLiteExecutor
from text2sql_rl.reward.composite import RewardConfig, compute_reward
from text2sql_rl.reward.execution import ExecutionMatcher, results_match


def test_results_match_modes() -> None:
    # Multiset ignores row order, respects multiplicity
    assert results_match([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], ordered=False, mode="multiset")
    assert not results_match([(1, "a"), (1, "a")], [(1, "a")], ordered=False, mode="multiset")
    # Set ignores multiplicity
    assert results_match([(1, "a"), (1, "a")], [(1, "a")], ordered=False, mode="set")
    # Ordered respects exact row sequence
    assert not results_match([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], ordered=True, mode="multiset")
    assert results_match([(1, "a"), (2, "b")], [(1, "a"), (2, "b")], ordered=True, mode="multiset")
    # Float rounding + None + bool
    assert results_match([(100.12344, None)], [(100.12341, None)], ordered=False)
    assert results_match([(1,)], [(1.0,)], ordered=False)


def test_execution_matcher(tiny_db: Path, executor: SQLiteExecutor) -> None:
    matcher = ExecutionMatcher(executor, mode="multiset", respect_order=True)

    # Unordered query: different order still matches
    ok, det = matcher.match(
        str(tiny_db),
        "SELECT name FROM singer WHERE country = 'USA' ORDER BY name DESC",
        "SELECT name FROM singer WHERE country = 'USA'",
    )
    assert ok and not det["ordered"]

    # Gold has ORDER BY: reversed order fails
    ok_ord, det_ord = matcher.match(
        str(tiny_db),
        "SELECT name FROM singer ORDER BY age DESC",
        "SELECT name FROM singer ORDER BY age ASC",
    )
    assert not ok_ord and det_ord["ordered"]

    # Missing or invalid SQL returns False gracefully
    ok_none, _ = matcher.match(str(tiny_db), None, "SELECT 1")
    assert not ok_none
    ok_err, det_err = matcher.match(str(tiny_db), "SELECT nope FROM singer", "SELECT 1")
    assert not ok_err and "pred_error" in det_err


def test_composite_reward() -> None:
    cfg = RewardConfig(w_ex=1.0, w_format=0.1, turn_penalty=0.05, free_turns=4, no_submit_penalty=0.5)

    # Perfect fast solve (3 turns <= 4)
    c1 = compute_reward({"submitted": True, "num_format_errors": 0, "num_turns": 3}, ex=True, cfg=cfg)
    assert c1["total"] == pytest.approx(1.1)

    # Correct but 6 turns (2 extra) and 1 format error
    c2 = compute_reward({"submitted": True, "num_format_errors": 1, "num_turns": 6}, ex=True, cfg=cfg)
    assert c2["ex"] == pytest.approx(1.0)
    assert c2["format"] == pytest.approx(0.0)
    assert c2["turn_penalty"] == pytest.approx(-0.1)
    assert c2["total"] == pytest.approx(0.9)

    # Did not submit after 6 turns
    c3 = compute_reward({"submitted": False, "num_format_errors": 0, "num_turns": 6}, ex=False, cfg=cfg)
    assert c3["no_submit"] == pytest.approx(-0.5)
    assert c3["turn_penalty"] == pytest.approx(-0.1)
    assert c3["total"] == pytest.approx(-0.6)

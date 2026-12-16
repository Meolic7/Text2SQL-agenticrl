"""Tests for SQLAgentEnv multi-turn state machine."""

from __future__ import annotations

from text2sql_rl.data.dataset import Sample
from text2sql_rl.env.executor import SQLiteExecutor
from text2sql_rl.env.parser import format_tool_call
from text2sql_rl.env.sql_env import SQLAgentEnv


def test_happy_path_with_error_recovery(sample: Sample, executor: SQLiteExecutor) -> None:
    env = SQLAgentEnv(executor, max_turns=6)
    msgs = env.reset(sample)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert "singer(" in msgs[1]["content"]

    # Turn 1: list_tables
    r1 = env.step(format_tool_call("list_tables", {}))
    assert not r1.done
    assert "singer" in r1.observations[0]["content"]

    # Turn 2: describe_table
    r2 = env.step(format_tool_call("describe_table", {"table": "singer"}))
    assert not r2.done
    assert "Alice" in r2.observations[0]["content"]

    # Turn 3: bad SQL -> records first_exec_error=True
    r3 = env.step(format_tool_call("execute_sql", {"sql": "SELECT bad_col FROM singer"}))
    assert not r3.done
    assert "Error:" in r3.observations[0]["content"]

    # Turn 4: fixed SQL
    r4 = env.step(format_tool_call("execute_sql", {"sql": "SELECT name FROM singer WHERE country = 'USA'"}))
    assert not r4.done
    assert "Alice" in r4.observations[0]["content"] and "Dora" in r4.observations[0]["content"]

    # Turn 5: submit
    r5 = env.step(format_tool_call("submit_answer", {"sql": "SELECT name FROM singer WHERE country = 'USA'"}))
    assert r5.done
    assert r5.observations == []

    info = env.final_info()
    assert info["submitted"] is True
    assert info["truncated"] is False
    assert info["num_turns"] == 5
    assert info["num_sql_errors"] == 1
    assert info["first_exec_error"] is True
    assert info["num_format_errors"] == 0
    assert info["num_tool_calls"] == {
        "list_tables": 1,
        "describe_table": 1,
        "execute_sql": 2,
        "submit_answer": 1,
    }


def test_format_error_can_recover(sample: Sample, executor: SQLiteExecutor) -> None:
    env = SQLAgentEnv(executor, max_turns=4)
    env.reset(sample)

    # Turn 1: missing tool_call
    r1 = env.step("I think it is SELECT name FROM singer")
    assert not r1.done
    assert "Error:" in r1.observations[0]["content"]

    # Turn 2: unknown tool
    r2 = env.step(format_tool_call("drop_all", {}))
    assert not r2.done
    assert "unknown tool" in r2.observations[0]["content"]

    # Turn 3: missing required argument -> next turn is last turn
    r3 = env.step(format_tool_call("describe_table", {}))
    assert not r3.done
    assert "LAST turn" in r3.observations[0]["content"]

    # Turn 4: submit succeeds despite earlier format errors
    r4 = env.step(format_tool_call("submit_answer", {"sql": sample.gold_sql}))
    assert r4.done
    info = env.final_info()
    assert info["submitted"] is True
    assert info["num_format_errors"] == 3


def test_max_turns_truncation(sample: Sample, executor: SQLiteExecutor) -> None:
    env = SQLAgentEnv(executor, max_turns=2)
    env.reset(sample)

    r1 = env.step(format_tool_call("list_tables", {}))
    assert not r1.done
    assert "LAST turn" in r1.observations[0]["content"]

    r2 = env.step(format_tool_call("list_tables", {}))
    assert r2.done
    info = env.final_info()
    assert info["submitted"] is False
    assert info["truncated"] is True
    assert info["num_turns"] == 2

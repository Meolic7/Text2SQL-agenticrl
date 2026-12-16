"""Tests for `<tool_call>` parsing and formatting."""

from __future__ import annotations

from text2sql_rl.env.parser import format_tool_call, parse_tool_calls


def test_standard_tool_call() -> None:
    text = 'Let me check the table.\n<tool_call>\n{"name": "describe_table", "arguments": {"table": "singer"}}\n</tool_call>'
    res = parse_tool_calls(text)
    assert res.error is None
    assert len(res.calls) == 1
    assert res.first.name == "describe_table"
    assert res.first.arguments == {"table": "singer"}


def test_roundtrip_format_tool_call() -> None:
    s = format_tool_call("execute_sql", {"sql": "SELECT count(*) FROM singer"})
    res = parse_tool_calls(s)
    assert res.error is None
    assert res.first.name == "execute_sql"
    assert res.first.arguments == {"sql": "SELECT count(*) FROM singer"}


def test_raw_newline_inside_json_string() -> None:
    text = '<tool_call>{"name": "execute_sql", "arguments": {"sql": "SELECT *\nFROM singer"}}</tool_call>'
    res = parse_tool_calls(text)
    assert res.error is None
    assert res.first.name == "execute_sql"
    assert "SELECT *" in res.first.arguments["sql"]


def test_multiple_tool_calls() -> None:
    text = (
        '<tool_call>{"name": "list_tables", "arguments": {}}</tool_call>\n'
        '<tool_call>{"name": "describe_table", "arguments": {"table": "singer"}}</tool_call>'
    )
    res = parse_tool_calls(text)
    assert res.error is None
    assert len(res.calls) == 2
    assert [c.name for c in res.calls] == ["list_tables", "describe_table"]


def test_error_cases() -> None:
    assert parse_tool_calls("SELECT * FROM singer").error is not None
    assert parse_tool_calls("<tool_call>   </tool_call>").error is not None
    assert parse_tool_calls("<tool_call>{bad json</tool_call>").error is not None
    assert parse_tool_calls('<tool_call>{"arguments": {}}</tool_call>').error is not None
    assert parse_tool_calls('<tool_call>{"name": "x", "arguments": [1, 2]}</tool_call>').error is not None

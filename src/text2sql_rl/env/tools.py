"""Tool specs (OpenAI/Qwen function format) and their implementations."""

from __future__ import annotations

from text2sql_rl.data.schema import describe_table_text, table_names
from text2sql_rl.env.executor import SQLiteExecutor

TOOL_SPECS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "list_tables",
            "description": "List all table names in the database.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_table",
            "description": "Show columns, types, primary/foreign keys and a few sample rows of a table.",
            "parameters": {
                "type": "object",
                "properties": {"table": {"type": "string", "description": "Table name"}},
                "required": ["table"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_sql",
            "description": "Execute a read-only SQLite query and return (up to 20) result rows or the error message. "
                           "Use it to test and debug your query before submitting.",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string", "description": "A single SQLite SELECT query"}},
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit the final SQL query that answers the question. This ends the episode.",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string", "description": "The final SQLite query"}},
                "required": ["sql"],
            },
        },
    },
]

TOOL_NAMES = {t["function"]["name"] for t in TOOL_SPECS}
REQUIRED_ARGS = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in TOOL_SPECS}


class ToolBox:
    def __init__(self, executor: SQLiteExecutor, sample_rows: int = 3):
        self.executor = executor
        self.sample_rows = sample_rows

    def validate(self, name: str, args: dict) -> str | None:
        if name not in TOOL_NAMES:
            return f"unknown tool '{name}'. Available tools: {', '.join(sorted(TOOL_NAMES))}"
        missing = [a for a in REQUIRED_ARGS[name] if not isinstance(args.get(a), str) or not args[a].strip()]
        if missing:
            return f"tool '{name}' requires string argument(s): {', '.join(missing)}"
        return None

    def run(self, name: str, args: dict, db_path: str) -> tuple[str, dict]:
        """Execute a non-terminal tool. Returns (observation_text, info)."""
        if name == "list_tables":
            return "Tables: " + ", ".join(table_names(db_path)), {}
        if name == "describe_table":
            text = describe_table_text(db_path, args["table"], sample_rows=self.sample_rows)
            return text, {"error": text.startswith("Error")}
        if name == "execute_sql":
            res = self.executor.execute(db_path, args["sql"], max_rows=self.executor.max_rows)
            return self.executor.format_result(res), {"error": not res.ok, "timed_out": res.timed_out}
        raise ValueError(f"tool {name} is not executable here")

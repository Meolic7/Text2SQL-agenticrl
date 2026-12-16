"""Prompt construction. Tool descriptions are NOT inlined here: they are injected by the chat template
(`tokenizer.apply_chat_template(messages, tools=TOOL_SPECS)`), so SFT / GRPO / eval all render identically."""

from __future__ import annotations

from text2sql_rl.data.dataset import Sample
from text2sql_rl.data.schema import compact_schema, full_schema

SYSTEM_PROMPT = """You are an expert SQLite data analyst. Your job is to answer the user's question about a database by writing one SQLite query.

You interact with the database through tools. In every turn: think briefly (1-2 sentences), then call EXACTLY ONE tool and stop.
Recommended workflow:
1. Inspect relevant tables with describe_table (column names, types, keys, sample values).
2. Draft a query and run it with execute_sql; read the result or error carefully and fix the query if needed.
3. When the result answers the question, call submit_answer with the final SQL.

Tool call format (REQUIRED):
Always wrap your tool call in <tool_call> and </tool_call> XML tags (do NOT use ```json markdown fences). Example:
<tool_call>
{{"name": "describe_table", "arguments": {{"table": "singer"}}}}
</tool_call>

Rules:
- Only read-only SQLite (SELECT / WITH) is allowed.
- Select only the columns the question asks for, in the asked order.
- You have at most {max_turns} turns. You MUST call submit_answer before running out of turns."""


def user_prompt(sample: Sample, schema_mode: str = "compact") -> str:
    schema = compact_schema(sample.db_path) if schema_mode == "compact" else full_schema(sample.db_path)
    parts = [f"Database: {sample.db_id}", f"Tables:\n{schema}"]
    if sample.evidence:
        parts.append(f"External knowledge: {sample.evidence}")
    parts.append(f"Question: {sample.question}")
    return "\n\n".join(parts)


def initial_messages(sample: Sample, max_turns: int, schema_mode: str = "compact") -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(max_turns=max_turns)},
        {"role": "user", "content": user_prompt(sample, schema_mode)},
    ]


SINGLE_TURN_SYSTEM = (
    "You are an expert SQLite data analyst. Given the database schema and a question, write one SQLite query "
    "that answers it. Output only the SQL inside a ```sql code block."
)


def single_turn_messages(sample: Sample) -> list[dict]:
    """Baseline (non-agentic) prompt with the full schema."""
    return [
        {"role": "system", "content": SINGLE_TURN_SYSTEM},
        {"role": "user", "content": user_prompt(sample, schema_mode="full")},
    ]

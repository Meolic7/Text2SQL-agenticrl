"""Parse Qwen-style `<tool_call>{json}</tool_call>` blocks from assistant text."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParseResult:
    calls: list[ToolCall]
    error: str | None = None  # set when the text contains a malformed / missing call

    @property
    def first(self) -> ToolCall | None:
        return self.calls[0] if self.calls else None


def _loads_lenient(s: str) -> Any:
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # common failure: raw newlines inside the "sql" string
        return json.loads(s.replace("\r", " ").replace("\n", " "))


def parse_tool_calls(text: str) -> ParseResult:
    blocks = _BLOCK.findall(text or "")
    if not blocks:
        return ParseResult(calls=[], error="no <tool_call> found")
    calls: list[ToolCall] = []
    for raw in blocks:
        if not raw.strip():
            return ParseResult(calls=calls, error="empty <tool_call>")
        try:
            obj = _loads_lenient(raw)
        except json.JSONDecodeError as e:
            return ParseResult(calls=calls, error=f"invalid JSON in <tool_call>: {e.msg}")
        if not isinstance(obj, dict) or "name" not in obj:
            return ParseResult(calls=calls, error='tool call must be a JSON object with "name" and "arguments"')
        args = obj.get("arguments", obj.get("parameters", {})) or {}
        if isinstance(args, str):
            try:
                args = _loads_lenient(args)
            except json.JSONDecodeError:
                return ParseResult(calls=calls, error="arguments is not valid JSON")
        if not isinstance(args, dict):
            return ParseResult(calls=calls, error="arguments must be a JSON object")
        calls.append(ToolCall(name=str(obj["name"]), arguments=args))
    return ParseResult(calls=calls)


def format_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """Inverse of parse (used to build SFT targets)."""
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "\n</tool_call>"

"""Multi-turn Text2SQL environment (CPU only, framework agnostic)."""

from __future__ import annotations

from dataclasses import dataclass, field

from text2sql_rl.data.dataset import Sample
from text2sql_rl.env.executor import SQLiteExecutor
from text2sql_rl.env.parser import parse_tool_calls
from text2sql_rl.env.tools import ToolBox
from text2sql_rl.rollout.prompts import initial_messages


@dataclass
class StepResult:
    observations: list[dict]  # messages to append after the assistant message
    done: bool
    info: dict = field(default_factory=dict)


@dataclass
class EnvStats:
    num_turns: int = 0
    num_tool_calls: dict = field(default_factory=dict)
    num_format_errors: int = 0
    num_sql_errors: int = 0
    num_timeouts: int = 0
    submitted: bool = False
    submitted_sql: str | None = None
    truncated: bool = False  # ran out of turns / tokens without submitting
    first_exec_error: bool | None = None  # was the first execute_sql an error? (for repair-rate metric)


class SQLAgentEnv:
    def __init__(self, executor: SQLiteExecutor, max_turns: int = 6, sample_rows: int = 3,
                 max_obs_chars: int = 2000, schema_mode: str = "compact"):
        self.executor = executor
        self.tools = ToolBox(executor, sample_rows=sample_rows)
        self.max_turns = max_turns
        self.max_obs_chars = max_obs_chars
        self.schema_mode = schema_mode
        self.sample: Sample | None = None
        self.messages: list[dict] = []
        self.stats = EnvStats()
        self.done = False

    # ------------------------------------------------------------------
    def reset(self, sample: Sample) -> list[dict]:
        self.sample = sample
        self.stats = EnvStats()
        self.done = False
        self.messages = initial_messages(sample, self.max_turns, self.schema_mode)
        return list(self.messages)

    def _obs(self, text: str) -> dict:
        if len(text) > self.max_obs_chars:
            text = text[: self.max_obs_chars] + "\n... (output truncated)"
        turns_left = self.max_turns - self.stats.num_turns
        if turns_left == 1:
            text += "\n\n[Note: this is your LAST turn. You must call submit_answer now.]"
        return {"role": "tool", "content": text}

    def step(self, assistant_text: str) -> StepResult:
        assert self.sample is not None and not self.done, "call reset() first / episode already done"
        st = self.stats
        st.num_turns += 1
        self.messages.append({"role": "assistant", "content": assistant_text})

        parsed = parse_tool_calls(assistant_text)
        call = parsed.first
        err = parsed.error
        if call is not None and len(parsed.calls) > 1:
            err = "call exactly one tool per turn (only the first call was executed)"
        if call is not None and (verr := self.tools.validate(call.name, call.arguments)):
            err, call = verr, None

        info: dict = {}
        if err:
            st.num_format_errors += 1
            info["format_error"] = err

        if call is not None:
            st.num_tool_calls[call.name] = st.num_tool_calls.get(call.name, 0) + 1
            if call.name == "submit_answer":
                st.submitted = True
                st.submitted_sql = call.arguments["sql"]
                self.done = True
                return StepResult(observations=[], done=True, info=info)
            text, tinfo = self.tools.run(call.name, call.arguments, self.sample.db_path)
            if call.name == "execute_sql":
                if st.first_exec_error is None:
                    st.first_exec_error = bool(tinfo.get("error"))
                st.num_sql_errors += int(bool(tinfo.get("error")))
                st.num_timeouts += int(bool(tinfo.get("timed_out")))
            if err:  # multiple calls: still report the warning
                text = f"{text}\n\n[Warning: {err}]"
        else:
            text = f"Error: {err}. Respond with exactly one <tool_call>{{\"name\": ..., \"arguments\": {{...}}}}</tool_call>."

        if st.num_turns >= self.max_turns:
            st.truncated = True
            self.done = True
            return StepResult(observations=[], done=True, info=info)

        obs = [self._obs(text)]
        self.messages.extend(obs)
        return StepResult(observations=obs, done=False, info=info)

    def force_stop(self) -> None:
        """Called by the rollout loop when the token budget is exhausted."""
        if not self.done:
            self.stats.truncated = True
            self.done = True

    def final_info(self) -> dict:
        st = self.stats
        return {
            "num_turns": st.num_turns,
            "num_tool_calls": dict(st.num_tool_calls),
            "num_format_errors": st.num_format_errors,
            "num_sql_errors": st.num_sql_errors,
            "num_timeouts": st.num_timeouts,
            "submitted": st.submitted,
            "submitted_sql": st.submitted_sql,
            "truncated": st.truncated,
            "first_exec_error": st.first_exec_error,
        }

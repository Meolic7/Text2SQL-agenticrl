"""Build executor / env / matcher from config so all entry points stay consistent."""

from __future__ import annotations

from collections.abc import Callable

from text2sql_rl.env.executor import SQLiteExecutor
from text2sql_rl.env.sql_env import SQLAgentEnv
from text2sql_rl.reward.composite import RewardConfig
from text2sql_rl.reward.execution import ExecutionMatcher


def make_executor(cfg: dict) -> SQLiteExecutor:
    e = cfg["env"]
    return SQLiteExecutor(timeout_s=e["sql_timeout_s"], max_rows=e["max_rows"], max_cell_chars=e["max_cell_chars"])


def make_env_factory(cfg: dict, executor: SQLiteExecutor) -> Callable[[], SQLAgentEnv]:
    e = cfg["env"]

    def factory() -> SQLAgentEnv:
        return SQLAgentEnv(executor, max_turns=e["max_turns"], sample_rows=e["sample_rows"],
                           max_obs_chars=e["max_obs_chars"], schema_mode=e["schema_mode"])

    return factory


def make_matcher(cfg: dict, executor: SQLiteExecutor, mode: str | None = None) -> ExecutionMatcher:
    # reward EX uses its own (longer) timeout so slow-but-correct gold queries are not marked wrong
    ex_exec = SQLiteExecutor(timeout_s=cfg["reward"].get("ex_timeout_s", 10.0), max_rows=executor.max_rows)
    return ExecutionMatcher(ex_exec, mode=mode or cfg["reward"].get("ex_mode", "multiset"))


def make_reward_cfg(cfg: dict) -> RewardConfig:
    return RewardConfig.from_dict(cfg["reward"])

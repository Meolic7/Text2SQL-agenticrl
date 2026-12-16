"""Composite reward:  R = w_ex*EX + w_format*FORMAT_OK - turn_penalty*max(0, turns-free_turns) - no_submit_penalty*NOT_SUBMITTED"""

from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass
class RewardConfig:
    w_ex: float = 1.0
    w_format: float = 0.1
    turn_penalty: float = 0.05
    free_turns: int = 4
    no_submit_penalty: float = 0.5

    @classmethod
    def from_dict(cls, d: dict | None) -> RewardConfig:
        d = d or {}
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


def compute_reward(info: dict, ex: bool, cfg: RewardConfig) -> dict[str, float]:
    """`info` is SQLAgentEnv.final_info(). Returns every component plus `total` (all logged)."""
    submitted = bool(info.get("submitted"))
    format_ok = submitted and info.get("num_format_errors", 0) == 0
    extra_turns = max(0, int(info.get("num_turns", 0)) - cfg.free_turns)
    comp = {
        "ex": cfg.w_ex * float(ex),
        "format": cfg.w_format * float(format_ok),
        "turn_penalty": -cfg.turn_penalty * extra_turns,
        "no_submit": -cfg.no_submit_penalty * float(not submitted),
    }
    comp["total"] = sum(comp.values())
    return comp

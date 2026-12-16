"""Glue between run_agent_batch and TRL's GRPOTrainer (`rollout_func`).

TRL contract (TRL >= 0.24, verify in P1):
    rollout_func(prompts: list[str], trainer) -> dict with
        prompt_ids, completion_ids, logprobs   (required, per completion)
        env_mask                               (optional, 1 = policy token, 0 = environment token)
        any extra key                          (forwarded to reward functions as **kwargs)

Everything TRL-version specific is isolated in this file.
"""

from __future__ import annotations

from collections.abc import Callable

from text2sql_rl.data.dataset import Sample
from text2sql_rl.env.sql_env import SQLAgentEnv
from text2sql_rl.reward.composite import RewardConfig, compute_reward
from text2sql_rl.reward.execution import ExecutionMatcher
from text2sql_rl.rollout.agent_loop import ChatFormatter, Trajectory, run_agent_batch
from text2sql_rl.rollout.engines import VLLMEngine
from text2sql_rl.utils.logging import JsonlLogger, get_logger

log = get_logger("trl_adapter")


def prompt_key(p) -> str:
    """Dataset `prompt` column holds the sample id (string). Handle conversational form defensively."""
    if isinstance(p, list):
        p = p[-1]["content"] if p else ""
    return str(p).strip()


def score_trajectories(trajs: list[Trajectory], matcher: ExecutionMatcher, rcfg: RewardConfig) -> list[dict]:
    out = []
    for t in trajs:
        ex, ex_info = matcher.match(t.sample.db_path, t.info.get("submitted_sql"), t.sample.gold_sql)
        comp = compute_reward(t.info, ex, rcfg)
        t.info["ex"] = bool(ex)
        t.info["ex_detail"] = ex_info
        t.info["reward"] = comp
        out.append(comp)
    return out


class TRLRolloutAdapter:
    def __init__(self, lookup: dict[str, Sample], make_env: Callable[[], SQLAgentEnv], formatter: ChatFormatter,
                 matcher: ExecutionMatcher, reward_cfg: RewardConfig, max_completion_tokens: int,
                 max_tokens_per_turn: int, temperature: float = 1.0, top_p: float = 1.0,
                 manage_sleep: bool = False, sample_logger: JsonlLogger | None = None, log_every: int = 10):
        self.lookup = lookup
        self.make_env = make_env
        self.fmt = formatter
        self.matcher = matcher
        self.rcfg = reward_cfg
        self.max_completion_tokens = max_completion_tokens
        self.max_tokens_per_turn = max_tokens_per_turn
        self.temperature = temperature
        self.top_p = top_p
        self.manage_sleep = manage_sleep
        self.sample_logger = sample_logger
        self.log_every = log_every
        self._calls = 0
        self._last_synced_step = -1

    # -- TRL internals (supports both TRL <=0.25 trainer.llm and TRL >=0.26 trainer.vllm_generation.llm) --
    @staticmethod
    def _get_llm(trainer):
        for obj in (trainer, getattr(trainer, "vllm_generation", None)):
            if obj is not None and (llm := getattr(obj, "llm", None)) is not None:
                return llm
        for val in vars(trainer).values():
            if (llm := getattr(val, "llm", None)) is not None:
                return llm
            if hasattr(val, "generate") and hasattr(val, "llm_engine"):
                return val
        attrs = {k: type(v).__name__ for k, v in vars(trainer).items() if "llm" in k.lower()}
        raise RuntimeError(
            f"vLLM instance not found on trainer (attrs={attrs}): "
            "set use_vllm=True and vllm_mode='colocate' in GRPOConfig"
        )

    def _maybe_sync_weights(self, trainer) -> None:
        step = trainer.state.global_step
        if self._last_synced_step == step:
            return
        vgen = getattr(trainer, "vllm_generation", None)
        if vgen is not None and hasattr(vgen, "sync_weights"):
            # Always sync at step 0 too so a pre-loaded SFT LoRA (grpo_init_adapter) reaches vLLM.
            vgen.sync_weights()
            self._last_synced_step = step
            return
        if hasattr(trainer, "_move_model_to_vllm"):
            trainer._move_model_to_vllm()
            trainer._last_loaded_step = step
            self._last_synced_step = step

    def __call__(self, prompts: list, trainer) -> dict:
        llm = self._get_llm(trainer)
        sleep_enabled = self.manage_sleep or bool(getattr(trainer.args, "vllm_enable_sleep_mode", False))
        woke_here = False
        if sleep_enabled and hasattr(llm, "wake_up"):
            is_asleep = getattr(llm, "is_sleeping", None)
            if is_asleep is None or is_asleep():
                llm.wake_up()
                woke_here = True
        self._maybe_sync_weights(trainer)

        samples = [self.lookup[prompt_key(p)] for p in prompts]
        engine = VLLMEngine(llm, self.fmt, temperature=self.temperature, top_p=self.top_p, want_logprobs=True)
        trajs = run_agent_batch(samples, self.make_env, engine, formatter=self.fmt,
                                max_completion_tokens=self.max_completion_tokens,
                                max_tokens_per_turn=self.max_tokens_per_turn)
        if woke_here and hasattr(llm, "sleep"):
            llm.sleep(level=1)

        comps = score_trajectories(trajs, self.matcher, self.rcfg)
        self._calls += 1
        if self.sample_logger is not None and self._calls % self.log_every == 0:
            self.sample_logger.log({"step": trainer.state.global_step, "trajectory": trajs[0].to_record()})

        return {
            "prompt_ids": [t.prompt_ids for t in trajs],
            "completion_ids": [t.completion_ids for t in trajs],
            "logprobs": [t.completion_logprobs for t in trajs],
            "env_mask": [t.completion_mask for t in trajs],
            # forwarded to reward funcs:
            "reward_components": comps,
            "traj_info": [t.info for t in trajs],
        }


# ---------------------------------------------------------------------------
# Reward functions: one per component so TRL logs rewards/<name> separately. Weights are already applied in
# compute_reward, so use reward_weights = 1.0 for components and 0.0 for pure metrics.
# ---------------------------------------------------------------------------
def _component(name: str):
    def fn(prompts, completions, reward_components=None, **kwargs):
        return [float(c[name]) for c in reward_components]

    fn.__name__ = f"r_{name}"
    return fn


def _metric(name: str, getter):
    def fn(prompts, completions, traj_info=None, **kwargs):
        return [float(getter(i)) for i in traj_info]

    fn.__name__ = f"m_{name}"
    return fn


def build_reward_funcs() -> tuple[list[Callable], list[float]]:
    comps = [_component(n) for n in ("ex", "format", "turn_penalty", "no_submit")]
    metrics = [
        _metric("num_turns", lambda i: i["num_turns"]),
        _metric("sql_errors", lambda i: i["num_sql_errors"]),
        _metric("format_errors", lambda i: i["num_format_errors"]),
        _metric("submitted", lambda i: i["submitted"]),
    ]
    return comps + metrics, [1.0] * len(comps) + [0.0] * len(metrics)

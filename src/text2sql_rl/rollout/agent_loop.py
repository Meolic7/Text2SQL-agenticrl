"""Batched multi-turn agent loop, independent of any training framework.

The loop optionally tracks exact token ids so that GRPO trains on *exactly* the tokens the policy produced:
    completion_ids  = [gen turn 1][obs 1][gen turn 2][obs 2]...[gen turn k]
    completion_mask =  1 1 1 1     0 0     1 1 1      0 0         1 1 1
Observation tokens are computed as the chat-template *delta* (never by re-tokenizing generated text).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

from text2sql_rl.data.dataset import Sample
from text2sql_rl.env.sql_env import SQLAgentEnv
from text2sql_rl.env.tools import TOOL_SPECS


# ---------------------------------------------------------------------------
# Chat formatting
# ---------------------------------------------------------------------------
class ChatFormatter(Protocol):
    eos_text: str

    def render(self, messages: list[dict], add_generation_prompt: bool) -> str: ...

    def encode(self, text: str) -> list[int]: ...


class TemplateMismatchError(RuntimeError):
    pass


class HFChatFormatter:
    """Wraps a HF tokenizer's chat template (Qwen2.5 renders role=tool as <tool_response>)."""

    def __init__(self, tokenizer, tools: list[dict] | None = TOOL_SPECS):
        self.tok = tokenizer
        self.tools = tools
        self.eos_text = tokenizer.eos_token  # Qwen2.5-Instruct: <|im_end|>

    def render(self, messages: list[dict], add_generation_prompt: bool) -> str:
        return self.tok.apply_chat_template(messages, tools=self.tools, tokenize=False,
                                            add_generation_prompt=add_generation_prompt)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)


def observation_delta_text(fmt: ChatFormatter, history: list[dict], observations: list[dict]) -> str:
    """Text that follows the generated assistant tokens (which end with eos) up to the next generation prompt."""
    prev = fmt.render(history, add_generation_prompt=False)
    full = fmt.render(history + observations, add_generation_prompt=True)
    if not full.startswith(prev):
        raise TemplateMismatchError("chat template is not prefix-stable; cannot build incremental tokens")
    idx = prev.rfind(fmt.eos_text)
    tail = prev[idx + len(fmt.eos_text):] if idx >= 0 else ""
    return tail + full[len(prev):]


# ---------------------------------------------------------------------------
# Generation interface
# ---------------------------------------------------------------------------
@dataclass
class GenRequest:
    messages: list[dict]
    token_ids: list[int] | None  # full context (prompt + completion so far), when tracking tokens
    max_tokens: int


@dataclass
class GenOutput:
    text: str
    token_ids: list[int] | None = None
    logprobs: list[float] | None = None
    finish_reason: str = "stop"  # "stop" | "length"


GenerateFn = Callable[[list[GenRequest]], list[GenOutput]]


@dataclass
class Trajectory:
    sample: Sample
    messages: list[dict]
    info: dict
    prompt_ids: list[int] = field(default_factory=list)
    completion_ids: list[int] = field(default_factory=list)
    completion_mask: list[int] = field(default_factory=list)
    completion_logprobs: list[float] = field(default_factory=list)

    def to_record(self) -> dict:
        return {"sample": self.sample.to_dict(), "messages": self.messages, "info": self.info}


# ---------------------------------------------------------------------------
def run_agent_batch(
    samples: Sequence[Sample],
    make_env: Callable[[], SQLAgentEnv],
    generate: GenerateFn,
    formatter: ChatFormatter | None = None,
    max_completion_tokens: int = 3072,
    max_tokens_per_turn: int = 512,
    num_workers: int = 16,
) -> list[Trajectory]:
    n = len(samples)
    envs = [make_env() for _ in range(n)]
    for e, s in zip(envs, samples, strict=True):
        e.reset(s)
    track = formatter is not None
    trajs = [Trajectory(sample=s, messages=[], info={}) for s in samples]
    if track:
        for t, e in zip(trajs, envs, strict=True):
            t.prompt_ids = formatter.encode(formatter.render(e.messages, add_generation_prompt=True))

    active = list(range(n))
    pool = ThreadPoolExecutor(max_workers=max(1, min(num_workers, n)))
    try:
        while active:
            reqs, idxs = [], []
            for i in active:
                budget = max_completion_tokens - len(trajs[i].completion_ids)
                if track and budget <= 0:
                    envs[i].force_stop()
                    continue
                ctx = (trajs[i].prompt_ids + trajs[i].completion_ids) if track else None
                reqs.append(GenRequest(messages=list(envs[i].messages), token_ids=ctx,
                                       max_tokens=min(max_tokens_per_turn, budget) if track else max_tokens_per_turn))
                idxs.append(i)
            if not reqs:
                break
            outs = generate(reqs)
            assert len(outs) == len(reqs), "generate() must return one output per request"

            # record generated tokens
            for i, o in zip(idxs, outs, strict=True):
                if track:
                    if o.token_ids is None:
                        raise ValueError("token tracking requires GenOutput.token_ids")
                    t = trajs[i]
                    t.completion_ids += o.token_ids
                    t.completion_mask += [1] * len(o.token_ids)
                    t.completion_logprobs += o.logprobs if o.logprobs is not None else [0.0] * len(o.token_ids)

            # step environments in parallel (SQL execution is the slow part)
            def _step(pair):
                i, o = pair
                if o.finish_reason == "length":
                    # turn cut mid-way: no eos, so the template would not line up -> end the episode
                    envs[i].messages.append({"role": "assistant", "content": o.text})
                    envs[i].stats.num_turns += 1
                    envs[i].force_stop()
                    return i, None
                return i, envs[i].step(o.text)

            results = list(pool.map(_step, zip(idxs, outs, strict=True)))

            next_active = []
            for i, res in results:
                if res is None or res.done:
                    continue
                if track:
                    history = envs[i].messages[: len(envs[i].messages) - len(res.observations)]
                    delta = formatter.encode(observation_delta_text(formatter, history, res.observations))
                    t = trajs[i]
                    if len(t.completion_ids) + len(delta) >= max_completion_tokens:
                        envs[i].force_stop()
                        continue
                    t.completion_ids += delta
                    t.completion_mask += [0] * len(delta)
                    t.completion_logprobs += [0.0] * len(delta)
                next_active.append(i)
            active = next_active
    finally:
        pool.shutdown(wait=True)

    for t, e in zip(trajs, envs, strict=True):
        t.messages = list(e.messages)
        t.info = e.final_info()
    return trajs

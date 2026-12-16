"""Tests for batched multi-turn rollout, token-exact loss mask, SFT tokenization, config, and TRL adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from text2sql_rl.data.dataset import Sample
from text2sql_rl.env.executor import SQLiteExecutor
from text2sql_rl.env.parser import format_tool_call
from text2sql_rl.env.sql_env import SQLAgentEnv
from text2sql_rl.reward.composite import RewardConfig
from text2sql_rl.reward.execution import ExecutionMatcher
from text2sql_rl.rollout.agent_loop import GenOutput, GenRequest, run_agent_batch
from text2sql_rl.rollout.trl_adapter import build_reward_funcs, score_trajectories
from text2sql_rl.train.sft_data import IGNORE, tokenize_conversation
from text2sql_rl.utils.config import load_config


class FakeQwenFormatter:
    """Character-level tokenizer mimicking Qwen2.5's `<|im_start|>...<|im_end|>\n` prefix-stable template."""

    eos_text = "<|im_end|>"

    def render(self, messages: list[dict], add_generation_prompt: bool) -> str:
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}{self.eos_text}\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def encode(self, text: str) -> list[int]:
        return [ord(ch) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)


def test_agent_loop_masks_only_assistant_tokens(sample: Sample, executor: SQLiteExecutor) -> None:
    fmt = FakeQwenFormatter()
    sample2 = Sample(
        id="tiny_1",
        question="How many concerts are there?",
        db_id="tiny",
        db_path=sample.db_path,
        gold_sql="SELECT COUNT(*) FROM concert",
        source="custom",
    )

    # Scripted responses per sample_id -> list of turns
    scripts = {
        sample.question: [
            format_tool_call("describe_table", {"table": "singer"}),
            format_tool_call("execute_sql", {"sql": "SELECT name FROM singer WHERE country = 'USA'"}),
            format_tool_call("submit_answer", {"sql": "SELECT name FROM singer WHERE country = 'USA'"}),
        ],
        sample2.question: [
            format_tool_call("submit_answer", {"sql": "SELECT COUNT(*) FROM concert"}),
        ],
    }
    turn_idx = {q: 0 for q in scripts}

    def fake_generate(reqs: list[GenRequest]) -> list[GenOutput]:
        outs = []
        for r in reqs:
            # Identify sample from initial user prompt
            user_msg = r.messages[1]["content"]
            q = next(k for k in scripts if k in user_msg)
            text = scripts[q][turn_idx[q]]
            turn_idx[q] += 1
            # Model produces text + eos token
            toks = fmt.encode(text + fmt.eos_text)
            outs.append(GenOutput(text=text, token_ids=toks, logprobs=[-0.25] * len(toks)))
        return outs

    trajs = run_agent_batch(
        [sample, sample2],
        make_env=lambda: SQLAgentEnv(executor, max_turns=6),
        generate=fake_generate,
        formatter=fmt,
        max_completion_tokens=4096,
        max_tokens_per_turn=512,
    )
    assert len(trajs) == 2
    t0, t1 = trajs

    # t0 took 3 turns, t1 took 1 turn
    assert t0.info["num_turns"] == 3 and t0.info["submitted"]
    assert t1.info["num_turns"] == 1 and t1.info["submitted"]

    # Lengths must align exactly for GRPO
    for t in trajs:
        assert len(t.completion_ids) == len(t.completion_mask) == len(t.completion_logprobs)
        # Reconstructed full text must equal rendering the whole conversation up to the last eos
        reconstructed = fmt.decode(t.prompt_ids + t.completion_ids)
        expected = fmt.render(t.messages, add_generation_prompt=False).rstrip("\n")
        assert reconstructed == expected

    # Verify mask==1 tokens are ONLY assistant outputs (plus eos), mask==0 tokens are ONLY tool observations
    asst_text = fmt.decode([tok for tok, m in zip(t0.completion_ids, t0.completion_mask, strict=True) if m == 1])
    obs_text = fmt.decode([tok for tok, m in zip(t0.completion_ids, t0.completion_mask, strict=True) if m == 0])
    assert "<|im_start|>tool" not in asst_text
    assert "Sample rows" not in asst_text
    assert "<|im_start|>tool" in obs_text
    assert "Sample rows" in obs_text
    assert all(lp == 0.0 for lp, m in zip(t0.completion_logprobs, t0.completion_mask, strict=True) if m == 0)
    assert all(lp == -0.25 for lp, m in zip(t0.completion_logprobs, t0.completion_mask, strict=True) if m == 1)

    # Check reward scoring & TRL reward functions wiring
    matcher = ExecutionMatcher(executor)
    comps = score_trajectories(trajs, matcher, RewardConfig())
    assert all(t.info["ex"] for t in trajs)
    rfuncs, rweights = build_reward_funcs()
    assert len(rfuncs) == len(rweights)
    vals = [fn(["p0", "p1"], ["c0", "c1"], reward_components=comps, traj_info=[t.info for t in trajs]) for fn in rfuncs]
    assert vals[0] == [1.0, 1.0]  # r_ex


def test_agent_loop_length_cutoff_stops_episode(sample: Sample, executor: SQLiteExecutor) -> None:
    fmt = FakeQwenFormatter()

    def cut_generate(reqs: list[GenRequest]) -> list[GenOutput]:
        toks = fmt.encode("incomplete thinking...")
        return [GenOutput(text="incomplete thinking...", token_ids=toks, logprobs=[-0.5] * len(toks),
                          finish_reason="length") for _ in reqs]

    trajs = run_agent_batch([sample], lambda: SQLAgentEnv(executor, max_turns=4), cut_generate, formatter=fmt)
    assert trajs[0].info["truncated"] is True
    assert trajs[0].info["submitted"] is False
    assert trajs[0].info["num_turns"] == 1


def test_sft_tokenize_assistant_only() -> None:
    fmt = FakeQwenFormatter()
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a1"},
        {"role": "tool", "content": "obs1"},
        {"role": "assistant", "content": "a2"},
    ]
    out = tokenize_conversation(fmt, msgs, max_len=1000)
    assert out is not None
    assert len(out["input_ids"]) == len(out["labels"])
    trained = fmt.decode([tok for tok, lab in zip(out["input_ids"], out["labels"], strict=True) if lab != IGNORE])
    ignored = fmt.decode([tok for tok, lab in zip(out["input_ids"], out["labels"], strict=True) if lab == IGNORE])
    assert trained == f"a1{fmt.eos_text}a2{fmt.eos_text}"
    assert "obs1" in ignored and "sys" in ignored
    assert tokenize_conversation(fmt, msgs, max_len=5) is None


def test_config_inheritance_and_overrides() -> None:
    repo = Path(__file__).resolve().parents[1]
    cfg = load_config(
        repo / "configs" / "grpo_smoke.yaml",
        ["root=/tmp/t2s_test", "grpo.learning_rate=3e-6", "grpo.max_steps=5"],
    )
    assert cfg["paths"]["ckpt"] == "/tmp/t2s_test/ckpt"
    assert cfg["grpo"]["output_dir"] == "/tmp/t2s_test/ckpt/grpo_smoke"
    assert cfg["grpo"]["learning_rate"] == pytest.approx(3e-6)
    assert cfg["grpo"]["max_steps"] == 5
    # Inherited from base.yaml
    assert cfg["env"]["max_turns"] == 6


def test_trl_adapter_get_llm_versions() -> None:
    from types import SimpleNamespace

    from text2sql_rl.rollout.trl_adapter import TRLRolloutAdapter

    fake_llm = object()
    # TRL <= 0.25 layout
    assert TRLRolloutAdapter._get_llm(SimpleNamespace(llm=fake_llm)) is fake_llm
    # TRL >= 0.26 VLLMGeneration layout
    assert TRLRolloutAdapter._get_llm(SimpleNamespace(vllm_generation=SimpleNamespace(llm=fake_llm))) is fake_llm
    with pytest.raises(RuntimeError):
        TRLRolloutAdapter._get_llm(SimpleNamespace())


def test_all_yaml_configs_load_cleanly() -> None:
    repo = Path(__file__).resolve().parents[1]
    for path in sorted((repo / "configs").glob("*.yaml")):
        cfg = load_config(path, ["root=/tmp/t2s_check"])
        assert "paths" in cfg and cfg["paths"]["data"] == "/tmp/t2s_check/data"
        if "sft" in cfg:
            assert isinstance(cfg["sft"]["learning_rate"], float)
        if "grpo" in cfg:
            assert isinstance(cfg["grpo"]["learning_rate"], float)
    v2 = load_config(repo / "configs" / "grpo_3b_v2.yaml", ["root=/tmp/t2s_check"])
    assert v2["reward"]["turn_penalty"] == 0.0
    assert v2["grpo"]["learning_rate"] == pytest.approx(5e-6)
    assert v2["grpo"]["output_dir"] == "/tmp/t2s_check/ckpt/grpo_3b_v2"

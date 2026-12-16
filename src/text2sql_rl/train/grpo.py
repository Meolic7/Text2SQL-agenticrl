"""GRPO with multi-turn tool rollouts (TRL GRPOTrainer + vLLM colocate + custom rollout_func).

    python -m text2sql_rl.train.grpo --config configs/grpo_3b.yaml
    python -m text2sql_rl.train.grpo --config configs/grpo_smoke.yaml      # 0.5B, ~20 steps
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from text2sql_rl.data.dataset import filter_existing, load_split
from text2sql_rl.factory import make_env_factory, make_executor, make_matcher, make_reward_cfg
from text2sql_rl.utils.config import load_config
from text2sql_rl.utils.logging import JsonlLogger, get_logger

log = get_logger("grpo")


def build_grpo_config(GRPOConfig, kwargs: dict):
    """Pass through only the fields this TRL version knows; warn about the rest (TRL renames things often)."""
    known = {f.name for f in dataclasses.fields(GRPOConfig)}
    unknown = sorted(set(kwargs) - known)
    if unknown:
        log.warning(f"GRPOConfig ignores unknown keys for this TRL version: {unknown}")
    return GRPOConfig(**{k: v for k, v in kwargs.items() if k in known})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/grpo_3b.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    r = cfg["rollout"]

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer

    from text2sql_rl.rollout.agent_loop import HFChatFormatter
    from text2sql_rl.rollout.trl_adapter import TRLRolloutAdapter, build_reward_funcs

    # ---- data ----
    train_file = cfg.get("grpo_train_file")
    if train_file and Path(train_file).exists():
        samples = load_split(cfg["paths"]["data"], train_file)
        log.info(f"using difficulty-filtered set {train_file}")
    else:
        samples = load_split(cfg["paths"]["data"], cfg["grpo_split"])
        log.info(f"filtered set not found, using full {cfg['grpo_split']}")
    samples = filter_existing(samples)
    if cfg.get("max_train_questions"):
        samples = samples[: cfg["max_train_questions"]]
    lookup = {s.id: s for s in samples}
    train_ds = Dataset.from_dict({"prompt": [s.id for s in samples]})
    log.info(f"GRPO train questions: {len(samples)}")

    # ---- model ----
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.bfloat16,
                                                 attn_implementation="sdpa")
    lora = cfg["lora"]
    peft_config = None
    if cfg.get("grpo_init_adapter"):
        log.info(f"continuing LoRA from SFT adapter {cfg['grpo_init_adapter']}")
        model = PeftModel.from_pretrained(model, cfg["grpo_init_adapter"], is_trainable=True)
        model.enable_input_require_grads()
    else:
        peft_config = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                 target_modules=lora["target_modules"], task_type="CAUSAL_LM")

    # ---- rollout / reward ----
    executor = make_executor(cfg)
    run_dir = Path(cfg["grpo"]["output_dir"])
    adapter = TRLRolloutAdapter(
        lookup=lookup,
        make_env=make_env_factory(cfg, executor),
        formatter=HFChatFormatter(tok),
        matcher=make_matcher(cfg, executor),
        reward_cfg=make_reward_cfg(cfg),
        max_completion_tokens=r["max_completion_tokens"],
        max_tokens_per_turn=r["max_tokens_per_turn"],
        temperature=cfg["grpo"].get("temperature", 1.0),
        manage_sleep=r.get("manage_sleep", False),
        sample_logger=JsonlLogger(run_dir / "sample_trajectories.jsonl"),
        log_every=r.get("log_trajectory_every", 10),
    )
    reward_funcs, reward_weights = build_reward_funcs()

    gkw = dict(cfg["grpo"])
    gkw.update(
        reward_weights=reward_weights,
        max_completion_length=r["max_completion_tokens"],
        report_to=["wandb"] if cfg["logging"]["wandb"] else [],
        remove_unused_columns=False,
    )
    gargs = build_grpo_config(GRPOConfig, gkw)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=gargs,
        train_dataset=train_ds,
        processing_class=tok,
        peft_config=peft_config,
        rollout_func=adapter,
    )
    last = get_last_checkpoint(str(run_dir)) if run_dir.exists() else None
    if last:
        log.info(f"resuming from {last}")
    trainer.train(resume_from_checkpoint=last)
    final = run_dir / "final"
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    log.info(f"saved to {final}")


if __name__ == "__main__":
    main()

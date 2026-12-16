"""SFT cold start with LoRA (plain transformers.Trainer; assistant-only loss).

    python -m text2sql_rl.train.sft --config configs/sft_3b.yaml
"""

from __future__ import annotations

import argparse
import dataclasses
import random
from pathlib import Path

from text2sql_rl.utils.config import load_config
from text2sql_rl.utils.logging import get_logger, read_jsonl

log = get_logger("sft")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sft_3b.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    s = cfg["sft"]

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint

    from text2sql_rl.rollout.agent_loop import HFChatFormatter
    from text2sql_rl.train.sft_data import IGNORE, tokenize_conversation

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    fmt = HFChatFormatter(tok)

    recs = read_jsonl(s["data"])
    rows, dropped = [], 0
    for r in recs:
        ex = tokenize_conversation(fmt, r["messages"], max_len=s["max_len"])
        if ex is None:
            dropped += 1
        else:
            rows.append(ex)
    random.Random(cfg.get("seed", 0)).shuffle(rows)
    n_val = max(1, int(len(rows) * s["val_ratio"])) if s["val_ratio"] > 0 else 0
    val, train = rows[:n_val], rows[n_val:]
    log.info(f"SFT examples: train={len(train)} val={len(val)} dropped(too long)={dropped}")

    class ListDS(torch.utils.data.Dataset):
        def __init__(self, data):
            self.data = data

        def __len__(self):
            return len(self.data)

        def __getitem__(self, i):
            return self.data[i]

    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id
        return {
            "input_ids": torch.tensor([b["input_ids"] + [pad] * (m - len(b["input_ids"])) for b in batch]),
            "labels": torch.tensor([b["labels"] + [IGNORE] * (m - len(b["labels"])) for b in batch]),
            "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (m - len(b["input_ids"]))
                                            for b in batch]),
        }

    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.bfloat16,
                                                 attn_implementation=s.get("attn_implementation", "sdpa"))
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora = cfg["lora"]
    model = get_peft_model(model, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                             target_modules=lora["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    out_dir = Path(s["output_dir"])
    targs_kw = dict(
        output_dir=str(out_dir),
        per_device_train_batch_size=s["batch_size"],
        per_device_eval_batch_size=s["batch_size"],
        gradient_accumulation_steps=s["grad_accum"],
        learning_rate=s["learning_rate"],
        num_train_epochs=s["epochs"],
        warmup_steps=s["warmup_steps"],
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_steps=s["save_steps"],
        save_total_limit=2,
        eval_strategy="steps" if val else "no",
        eval_steps=s["save_steps"],
        bf16=True,
        report_to=["wandb"] if cfg["logging"]["wandb"] else [],
        run_name=s.get("run_name"),
        remove_unused_columns=False,
    )
    known = {f.name for f in dataclasses.fields(TrainingArguments)}
    if unknown := sorted(set(targs_kw) - known):
        log.warning(f"TrainingArguments ignores unknown keys for this transformers version: {unknown}")
    targs = TrainingArguments(**{k: v for k, v in targs_kw.items() if k in known})
    trainer = Trainer(model=model, args=targs, train_dataset=ListDS(train),
                      eval_dataset=ListDS(val) if val else None, data_collator=collate)
    last = get_last_checkpoint(str(out_dir)) if out_dir.exists() else None
    if last:
        log.info(f"resuming from {last}")
    trainer.train(resume_from_checkpoint=last)
    final = out_dir / "final"
    model.save_pretrained(str(final))
    tok.save_pretrained(str(final))
    log.info(f"saved adapter to {final}")


if __name__ == "__main__":
    main()

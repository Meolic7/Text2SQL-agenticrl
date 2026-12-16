"""Evaluate a model (base / +SFT adapter / +GRPO adapter) on Spider dev / BIRD dev.

    python -m text2sql_rl.eval.evaluate --config configs/eval.yaml \
        model=Qwen/Qwen2.5-3B-Instruct adapter=/path/to/lora eval.mode=agent eval.limit=200

Modes:
  agent        multi-turn tool use (the thing we train)
  single_turn  baseline: full schema in prompt, one ```sql block, no tools
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from text2sql_rl.data.dataset import Sample, filter_existing, load_split
from text2sql_rl.factory import make_env_factory, make_executor, make_matcher, make_reward_cfg
from text2sql_rl.reward.composite import compute_reward
from text2sql_rl.rollout.agent_loop import GenRequest, HFChatFormatter, run_agent_batch
from text2sql_rl.rollout.engines import VLLMEngine, build_llm
from text2sql_rl.rollout.prompts import single_turn_messages
from text2sql_rl.utils.config import load_config
from text2sql_rl.utils.logging import get_logger, write_jsonl

log = get_logger("eval")

_SQL_BLOCK = re.compile(r"```(?:sql)?\s*(.*?)```", re.S | re.I)


def extract_sql(text: str) -> str:
    m = _SQL_BLOCK.findall(text)
    return (m[-1] if m else text).strip()


def summarize(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"n": 0}
    info = [r["info"] for r in records]
    ex = [bool(i.get("ex")) for i in info]
    s = {"n": n, "ex": sum(ex) / n}
    if "num_turns" in info[0]:
        tools = Counter()
        for i in info:
            tools.update(i.get("num_tool_calls", {}))
        first_err = [i for i in info if i.get("first_exec_error")]
        s.update({
            "avg_turns": sum(i["num_turns"] for i in info) / n,
            "submit_rate": sum(bool(i["submitted"]) for i in info) / n,
            "format_error_rate": sum(i["num_format_errors"] > 0 for i in info) / n,
            "avg_sql_errors": sum(i["num_sql_errors"] for i in info) / n,
            "used_execute_rate": sum(i.get("num_tool_calls", {}).get("execute_sql", 0) > 0 for i in info) / n,
            "repair_rate": (sum(bool(i.get("ex")) for i in first_err) / len(first_err)) if first_err else None,
            "tool_calls_per_episode": {k: v / n for k, v in tools.items()},
        })
    return s


class Evaluator:
    def __init__(self, cfg: dict, llm=None):
        self.cfg = cfg
        ecfg = cfg["eval"]
        if llm is None:
            llm = build_llm(cfg["model"], max_model_len=ecfg["max_model_len"],
                            gpu_memory_utilization=ecfg["gpu_memory_utilization"],
                            enable_lora=bool(cfg.get("adapter")), max_lora_rank=ecfg.get("max_lora_rank", 64))
        self.llm = llm
        tok = llm.get_tokenizer()
        self.fmt = HFChatFormatter(tok)
        self.fmt_plain = HFChatFormatter(tok, tools=None)
        lora = None
        if cfg.get("adapter"):
            from vllm.lora.request import LoRARequest

            lora = LoRARequest("adapter", 1, str(cfg["adapter"]))
        self.lora = lora
        self.executor = make_executor(cfg)
        self.make_env = make_env_factory(cfg, self.executor)
        self.rcfg = make_reward_cfg(cfg)

    def engine(self, temperature: float, seed: int | None = None, tools: bool = True) -> VLLMEngine:
        return VLLMEngine(self.llm, self.fmt if tools else self.fmt_plain, temperature=temperature,
                          top_p=self.cfg["eval"].get("top_p", 1.0), lora_request=self.lora, seed=seed)

    def run(self, samples: list[Sample], ex_mode: str, n_samples: int = 1, temperature: float = 0.0,
            mode: str = "agent") -> list[dict]:
        ecfg = self.cfg["eval"]
        matcher = make_matcher(self.cfg, self.executor, mode=ex_mode)
        expanded = [s for s in samples for _ in range(n_samples)]
        records: list[dict] = []
        bs = ecfg["batch_size"]
        for start in tqdm(range(0, len(expanded), bs), desc=f"eval[{mode}]"):
            chunk = expanded[start: start + bs]
            if mode == "agent":
                trajs = run_agent_batch(chunk, self.make_env, self.engine(temperature),
                                        formatter=None, max_tokens_per_turn=ecfg["max_tokens_per_turn"])
                for t in trajs:
                    ex, det = matcher.match(t.sample.db_path, t.info.get("submitted_sql"), t.sample.gold_sql)
                    t.info.update(ex=ex, ex_detail=det, reward=compute_reward(t.info, ex, self.rcfg))
                    records.append(t.to_record())
            else:
                reqs = [GenRequest(messages=single_turn_messages(s), token_ids=None,
                                   max_tokens=ecfg["max_tokens_per_turn"]) for s in chunk]
                outs = self.engine(temperature, tools=False)(reqs)
                for s, r, o in zip(chunk, reqs, outs, strict=True):
                    sql = extract_sql(o.text)
                    ex, det = matcher.match(s.db_path, sql, s.gold_sql)
                    records.append({
                        "sample": s.to_dict(),
                        "messages": r.messages + [{"role": "assistant", "content": o.text}],
                        "info": {"ex": ex, "ex_detail": det, "submitted_sql": sql},
                    })
        return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    ecfg = cfg["eval"]

    out_dir = Path(cfg["paths"]["runs"]) / ecfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ev = Evaluator(cfg)
    summary = {"model": cfg["model"], "adapter": cfg.get("adapter"), "mode": ecfg["mode"], "splits": {}}
    for split in ecfg["splits"]:
        samples = filter_existing(load_split(cfg["paths"]["data"], split))
        if ecfg.get("limit"):
            samples = samples[: ecfg["limit"]]
        ex_mode = "set" if split.startswith("bird") else ecfg.get("ex_mode", "multiset")
        t0 = time.time()
        recs = ev.run(samples, ex_mode=ex_mode, mode=ecfg["mode"], temperature=ecfg["temperature"])
        s = summarize(recs)
        s["seconds"] = round(time.time() - t0, 1)
        summary["splits"][split] = s
        write_jsonl(out_dir / f"records_{split}.jsonl", recs)
        log.info(f"{split}: {json.dumps(s, ensure_ascii=False)}")
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    from text2sql_rl.eval.report import write_report

    write_report(out_dir)
    log.info(f"wrote {out_dir}")


if __name__ == "__main__":
    main()

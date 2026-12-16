"""Difficulty filtering for GRPO: drop questions the SFT model always solves (k/k) or never solves (0/k),
since their group advantage is zero and they waste rollouts.

    python -m text2sql_rl.train.filter_difficulty --config configs/grpo_3b.yaml
Writes ${grpo.train_file} (jsonl of Sample dicts) + pass-count stats.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from collections import defaultdict
from pathlib import Path

from text2sql_rl.data.dataset import filter_existing, load_split
from text2sql_rl.utils.config import load_config
from text2sql_rl.utils.logging import get_logger, write_jsonl

log = get_logger("filter")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/grpo_3b.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    f = cfg["filter"]

    from text2sql_rl.eval.evaluate import Evaluator

    samples = filter_existing(load_split(cfg["paths"]["data"], f["split"]))
    random.Random(f["seed"]).shuffle(samples)
    samples = samples[: f["max_questions"]]

    ecfg = copy.deepcopy(cfg)
    ecfg["adapter"] = cfg["grpo_init_adapter"]
    ev = Evaluator(ecfg)
    recs = ev.run(samples, ex_mode="multiset", n_samples=f["n_samples"], temperature=f["temperature"])

    passes: dict[str, int] = defaultdict(int)
    for r in recs:
        passes[r["sample"]["id"]] += int(bool(r["info"].get("ex")))
    k = f["n_samples"]
    keep = [s for s in samples if f["min_pass"] <= passes[s.id] <= f["max_pass"]]
    hist = {i: sum(1 for s in samples if passes[s.id] == i) for i in range(k + 1)}
    log.info(f"pass@{k} histogram: {hist}; keep {len(keep)}/{len(samples)}")

    out = Path(cfg["grpo_train_file"])
    write_jsonl(out, [s.to_dict() | {"sft_pass": passes[s.id]} for s in keep])
    (out.parent / (out.stem + "_stats.json")).write_text(json.dumps({"hist": hist, "kept": len(keep)}, indent=2))
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()

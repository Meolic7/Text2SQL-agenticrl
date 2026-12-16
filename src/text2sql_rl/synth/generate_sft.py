"""SFT cold-start data: rejection-sample multi-turn trajectories from Qwen2.5-7B-Instruct.

    python -m text2sql_rl.synth.generate_sft --config configs/synth_7b.yaml

Keeps a trajectory only if: submitted, EX correct, no format errors, and (optionally) it actually used
execute_sql at least once -- so the student learns the explore -> test -> fix -> submit behavior.
Resumable: question ids already processed are skipped.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from text2sql_rl.data.dataset import filter_existing, load_split
from text2sql_rl.eval.evaluate import Evaluator
from text2sql_rl.utils.config import load_config
from text2sql_rl.utils.logging import get_logger, read_jsonl

log = get_logger("synth")


def is_good(rec: dict, require_execute: bool) -> bool:
    i = rec["info"]
    if not (i.get("ex") and i.get("submitted") and i.get("num_format_errors", 1) == 0):
        return False
    return not require_execute or i.get("num_tool_calls", {}).get("execute_sql", 0) > 0


def select(recs: list[dict], keep_per_question: int, require_execute: bool) -> list[dict]:
    """Prefer trajectories that repaired an error (most informative), then shorter ones; dedupe by final SQL."""
    good = [r for r in recs if is_good(r, require_execute)]
    good.sort(key=lambda r: (-int(bool(r["info"].get("num_sql_errors"))), r["info"]["num_turns"]))
    seen, out = set(), []
    for r in good:
        key = " ".join((r["info"]["submitted_sql"] or "").lower().split())
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
        if len(out) >= keep_per_question:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/synth_7b.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    scfg = cfg["synth"]

    out_path = Path(scfg["output"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_path = out_path.with_suffix(".done_ids.txt")
    done = set(done_path.read_text(encoding="utf-8").split()) if done_path.exists() else set()

    samples = filter_existing(load_split(cfg["paths"]["data"], scfg["split"]))
    random.Random(scfg["seed"]).shuffle(samples)
    samples = [s for s in samples[: scfg["max_questions"]] if s.id not in done]
    log.info(f"{len(samples)} questions to process ({len(done)} already done)")

    ev = Evaluator(cfg)
    kept_total = len(read_jsonl(out_path)) if out_path.exists() else 0
    chunk = scfg["chunk_questions"]
    for start in range(0, len(samples), chunk):
        part = samples[start: start + chunk]
        recs = ev.run(part, ex_mode="multiset", n_samples=scfg["n_samples"], temperature=scfg["temperature"])
        by_q: dict[str, list[dict]] = {}
        for r in recs:
            by_q.setdefault(r["sample"]["id"], []).append(r)
        kept = []
        for qrecs in by_q.values():
            kept += select(qrecs, scfg["keep_per_question"], scfg["require_execute"])
        with open(out_path, "a", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(done_path, "a", encoding="utf-8") as f:
            f.write("\n".join(s.id for s in part) + "\n")
        kept_total += len(kept)
        solved = sum(1 for q in by_q.values() if any(r["info"].get("ex") for r in q))
        log.info(f"chunk {start // chunk}: solved {solved}/{len(part)} questions, kept {len(kept)} "
                 f"trajectories (total {kept_total})")
        if kept_total >= scfg["target_trajectories"]:
            log.info("target reached")
            break


if __name__ == "__main__":
    main()

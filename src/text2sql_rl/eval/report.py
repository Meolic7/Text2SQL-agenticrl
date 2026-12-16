"""Render summary.json + records_*.jsonl into a markdown report with bad cases."""

from __future__ import annotations

import json
import random
from pathlib import Path

from text2sql_rl.utils.logging import read_jsonl


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    if isinstance(v, dict):
        return ", ".join(f"{k}={x:.2f}" if isinstance(x, float) else f"{k}={x}" for k, x in v.items())
    return str(v)


def _render_traj(rec: dict, max_chars: int = 600) -> str:
    lines = []
    for m in rec["messages"]:
        if m["role"] == "system":
            continue
        c = m["content"]
        c = c if len(c) <= max_chars else c[:max_chars] + " ..."
        lines.append(f"**{m['role']}**:\n```\n{c}\n```")
    return "\n".join(lines)


def write_report(run_dir: str | Path, n_bad: int = 20, seed: int = 0) -> Path:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    out = [f"# Eval report: `{summary['model']}`", "",
           f"- adapter: `{summary.get('adapter')}`", f"- mode: `{summary['mode']}`", ""]
    for split, s in summary["splits"].items():
        out += [f"## {split}", "", "| metric | value |", "|---|---|"]
        out += [f"| {k} | {_fmt(v)} |" for k, v in s.items()]
        out.append("")
        rec_path = run_dir / f"records_{split}.jsonl"
        if not rec_path.exists():
            continue
        bad = [r for r in read_jsonl(rec_path) if not r["info"].get("ex")]
        random.Random(seed).shuffle(bad)
        out += [f"### Bad cases ({min(n_bad, len(bad))} of {len(bad)})", ""]
        for r in bad[:n_bad]:
            smp = r["sample"]
            out += [f"<details><summary>{smp['id']} | {smp['question'][:100]}</summary>", "",
                    f"- gold: `{smp['gold_sql']}`", f"- pred: `{r['info'].get('submitted_sql')}`",
                    f"- detail: `{r['info'].get('ex_detail')}`", "", _render_traj(r), "", "</details>", ""]
    path = run_dir / "report.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return path


if __name__ == "__main__":
    import sys

    print(write_report(sys.argv[1]))

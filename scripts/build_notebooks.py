"""Generate notebooks/*.ipynb from the cell lists below (keeps notebook JSON reviewable as Python).

    python scripts/build_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SETUP = [
    ("md", "## 0. Setup (run every session)\nLoad the code from GitHub and save data, runs and checkpoints "
           "on Google Drive. If `MyDrive/text2sql_rl/repo.tar.gz` exists, use that snapshot instead."),
    ("code", """from google.colab import drive
drive.mount('/content/drive')

import os, subprocess, sys, tempfile
from pathlib import Path

T2S_ROOT = "/content/drive/MyDrive/text2sql_rl"  #@param {type:"string"}
REPO_TAR = Path(T2S_ROOT) / "repo.tar.gz"
REPO_DIR = tempfile.mkdtemp(prefix="text2sql-", dir="/content")
os.environ["T2S_ROOT"] = T2S_ROOT

if REPO_TAR.is_file():
    print("Loading Drive snapshot:", REPO_TAR)
    subprocess.run(["tar", "-xzf", REPO_TAR, "-C", REPO_DIR], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/Meolic7/Text2SQL-agenticrl.git", REPO_DIR], check=True)
sys.path.insert(0, f"{REPO_DIR}/src")
%cd {REPO_DIR}
subprocess.run(["bash", "scripts/colab_bootstrap.sh"], check=True)"""),
    ("code", """# optional: Weights & Biases (then add `logging.wandb=true` to commands)
# import wandb; wandb.login()"""),
]


def nb(title: str, cells: list[tuple[str, str]]) -> dict:
    out = [{"cell_type": "markdown", "metadata": {}, "source": f"# {title}"}]
    for kind, src in SETUP + cells:
        if kind == "md":
            out.append({"cell_type": "markdown", "metadata": {}, "source": src})
        else:
            out.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src})
    return {
        "cells": out,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "machine_shape": "hm", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


NOTEBOOKS = {
    "00_setup_and_smoke.ipynb": ("P0/P1 - Data download, environment sanity check, GRPO smoke test", [
        ("md", "## 1. Download Spider + BIRD dev\nIf automatic download fails, upload the zip to "
               "`MyDrive/text2sql_rl/data/raw/` (`spider_data.zip`, `bird_dev.zip`) and re-run."),
        ("code", "!python -m text2sql_rl.data.download --config configs/base.yaml --datasets spider bird_dev"),
        ("md", "## 2. Environment sanity check (CPU)\nReplays a scripted trajectory against a real Spider DB."),
        ("code", """import os
from text2sql_rl.utils.config import load_config
from text2sql_rl.data.dataset import load_split
from text2sql_rl.factory import make_executor, make_env_factory, make_matcher, make_reward_cfg
from text2sql_rl.reward.composite import compute_reward
from text2sql_rl.env.parser import format_tool_call

cfg = load_config("configs/base.yaml")
dev = load_split(cfg["paths"]["data"], "spider_dev")
print(len(dev), "spider dev samples")
s = dev[0]
ex = make_executor(cfg); env = make_env_factory(cfg, ex)()
env.reset(s)
first_table = env.messages[1]["content"].split("Tables:\\n")[1].split("(")[0]
for action in [format_tool_call("describe_table", {"table": first_table}),
               format_tool_call("execute_sql", {"sql": s.gold_sql}),
               format_tool_call("submit_answer", {"sql": s.gold_sql})]:
    r = env.step(action)
    for o in r.observations: print("OBS:", o["content"][:300], "\\n")
info = env.final_info()
ok, _ = make_matcher(cfg, ex).match(s.db_path, info["submitted_sql"], s.gold_sql)
print(info, "\\nEX:", ok, compute_reward(info, ok, make_reward_cfg(cfg)))"""),
        ("md", "## 3. Check the chat template is prefix-stable (required for token-exact multi-turn RL)"),
        ("code", """from transformers import AutoTokenizer
from text2sql_rl.rollout.agent_loop import HFChatFormatter, observation_delta_text
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
fmt = HFChatFormatter(tok)
hist = env.messages[:3]   # system, user, assistant
print(repr(observation_delta_text(fmt, hist, [env.messages[3]])))"""),
        ("md", "## 4. GRPO smoke test (0.5B, 20 steps)\nPass criteria: no crash / OOM; `rewards/r_ex` etc. are "
               "logged; `sample_trajectories.jsonl` shows multi-turn episodes."),
        ("code", "!python -m text2sql_rl.train.grpo --config configs/grpo_smoke.yaml"),
        ("code", """import json
p = os.environ["T2S_ROOT"] + "/ckpt/grpo_smoke/sample_trajectories.jsonl"
rec = json.loads(open(p).readlines()[-1])
for m in rec["trajectory"]["messages"][1:]:
    print(f"--- {m['role']} ---\\n{m['content'][:500]}")
print(rec["trajectory"]["info"])"""),
        ("code", "!pip freeze | grep -E '^(torch|vllm|trl|peft|transformers|accelerate)=='"),
    ]),
    "01_synthesize_sft.ipynb": ("P3a - Rejection-sample SFT trajectories with Qwen2.5-7B-Instruct", [
        ("md", "Re-running skips questions already processed. The target is 3,000 trajectories."),
        ("code", "!python -m text2sql_rl.synth.generate_sft --config configs/synth_7b.yaml"),
        ("code", """import json, os, collections
p = os.environ["T2S_ROOT"] + "/synth/sft_trajectories.jsonl"
recs = [json.loads(l) for l in open(p)]
print(len(recs), "trajectories")
print("turns:", collections.Counter(r["info"]["num_turns"] for r in recs))
print("with sql error repaired:", sum(r["info"]["num_sql_errors"] > 0 for r in recs))
for m in recs[0]["messages"][1:]:
    print(f"--- {m['role']} ---\\n{m['content'][:400]}")"""),
    ]),
    "02_sft.ipynb": ("P3b - SFT cold start (LoRA)", [
        ("code", 'SIZE = "3b"  #@param ["1.5b", "3b"]'),
        ("code", "!python -m text2sql_rl.train.sft --config configs/sft_{SIZE}.yaml"),
        ("md", "Quick check of the SFT adapter on 200 Spider dev questions:"),
        ("code", """BASE = {"1.5b": "Qwen/Qwen2.5-1.5B-Instruct", "3b": "Qwen/Qwen2.5-3B-Instruct"}[SIZE]
!python -m text2sql_rl.eval.evaluate --config configs/eval.yaml model={BASE} \\
    adapter=$T2S_ROOT/ckpt/sft_{SIZE}/final eval.run_name=sft_{SIZE}_quick eval.limit=200 "eval.splits=[spider_dev]\""""),
    ]),
    "03_grpo.ipynb": ("P4 - GRPO with multi-turn tool rollouts", [
        ("code", 'GRPO_RUN = "grpo_3b"  #@param ["grpo_3b", "grpo_3b_v2", "grpo_1.5b"]'),
        ("md", "### Difficulty filter (optional but recommended)\nDrops questions the SFT model solves 8/8 or 0/8."),
        ("code", "!python -m text2sql_rl.train.filter_difficulty --config configs/{GRPO_RUN}.yaml"),
        ("md", "### Train\nCheckpoints every `save_steps` to Drive. After a disconnect, just re-run this cell: "
               "it resumes from the latest checkpoint.\n\nWatch: `rewards/r_ex/mean` up, `rewards/m_num_turns/mean` "
               "stable, `rewards/m_format_errors/mean` down, `rewards/m_submitted/mean` near 1."),
        ("code", "!python -m text2sql_rl.train.grpo --config configs/{GRPO_RUN}.yaml"),
        ("md", "L4 (24GB) fallback - see the comment at the bottom of `configs/grpo_1.5b.yaml`."),
    ]),
    "04_eval.ipynb": ("P2/P5 - Baselines and final evaluation", [
        ("code", 'GRPO_RUN = "grpo_3b"  #@param ["grpo_3b", "grpo_3b_v2", "grpo_1.5b"]\n'
                 'SIZE = GRPO_RUN.split("_")[1]\n'
                 'BASE = {"1.5b": "Qwen/Qwen2.5-1.5B-Instruct", "3b": "Qwen/Qwen2.5-3B-Instruct"}[SIZE]\n'
                 'LIMIT = "null"  #@param {type:"string"}'),
        ("md", "### 1. Base model, single-turn (non-agentic baseline)"),
        ("code", "!python -m text2sql_rl.eval.evaluate model={BASE} eval.mode=single_turn "
                 "eval.run_name=base_{SIZE}_single eval.limit={LIMIT}"),
        ("md", "### 2. Base model, agent mode"),
        ("code", "!python -m text2sql_rl.eval.evaluate model={BASE} eval.mode=agent "
                 "eval.run_name=base_{SIZE}_agent eval.limit={LIMIT}"),
        ("md", "### 3. + SFT"),
        ("code", "!python -m text2sql_rl.eval.evaluate model={BASE} adapter=$T2S_ROOT/ckpt/sft_{SIZE}/final "
                 "eval.run_name=sft_{SIZE}_agent eval.limit={LIMIT}"),
        ("md", "### 4. + GRPO"),
        ("code", "!python -m text2sql_rl.eval.evaluate model={BASE} adapter=$T2S_ROOT/ckpt/{GRPO_RUN}/final "
                 "eval.run_name={GRPO_RUN}_agent eval.limit={LIMIT}"),
        ("md", "### Comparison table"),
        ("code", """import json, os, glob
import pandas as pd
rows = []
for p in sorted(glob.glob(os.environ["T2S_ROOT"] + f"/runs/*_{SIZE}_*/summary.json")):
    s = json.load(open(p))
    for split, m in s["splits"].items():
        rows.append({"run": os.path.basename(os.path.dirname(p)), "split": split,
                     **{k: m.get(k) for k in ["n", "ex", "avg_turns", "submit_rate", "repair_rate", "used_execute_rate"]}})
pd.DataFrame(rows).pivot_table(index="run", columns="split", values=["ex", "avg_turns", "repair_rate"])"""),
        ("md", "Bad cases: open `runs/<run>/report.md` on Drive."),
    ]),
}


def main() -> None:
    out_dir = ROOT / "notebooks"
    out_dir.mkdir(exist_ok=True)
    for name, (title, cells) in NOTEBOOKS.items():
        (out_dir / name).write_text(json.dumps(nb(title, cells), indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", out_dir / name)


if __name__ == "__main__":
    main()

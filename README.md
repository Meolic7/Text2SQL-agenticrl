# Text2SQL Agentic RL

让 **Qwen2.5-3B-Instruct** 根据数据库反馈修正 SQL。模型可以查看表结构、试跑查询、读取报错，最后提交一条 SQL。训练使用 Spider train，通过 LoRA 监督微调（SFT）学习工具调用，再用 GRPO 优化最终查询的执行结果。

[本地演示](scripts/demo_repair.py) · [在 Colab 中打开](https://colab.research.google.com/github/Meolic7/Text2SQL-agenticrl/blob/main/notebooks/00_setup_and_smoke.ipynb) · [实验配置与复现](docs/experiments.md) · [多轮采样实现](src/text2sql_rl/rollout/agent_loop.py)

## 实验结果

在同一 3B 基座上，Dr.GRPO 相比 SFT 将 Spider dev 和 BIRD dev 的执行准确率（EX）分别提高了 **2.13** 和 **3.32** 个百分点。在没有使用 BIRD 训练数据的情况下，BIRD dev 上首次执行报错后最终答对的比例从 **10.58%** 提高到 **21.48%**。

| 模型与策略 | Spider dev EX | BIRD dev EX | Spider 修复率 | BIRD 修复率 |
| :--- | ---: | ---: | ---: | ---: |
| 基座 · 单轮生成 | 56.96% | 30.64% | — | — |
| 基座 · 多轮工具调用 | 62.28% | 30.90% | 15.05% | 8.50% |
| LoRA SFT | 74.18% | 37.03% | 26.23% | 10.58% |
| SFT + GRPO v1（含轮数惩罚） | 73.50% | 36.18% | 8.16% | 10.58% |
| SFT + Vanilla GRPO | 75.44% | 40.29% | 29.79% | 20.75% |
| **SFT + Dr.GRPO v2** | **76.31%** | **40.35%** | **31.58%** | **21.48%** |

以上数据整理自项目历史 Colab 实验汇总，采用[项目内的执行匹配规则](src/text2sql_rl/reward/execution.py)。仓库未附原始逐题日志或模型权重，结果仅供组间比较。[查看评测口径与对照实验](docs/experiments.md)

## 一次 SQL 纠错

> 2024 年演唱会总收入最高的歌手是谁？收入是多少？

[演示脚本](scripts/demo_repair.py)在仓库自带的 SQLite 小库上回放四次预设工具调用。查询、报错和最终评分都由真实环境执行，无需 GPU、模型或外部数据集。

| 轮次 | 工具调用 | 环境反馈 |
| ---: | --- | --- |
| 1 | `execute_sql` 用 `c.artist_id` 关联歌手 | `no such column: c.artist_id` |
| 2 | `describe_table("concert")` 查看外键 | `singer_id` 指向 `singer(singer_id)` |
| 3 | `execute_sql` 改用 `c.singer_id = s.singer_id` | 返回一行，Alice 的总收入为 200.5 |
| 4 | `submit_answer` 提交修正后的 SQL | 与参考查询的执行结果一致，`EX = 1` |

在 Python 3.10+ 环境中运行以下命令即可回放案例并执行单元测试。

```bash
git clone https://github.com/Meolic7/Text2SQL-agenticrl.git
cd Text2SQL-agenticrl
python -m pip install -e ".[dev]"
python scripts/demo_repair.py
python -m pytest -q
```

## 训练与工程实现

```mermaid
flowchart LR
    A["Spider train"] --> B["7B 教师生成轨迹"]
    B --> C["按执行结果筛选"]
    C --> D["3B LoRA SFT"]
    D --> E["每题采样 8 次<br/>筛选训练题"]
    E --> F["多轮 GRPO"]
    F --> G["Spider / BIRD<br/>执行评测"]
```

- **如何让模型学会纠错？** [轨迹合成](src/text2sql_rl/synth/generate_sft.py)用 Qwen2.5-7B-Instruct 每题采样 4 次，只保留试跑过 SQL、格式合规且最终答对的轨迹。同题优先选择经历过 SQL 报错的轨迹。历史实验共保留 **3,156 条**。
- **哪些题适合继续训练？** [难度筛选](src/text2sql_rl/train/filter_difficulty.py)用 SFT 模型对每题采样 8 次，保留答对 1 至 7 次的题。历史实验从 3,000 题中选出 **1,303 题**，让同组轨迹能提供正误对照。
- **如何区分模型动作和工具反馈？** [多轮采样器](src/text2sql_rl/rollout/agent_loop.py)保留 vLLM 返回的 token ID 和对数概率，只增量编码工具反馈。[TRL 适配层](src/text2sql_rl/rollout/trl_adapter.py)通过 `env_mask` 将工具反馈排除在策略损失之外。SFT 同样[只监督助手输出](src/text2sql_rl/train/sft_data.py)。
- **如何控制查询开销？** [SQLite 执行器](src/text2sql_rl/env/executor.py)以只读方式打开数据库，工具查询默认限时 2 秒、预览 20 行。合成、训练和评测共用[同一多轮环境](src/text2sql_rl/env/sql_env.py)，每题最多交互 6 轮。

## 在 Colab 上训练

按顺序运行下列笔记本。每次新建会话先运行初始化单元，代码默认从 GitHub 加载，数据和检查点保存在 Google Drive 的 `MyDrive/text2sql_rl/`。该目录中已有 `repo.tar.gz` 时，初始化会优先使用这个快照。

| 步骤 | 入口 | 任务 |
| --- | --- | --- |
| 00 | [环境检查](notebooks/00_setup_and_smoke.ipynb) | 准备 Spider、BIRD dev，用 0.5B 模型跑 20 步 GRPO |
| 01 | [轨迹合成](notebooks/01_synthesize_sft.ipynb) | 用 7B 教师生成并筛选训练数据 |
| 02 | [监督微调](notebooks/02_sft.ipynb) | 选择 `3b`，训练 LoRA 适配器 |
| 03 | [强化学习](notebooks/03_grpo.ipynb) | 选择 `grpo_3b_v2`，先筛题，再从 SFT 继续训练 |
| 04 | [对比评测](notebooks/04_eval.ipynb) | 同样选择 `grpo_3b_v2`，比较单轮、工具调用、SFT 与强化学习 |

03 和 04 的默认选项 `grpo_3b` 对应 v1。评测会在 `runs/<run_name>/` 下生成汇总、逐题轨迹和错误案例。[命令行训练、数据准备与其他配置](docs/experiments.md)

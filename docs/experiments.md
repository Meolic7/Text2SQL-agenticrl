# 从监督微调到多轮 GRPO

[返回项目首页](../README.md) · [训练配置](../configs/) · [评测实现](../src/text2sql_rl/eval/evaluate.py)

## 如何解读六组实验

[首页的结果表](../README.md#实验结果)来自项目在 Colab 上保存的实验汇总。训练数据取自 Spider train，评测使用 Spider dev 和 BIRD dev。BIRD 的样本在提供 `evidence` 时会把这段外部知识放进提示词。单轮基线使用完整表结构，多轮模式先给出表名和列名，再由模型按需查询。

| 实验 | Spider 平均轮数 | BIRD 平均轮数 | 与上一阶段有关的设置 |
| --- | ---: | ---: | --- |
| 基座单轮 | — | — | 一次生成 SQL，不调用工具 |
| 基座多轮 | 3.86 | 4.36 | 使用四个 SQLite 工具 |
| SFT | 3.56 | 4.01 | LoRA，秩 64，只监督助手输出 |
| GRPO v1 | 3.35 | 3.66 | `dr_grpo`，学习率 1e-6，最多 300 步，第 5 轮起每轮扣 0.05 |
| Vanilla GRPO | 3.60 | 4.18 | `grpo`，学习率 5e-6，最多 200 步，无轮数惩罚 |
| Dr.GRPO v2 | 3.77 | 4.42 | `dr_grpo`，学习率 5e-6，最多 200 步，无轮数惩罚 |

**为什么同时看 EX 和修复率？** v1 在 Spider 上的平均交互从 SFT 的 3.56 轮降至 3.35 轮，但首次执行报错后的修复率也从 26.23% 降到 8.16%。少用工具不一定意味着更快找到正确答案。v2 同时调整了轮数惩罚、学习率和步数，无法将变化单独归因于其中一项。

**两种损失的差异有多大？** 按展示值计算，Dr.GRPO v2 比 Vanilla GRPO 在 Spider 上高 0.87 个百分点，在 BIRD 上仅高 0.06 个百分点。没有多次独立训练的方差或逐题结果，无法据此判断差异是否显著。

### 指标与奖励

- **执行准确率（EX）** 为最终 SQL 与参考 SQL 在同一 SQLite 数据库上执行结果匹配的样本比例。[匹配器](../src/text2sql_rl/reward/execution.py)在 Spider 上保留重复行，在 BIRD 上按集合比较。如果在参考 SQL 中检测到 `ORDER BY`，则按行序比较。数值保留四位小数。这是项目内评测口径，不能直接与官方榜单比较。
- **修复率（repair_rate）** 的分母是首次 `execute_sql` 就报错的轨迹数，分子是其中最终提交结果匹配的轨迹数。首次执行成功、未执行或只在后续步骤报错的轨迹不进入分母。不同模型的分母可能不同。
- **奖励** 只按最终提交计算 EX。根据[奖励实现](../src/text2sql_rl/reward/composite.py)，正确得 1 分，提交且全程格式合规再得 0.1 分，未提交扣 0.5 分。v2 只取消了额外轮数的扣分。

## 运行 3B 实验

使用支持 GPU 的 Colab 运行时，或已配置好 CUDA 和相容 PyTorch 的 Linux 环境。以下 Bash 命令在仓库根目录执行。使用[笔记本](../notebooks/)时，初始化单元已经完成依赖安装和路径设置。数据集、模型权重与运行日志需要自行下载或生成。

### 1. 准备运行环境和数据

```bash
python -m pip install -e . -r requirements-colab.txt gdown
export T2S_ROOT="$PWD/workdir"
python -m text2sql_rl.data.download --config configs/base.yaml --datasets spider bird_dev
```

若自动下载失败，将 [Spider 1.0](https://yale-lily.github.io/spider) 和 [BIRD dev](https://bird-bench.github.io/) 的压缩包分别命名为 `spider_data.zip`、`bird_dev.zip`，放到 `$T2S_ROOT/data/raw/` 后重新运行下载命令。Colab 的默认根目录是 `/content/drive/MyDrive/text2sql_rl`。

首次运行可先用 `python -m text2sql_rl.train.grpo --config configs/grpo_smoke.yaml` 验证 0.5B 模型的 20 步训练。该配置不依赖 SFT 检查点。

### 2. 合成、微调和筛题

```bash
python -m text2sql_rl.synth.generate_sft --config configs/synth_7b.yaml
python -m text2sql_rl.train.sft --config configs/sft_3b.yaml
python -m text2sql_rl.train.filter_difficulty --config configs/grpo_3b_v2.yaml
```

[合成脚本](../src/text2sql_rl/synth/generate_sft.py)按批写入 `synth/sft_trajectories.jsonl`，每批结束才检查 3,000 条的目标，因此实际数量可能超过目标。历史记录中的 3,156 条轨迹里，258 条经历了 SQL 报错并最终答对。

筛题结果写入 `data/grpo_train_3b.jsonl`。训练时若找不到该文件，会回退到整个 Spider 训练集。要比较不同强化学习配置，应复用同一份筛题文件和 `ckpt/sft_3b/final`。

### 3. 从 SFT 适配器继续训练

```bash
python -m text2sql_rl.train.grpo --config configs/grpo_3b_v2.yaml
```

[3B v2 配置](../configs/grpo_3b_v2.yaml)继承自 [3B v1](../configs/grpo_3b.yaml)，默认每 25 步保存检查点。重新执行同一命令会尝试恢复最近的检查点。需要跑另外两组对照时，用独立输出目录分别启动。

```bash
python -m text2sql_rl.train.grpo --config configs/grpo_3b.yaml
python -m text2sql_rl.train.grpo --config configs/grpo_3b_v2.yaml \
  grpo.loss_type=grpo grpo.run_name=grpo_3b_vanilla \
  "grpo.output_dir=$T2S_ROOT/ckpt/grpo_3b_vanilla"
```

显存紧张时可切换到 [1.5B SFT](../configs/sft_1.5b.yaml) 和 [1.5B GRPO](../configs/grpo_1.5b.yaml)，后者包含减小采样组、批次和轨迹长度的参数示例。更换模型后要重新训练对应的适配器并筛题。

### 4. 评测并检查错误案例

```bash
python -m text2sql_rl.eval.evaluate eval.mode=single_turn eval.run_name=base_3b_single
python -m text2sql_rl.eval.evaluate eval.mode=agent eval.run_name=base_3b_agent

for run in sft_3b grpo_3b grpo_3b_vanilla grpo_3b_v2; do
  adapter="$T2S_ROOT/ckpt/$run/final"
  if [ -d "$adapter" ]; then
    python -m text2sql_rl.eval.evaluate "adapter=$adapter" "eval.run_name=${run}_agent"
  fi
done
```

[评测配置](../configs/eval.yaml)默认使用 3B 基座，以温度 0 运行两个开发集。快速检查时可以追加 `"eval.splits=[spider_dev]" eval.limit=200 eval.run_name=quick_check`。正式对比前，先核对各组 `summary.json` 中的样本数 `n`，加载器会跳过数据库文件缺失的样本。

每次评测在 `$T2S_ROOT/runs/<run_name>/` 下写入 `summary.json`、`records_<split>.jsonl` 和 `report.md`。报告为每个开发集抽取最多 20 个错误案例，保留问题、参考 SQL、预测 SQL 和工具调用记录。

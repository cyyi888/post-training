# PostTrainLab

统一的大模型后训练实验平台：SFT → DPO/Hinge → GRPO / PPO，配合 Hydra 分层配置、一键 Pipeline 与消融调度。

## 硬性约定：模型只用 Qwen2.5-0.5B

**本仓库基座模型固定为 `Qwen/Qwen2.5-0.5B-Instruct`（配置见 `configs/model/qwen2.5-0.5b.yaml` / `qwen2.5-0.5b-full.yaml`）。**

- 训练、评测、消融、集成/冒烟测试 **一律只用该模型**（Full 或 LoRA 变体均可，仍是同一权重族）。
- **禁止**为省事引入 GPT-2、tiny-*、其它随机小模型或第三方基座作为替代。
- 改代码、补测试、写脚本、改文档时都要遵守；需要更小算力时用 `max_steps` / 截断长度 / LoRA，而不是换模型。

## 指标上报（MetricSink）

训练过程中的**结构化数值指标**统一经 `MetricSink`（`src/utils/metric_sink.py`）进入实验管理（当前后端为 W&B，复用 `wandb_utils`）。

| 算法 | 接入方式 |
|------|----------|
| SFT | HF `TrainerCallback.on_log` → MetricSink |
| DPO | 自研指标计算后 `metrics_fn` / Callback → MetricSink |
| GRPO | 现有 `log_fn=self.track_metrics` → MetricSink |
| PPO | 在线循环 rollout / update 关键点 → MetricSink |

要点：

- HF/TRL 的 `report_to` **固定为 `none`**，避免与 MetricSink 重复写 W&B。
- 采用「公共指标 + 算法专属指标」；不强制每算法都报 loss/KL/reward。
- `train/mean_abs_logprob_gap`（DPO）与 `train/kl`（GRPO）定义不同，**禁止合并曲线**。
- `meta/step_kind` 标明 `optimizer_step` / `rollout_step` / `epoch` / `final`。
- 指标字典见 `src/utils/metric_catalog.py`；跨算法对比请优先看独立评测结果。
- `logger.info` 仍用于启动/加载/异常/存盘等程序事件。

## 架构

```
PostTrainLab/
├── configs/          # Hydra 分层配置（model / data / training / eval / experiment / chat_template / logging）
├── src/
│   ├── core/         # 统一基类与接口
│   ├── data/         # 统一 Sample 流水线：适配器/清洗/划分/版本/Chat Template
│   ├── models/       # 模型加载、LoRA
│   ├── algorithms/   # 自研 DPO/Hinge Loss、动态 β、GRPO、SFT 采样/裁剪
│   ├── trainers/     # SFT(TRL) / DPO(TRL+自研Loss) / GRPO / PPO(TRL 基线)
│   ├── evaluators/   # 任务评测与报告（GSM8K / HumanEval）
│   ├── experiment/   # Planner / Runner / ResultAggregator（消融）
│   └── utils/        # MetricSink、W&B、日志、种子等通用工具
├── scripts/          # train / eval / pipeline / ablation / GPU bootstrap
├── benchmarks/       # 本地评测切分与缓存占位（大数据运行时从 Hugging Face 拉取）
├── tests/            # 单元与 CPU Mock / GPU 冒烟（CUDA 时）测试
├── docs/             # GPU 验收、Smoke 清单、训练就绪与预训练阻塞说明
├── legacy/           # 迁移前的独立脚本，仅作对照，新开发不依赖
├── outputs/          # checkpoints / logs / wandb / ablation / data_versions
├── Dockerfile
└── pyproject.toml
```

```mermaid
flowchart LR
  Raw[原始数据] --> Adapter[Format Adapter]
  Adapter --> Sample[统一 Sample]
  Sample --> Clean[清洗]
  Clean --> Split[划分]
  Split --> Ver[版本哈希]
  Ver --> Proj[投影 SFT/DPO/GRPO]
  Proj --> Trainer
  ChatTpl[Chat Template] --> Trainer
  ChatTpl --> Eval[evaluators]
  SFT[SFT] -->|init_from| DPO[DPO]
  DPO -->|init_from| RL[GRPO/PPO]
```

## 数据流水线

一份原始数据经统一 `Sample` 后可投影到任意算法：

```bash
# 同一 gsm8k 数据 → GRPO
python scripts/train.py training=grpo data=gsm8k

# 偏好数据 → DPO
python scripts/train.py training=dpo data=dpo_demo

# 启用敏感词过滤 / 自定义划分
python scripts/train.py data.cleaning.filter_sensitive=true data.split.ratios=[0.8,0.1,0.1]
```

数据版本写入 `outputs/data_versions/<name>/<version>/dataset_version.json`，
同目录下有 `latest.json` 指针；并写入本次实验的 `cfg.data_version`。

复现实验时可强制校验：

```bash
python scripts/train.py data.expected_version=v-toy data.expected_hash=abc123def456
```

## 快速开始

### 环境

```bash
# 本地
pip install -e ".[dev]"

# 外部服务器（推荐）
bash scripts/setup_server.sh
source .venv/bin/activate
# 编辑 .env，填入 WANDB_API_KEY（从 https://wandb.ai/authorize 复制）
# 之后一般不必再执行 wandb login

# GPU 一键上机（环境/下载/CPU测/SFT→DPO→GRPO Smoke；失败打印 FAILED AT）
bash scripts/run_gpu_bootstrap.sh


# 或 Docker
docker build -t posttrainlab .
docker run --gpus all -it -v $(pwd)/outputs:/workspace/outputs posttrainlab
```

`.env.example` 可复制为 `.env`；进程启动时会自动加载（密钥勿提交 git）。

### 训练

`BaseTrainer` 统一训练生命周期、工程配置与公共能力接入（日志、`MetricSink`→W&B、断点/init_from 解析、分布式探测、梯度累积/混合精度/梯度检查点、种子与 LR 调度）；**不同算法保留各自执行后端**（SFT/DPO→TRL Trainer，GRPO→`GRPOEngine`，PPO→TRL PPO 基线）。各算法 yaml 里的学习率、累积步数、调度器仍然生效；要全局覆盖时用 `engineering.*=...`。HF/TRL 的 `report_to` 固定为 `none`，避免与 MetricSink 双写。

依赖钉死：`transformers>=4.51,<5` 与 `trl==0.19.1`（见 `pyproject.toml`）。**勿**直接 `pip install trl` 装到 1.x：会破坏自研 `CustomDPOTrainer` 所用的 `get_batch_loss_metrics` / `concatenated_forward`。

#### SFT 基线（TRL + Full/LoRA 对比）

基于 `trl.SFTTrainer`；同一权重 `Qwen2.5-0.5B-Instruct`，用两套预设切换微调方式。自研：`sampler`（随机 / 长度分组 / 分桶）与 `grad_clip`（norm / value / adaptive）。

```bash
# LoRA
python scripts/train.py training=sft model=qwen2.5-0.5b data=gsm8k training.max_steps=20

# Full（对照）
python scripts/train.py training=sft model=qwen2.5-0.5b-full data=gsm8k training.max_steps=20

# 切换采样 / 裁剪策略
python scripts/train.py training=sft model=qwen2.5-0.5b \
  training.sampler.mode=bucket training.grad_clip.strategy=norm
```

#### DPO / Hinge（TRL + 自研 Loss / 动态 β）

基于 `trl.DPOTrainer` 扩展；自研 `dpo_losses`（DPO / Hinge 合页）与 `DynamicBetaController`。配置一键切换：

训练配置只接受 `loss_type=dpo`（标准 DPO）或 `loss_type=hinge`（合页损失），对应 `dpo_loss` / `hinge_loss`。本项目未实现标准 Identity Preference Optimization。

```bash
# 标准 DPO + 动态 β
python scripts/train.py training=dpo data=dpo_demo wandb=online

# Hinge + 固定 β
python scripts/train.py training=dpo data=dpo_demo \
  training.loss_type=hinge training.beta_mode=fixed training.fixed_beta=0.1

# DPO + 固定 β
python scripts/train.py training=dpo data=dpo_demo \
  training.loss_type=dpo training.beta_mode=fixed training.fixed_beta=0.5
```

WandB 关注曲线：`train/loss`、`train/mean_abs_logprob_gap`、`train/beta`（以及 `val/loss`、`val/mean_abs_logprob_gap`）。

`mean_abs_logprob_gap` 是偏好对上策略模型与参考模型的平均绝对序列 log-prob 差：

```text
0.5 × mean_batch(
  |log πθ(chosen | prompt) − log πref(chosen | prompt)|
  + |log πθ(rejected | prompt) − log πref(rejected | prompt)|
)
```

这里的 log-prob 是回答序列的 token log-prob 之和，没有按回答长度归一化；该指标不是 KL 散度。动态 β 使用验证集的这一统计量，目标字段为 `training.dynamic_beta.target_abs_logprob_gap`：高于目标的 110% 时增大 β，低于 90% 时减小 β，中间保持不变，并限制在配置的上下界内。

动态 β 配置和 `dynamic_beta_state.json` 只接受当前字段格式，不再自动识别旧字段。状态文件包含 `beta`、`init_beta`、`target_abs_logprob_gap`、`adjust_rate`、`min_beta`、`max_beta`、`last_abs_logprob_gap` 和 `steps`。如需使用旧状态续训，须先离线转换字段；未知字段或缺失必需字段会报错。历史实验报告中的数值保持原样，本文与 `OUTPUTmine.md` 统一使用当前指标名。

离线流水线测试（**需要 GPU**；无 CUDA 会自动 skip）：

```bash
pytest tests/test_dpo_pipeline.py -v
# 仅跑 GPU 冒烟
pytest tests/test_dpo_pipeline.py::test_dpo_pipeline_trl_train_smoke_gpu -v
```

Loss / 动态 β 纯逻辑单测（CPU 即可）：

```bash
pytest tests/test_dpo_losses.py -q
```

#### GRPO（自研完整 Rollout）与 PPO（TRL 对照）

GRPO **不调用** `trl.GRPOTrainer`。在线采样走自研 6 步管线（[`src/algorithms/rollout.py`](src/algorithms/rollout.py)）：

1. **固定档分桶 + 动态 batch**（默认 128/256/512；短档大 batch、长档小 batch）
2. 批量 `generate`（`no_grad` + `eval`；Hydra 配置 `temperature` / `top_p` / `top_k` / `num_generations`；批后清 KV）
3. 后处理：解码清洗；答案支持 `\boxed{}` 与 GSM8K `####`；过短/过长丢弃；槽位拒绝采样 + **有效不足半组时整组重采**
4. 分层奖励：正确性 + 格式 + 长度 + **逐步过程分** + **代码测例**（[`reward_functions.py`](src/algorithms/reward_functions.py)）
5. 组内相对优势归一化，组装 `input_ids` / mask / reward / advantage（另附 `prompt_ids` / `answer_ids`）
6. 指标：奖励 mean/max/min/std、合格率、tok/s、batch 耗时、峰值显存 → WandB（`rollout/*`）

随后由 [`GRPOEngine`](src/algorithms/grpo_engine.py) 做 clip + KL 更新。

PPO 与 GRPO **共用** `RewardEngine`；PPO 固定使用 TRL 0.19.1 的原生 `PPOTrainer.train()`，规则奖励模块按完整 prompt token 关联 `ground_truth` / 测例。价值模型独立复制当前 Qwen decoder 并冻结，训练新增的标量价值头。旧 `ppo.online_loop` 已废弃；完整 6 步 Rollout + 组内优势仍以 GRPO 为主路径。

```bash
# GRPO 主路径（GSM8K：含 steps 逐步奖励）
python scripts/train.py training=grpo data=gsm8k training.max_steps=20

# HumanEval / 代码题（code 编译+测例奖励）
# 仅在已建立的外部沙箱内开启执行
python scripts/train.py training=grpo_humaneval data=humaneval training.max_steps=20 \
  training.reward.code_reward.allow_code_execution=true

# 关闭分桶 / 调整拒绝采样与核采样
python scripts/train.py training=grpo data=gsm8k \
  training.rollout.bucket=false training.rollout.max_resample=1 \
  training.rollout.top_p=0.9 training.rollout.top_k=50

# 消融对比时固定生成种子
python scripts/train.py training=grpo data=gsm8k \
  training.rollout.fix_generation_seed=true training.rollout.generation_seed=42

# PPO 对照基线（新路径 CPU 兼容测试通过，仍待 Qwen GPU 验收）
python scripts/train.py training=ppo data=gsm8k training.max_steps=20 \
  engineering.init_from_checkpoint=dpo
```

GRPO 的正整数 `max_steps` 优先于 epochs，表示实际优化器更新次数；调度器使用同一预算。`num_iterations` 在 v0.1 中限定为 1。连续无有效样本或 AMP 溢出会停止并报错。动态 batch、过滤、整组重采和补采均进入 `samples/*` 计数；内容 token 计数排除 EOS/pad。checkpoint 旁的 `train_result.json` 保存这些真实指标与配置。

HumanEval / code 执行默认关闭。在已建立的外部沙箱内，评测须加 `eval.allow_code_execution=true`，代码奖励须加 `training.reward.code_reward.allow_code_execution=true`。开关不创建沙箱；语法检查以外的代码执行须经过开关检查。

#### SFT → DPO → RL 完整链路

跨阶段用 `engineering.init_from_checkpoint` **只加载权重、步数从 0 开始**（与同阶段 `resume_from_checkpoint` 续训区分）。别名 `sft` / `dpo` / `grpo` / `ppo` 指向 `outputs/checkpoints/<stage>` 下最新目录。

```bash
# 一键链路（默认 dry_run=true，只打印命令；末段 rl_algorithm=grpo）
python scripts/pipeline.py
python scripts/pipeline.py pipeline.dry_run=false pipeline.max_steps=4   # 真冒烟需显式关 dry_run
python scripts/pipeline.py pipeline.dry_run=false pipeline.rl_algorithm=ppo pipeline.max_steps=4
# 正式长训：pipeline.dry_run=false pipeline.max_steps=null

# 或分阶段手动衔接
python scripts/train.py training=sft data=gsm8k training.max_steps=20
python scripts/train.py training=dpo data=dpo_demo \
  engineering.init_from_checkpoint=sft training.max_steps=20
python scripts/train.py training=grpo data=gsm8k \
  engineering.init_from_checkpoint=dpo training.max_steps=20
```

### 测试分层

- **CPU（轻量，无 CUDA 也应全绿）**：公式 / 奖励 / Rollout 控制流 / 数据流水线 / 策略注册等。
- **GPU（无 CUDA 自动 skip；基座仅 Qwen2.5-0.5B）**：DPO / GRPO / PPO 端到端短训冒烟。

```bash
# CPU 轻量（日常；建议 Python ≥3.10，推荐 3.12）
pytest tests/test_dpo_losses.py tests/test_grpo_loss.py tests/test_rewards.py \
  tests/test_evaluators.py tests/test_rollout.py tests/test_data_pipeline.py \
  tests/test_pipeline_offline.py tests/test_pipeline_chain.py tests/test_sft_baseline.py \
  tests/test_trainers_strategy.py tests/test_versioning.py tests/test_wandb_utils.py \
  tests/test_metric_sink.py tests/test_checkpoint_eval.py \
  tests/test_result_aggregator.py tests/test_ablation_report_e2e.py \
  tests/test_experiment_planner_runner.py -q

# GPU 流水线冒烟（无 CUDA 自动 skip）
pytest tests/test_dpo_pipeline.py tests/test_grpo_pipeline.py tests/test_ppo_pipeline.py -v
```

- 训练前阻断项：[`docs/pretrain_blockers.md`](docs/pretrain_blockers.md)
- GPU Smoke 顺序：[`docs/gpu_smoke_test.md`](docs/gpu_smoke_test.md)
- Week4 验收项：[`docs/gpu_validation.md`](docs/gpu_validation.md)
- CPU 准入结论：[`docs/training_readiness.md`](docs/training_readiness.md)

#### 工程能力测试矩阵

状态含义：2026-10-31 服务器报告已记录 SFT/DPO/GRPO 最小短训和 SFT/GRPO 评测通过；下表按能力专项标记，不能把短训成功扩大为全部能力通过。新 PPO 路径仅本地 CPU 验证。

| 标记 | 含义 |
|------|------|
| **通过** | GPU 端到端实测通过 |
| **报告通过** | 仓库服务器报告记录通过，本次未重跑；见 outputs/gpu_bootstrap_report.txt |
| **CPU测** | 本机 CPU 单测/Mock 已覆盖接线与逻辑；真实训练/多卡仍 **GPU_PENDING** |
| **待验证** | 生产路径已接线，缺专项实测 |
| **部分** | 实现不完整（勿当全功能通过） |
| **未接线** | 无生产代码路径 |

| 能力 | SFT | DPO | GRPO | PPO |
|------|-----|-----|------|-----|
| 最小短训 | 报告通过 | 报告通过 | 报告通过 | CPU测* |
| BF16/FP16 | CPU测 | CPU测 | CPU测 | 待GPU验证* |
| 梯度累积 | CPU测 | CPU测 | CPU测 | CPU测* |
| 梯度检查点 | CPU测 | CPU测 | CPU测 | 待GPU验证* |
| LoRA | CPU测 | CPU测 | CPU测 | 待GPU验证* |
| DDP | 待验证 | 待验证 | v0.1 禁用 | 待验证* |
| 完整断点恢复 | 待验证 | 待验证 | 部分(仅权重) | 部分(策略/价值权重)* |
| 过程指标上报 | CPU测 | CPU测 | CPU测 | CPU测* |
| 显存监控 | 未接线 | 未接线 | 待验证 | 未接线 |

\* **PPO**：已适配 `trl==0.19.1` 原生 `train()`，CPU 测试使用真实 TRL 循环和接口 Mock，覆盖策略/价值头更新、奖励元数据、步数预算和保存；尚未在 Qwen GPU 上验收。价值模型会增加显存占用。`max_steps` 表示 rollout 更新批次数；默认 `num_mini_batches=1` / `num_ppo_epochs=1`，每批对应一次优化器更新。

接线与完成度备注（改实现或 GPU 实测后同步改矩阵）：

- **BF16/FP16 / 梯度累积 / 梯度检查点**：`BaseTrainer.resolve_runtime` → SFT/DPO/PPO 进 HF/TRL args；GRPO 进 `GRPOEngine`（autocast + accum）；`apply_gradient_checkpointing` 统一开启。CPU：`test_trainers_strategy` 已断言配置合并与 `hf_training_kwargs`；**AMP/累积真实数值行为仍 GPU_PENDING**。
- **LoRA**：PEFT LoRA 训练与评测加载路径已实现；Checkpoint Full/LoRA 分支有 CPU Mock（`test_checkpoint_eval`）。服务器报告记录了 SFT/GRPO 评测成功；Full/LoRA 类型与完整权重证据仍需专项归档。本项目不做量化 LoRA。
- **DDP**：HF 路径仍待专项验证；GRPO v0.1 显式拒绝多进程调用，待实现数据分片并验证同步后再开放。Full GRPO 在 beta>0 时也显式拒绝，首版验收使用 LoRA。
- **完整断点恢复**：路径解析/init_from CPU 有测；显式 `init_from_checkpoint` 缺权重时 **硬失败**（禁止静默回退基座）。SFT/DPO 生产走 `Trainer.train(resume_from_checkpoint=…)`（DPO 另存动态 β），**完整 optimizer/step 续训未 GPU 实测**；GRPO **仅恢复 adapter 权重**。
- **过程指标上报**：统一 `MetricSink` + `track_metrics`（HF `report_to` 禁直连防重复）；CPU：`test_metric_sink` / `test_wandb_utils` 已过。**真实 W&B online 曲线仍 GPU_PENDING**。
- **显存监控**：仅 GRPO Rollout 上报 `perf/peak_mem_gb`（待 GPU 勾选）；SFT/DPO **未接线**。
- **PPO**：默认原生在线循环已接通；策略 checkpoint 可供现有评测入口使用，另存 `ppo_value_model.pt`。恢复为权重重启，尚无完整 optimizer/scheduler/RNG 续训；真实 GPU 验收待补。

建议验证命令（通过后把对应格改为「通过」）：

```bash
# 混合精度 + 累积 + 检查点（单卡短训）
python scripts/train.py training=sft engineering.mixed_precision=bf16 \
  engineering.gradient_accumulation_steps=2 engineering.gradient_checkpointing=true \
  training.max_steps=4
python scripts/train.py training=dpo data=dpo_demo engineering.mixed_precision=bf16 training.max_steps=4
python scripts/train.py training=grpo data=gsm8k engineering.mixed_precision=bf16 training.max_steps=2
python scripts/train.py training=ppo data=gsm8k engineering.mixed_precision=bf16 training.max_steps=2

# 完整断点恢复（SFT/DPO：二次续训看 global_step 连续）
python scripts/train.py training=sft training.max_steps=4
python scripts/train.py training=sft engineering.resume_from_checkpoint=true training.max_steps=8

# DDP 专项（不在 v0.1 范围；GRPO 多进程当前显式禁用）
torchrun --nproc_per_node=2 scripts/train.py training=sft training.max_steps=4

# 指标 / 显存（W&B）
python scripts/train.py training=grpo data=gsm8k wandb=online training.max_steps=2
```

```bash
python scripts/train.py training=sft data=gsm8k
python scripts/train.py training=dpo data=dpo_demo
python scripts/train.py training=grpo data=gsm8k

# 开启 WandB
python scripts/train.py training=dpo wandb=online
python scripts/train.py training=grpo wandb=offline

# 从最新 checkpoint 接着训
python scripts/train.py training=sft engineering.resume_from_checkpoint=true

# SFT 多卡专项，仍需单独验收
torchrun --nproc_per_node=2 scripts/train.py training=sft data=gsm8k
```

### 日志与产物

- Hydra 每次运行目录：`outputs/logs/{algorithm}/{timestamp}/`
  - `run.log` — 控制台同级文件日志
  - `resolved_config.yaml` — 解析后的完整配置
- W&B 本地目录：`outputs/wandb/`（由 `configs/wandb/*.yaml` 控制）

```bash
# 覆盖日志级别
python scripts/train.py logging.level=DEBUG

# 自定义 run 名 / 项目
python scripts/train.py wandb=online wandb.project=my-ptl run_name=dpo-beta01
```

### 评测

统一入口：`evaluate(config, checkpoint)`（`src/evaluators/service.py`）。支持显式路径、阶段别名（`sft|dpo|grpo|ppo`）与 Full / LoRA 加载；报告为标准化 `EvaluationResult` → `eval_report.json`。

服务器报告已记录 SFT/GRPO 的 GSM8K 评测入口通过；本地用 Mock 单测覆盖加载分支（`tests/test_checkpoint_eval.py`）。Full/LoRA 类型专项、新 PPO 权重及完整结果产物仍待复核。

```bash
# 必须指定 checkpoint（路径或阶段别名）
python scripts/eval.py eval=gsm8k data=gsm8k eval.checkpoint=sft
# 以下 HumanEval 命令仅在外部沙箱内执行
python scripts/eval.py eval=humaneval data=humaneval \
  eval.checkpoint=outputs/checkpoints/sft/checkpoint-20 eval.allow_code_execution=true
python scripts/eval.py eval=humaneval data=humaneval \
  eval.checkpoint=sft eval.num_samples=10 eval.k=10 eval.temperature=0.2 \
  eval.allow_code_execution=true
```

### 消融实验

`ExperimentPlanner` → `ExperimentRunner` →（可选）`ResultAggregator`。默认 **`experiment.dry_run=true`**，避免本地误启真实训练。

DPO β 消融默认：**3 个 `fixed_beta` × 3 个 seed = 9 runs**。

默认使用 `training=dpo` 与 `data=dpo_demo`。每个训练子进程读取对应 run 的完整 `train_config.yaml`，与 `config_snapshot.json` 使用同一套配置生成逻辑；父配置中的模型、数据、工程参数及本组覆盖项一并传入。

```bash
# 本地：只生成 plan / dry_run 状态（安全）
python scripts/ablation.py

# 已有 runs 时仅重生成报告（不训练）
python scripts/ablation.py experiment.report_only=true

# GPU：真实训练 + 自动评测 + 汇总报告
python scripts/ablation.py experiment.dry_run=false
```

产物：`outputs/ablation/<name>/` → `results.csv`、`summary.csv`、`report.md`、`plots/*.png`。

CPU 报告闭环测试：`py -3.12 -m pytest tests/test_result_aggregator.py tests/test_ablation_report_e2e.py -q`  
样例（**test_fixture**）：`python scripts/generate_cpu_ablation_fixture.py`  
GPU 验收清单见 [`docs/gpu_validation.md`](docs/gpu_validation.md)。

## 核心算法亮点

| 模块 | 说明 |
|------|------|
| `algorithms/dpo_losses.py` + `dynamic_beta.py` | 自研 DPO / Hinge（公式 + Config + `compute_preference_loss`）+ 动态 β；训练见 `trainers/dpo_trainer` |
| `algorithms/reward_functions.py` | GRPO 可插拔奖励：accuracy / format / length / **steps（逐步）** / **code（编译+测例）** |
| `algorithms/rollout.py` | GRPO 6 步 Rollout：分桶、批量生成、拒绝采样、组内组装、指标 |
| `algorithms/grpo_loss.py` + `grpo_engine.py` | 自研 GRPO：组内优势、PPO-clip、参考 KL；引擎消费 AssembledBatch |
| `trainers/ppo_trainer.py` | TRL `PPOTrainer` + 自研奖励在线循环；与 GRPO 对照消融 |
| `scripts/pipeline.py` | SFT→DPO→RL 一键链路（`init_from_checkpoint` 衔接） |
| `evaluators/` + `scripts/eval.py` | GSM8K 准确率/格式率；HumanEval 测例 pass@k |

## 实验结果

训练与评测产物统一写入 `outputs/`：

- `outputs/checkpoints/` — 模型权重
- `outputs/logs/` — 训练日志
- `outputs/wandb/` — W&B 本地缓存

首轮消融数值见 [`OUTPUTmine.md`](OUTPUTmine.md)（SFT / DPO / GRPO 各 9 组）。本地副本未同步记录引用的详细 JSON 与权重；现有 `outputs/ablation/ablation_dpo_beta` 为 dry-run，CPU fixture 数值也不代表真实实验。最新验收边界见 [`docs/training_readiness.md`](docs/training_readiness.md)。

### v0.1 集中验收

```bash
python scripts/acceptance.py            # 默认只展示计划，无训练/下载
python scripts/acceptance.py --execute  # 服务器单卡短验收；总时限默认 1800 秒
```

执行 CPU 回归和 SFT/DPO/GRPO/PPO 各 2 步训练及小样本 GSM8K 评测，校验真实步数、有限损失、权重和评测报告。权重与完整日志保存在 `outputs/acceptance/`，可提交 GitHub 的代码哈希、版本、配置和指标保存在 `reports/acceptance/`。该短验收只验证工程闭环；既有服务器实验与大文件可继续保留原处。

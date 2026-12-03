# PostTrainLab 训练准入报告（Pre-Training Readiness）

更新日期：2026-12-03。历史 CPU 审查：2026-10-15；服务器短训报告：2026-10-31。
本次环境：Windows、Python 3.12、CPU，无 CUDA；本次未重跑 GPU 训练。
基座固定为 `Qwen/Qwen2.5-0.5B-Instruct`（Full / LoRA）。

## 当前判定

| 项目 | 结论 | 证据与边界 |
|------|------|------------|
| CPU 工程验收 | PASS | 本轮全量回归 173 passed、12 skipped（CUDA）；覆盖训练控制流、执行开关、状态格式、消融子进程配置与验收证据 |
| SFT / DPO / GRPO GPU 最小短训 | RECORDED_PASS | `outputs/gpu_bootstrap_report.txt`：2026-10-31 三阶段短训成功 |
| SFT / GRPO GSM8K 评测入口 | RECORDED_PASS | 同一报告记录 sft_eval / grpo_eval 成功；不代表完整效果验收 |
| Pipeline / Ablation dry-run | RECORDED_PASS | 同一报告；pipeline_smoke 明确 SKIP，不能据此宣称完整链路真跑通过 |
| 新 PPO 路径 | CPU_VERIFIED / GPU_PENDING | TRL 0.19.1 原生 train()、规则奖励适配、独立 Qwen 价值头；需重新做 GPU Smoke |
| 消融实验 | RECORDED | `OUTPUTmine.md` 记录远端 SFT/DPO/GRPO 各 9 组；权重和大数据按工作流留在服务器，本地不要求同步 |
| 正式长训 / 多卡 / 精确续训 | PENDING_SPECIALIST_VALIDATION | 短训成功不能覆盖这些专项 |

`RECORDED_PASS` 表示仓库保存的服务器报告记录成功，本次没有重复执行。
旧报告中“从未做过 GPU 训练/评测”已不适用于当前仓库。历史报告不自动覆盖 11 月 26 日的训练循环与指标修订；新短验收会记录源文件哈希和实际依赖版本。

## 2026-11-26 收尾修复

- GRPO：正整数 `max_steps` 优先于 epochs，循环数据直到达到实际优化器更新次数；调度器也使用该预算。未指定步数时按真实分桶批次数规划 epochs，最后不足累积窗口的梯度按实际数量平均。
- 空采样、空数据、连续 AMP 溢出显式失败，避免无限等待或保存零步“成功”结果。`num_iterations` 限定为 1；尚未实现的多轮更新不再重复累积梯度冒充多次更新。
- 记录 `samples/prompts`、`samples/generated_completions`（含重采样）、`samples/accepted_completions`、`samples/train_completions`（参与反向传播）、`samples/generated_tokens`（排除 EOS/pad），替代根据配置估算实际采样量。
- DPO：指标统一为 `mean_abs_logprob_gap`，动态 β 目标为 `target_abs_logprob_gap`，计算规则不变。当前只接受新配置与状态格式；旧实验原始数值保留。
- HumanEval/code：默认禁止执行；评测入口、训练入口、奖励和底层执行函数均有检查。仅在用户已建立的外部隔离环境内显式开启；开关本身不创建沙箱。
- 训练完成在 checkpoint 旁保存轻量 `train_result.json`，含真实步数、采样计数、运行参数和数据版本，不导出 W&B 配置或环境变量。
- `scripts/acceptance.py` 默认 dry-run；显式执行时集中跑 CPU 回归和四种算法的短训/评测，保存可提交 GitHub 的轻量证据，大文件继续留在服务器。

## 2026-12-03 口径与冗余清理

- 代码、配置、函数和变量名称、测试、README 与实验记录统一使用 DPO 绝对序列 log-prob 差的口径；历史实验数值未改动。
- 删除未被当前训练调用的动态 β 旧字段兼容分支。配置中的未知动态 β 字段、状态中的未知或缺失必需字段会报错；旧状态需先离线转换。
- 删除没有接入自研损失计算的 label smoothing、reference-free 和额外 penalty 配置，以及消融计划、报告和 fixture 中对应的无效字段。
- 删除空 Trainer 占位类、重复初始化参数、重复恢复动态 β 状态、无效回调分支及未使用的导入；GRPO 优势计算统一调用 `group_relative_advantages`，删除无业务调用的包装和演示打印函数。
- DPO GPU 冒烟测试只传 TRL 0.19.1 的 `processing_class`，删除多余的 tokenizer 参数与签名兜底，使用有限训练损失断言。
- 默认 DPO 消融显式选择 `data=dpo_demo`；训练子进程读取完整 `train_config.yaml`，与 JSON 快照使用同一配置生成逻辑，避免只传局部覆盖项而退回默认 SFT。CPU 测试验证子进程配置与快照一致。
- `outputs/` 中历史 dry-run 和 CPU fixture 的原始快照保留当时字段与 Run ID，供追溯使用；当前训练不再为这些旧字段提供自动兼容。

## 已验证与仍待验证的能力

| 能力 | 当前状态 |
|------|----------|
| SFT LoRA / DPO / 自研 GRPO 的最小训练入口 | 服务器报告已记录通过；仅覆盖当时版本与短训参数 |
| Full / LoRA 加载与评测接口 | CPU 分支覆盖；服务器报告有 SFT/GRPO 评测，未完整保存各类 checkpoint 的专项证据 |
| 数据版本 / 配置 / MetricSink / 消融报告逻辑 | CPU 覆盖；正式线上 W&B 曲线仍待验证 |
| BF16/FP16、梯度累积、梯度检查点 | 接线有 CPU 测试；每个开关的 GPU 数值行为仍需专项验收 |
| DDP、多卡数据分片和同步 | 不在 v0.1 验收范围；GRPO 多进程入口显式拒绝，避免未分片数据重复训练 |
| SFT / DPO optimizer、scheduler、step 精确续训 | 未见独立 GPU 恢复验收证据 |
| GRPO | 当前只恢复 adapter 权重，非完整训练状态恢复；本次未修改 |
| PPO | 规则奖励与元数据适配；独立冻结 Qwen decoder + 可训练价值头；actor/critic 权重保存，不承诺完整状态恢复 |
| HumanEval / code 奖励 | 已有远端实验记录；当前默认禁止执行，强隔离由外部环境提供，沙箱集成不在 v0.1 范围 |
| Full GRPO | 未实现固定 reference；beta>0 时显式拒绝，首版验收使用 LoRA |

## 本次实现修订

1. 合页偏好损失更名为 `hinge_loss` / `training.loss_type=hinge`，公式不变。
   仅接受 `loss_type=dpo|hinge`；本项目未实现标准 Identity Preference Optimization。
2. 固定 `trl==0.19.1`，保留 `transformers>=4.51,<5`。
   PPO 改用该版本的原生 `PPOTrainer.train()`，补齐 `value_model`、`reward_model` 和 tokenized dataset。
3. PPO `training.max_steps` 转换为 `total_episodes`；对不足一个 rollout batch 的数据显式报错，避免空 dataloader 无限等待。
4. PPO 奖励通过完整 prompt token 匹配传入 ground_truth、测例和入口函数；缺失匹配或冲突标签显式失败。
5. PPO checkpoint 保存策略模型及独立价值权重，避免把 TRL actor/critic wrapper 误存为策略。
6. GPU PPO 冒烟测试不再把接口不兼容异常转成 skip。

## 测试与历史证据

```bash
# 本地完整测试（GPU 测试在无 CUDA 时跳过）
py -3.12 -m pytest tests -q

# 新 PPO CPU 验证：使用接口 Mock，不下载模型，不引入其他实验基座
py -3.12 -m pytest tests/test_ppo_compat.py -q
```

新 PPO 测试使用真实安装的 TRL PPOConfig / PPOTrainer / get_reward，覆盖奖励元数据、
更新预算、策略与价值头更新、actor 保存和数据不足保护；不等于 Qwen GPU 端到端验收。
本轮最终全量回归：`173 passed, 12 skipped`。全项目 Ruff F 规则检查（含未使用导入、局部变量等）通过，`git diff --check` 无空白错误。验收脚本已实际运行默认 dry-run，9 个步骤的 Hydra 配置均可组合。
TRL 自身仍有索引方式弃用警告与单样本方差警告；无定义的单样本 ratio 方差不写成伪造的零值，省略该项，保留其余数值异常用于排查。

服务器报告原文：`outputs/gpu_bootstrap_report.txt`。
实验数值记录：`OUTPUTmine.md`；其中引用的 `outputs/baseline`、`outputs/sft_ablation`、
`outputs/dpo_ablation`、`outputs/grpo_ablation` 等大产物按约定留在服务器，本地以轻量结果审查代码。
当前 `outputs/ablation/ablation_dpo_beta` 是 dry-run，另有明确标记的 CPU fixture，不能当真实消融证据。

## v0.1 集中 GPU 验收

```bash
python scripts/acceptance.py             # 本地可检查计划，无训练、无模型下载
python scripts/acceptance.py --execute   # 服务器一次执行，默认总时限 1800 秒
```

协议：CPU 回归；SFT→DPO→GRPO（各 2 步），PPO 从同一 DPO 权重冷启动 2 步；四个 checkpoint 各评测 2 条 GSM8K。GRPO 特意只用 1 条训练数据、1 epoch 验证能跨轮完成 2 次更新。仅验证工程闭环，不据此判断模型效果。

权重、数据缓存和完整日志：`outputs/acceptance/<run_id>/`。
轻量证据：`reports/acceptance/<run_id>/acceptance.json` 与每阶段 JSON，可提交 GitHub。
报告区分 dry_run、running、failed、passed；只有 CUDA 验证、全部步骤和产物检查通过才会输出 passed。
GPU 不支持 BF16 时使用 `--precision fp16`；目录必须全新，避免引用旧结果。

首版范围：单卡 Qwen LoRA、SFT/DPO/GRPO（PPO 通过本次验证后纳入）、GSM8K、实验调度与报告。
多卡、Full GRPO、精确续训、外部沙箱集成和效果统计提升另行验收；不要求重跑已有 27 组消融。

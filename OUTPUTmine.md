记录口径更新（2026-12-03）：实验在外部服务器完成，大数据与 checkpoint 保留在服务器，本地通过 GitHub 同步代码与轻量结果。以下历史数值保留不变。

- DPO 表格、正文与训练代码统一使用 `mean_abs_logprob_gap`，表示偏好对上的平均绝对序列 log-prob 差，不代表 KL 散度；本次仅修正名称与说明。
- 以下 GRPO 的 `max_steps` 与 `rollouts_est` 是当时的配置值和估算。现已修复 max_steps 优先于 epochs；历史实际步数应对照服务器日志，不据本地新代码改写历史结论。
- 新训练直接保存 `train/steps` 和 `samples/*` 累计计数；`samples/generated_completions` 包含整组重采与槽位补采，不再由 steps×gen×accum 推算。

第一轮：
冒烟测试：SFT 短训 + GSM8K 评测，accuracy 0.44（50 条）
GRPO 短训 + 评测，accuracy 0.48

-baseline（原生模型）：
GSM8K: accuracy 0.46, format_rate 0.86, reward/mean 0.974（50 条）
HumanEval: pass@1 0.274, compile_rate 0.994（164 题，greedy n=1）
报告: outputs/baseline/base_model_gsm8k/ 、outputs/baseline/base_model_humaneval/

-SFT：

SFT 数据量 × LoRA rank 消融（仅 GSM8K 训练；HumanEval 仅作跨任务测试）
设定：Qwen2.5-0.5B-Instruct + LoRA，2 epochs；评测 GSM8K 50 条 / HumanEval 164 题
基线：GSM8K acc 0.46 / HumanEval pass@1 0.274
详细 JSON：outputs/sft_ablation/<组名>/summary.json ；汇总 outputs/sft_ablation/matrix_summary.json

| 组别 | n | rank | train_loss | eval_loss e1→e2 | 过拟合? | GSM8K acc (Δ) | format | HE pass@1 (Δ) | compile |
|------|---|------|------------|-----------------|---------|---------------|--------|---------------|---------|
| gsm8k_n64_r4 | 64 | 4 | 0.526 | 0.699→0.666 | 否↓ | 0.50 (+0.04) | 0.80 | 0.293 (+0.02) | 1.000 |
| gsm8k_n64_r8 | 64 | 8 | 0.530 | 0.706→0.672 | 否↓ | 0.48 (+0.02) | 0.86 | 0.268 (-0.01) | 1.000 |
| gsm8k_n64_r16 | 64 | 16 | 0.534 | 0.708→0.677 | 否↓ | 0.50 (+0.04) | 0.84 | 0.305 (+0.03) | 1.000 |
| gsm8k_n256_r4 | 256 | 4 | 0.436 | 0.550→0.544 | 否↓ | 0.28 (-0.18) | 0.94 | 0.262 (-0.01) | 0.994 |
| gsm8k_n256_r8 | 256 | 8 | 0.438 | 0.553→0.545 | 否↓ | 0.32 (-0.14) | 0.94 | 0.232 (-0.04) | 0.988 |
| gsm8k_n256_r16 | 256 | 16 | 0.440 | 0.555→0.546 | 否↓ | 0.28 (-0.18) | 0.84 | 0.268 (-0.01) | 0.982 |
| gsm8k_n512_r4 | 512 | 4 | 0.459 | 0.529→0.526 | 否↓ | 0.32 (-0.14) | 0.98 | 0.256 (-0.02) | 1.000 |
| gsm8k_n512_r8 | 512 | 8 | 0.460 | 0.529→0.526 | 否↓ | 0.20 (-0.26) | 0.96 | 0.238 (-0.04) | 0.976 |
| gsm8k_n512_r16 | 512 | 16 | 0.461 | 0.529→0.527 | 否↓ | 0.26 (-0.20) | 0.96 | 0.256 (-0.02) | 0.988 |

简要结论：
- 最佳 GSM8K：n=64 + rank 4/16（acc 0.50，相对基线 +0.04）；n=64 rank8 为 0.48。
- n≥256 时 GSM8K 准确率明显低于基线（0.20–0.32），尽管 format_rate 升至 0.96、eval_loss 仍随 epoch 下降（未见典型过拟合曲线）。
- HumanEval：仅 n=64 的 rank4/16 高于基线（0.293 / 0.305）；其余组多有跨任务退化。
- rank 在同数据量下影响较小；主导因素是训练数据量 n。

DPO:

SFT→DPO 消融完整矩阵（β × n_pref，3×3）
设定：init=gsm8k_n64_r16，LoRA r=16，2 epochs，beta_mode=fixed；数据 dpo_demo；seed=12
对照：基线 GSM 0.46 / HE 0.274；SFT n64_r16 GSM 0.50 / HE 0.305
详细 JSON：outputs/dpo_ablation/<组名>/summary.json ；汇总 outputs/dpo_ablation/matrix_summary.json

| 组别 | n_pref | β | train_loss | mean_abs_logprob_gap | rewards/margins | GSM8K acc (Δbase/Δsft) | format | HE pass@1 (Δbase/Δsft) |
|------|--------|---|------------|---------|-----------------|------------------------|--------|------------------------|
| n64_b0p1 | 64 | 0.1 | 0.554 | 2.688 | 0.452 | 0.38 (-0.08/-0.12) | 0.88 | 0.287 (+0.013/-0.018) |
| n64_b0p5 | 64 | 0.5 | 0.449 | 2.336 | 1.899 | 0.36 (-0.10/-0.14) | 0.80 | 0.287 (+0.013/-0.018) |
| n64_b1p0 | 64 | 1.0 | 0.439 | 2.035 | 3.054 | 0.44 (-0.02/-0.06) | 0.84 | 0.293 (+0.019/-0.012) |
| n256_b0p1 | 256 | 0.1 | 0.481 | 9.952 | 1.460 | 0.40 (-0.06/-0.10) | 0.86 | 0.250 (-0.024/-0.055) |
| n256_b0p5 | 256 | 0.5 | 0.452 | 3.525 | 2.437 | 0.38 (-0.08/-0.12) | 0.84 | 0.280 (+0.006/-0.024) |
| n256_b1p0 | 256 | 1.0 | 0.449 | 2.931 | 3.290 | 0.42 (-0.04/-0.08) | 0.82 | 0.299 (+0.025/-0.006) |
| n512_b0p1 | 512 | 0.1 | 0.467 | 21.982 | 2.832 | 0.40 (-0.06/-0.10) | 0.80 | 0.280 (+0.006/-0.024) |
| n512_b0p5 | 512 | 0.5 | 0.453 | 3.931 | 2.853 | 0.40 (-0.06/-0.10) | 0.84 | 0.256 (-0.018/-0.049) |
| n512_b1p0 | 512 | 1.0 | 0.452 | 2.713 | 3.729 | 0.42 (-0.04/-0.08) | 0.82 | 0.274 (+0.000/-0.030) |

完整矩阵简要结论：
- 最佳 GSM8K：n64_b1p0（acc 0.44，相对基线 -0.02，相对 SFT -0.06）。
- 最佳 HumanEval：n256_b1p0（pass@1 0.299，相对基线 +0.025，相对 SFT -0.006）。
- 最大 rewards/margins：n512_b1p0（3.729）；mean_abs_logprob_gap 在低 β + 大数据量时显著升高（如 n512_b0p1≈22.0）。
- 相对纯 SFT（GSM 0.50 / HE 0.305），本轮 DPO 后 GSM8K 普遍回落；HE 多数接近或略低于 SFT，仅少数 β/数据量组合略高于基线。
- β 与 n_pref 交互明显：同 n 下更大 β 往往抬高 rewards/margins、压制 mean_abs_logprob_gap；同 β 下增大 n_pref 不一定提升下游 acc。

SFT→GRPO 消融完整矩阵（奖励函数 × max_steps）
设定：init=gsm8k_n64_r16，LoRA r=16，data.max_train_samples=64；OOM 降配 num_generations=2、max_completion_length=384、gradient_checkpointing
对照：基线 GSM 0.46 / HE 0.274；SFT n64_r16 GSM 0.50 / HE 0.305
详细：outputs/grpo_ablation/<组名>/summary.json ；汇总 outputs/grpo_ablation/matrix_summary.json
样本效率横轴：max_steps；rollouts_est ≈ steps×gen×accum = steps×2×4

| 组别 | reward | max_steps | rollouts_est | train_reward | policy_kl | GSM8K acc (Δbase/Δsft) | format | HE pass@1 (Δbase/Δsft) |
|------|--------|-----------|--------------|--------------|-----------|------------------------|--------|------------------------|
| R_acc_s10 | R_acc | 10 | 80 | 0.421 | 0.0019 | 0.42 (-0.04/-0.08) | 0.80 | 0.299 (+0.025/-0.006) |
| R_acc_s20 | R_acc | 20 | 160 | 0.510 | 0.0026 | 0.44 (-0.02/-0.06) | 0.82 | 0.262 (-0.012/-0.043) |
| R_acc_s40 | R_acc | 40 | 320 | 0.493 | 0.0031 | 0.48 (+0.02/-0.02) | 0.84 | 0.287 (+0.013/-0.018) |
| R_acc_fmt_s10 | R_acc_fmt | 10 | 80 | 0.619 | 0.0033 | 0.48 (+0.02/-0.02) | 0.86 | 0.268 (-0.006/-0.037) |
| R_acc_fmt_s20 | R_acc_fmt | 20 | 160 | 0.652 | 0.0035 | 0.54 (+0.08/+0.04) | 0.84 | 0.280 (+0.006/-0.024) |
| R_acc_fmt_s40 | R_acc_fmt | 40 | 320 | 0.650 | 0.0028 | 0.44 (-0.02/-0.06) | 0.86 | 0.287 (+0.013/-0.018) |
| R_full_s10 | R_full | 10 | 80 | 1.018 | 0.0020 | 0.44 (-0.02/-0.06) | 0.84 | 0.274 (+0.000/-0.030) |
| R_full_s20 | R_full | 20 | 160 | 1.032 | 0.0022 | 0.42 (-0.04/-0.08) | 0.82 | 0.274 (+0.000/-0.030) |
| R_full_s40 | R_full | 40 | 320 | 1.039 | 0.0032 | 0.44 (-0.02/-0.06) | 0.82 | 0.280 (+0.006/-0.024) |

样本效率（同奖励，GSM acc vs max_steps）：
- R_acc: S=10:0.42(-0.08) → S=20:0.44(-0.06) → S=40:0.48(-0.02)
- R_acc_fmt: S=10:0.48(-0.02) → S=20:0.54(+0.04) → S=40:0.44(-0.06)
- R_full: S=10:0.44(-0.06) → S=20:0.42(-0.08) → S=40:0.44(-0.06)

简要结论：
- 最佳 GSM8K：R_acc_fmt_s20（acc 0.54，Δsft +0.04）。
- 最佳 HumanEval：R_acc_s10（pass@1 0.299，Δsft -0.006）。
- 任务对齐 GRPO（accuracy/format）可高于纯 SFT；步数并非越大越好（存在过训/噪声）。
- HumanEval 为跨任务观测，多数组相对 SFT 持平或略降。

下一步优化方案（按优先级排序）：

P0-1 评测扩容（先修可信度，再做调参）
- GSM8K 评测 50 → 500 条（当前 50 条下 ±0.14 置信区间，多数组间差异在噪声内）。
- top3 配置（sft_n64_r16 / R_acc_fmt_s20 / R_acc_s40）各跑 3 seeds（12/42/2024），报均值±标准差。
- HumanEval 改采样评测：n=20、temperature=0.8，用无偏 pass@1（当前 greedy n=1 偏抖）。
- 预计 4–6h。产出：可信基线表，判断哪些差异值得继续追。

P0-2 解释 SFT「n≥256 掉点」反常
- 现象：n≥256 时 GSM8K 掉到 0.20–0.32，但 train/eval_loss 更低、format_rate 更高——疑似「学会格式、丢失推理」的大 n 过训。
- 对照组：n=256/512 × {lr 8e-5→2e-5, epochs 2→1} 共 4 组。
- 定性分析：抽 n256 组 GSM8K 失败样例 20 条，检查是否答案截断/跳过 CoT。
- 预计 3h。产出：修正「n=64 最优」的适用条件（是否为当前 lr 下结论）。

P1-3 DPO 换 on-policy 偏好数据
- 假设：dpo_demo 与 GSM8K 域不匹配，导致 9 组 DPO 全线低于 SFT。
- 做法：用 sft_n64_r16 在 GSM8K 训练集采样（temp=0.8, n=8），同题「答对 vs 答错」构造 chosen/rejected，约 500 对。
- 训练：fixed_beta=1.0（上轮同数据量下 mean_abs_logprob_gap 较低的档位）、lr=5e-5、2 epochs，输出 outputs/dpo_ablation/onpolicy_*。
- 顺带核对 reference model 是否用 SFT init（src/trainers/dpo_trainer.py）。
- 预计 3h。产出：验证「DPO 增益受数据域制约」。

P1-4 GRPO 放大有效信号
- 恢复 num_generations=4（OOM 时降 max_completion_length 至 256 而非减组数）；扫 gen=4/8。
- lr 2e-6 → 5e-6；save_strategy 改 steps（save_steps=5），每 5 步评 GSM8K 快速集（100 条）做 checkpoint 选择，替代固定终步。
- 奖励保留 accuracy（+format 0.1）；R_full 去掉 steps 奖励再验证。
- 预计 4h。产出：检验 R_acc_fmt_s20 的 +0.04 是否可复现、放大。

P2-5 决赛表汇总
- 统一协议复评：base / SFT_best / DPO_onpolicy_best / GRPO_best（GSM8K 500 条 × 3 seeds + HumanEval n=20）。
- 汇总追加至本文件，给出各算法相对增益、置信区间、失败案例小结。
- 预计 2h。

执行逻辑：先修评测（P0-1）→ 解释反常（P0-2）→ 改数据/算法（P1-3、P1-4）→ 统一对比出结论（P2-5）。
总计约 16–18h，各步可独立执行、完成即有阶段性结论。

第二轮（P0-1 评测扩容（先修可信度，再做调参））：


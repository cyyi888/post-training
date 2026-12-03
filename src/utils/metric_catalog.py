"""训练指标字典（定义 / step 语义 / 适用算法）。

跨算法对比请优先看独立评测（GSM8K 准确率等），不要只比 train/loss。
KL 名称相近不等于定义相同，禁止盲目合并曲线。
"""

from __future__ import annotations

from typing import Any

# step_kind 取值见 metric_sink.STEP_*

METRIC_CATALOG: dict[str, dict[str, Any]] = {
    # ----- 公共（有则报，不强制）-----
    "train/loss": {
        "unit": "nat",
        "step_kind": "optimizer_step",
        "algorithms": ["sft", "dpo", "grpo", "ppo"],
        "definition": "当前优化步的标量训练损失（各算法损失定义不同，不可直接横比）。",
    },
    "train/learning_rate": {
        "unit": "1",
        "step_kind": "optimizer_step",
        "algorithms": ["sft", "dpo", "grpo", "ppo"],
        "definition": "优化器当前学习率。",
    },
    "train/epoch": {
        "unit": "1",
        "step_kind": "optimizer_step",
        "algorithms": ["sft", "dpo"],
        "definition": "HF Trainer 报告的小数 epoch。",
    },
    "eval/loss": {
        "unit": "nat",
        "step_kind": "optimizer_step",
        "algorithms": ["sft", "dpo"],
        "definition": "验证集损失（定义随算法）。",
    },
    "meta/algorithm": {
        "unit": "str",
        "step_kind": None,
        "algorithms": ["sft", "dpo", "grpo", "ppo"],
        "definition": "产生该条指标的算法名。",
    },
    "meta/step_kind": {
        "unit": "str",
        "step_kind": None,
        "algorithms": ["sft", "dpo", "grpo", "ppo"],
        "definition": "本条指标对应的 step 语义：optimizer_step | rollout_step | epoch | final。",
    },
    # ----- DPO 专属 -----
    "train/mean_abs_logprob_gap": {
        "unit": "nat",
        "step_kind": "optimizer_step",
        "algorithms": ["dpo"],
        "definition": (
            "DPO：0.5*(|logπθ(y+)-logπref(y+)|+|logπθ(y-)-logπref(y-)|) 的 batch 均值。"
            "该绝对 log-prob 差不是 KL 散度，不能与 GRPO/PPO 的 KL 合并。"
        ),
    },
    "train/beta": {
        "unit": "1",
        "step_kind": "optimizer_step",
        "algorithms": ["dpo"],
        "definition": "DPO/Hinge 当前 β（固定或动态控制器输出）。",
    },
    "val/mean_abs_logprob_gap": {
        "unit": "nat",
        "step_kind": "optimizer_step",
        "algorithms": ["dpo"],
        "definition": "验证集偏好对上与 train/mean_abs_logprob_gap 同一定义的绝对 log-prob 差。",
    },
    # ----- GRPO 专属 -----
    "train/kl": {
        "unit": "nat",
        "step_kind": "optimizer_step",
        "algorithms": ["grpo"],
        "definition": (
            "GRPO completion token 上的平均 k3 KL 估计，参考策略由 disable_adapter 获取。"
            "与 DPO train/mean_abs_logprob_gap 定义不同。"
        ),
    },
    "train/reward_mean": {
        "unit": "1",
        "step_kind": "optimizer_step",
        "algorithms": ["grpo"],
        "definition": "GRPO 更新所用 batch 的奖励均值。",
    },
    "rollout/reward/mean": {
        "unit": "1",
        "step_kind": "rollout_step",
        "algorithms": ["grpo"],
        "definition": "Rollout 阶段组采样奖励均值（若引擎上报）。",
    },
    # ----- PPO 专属 -----
    "ppo/reward": {
        "unit": "1",
        "step_kind": "rollout_step",
        "algorithms": ["ppo"],
        "definition": "在线循环单条 completion 的标量奖励。",
    },
    "ppo/reward_mean_ema": {
        "unit": "1",
        "step_kind": "optimizer_step",
        "algorithms": ["ppo"],
        "definition": "在线循环累计奖励均值（截至当前 step）。",
    },
}

for _key, _definition in {
    "samples/prompts": "GRPO 实际处理的 prompt 次数，包含跨 epoch 重复与被过滤的批次。",
    "samples/generated_completions": "所有生成尝试次数，包含整组重采和槽位补采。",
    "samples/accepted_completions": "过滤后有效 completion 数，含未达到组大小要求的有效槽位。",
    "samples/train_completions": "组装后参与反向传播的 completion 数，AMP 溢出不等于成功更新。",
    "samples/generated_tokens": "所有生成尝试的内容 token 总数，排除 pad/EOS。",
    "train/amp_skipped_steps": "AMP 溢出跳过的优化器更新次数，不计入 train/steps。",
}.items():
    METRIC_CATALOG[_key] = {
        "unit": "count", "step_kind": None, "algorithms": ["grpo"], "definition": _definition,
    }


def catalog_keys_for(algorithm: str) -> list[str]:
    algo = str(algorithm).lower()
    return [k for k, meta in METRIC_CATALOG.items() if algo in meta.get("algorithms", [])]

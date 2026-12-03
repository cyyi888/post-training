"""TRL PPO 的价值模型与规则奖励桥接，不另引入基座或学习式 reward model。"""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from src.data.chat_templates import render_chat


def prepare_ppo_dataset(dataset: Any, tokenizer: Any):
    from datasets import Dataset

    token_rows = []
    prompt_rows: dict[tuple[int, ...], dict[str, Any]] = {}
    for row in dataset:
        text = render_chat(tokenizer, list(row["prompt"]), add_generation_prompt=True)
        ids = tuple(tokenizer(text, add_special_tokens=False)["input_ids"])
        if not ids:
            raise ValueError("PPO prompt 不能为空")
        meta = {key: row.get(key) for key in ("ground_truth", "task_prompt", "test", "entry_point")}
        meta["prompt"] = row["prompt"]
        if ids in prompt_rows and prompt_rows[ids] != meta:
            raise ValueError("同一个 PPO prompt 对应不同答案或测例，无法可靠匹配奖励")
        prompt_rows[ids] = meta
        token_rows.append({"input_ids": list(ids)})
    if not token_rows:
        raise ValueError("PPO 训练数据不能为空")
    # get_reward 不把 context_length 传给 backbone；前缀重叠时无法保证分界唯一。
    # 明确拒绝这种数据，避免生成内容恰好补成另一个 prompt 时错配标签。
    trie = {}
    for key in prompt_rows:
        node = trie
        for token in key:
            if None in node:
                raise ValueError("PPO prompt token 前缀重叠，无法唯一确定奖励元数据")
            node = node.setdefault(token, {})
        if node:
            raise ValueError("PPO prompt token 前缀重叠，无法唯一确定奖励元数据")
        node[None] = {}
    return Dataset.from_list(token_rows), prompt_rows


class _RuleRewardBackbone(nn.Module):
    def __init__(self, tokenizer, prompt_rows, reward_fn):
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_rows = prompt_rows
        self.prompt_lengths = sorted({len(key) for key in prompt_rows}, reverse=True)
        self.reward_fn = reward_fn

    def forward(self, input_ids, attention_mask, **kwargs):
        completions, truths, prompts, tests, entries, lengths = [], [], [], [], [], []
        for ids, mask in zip(input_ids, attention_mask):
            tokens = tuple(ids[mask.bool()].tolist())
            # 完整 token 前缀匹配，保留 system prompt 和多轮信息。
            key = next((tokens[:n] for n in self.prompt_lengths if tokens[:n] in self.prompt_rows), None)
            if key is None:
                raise ValueError("PPO 奖励找不到 prompt 元数据，拒绝用空 ground_truth 训练")
            row = self.prompt_rows[key]
            completion = tokens[len(key):]
            text = self.tokenizer.decode(list(completion), skip_special_tokens=True)
            completions.append([{"role": "assistant", "content": text}])
            truths.append(row["ground_truth"])
            prompts.append(row["task_prompt"] or row["prompt"][-1]["content"])
            tests.append(row["test"])
            entries.append(row["entry_point"])
            lengths.append(len(completion))
        scores = self.reward_fn(
            completions, ground_truth=truths, prompts=prompts, tests=tests,
            entry_points=entries, completion_lengths=lengths,
        )
        values = torch.as_tensor(scores, dtype=torch.float32, device=input_ids.device)
        if values.shape != (input_ids.shape[0],) or not torch.isfinite(values).all():
            raise ValueError("PPO RewardEngine 必须为每条 completion 返回有限标量")
        # get_reward 在最后一个有效 token 上取分，各位置重复该序列的分数。
        hidden = values[:, None, None].expand(-1, input_ids.shape[1], 1)
        return SimpleNamespace(hidden_states=(hidden,))


class RuleRewardModel(nn.Module):
    """满足 TRL get_reward 的 backbone/score 协议，将元数据传给 RewardEngine。"""

    base_model_prefix = "backbone"

    def __init__(self, tokenizer, prompt_rows, reward_fn):
        super().__init__()
        self.backbone = _RuleRewardBackbone(tokenizer, prompt_rows, reward_fn)
        self.score = nn.Identity()


class QwenValueModel(nn.Module):
    """独立复制当前 Qwen decoder，固定特征、训练标量价值头。"""

    base_model_prefix = "backbone"

    def __init__(self, backbone, config):
        super().__init__()
        self.config = config
        self.backbone = backbone
        self.backbone.requires_grad_(False)
        if hasattr(self.backbone, "gradient_checkpointing_disable"):
            self.backbone.gradient_checkpointing_disable()
        parameter = next(backbone.parameters())
        self.score = nn.Linear(config.hidden_size, 1, bias=False).to(
            device=parameter.device, dtype=parameter.dtype,
        )
        nn.init.zeros_(self.score.weight)


def build_value_model(policy):
    base = policy.get_base_model() if hasattr(policy, "get_base_model") else policy
    backbone = deepcopy(getattr(base, base.base_model_prefix))
    return QwenValueModel(backbone, deepcopy(base.config))

"""CPU：实际 TRL 0.19.1 API/优化循环；模型为接口 Mock，不替换实验基座。"""
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from src.core.base import RuntimeOptions, TrainContext
from src.trainers.ppo_models import RuleRewardModel, build_value_model, prepare_ppo_dataset
from src.trainers.ppo_trainer import PPOStageTrainer, _build_ppo_config


@pytest.fixture
def tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(WordLevel(
        {"<pad>": 0, "<eos>": 1, "<unk>": 2, "a": 3, "b": 4, r"\boxed{c}": 5, "d": 6},
        unk_token="<unk>",
    ))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
    )
    tok.chat_template = "{{ messages[-1]['content'] }}"
    tok.padding_side = "left"
    return tok


def _rows():
    return [
        {"prompt": [{"role": "user", "content": "a"}], "ground_truth": "c",
         "task_prompt": "task-a", "test": "tests-a", "entry_point": "entry_a"},
        {"prompt": [{"role": "user", "content": "b a"}], "ground_truth": "d",
         "task_prompt": "task-b", "test": "tests-b", "entry_point": "entry_b"},
    ]


def _context(tmp_path, tokenizer, model=None, *, accum=1, max_steps=1):
    cfg = OmegaConf.create({"training": {
        "per_device_train_batch_size": 2, "max_completion_length": 2,
        "max_steps": max_steps, "save_strategy": "no", "logging_steps": 1,
        "ppo": {"num_mini_batches": 1, "num_ppo_epochs": 1},
        "reward": {"funcs": ["accuracy"], "weights": [1.0]},
    }})
    return TrainContext(
        config=cfg, dataset=None, train_dataset=_rows(), eval_dataset=None,
        model=model, tokenizer=tokenizer, checkpoint_dir=str(tmp_path / "checkpoint"),
        runtime=RuntimeOptions(learning_rate=0.01, gradient_accumulation_steps=accum),
    )


def test_rule_rewards_preserve_metadata_with_padding_and_reordered_batch(tokenizer):
    from trl.trainer.utils import get_reward

    _, prompt_rows = prepare_ppo_dataset(_rows(), tokenizer)
    calls = []

    def reward(completions, **kwargs):
        calls.append((completions, kwargs))
        return [0.75, 0.25]

    model = RuleRewardModel(tokenizer, prompt_rows, reward)
    # 两个 prompt 长度不同，先放较长者；含 EOS 和尾部 padding。
    tokens = torch.tensor([[4, 3, 6, 1, 0], [0, 3, 5, 1, 0]])
    _, scores, _ = get_reward(model, tokens, pad_token_id=0, context_length=2)
    assert scores.tolist() == [0.75, 0.25]
    completions, meta = calls[0]
    assert [c[0]["content"] for c in completions] == ["d", r"\boxed{c}"]
    assert meta["ground_truth"] == ["d", "c"]
    assert meta["tests"] == ["tests-b", "tests-a"]
    assert meta["entry_points"] == ["entry_b", "entry_a"]
    assert meta["completion_lengths"] == [2, 2]


def test_reward_rejects_missing_or_ambiguous_metadata(tokenizer):
    from trl.trainer.utils import get_reward

    rows = _rows()
    with pytest.raises(ValueError, match="不同答案"):
        prepare_ppo_dataset([rows[0], {**rows[0], "ground_truth": "other"}], tokenizer)
    with pytest.raises(ValueError, match="前缀重叠"):
        prepare_ppo_dataset([
            rows[0], {**rows[1], "prompt": [{"role": "user", "content": "a b"}]},
        ], tokenizer)
    _, prompt_rows = prepare_ppo_dataset(rows, tokenizer)
    model = RuleRewardModel(tokenizer, prompt_rows, lambda *a, **kw: [1.0])
    with pytest.raises(ValueError, match="找不到 prompt"):
        get_reward(model, torch.tensor([[6, 5, 1]]), 0, 1)


def test_max_steps_maps_to_actual_rollout_budget(tmp_path, tokenizer):
    ctx = _context(tmp_path, tokenizer, accum=4, max_steps=3)
    args = _build_ppo_config(ctx, world_size=2)
    assert args.total_episodes == 3 * 2 * 4 * 2
    assert args.response_length == 2
    assert args.num_sample_generations == 0
    assert args.report_to == []


class _MockDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(7, 4)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.arange(28).reshape(7, 4) / 28)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(hidden_states=(self.embedding(input_ids),))


class _MockPolicy(nn.Module):
    """确定性的接口替身；不加载或训练其他基座。"""
    base_model_prefix = "backbone"

    def __init__(self):
        super().__init__()
        from transformers import GenerationConfig, PretrainedConfig

        self.config = PretrainedConfig(hidden_size=4, vocab_size=7, pad_token_id=0, eos_token_id=1)
        self.generation_config = GenerationConfig(pad_token_id=0, eos_token_id=1)
        self.backbone = _MockDecoder()
        self.head = nn.Linear(4, 7, bias=False)
        with torch.no_grad():
            self.head.weight.copy_(torch.arange(28).reshape(7, 4) / 56)

    def forward(self, input_ids, **kwargs):
        hidden = self.backbone(input_ids, **kwargs).hidden_states[-1]
        return SimpleNamespace(logits=self.head(hidden))

    def generate(self, input_ids, generation_config, **kwargs):
        from transformers.generation.utils import GenerateDecoderOnlyOutput

        sequences = input_ids
        scores = []
        for i in range(generation_config.max_new_tokens):
            scores.append(self(sequences).logits[:, -1] / generation_config.temperature)
            next_token = torch.full((len(input_ids), 1), 5 + i % 2, device=input_ids.device)
            sequences = torch.cat((sequences, next_token), dim=1)
        return GenerateDecoderOnlyOutput(sequences=sequences, scores=tuple(scores))


def test_value_head_is_trainable_and_independent():
    policy = _MockPolicy()
    critic = build_value_model(policy)
    assert critic.backbone.embedding.weight.data_ptr() != policy.backbone.embedding.weight.data_ptr()
    assert not any(p.requires_grad for p in critic.backbone.parameters())
    assert critic.score.weight.requires_grad
    loss = critic.score(critic.backbone(torch.tensor([[3]])).hidden_states[-1]).sum()
    loss.backward()
    assert critic.score.weight.grad.abs().sum() > 0
    assert policy.backbone.embedding.weight.grad is None


@pytest.mark.parametrize("accum,max_steps", [(1, 1), (2, 2)])
def test_actual_trl_train_updates_policy_and_value_and_saves_actor(
    tmp_path, tokenizer, monkeypatch, accum, max_steps,
):
    import src.trainers.ppo_trainer as module

    monkeypatch.setenv("WANDB_DISABLED", "true")
    policy = _MockPolicy()
    before = policy.head.weight.detach().clone()
    ctx = _context(tmp_path, tokenizer, policy, accum=accum, max_steps=max_steps)
    ctx.train_dataset *= accum
    stage = PPOStageTrainer()
    saved = []

    def save(model, tok, directory):
        from pathlib import Path
        Path(directory).mkdir(parents=True, exist_ok=True)
        saved.append(model)

    monkeypatch.setattr(stage, "save", save)
    critics = []

    def value_model(model):
        value = build_value_model(model)
        critics.append(value)
        return value

    monkeypatch.setattr(module, "build_value_model", value_model)
    result = stage.run_algorithm(ctx)
    assert result.metrics["train/steps"] == max_steps
    assert result.extra["impl"] == "trl"
    assert result.metrics["objective/scores"] == 0.5
    assert torch.isfinite(torch.tensor(list(result.metrics.values()))).all()
    assert not torch.equal(policy.head.weight, before)
    assert critics[0].score.weight.abs().sum() > 0
    assert saved == [policy]
    assert (tmp_path / "checkpoint" / "ppo_value_model.pt").is_file()


def test_small_dataset_fails_before_infinite_trl_dataloader(tmp_path, tokenizer):
    ctx = _context(tmp_path, tokenizer, accum=4)
    with pytest.raises(ValueError, match="至少需要"):
        PPOStageTrainer().run_algorithm(ctx)

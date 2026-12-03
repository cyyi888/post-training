"""CPU 回归：训练预算、真实计数、分桶计划和梯度累积，不加载基座。"""
from types import SimpleNamespace

import pytest
import torch

from src.algorithms.grpo_engine import GRPOEngine, planned_update_steps
from src.algorithms.rollout import RolloutConfig


def _engine(monkeypatch, *, skip_ids=()):
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    engine = GRPOEngine(
        model, SimpleNamespace(pad_token_id=0), lambda *a, **kw: [],
        optimizer=optimizer, rollout_config=RolloutConfig(bucket=False),
    )
    calls = []

    def update(batch, device, grad_accum, *, step=None):
        calls.extend(row["id"] for row in batch)
        skipped = all(row["id"] in skip_ids for row in batch)
        if not skipped:
            (model.weight.sum() / grad_accum).backward()
        return {
            "loss": 1.0, "reward/mean": 1.0, "skipped": float(skipped),
            "rollout/generated_completions": 2.0 * len(batch),
            "rollout/accepted_completions": 0.0 if skipped else 2.0 * len(batch),
            "rollout/num_train_samples": 0.0 if skipped else 2.0 * len(batch),
            "rollout/perf/gen_tokens": 10.0 * len(batch),
        }

    monkeypatch.setattr(engine, "_update_batch", update)
    return engine, model, calls


@pytest.mark.parametrize("budget", [10, 20, 40])
def test_max_steps_overrides_single_epoch(monkeypatch, budget):
    engine, model, calls = _engine(monkeypatch)
    rows = [{"id": i} for i in range(64)]
    result = engine.train_loop(
        rows, epochs=1, grad_accum=4, max_steps=budget,
        prompt_lengths=[1] * 64, logging_steps=0,
    )
    assert result["train/steps"] == budget
    assert len(calls) == budget * 4
    assert result["samples/prompts"] == budget * 4
    assert result["samples/generated_completions"] == budget * 8
    assert result["samples/train_completions"] == budget * 8
    assert model.weight.item() == pytest.approx(-0.1 * budget, abs=1e-5)


@pytest.mark.parametrize("epochs,expected_steps", [(1, 1), (2, 2)])
def test_final_partial_accumulation_uses_actual_window(monkeypatch, epochs, expected_steps):
    engine, model, _ = _engine(monkeypatch)
    result = engine.train_loop(
        [{"id": i} for i in range(3)], epochs=epochs, grad_accum=4,
        prompt_lengths=[1] * 3, logging_steps=0,
    )
    assert result["train/steps"] == expected_steps
    assert model.weight.item() == pytest.approx(-0.1 * expected_steps, abs=1e-6)


def test_skipped_rollouts_are_counted_but_not_used_for_accumulation(monkeypatch):
    engine, _, _ = _engine(monkeypatch, skip_ids={0})
    result = engine.train_loop(
        [{"id": i} for i in range(3)], grad_accum=2, max_steps=1,
        prompt_lengths=[1] * 3, logging_steps=0,
    )
    assert result["train/steps"] == 1
    assert result["train/micro_batches"] == 2
    assert result["rollout/skipped_batches"] == 1
    assert result["samples/prompts"] == 3
    assert result["samples/generated_completions"] == 6
    assert result["samples/accepted_completions"] == 4
    assert result["samples/train_completions"] == 4
    assert result["samples/generated_tokens"] == 30


def test_all_filtered_rollouts_stop_with_error(monkeypatch):
    engine, _, calls = _engine(monkeypatch, skip_ids={0})
    with pytest.raises(RuntimeError, match="连续无有效更新"):
        engine.train_loop(
            [{"id": 0}], max_steps=40, max_empty_epochs=2,
            prompt_lengths=[1], logging_steps=0,
        )
    assert len(calls) == 2


def test_amp_skips_do_not_advance_budget_or_run_forever(monkeypatch):
    engine, _, calls = _engine(monkeypatch)
    monkeypatch.setattr(engine, "_optimizer_step", lambda: False)
    with pytest.raises(RuntimeError, match="连续 AMP 溢出"):
        engine.train_loop(
            [{"id": 0}], max_steps=1, grad_accum=4, max_empty_epochs=2,
            prompt_lengths=[1], logging_steps=0,
        )
    assert len(calls) == 8


def test_multiple_iterations_rejected():
    with pytest.raises(ValueError, match="num_iterations=1"):
        GRPOEngine(None, None, None, num_iterations=2)


def test_schedule_budget_accounts_for_dynamic_batches():
    rows = [{"id": i} for i in range(8)]
    cfg = RolloutConfig(bucket=True, bucket_boundaries=[128], bucket_batch_sizes=[2, 1])
    assert planned_update_steps(
        rows, [10] * 8, cfg, batch_size=1, epochs=2, grad_accum=4, max_steps=None,
    ) == 2  # 四个短桶 batch/epoch，而非八个
    assert planned_update_steps(
        rows, [10] * 8, cfg, batch_size=1, epochs=1, grad_accum=4, max_steps=40,
    ) == 40


def test_empty_and_invalid_budget_rejected(monkeypatch):
    engine, _, _ = _engine(monkeypatch)
    with pytest.raises(ValueError, match="不能为空"):
        engine.train_loop([], max_steps=1)
    with pytest.raises(ValueError, match="正整数"):
        engine.train_loop([{"id": 0}], max_steps=0)

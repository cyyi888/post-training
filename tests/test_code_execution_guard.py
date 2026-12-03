"""默认拒绝执行，并在模型/数据加载前失败；显式许可本身不代表沙箱。"""
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from src.algorithms.reward_functions import (
    RewardEngine,
    _run_humaneval_once,
    run_humaneval_tests,
    score_code_execution,
)
from src.evaluators.service import evaluate
from src.utils.code_execution import require_code_execution


@pytest.mark.parametrize("value", [False, None, "false", "true", 1])
def test_only_boolean_true_allows_execution(value):
    with pytest.raises(PermissionError):
        require_code_execution(value)


@pytest.mark.parametrize("runner", [run_humaneval_tests, _run_humaneval_once])
def test_low_level_helpers_block_before_subprocess(monkeypatch, runner):
    run = Mock()
    monkeypatch.setattr("src.algorithms.reward_functions.subprocess.run", run)
    with pytest.raises(PermissionError):
        runner("def f():\n", "    return 1\n", "def check(f): pass", "f")
    run.assert_not_called()


def test_code_score_cannot_bypass_gate():
    with pytest.raises(PermissionError):
        score_code_execution("def f(): return 1", test="def check(f): pass", entry_point="f")
    with pytest.raises(PermissionError):
        RewardEngine(["code"])


def test_eval_fails_before_checkpoint_or_model_loading():
    loader = Mock()
    with pytest.raises(PermissionError):
        evaluate({"eval": {"task": "humaneval"}}, load_model_fn=loader)
    loader.assert_not_called()


def test_training_fails_before_dataset_loading(monkeypatch):
    from scripts.train import run_training

    loader = Mock()
    monkeypatch.setattr("scripts.train.build_pipeline", loader)
    cfg = OmegaConf.create({"training": {"algorithm": "grpo", "reward": {"funcs": ["code"]}}})
    with pytest.raises(PermissionError):
        run_training(cfg)
    loader.assert_not_called()

"""验收计划和证据校验；绝不在 CPU 测试里启动训练或下载模型。"""
import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from scripts.acceptance import build_plan, main, validate_artifact
from src.core.base import RuntimeOptions, TrainContext, TrainResult
from src.utils.artifacts import save_training_summary


def test_default_is_side_effect_free_dry_run(tmp_path, capsys):
    output, reports = tmp_path / "weights", tmp_path / "reports"
    assert main(["--output-dir", str(output), "--report-dir", str(reports)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "dry_run"
    assert not output.exists() and not reports.exists()
    assert len(payload["steps"]) == 9


def test_plan_covers_new_grpo_budget_and_ppo_checkpoint(tmp_path):
    plan = build_plan(tmp_path)
    grpo = next(step for step in plan if step["name"] == "grpo_train")
    assert "data.max_train_samples=1" in grpo["cmd"]
    assert "training.num_train_epochs=1" in grpo["cmd"]
    assert "training.max_steps=2" in grpo["cmd"]
    assert "training.rollout.bucket=false" in grpo["cmd"]
    assert any(step["name"] == "ppo_eval" for step in plan)
    assert not any("humaneval" in str(step["cmd"]) for step in plan)


def test_failed_preflight_cannot_produce_pass_report(tmp_path, monkeypatch):
    import scripts.acceptance as module

    def fail(*a):
        raise RuntimeError("no CUDA")

    monkeypatch.setattr(module, "preflight", fail)
    output, reports = tmp_path / "weights", tmp_path / "reports"
    assert main(["--execute", "--output-dir", str(output), "--report-dir", str(reports)]) == 1
    payload = json.loads((reports / "acceptance.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["steps"] == []
    assert "source_sha256" in payload


def test_training_summary_saves_actual_counts_without_tracking_credentials(tmp_path):
    cfg = OmegaConf.create({"seed": 12, "training": {"algorithm": "grpo", "max_steps": 40},
                            "wandb": {"api_key": "must-not-be-exported"}})
    ctx = TrainContext(cfg, [], [], None, None, None, str(tmp_path), runtime=RuntimeOptions())
    result = TrainResult({"train/steps": 40.0, "samples/generated_completions": 320.0}, str(tmp_path))
    path = save_training_summary("grpo", ctx, result)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["metrics"]["train/steps"] == 40
    assert payload["metrics"]["samples/generated_completions"] == 320
    assert "must-not-be-exported" not in path.read_text(encoding="utf-8")


def test_wrong_steps_or_missing_critic_cannot_pass(tmp_path):
    checkpoint = tmp_path / "ppo"
    checkpoint.mkdir()
    artifact = checkpoint / "train_result.json"
    step = {"kind": "train", "name": "ppo_train", "algorithm": "ppo", "checkpoint": str(checkpoint),
            "artifact": str(artifact), "expected_steps": 2}
    payload = {"algorithm": "ppo", "status": "completed", "checkpoint": str(checkpoint),
               "metrics": {"train/steps": 1}}
    artifact.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="步数"):
        validate_artifact(step)
    payload["metrics"]["train/steps"] = 2
    payload["metrics"].update({"loss/policy_avg": 0.1, "loss/value_avg": 0.2, "objective/scores": 0.5})
    artifact.write_text(json.dumps(payload), encoding="utf-8")
    (checkpoint / "adapter_model.safetensors").write_bytes(b"fixture")
    with pytest.raises(ValueError, match="价值权重"):
        validate_artifact(step)
    (checkpoint / "ppo_value_model.pt").write_bytes(b"fixture")
    assert validate_artifact(step)["metrics"]["train/steps"] == 2


def test_eval_requires_actual_samples_and_matching_checkpoint(tmp_path):
    artifact = tmp_path / "eval_report.json"
    step = {"kind": "eval", "name": "ppo_eval", "algorithm": "ppo", "checkpoint": str(tmp_path),
            "artifact": str(artifact)}
    payload = {"task": "gsm8k", "checkpoint": str(tmp_path),
               "metrics": {"num_samples": 0, "accuracy": 0.0}}
    artifact.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="样本数"):
        validate_artifact(step)


def test_all_planned_cli_configs_compose(tmp_path):
    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
        for step in build_plan(tmp_path):
            if step["kind"] == "cpu":
                continue
            cfg = compose(config_name="base", overrides=step["cmd"][2:])
            assert cfg.model.name == "Qwen/Qwen2.5-0.5B-Instruct"
            assert cfg.engineering.distributed == "none"

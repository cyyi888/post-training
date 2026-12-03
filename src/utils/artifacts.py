"""训练完成后的轻量记录；权重留在原 checkpoint 目录。"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from omegaconf import OmegaConf


def save_training_summary(algorithm, ctx, result):
    if not result.checkpoint_dir or not Path(result.checkpoint_dir).is_dir():
        return None
    config = ctx.config
    if OmegaConf.is_config(config):
        config = OmegaConf.to_container(config, resolve=True)
    else:
        config = config if isinstance(config, dict) else vars(config)
    # 不导出 W&B 配置或环境变量；身份凭证不应进入实验记录。
    selected = {key: config[key] for key in (
        "seed", "model", "data", "data_version", "training", "engineering"
    ) if key in config}
    payload = {
        "schema_version": 2, "algorithm": algorithm, "status": "completed",
        "checkpoint": str(Path(result.checkpoint_dir).resolve()),
        "init_from": ctx.init_from, "resume_from": ctx.resume_from,
        "metrics": result.metrics, "runtime": asdict(ctx.runtime), "config": selected,
    }
    path = Path(result.checkpoint_dir) / "train_result.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str),
        encoding="utf-8",
    )
    return path

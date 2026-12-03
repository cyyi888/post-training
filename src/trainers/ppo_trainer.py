"""TRL 0.19.1 PPO：原生 train() + Qwen 价值头 + 规则奖励。"""
from __future__ import annotations

import logging
from pathlib import Path

from src.algorithms.reward_functions import build_reward_funcs
from src.core.base import BaseTrainer, TrainContext, TrainResult
from src.core.registry import ALGORITHM_REGISTRY, register
from src.trainers.ppo_models import RuleRewardModel, build_value_model, prepare_ppo_dataset

logger = logging.getLogger("posttrainlab.ppo")


def _import_trl_ppo():
    from trl import PPOConfig, PPOTrainer

    class _PPOTrainer(PPOTrainer):
        def log(self, logs, *args, **kwargs):
            import math

            # TRL 0.19.1 对单个 ratio 样本调用无偏 var()，统计量无定义。
            # 不将它改写成 0；只省略这一项，保留其他 NaN 便于发现数值故障。
            ratio_samples = (
                self.args.num_ppo_epochs * self.args.num_mini_batches
                * self.args.gradient_accumulation_steps * self.args.world_size
            )
            if (
                ratio_samples == 1 and "val/ratio_var" in logs
                and not math.isfinite(logs["val/ratio_var"])
            ):
                logs = {k: v for k, v in logs.items() if k != "val/ratio_var"}
            return super().log(logs, *args, **kwargs)

    return PPOConfig, _PPOTrainer


def _build_ppo_config(ctx: TrainContext, *, world_size: int = 1):
    """TRL 用 total_episodes 控制循环；max_steps 本身不会截断 PPO。"""
    PPOConfig, _ = _import_trl_ppo()
    tcfg, runtime = ctx.config.training, ctx.runtime
    section = tcfg.get("ppo") or {}
    local_batch = int(tcfg.per_device_train_batch_size) * runtime.gradient_accumulation_steps
    max_steps = tcfg.get("max_steps")
    total_episodes = None
    if max_steps not in (None, "null"):
        if int(max_steps) < 1:
            raise ValueError("PPO training.max_steps 必须为正整数或 null")
        total_episodes = int(max_steps) * local_batch * world_size
    num_mini_batches = int(section.get("num_mini_batches", 1))
    if num_mini_batches < 1 or local_batch % num_mini_batches:
        raise ValueError("PPO 每个进程的 rollout batch 必须能被 num_mini_batches 整除")
    return PPOConfig(**{
        **ctx.hf_args,
        "output_dir": ctx.checkpoint_dir,
        "learning_rate": runtime.learning_rate,
        "gradient_accumulation_steps": runtime.gradient_accumulation_steps,
        "gradient_checkpointing": runtime.gradient_checkpointing,
        "lr_scheduler_type": runtime.lr_scheduler_type,
        "warmup_ratio": runtime.warmup_ratio,
        "weight_decay": runtime.weight_decay,
        "max_grad_norm": runtime.max_grad_norm,
        "fp16": runtime.mixed_precision == "fp16",
        "bf16": runtime.mixed_precision == "bf16",
        "seed": runtime.seed,
        "report_to": "none",
        "num_train_epochs": float(tcfg.get("num_train_epochs", 1)),
        "per_device_train_batch_size": int(tcfg.per_device_train_batch_size),
        "logging_steps": int(tcfg.get("logging_steps", 5)),
        "save_strategy": str(tcfg.get("save_strategy", "no")),
        "total_episodes": total_episodes,
        "response_length": int(tcfg.get("max_completion_length", 128)),
        "temperature": float(tcfg.get("temperature", 0.9)),
        "stop_token": "eos",
        "num_mini_batches": num_mini_batches,
        "num_ppo_epochs": int(section.get("num_ppo_epochs", 1)),
        "kl_coef": float(section.get("kl_coef", 0.05)),
        "num_sample_generations": 0,
    })


@register(ALGORITHM_REGISTRY, "ppo")
class PPOStageTrainer(BaseTrainer):
    """TRL PPOTrainer.train()；与 GRPO 共用 RewardEngine。"""
    name = "ppo"

    def run_algorithm(self, ctx: TrainContext) -> TrainResult:
        import torch
        from transformers import DataCollatorWithPadding

        _, PPOTrainer = _import_trl_ppo()
        model = self.load_adapter_resume(ctx.model, ctx.resume_from)
        tokenizer = ctx.tokenizer
        section = ctx.config.training.get("ppo") or {}
        if "online_loop" in section:
            logger.warning("ppo.online_loop 已废弃；统一使用 TRL 原生在线 train() 循环")
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None or tokenizer.pad_token_id == tokenizer.eos_token_id:
            raise ValueError("TRL PPO 需要独立的 pad_token；请使用仓库默认 Qwen tokenizer")
        train_ds, prompt_rows = prepare_ppo_dataset(ctx.train_dataset, tokenizer)
        args = _build_ppo_config(ctx, world_size=self.world_size)
        local_batch = args.per_device_train_batch_size * args.gradient_accumulation_steps
        # TRL drop_last=True；不足一批会导致 repeat_generator 永远无输出。
        if len(train_ds) < local_batch * self.world_size:
            raise ValueError(
                f"PPO 至少需要 {local_batch * self.world_size} 条训练样本，当前 {len(train_ds)} 条；"
                "请增加数据或减小 batch/gradient_accumulation_steps"
            )
        reward_model = RuleRewardModel(
            tokenizer, prompt_rows, build_reward_funcs(ctx.config.training.reward)
        )
        value_model = build_value_model(model)
        if ctx.resume_from:
            value_path = Path(ctx.resume_from) / "ppo_value_model.pt"
            if value_path.is_file():
                value_model.load_state_dict(torch.load(value_path, map_location="cpu", weights_only=True))
            logger.warning("PPO 仅从策略/价值权重重新开始，不恢复 optimizer、scheduler 或步数")
        trainer = PPOTrainer(
            args=args, processing_class=tokenizer, model=model, ref_model=None,
            reward_model=reward_model, value_model=value_model,
            train_dataset=train_ds,
            eval_dataset=train_ds.select(range(min(len(train_ds), 1))),
            data_collator=DataCollatorWithPadding(tokenizer),
            callbacks=[self.make_hf_metrics_callback()],
        )
        trainer.train()
        # TRL 将 actor/critic 包在同一模块；公共 checkpoint 只保存 actor。
        unwrapped = trainer.accelerator.unwrap_model(trainer.model)
        self.save(unwrapped.policy, tokenizer, ctx.checkpoint_dir)
        if self.is_main_process:
            torch.save(unwrapped.value_model.state_dict(), Path(ctx.checkpoint_dir) / "ppo_value_model.pt")
        history = trainer.state.log_history
        metrics = {
            k: float(v) for k, v in (history[-1] if history else {}).items()
            if isinstance(v, (int, float))
        }
        metrics.update({"train/steps": float(trainer.state.global_step), "ppo/baseline": 1.0})
        if ctx.init_from:
            metrics["ppo/init_from"] = 1.0
        return TrainResult(
            metrics=metrics, checkpoint_dir=ctx.checkpoint_dir,
            extra={"impl": "trl", "value_model": "frozen_qwen_backbone_trainable_head"},
        )

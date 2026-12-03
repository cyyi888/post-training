"""自研 GRPO 训练步：Rollout 管线 → clip 策略更新。"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import torch
from torch.optim import AdamW

from src.algorithms.grpo_loss import compute_grpo_loss, sequence_logprobs_from_logits
from src.algorithms.rollout import (
    GRPORolloutPipeline,
    RolloutConfig,
    iter_dynamic_batches,
    prompt_token_lengths,
    unwrap_generate_model,
)

logger = logging.getLogger("posttrainlab.grpo")


def planned_update_steps(rows, lengths, config, *, batch_size, epochs, grad_accum, max_steps, seed=0):
    """调度预算使用真实分桶批次数；显式 max_steps 优先于 epochs。"""
    if not rows:
        raise ValueError("GRPO 训练数据不能为空")
    if max_steps is not None:
        if int(max_steps) < 1:
            raise ValueError("GRPO max_steps 必须为正整数或 null")
        return int(max_steps)
    if int(epochs) < 1:
        raise ValueError("GRPO epochs 必须为正整数")
    batches = sum(1 for _ in iter_dynamic_batches(
        rows, lengths, base_batch_size=batch_size, boundaries=config.bucket_boundaries,
        bucket_batch_sizes=config.bucket_batch_sizes, bucket=config.bucket, seed=seed,
    ))
    return max(1, math.ceil(batches * int(epochs) / max(1, int(grad_accum))))


def _device_of(model: Any) -> torch.device:
    return next(model.parameters()).device


class GRPOEngine:
    """不依赖 TRL 的 GRPO 更新器；采样与筛选委托给 ``GRPORolloutPipeline``。"""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        reward_fn: Callable[..., list[float]],
        *,
        num_generations: int = 4,
        max_completion_length: int = 512,
        temperature: float = 0.9,
        clip_range: float = 0.2,
        beta: float = 0.04,
        learning_rate: float = 2e-6,
        num_iterations: int = 1,
        optimizer: Any = None,
        scheduler: Any = None,
        scaler: Any = None,
        mixed_precision: str = "no",
        max_grad_norm: float = 1.0,
        rollout_config: RolloutConfig | None = None,
        log_fn: Callable[..., None] | None = None,
        seed: int = 0,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.reward_fn = reward_fn
        self.num_generations = int(num_generations)
        self.max_completion_length = int(max_completion_length)
        self.temperature = float(temperature)
        self.clip_range = float(clip_range)
        self.beta = float(beta)
        if int(num_iterations) != 1:
            raise ValueError("GRPO v0.1 仅支持 num_iterations=1；多轮策略更新尚未实现")
        self.num_iterations = 1
        self.mixed_precision = str(mixed_precision)
        self.max_grad_norm = float(max_grad_norm)
        self.scheduler = scheduler
        self.scaler = scaler
        self.seed = int(seed)
        self.log_fn = log_fn
        self.optimizer = optimizer or AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=float(learning_rate),
        )
        # rollout 与 old/current log-prob 应使用一致策略，避免 LoRA dropout 扰动比率。
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        if rollout_config is None:
            rollout_config = RolloutConfig(
                num_generations=self.num_generations,
                max_completion_length=self.max_completion_length,
                temperature=self.temperature,
            )
        else:
            rollout_config.num_generations = self.num_generations
            rollout_config.max_completion_length = self.max_completion_length
            rollout_config.temperature = self.temperature
        self.rollout_config = rollout_config
        self.pipeline = GRPORolloutPipeline(
            reward_fn,
            rollout_config,
            log_fn=log_fn,
        )

    def train_loop(
        self,
        rows: list[dict[str, Any]],
        *,
        epochs: int = 1,
        batch_size: int = 1,
        grad_accum: int = 1,
        max_steps: int | None = None,
        logging_steps: int = 5,
        max_empty_epochs: int = 3,
        prompt_lengths: list[int] | None = None,
    ) -> dict[str, float]:
        """max_steps 指成功优化器更新次数；指定后循环数据直到达到该预算。"""
        if not rows:
            raise ValueError("GRPO 训练数据不能为空")
        if max_steps is not None and int(max_steps) < 1:
            raise ValueError("GRPO max_steps 必须为正整数或 null")
        if max_steps is None and int(epochs) < 1:
            raise ValueError("GRPO epochs 必须为正整数")
        if int(max_empty_epochs) < 1:
            raise ValueError("GRPO max_empty_epochs 必须为正整数")
        self.model.train()
        device = _device_of(self.model)
        grad_accum = max(1, int(grad_accum))
        self.optimizer.zero_grad(set_to_none=True)
        rcfg = self.rollout_config

        step = 0
        micro = 0
        pending = 0
        epoch = 0
        empty_epochs = 0
        failed_updates = 0
        last_metrics: dict[str, float] = {}
        reward_sum = 0.0
        reward_n = 0
        counters = {
            "samples/prompts": 0.0, "samples/generated_completions": 0.0,
            "samples/accepted_completions": 0.0, "samples/train_completions": 0.0,
            "samples/generated_tokens": 0.0, "rollout/batches": 0.0,
            "rollout/skipped_batches": 0.0, "train/amp_skipped_steps": 0.0,
        }
        lengths = prompt_lengths if prompt_lengths is not None else prompt_token_lengths(rows, self.tokenizer)

        def finish():
            return {
                **last_metrics, **counters, "train/steps": float(step),
                "train/micro_batches": float(micro), "train/epochs_completed": float(epoch),
                "reward/mean_all": reward_sum / max(reward_n, 1),
            }

        def update():
            nonlocal step, pending, failed_updates
            success = self._optimizer_step()
            pending = 0
            if success is False:
                counters["train/amp_skipped_steps"] += 1
                failed_updates += 1
                if failed_updates >= int(max_empty_epochs):
                    raise RuntimeError("GRPO 连续 AMP 溢出，未能更新策略，已停止")
                return
            failed_updates = 0
            step += 1
            if logging_steps and step % int(logging_steps) == 0:
                logger.info("grpo step=%s loss=%.4f reward=%.4f", step,
                            last_metrics.get("loss", 0.0), last_metrics.get("reward/mean", 0.0))
                if self.log_fn is not None:
                    logs = {
                        "train/loss": last_metrics.get("loss", 0.0),
                        "train/reward_mean": last_metrics.get("reward/mean", 0.0),
                        "train/kl": last_metrics.get("policy/kl", 0.0),
                        "train/clipfrac": last_metrics.get("policy/clipfrac", 0.0),
                        **counters,
                    }
                    try:
                        self.log_fn(logs, step=step, step_kind="optimizer_step")
                    except TypeError:
                        self.log_fn(logs, step=step)

        while step < int(max_steps) if max_steps is not None else epoch < int(epochs):
            micro_before, step_before = micro, step
            batches = list(
                iter_dynamic_batches(
                    rows,
                    lengths,
                    base_batch_size=batch_size,
                    boundaries=rcfg.bucket_boundaries,
                    bucket_batch_sizes=rcfg.bucket_batch_sizes,
                    bucket=rcfg.bucket,
                    seed=self.seed + epoch,
                )
            )
            for batch_index, batch in enumerate(batches):
                if not batch:
                    continue
                metrics = self._update_batch(batch, device, grad_accum, step=step)
                counters["rollout/batches"] += 1
                counters["samples/prompts"] += len(batch)
                for dest, source in (
                    ("samples/generated_completions", "rollout/generated_completions"),
                    ("samples/accepted_completions", "rollout/accepted_completions"),
                    ("samples/train_completions", "rollout/num_train_samples"),
                    ("samples/generated_tokens", "rollout/perf/gen_tokens"),
                ):
                    counters[dest] += metrics.get(source, 0.0)
                if metrics.get("skipped", 0.0) >= 1.0:
                    counters["rollout/skipped_batches"] += 1
                    continue
                micro += 1
                pending += 1
                weight = int(metrics.get("rollout/num_train_samples", 0))
                reward_sum += metrics.get("reward/mean", 0.0) * weight
                reward_n += weight
                last_metrics = metrics
                if pending == grad_accum:
                    update()
                    if max_steps is not None and step >= int(max_steps):
                        if batch_index == len(batches) - 1:
                            epoch += 1
                        return finish()
            epoch += 1
            stalled = micro == micro_before or (micro - micro_before >= grad_accum and step == step_before)
            empty_epochs = empty_epochs + 1 if stalled else 0
            if empty_epochs >= int(max_empty_epochs):
                raise RuntimeError("GRPO 连续无有效更新，请检查过滤条件、奖励或数值溢出；已停止避免空循环")

        if pending:
            # 最后一个不足累积窗口的梯度应按实际 micro-batch 数平均。
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(grad_accum / pending)
            update()
        if step == 0:
            raise RuntimeError("GRPO 未产生任何优化器更新，拒绝保存成功训练结果")
        return finish()

    def _update_batch(
        self,
        batch: list[dict[str, Any]],
        device: torch.device,
        grad_accum: int,
        *,
        step: int | None = None,
    ) -> dict[str, float]:
        assembled = self.pipeline.run(batch, self.model, self.tokenizer, step=step)
        if assembled is None or assembled.empty:
            return {
                **({f"rollout/{k}": float(v) for k, v in assembled.metrics.items()}
                   if assembled is not None else {}),
                "skipped": 1.0, "reward/mean": 0.0,
            }

        packed = {
            "input_ids": assembled.input_ids,
            "attention_mask": assembled.attention_mask,
            "mask": assembled.mask,
        }
        advantages = assembled.advantages
        reward_t = assembled.rewards

        with torch.no_grad():
            old_logps = self._token_logps(packed, device)
            ref_logps = self._ref_token_logps(packed, device, old_logps)

        metrics: dict[str, float] = {}
        self.model.train()
        with self._amp_context():
            policy_logps = self._token_logps(packed, device)
            loss, metrics = compute_grpo_loss(
                policy_logps, old_logps, advantages, packed["mask"],
                ref_logps=ref_logps, clip_range=self.clip_range, beta=self.beta,
            )
        scaled = loss / grad_accum
        if self.scaler is not None:
            self.scaler.scale(scaled).backward()
        else:
            scaled.backward()

        metrics["reward/mean"] = float(reward_t.mean().item()) if reward_t.numel() else 0.0
        for k, v in assembled.metrics.items():
            metrics[f"rollout/{k}"] = float(v)
        metrics["skipped"] = 0.0
        return metrics

    def _optimizer_step(self) -> bool:
        scale_before = self.scaler.get_scale() if self.scaler is not None else None
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        success = self.scaler is None or self.scaler.get_scale() >= scale_before
        if self.scheduler is not None and success:
            self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        return success

    def _amp_context(self):
        if self.mixed_precision in ("fp16", "bf16") and torch.cuda.is_available():
            dtype = torch.float16 if self.mixed_precision == "fp16" else torch.bfloat16
            try:
                return torch.autocast(device_type="cuda", dtype=dtype)
            except TypeError:
                return torch.cuda.amp.autocast(dtype=dtype)
        return nullcontext()

    def _token_logps(self, packed: dict[str, Any], device: torch.device) -> torch.Tensor:
        del device
        out = self.model(
            input_ids=packed["input_ids"],
            attention_mask=packed["attention_mask"],
        )
        return sequence_logprobs_from_logits(out.logits, packed["input_ids"])

    def _ref_token_logps(
        self,
        packed: dict[str, Any],
        device: torch.device,
        old_logps: torch.Tensor,
    ) -> torch.Tensor:
        """LoRA 时用 disable_adapter 近似参考模型；否则退回采样策略（仅 clip，无额外 ref KL）。"""
        if self.beta <= 0:
            return old_logps
        maybe = unwrap_generate_model(self.model)
        if hasattr(maybe, "disable_adapter"):
            was_training = self.model.training
            self.model.eval()
            with maybe.disable_adapter(), torch.no_grad():
                ref = self._token_logps(packed, device)
            if was_training:
                self.model.train()
            return ref
        return old_logps

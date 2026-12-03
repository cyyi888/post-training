"""动态 β 控制器：按验证集绝对 log-prob 差调整 β；该统计量不是 KL。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class DynamicBetaState:
    beta: float
    init_beta: float
    target_abs_logprob_gap: float
    adjust_rate: float
    min_beta: float
    max_beta: float
    last_abs_logprob_gap: float | None = None
    steps: int = 0


class DynamicBetaController:
    """
    纯逻辑控制器，不依赖 PyTorch。

    - 绝对 log-prob 差高于目标 110% → 加大 β
    - 绝对 log-prob 差低于目标 90% → 减小 β
    - 中间带保持不变，并裁剪到 [min_beta, max_beta]
    """

    def __init__(
        self,
        init_beta: float = 0.1,
        target_abs_logprob_gap: float = 4.0,
        adjust_rate: float = 0.1,
        min_beta: float = 0.01,
        max_beta: float = 1.0,
    ) -> None:
        self.init_beta = float(init_beta)
        self.target_abs_logprob_gap = float(target_abs_logprob_gap)
        self.adjust_rate = float(adjust_rate)
        self.min_beta = float(min_beta)
        self.max_beta = float(max_beta)
        self.beta = self._clip(self.init_beta)
        self.last_abs_logprob_gap: float | None = None
        self.steps = 0

    def _clip(self, beta: float) -> float:
        return max(self.min_beta, min(self.max_beta, float(beta)))

    def step(self, current_abs_logprob_gap: float) -> float:
        """根据验证集绝对 log-prob 差更新 β；不改变原控制规则。"""
        gap = float(current_abs_logprob_gap)
        self.last_abs_logprob_gap = gap
        high = self.target_abs_logprob_gap * 1.1
        low = self.target_abs_logprob_gap * 0.9
        if gap > high:
            self.beta *= 1.0 + self.adjust_rate
        elif gap < low:
            self.beta /= 1.0 + self.adjust_rate
        self.beta = self._clip(self.beta)
        self.steps += 1
        return self.beta

    def state_dict(self) -> dict[str, Any]:
        return asdict(
            DynamicBetaState(
                beta=self.beta,
                init_beta=self.init_beta,
                target_abs_logprob_gap=self.target_abs_logprob_gap,
                adjust_rate=self.adjust_rate,
                min_beta=self.min_beta,
                max_beta=self.max_beta,
                last_abs_logprob_gap=self.last_abs_logprob_gap,
                steps=self.steps,
            )
        )

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """仅接受当前状态格式；缺失或未知字段报错，不自动迁移。"""
        saved = DynamicBetaState(**state)
        self.init_beta = float(saved.init_beta)
        self.target_abs_logprob_gap = float(saved.target_abs_logprob_gap)
        self.adjust_rate = float(saved.adjust_rate)
        self.min_beta = float(saved.min_beta)
        self.max_beta = float(saved.max_beta)
        self.beta = self._clip(float(saved.beta))
        last = saved.last_abs_logprob_gap
        self.last_abs_logprob_gap = None if last is None else float(last)
        self.steps = int(saved.steps)

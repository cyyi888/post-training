"""不可信代码执行的显式开关；本开关本身不提供容器或沙箱。"""

from __future__ import annotations


def require_code_execution(allow_code_execution: bool = False) -> None:
    if allow_code_execution is not True:
        raise PermissionError(
            "HumanEval/code 执行默认关闭。请先在外部建立隔离环境，再显式设置 "
            "eval.allow_code_execution=true 或 training.reward.code_reward.allow_code_execution=true。"
            "该开关仅允许执行，不会自动创建沙箱。"
        )

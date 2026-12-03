#!/usr/bin/env python
"""单卡短验收：默认只展示计划，--execute 真跑并保存可提交 GitHub 的轻量证据。"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_plan(output_dir: Path, *, precision="bf16"):
    output_dir = output_dir.resolve()
    dtype = {"bf16": "bfloat16", "fp16": "float16", "no": "float32"}[precision]
    shared = [
        "model=qwen2.5-0.5b", f"model.torch_dtype={dtype}",
        f"output_dir={output_dir.as_posix()}", "wandb=disabled", "seed=12",
        "engineering.distributed=none", "engineering.gradient_accumulation_steps=1",
        f"engineering.mixed_precision={precision}", "data.max_eval_samples=2",
    ]
    plan = [{
        "name": "cpu_regression", "kind": "cpu",
        "cmd": [sys.executable, "-m", "pytest", "tests", "-q",
                "--ignore=tests/test_dpo_pipeline.py", "--ignore=tests/test_grpo_pipeline.py",
                "--ignore=tests/test_ppo_pipeline.py"],
    }]
    for algo in ("sft", "dpo", "grpo", "ppo"):
        checkpoint = output_dir / "checkpoints" / algo
        overrides = [
            f"training={algo}", f"data={'dpo_demo' if algo == 'dpo' else 'gsm8k'}", *shared,
            "training.max_steps=2", "training.num_train_epochs=1", "training.logging_steps=1",
            "training.save_strategy=no", f"data.max_train_samples={1 if algo == 'grpo' else 16}",
            f"hydra.run.dir={(output_dir / 'logs' / (algo + '_train')).as_posix()}",
        ]
        if algo != "sft":
            upstream = "sft" if algo == "dpo" else "dpo"
            overrides.append(
                f"engineering.init_from_checkpoint={(output_dir / 'checkpoints' / upstream).as_posix()}"
            )
        if algo in ("sft", "dpo"):
            overrides += ["training.eval_strategy=no", "training.max_length=512"]
        if algo == "dpo":
            overrides += ["training.max_prompt_length=256"]
        if algo == "grpo":
            overrides += [
                "training.num_generations=2", "training.max_completion_length=128",
                "training.gradient_checkpointing=true", "training.rollout.bucket=false",
                "training.rollout.require_answer_format=false",
                "training.rollout.filter_extreme_length=false",
            ]
        if algo == "ppo":
            overrides += ["training.max_completion_length=128"]
        plan.append({
            "name": f"{algo}_train", "kind": "train", "algorithm": algo,
            "checkpoint": str(checkpoint), "expected_steps": 2,
            "artifact": str(checkpoint / "train_result.json"),
            "cmd": [sys.executable, str(ROOT / "scripts/train.py"), *overrides],
        })
        report = output_dir / "logs" / f"{algo}_eval" / "eval_report.json"
        plan.append({
            "name": f"{algo}_eval", "kind": "eval", "algorithm": algo,
            "artifact": str(report), "checkpoint": str(checkpoint),
            "cmd": [sys.executable, str(ROOT / "scripts/eval.py"), "eval=gsm8k", "data=gsm8k",
                    *shared, f"eval.checkpoint={checkpoint.as_posix()}",
                    "eval.max_new_tokens=128", "eval.report_name=eval_report.json",
                    f"hydra.run.dir={report.parent.as_posix()}"],
        })
    return plan


def source_snapshot():
    def git(*args):
        proc = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
        return proc.stdout.strip() if proc.returncode == 0 else None

    files = [ROOT / "pyproject.toml"]
    for folder in ("src", "scripts", "configs", "tests"):
        files.extend(p for p in (ROOT / folder).rglob("*")
                     if p.suffix in (".py", ".yaml", ".sh", ".txt"))
    hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(files)}
    return {"git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
            "source_sha256": hashes}


def preflight(precision):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("验收需要真实 CUDA；本地可运行默认 dry-run 和 pytest")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("该验收仅支持单进程单卡，请直接运行 python，不使用 torchrun")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 GPU 不支持 BF16，请使用 --precision fp16")
    versions = {pkg: importlib.metadata.version(pkg) for pkg in (
        "torch", "trl", "transformers", "peft", "accelerate", "datasets"
    )}
    if versions["trl"] != "0.19.1":
        raise RuntimeError('请先 pip install -e ".[dev]"，本版本要求 trl==0.19.1')
    return {"python": sys.version, "packages": versions, "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda, "precision": precision}


def run_command(step, log_path, timeout):
    env = os.environ.copy()
    env["WANDB_DISABLED"] = "true"
    env["PYTHONUNBUFFERED"] = "1"
    if step["kind"] == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    with log_path.open("w", encoding="utf-8") as log, subprocess.Popen(
        step["cmd"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=os.name != "nt",
    ) as proc:
        try:
            returncode = proc.wait(timeout=timeout)
        except BaseException:
            if os.name == "nt":
                proc.kill()
            else:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
    if returncode:
        raise RuntimeError(f"{step['name']} 退出码 {returncode}；日志：{log_path}")


def validate_artifact(step):
    artifact = Path(step["artifact"])
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    metrics = payload.get("metrics") or {}
    if not metrics or any(not math.isfinite(v) for v in metrics.values() if isinstance(v, (int, float))):
        raise ValueError(f"{step['name']} 缺少有效指标或存在非有限数值")
    checkpoint = Path(step["checkpoint"])
    if Path(payload["checkpoint"]).resolve() != checkpoint.resolve():
        raise ValueError("报告 checkpoint 与本次验收路径不一致")
    if step["kind"] == "train":
        if payload.get("algorithm") != step["algorithm"] or payload.get("status") != "completed":
            raise ValueError("训练报告的算法或完成状态不一致")
        if metrics.get("train/steps") != step["expected_steps"]:
            raise ValueError("实际训练步数与验收预算不一致")
        required = {
            "sft": ("train_loss",), "dpo": ("train_loss",),
            "grpo": ("loss", "policy/kl"),
            "ppo": ("loss/policy_avg", "loss/value_avg", "objective/scores"),
        }[step["algorithm"]]
        if any(key not in metrics for key in required):
            raise ValueError("训练报告缺少算法必需的损失/奖励指标")
        if not list(checkpoint.glob("*.safetensors")) and not list(checkpoint.glob("*.bin")):
            raise ValueError("策略权重不存在")
        if step["algorithm"] == "ppo" and not (checkpoint / "ppo_value_model.pt").is_file():
            raise ValueError("PPO 价值权重不存在")
        if step["algorithm"] == "grpo" and metrics.get("samples/train_completions", 0) <= 0:
            raise ValueError("GRPO 未使用有效 completion")
    else:
        if payload.get("task") != "gsm8k" or metrics.get("num_samples") != 2:
            raise ValueError("评测任务或样本数不符合验收协议")
        if payload.get("checkpoint_kind") != "lora":
            raise ValueError("验收应通过 LoRA 分支加载本次策略权重")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="执行真实 GPU 短验收；默认只展示计划")
    parser.add_argument("--precision", choices=["bf16", "fp16", "no"], default="bf16")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--timeout-seconds", type=int, default=1800, help="全部步骤的总时限")
    args = parser.parse_args(argv)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = (args.output_dir or ROOT / "outputs/acceptance" / run_id).resolve()
    report_dir = (args.report_dir or ROOT / "reports/acceptance" / run_id).resolve()
    plan = build_plan(output_dir, precision=args.precision)
    if not args.execute:
        print(json.dumps({"status": "dry_run", "output_dir": str(output_dir),
                          "report_dir": str(report_dir), "steps": plan}, ensure_ascii=False, indent=2))
        return 0
    if args.timeout_seconds < 1:
        parser.error("timeout-seconds 必须为正整数")
    # 独立空目录保证不会拿到旧报告或覆盖现有实验。
    if output_dir.exists() or report_dir.exists():
        parser.error("output-dir / report-dir 必须是尚不存在的新目录")
    output_dir.mkdir(parents=True)
    report_dir.mkdir(parents=True)
    report = {"schema_version": 1, "status": "running", "run_id_utc": run_id,
              "scope": "single_gpu_lora_sft_dpo_grpo_ppo_gsm8k_smoke",
              "output_dir": str(output_dir), "steps": [], **source_snapshot()}
    summary = report_dir / "acceptance.json"

    def save():
        summary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    save()
    deadline = time.monotonic() + args.timeout_seconds
    try:
        report["environment"] = preflight(args.precision)
        for step in plan:
            row = {**step, "status": "running"}
            report["steps"].append(row)
            save()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("验收总时限已到")
            print(f"RUN {step['name']}", flush=True)
            run_command(step, output_dir / f"{step['name']}.log", remaining)
            if step["kind"] != "cpu":
                payload = validate_artifact(step)
                # 只复制小型 JSON，不复制模型、数据或全部日志。
                evidence = report_dir / f"{step['name']}.json"
                evidence.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
                row["evidence"] = evidence.name
            row["status"] = "passed"
            save()
            print(f"PASS {step['name']}", flush=True)
        report["status"] = "passed"
        save()
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - CLI 边界落盘失败状态并返回非零
        if report["steps"] and report["steps"][-1]["status"] == "running":
            report["steps"][-1]["status"] = "failed"
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        print(f"FAILED: {report['error']}\n报告：{summary}", file=sys.stderr)
        return 1
    print(f"短验收通过；轻量报告：{summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""汇总 coarse/fine 的同区域配对指标并生成中文对照报告。"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from coverage_rl.env import EnvConfig
from coverage_rl.statistics import paired_mean_bootstrap_ci, success_wilson_ci

POLICIES = ("rl", "sweep_nadir", "sweep_gimbal")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/r1_compare")
    parser.add_argument("--coarse-train", default="outputs/r1_train_coarse_5M")
    parser.add_argument("--fine-train", default="outputs/r1_train_fine_5M")
    return parser.parse_args(argv)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def pair_policy_rows(
    coarse_rows: list[dict[str, str]], fine_rows: list[dict[str, str]], policy: str
) -> list[tuple[dict[str, str], dict[str, str]]]:
    """按 episode 对齐，并拒绝任何区域几何/NFZ 不一致的配对。"""
    coarse = {int(row["episode"]): row for row in coarse_rows if row["policy"] == policy}
    fine = {int(row["episode"]): row for row in fine_rows if row["policy"] == policy}
    if coarse.keys() != fine.keys() or not coarse:
        raise ValueError(f"{policy} 回合集合不一致：{sorted(coarse)} != {sorted(fine)}")
    pairs = []
    for episode in sorted(coarse):
        left, right = coarse[episode], fine[episode]
        keys = ("region_hash", "region_kind", "nfz")
        if any(left[key] != right[key] for key in keys):
            raise ValueError(f"{policy} episode={episode} 区域不一致，禁止配对统计")
        pairs.append((left, right))
    return pairs


def summarize_policy(rows: list[dict[str, str]]) -> dict[str, object]:
    successes = [int(row["success"]) for row in rows]
    successful_times = [float(row["time_s"]) for row in rows if int(row["success"])]
    low, high = success_wilson_ci(sum(successes), len(successes))
    reasons = Counter(row["termination_reason"] for row in rows)
    return {
        "episodes": len(rows),
        "success_rate": float(np.mean(successes)),
        "success_wilson_95": [low, high],
        "termination_counts": dict(reasons),
        "mean_time_success": float(np.mean(successful_times)) if successful_times else None,
        "median_time_all": float(np.median([float(row["time_s"]) for row in rows])),
        "median_coverage_all": float(np.median([float(row["coverage"]) for row in rows])),
        "mean_repeat_rate": float(np.mean([float(row["repeat_rate"]) for row in rows])),
        "mean_outside_valid_rate": float(np.mean([float(row["outside_valid_rate"]) for row in rows])),
        "mean_gsd_reject_rate": float(np.mean([float(row["gsd_reject_rate"]) for row in rows])),
        "outside_region_count": sum(int(row["outside_region_count"]) for row in rows),
        "nfz_valid_count": sum(int(row["nfz_valid_count"]) for row in rows),
    }


def compare_directory(directory: Path) -> dict[str, object]:
    coarse_rows = read_rows(directory / "coarse" / "metrics.csv")
    fine_rows = read_rows(directory / "fine" / "metrics.csv")
    result: dict[str, object] = {}
    for policy in POLICIES:
        pairs = pair_policy_rows(coarse_rows, fine_rows, policy)
        coarse = [pair[0] for pair in pairs]
        fine = [pair[1] for pair in pairs]
        coverage_ci = paired_mean_bootstrap_ci(
            np.array([float(row["coverage"]) for row in fine]),
            np.array([float(row["coverage"]) for row in coarse]),
        )
        result[policy] = {
            "coarse": summarize_policy(coarse),
            "fine": summarize_policy(fine),
            "fine_minus_coarse_coverage": {
                "mean": coverage_ci[0], "bootstrap_95": list(coverage_ci[1:]),
            },
        }
    return result


def write_learning_curve(root: Path) -> None:
    """把每个检查点的三区域 RL 评估汇总为一行，保留实际样本数。"""
    fieldnames = [
        "arm", "timesteps", "episodes", "success_rate", "mean_coverage",
        "median_coverage", "mean_time_s", "median_time_s", "mean_steps",
    ]
    output = []
    for arm in ("coarse", "fine"):
        checkpoint_root = root / "checkpoints" / arm
        if not checkpoint_root.exists():
            continue
        paths = sorted(checkpoint_root.glob("*/metrics.csv"), key=lambda path: int(path.parent.name))
        for path in paths:
            rows = [row for row in read_rows(path) if row["policy"] == "rl"]
            if not rows:
                raise ValueError(f"检查点缺少 RL 指标：{path}")
            output.append({
                "arm": arm,
                "timesteps": int(path.parent.name),
                "episodes": len(rows),
                "success_rate": float(np.mean([int(row["success"]) for row in rows])),
                "mean_coverage": float(np.mean([float(row["coverage"]) for row in rows])),
                "median_coverage": float(np.median([float(row["coverage"]) for row in rows])),
                "mean_time_s": float(np.mean([float(row["time_s"]) for row in rows])),
                "median_time_s": float(np.median([float(row["time_s"]) for row in rows])),
                "mean_steps": float(np.mean([int(row["steps"]) for row in rows])),
            })
    with (root / "learning_curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output)


def training_diagnostics(directory: Path) -> dict[str, object]:
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    log = (directory / "train.log").read_text(encoding="utf-8")
    patterns = {
        "fps": r"\|\s+fps\s+\|\s+([0-9.]+)",
        "policy_entropy": r"\|\s+policy_entropy\s+\|\s+([0-9.eE+-]+)",
        "valid_action_count": r"\|\s+valid_action_count\s+\|\s+([0-9.eE+-]+)",
        "effective_action_count": r"\|\s+effective_action_count\s+\|\s+([0-9.eE+-]+)",
    }
    values = {}
    for key, pattern in patterns.items():
        matches = re.findall(pattern, log)
        values[key] = float(matches[-1]) if matches else None
    # 动作数按该次运行自己的配置计算：旧细档 3°/5°=31968，新细档 5°/15°=7020
    try:
        n_actions = EnvConfig.from_saved_config(config).n_actions
    except TypeError:
        n_actions = None
    return {
        "actual_timesteps": config["actual_timesteps"],
        "final_stage": config["final_stage"],
        "n_envs": config["n_envs"],
        "batch_size": config["batch_size"],
        "vec_env": config["vec_env"],
        "n_actions": n_actions,
        **values,
    }


def validate_gifs(root: Path) -> dict[str, object]:
    total_bytes = 0
    count = 0
    for arm in ("coarse", "fine"):
        for policy in POLICIES:
            for episode in range(10):
                path = root / "stage4" / arm / f"{policy}_ep{episode}.gif"
                with Image.open(path) as image:
                    if image.format != "GIF" or image.n_frames < 2:
                        raise ValueError(f"GIF 帧数不足：{path}")
                total_bytes += path.stat().st_size
                count += 1
    return {"count": count, "total_mb": total_bytes / 1_000_000}


def _format_rate(metrics: dict[str, object]) -> str:
    low, high = metrics["success_wilson_95"]
    return f"{metrics['success_rate']:.1%} [{low:.1%}, {high:.1%}]"


def build_report(comparison: dict[str, object], training: dict[str, object], gifs: dict[str, object]) -> str:
    lines = [
        "# GSD=10 cm 下粗/细云台离散档对照报告", "",
        "> 单训练种子、每组 5M 总环境步，只支持诊断性结论，不代表多种子收敛后的普遍优劣。", "",
        "10 cm 是有效覆盖诊断参数；100% 指 30 m required 格中心全部满足几何足迹与径向 GSD 限制，不是真实影像质检。", "",
        "## 训练配置", "",
        "| 档位 | 动作数 | 实际步数 | 最终课程阶段 | 正式平均 fps | 最终策略熵 | 合法/有效动作数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("coarse", "fine"):
        item = training[arm]
        actions = item["n_actions"]
        lines.append(
            f"| {arm} | {actions} | {item['actual_timesteps']} | {item['final_stage']} | "
            f"{item['fps']} | {item['policy_entropy']} | "
            f"{item['valid_action_count']}/{item['effective_action_count']} |"
        )
    for scope, title in (("common_stage", "共同最高课程阶段"), ("stage4", "固定 stage4 目标/泛化")):
        lines.extend(["", f"## {title}", "",
                      "| 策略 | 粗档成功率 [95% Wilson] | 细档成功率 [95% Wilson] | fine−coarse 覆盖差 [95% bootstrap] |",
                      "|---|---:|---:|---:|"])
        for policy in POLICIES:
            item = comparison[scope][policy]
            difference = item["fine_minus_coarse_coverage"]
            lines.append(
                f"| {policy} | {_format_rate(item['coarse'])} | {_format_rate(item['fine'])} | "
                f"{difference['mean']:+.4f} [{difference['bootstrap_95'][0]:+.4f}, "
                f"{difference['bootstrap_95'][1]:+.4f}] |"
            )
    lines.extend([
        "", "## 解读边界", "",
        "共同阶段用于比较两组都已达到的课程难度；固定 stage4 是目标任务/泛化口径，二者不可混为一谈。",
        "脚本基线沿用既有航线，没有针对 10 cm GSD 重新优化；它的失败不等于物理任务不可行。",
        "细档同时带来动作分辨率收益与更大策略输出/采样代价，应结合成功率和样本效率判断，不预设细档更优。", "",
        f"已检查 {gifs['count']} 个 GIF，总大小 {gifs['total_mb']:.1f} MB；均保留终止帧。", "",
        "代表性动画：[粗档 RL](stage4/coarse/rl_ep0.gif) · [细档 RL](stage4/fine/rl_ep0.gif) · [摆动基线](stage4/coarse/sweep_gimbal_ep0.gif)", "",
    ])
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    comparison = {
        scope: compare_directory(root / scope)
        for scope in ("common_stage", "stage4")
    }
    training = {
        "coarse": training_diagnostics(Path(args.coarse_train)),
        "fine": training_diagnostics(Path(args.fine_train)),
    }
    gifs = validate_gifs(root)
    write_learning_curve(root)
    (root / "comparison.json").write_text(
        json.dumps({"comparison": comparison, "training": training, "gifs": gifs},
                   ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (root / "report.md").write_text(build_report(comparison, training, gifs), encoding="utf-8")
    print(f"[compare] saved {root / 'report.md'}")


if __name__ == "__main__":
    main()

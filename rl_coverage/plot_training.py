#!/usr/bin/env python3
"""训练诊断画图：从 train 日志解析 SB3 迭代表与课程行，输出 7 张 PNG。

用法: plot_training.py <log1> [log2 ...] --out-dir <plots_dir>
图 1: 成功率 vs 步数（标课程升阶段）；图 2: 成功局均飞行时间；
图 3: 出界率/超时率；图 4: value_loss/approx_kl/clip_fraction/entropy_loss；
图 5: ep_rew_mean/ep_len_mean；图 6: path_length_km_mean/path_budget_rate（r9）；
图 7: learning_rate/clip_range。
注意：部分 diag/* 系列仅在训练配置开启对应 DiagnosticsCallback 时才有数据（缺失记为 NaN）。
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROW = re.compile(r"\|\s+(\w+/\w+|\w+)\s+\|\s+([-\d.eE+]+)\s+\|")
CURR = re.compile(r"curriculum\] episodes=(\d+) success=([\d.]+).*stage (\d+)")
SERIES = ("success_rate", "ep_rew_mean", "ep_len_mean", "success_time_mean",
          "oob_rate", "timeout_rate", "value_loss", "approx_kl",
          "clip_fraction", "entropy_loss", "path_budget_rate",
          "path_length_km_mean", "learning_rate", "clip_range")
BLUE, RED, ORANGE, GREEN, GREY = "#2b6cb0", "#c0392b", "#e67e22", "#2f855a", "#999999"


def parse_logs(paths: list[str]) -> tuple[dict[str, list[float]], list[float], list[int]]:
    """按 SB3 迭代表的 ---- 分隔线整块解析，避免块内键顺序造成跨轮错位。

    SB3 块内典型顺序为 rollout/*、diag/* 在 total_timesteps 之前，train/* 在其之后，
    因此必须以整个分隔块为单位提取 total_timesteps 与各指标，再追加到同一槽位。
    """
    series: dict[str, list[float]] = {k: [] for k in SERIES}
    steps: list[float] = []
    stages: list[int] = []
    sep = re.compile(r"^\s*-{10,}\s*$")

    def flush(block: dict[str, float], stage: int) -> None:
        if "total_timesteps" not in block:
            return
        steps.append(block["total_timesteps"])
        stages.append(stage)
        for k in SERIES:
            series[k].append(block[k] if k in block else np.nan)

    for path in paths:
        cur_stage = 0
        block: dict[str, float] = {}
        for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
            m = CURR.search(line)
            if m:
                cur_stage = int(m.group(3))
                continue
            if sep.match(line):
                flush(block, cur_stage)
                block = {}
                continue
            if "|" not in line:
                continue
            for key, val in ROW.findall(line):
                block[key] = float(val)
        flush(block, cur_stage)
    return series, steps, stages


def stage_breaks(stages: list[int]) -> list[int]:
    return [i for i in range(1, len(stages)) if stages[i] != stages[i - 1]]


def line_chart(ax, x, y, color, label):
    ax.plot(x, y, color=color, lw=1.6, label=label)
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def mark_stages(ax, steps, breaks, stages):
    for b in breaks:
        if 0 <= b < len(steps):
            ax.axvline(steps[b], color=GREY, lw=0.8, ls="--", zorder=0)
            ax.annotate(f"S{stages[b]}", (steps[b], 1.0), xycoords=("data",
                        "axes fraction"), fontsize=8, color="#666666",
                        va="top", ha="left")


def plot_two_panels(out: Path, fname: str, suptitle: str,
                    steps: list[float], breaks: list[int], stages: list[int],
                    panels: tuple[tuple[str, str, str], tuple[str, str, str]],
                    series: dict[str, list[float]]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for ax, (key, label, color) in zip(axes, panels):
        line_chart(ax, steps, series[key], color, label)
        mark_stages(ax, steps, breaks, stages)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("training steps")
    fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out-dir", default="outputs/r5_fine_bc50M/plots")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    series, steps, stages = parse_logs(args.logs)
    breaks = stage_breaks(stages)

    # 图 1: 成功率 + 升阶段
    fig, ax = plt.subplots(figsize=(8, 4))
    line_chart(ax, steps, series["success_rate"], BLUE, "success_rate")
    mark_stages(ax, steps, breaks, stages)
    ax.set_ylabel("success rate (50-episode window)")
    ax.set_xlabel("training steps")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Success rate vs training steps")
    fig.tight_layout()
    fig.savefig(out / "1_success_rate.png", dpi=150)
    plt.close(fig)

    # 图 2: 成功局均飞行时间
    fig, ax = plt.subplots(figsize=(8, 4))
    line_chart(ax, steps, series["success_time_mean"], RED,
               "success_time_mean")
    mark_stages(ax, steps, breaks, stages)
    ax.set_ylabel("mean flight time of successful episodes (s)")
    ax.set_xlabel("training steps")
    ax.set_title("Success episode flight time vs training steps")
    fig.tight_layout()
    fig.savefig(out / "2_success_time.png", dpi=150)
    plt.close(fig)

    # 图 3: 出界率 / 超时率
    fig, ax = plt.subplots(figsize=(8, 4))
    line_chart(ax, steps, series["oob_rate"], RED, "out_of_bounds")
    line_chart(ax, steps, series["timeout_rate"], ORANGE, "timeout")
    mark_stages(ax, steps, breaks, stages)
    ax.set_ylabel("rate per rollout window")
    ax.set_xlabel("training steps")
    ax.set_title("Out-of-bounds / timeout rate vs training steps")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "3_oob_timeout.png", dpi=150)
    plt.close(fig)

    # 图 4: PPO 诊断 2x2
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    panels = ((axes[0][0], "value_loss", "value loss"),
              (axes[0][1], "approx_kl", "approx KL"),
              (axes[1][0], "clip_fraction", "clip fraction"),
              (axes[1][1], "entropy_loss", "entropy loss"))
    for ax, key, name in panels:
        line_chart(ax, steps, series[key], BLUE, name)
        mark_stages(ax, steps, breaks, stages)
        ax.set_title(name, fontsize=10)
    fig.suptitle("PPO diagnostics vs training steps")
    fig.tight_layout()
    fig.savefig(out / "4_ppo_diagnostics.png", dpi=150)
    plt.close(fig)

    # 图 5–7: 回合奖励/长度、航程/预算违约率、优化器超参（每子图独立纵轴，不混双轴）
    plot_two_panels(
        out, "5_ep_reward_len.png", "Episode reward / length vs training steps",
        steps, breaks, stages,
        (("ep_rew_mean", "episode reward mean", BLUE),
         ("ep_len_mean", "episode length mean (steps)", ORANGE)),
        series,
    )
    plot_two_panels(
        out, "6_path_length_budget.png", "Path length / budget rate vs training steps",
        steps, breaks, stages,
        (("path_length_km_mean", "mean path length (km)", GREEN),
         ("path_budget_rate", "path budget violation rate", RED)),
        series,
    )
    plot_two_panels(
        out, "7_lr_clip.png", "Optimizer hyperparameters vs training steps",
        steps, breaks, stages,
        (("learning_rate", "learning rate", BLUE),
         ("clip_range", "clip range", GREY)),
        series,
    )

    print(f"parsed {len(steps)} iterations from {len(args.logs)} log(s) -> {out}")
    for k in ("success_rate", "success_time_mean", "oob_rate",
              "timeout_rate", "path_length_km_mean", "path_budget_rate"):
        vals = [v for v in series[k] if not np.isnan(v)]
        tail = f", last={vals[-1]:.4f}" if vals else " (no data yet)"
        print(f"  {k}: {len(vals)} points{tail}")


if __name__ == "__main__":
    main()

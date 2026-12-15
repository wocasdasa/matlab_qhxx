#!/usr/bin/env python3
"""训练诊断画图：从 train 日志解析 SB3 迭代表与课程行，输出 4 张 PNG。

用法: plot_training.py <log1> [log2 ...] --out-dir <plots_dir>
图 1: 成功率 vs 步数（标课程升阶段）；图 2: 成功局均飞行时间；
图 3: 出界率/超时率；图 4: value_loss/approx_kl/clip_fraction/entropy_loss。
注意：diag/* 系列从 9.6M 续跑段才开始记录（前段日志无此数据）。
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
SERIES = ("success_rate", "ep_rew_mean", "ep_len_mean", "diag/success_time_mean",
          "diag/oob_rate", "diag/timeout_rate", "value_loss", "approx_kl",
          "clip_fraction", "entropy_loss")
BLUE, RED, ORANGE, GREY = "#2b6cb0", "#c0392b", "#e67e22", "#999999"


def parse_logs(paths: list[str]) -> tuple[dict[str, list[float]], list[float], list[int]]:
    series: dict[str, list[float]] = {k: [] for k in SERIES}
    steps: list[float] = []
    stages: list[int] = []
    for path in paths:
        cur_stage = 0
        for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
            m = CURR.search(line)
            if m:
                cur_stage = int(m.group(3))
                continue
            if "|" not in line:
                continue
            rows = dict(ROW.findall(line))
            if not rows:
                continue
            ts = rows.pop("total_timesteps", None)
            if ts is not None:
                steps.append(float(ts))
                stages.append(cur_stage)
                for k in SERIES:
                    series[k].append(np.nan)
            if not steps:
                continue
            i = len(steps) - 1
            for key, val in rows.items():
                if key in series:
                    series[key][i] = float(val)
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
    ax.set_title("Success rate vs training steps (r5 fine, BC-init)")
    fig.tight_layout()
    fig.savefig(out / "1_success_rate.png", dpi=150)
    plt.close(fig)

    # 图 2: 成功局均飞行时间
    fig, ax = plt.subplots(figsize=(8, 4))
    line_chart(ax, steps, series["diag/success_time_mean"], RED,
               "success_time_mean")
    mark_stages(ax, steps, breaks, stages)
    ax.set_ylabel("mean flight time of successful episodes (s)")
    ax.set_xlabel("training steps")
    ax.set_title("Success episode flight time (recorded from 9.6M resume)")
    fig.tight_layout()
    fig.savefig(out / "2_success_time.png", dpi=150)
    plt.close(fig)

    # 图 3: 出界率 / 超时率
    fig, ax = plt.subplots(figsize=(8, 4))
    line_chart(ax, steps, series["diag/oob_rate"], RED, "out_of_bounds")
    line_chart(ax, steps, series["diag/timeout_rate"], ORANGE, "timeout")
    mark_stages(ax, steps, breaks, stages)
    ax.set_ylabel("rate per rollout window")
    ax.set_xlabel("training steps")
    ax.set_title("Out-of-bounds / timeout rate (recorded from 9.6M resume)")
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

    print(f"parsed {len(steps)} iterations from {len(args.logs)} log(s) -> {out}")
    for k in ("success_rate", "diag/success_time_mean", "diag/oob_rate",
              "diag/timeout_rate"):
        vals = [v for v in series[k] if not np.isnan(v)]
        tail = f", last={vals[-1]:.4f}" if vals else " (no data yet)"
        print(f"  {k}: {len(vals)} points{tail}")


if __name__ == "__main__":
    main()

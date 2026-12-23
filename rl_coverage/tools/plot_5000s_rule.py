#!/usr/bin/env python3
"""30 区域终评对比图（5000s 判负规则：用时 ≥5000s 一律判负），静态 PNG，中文标注。

用法:
    python tools/plot_5000s_rule.py                 # 渲染全部存在的模型到根目录 结果一览/
    python tools/plot_5000s_rule.py --only r9       # 只渲染标签含指定关键词的运行

读各方法的 30 区 metrics.csv（episode,time_s,success,...；优先 outputs/，已归档则回退 outputs_archive/），
生成三方对比图到项目根目录 结果一览/（不在 outputs/ 内，轻量保留版本管理）。
判负口径见 README「结果复现指南」：所有方法同一把尺。
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from coverage_rl.plotting import setup_cjk_fonts  # noqa: E402

setup_cjk_fonts()

RULE_S = 5000.0
CAP_S = 7000.0  # 显示帽线；超过的画在帽线处（判负区内）
BAND_TOP = 7600.0

OUT = ROOT / "outputs"
ARCH = ROOT / "outputs_archive"  # 已归档终评目录（本地保留、不上传 git）
SHOWCASE = ROOT / "结果一览"  # 轻量展示区（项目根目录，参与版本管理）
CPP_CSV = OUT / "cpp_region_30区/metrics.csv"
NADIR_CSV = OUT / "sweep_nadir_region_30区/metrics.csv"
# (标签, 相对 outputs/ 的 metrics.csv 路径, 结果一览内文件名)
RUNS = [
    ("RL r6 (20M)", "r6_终评30区/细档_argmax/metrics.csv", "r6_5000s规则_三方对比.png"),
    ("RL r6 微调 (25M)", "r6ft5M_终评30区/细档_argmax/metrics.csv", "r6ft_5000s规则_三方对比.png"),
    ("RL r7 (30M)", "r7_终评30区/细档_argmax/metrics.csv", "r7_5000s规则_三方对比.png"),
    ("RL r7 微调 (5M)", "r7ft5M_终评30区/细档_argmax/metrics.csv", "r7ft_5000s规则_三方对比.png"),
    ("RL r8-B 真实残局 (30M)", "r8b_终评30区/metrics.csv", "r8b_5000s规则_三方对比.png"),
    ("RL r9_budget 短路径预算 (5M)", "r9_budget_ft5M_终评30区/metrics.csv",
     "r9budget_5000s规则_三方对比.png"),
    ("RL r9_kappa 高κ对照 (5M)", "r9_kappa_ft5M_终评30区/metrics.csv",
     "r9kappa_5000s规则_三方对比.png"),
]
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
BASE = "#c2c2c2"
CRIT = "#dc3c3d"
C_CPP, C_RL, C_NADIR = "#257de0", "#f47230", "#00b894"


def resolve_metrics(rel_csv: str) -> Path:
    """优先取 outputs/ 当前终评；已按保留策略归档的取 outputs_archive/ 同名目录。"""
    cur = OUT / rel_csv
    if cur.is_file():
        return cur
    return ARCH / rel_csv


def load(path):
    rows = list(csv.DictReader(open(path)))
    out = {}
    for r in rows:
        ep = int(r["episode"])
        t = float(r["time_s"])
        ok = r["success"] == "1"
        # 状态: ok(<5000) | slow(完成但>=5000,判负) | timeout
        status = "ok" if (ok and t < RULE_S) else ("slow" if ok else "timeout")
        out[ep] = (t, status)
    return out


def cap_annotation(data: dict[str, dict[int, tuple[float, str]]]) -> str:
    over_cap = sorted(
        t for episode_data in data.values() for t, _ in episode_data.values() if t >= CAP_S
    )
    if not over_cap:
        return "本图无超帽用时；7k 为显示帽线"
    return (
        f"超帽用时 ({over_cap[0] / 1000:.1f}k–{over_cap[-1] / 1000:.1f}ks) "
        "画在 7k 帽线处"
    )


def render(rl_label, rl_csv, out_png):
    # cpp_region_30区 与 sweep_gimbal_region_30区 数值完全相同：CPP 基线就是区域对齐摇摆云台扫掠
    series = [("CPP 区域扫掠(摇摆云台)", CPP_CSV, C_CPP), (rl_label, rl_csv, C_RL),
              ("固定俯视(无云台)", NADIR_CSV, C_NADIR)]
    data = {name: load(path) for name, path, _ in series}
    base_name = series[0][0]
    eps_sorted = sorted(data[base_name], key=lambda e: data[base_name][e][0])

    fig = plt.figure(figsize=(14, 6.2), facecolor="#ffffff")
    gs = fig.add_gridspec(1, 2, width_ratios=[3.2, 1.0], wspace=0.08,
                          left=0.055, right=0.975, top=0.82, bottom=0.13)
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # --- 左图: 逐区用时 ---
    ax.axhspan(RULE_S, BAND_TOP, color=CRIT, alpha=0.10, lw=0)
    ax.axhline(RULE_S, color=CRIT, lw=2, ls=(0, (5, 3)))
    ax.text(len(eps_sorted) - 0.8, RULE_S + 180, "5000s 判负线:达到或超过即判负",
            color=INK2, fontsize=9, va="bottom", ha="right")

    MARK = {"ok": ("o", 38), "slow": ("^", 55), "timeout": ("X", 48)}
    YJIT = {"ok": 0.0, "slow": -170.0, "timeout": 90.0}
    x = np.arange(len(eps_sorted))
    for name, _, color in series:
        d = data[name]
        xs, ys, ms, ss = [], [], [], []
        for i, ep in enumerate(eps_sorted):
            t, status = d[ep]
            xs.append(i)
            ys.append(min(t, CAP_S) + (YJIT[status] if t >= CAP_S else 0.0))
            ms.append(MARK[status][0])
            ss.append(MARK[status][1])
        if name.startswith("CPP"):
            ax.plot(x, [min(d[e][0], CAP_S) for e in eps_sorted], color=color, lw=2,
                    zorder=2, alpha=0.85)
        for m in ("o", "^", "X"):
            idx = [i for i, mm in enumerate(ms) if mm == m]
            if idx:
                ax.scatter([xs[i] for i in idx], [ys[i] for i in idx], marker=m,
                           s=[ss[i] for i in idx], color=color, zorder=3,
                           edgecolors="white", linewidths=0.6)
    ax.set_xlim(-0.8, len(eps_sorted) - 0.2)
    ax.set_ylim(0, BAND_TOP)
    ax.set_xticks(x)
    ax.set_xticklabels([f"ep{e}" for e in eps_sorted], rotation=90, fontsize=7.5,
                       color=INK2)
    ax.set_yticks(np.arange(0, BAND_TOP, 1000))
    ax.set_yticklabels([f"{int(v/1000)}k" if v else "0" for v in np.arange(0, BAND_TOP, 1000)],
                       color=INK2, fontsize=9)
    ax.tick_params(colors=BASE, length=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(BASE)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel("飞行时间 (s)", color=INK2, fontsize=10)
    ax.text(len(eps_sorted) - 1, CAP_S + 260,
            cap_annotation(data), color=INK2, fontsize=8, ha="right")

    from matplotlib.lines import Line2D
    outcome_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=INK2,
               markeredgecolor="white", markersize=7, label="成功 (<5000s)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=INK2,
               markeredgecolor="white", markersize=8, label="完成但 ≥5000s(判负)"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor=INK2,
               markeredgecolor="white", markersize=8, label="超时(判负)"),
    ]
    leg1 = ax.legend(handles=outcome_handles, loc="upper left", bbox_to_anchor=(0.0, 0.86),
                     frameon=False, fontsize=8.5, handletextpad=0.4, labelcolor=INK2)
    ax.add_artist(leg1)
    series_handles = [Line2D([0], [0], marker="o", color=c, lw=2, markersize=6,
                             label=n) for n, _, c in series]
    ax.legend(handles=series_handles, loc="upper left", bbox_to_anchor=(0.0, 1.0),
              frameon=False, fontsize=9, handletextpad=0.4, labelcolor=INK2)

    # --- 右图: 规则内成功数 ---
    names = [n for n, _, _ in series]
    counts, means = [], []
    for name, _, _ in series:
        d = data[name]
        oks = [t for t, s in d.values() if s == "ok"]
        counts.append(len(oks))
        means.append(np.mean(oks) if oks else None)
    ypos = np.arange(len(names))[::-1]
    for y, (name, _, c), cnt, mn in zip(ypos, series, counts, means):
        ax2.plot([0, cnt], [y, y], color=c, lw=18, solid_capstyle="round", zorder=3)
        label = f"{cnt}/30 · " + (f"均时 {mn:.0f}s" if mn else "均时 —")
        if cnt > 0:
            ax2.text(cnt - 0.6, y, label, color="#ffffff", fontsize=9.5, va="center",
                     ha="right", fontweight="bold", zorder=4)
        else:
            ax2.text(cnt + 0.7, y, label, color=INK, fontsize=9.5, va="center",
                     fontweight="bold")
    ax2.set_yticks(ypos)
    ax2.set_yticklabels(names, color=INK2, fontsize=9.5)
    ax2.set_xlim(0, 34)
    ax2.set_ylim(-0.6, len(names) - 0.4)
    ax2.set_xticks([0, 10, 20, 30])
    ax2.tick_params(colors=BASE, labelsize=9)
    for lab in ax2.get_xticklabels():
        lab.set_color(INK2)
    for s in ("top", "right", "left"):
        ax2.spines[s].set_visible(False)
    ax2.spines["bottom"].set_color(BASE)
    ax2.xaxis.grid(True, color=GRID, lw=0.8)
    ax2.set_axisbelow(True)
    ax2.set_title("规则内成功数(共 30 区)", color=INK2, fontsize=10, pad=8)

    fig.suptitle("30 区域终评 — 各区飞行时间(按 CPP 用时排序)",
                 x=0.055, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.055, 0.885,
             "规则:回合用时 ≥5000s 一律判负(完成覆盖也不算)·所有方法同一把尺",
             color=INK2, fontsize=9.5)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, facecolor="#ffffff")
    plt.close(fig)
    print("saved", out_png,
          {n: (c, None if m is None else round(float(m), 1))
           for n, c, m in zip(names, counts, means)})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="生成 5000s 判负规则三方对比图到根目录 结果一览/")
    ap.add_argument("--only", nargs="*", default=None,
                    help="只渲染标签包含任一关键词的运行（默认渲染全部）")
    args = ap.parse_args(argv)
    for rl_label, rel_csv, out_name in RUNS:
        if args.only and not any(k in rl_label for k in args.only):
            continue
        rl_csv = resolve_metrics(rel_csv)
        if not rl_csv.is_file():
            print(f"skip {rl_label}: missing {rl_csv}", file=sys.stderr)
            continue
        render(rl_label, rl_csv, SHOWCASE / out_name)


if __name__ == "__main__":
    main()

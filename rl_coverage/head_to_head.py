#!/usr/bin/env python3
"""r5 验收对打：RL(BC+PPO) vs 方向优化 CPP 基线，逐局对比 + ep6 单列。

用法: head_to_head.py <r5_metrics.csv> [--cpp <cpp_metrics.csv>] [--ep6 6]
metrics.csv 列名与 evaluate._metric_row 一致（23 列）。收官 99→100% 用时
需要 traj 逐帧数据，由报告流程另行从 traj jsonl 统计，本脚本不读 traj。
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

SHADOW_EPS = {6}  # 阴影口袋困难区单列（r4 口径 ep6）


def load(path: str) -> dict[int, dict]:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    return {int(r["episode"]): r for r in rows}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("r5_metrics")
    p.add_argument("--cpp", default="outputs/r4_终评30区/细档_采样_区域基线/metrics.csv")
    args = p.parse_args()

    rl = load(args.r5_metrics)
    cpp = load(args.cpp)
    eps = sorted(set(rl) & set(cpp))
    succ = [e for e in eps if rl[e]["success"] == "1"]
    ts = sorted(float(rl[e]["time_s"]) for e in succ)
    oob = sum(1 for e in eps if rl[e]["termination_reason"] == "out_of_bounds")
    timeout = sum(1 for e in eps if rl[e]["termination_reason"] == "timeout")

    print(f"RL: {len(succ)}/{len(eps)} 成功, 出界 {oob}, 超时 {timeout}")
    if succ:
        print(f"RL 成功局均时 {sum(ts)/len(ts):.0f}s, 中位 {ts[len(ts)//2]:.0f}s")
    cpp_succ = sum(1 for e in eps if cpp[e]["success"] == "1")
    print(f"CPP: {cpp_succ}/{len(eps)} 成功")
    both = [e for e in eps if rl[e]["success"] == "1" and cpp[e]["success"] == "1"]
    if both:
        d = [float(rl[e]["time_s"]) - float(cpp[e]["time_s"]) for e in both]
        win = sum(1 for x in d if x < 0)
        print(f"双双成功 {len(both)} 局: RL 胜 {win} (均差 {np.mean(d):+.0f}s)")
    rows = [(e, float(rl[e]["time_s"]) - float(cpp[e]["time_s"]),
             float(rl[e]["time_s"]), rl[e]) for e in eps]
    rows.sort(key=lambda x: x[1])
    print("\nRL 最快的 5 局:")
    for e, d, t, r in rows[:5]:
        print(f"  ep{e}: {t:.0f}s ({d:+.0f}s vs CPP) repeat={r['repeat_rate']}")
    print("RL 最慢的 5 局:")
    for e, d, t, r in rows[-5:]:
        print(f"  ep{e}: {t:.0f}s ({d:+.0f}s vs CPP) repeat={r['repeat_rate']}")

    for e in sorted(SHADOW_EPS):
        if e in rl:
            r = rl[e]
            print(f"\n[阴影困难区单列 ep{e}] success={r['success']} t={r['time_s']}s "
                  f"cov={r['coverage']} repeat={r['repeat_rate']} "
                  f"turn={r['turn_total']} out_valid={r['outside_valid_rate']} "
                  f"new/img={r['new_per_image']} ({r['termination_reason']})")
            if e in cpp:
                print(f"  CPP 对照: t={cpp[e]['time_s']}s cov={cpp[e]['coverage']}")

    if succ:
        rep = np.mean([float(rl[e]["repeat_rate"]) for e in succ])
        trn = np.mean([float(rl[e]["turn_total"]) for e in succ])
        ovr = np.mean([float(rl[e]["outside_valid_rate"]) for e in succ])
        npi = np.mean([float(rl[e]["new_per_image"]) for e in succ])
        print(f"\nRL 均值(成功局): repeat={rep:.2f} turn={trn:.0f} "
              f"out_valid={ovr:.3f} new/img={npi:.2f}")


if __name__ == "__main__":
    main()

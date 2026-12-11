#!/usr/bin/env python
"""云台角分档实验：用 1° 步长的参考姿态，量化不同分档的覆盖能力损失。

指标
- regret  1 - capacity(网格) / capacity(参考)，越小越好
           capacity = 单个足迹最多能覆盖的 required 格数
- waste   最优姿态下拍到区域外的格子占该足迹总格数的比例
- actions 6 距离档 × 9 横向档 × 俯仰档数 × 方位档数

    python experiment_gimbal_grid.py
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coverage_rl import CoverageEnv, EnvConfig  # noqa: E402
from coverage_rl.terrain import TerrainConfig  # noqa: E402


def build(env: CoverageEnv, n_positions: int, seed: int):
    """在区域内均匀取位置，每个位置配 4 个航向。"""
    ixs, iys = np.nonzero(env.required)
    step = max(len(ixs) // max(n_positions, 1), 1)
    picks = [(int(ixs[i]), int(iys[i])) for i in range(0, len(ixs), step)][:n_positions]
    states = []
    for ix, iy in picks:
        x, y = (ix + 0.5) * env.d, (iy + 0.5) * env.d
        for h in (0.0, math.pi / 2, math.pi, -math.pi / 2):
            states.append((x, y, h))
    return states


def measure(env: CoverageEnv, states, pdeg: np.ndarray, ydeg: np.ndarray):
    """返回 (req, wasted) 两个数组，形状 (len(states), len(pdeg), len(ydeg))。"""
    req = np.zeros((len(states), len(pdeg), len(ydeg)), dtype=np.int32)
    wr = np.zeros_like(req)
    for si, (x, y, h) in enumerate(states):
        for i, pd in enumerate(pdeg):
            for j, yd in enumerate(ydeg):
                quad = env._footprint(x, y, h, math.radians(float(pd)), math.radians(float(yd)))
                sx, sy, raw, valid = env.observation_masks(quad, x, y)
                if raw.size == 0:
                    continue
                req[si, i, j] = int((valid & env.required[sx, sy]).sum())
                wr[si, i, j] = int((valid & ~env.required[sx, sy]).sum())
    return req, wr


def report(name: str, req: np.ndarray, wr: np.ndarray, pdeg, ydeg,
           ps: float, ys: float, ref_cap: np.ndarray) -> dict:
    """对给定步长取子网格，算 regret / waste / 动作数。"""
    pi = np.isclose(np.mod(pdeg, ps), 0.0) | np.isclose(np.mod(pdeg, ps), ps)
    yi = np.isclose(np.mod(ydeg, ys), 0.0) | np.isclose(np.mod(ydeg, ys), ys)
    pi[0] = yi[0] = True
    pi[-1] = yi[-1] = True
    sub, subw = req[:, pi][:, :, yi], wr[:, pi][:, :, yi]
    cap = sub.reshape(len(sub), -1).max(axis=1).astype(float)
    regret = 1.0 - cap.sum() / max(ref_cap.sum(), 1e-9)
    flat = sub.reshape(len(sub), -1)
    best = flat.argmax(axis=1)
    wflat = subw.reshape(len(sub), -1)
    waste = float(np.mean(wflat[np.arange(len(sub)), best] /
                         np.maximum(flat[np.arange(len(sub)), best] +
                                    wflat[np.arange(len(sub)), best], 1)))
    out = dict(regret=float(regret), waste=waste, n_poses=int(pi.sum() * yi.sum()),
               actions=int(6 * 9 * pi.sum() * yi.sum()))
    print(f"  {name:<28} poses={out['n_poses']:>4} actions={out['actions']:>6} "
          f"regret={out['regret']:.4f} waste={out['waste']:.3f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=4)
    ap.add_argument("--positions", type=int, default=6)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--relief", type=float, default=800.0)
    ap.add_argument("--alt-mode", choices=("asl", "agl"), default="asl")
    args = ap.parse_args()

    cfg = EnvConfig(terrain=TerrainConfig(mode="dem", target_relief_m=args.relief),
                    alt_mode=args.alt_mode, slope_gsd=True)
    env = CoverageEnv(cfg, stage=args.stage, seed=args.seed)
    env.reset(seed=args.seed)
    states = build(env, args.positions, args.seed)
    print(f"[exp] stage={args.stage} relief={env.relief:.0f} m  states={len(states)} "
          f"(=positions x 4 headings)", flush=True)

    # ---------- 俯仰轴 ----------
    print("\n=== 俯仰步长（方位固定 1° 参照，取 5 个方位）===")
    pd = np.arange(0.0, 45.0 + 1e-9, 1.0)
    yd = np.array([-90.0, -45.0, 0.0, 45.0, 90.0])
    req, wr = measure(env, states, pd, yd)
    ref_cap = req.reshape(len(states), -1).max(axis=1).astype(float)
    print(f"  参照 capacity 合计 = {ref_cap.sum():.0f} 格")
    for ps in (1, 2, 3, 4, 5, 6, 9, 15):
        report(f"pitch step {ps}°", req, wr, pd, yd, float(ps), 1.0, ref_cap)

    # ---------- 方位轴 ----------
    print("\n=== 方位步长（俯仰固定 1° 参照，取 4 个俯仰）===")
    pd2 = np.array([0.0, 15.0, 30.0, 45.0])
    yd2 = np.arange(-90.0, 90.0 + 1e-9, 1.0)
    req2, wr2 = measure(env, states, pd2, yd2)
    ref_cap2 = req2.reshape(len(states), -1).max(axis=1).astype(float)
    print(f"  参照 capacity 合计 = {ref_cap2.sum():.0f} 格")
    for ys in (1, 2, 3, 5, 7.5, 10, 15, 30):
        report(f"yaw step {ys}°", req2, wr2, pd2, yd2, 1.0, float(ys), ref_cap2)

    # ---------- 联合 ----------
    print("\n=== 联合网格（2° 参照网格，含端点）===")
    pd3 = np.arange(0.0, 45.0 + 1e-9, 2.0)
    pd3 = np.unique(np.append(pd3, 45.0))
    yd3 = np.arange(-90.0, 90.0 + 1e-9, 2.0)
    req3, wr3 = measure(env, states, pd3, yd3)
    ref_cap3 = req3.reshape(len(states), -1).max(axis=1).astype(float)
    print(f"  参照 capacity 合计 = {ref_cap3.sum():.0f} 格")
    print(f"  {'grid':<16} {'poses':>6} {'actions':>8} {'regret':>8} {'waste':>7}")
    rows = []
    for ps in (2, 4, 6, 9):
        for ys in (2, 4, 6, 10, 18):
            m = report(f"pitch {ps}° / yaw {ys}°", req3, wr3, pd3, yd3,
                       float(ps), float(ys), ref_cap3)
            rows.append((m["actions"], m["regret"], ps, ys))
    print("\n=== 动作数 vs regret 排序（regret 升序）===")
    for acts, reg, ps, ys in sorted(rows, key=lambda t: t[1]):
        print(f"  pitch={ps}° yaw={ys}°  actions={acts:>6}  regret={reg:.4f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""云台角分辨率冗余度测量：相邻姿态的足迹到底差了多少格。

判据
- 以 1° 步长遍历 (俯仰, 方位)，记录每个姿态覆盖的 required 格布尔掩码。
- 相邻姿态做异或，得到"转过去之后拍到的格子变了多少"。
- 若相邻姿态的足迹几乎重合（变化比例 < 5%），这一档就是白给的——分辨率浪费。
- 由此给出每个轴上"最小有用步长"。

    python experiment_gimbal_redundancy.py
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


def masks_for(env: CoverageEnv, x: float, y: float, h: float, pdeg, ydeg):
    """返回布尔数组 (len(pdeg), len(ydeg), nx, ny)，表示该姿态覆盖到的 required 格。"""
    out = np.zeros((len(pdeg), len(ydeg), env.nx, env.ny), dtype=bool)
    for i, pd in enumerate(pdeg):
        for j, yd in enumerate(ydeg):
            quad = env._footprint(x, y, h, math.radians(float(pd)), math.radians(float(yd)))
            sx, sy, raw, valid = env.observation_masks(quad, x, y)
            if raw.size == 0:
                continue
            out[i, j, sx, sy] = valid & env.required[sx, sy]
    return out


def diff_axis(masks: np.ndarray, axis: int, step: int):
    """沿 axis 取步长 step 的相邻姿态，算 (变化比例, 绝对差格数) 的均值。"""
    n = masks.shape[axis]
    ratios, abss = [], []
    idx = [slice(None)] * 4
    for k in range(0, n - step, step):
        a = [slice(None)] * 4
        b = [slice(None)] * 4
        a[axis] = k
        b[axis] = k + step
        A, B = masks[tuple(a)], masks[tuple(b)]
        xor = np.logical_xor(A, B)
        union = np.logical_or(A, B)
        denom = union.reshape(union.shape[0], -1).sum(axis=1)
        num = xor.reshape(xor.shape[0], -1).sum(axis=1)
        ok = denom > 0
        if ok.any():
            ratios.extend((num[ok] / denom[ok]).tolist())
            abss.extend(num[ok].tolist())
    if not ratios:
        return float("nan"), 0.0
    return float(np.mean(ratios)), float(np.median(abss))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--relief", type=float, default=800.0)
    ap.add_argument("--alt-mode", choices=("asl", "agl"), default="asl")
    ap.add_argument("--positions", type=int, default=3)
    args = ap.parse_args()

    cfg = EnvConfig(terrain=TerrainConfig(mode="dem", target_relief_m=args.relief),
                    alt_mode=args.alt_mode, slope_gsd=True)
    env = CoverageEnv(cfg, stage=args.stage, seed=args.seed)
    env.reset(seed=args.seed)

    ixs, iys = np.nonzero(env.required)
    fracs = [0.5] + [0.1 + 0.8 * i / max(args.positions - 1, 1) for i in range(1, args.positions)]
    states = []
    for f in fracs:
        k = min(int(len(ixs) * f), len(ixs) - 1)
        for h in (0.0, math.pi / 2):
            states.append(((int(ixs[k]) + 0.5) * env.d, (int(iys[k]) + 0.5) * env.d, h))
    print(f"[exp] relief={env.relief:.0f} m  states={len(states)}", flush=True)

    pdeg = np.arange(0.0, 45.0 + 1e-9, 1.0)
    yd_coarse = np.array([-90.0, -45.0, 0.0, 45.0, 90.0])
    pd_coarse = np.array([0.0, 15.0, 30.0, 45.0])
    ydeg = np.arange(-90.0, 90.0 + 1e-9, 1.0)

    print("\n=== 俯仰轴（方位取 5 个固定值）===")
    print(f"{'step':>5} {'变化比例':>9} {'中位差(格)':>11}")
    pitch_masks = [masks_for(env, x, y, h, pdeg, yd_coarse) for x, y, h in states]
    for step in (1, 2, 3, 4, 5, 6, 9):
        rs, ab = zip(*[diff_axis(m, 0, step) for m in pitch_masks])
        print(f"{step:>5} {np.nanmean(rs):>9.4f} {np.median(ab):>11.1f}")

    print("\n=== 方位轴（俯仰取 4 个固定值）===")
    print(f"{'step':>5} {'变化比例':>9} {'中位差(格)':>11}")
    yaw_masks = [masks_for(env, x, y, h, pd_coarse, ydeg) for x, y, h in states]
    for step in (1, 2, 3, 5, 7, 10, 15):
        rs, ab = zip(*[diff_axis(m, 1, step) for m in yaw_masks])
        print(f"{step:>5} {np.nanmean(rs):>9.4f} {np.median(ab):>11.1f}")


if __name__ == "__main__":
    main()

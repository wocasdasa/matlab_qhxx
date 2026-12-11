#!/usr/bin/env python
"""云台分档的可达性实验：分档变粗后，一个位置还能"够得着"多少 required 格。

对每个状态，把 1°×1° 参考网格上所有姿态的覆盖并集当作"可达集"；
候选网格取子集后，看它的并集覆盖了多少参考可达集（reach_ratio）。
reach_ratio 掉下来，说明有些格子从此拍不到，必须靠多绕路补。

同时输出 cap_loss：候选网格里单个足迹最多能覆盖的 required 格，比 1°×1° 参照网格少多少。
实测两列分工明确：方位步长主要影响 reach，俯仰步长主要影响 cap_loss。

    python experiment_gimbal_reach.py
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


def packed_masks(env: CoverageEnv, x: float, y: float, h: float, pdeg, ydeg):
    """返回 (len(pdeg), len(ydeg), nbytes) 的位打包掩码。"""
    ncell = env.nx * env.ny
    nbytes = (ncell + 7) // 8
    out = np.zeros((len(pdeg), len(ydeg), nbytes), dtype=np.uint8)
    for i, pd in enumerate(pdeg):
        for j, yd in enumerate(ydeg):
            quad = env._footprint(x, y, h, math.radians(float(pd)), math.radians(float(yd)))
            sx, sy, raw, valid = env.observation_masks(quad, x, y)
            if raw.size == 0:
                continue
            m = np.zeros((env.nx, env.ny), dtype=bool)
            m[sx, sy] = valid & env.required[sx, sy]
            out[i, j] = np.packbits(m.ravel())
    return out


def union_bits(masks: np.ndarray, pi: np.ndarray, yi: np.ndarray) -> np.ndarray:
    sub = masks[np.ix_(pi, yi)]
    flat = sub.reshape(-1, sub.shape[-1])
    return np.bitwise_or.reduce(flat, axis=0)


def popcount(b: np.ndarray) -> int:
    return int(np.unpackbits(b).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--relief", type=float, default=800.0)
    ap.add_argument("--alt-mode", choices=("asl", "agl"), default="asl")
    args = ap.parse_args()

    cfg = EnvConfig(terrain=TerrainConfig(mode="dem", target_relief_m=args.relief),
                    alt_mode=args.alt_mode, slope_gsd=True)
    env = CoverageEnv(cfg, stage=args.stage, seed=args.seed)
    env.reset(seed=args.seed)

    pdeg = np.arange(0.0, 45.0 + 1e-9, 1.0)
    ydeg = np.arange(-90.0, 90.0 + 1e-9, 1.0)

    ixs, iys = np.nonzero(env.required)
    states = []
    for f in (0.5, 0.1, 0.9):
        k = min(int(len(ixs) * f), len(ixs) - 1)
        for h in (0.0, math.pi / 2):
            states.append(((int(ixs[k]) + 0.5) * env.d, (int(iys[k]) + 0.5) * env.d, h))
    print(f"[exp] relief={env.relief:.0f} m  states={len(states)}  ref={len(pdeg)}x{len(ydeg)}", flush=True)

    packs = [packed_masks(env, x, y, h, pdeg, ydeg) for x, y, h in states]
    all_pi = np.ones(len(pdeg), bool)
    all_yi = np.ones(len(ydeg), bool)
    ref_unions = [popcount(union_bits(p, all_pi, all_yi)) for p in packs]
    # 每个姿态能覆盖的 required 格数；单个足迹最多能覆盖多少格（capacity）也用同一份参照
    caps = [np.unpackbits(p, axis=-1).reshape(len(pdeg), len(ydeg), -1).sum(axis=-1) for p in packs]
    ref_caps = [float(c.max()) for c in caps]
    print(f"[exp] 参考可达集大小: {ref_unions}", flush=True)
    print(f"[exp] 参考单足迹最大覆盖格: {ref_caps}", flush=True)

    def subset(ps, ys):
        pi = np.isclose(np.mod(pdeg, ps), 0.0) | np.isclose(np.mod(pdeg, ps), ps)
        yi = np.isclose(np.mod(ydeg, ys), 0.0) | np.isclose(np.mod(ydeg, ys), ys)
        pi[0] = yi[0] = True
        pi[-1] = yi[-1] = True
        return pi, yi

    print(f"\n{'pitch':>6} {'yaw':>5} {'poses':>6} {'actions':>8} {'reach':>7} {'cap_loss':>9}")
    rows = []
    for ps in (1, 2, 3, 5, 6, 9):
        for ys in (1, 2, 3, 5, 10, 15):
            pi, yi = subset(float(ps), float(ys))
            ratios = [popcount(union_bits(p, pi, yi)) / max(r, 1) for p, r in zip(packs, ref_unions)]
            losses = [1.0 - float(c[np.ix_(pi, yi)].max()) / max(r, 1.0) for c, r in zip(caps, ref_caps)]
            poses = int(pi.sum() * yi.sum())
            rows.append((6 * 9 * poses, float(np.mean(ratios)), float(np.mean(losses)), ps, ys))
            print(f"{ps:>6} {ys:>5} {poses:>6} {6 * 9 * poses:>8} {np.mean(ratios):>7.4f} {np.mean(losses):>9.4f}")

    print("\n=== 动作数 <= 12000 中 reach 最高的 ===")
    for acts, rr, cl, ps, ys in sorted([r for r in rows if r[0] <= 12000], key=lambda t: -t[1])[:8]:
        print(f"  pitch={ps}° yaw={ys}°  poses={acts // 54:>4}  actions={acts:>6}  reach={rr:.4f}  cap_loss={cl:.4f}")


if __name__ == "__main__":
    main()

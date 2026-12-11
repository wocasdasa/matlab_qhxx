#!/usr/bin/env python
"""查看环境实际加载的三维地形：山体阴影 + 等高线 + 一个示例区域。

    python plot_terrain.py                       # 默认 DEM 窗口
    python plot_terrain.py --relief 1200          # 更陡的窗口
    python plot_terrain.py --mode synthetic       # 合成地形
    python plot_terrain.py --out outputs/terrain.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coverage_rl.env import CoverageEnv, EnvConfig  # noqa: E402
from coverage_rl.terrain import TerrainConfig  # noqa: E402


def hillshade(h: np.ndarray, cell: float, az_deg: float = 315.0, alt_deg: float = 45.0) -> np.ndarray:
    """简单山体阴影：由高度场数值梯度与光照方向的夹角算明暗。"""
    gy, gx = np.gradient(h, cell)
    slope = np.pi / 2.0 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az = np.radians(az_deg)
    alt = np.radians(alt_deg)
    shaded = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
    return np.clip(shaded, 0.0, 1.0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("dem", "synthetic", "flat"), default="dem")
    p.add_argument("--relief", type=float, default=None, help="期望起伏（米）")
    p.add_argument("--dem-path", type=str, default=None)
    p.add_argument("--stage", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="outputs/terrain.png")
    args = p.parse_args()

    tc = TerrainConfig(mode=args.mode)
    if args.relief is not None:
        tc.target_relief_m = float(args.relief)
    if args.dem_path:
        tc.dem_path = args.dem_path
    env = CoverageEnv(EnvConfig(terrain=tc), stage=args.stage, seed=args.seed)
    env.reset(seed=args.seed)

    h = env.terrain.h
    cell = env.terrain.cell
    shade = hillshade(h, cell)
    extent = (0, h.shape[1] * cell, 0, h.shape[0] * cell)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    ax = axes[0]
    ax.imshow(shade, cmap="gray", origin="lower", extent=extent, vmin=0, vmax=1)
    im = ax.imshow(h, cmap="terrain", origin="lower", extent=extent, alpha=0.55)
    ax.set_title(f"world terrain  relief={env.terrain.relief:.0f} m  cell={cell:.0f} m")
    fig.colorbar(im, ax=ax, shrink=0.85, label="elevation (m)")

    # 叠加本回合区域的位置，说明区域是世界的随机子窗口
    ox, oy = env.terrain_offset
    W, Hh = env.nx * env.d, env.ny * env.d
    ax.add_patch(plt.Rectangle((ox, oy), W, Hh, fill=False, edgecolor="red", lw=2))

    ax = axes[1]
    ax.imshow(env.h, cmap="terrain", origin="lower",
              extent=(0, W, 0, Hh))
    xs = env.poly[:, 0]
    ys = env.poly[:, 1]
    ax.plot(np.append(xs, xs[0]), np.append(ys, ys[0]), color="black", lw=2, ls=(0, (5, 3)))
    ax.set_title(f"region {env.nx}x{env.ny} ({env.region_kind})  relief={env.relief:.0f} m  "
                 f"required={env.n_required}")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"[terrain] mode={args.mode} world_relief={env.terrain.relief:.0f} m "
          f"region_relief={env.relief:.0f} m -> {out}")


if __name__ == "__main__":
    main()

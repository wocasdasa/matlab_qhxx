"""绘图：覆盖图、禁飞区、航迹与观测点。"""

from __future__ import annotations

from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_episode(env, traj: List[Dict], path: str, title: str = "") -> None:
    d = env.d
    nx, ny = env.nx, env.ny
    img = np.full((ny, nx), np.nan)
    img[env.in_region.T] = 0.0
    cov = np.clip(env.covered, 0, 3) / 3.0
    img[env.required.T] = 0.15 + 0.85 * cov[env.required.T]
    img[env.nfz.T] = -1.0

    fig, ax = plt.subplots(figsize=(7, 7))
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("white")
    im = ax.imshow(img, origin="lower", extent=(0, nx * d, 0, ny * d), cmap=cmap, vmin=-1, vmax=1.0)
    for (x0, y0, bw, bh) in env.nfz_rects:
        ax.add_patch(plt.Rectangle((x0, y0), bw, bh, facecolor="black", edgecolor="black"))

    xs = [p["x"] for p in traj]
    ys = [p["y"] for p in traj]
    ax.plot(xs, ys, "-", color="tab:red", lw=1.2, alpha=0.9)
    ax.plot(xs[0], ys[0], "o", color="lime", ms=9, label="start")
    ax.plot(xs[-1], ys[-1], "s", color="red", ms=9, label="end")
    obs = [p for p in traj[1:] if p["new_cells"] > 0]
    if obs:
        ax.scatter([p["x"] for p in obs], [p["y"] for p in obs], s=10,
                   c=[p["pitch"] for p in obs], cmap="magma", vmin=0, vmax=env.theta_max, zorder=3)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    info = env._info()
    ax.set_title(f"{title}\ncoverage={info['coverage_fraction']:.3f}  t={info['time']:.0f}s  "
                 f"steps={info['steps']}  repeat={info['repeat_rate']:.2f}")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

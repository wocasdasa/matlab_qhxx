"""绘图：区域边界、覆盖状态、禁飞区、航迹、成像位置与相机足迹。"""

from __future__ import annotations

from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402


MAX_FOOTPRINT_OUTLINES = 60


def setup_cjk_fonts() -> None:
    """结果图中文化：指定 CJK 字体并修正负号显示。"""
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False


setup_cjk_fonts()


def plot_episode(env, traj: List[Dict], path: str, title: str = "") -> None:
    """绘制一张带完整图例的任务结果图；traj 中每个决策点都对应一次成像。"""
    d = env.d
    nx, ny = env.nx, env.ny

    # 固定离散配色，避免连续色图把“未覆盖”和“重复覆盖”混在一起。
    # 0=区域外，1=待覆盖，2=覆盖一次，3=重复覆盖，4=当前有效，5=当前 GSD 无效，6=禁飞区。
    img = np.zeros((ny, nx), dtype=int)
    img[env.required.T] = 1
    img[((env.covered == 1) & env.required).T] = 2
    img[((env.covered >= 2) & env.required).T] = 3
    img[env.nfz.T] = 6
    if env.steps > 0:
        current_point = env.traj[-1]
        current_quad = env._footprint(
            current_point["x"], current_point["y"], current_point["heading"],
            current_point["pitch"], current_point["yaw"],
        )
        sx, sy, raw, valid = env.observation_masks(
            current_quad, current_point["x"], current_point["y"]
        )
        if raw.size:
            current = img[sy, sx]
            allowed = env.in_region[sx, sy] & ~env.nfz[sx, sy]
            current[(valid & allowed).T] = 4
            current[((raw & ~valid) & allowed).T] = 5
            img[sy, sx] = current
    cmap = ListedColormap([
        "#f2f2f2", "#fdae61", "#74add1", "#313695",
        "#2ca02c", "#999999", "#252525",
    ])

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(img, origin="lower", extent=(0, nx * d, 0, ny * d),
              cmap=cmap, vmin=-0.5, vmax=6.5, interpolation="nearest")

    # 区域边界与允许飞行边界分开画，便于看出失败是否由出界造成。
    polygon = np.vstack([env.poly, env.poly[0]])
    ax.plot(polygon[:, 0], polygon[:, 1], color="black", lw=2.0,
            ls=(0, (5, 3)), zorder=3)
    x0, x1, y0, y1 = env.bounds
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                               edgecolor="gray", lw=1.2, ls=(0, (2, 3)), zorder=2))
    for (fx0, fy0, bw, bh) in env.nfz_rects:
        ax.add_patch(plt.Rectangle((fx0, fy0), bw, bh, facecolor="#252525",
                                   edgecolor="black", hatch="///", zorder=3))

    xs = [p["x"] for p in traj]
    ys = [p["y"] for p in traj]
    ax.plot(xs, ys, "-", color="#d7301f", lw=1.4, alpha=0.85, zorder=4)
    ax.plot(xs[0], ys[0], "o", color="lime", markeredgecolor="black", ms=10, zorder=7)
    ax.plot(xs[-1], ys[-1], "s", color="red", markeredgecolor="black", ms=10, zorder=7)

    # 每个决策步都成像，包括没有产生新增覆盖的步；不能只画 new_cells>0 的点。
    imaging_points = traj[1:]
    if imaging_points:
        centers = []
        for p in imaging_points:
            quad = env._footprint(p["x"], p["y"], p["heading"], p["pitch"], p["yaw"])
            centers.append(quad.mean(axis=0))
        centers = np.asarray(centers)
        ax.scatter([p["x"] for p in imaging_points], [p["y"] for p in imaging_points],
                   s=12, color="#6a3d9a", alpha=0.65, zorder=5)
        ax.scatter(centers[:, 0], centers[:, 1], s=18, marker="x",
                   color="#c51b8a", alpha=0.7, zorder=5)

        # 足迹全部画出会遮住地图，均匀抽取至多 60 个；最后一个足迹单独高亮。
        picked_indices = np.linspace(
            0, len(imaging_points) - 1,
            min(MAX_FOOTPRINT_OUTLINES, len(imaging_points)), dtype=int,
        )
        for idx in picked_indices:
            p = imaging_points[int(idx)]
            quad = env._footprint(p["x"], p["y"], p["heading"], p["pitch"], p["yaw"])
            ax.add_patch(plt.Polygon(quad, closed=True, fill=False, edgecolor="dimgray",
                                     lw=0.6, alpha=0.55, zorder=3))
            ax.plot([p["x"], centers[int(idx), 0]], [p["y"], centers[int(idx), 1]],
                    color="gray", lw=0.4, alpha=0.35, zorder=2)
        last = imaging_points[-1]
        last_quad = env._footprint(last["x"], last["y"], last["heading"],
                                   last["pitch"], last["yaw"])
        ax.add_patch(plt.Polygon(last_quad, closed=True, facecolor="none",
                                 edgecolor="#c51b8a", lw=1.8, zorder=4))

    ax.set_aspect("equal")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    info = env._info()
    if info["is_success"]:
        result = "覆盖成功"
    elif env.termination_reason == "path_budget":
        result = "失败：航程超限"
    elif info["time"] >= env.T_max:
        result = "失败：超时"
    else:
        result = "失败：出界"
    area_km2 = env.n_required * d * d / 1_000_000
    observed_km2 = int(((env.covered > 0) & env.required).sum()) * d * d / 1_000_000
    pl_km = float(info.get("path_length_m", env.cfg.V * env.t)) / 1000.0
    ax.set_title(
        f"{title} — {result}\n"
        f"飞行路径长度={pl_km:.2f} km  "
        f"覆盖率={info['coverage_fraction'] * 100:.1f}%  "
        f"已观测={observed_km2:.2f}/{area_km2:.2f} km²\n"
        f"t={info['time']:.0f}/{env.T_max:.0f}s  拍照={len(imaging_points)}次",
        fontsize=12,
    )

    handles = [
        Patch(facecolor="#fdae61", label="需求但未覆盖"),
        Patch(facecolor="#74add1", label="恰好覆盖 1 次"),
        Patch(facecolor="#313695", label="覆盖 2 次及以上"),
        Patch(facecolor="#2ca02c", label="当前观测（GSD 达标）"),
        Patch(facecolor="#999999", label="当前足迹（GSD 不达标）"),
        Patch(facecolor="#252525", label="禁飞区"),
        Line2D([0], [0], color="black", lw=2, ls=(0, (5, 3)), label="目标区域边界"),
        Line2D([0], [0], color="gray", lw=1.2, ls=(0, (2, 3)), label="允许飞行边界"),
        Line2D([0], [0], color="#d7301f", lw=1.4, label="无人机航线"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#6a3d9a",
               markersize=6, label="拍照时无人机位置"),
        Line2D([0], [0], marker="x", color="#c51b8a", lw=0,
               markersize=6, label="拍照地面中心"),
        Patch(facecolor="none", edgecolor="dimgray", label="照片足迹（60 点采样）"),
        Patch(facecolor="none", edgecolor="#c51b8a", label="最后一拍足迹"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="lime",
               markeredgecolor="black", markersize=8, label="起点"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="red",
               markeredgecolor="black", markersize=8, label="终点"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              frameon=True, fontsize=9, title="图例", title_fontsize=10)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

"""覆盖过程 GIF：逐帧读取环境当前状态，临时 PNG 落盘后编码，避免保留整段历史。"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

COLORS = {
    "outside": "#f2f2f2",
    "required": "#fdae61",
    "covered": "#74add1",
    "valid": "#2ca02c",
    "invalid": "#999999",
    "nfz": "#252525",
}


class CoverageGifWriter:
    """按步数抽帧；首帧、终止帧必留，重复 capture 不会重复写帧。"""

    def __init__(self, env, path: str | Path, stride: int, fps: int = 12) -> None:
        if stride < 1 or fps < 1:
            raise ValueError("stride 和 fps 必须为正整数")
        self.env = env
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stride = int(stride)
        self.fps = int(fps)
        self.captured_steps: list[int] = []
        self._closed = False
        self._tmp = tempfile.TemporaryDirectory(prefix="coverage_gif_")
        self._figure, self._axes = plt.subplots(figsize=(9.2, 7.2))

    def __enter__(self) -> "CoverageGifWriter":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def capture(self) -> None:
        """当前步被抽中或回合已终止时写一帧；steps=0 不伪造足迹。"""
        if self._closed:
            raise RuntimeError("GIF writer 已关闭")
        step = int(self.env.steps)
        is_terminal = self.env.termination_reason != "running"
        if self.captured_steps and self.captured_steps[-1] == step:
            return
        if step != 0 and step % self.stride != 0 and not is_terminal:
            return
        self._capture_frame()

    def _capture_frame(self) -> None:
        self._draw_frame()
        frame_path = Path(self._tmp.name) / f"{len(self.captured_steps):06d}.png"
        self._figure.savefig(frame_path, dpi=110, facecolor="white")
        self.captured_steps.append(int(self.env.steps))

    def _draw_frame(self) -> None:
        env = self.env
        ax = self._axes
        ax.clear()
        d = env.d
        image = np.zeros((env.ny, env.nx), dtype=int)
        image[env.required.T] = 1
        image[((env.covered > 0) & env.required).T] = 2
        image[env.nfz.T] = 5
        cmap = ListedColormap([
            COLORS["outside"], COLORS["required"], COLORS["covered"],
            COLORS["valid"], COLORS["invalid"], COLORS["nfz"],
        ])

        quad = None
        if env.steps > 0:
            last = env.traj[-1]
            quad = env._footprint(
                last["x"], last["y"], last["heading"], last["pitch"], last["yaw"]
            )
            sx, sy, raw, valid = env.observation_masks(quad, last["x"], last["y"])
            if raw.size:
                current = image[sy, sx]
                # 区域外与 NFZ 不叠加当前观测颜色；灰优先于绿。
                allowed = env.in_region[sx, sy] & ~env.nfz[sx, sy]
                current[(valid & allowed).T] = 3
                current[((raw & ~valid) & allowed).T] = 4
                image[sy, sx] = current

        ax.imshow(
            image, origin="lower", extent=(0, env.nx * d, 0, env.ny * d),
            cmap=cmap, vmin=-0.5, vmax=5.5, interpolation="nearest", zorder=0,
        )
        polygon = np.vstack([env.poly, env.poly[0]])
        ax.plot(polygon[:, 0], polygon[:, 1], color="black", lw=1.8,
                ls=(0, (5, 3)), zorder=4)
        for x0, y0, width, height in env.nfz_rects:
            ax.add_patch(plt.Rectangle(
                (x0, y0), width, height, facecolor=COLORS["nfz"],
                edgecolor="black", hatch="///", zorder=4,
            ))

        xs = [point["x"] for point in env.traj]
        ys = [point["y"] for point in env.traj]
        ax.plot(xs, ys, color="#d7301f", lw=1.5, zorder=5)
        ax.plot(xs[-1], ys[-1], "o", color="#d7301f", markeredgecolor="white",
                markeredgewidth=1.0, ms=8, zorder=6)
        if quad is not None:
            ax.add_patch(plt.Polygon(
                quad, closed=True, fill=False, edgecolor="black", lw=1.2, zorder=6,
            ))
            center = quad.mean(axis=0)
            ax.annotate(
                "", xy=center, xytext=env.pos,
                arrowprops=dict(arrowstyle="->", color="#6a3d9a", lw=1.6), zorder=7,
            )
            ax.plot(center[0], center[1], "x", color="#6a3d9a", ms=8, zorder=7)

        x0, x1, y0, y1 = env.bounds
        ax.set(xlim=(x0, x1), ylim=(y0, y1), xlabel="x (m)", ylabel="y (m)")
        ax.set_aspect("equal")
        info = env._info()
        area = env.n_required * d * d / 1_000_000
        observed = int(((env.covered > 0) & env.required).sum()) * d * d / 1_000_000
        ax.set_title(
            f"Gimbal-assisted coverage — {env.termination_reason}\n"
            f"coverage={info['coverage_fraction'] * 100:.1f}%  "
            f"observed/required={observed:.2f}/{area:.2f} km²  "
            f"t={env.t:.0f}s  steps={env.steps}\n"
            f"pitch={math.degrees(env.pitch):.1f}°  yaw={math.degrees(env.yaw):.1f}°  "
            f"max GSD={env.cfg.max_gsd_m:.2f} m",
            fontsize=10,
        )
        handles = [
            Patch(facecolor=COLORS["required"], label="Required / uncovered"),
            Patch(facecolor=COLORS["covered"], label="Covered history"),
            Patch(facecolor=COLORS["valid"], label="Current GSD-valid observation"),
            Patch(facecolor=COLORS["invalid"], label="Current footprint / GSD-invalid"),
            Patch(facecolor=COLORS["nfz"], label="No-fly zone"),
            Line2D([0], [0], color="#d7301f", lw=1.5, label="UAV trajectory"),
            Line2D([0], [0], color="#6a3d9a", lw=1.6, label="Optical-axis direction"),
        ]
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                  fontsize=8, frameon=True)
        self._figure.subplots_adjust(left=0.09, right=0.69, bottom=0.10, top=0.84)

    def close(self) -> None:
        if self._closed:
            return
        if not self.captured_steps or self.captured_steps[-1] != self.env.steps:
            self._capture_frame()
        frames = []
        try:
            for name in sorted(Path(self._tmp.name).glob("*.png")):
                with Image.open(name) as source:
                    frames.append(source.convert("P", palette=Image.Palette.ADAPTIVE))
            frames[0].save(
                self.path, save_all=True, append_images=frames[1:],
                duration=round(1000 / self.fps), loop=0, disposal=2, optimize=False,
            )
        finally:
            for frame in frames:
                frame.close()
            plt.close(self._figure)
            self._tmp.cleanup()
            self._closed = True

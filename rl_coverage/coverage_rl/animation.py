"""覆盖过程 GIF：逐帧读取环境当前状态，临时 PNG 落盘后编码，避免保留整段历史。"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LightSource, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

from .terrain import _bilinear_resample  # noqa: E402
from .plotting import setup_cjk_fonts  # noqa: E402

setup_cjk_fonts()

# 三维地形面板的网格边长：DEM 高度场统一重采样成 TERRAIN_MESH_N×TERRAIN_MESH_N 个节点
TERRAIN_MESH_N = 192  # 三维地形面板网格边长:192×192≈15m/格(stage4 2880m);67×67≈43m/格,15×15 实测贴地线悬浮 32m 仅调试用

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

    def __init__(self, env, path: str | Path, stride: int, fps: int = 12,
                 mesh_n: int = TERRAIN_MESH_N) -> None:
        if stride < 1 or fps < 1:
            raise ValueError("stride 和 fps 必须为正整数")
        if mesh_n < 2:
            raise ValueError("三维地形网格边长 mesh_n 至少为 2")
        self.env = env
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stride = int(stride)
        self.fps = int(fps)
        self.captured_steps: list[int] = []
        self._closed = False
        self._tmp = tempfile.TemporaryDirectory(prefix="coverage_gif_")
        self._figure = plt.figure(figsize=(14.6, 7.2))
        self._axes = self._figure.add_subplot(1, 2, 1)
        self._ax3d = self._figure.add_subplot(1, 2, 2, projection="3d")
        self._terrain = self._build_terrain_layers(env, mesh_n)

    @staticmethod
    def _build_terrain_layers(env, mesh_n: int = TERRAIN_MESH_N) -> dict:
        """一次性预计算静态地形图层：2D 底图的山体阴影、3D 面板的降采样网格。

        地形在回合内不变，逐帧只重画动态元素（轨迹/无人机/光轴/足迹）。
        三维面板用双线性重采样成 mesh_n×mesh_n（默认 192×192≈15m/格）的网格。
        """
        d = env.d
        xs = np.linspace(0.5 * d, (env.nx - 0.5) * d, mesh_n)
        ys = np.linspace(0.5 * d, (env.ny - 0.5) * d, mesh_n)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        gz = _bilinear_resample(env.h, mesh_n)
        shade = LightSource(azdeg=315, altdeg=45).shade(
            env.h.T, cmap=plt.get_cmap("terrain"), blend_mode="soft",
            vert_exag=1.2, dx=d, dy=d,
        )
        z_top = max(float(env.h.max()), float(getattr(env, "z_ref", 0.0)), 1.0) * 1.08
        return dict(gx=gx, gy=gy, gz=gz, shade=shade, z_top=z_top,
                    extent=(0, env.nx * d, 0, env.ny * d))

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
            self._terrain["shade"], origin="lower",
            extent=self._terrain["extent"], interpolation="nearest", zorder=-1,
        )
        ax.imshow(
            image, origin="lower", extent=(0, env.nx * d, 0, env.ny * d),
            cmap=cmap, vmin=-0.5, vmax=5.5, interpolation="nearest", zorder=0,
            alpha=0.82,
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
        reason_zh = {
            "running": "进行中", "success": "覆盖完成",
            "timeout": "超时判负", "out_of_bounds": "出界判负",
            "path_budget": "超预算判负",
        }.get(env.termination_reason, env.termination_reason)
        pl_km = float(info.get("path_length_m", env.cfg.V * env.t)) / 1000.0
        ax.set_title(
            f"云台辅助覆盖 — {reason_zh}\n"
            f"飞行路径长度={pl_km:.2f} km  "
            f"覆盖率={info['coverage_fraction'] * 100:.1f}%\n"
            f"t={env.t:.0f}s  步数={env.steps}  "
            f"已观测/需求={observed:.2f}/{area:.2f} km²\n"
            f"俯仰={math.degrees(env.pitch):.1f}°  偏航={math.degrees(env.yaw):.1f}°  "
            f"最大GSD={env.cfg.max_gsd_m:.2f} m",
            fontsize=10,
        )
        handles = [
            Patch(facecolor=COLORS["required"], label="需求 / 未覆盖"),
            Patch(facecolor=COLORS["covered"], label="已覆盖历史"),
            Patch(facecolor=COLORS["valid"], label="当前观测（GSD 达标）"),
            Patch(facecolor=COLORS["invalid"], label="当前足迹（GSD 不达标）"),
            Patch(facecolor=COLORS["nfz"], label="禁飞区"),
            Line2D([0], [0], color="#d7301f", lw=1.5, label="无人机轨迹"),
            Line2D([0], [0], color="#6a3d9a", lw=1.6, label="光轴指向"),
        ]
        ax.legend(handles=handles, loc="upper left", fontsize=8,
                  frameon=True, framealpha=0.9)
        self._draw_terrain_panel()
        self._figure.subplots_adjust(left=0.07, right=0.98, bottom=0.10, top=0.80,
                                     wspace=0.15)

    def _draw_terrain_panel(self) -> None:
        """右侧面板：DEM 三维表面 + 3D 轨迹 + 无人机 + 光轴/足迹落点。"""
        env = self.env
        ax = self._ax3d
        t3 = self._terrain
        ax.clear()
        ax.plot_surface(
            t3["gx"], t3["gy"], t3["gz"], cmap="terrain", linewidth=0,
            antialiased=False, alpha=0.96, zorder=1,
        )
        # 覆盖区域边框贴地投影（回合内不变，无轨迹时也绘制）
        closed = np.vstack([env.poly, env.poly[0]])
        pground = np.asarray(
            env.h_at(closed[:, 0], closed[:, 1]), dtype=float
        ) + 1.0
        ax.plot(closed[:, 0], closed[:, 1], pground, color="black", lw=1.6,
                ls=(0, (5, 3)), zorder=6)
        if env.traj:
            xs = np.array([p["x"] for p in env.traj])
            ys = np.array([p["y"] for p in env.traj])
            ground = np.asarray(env.h_at(xs, ys), dtype=float)
            if env.cfg.alt_mode == "asl":
                zs = np.maximum(env.z_ref, ground + env.min_agl)
            else:
                zs = ground + env.cfg.H
            ax.plot(xs, ys, zs, color="#d7301f", lw=1.4, zorder=5)
            ax.scatter([xs[-1]], [ys[-1]], [zs[-1]], color="#d7301f", s=36,
                       zorder=6)
            last = env.traj[-1]
            quad = env._footprint(
                last["x"], last["y"], last["heading"], last["pitch"], last["yaw"]
            )
            if quad is not None and len(quad):
                qground = np.asarray(env.h_at(quad[:, 0], quad[:, 1]),
                                     dtype=float) + 1.0
                qloop = np.vstack([quad, quad[0]])
                qz = np.append(qground, qground[0])
                ax.plot(qloop[:, 0], qloop[:, 1], qz, color="black", lw=1.2,
                        zorder=6)
                center = quad.mean(axis=0)
                cground = float(np.asarray(
                    env.h_at(center[0], center[1]), dtype=float)) + 1.0
                ax.plot([xs[-1], center[0]], [ys[-1], center[1]],
                        [zs[-1], cground], color="#6a3d9a", lw=1.6, zorder=6)
        ax.set(
            xlim=(0, env.nx * env.d), ylim=(0, env.ny * env.d),
            zlim=(0.0, t3["z_top"]),
        )
        ax.view_init(elev=42, azim=-58)
        ax.set_box_aspect((1.0, 1.0, 0.45))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zlabel("海拔 (m)", fontsize=8)
        info = env._info()
        ax.set_title(
            f"DEM 三维地形（{env.cfg.alt_mode} 模式）\n"
            f"z={info['z_uav']:.0f} m  离地高度={info['agl']:.0f} m",
            fontsize=9,
        )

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

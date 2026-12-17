"""脚本化基线：往返扫描（云台固定向下 / 云台固定摆动）。

两者都通过环境的动作接口执行：选最大距离档、按所需转角选横向档、云台按规则给目标角。
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from coverage_rl.env import CoverageEnv, wrap_angle


class SweepPolicy:
    """往返扫描基线。

    - 云台固定向下：足迹短边 w=144 m，但固定翼最小转弯直径 2R_min=300 m，航线间距不能小于它。
      因此用 2R_min 间距飞两遍，第二遍错开 R_min；两遍合起来每隔 300 m 有两条 144 m 宽的条带，
      剩余 6 m 的缝在 30 m 网格上不含格子中心，可视为全覆盖。
    - 云台固定摆动：等效幅宽 w + 2H·tanθ_max，航线间距取其 0.7 倍，但不小于 2R_min。
    - 先飞到第一条航线的起点再开始扫描，避免漏掉起始段。
    - 航线覆盖范围由 area 控制："region"（默认）按 required 格逐带裁剪——
      每条航线只扫过其覆盖带内 required 格的实际范围（端点外扩 R_min 转
      弯余量），整带无 required 格则跳过，不再横穿全世界；"world" 保留
      历史口径（0..W 全世界横扫，用于复现旧结果）。
    """

    def __init__(self, env: CoverageEnv, sweep_gimbal: bool, area: str = "region",
                 edge_margin: Optional[float] = None, orientations: Optional[int] = None):
        if area not in ("region", "world"):
            raise ValueError(f"area 必须是 'region' 或 'world'，实际为 {area!r}")
        self.env = env
        self.sweep = bool(sweep_gimbal)
        c = env.cfg
        W, Hh = env.nx * env.d, env.ny * env.d
        long_x = W >= Hh
        two_pass_spacing = 2.0 * c.R_min
        if self.sweep:
            spacing = max(two_pass_spacing, (env.w + 2.0 * c.H * math.tan(env.theta_max)) * (1.0 - c.overlap_cross))
            passes = [0.0]
            first = spacing / 2.0
        else:
            # 同一遍内航线间距 2R_min（转弯可行）；遍数取 ceil(2R_min / (w(1-o)))，各遍错开 2R_min/遍数，
            # 相邻条带间距约 w(1-o)，留出约 o·w 的横向容差给追踪误差
            spacing = two_pass_spacing
            n_passes = max(1, int(math.ceil(two_pass_spacing / (env.w * (1.0 - c.overlap_cross)))))
            passes = [i * two_pass_spacing / n_passes for i in range(n_passes)]
            first = env.w / 2.0
        span = Hh if long_x else W
        d = env.d
        margin = c.R_min if edge_margin is None else float(edge_margin)  # 端点外扩余量
        if area == "region":
            if not bool(env.required.any()):
                raise ValueError("required 为空，无法规划区域扫描航线")
            ix, iy = np.nonzero(env.required)
            centers = np.stack([(ix + 0.5) * d, (iy + 0.5) * d], axis=1)
            n_orient = 12 if orientations is None else int(orientations)
        else:
            centers = None
            n_orient = 1
        if area == "region":
            # 方向优化 boustrophedon CPP：多朝向建线、代价（总航程 + 转弯
            # U 型成本 + 进场距离）择优。单朝向时保持历史口径（世界长轴）。
            self._passes = passes
            self._first = first
            self._spacing = spacing
            best = None
            thetas = np.linspace(0.0, math.pi, max(1, n_orient), endpoint=False)
            for theta in thetas:
                theta = float(theta)
                if n_orient == 1:
                    frame_long = long_x
                else:
                    ct_, st_ = math.cos(theta), math.sin(theta)
                    px_ = ct_ * centers[:, 0] + st_ * centers[:, 1]
                    py_ = -st_ * centers[:, 0] + ct_ * centers[:, 1]
                    frame_long = (px_.max() - px_.min()) >= (py_.max() - py_.min())
                lanes_t = self._build_frame_lanes(
                    centers, theta, frame_long, along_margin=margin, micro=False)
                if not lanes_t:
                    continue
                cost_t = (sum(float(np.linalg.norm(e - s)) for s, e in lanes_t)
                          + max(len(lanes_t) - 1, 0) * math.pi * c.R_min
                          + float(np.linalg.norm(np.asarray(env.pos, dtype=float)
                                                 - lanes_t[0][0])))
                if best is None or cost_t < best[0]:
                    best = (cost_t, theta, frame_long, lanes_t)
            if best is None:
                raise RuntimeError("区域扫描未规划出任何航线，请检查 required 与 area 设置")
            _, theta, frame_long, legs = best
        else:
            theta, frame_long = 0.0, long_x
            legs = []
            direction = 1
            for off in passes:
                y = first + off
                while y < span + env.w / 2.0:
                    a, b = 0.0, (W if long_x else Hh)
                    if long_x:
                        legs.append((np.array([a, y]), np.array([b, y])) if direction > 0
                                    else (np.array([b, y]), np.array([a, y])))
                    else:
                        legs.append((np.array([y, a]), np.array([y, b])) if direction > 0
                                    else (np.array([y, b]), np.array([y, a])))
                    direction *= -1
                    y += spacing
            if not legs:
                raise RuntimeError("区域扫描未规划出任何航线，请检查 required 与 area 设置")
        self.legs = legs
        self.leg_idx = 0
        self.started = False
        # 微航线（补漏）复用主扫描的排布几何（含所选朝向）
        self._passes = passes
        self._first = first
        self._spacing = spacing
        self._long_x = frame_long
        self._theta = theta
        self._cos_t = math.cos(theta)
        self._sin_t = math.sin(theta)
        # 阶段 2（补漏）：裁剪扫描一遍后若仍有漏格（山地阴影口袋），把剩余
        # 格簇当作小区域重建局部往返微航线，端点外扩 1000m——长直线 + 每遍
        # 重新进场的相位差让固定 yaw 序列扫中主航线拍不到的格。
        if area == "region":
            self._cell_ix, self._cell_iy = ix, iy
            self._cell_xy = centers
        else:
            self._cell_ix = self._cell_iy = self._cell_xy = None
        self._mopup_margin = min(1000.0, max(W, Hh) / 4.0)
        self._mopup = False
        self._mopup_lanes: list = []
        self._mopup_idx = 0
        self._mopup_started = False
        # 两档使用同一物理角度序列，再映射到各自的最近离散档。
        physical_yaw_deg = np.array(
            [-90, -60, -30, 0, 30, 60, 90, 60, 30, 0, -30, -60], dtype=float
        )
        self.yaw_seq = [
            int(np.argmin(np.abs(env.yaw_targets - math.radians(target))))
            for target in physical_yaw_deg
        ]
        self.yaw_ptr = 0

    def _has_uncovered(self) -> bool:
        return bool(
            (self.env.covered[self._cell_ix, self._cell_iy] == 0).any()
        )

    def _build_frame_lanes(self, cells: np.ndarray, theta: float, frame_long: bool,
                           along_margin: float, micro: bool) -> list:
        """在 (-θ) 旋转帧内做带状排布（方向优化 boustrophedon），返回世界系航线。

        micro=False：主扫描——逐带裁剪到带内格范围 ± along_margin、空带跳过、
          紧邻区域外的 flank 带保留（斜视拍摄位）、排布轴上限允许 span+w/2 外伸。
        micro=True：补漏微航线——整簇包围盒 ± along_margin、排布轴外伸 w/2。
        端点旋转回世界系后夹到 env.bounds（合法活动范围）内。
        """
        env = self.env
        bx0, bx1, by0, by1 = env.bounds
        if cells is None or len(cells) == 0:
            return []
        ct, st = math.cos(theta), math.sin(theta)
        px = ct * cells[:, 0] + st * cells[:, 1]
        py = -st * cells[:, 0] + ct * cells[:, 1]
        along, track = (px, py) if frame_long else (py, px)
        # 世界系 bounds 四角旋转进帧内取范围——旋转/翻转后坐标轴不再与世界
        # 对齐，直接用原始 bounds 会把区域裁错（θ=90° 时 along 是取负的 x）
        corners = np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], float)
        cx_ = ct * corners[:, 0] + st * corners[:, 1]
        cy_ = -st * corners[:, 0] + ct * corners[:, 1]
        if frame_long:
            a_lim = (float(cx_.min()), float(cx_.max()))
            t_lo_lim, t_hi_lim = float(cy_.min()), float(cy_.max())
        else:
            a_lim = (float(cy_.min()), float(cy_.max()))
            t_lo_lim, t_hi_lim = float(cx_.min()), float(cx_.max())
        # 排布轴外伸半幅宽：世界边缘的格行需要伸出边界外的航线才够得着
        t_lo_lim -= env.w / 2.0
        t_hi_lim += env.w / 2.0
        half = self._spacing / 2.0
        a_lo = float(along.min()) - along_margin
        a_hi = float(along.max()) + along_margin
        t_lo_cell = float(track.min())
        t_hi_cell = float(track.max())
        lanes = []
        direction = 1
        for off in self._passes:
            t0 = self._first + off
            # 旋转帧内格心 track 坐标可为负：网格需下探覆盖 [t_lo_cell, …]
            # （轴对齐 θ=0 时 t_lo_cell≥0，下探的线被 t<t_lo_cell-half 过滤，
            # 行为与历史口径一致）
            shift = math.ceil((t0 - (t_lo_cell - half)) / self._spacing)
            t = t0 - max(shift, 0) * self._spacing
            if micro:
                t_top = min(t_hi_cell + self._mopup_margin, t_hi_lim)
            else:
                t_top = min(t_hi_cell + half + along_margin, t_hi_lim)
            while t <= t_top + 1e-9:
                if t < t_lo_cell - half:
                    t += self._spacing
                    continue
                if micro:
                    a0 = max(a_lo, a_lim[0])
                    a1 = min(a_hi, a_lim[1])
                else:
                    in_band = (track >= t - half) & (track < t + half)
                    if in_band.any():
                        cols = along[in_band]
                        a0 = max(float(cols.min()) - along_margin, a_lim[0])
                        a1 = min(float(cols.max()) + along_margin, a_lim[1])
                    else:
                        # flank：紧邻 required 范围外侧的带保留（斜视拍摄位）
                        near_lo = t_lo_cell - half <= t < t_lo_cell
                        near_hi = t_hi_cell < t <= t_hi_cell + half
                        if not (near_lo or near_hi):
                            t += self._spacing
                            continue
                        a0 = max(a_lo, a_lim[0])
                        a1 = min(a_hi, a_lim[1])
                    if a1 - a0 < 2.0 * env.delta:  # 极窄区域保底
                        mid = 0.5 * (a0 + a1)
                        a0 = max(mid - env.delta, a_lim[0])
                        a1 = min(mid + env.delta, a_lim[1])
                if a1 > a0:
                    pa = np.array([a0, t]) if frame_long else np.array([t, a0])
                    pb = np.array([a1, t]) if frame_long else np.array([t, a1])
                    wa = np.array([ct * pa[0] - st * pa[1], st * pa[0] + ct * pa[1]])
                    wb = np.array([ct * pb[0] - st * pb[1], st * pb[0] + ct * pb[1]])
                    # 夹到世界正方形 ± 半幅宽：覆盖世界边缘格所需的外伸上限，
                    # 同时给转弯过冲留出不到 bounds 的余量（贴 bounds 会 OOB）
                    ov = env.w / 2.0
                    wx0, wx1 = -ov, env.nx * env.d + ov
                    wy0, wy1 = -ov, env.ny * env.d + ov
                    wa[0] = min(max(wa[0], wx0), wx1)
                    wa[1] = min(max(wa[1], wy0), wy1)
                    wb[0] = min(max(wb[0], wx0), wx1)
                    wb[1] = min(max(wb[1], wy0), wy1)
                    lanes.append((wa, wb) if direction > 0 else (wb, wa))
                    direction *= -1
                t += self._spacing
        return lanes

    def _build_mopup_lanes(self) -> list:
        """对剩余未覆盖格重建局部微航线（主扫描同款几何与朝向）。"""
        if self._cell_xy is None:
            return []
        mask = self.env.covered[self._cell_ix, self._cell_iy] == 0
        cells = self._cell_xy[mask]
        if not len(cells):
            return []
        return self._build_frame_lanes(
            cells, self._theta, self._long_x,
            along_margin=self._mopup_margin, micro=True,
        )

    def _mopup_lane_target(self) -> np.ndarray:
        """微航线跟踪：同主航线逻辑；扫完一遍仍有漏格则按当前剩余重建。"""
        env = self.env
        if not self._mopup_lanes:  # 防御：重建出空集时回主航线首点
            self._mopup = False
            return self.legs[0][0]
        if not self._mopup_started:
            s = self._mopup_lanes[self._mopup_idx][0]
            if np.linalg.norm(env.pos - s) < 1.5 * env.cfg.R_min:
                self._mopup_started = True
            else:
                return s
        while True:
            s, e = self._mopup_lanes[self._mopup_idx]
            u = (e - s) / np.linalg.norm(e - s)
            proj = float(np.dot(env.pos - s, u))
            L = float(np.linalg.norm(e - s))
            if proj >= L - env.delta:
                if self._mopup_idx < len(self._mopup_lanes) - 1:
                    self._mopup_idx += 1
                else:
                    # 一遍微扫完：剩余集合已变化，重建后从头再来
                    self._mopup_lanes = self._build_mopup_lanes()
                    if not self._mopup_lanes:  # 已无漏格：env 即将终止
                        return self.legs[0][0]
                    self._mopup_idx = 0
                    self._mopup_started = False
                    return self._mopup_lanes[0][0]
                continue
            break
        s, e = self._mopup_lanes[self._mopup_idx]
        L = float(np.linalg.norm(e - s))
        u = (e - s) / L
        proj = float(np.clip(np.dot(env.pos - s, u), 0.0, L))
        lookahead = min(L - proj, 1.0 * env.cfg.R_min)
        return s + u * (proj + lookahead)

    def _target(self) -> np.ndarray:
        env = self.env
        if self._mopup:
            return self._mopup_lane_target()
        s, e = self.legs[self.leg_idx]
        if not self.started:
            if np.linalg.norm(env.pos - s) < 1.5 * env.cfg.R_min:
                self.started = True
            else:
                return s
        while True:
            s, e = self.legs[self.leg_idx]
            u = (e - s) / np.linalg.norm(e - s)
            proj = float(np.dot(env.pos - s, u))
            L = float(np.linalg.norm(e - s))
            if proj >= L - env.delta:
                if self.leg_idx < len(self.legs) - 1:
                    self.leg_idx += 1
                else:
                    # 扫完一遍仍有漏格：对剩余簇切微航线补漏（不再重扫全程）
                    self.leg_idx = 0
                    self.started = False
                    if self._cell_xy is not None and self._has_uncovered():
                        self._mopup = True
                        self._mopup_lanes = self._build_mopup_lanes()
                        if not self._mopup_lanes:
                            return self.legs[0][0]
                        self._mopup_idx = 0
                        self._mopup_started = False
                        return self._mopup_lanes[0][0]
                    return self.legs[0][0]
                continue
            break
        s, e = self.legs[self.leg_idx]
        L = float(np.linalg.norm(e - s))
        u = (e - s) / L
        proj = float(np.clip(np.dot(env.pos - s, u), 0.0, L))
        lookahead = min(L - proj, 1.0 * env.cfg.R_min)  # 2R_min 会在转弯段绕行约 3 倍距离，导致基线超时
        return s + u * (proj + lookahead)

    def act(self) -> np.ndarray:
        env, c = self.env, self.env.cfg
        target = self._target()
        desired = math.atan2(target[1] - env.pos[1], target[0] - env.pos[0])
        turn = wrap_angle(desired - env.heading)

        if c.lock_gimbal:
            pitch_idx, yaw_idx = 0, (c.n_yaw - 1) // 2
            cone = env.upper_step
        elif self.sweep:
            pitch_idx = c.n_pitch - 1
            yaw_idx = self.yaw_seq[self.yaw_ptr % len(self.yaw_seq)]
            self.yaw_ptr += 1
            pitch_t, yaw_t = env.pitch_targets[pitch_idx], env.yaw_targets[yaw_idx]
            dt = max(abs(pitch_t - env.pitch) / env.omega_p, abs(yaw_t - env.yaw) / env.omega_y)
            cone = c.V * dt
        else:
            pitch_idx, yaw_idx = 0, (c.n_yaw - 1) // 2
            cone = c.V * max(abs(env.pitch_targets[0] - env.pitch) / env.omega_p,
                             abs(env.yaw_targets[yaw_idx] - env.yaw) / env.omega_y)
        if c.fixed_step_time is not None:
            cone = c.V * c.fixed_step_time
        cone = min(cone, env.upper_step)
        rho = max(cone, env.delta)
        phi = float(np.clip(turn, -rho / c.R_min, rho / c.R_min))
        lat_frac = phi * c.R_min / rho
        lat_idx = int(np.argmin(np.abs(env.lat_fracs - lat_frac)))
        action = np.array([c.n_dist - 1, lat_idx, pitch_idx, yaw_idx])
        mask = env.action_masks()
        if not mask[env._mask_index(action)]:
            # 被屏蔽时退回直飞中间档，再不行就取第一个可行动作
            action[1] = (c.n_lat - 1) // 2
            if not mask[env._mask_index(action)]:
                return int(np.argmax(mask))
        return env._mask_index(action)


def run_scripted_episode(
    env: CoverageEnv,
    policy: Optional[SweepPolicy],
    max_steps: int = 20000,
    reset_seed: Optional[int] = None,
    on_step=None,
):
    """运行脚本策略；首帧和每步后触发回调，返回 (info, traj)。

    reset_seed 非 None 时先 env.reset(seed=reset_seed)（区域随种子重建，
    与预先构造的 SweepPolicy 规划区一致）；为 None 时**不重置**——沿用
    调用方已重置的状态（无 seed 的 reset 会推进 RNG 重画区域，导致
    区域感知基线规划区与飞行区错位）。
    """
    if reset_seed is not None:
        env.reset(seed=reset_seed)
    if policy is None:
        policy = SweepPolicy(env, sweep_gimbal=False)
    if on_step is not None:
        on_step(env)
    info = env._info()
    for _ in range(max_steps):
        action = policy.act()
        obs, reward, terminated, truncated, info = env.step(action)
        if on_step is not None:
            on_step(env)
        if terminated or truncated:
            break
    return info, env.traj

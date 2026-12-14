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
                 edge_margin: Optional[float] = None):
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
            occ = env.required  # (nx, ny)，x-major
            if not bool(occ.any()):
                raise ValueError("required 为空，无法规划区域扫描航线")
            # 遍历轴 = 航线飞行方向；span 轴 = 航线排布方向。long_x 时航线
            # 沿 x 飞、按 y 分带，遍历轴对应 occ 的 axis0（x）。
            trav = occ if long_x else occ.T  # (遍历轴, span 轴)
            span_idx = np.flatnonzero(trav.any(axis=0))
            s_lo = float(span_idx[0] * d)
            s_hi = float((span_idx[-1] + 1) * d)
        else:
            trav = None
            s_lo, s_hi = 0.0, span
        legs = []
        direction = 1
        for off in passes:
            y = first + off
            limit = (min(s_hi + spacing / 2.0 + margin, span + env.w / 2.0)
                     if area == "region" else span + env.w / 2.0)
            while y < limit:
                if area == "region":
                    if y < s_lo - spacing / 2.0:
                        y += spacing
                        continue
                    band_lo = max(y - spacing / 2.0, 0.0)
                    band_hi = min(y + spacing / 2.0, trav.shape[0] * d)
                    # 覆盖带内（格心落于 [band_lo, band_hi)）的 required 格列范围
                    i0 = int(math.ceil(band_lo / d - 0.5))
                    i1 = max(int(math.ceil(band_hi / d - 0.5)), i0 + 1)
                    cols = np.flatnonzero(trav[:, i0:i1].any(axis=1))
                    if cols.size == 0:
                        # 紧邻 required 范围外侧的 flank 航道保留（斜视几何
                        # 需要从区域外拍摄边缘/遮挡格），更远的空带跳过
                        flank = (s_lo - spacing / 2.0 - margin <= y < s_lo) or (
                            s_hi <= y < s_hi + spacing / 2.0 + margin
                        )
                        if not flank:
                            y += spacing
                            continue
                        cols = np.flatnonzero(trav.any(axis=1))
                        if cols.size == 0:
                            y += spacing
                            continue
                    a = max(float(cols[0] * d) - margin, 0.0)
                    b = min(float((cols[-1] + 1) * d) + margin, trav.shape[0] * d)
                    if b - a < 2.0 * env.delta:  # 极窄区域保底：至少能排一个步长的航线
                        mid = 0.5 * (cols[0] + cols[-1] + 1) * d
                        a = max(mid - env.delta, 0.0)
                        b = min(mid + env.delta, trav.shape[0] * d)
                else:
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
        # 微航线（补漏）复用主扫描的排布几何
        self._passes = passes
        self._first = first
        self._spacing = spacing
        self._long_x = long_x
        # 阶段 2（补漏）：裁剪扫描一遍后若仍有漏格（山地阴影口袋），把剩余
        # 格簇当作小区域重建局部往返微航线，端点外扩 1000m——长直线 + 每遍
        # 重新进场的相位差让固定 yaw 序列扫中主航线拍不到的格（与 edge_margin
        # 探针验证的机制一致）。不重启 mop-up 时为零开销（一遍扫净就不进入）。
        if area == "region":
            ix, iy = np.nonzero(env.required)
            self._cell_ix, self._cell_iy = ix, iy
            self._cell_xy = np.stack([(ix + 0.5) * d, (iy + 0.5) * d], axis=1)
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

    def _build_mopup_lanes(self) -> list:
        """对剩余未覆盖格重建局部往返微航线。

        排布几何（passes/first/spacing）与主扫描完全一致（nadir 多遍交错、
        sweep 带宽重叠均保留），只是横跨范围缩到剩余簇包围盒、沿飞行轴
        端点外扩 mopup_margin。
        """
        env = self.env
        d = env.d
        W, Hh = env.nx * d, env.ny * d
        mask = env.covered[self._cell_ix, self._cell_iy] == 0
        xy = self._cell_xy[mask]
        if not len(xy):
            return []
        m = self._mopup_margin
        along_hi_lim = W if self._long_x else Hh
        # 排布轴与主扫描一致地允许半幅宽外伸：世界边缘的格行需要伸出
        # 边界外的航线才够得着（主扫描 limit 即 span + env.w/2）
        track_lo_lim = -env.w / 2.0
        track_hi_lim = (Hh if self._long_x else W) + env.w / 2.0
        if self._long_x:
            l_lo = max(float(xy[:, 0].min()) - m, 0.0)
            l_hi = min(float(xy[:, 0].max()) + m, along_hi_lim)
            t_lo = max(float(xy[:, 1].min()) - m, track_lo_lim)
            t_hi = min(float(xy[:, 1].max()) + m, track_hi_lim)
        else:
            l_lo = max(float(xy[:, 1].min()) - m, 0.0)
            l_hi = min(float(xy[:, 1].max()) + m, along_hi_lim)
            t_lo = max(float(xy[:, 0].min()) - m, track_lo_lim)
            t_hi = min(float(xy[:, 0].max()) + m, track_hi_lim)
        lanes = []
        direction = 1
        for off in self._passes:
            t = self._first + off
            while t <= t_hi + 1e-9:
                if t >= t_lo - self._spacing / 2.0:
                    a = np.array([l_lo, t]) if self._long_x else np.array([t, l_lo])
                    b = np.array([l_hi, t]) if self._long_x else np.array([t, l_hi])
                    lanes.append((a, b) if direction > 0 else (b, a))
                    direction *= -1
                t += self._spacing
        if not lanes:  # 排布轴过窄时保底一条中线
            mid = 0.5 * (t_lo + t_hi)
            a = np.array([l_lo, mid]) if self._long_x else np.array([mid, l_lo])
            b = np.array([l_hi, mid]) if self._long_x else np.array([mid, l_hi])
            lanes.append((a, b))
        return lanes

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

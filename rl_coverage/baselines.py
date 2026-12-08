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
    """

    def __init__(self, env: CoverageEnv, sweep_gimbal: bool):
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
        legs = []
        direction = 1
        for off in passes:
            y = first + off
            while y < span + env.w / 2.0:
                if long_x:
                    legs.append((np.array([0.0, y]), np.array([W, y])) if direction > 0
                                else (np.array([W, y]), np.array([0.0, y])))
                else:
                    legs.append((np.array([y, 0.0]), np.array([y, Hh])) if direction > 0
                                else (np.array([y, Hh]), np.array([y, 0.0])))
                direction *= -1
                y += spacing
        self.legs = legs
        self.leg_idx = 0
        self.started = False
        # 两档使用同一物理角度序列，再映射到各自的最近离散档。
        physical_yaw_deg = np.array(
            [-90, -60, -30, 0, 30, 60, 90, 60, 30, 0, -30, -60], dtype=float
        )
        self.yaw_seq = [
            int(np.argmin(np.abs(env.yaw_targets - math.radians(target))))
            for target in physical_yaw_deg
        ]
        self.yaw_ptr = 0

    def _target(self) -> np.ndarray:
        env = self.env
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
                    self.leg_idx = 0  # 扫完一遍仍有漏格：从头重扫
                    self.started = False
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
    """显式重置后运行脚本策略；首帧和每步后触发回调，返回 (info, traj)。"""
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

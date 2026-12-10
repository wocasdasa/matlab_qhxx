"""固定翼云台辅助区域覆盖环境（Gymnasium）。

模型口径与研究内容文档一致：
- 固定翼：空速 V 恒定；航向变化率不超过 V/R_min；不能悬停、不能倒退。
- 云台：二自由度，俯仰轴（相对天底，0 为竖直向下）与方位轴（相对机头）。
- 可达锥：锥高 = 云台从当前指向转到新指向所需时间 × V；半锥角 = 锥高 / R_min。
- 动作：在锥内按最小分辨率 delta 选下一个航路点（观测位置），并给出云台目标角。
- 成像：只在航路点成像。若航路点早于云台转到位，按到达时刻已转到的角度成像
  （相当于在转动途中观测）；下一个决策从实际到达的云台角出发。
- 覆盖记账：足迹为相机视场四角射线与地面求交得到的凸四边形（梯形），
  格子中心落入四边形即记为覆盖一次。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

DEG = math.pi / 180.0


def wrap_angle(a: float) -> float:
    """把角度归一到 (-pi, pi]。"""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def points_in_polygon(px: np.ndarray, py: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """射线法判断点是否在多边形内（向量化的边循环，不依赖 matplotlib）。"""
    inside = np.zeros(px.shape, dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = (y1 > py) != (y2 > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_int = (x2 - x1) * (py - y1) / (y2 - y1) + x1
        inside ^= cond & (px < x_int)
    return inside


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Andrew 单调链求凸包。"""
    pts = sorted(set(map(tuple, np.round(points, 6))))
    if len(pts) <= 2:
        return np.array(pts, dtype=float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[Tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: List[Tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=float)


@dataclass
class EnvConfig:
    # 几何与运动
    cell_size: float = 30.0          # 网格边长 d (m)
    min_step_m: float = 20.0         # 最小步长下限 delta (m)
    V: float = 19.4                  # 空速 (m/s)，CW-25E 巡航
    R_min: float = 150.0             # 最小转弯半径 (m)
    H: float = 300.0                 # 离地高度 (m)
    # 云台
    omega_pitch_deg: float = 60.0    # 俯仰轴角速度 (deg/s)
    omega_yaw_deg: float = 60.0      # 方位轴角速度 (deg/s)
    theta_max_deg: float = 45.0      # 俯仰上限（相对天底）
    psi_max_deg: float = 90.0        # 方位上限（相对机头）
    camera_recovery_s: float = 0.7   # 相机恢复时间 (s)，加在云台转动时间之后
    gimbal_angle_res_deg: float = 1.0  # 物理最小转角，决定 delta 的第二项
    gimbal_grid: str = "coarse"      # coarse=9°/30°；fine=按下面两个步长（默认 3°/5°=旧细档）
    fine_pitch_step_deg: float = 3.0  # fine 网格俯仰步长；默认 3° 复现旧细档（16 档），旧模型可复评
    fine_yaw_step_deg: float = 5.0    # fine 网格方位步长；默认 5° 复现旧细档（37 档）
    # 相机（DJI P1 配 DL 50mm 的视场）
    alpha_short_deg: float = 13.5    # 短边视场半角
    alpha_long_deg: float = 19.75    # 长边视场半角
    gsd_nadir_m: float = 0.0264      # H=300 m、像元 4.4 μm、50 mm 焦距
    max_gsd_m: float = 0.10          # 超过此径向 GSD 的几何足迹不计有效覆盖
    overlap_along: float = 0.3       # 沿航迹重叠率
    overlap_cross: float = 0.3        # 横向重叠率（基线扫描间距用）
    # 动作分档
    n_dist: int = 6                  # 距离档位：锥高的 0.5 ~ 1.0
    n_lat: int = 9                   # 横向档位：-1 ~ 1 倍半锥角
    # 观测
    n_local: int = 16                # 局部覆盖图边长（格）
    n_global: int = 32                # 全局降采样覆盖图边长（块）：大区域下保持全局可分辨
    # 回合
    start_margin_cells: int = 6       # 起点在区域外包框外的距离（格）
    bounds_margin_cells: int = 20     # 允许活动范围相对区域外包框的余量（格）
    coverage_target: float = 1.0      # 最终阶段：100% required 格子有效覆盖才成功
    cov_target_start: float = 0.8     # stage0 的覆盖门槛，随课程线性升到 coverage_target
    time_limit_factor: float = 3.0    # 时间上限 = 往返扫描估算时间 × 该系数
    # 奖励权重
    w_new: float = 100.0              # 全部覆盖累计 +100
    w_approach: float = 1.0           # 向最近未覆盖格逼近的距离塑形（势函数型，每格 +1）
    w_turn: float = 1.0               # 每步 |phi|/pi 的扣分
    w_repeat: float = 20.0            # 重复覆盖比例的扣分
    w_step: float = 0.02              # 每步固定扣分（时间代价）
    bonus_success: float = 50.0
    success_bonus_min_frac: float = 0.25  # 成功奖下限比例：拖到时限只拿 25%
    penalty_fail: float = -20.0
    penalty_oob: float = -5.0         # 出界专用扣分（低于超时罚，避免"躲界内转圈"局部最优）
    # 基线用：固定步长 / 锁定云台
    fixed_step_time: Optional[float] = None  # 给定则步长 = V × 该时间，云台视为已转到位
    lock_gimbal: bool = False               # True 时云台锁定竖直向下
    # r3 速度与快门开关（默认关 = 旧行为，保证旧模型可复评）
    w_time: float = 0.0           # 按秒计费：每步 -w_time × Δt_sim；>0 时替代 w_step
    enforce_settle: bool = False  # True: 未等相机稳定（转动+恢复）的拍照动作被 mask
    obs_feedback: bool = False    # True: 观测追加 last_new/last_rejected 两维标量

    @staticmethod
    def _angles_with_endpoint(lo: float, hi: float, step: float) -> np.ndarray:
        values = np.arange(lo, hi, step, dtype=float)
        if values.size == 0 or values[-1] < hi - 1e-9:
            values = np.append(values, hi)
        return values

    def pitch_angles_deg(self) -> np.ndarray:
        if self.gimbal_grid == "fine":
            return self._angles_with_endpoint(0.0, self.theta_max_deg, self.fine_pitch_step_deg)
        return np.linspace(0.0, self.theta_max_deg, 6)

    def yaw_angles_deg(self) -> np.ndarray:
        if self.gimbal_grid == "fine":
            return self._angles_with_endpoint(-self.psi_max_deg, self.psi_max_deg, self.fine_yaw_step_deg)
        return np.linspace(-self.psi_max_deg, self.psi_max_deg, 7)

    @property
    def n_pitch(self) -> int:
        return len(self.pitch_angles_deg())

    @property
    def n_yaw(self) -> int:
        return len(self.yaw_angles_deg())


class CoverageEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: Optional[EnvConfig] = None, stage: int = 0, seed: Optional[int] = None):
        super().__init__()
        self.cfg = config or EnvConfig()
        c = self.cfg
        if c.gimbal_grid not in {"coarse", "fine"}:
            raise ValueError(f"gimbal_grid 必须是 coarse 或 fine，收到 {c.gimbal_grid!r}")
        if c.fine_pitch_step_deg <= 0.0 or c.fine_yaw_step_deg <= 0.0:
            raise ValueError("fine 网格步长必须为正数")
        if c.gsd_nadir_m <= 0.0:
            raise ValueError("gsd_nadir_m 必须为正数")
        if c.max_gsd_m < c.gsd_nadir_m:
            raise ValueError("max_gsd_m 不能小于 gsd_nadir_m，否则正下视也无效")
        self.d = c.cell_size
        self.delta = max(c.min_step_m, c.V * (c.gimbal_angle_res_deg / c.omega_pitch_deg))
        # 最短步长时间：相机最小拍摄间隔 = delta / V，保证没有"零步长原地连拍"的动作
        self.t_dwell = self.delta / c.V
        self.omega_p = c.omega_pitch_deg * DEG
        self.omega_y = c.omega_yaw_deg * DEG
        self.theta_max = c.theta_max_deg * DEG
        self.psi_max = c.psi_max_deg * DEG
        self.a_s = c.alpha_short_deg * DEG
        self.a_l = c.alpha_long_deg * DEG
        self.w = 2.0 * c.H * math.tan(self.a_s)             # 足迹短边（下视）
        self.L_track = self.w                                 # 沿航迹可用长度（保守取短边）
        self.upper_step = (1.0 - c.overlap_along) * self.L_track
        self.max_slant_range_sq = c.H**2 * (c.max_gsd_m / c.gsd_nadir_m)
        self.max_slant_range = math.sqrt(self.max_slant_range_sq)
        self.max_ground_range = math.sqrt(self.max_slant_range_sq - c.H**2)

        # 动作档位
        self.dist_fracs = np.linspace(0.5, 1.0, c.n_dist)
        self.lat_fracs = np.linspace(-1.0, 1.0, c.n_lat)
        self.pitch_targets = c.pitch_angles_deg() * DEG
        self.yaw_targets = c.yaw_angles_deg() * DEG
        self.nvec = (c.n_dist, c.n_lat, c.n_pitch, c.n_yaw)
        # 用单个 Discrete 表示四维动作的展平组合，掩码语义与 MultiDiscrete 的 C 序展平一致
        self.action_space = spaces.Discrete(int(np.prod(self.nvec)))

        n_loc = 2 * c.n_local * c.n_local
        n_glob = 2 * c.n_global * c.n_global
        self.n_scalar = 14 if c.obs_feedback else 12  # obs_feedback: +last_new/last_rejected
        self.obs_dim = n_loc + n_glob + self.n_scalar
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32)

        # 课程阶段
        self.stages = self.default_stages()
        self.stage = 0
        self.episode_stage = 0
        self.episode_cov_target = self._cov_target_for(0)
        self.set_stage(stage)

        self.reset(seed=seed)

    # ------------------------------------------------------------------ 区域
    @staticmethod
    def default_stages() -> List[Dict]:
        return [
            dict(nx=24, ny=24, shapes=("rect",), nfz_max=0),
            dict(nx=40, ny=40, shapes=("rect", "convex"), nfz_max=0),
            dict(nx=64, ny=64, shapes=("rect", "convex", "concave"), nfz_max=0),
            dict(nx=96, ny=96, shapes=("rect", "convex", "concave"), nfz_max=0),
            dict(nx=134, ny=134, shapes=("convex", "concave"), nfz_max=0),
        ]

    @property
    def n_stages(self) -> int:
        return len(self.stages)

    def set_stage(self, stage: int) -> None:
        self.stage = int(np.clip(stage, 0, self.n_stages - 1))

    def _cov_target_for(self, stage: int) -> float:
        """课程化覆盖门槛：stage0 取 cov_target_start，线性升到最终阶段的 coverage_target。"""
        span = max(self.n_stages - 1, 1)
        frac = min(max(stage, 0), span) / span
        return self.cfg.cov_target_start + (self.cfg.coverage_target - self.cfg.cov_target_start) * frac

    def _make_polygon(self, kind: str, rng: np.random.Generator, W: float, Hh: float) -> np.ndarray:
        if kind == "rect":
            return np.array([[0.0, 0.0], [W, 0.0], [W, Hh], [0.0, Hh]])
        cx, cy = W / 2.0, Hh / 2.0
        n = int(rng.integers(10, 16))
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        lo, hi = (0.7, 1.0) if kind == "convex" else (0.45, 1.0)
        rx, ry = 0.5 * W * rng.uniform(0.9, 1.0), 0.5 * Hh * rng.uniform(0.9, 1.0)
        r = rng.uniform(lo, hi, n)
        pts = np.stack([cx + rx * r * np.cos(ang), cy + ry * r * np.sin(ang)], axis=1)
        if kind == "convex":
            return convex_hull(pts)
        return pts  # 角度有序的星形多边形，凹多边形且不自交

    def _make_region(self, rng: np.random.Generator) -> None:
        st = self.stages[self.stage]
        self.nx, self.ny = int(st["nx"]), int(st["ny"])
        kind = str(rng.choice(st["shapes"]))
        W, Hh = self.nx * self.d, self.ny * self.d
        self.poly = self._make_polygon(kind, rng, W, Hh)
        self.region_kind = kind

        ix = (np.arange(self.nx) + 0.5) * self.d
        iy = (np.arange(self.ny) + 0.5) * self.d
        CX, CY = np.meshgrid(ix, iy, indexing="ij")
        self.in_region = points_in_polygon(CX.ravel(), CY.ravel(), self.poly).reshape(self.nx, self.ny)
        # 去掉过小的碎片：只保留与主体连通的格子（按列扫描近似，简单起见去掉面积很小的凸出部分无需处理）
        self.nfz = np.zeros((self.nx, self.ny), dtype=bool)
        k = int(rng.integers(0, int(st["nfz_max"]) + 1))
        self.nfz_rects: List[Tuple[float, float, float, float]] = []
        for _ in range(k):
            bw = rng.uniform(3, 8) * self.d
            bh = rng.uniform(3, 8) * self.d
            x0 = rng.uniform(0, max(W - bw, 1e-6))
            y0 = rng.uniform(0, max(Hh - bh, 1e-6))
            mask = (CX >= x0) & (CX <= x0 + bw) & (CY >= y0) & (CY <= y0 + bh)
            if mask.sum() == 0 or (mask & self.in_region).sum() / mask.sum() < 0.6:
                continue
            self.nfz |= mask
            self.nfz_rects.append((x0, y0, bw, bh))
        self.required = self.in_region & ~self.nfz
        self.n_required = int(self.required.sum())
        self.covered = np.zeros((self.nx, self.ny), dtype=np.int32)
        self.cover_count = 0

        # 允许活动范围
        m = self.cfg.bounds_margin_cells * self.d
        self.bounds = (-m, W + m, -m, Hh + m)

        # 时间上限：往返扫描估算 × 系数
        spacing = self.w * (1.0 - self.cfg.overlap_cross)
        long_x = W >= Hh
        n_rows = math.ceil((Hh if long_x else W) / spacing)
        leg = W if long_x else Hh
        t_ref = (n_rows * leg + max(n_rows - 1, 0) * math.pi * self.cfg.R_min) / self.cfg.V
        self.T_max = self.cfg.time_limit_factor * t_ref
        self.T_ref = t_ref

        # 起点：区域外包框外、朝向区域质心
        cx, cy = np.mean(CX[self.in_region]), np.mean(CY[self.in_region])
        side = int(rng.integers(0, 4))
        mg = self.cfg.start_margin_cells * self.d
        if side == 0:
            p = (cx, -mg)
        elif side == 1:
            p = (cx, Hh + mg)
        elif side == 2:
            p = (-mg, cy)
        else:
            p = (W + mg, cy)
        self.pos = np.array(p, dtype=float)
        self.heading = math.atan2(cy - p[1], cx - p[0])

    # ------------------------------------------------------------------ Gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.episode_stage = self.stage
        self.episode_cov_target = self._cov_target_for(self.episode_stage)  # 门槛随本回合阶段冻结
        rng = np.random.default_rng(self.np_random.integers(0, 2**32 - 1))
        self._make_region(rng)
        self.t = 0.0
        self.steps = 0
        self.pitch = 0.0
        self.yaw = 0.0
        self.turn_total = 0.0
        self.repeat_cells = 0
        self.image_count = 0
        self.geometry_cells = 0
        self.valid_cells = 0
        self.gsd_rejected_cells = 0
        self.outside_region_count = 0
        self.nfz_valid_count = 0
        self.outside_required_count = 0
        self.last_new_cells = 0
        self.last_rejected_cells = 0
        self.termination_reason = "running"
        self.traj: List[Dict] = []
        self._record(new_cells=0, repeat=0, reward=0.0, done=False)
        return self._get_obs(), self._info()

    def _info(self) -> Dict:
        frac = self.cover_count / max(self.n_required, 1)
        return dict(
            coverage_fraction=float(frac),
            time=float(self.t),
            steps=int(self.steps),
            turn_total=float(self.turn_total),
            repeat_rate=float(self.repeat_cells / max(self.n_required, 1)),
            is_success=bool(frac >= self.episode_cov_target),
            coverage_target=float(self.episode_cov_target),
            stage=int(self.episode_stage),
            region_kind=self.region_kind,
            region_cells=(self.nx, self.ny),
            nfz=len(self.nfz_rects),
            outside_valid_rate=float(self.outside_required_count / max(self.valid_cells, 1)),
            gsd_reject_rate=float(self.gsd_rejected_cells / max(self.geometry_cells, 1)),
            new_per_image=float(self.cover_count / max(self.image_count, 1)),
            outside_region_count=int(self.outside_region_count),
            nfz_valid_count=int(self.nfz_valid_count),
            image_count=int(self.image_count),
            geometry_cells=int(self.geometry_cells),
            valid_cells=int(self.valid_cells),
            gsd_rejected_cells=int(self.gsd_rejected_cells),
            termination_reason=self.termination_reason,
        )

    def _record(self, new_cells: int, repeat: int, reward: float, done: bool) -> None:
        self.traj.append(dict(
            x=float(self.pos[0]), y=float(self.pos[1]), heading=float(self.heading),
            pitch=float(self.pitch), yaw=float(self.yaw), t=float(self.t),
            cov=float(self.cover_count / max(self.n_required, 1)),
            rejected=int(self.last_rejected_cells),
            new_cells=int(new_cells), repeat=int(repeat), reward=float(reward), done=bool(done),
        ))

    # ------------------------------------------------------------------ 几何
    def _endpoint(self, rho: np.ndarray, phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """给定距离 rho 与转角 phi，求航路点位置（等曲率圆弧的弦）。"""
        x = self.pos[0] + rho * np.cos(self.heading + phi / 2.0)
        y = self.pos[1] + rho * np.sin(self.heading + phi / 2.0)
        return x, y

    def _cell_index(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return np.floor(x / self.d).astype(int), np.floor(y / self.d).astype(int)

    def _in_nfz(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        ix, iy = self._cell_index(x, y)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        out = np.zeros(np.shape(x), dtype=bool)
        if ok.any():
            out[ok] = self.nfz[ix[ok], iy[ok]]
        return out

    def _in_bounds(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x0, x1, y0, y1 = self.bounds
        return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)

    def action_masks(self) -> np.ndarray:
        """返回展平的布尔掩码，顺序 (n_dist, n_lat, n_pitch, n_yaw) C 序。"""
        c = self.cfg
        if c.lock_gimbal:
            cone = np.full((1, 1), self.upper_step)  # 锁定云台时步长取重叠允许的上限
        else:
            dt_p = np.abs(self.pitch_targets - self.pitch) / self.omega_p
            dt_y = np.abs(self.yaw_targets - self.yaw) / self.omega_y
            dt_rot = np.maximum(dt_p[:, None], dt_y[None, :])
            dt_total = dt_rot + self.cfg.camera_recovery_s  # 转动时间 + 相机恢复时间
            cone = self.cfg.V * np.maximum(dt_total, self.t_dwell)  # 锥高 = V × max(转动+恢复, 最短步长)
        if c.fixed_step_time is not None:
            cone = np.full_like(cone, self.cfg.V * c.fixed_step_time)

        # 距离档：锥高的比例，下限 delta；锥高不足 delta 时只能取锥高本身
        dist = np.maximum(self.delta, self.dist_fracs[:, None, None, None] * cone[None, None])
        dist = np.where(cone[None, None] < self.delta, cone[None, None], dist)
        valid = dist <= self.upper_step + 1e-9

        if c.enforce_settle and not c.lock_gimbal and c.fixed_step_time is None:
            # 快门必须等稳定：rho < V×(转动+恢复) 的拍照动作屏蔽，杜绝途中/恢复期内成像
            settle = c.V * dt_total  # (n_pitch, n_yaw)；恒有 settle <= cone，故每角度组合至少留 dist=1.0
            valid = valid & (dist >= settle[None, None, :, :] - 1e-9)

        # 横向档：半锥角的比例，半锥角 = rho / R_min
        phi = self.lat_fracs[None, :, None, None] * (dist / self.cfg.R_min)
        rho = np.broadcast_to(dist, phi.shape)
        x, y = self._endpoint(rho, phi)
        xm, ym = self._endpoint(0.5 * rho, 0.5 * phi)  # 弧中点
        valid = valid & self._in_bounds(x, y) & ~self._in_nfz(x, y) & ~self._in_nfz(xm, ym)

        full_shape = (c.n_dist, c.n_lat, c.n_pitch, c.n_yaw)
        valid = np.array(np.broadcast_to(valid, full_shape))  # 统一到完整动作形状
        if c.lock_gimbal:
            valid[:, :, 1:, :] = False
            valid[:, :, 0, :] = False
            valid[:, :, 0, (c.n_yaw - 1) // 2] = True
        mask = valid.reshape(-1)
        if not mask.any():
            mask[:] = True
        return mask

    def _mask_index(self, a: np.ndarray) -> int:
        """四维档位下标 → 展平动作编号。"""
        return int(np.ravel_multi_index(tuple(int(v) for v in a), self.nvec))

    def decode_action(self, action) -> np.ndarray:
        """接受展平编号或四维档位，统一返回四维档位。"""
        a = np.asarray(action).reshape(-1).astype(int)
        if a.size == 1:
            return np.array(np.unravel_index(int(a[0]), self.nvec))
        return a[:4]

    def _footprint(self, x: float, y: float, heading: float, pitch: float, yaw: float) -> np.ndarray:
        """相机视场四角与地面交点，返回 4×2 的世界坐标（相机在 (x,y)，高度 H，z 轴向下）。"""
        ca, sa = math.cos(heading + yaw), math.sin(heading + yaw)
        st, ct = math.sin(pitch), math.cos(pitch)
        # NED：光轴、相机 x 轴（短边方向）、相机 y 轴（长边方向）
        axis = np.array([st * ca, st * sa, ct])
        cam_x = np.array([-sa, ca, 0.0])
        cam_y = np.array([ct * ca, ct * sa, -st])
        tx, ty = math.tan(self.a_s), math.tan(self.a_l)
        pts = []
        for u, v in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):  # 凸多边形顺序
            ray = axis + u * tx * cam_x + v * ty * cam_y
            s = self.cfg.H / ray[2]
            pts.append((x + s * ray[0], y + s * ray[1]))
        return np.array(pts)

    def observation_masks(self, quad: np.ndarray, x: float, y: float) -> Tuple[slice, slice, np.ndarray, np.ndarray]:
        """返回局部网格的几何足迹掩码与同时满足径向 GSD 限制的有效掩码。"""
        ix0 = max(int(np.floor(quad[:, 0].min() / self.d)), 0)
        ix1 = min(int(np.floor(quad[:, 0].max() / self.d)), self.nx - 1)
        iy0 = max(int(np.floor(quad[:, 1].min() / self.d)), 0)
        iy1 = min(int(np.floor(quad[:, 1].max() / self.d)), self.ny - 1)
        if ix1 < ix0 or iy1 < iy0:
            empty = np.zeros((0, 0), dtype=bool)
            return slice(0, 0), slice(0, 0), empty, empty.copy()
        sx, sy = slice(ix0, ix1 + 1), slice(iy0, iy1 + 1)
        cx = (np.arange(ix0, ix1 + 1) + 0.5) * self.d
        cy = (np.arange(iy0, iy1 + 1) + 0.5) * self.d
        CX, CY = np.meshgrid(cx, cy, indexing="ij")
        PX, PY = CX.ravel(), CY.ravel()
        inside = np.ones_like(PX, dtype=bool)
        inside_neg = np.ones_like(PX, dtype=bool)
        for i in range(4):
            x1, y1 = quad[i]
            x2, y2 = quad[(i + 1) % 4]
            cr = (x2 - x1) * (PY - y1) - (y2 - y1) * (PX - x1)
            inside &= cr >= -1e-9
            inside_neg &= cr <= 1e-9
        raw = (inside | inside_neg).reshape(CX.shape)  # 顶点顺时针或逆时针均可
        slant_sq = (CX - x) ** 2 + (CY - y) ** 2 + self.cfg.H**2
        valid = raw & (slant_sq <= self.max_slant_range_sq + 1e-9)
        return sx, sy, raw, valid

    def _apply_footprint(self, quad: np.ndarray, x: float, y: float) -> Tuple[int, int]:
        """只按 GSD 有效且 required 的格子记账，并累计逐照片诊断事件。"""
        sx, sy, raw, valid = self.observation_masks(quad, x, y)
        self.image_count += 1
        self.geometry_cells += int(raw.sum())
        self.valid_cells += int(valid.sum())
        self.gsd_rejected_cells += int((raw & ~valid).sum())
        self.outside_region_count += int((valid & ~self.in_region[sx, sy]).sum())
        self.nfz_valid_count += int((valid & self.nfz[sx, sy]).sum())
        self.outside_required_count += int((valid & ~self.required[sx, sy]).sum())

        sel = valid & self.required[sx, sy]
        sub = self.covered[sx, sy]
        new = int((sel & (sub == 0)).sum())
        rep = int((sel & (sub > 0)).sum())
        sub[sel] += 1
        self.last_new_cells = new                            # obs_feedback：本帧新有效覆盖
        self.last_rejected_cells = int((raw & ~valid).sum())  # obs_feedback：本帧 GSD 作废
        return new, rep

    def step(self, action):
        a = self.decode_action(action)
        c = self.cfg
        old_pos = np.array(self.pos, dtype=float)  # 方向塑形用：本步起点
        mask = self.action_masks()
        if not mask[self._mask_index(a)]:
            # 被屏蔽的动作：按"原地直飞最小步"处理并扣分，避免环境卡死
            dist0 = c.n_dist - 1 if c.enforce_settle else 0  # enforce_settle 下退路也须满足稳定约束
            a = np.array([dist0, (c.n_lat - 1) // 2, 0, (c.n_yaw - 1) // 2])
            penalty_invalid = -c.penalty_fail / 2.0  # 正数罚额：penalty_fail=-20 时罚 10 分（奖励中做减法）
        else:
            penalty_invalid = 0.0

        pitch_t = float(self.pitch_targets[a[2]])
        yaw_t = float(self.yaw_targets[a[3]])
        if c.lock_gimbal:
            pitch_t, yaw_t = 0.0, 0.0
            dt_rot = 0.0
            cone = self.upper_step          # 与 action_masks 一致：锁定云台时步长取重叠上限
        elif c.fixed_step_time is not None:
            dt_rot = c.fixed_step_time
            cone = c.V * dt_rot
        else:
            dt_rot = max(abs(pitch_t - self.pitch) / self.omega_p, abs(yaw_t - self.yaw) / self.omega_y)
            cone = c.V * max(dt_rot + c.camera_recovery_s, self.t_dwell)   # 与 action_masks 一致：转动+恢复时间
        rho = max(self.delta, float(self.dist_fracs[a[0]]) * cone)
        if cone < self.delta:
            rho = cone
        rho = min(rho, self.upper_step)
        phi = float(self.lat_fracs[a[1]]) * (rho / c.R_min)

        if abs(phi) < 1e-9:
            arc_len, new_heading = rho, self.heading
        else:
            arc_len = rho * phi / (2.0 * math.sin(phi / 2.0))
            new_heading = wrap_angle(self.heading + phi)
        new_pos = np.array(self._endpoint(np.array(rho), np.array(phi)), dtype=float)
        t_arrival = arc_len / c.V

        # 到达时云台实际转到的角度
        if dt_rot <= 0.0:
            frac = 1.0
        else:
            frac = min(1.0, t_arrival / dt_rot)
        pitch_fire = self.pitch + (pitch_t - self.pitch) * frac
        yaw_fire = self.yaw + (yaw_t - self.yaw) * frac

        self.pos = new_pos
        self.heading = new_heading
        self.pitch = pitch_fire
        self.yaw = yaw_fire
        self.t += t_arrival
        self.steps += 1
        self.turn_total += abs(phi)

        quad = self._footprint(new_pos[0], new_pos[1], new_heading, pitch_fire, yaw_fire)
        new_cells, repeat = self._apply_footprint(quad, new_pos[0], new_pos[1])
        self.cover_count += new_cells
        self.repeat_cells += repeat

        # 方向塑形（势函数型）：向最近未覆盖 required 格逼近给正奖励、远离给负，往返振荡净零
        approach = 0.0
        if c.w_approach > 0.0:
            rem = self.required & (self.covered == 0)
            if rem.any():
                rix, riy = np.nonzero(rem)
                gx = (rix + 0.5) * self.d
                gy = (riy + 0.5) * self.d
                d_old = math.sqrt(float(np.min((gx - old_pos[0]) ** 2 + (gy - old_pos[1]) ** 2)))
                d_new = math.sqrt(float(np.min((gx - new_pos[0]) ** 2 + (gy - new_pos[1]) ** 2)))
                approach = c.w_approach * (d_old - d_new) / self.d

        step_cost = c.w_time * t_arrival if c.w_time > 0.0 else c.w_step  # 按秒计费（替代按步）
        reward = c.w_new * new_cells / max(self.n_required, 1) \
            + approach \
            - c.w_repeat * repeat / max(self.n_required, 1) \
            - c.w_turn * abs(phi) / math.pi \
            - step_cost - penalty_invalid

        frac_cov = self.cover_count / max(self.n_required, 1)
        terminated = bool(frac_cov >= self.episode_cov_target)
        truncated = False
        out = not self._in_bounds(np.array(new_pos[0]), np.array(new_pos[1]))
        if out:
            truncated = True
            reward += c.penalty_oob
        if self.t >= self.T_max:
            truncated = True
            reward += c.penalty_fail
        if terminated:
            self.termination_reason = "success"
            # 成功奖按剩余时间折减：立即完成拿全额，拖到时限只拿 success_bonus_min_frac
            remaining = max(0.0, 1.0 - self.t / self.T_max)
            reward += c.bonus_success * (
                c.success_bonus_min_frac + (1.0 - c.success_bonus_min_frac) * remaining
            )
        elif out:
            self.termination_reason = "out_of_bounds"
        elif self.t >= self.T_max:
            self.termination_reason = "timeout"
        else:
            self.termination_reason = "running"

        self._record(new_cells, repeat, reward, terminated or truncated)
        obs = self._get_obs()
        info = self._info()
        info["reward"] = float(reward)
        return obs, float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ 观测
    def _local_map(self) -> np.ndarray:
        n = self.cfg.n_local
        k = (np.arange(n) - (n - 1) / 2.0) * self.d
        fwd, rgt = np.meshgrid(k, k, indexing="ij")
        ch, sh = math.cos(self.heading), math.sin(self.heading)
        wx = self.pos[0] + fwd * ch + rgt * sh
        wy = self.pos[1] + fwd * sh - rgt * ch
        ix, iy = self._cell_index(wx, wy)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        cov = np.zeros((n, n), dtype=np.float32)
        reg = np.zeros((n, n), dtype=np.float32)
        if ok.any():
            cov[ok] = (self.covered[ix[ok], iy[ok]] > 0)
            reg[ok] = self.required[ix[ok], iy[ok]]
        return np.stack([cov, reg])  # (2, n, n)

    def _global_map(self) -> np.ndarray:
        n = self.cfg.n_global
        ex = np.unique(np.linspace(0, self.nx, n + 1).astype(int))
        ey = np.unique(np.linspace(0, self.ny, n + 1).astype(int))
        cov = np.add.reduceat(np.add.reduceat((self.covered > 0).astype(np.float32), ex[:-1], axis=0), ey[:-1], axis=1)
        reg = np.add.reduceat(np.add.reduceat(self.required.astype(np.float32), ex[:-1], axis=0), ey[:-1], axis=1)
        frac = np.zeros_like(cov)
        np.divide(cov, reg, out=frac, where=reg > 0)
        ratio = reg / np.maximum(reg, 1.0)
        g = np.zeros((2, n, n), dtype=np.float32)
        g[0, :frac.shape[0], :frac.shape[1]] = frac
        g[1, :ratio.shape[0], :ratio.shape[1]] = ratio
        return g

    def _get_obs(self) -> np.ndarray:
        W, Hh = self.nx * self.d, self.ny * self.d
        cx, cy = W / 2.0, Hh / 2.0
        half = max(W, Hh) / 2.0
        ix, iy = self._cell_index(np.array(self.pos[0]), np.array(self.pos[1]))
        over = 1.0 if (0 <= ix < self.nx and 0 <= iy < self.ny and self.required[ix, iy]) else 0.0
        # 全局指引标量：指向最近未覆盖 required 格的方位与距离（世界系）
        rem = self.required & (self.covered == 0)
        if rem.any():
            rix, riy = np.nonzero(rem)
            gx = (rix + 0.5) * self.d
            gy = (riy + 0.5) * self.d
            sq = (gx - self.pos[0]) ** 2 + (gy - self.pos[1]) ** 2
            j = int(np.argmin(sq))
            dist = math.sqrt(float(sq[j]))
            guide_x = (gx[j] - self.pos[0]) / dist if dist > 1e-9 else 0.0
            guide_y = (gy[j] - self.pos[1]) / dist if dist > 1e-9 else 0.0
            guide_dist = min(dist / half, 1.0)
        else:
            guide_x = guide_y = guide_dist = 0.0
        scalars = np.array([
            (self.pos[0] - cx) / half,
            (self.pos[1] - cy) / half,
            math.sin(self.heading),
            math.cos(self.heading),
            self.pitch / self.theta_max,
            self.yaw / self.psi_max,
            self.cover_count / max(self.n_required, 1),
            min(self.t / self.T_max, 1.0),
            over,
            guide_x,
            guide_y,
            guide_dist,
        ], dtype=np.float32)
        if self.cfg.obs_feedback:
            # 每帧拍照回执：新有效覆盖 / GSD 作废（按最大足迹格数 ~128 归一）
            scalars = np.concatenate([scalars, np.array([
                self.last_new_cells / 128.0,
                self.last_rejected_cells / 128.0,
            ], dtype=np.float32)])
        obs = np.concatenate([self._local_map().ravel(), self._global_map().ravel(), scalars])
        return np.clip(obs, -1.0, 1.0).astype(np.float32)

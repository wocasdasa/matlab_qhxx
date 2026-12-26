"""固定翼云台辅助区域覆盖环境（Gymnasium）。

模型口径与研究内容文档一致：
- 固定翼：空速 V 恒定；航向变化率不超过 V/R_min；不能悬停、不能倒退。
- 云台：二自由度，俯仰轴（相对天底，0 为竖直向下）与方位轴（相对机头）。
- 可达锥：锥高 = 云台从当前指向转到新指向所需时间 × V；半锥角 = 锥高 / R_min。
- 动作：在锥内按最小分辨率 delta 选下一个航路点（观测位置），并给出云台目标角。
- 成像：只在航路点成像。若航路点早于云台转到位，按到达时刻已转到的角度成像
  （相当于在转动途中观测）；下一个决策从实际到达的云台角出发。

三维地形（DEM）：
- 地面是高度场 h(x,y)，无人机按 AGL（离地高度 H）飞行，即 z = h(x,y) + H；
  这样地形不会造成撞地，它的作用全部落在成像侧——斜距、GSD 与通视。
- 视场按角度判定：对每个格子中心，把「相机->格心」的三维方向换算到相机坐标系，
  落在 |沿迹角| <= alpha_long 且 |横迹角| <= alpha_short 的才在视场内。
  平地时它退化成原来的梯形投影，有地形时自动包含坡面压缩/拉伸。
- 通视：相机与格心之间按地形采样，只要中间有地形高于视线，该格就不可见（被山脊遮挡）。

奖励（刻意精简，只有 4 项，详见 step()）：
    r = w_cov * 新增有效覆盖格 / n_required      # 进度：全程累计 +w_cov
      - w_time * (本步耗时 / T_ref)              # 代价：每飞满一个基准扫描时间扣 w_time 分
      + Φ(s') - Φ(s)                             # 终点奖的逐步发放部分，见下
      + 达标那一步 bonus_completion × (1 - t/T_max)  # 完成奖：只在覆盖达标时给一次
      + 出界时 penalty_oob - w_time * (T_max - t) / T_ref   # 约束：越过允许活动范围

终点奖 bonus_success 拆成两部分：
- bonus_success - bonus_completion：以势函数形式逐步发放，
  Φ(s) = (bonus_success - bonus_completion) × 覆盖达标度 × (1 - t/T_max)，覆盖达标度 = min(1, 覆盖率/门槛)。
  成功结束时，全程塑形项之和恰好等于 (bonus_success - bonus_completion) × (1 - t/T_max)，
  每拍到一个新格子都能拿到一小笔，价值函数不必在最后一格上跳变几十倍步奖励。
- bonus_completion：覆盖达标那一步一次性发放，按剩余时间比例折减；超时或出界拿不到。
  没有这一笔时，最后一个格子只值"覆盖 + 塑形"约 0.02 分，不够抵消几秒钟的绕路，
  理性的做法是放着零散格子不拍；留这一笔是为了让"全部覆盖完"本身有分量。

出界：势清零（Φ=0），已累计的终点奖被收回；另外把"剩余时间本来要付的时间代价"一次性计清，
所以出界结束的总回报永远比"继续飞到超时"低至少 |penalty_oob|，不存在"提前出界止损"的激励。
注意：塑形项取 Φ(s') − Φ(s) 而不是 γ·Φ(s') − Φ(s)。后者在折扣回报下严格不改变最优策略，
但未折扣的回合总回报里会多出一笔 (1−γ)·Φ/步 的费用，上千步的回合累计几百分，评估口径会被步数主导。
前者在折扣回报下会把覆盖往前提，方向与时间代价一致，对"尽早覆盖完"的目标没有冲突。
默认 w_cov=100、w_time=40：一个基准扫描时间的航程等价于 40% 的覆盖总奖励；一个格子约值
(T_ref/w_time) 秒的飞行（最终阶段约 3.6 秒），既让"少绕路"有实际收益，又不会让"完成覆盖"变成亏本买卖。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .endgame import list_endgame_snapshots, load_endgame_snapshot, restore_endgame_snapshot
from .terrain import Terrain, TerrainConfig, build_terrain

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
    # 地形
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    obs_terrain: bool = True          # 局部图增加地形相对高度通道
    slope_gsd: bool = True             # True: GSD 按局部坡面入射角折算（三维起伏真正参与判定）
    alt_mode: str = "asl"              # asl=等气压高度（真实固定翼的飞法，起伏直接改变离地高度）
    min_agl_frac: float = 0.5          # asl 模式下相对区域平均地面的最小离地高度比例（防撞地）
    los_samples: int = 6             # 通视检查沿视线采样数（含端点）
    # 云台
    omega_pitch_deg: float = 60.0    # 俯仰轴角速度 (deg/s)
    omega_yaw_deg: float = 60.0      # 方位轴角速度 (deg/s)
    theta_max_deg: float = 45.0      # 俯仰上限（相对天底）
    psi_max_deg: float = 90.0        # 方位上限（相对机头）
    camera_recovery_s: float = 0.7   # 相机恢复时间 (s)，加在云台转动时间之后
    gimbal_angle_res_deg: float = 1.0  # 物理最小转角，决定 delta 的第二项
    gimbal_grid: str = "coarse"      # coarse=9°/30°；fine=按下面两个步长
    # fine 档步长由实验确定（experiment_gimbal_reach.py，以 1°×1° 网格为参照）：
    #   方位步长只影响可达集：yaw 5°→15° 时可达集 99.92%→99.45%，单足迹最大覆盖格基本不变
    #   俯仰步长只影响单足迹最大覆盖格：pitch 3°→5° 时比参照少 3.0%→4.6%，可达集基本不变
    #   分档数：10 × 13 = 130 个姿态，落在文献建议的"每维 7~15 档"区间内
    fine_pitch_step_deg: float = 5.0  # fine 网格俯仰步长；10 档（0,5,...,45）
    fine_yaw_step_deg: float = 15.0   # fine 网格方位步长；13 档（-90,-75,...,90）
    # 相机（DJI P1 配 DL 50mm 的视场）
    alpha_short_deg: float = 13.5    # 短边视场半角
    alpha_long_deg: float = 19.75    # 长边视场半角
    gsd_nadir_m: float = 0.0264      # H=300 m、像元 4.4 μm、50 mm 焦距
    max_gsd_m: float = 0.10          # 超过此径向 GSD 的格子不计有效覆盖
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
    # 奖励（只有这 4 项）
    w_cov: float = 100.0              # 覆盖进度：全部 required 格覆盖完累计 +100
    w_time: float = 40.0              # 时间代价：每飞满一个基准扫描时间 T_ref 扣 w_time 分
    bonus_success: float = 50.0       # 终点奖总额：逐步发放部分 + 完成奖，均按剩余时间线性折减
    minimal_reward: bool = True       # r6 极简奖励：Δρ − κ·Δt/T_max + 终端 ±1（PBRS）
    minimal_reward_kappa: float = 0.5  # 唯一超参：全程时间代价上限 κ ≤ 1 = |终端奖|
    bonus_completion: float = 15.0    # 终点奖中覆盖达标那一步一次性发放的部分（未达标拿不到）
    penalty_oob: float = -20.0       # 出界的固定扣分；此外还会计清剩余时间的时间代价
    # 基线用：固定步长 / 锁定云台
    fixed_step_time: Optional[float] = None  # 给定则步长 = V × 该时间，云台视为已转到位
    lock_gimbal: bool = False               # True 时云台锁定竖直向下
    enforce_settle: bool = False    # True: 未等相机稳定（转动+恢复）的拍照动作被 mask
    obs_feedback: bool = False       # True: 观测追加 last_new/last_rejected 两维标量
    # ---- r7 收官增强 A：观测补残格（默认关，旧模型复评不受影响） ----
    # 口径：残格 = required 且 covered==0；残格代表 = 按距离由近到远挑出的代表残格（彼此间隔 ≥ 3 格），
    #       不是连通簇——连通簇只在增强 C 的"残簇"里使用。
    obs_residual: bool = False       # True: 全局图加第 3 通道（残格可见化）+ 标量追加最近 K 个残格代表
    residual_reps: int = 8           # 标量给出的最近残格代表个数 K（每个 3 维：前向、侧向、邻域残格数）
    residual_range_m: float = 1500.0  # 残格相对坐标归一尺度(米):stage4 残格实测 max≈1388m,500m 会让远端口袋全饱和
    residual_norm_cells: float = 4.0  # 全局残格通道的饱和上限：块内未覆盖格数 / 该值，裁剪到 [0,1]
    # ---- 簇感知残格观测（默认关；须与 obs_residual 同开，占用同样 3K 标量槽位，obs_dim 不变） ----
    obs_cluster: bool = False          # True: 3K 标量改为最近 K 个 8-连通残簇代表（质心机体坐标 + log1p 簇大小）
    cluster_size_cap: float = 200.0    # 簇格数对数归一尺度：log1p(size)/log1p(cap)，裁剪到 [0,1]（>=1 的有限数）
    # ---- r7 收官增强 B：凹势函数（默认 0=线性，旧行为） ----
    # Φ(ρ) = ρ + α·(1 − √(1−ρ)) − κt/T_max：dΦ/dρ = 1 + α/(2√(1−ρ))，99% 时 1+5α、99.9% 时 1+15.8α
    endgame_potential_alpha: float = 0.0
    # ---- r7 收官增强 C：残局课程（默认关） ----
    endgame_reset_prob: float = 0.0  # 训练时以该概率把回合重置为"已预覆盖、只剩几个残簇"的残局
    endgame_max_clusters: int = 5    # 残局最多保留的残簇个数
    endgame_max_cluster_cells: int = 12  # 每个残簇最多格数
    # ---- r8-B 真实残局课程（默认空/0=纯 r7 行为） ----
    endgame_snapshot_dir: str = ""      # 真实轨迹残局 .npz 目录；仅训练 reset 使用
    endgame_snapshot_fraction: float = 0.0  # 已选残局回合中真实快照占比，其余仍走 r7 随机残局
    endgame_snapshot_time_limit_s: float = 2500.0  # 真实快照独立时限；r7 实测尾部最大 1714.6s
    # ---- r9 路径长度硬预算（默认 0=关闭，仅训练用；evaluate 强制清零） ----
    # 仿真空速恒定 V，累计弧长 path_length = V·t 严格成立；预算只约束完整回合（残局回合沿用各自 T_max）
    path_budget_m: float = 0.0              # 完整回合最大允许飞行弧长(米)，>= 预算即判负；0=关闭
    path_budget_terminal_penalty: float = 1.0  # 超预算判负额外扣的终端分（与出界 -1 对称）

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

    @property
    def n_actions(self) -> int:
        return self.n_dist * self.n_lat * self.n_pitch * self.n_yaw

    # 细档步长可配置之前，fine 档固定为 3°/5°（16×37 个姿态）
    LEGACY_FINE_PITCH_STEP_DEG = 3.0
    LEGACY_FINE_YAW_STEP_DEG = 5.0

    @classmethod
    def from_saved_config(cls, saved: dict) -> "EnvConfig":
        """用训练目录里保存的 config.json 重建配置，保证旧模型能按原动作空间复评。

        只接受 EnvConfig 的字段名，其余键（步数、日志统计等）忽略。
        细档步长成为可配置项之前保存的配置里没有这两个键，那时 fine 档固定是 3°/5°，
        所以这里按旧默认值补上，而不是按当前默认值（否则旧模型会对不上动作空间）。
        path_budget_m 属于训练侧硬约束，按存档重建环境一律清零；训练若需预算请用
        train.build_env_config 从 CLI 显式构建。
        """
        known = {f.name for f in fields(cls)}
        values = {key: value for key, value in saved.items() if key in known}
        if values.get("gimbal_grid", "coarse") == "fine":
            values.setdefault("fine_pitch_step_deg", cls.LEGACY_FINE_PITCH_STEP_DEG)
            values.setdefault("fine_yaw_step_deg", cls.LEGACY_FINE_YAW_STEP_DEG)
        values["path_budget_m"] = 0.0
        return cls(**values)


class CoverageEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: Optional[EnvConfig] = None, stage: int = 0, seed: Optional[int] = None):
        super().__init__()
        cfg = config or EnvConfig()
        if isinstance(cfg.terrain, dict):  # 从 config.json 反序列化
            cfg.terrain = TerrainConfig(**cfg.terrain)
        self.cfg = cfg
        c = self.cfg
        if c.gimbal_grid not in {"coarse", "fine"}:
            raise ValueError(f"gimbal_grid 必须是 coarse 或 fine，收到 {c.gimbal_grid!r}")
        if c.alt_mode not in {"agl", "asl"}:
            raise ValueError(f"alt_mode 必须是 agl 或 asl，收到 {c.alt_mode!r}")
        if c.fine_pitch_step_deg <= 0.0 or c.fine_yaw_step_deg <= 0.0:
            raise ValueError("fine 网格步长必须为正数")
        if c.gsd_nadir_m <= 0.0:
            raise ValueError("gsd_nadir_m 必须为正数")
        if c.max_gsd_m < c.gsd_nadir_m:
            raise ValueError("max_gsd_m 不能小于 gsd_nadir_m，否则正下视也无效")
        if not 0.0 <= c.endgame_snapshot_fraction <= 1.0:
            raise ValueError("endgame_snapshot_fraction 必须在 [0,1]")
        if c.endgame_snapshot_fraction > 0.0 and not c.endgame_snapshot_dir:
            raise ValueError("endgame_snapshot_fraction>0 时必须提供 endgame_snapshot_dir")
        if c.endgame_snapshot_time_limit_s <= 0.0:
            raise ValueError("endgame_snapshot_time_limit_s 必须为正数")
        if not math.isfinite(c.path_budget_m) or c.path_budget_m < 0.0:
            raise ValueError("path_budget_m 必须是非负有限数（0 表示关闭硬预算）")
        if (not math.isfinite(c.path_budget_terminal_penalty)
                or c.path_budget_terminal_penalty < 0.0):
            raise ValueError("path_budget_terminal_penalty 必须是非负有限数")
        self._endgame_snapshot_paths = None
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
        self.tan_s, self.tan_l = math.tan(self.a_s), math.tan(self.a_l)
        self.w = 2.0 * c.H * math.tan(self.a_s)             # 足迹短边（下视）
        self.L_track = self.w                                 # 沿航迹可用长度（保守取短边）
        self.upper_step = (1.0 - c.overlap_along) * self.L_track
        self.max_slant_range_sq = c.H**2 * (c.max_gsd_m / c.gsd_nadir_m)
        self.max_slant_range = math.sqrt(self.max_slant_range_sq)
        # 入射角判据的阈值：s/cos(i) <= H·(max_gsd/gsd_nadir)，平地上与 s² <= max_slant_range_sq 等价
        self.max_slant_eff_sq = (c.H * c.max_gsd_m / c.gsd_nadir_m) ** 2

        # 世界地形（所有回合共用；每回合的区域是它的随机子窗口）
        self.terrain: Terrain = build_terrain(c.terrain)
        self.terrain_offset = (0.0, 0.0)
        self.h = np.zeros((1, 1), dtype=np.float32)
        self.h_min = 0.0
        self.h_max = 0.0
        self.relief = 0.0
        self.z_uav = c.H

        # 动作档位
        self.dist_fracs = np.linspace(0.5, 1.0, c.n_dist)
        self.lat_fracs = np.linspace(-1.0, 1.0, c.n_lat)
        self.pitch_targets = c.pitch_angles_deg() * DEG
        self.yaw_targets = c.yaw_angles_deg() * DEG
        self.nvec = (c.n_dist, c.n_lat, c.n_pitch, c.n_yaw)
        # 用单个 Discrete 表示四维动作的展平组合，掩码语义与 MultiDiscrete 的 C 序展平一致
        self.action_space = spaces.Discrete(int(np.prod(self.nvec)))

        n_local_ch = 3 if c.obs_terrain else 2
        n_loc = n_local_ch * c.n_local * c.n_local
        self.n_global_ch = 3 if c.obs_residual else 2
        n_glob = self.n_global_ch * c.n_global * c.n_global
        if c.obs_residual and (c.residual_reps < 1 or c.residual_range_m <= 0.0):
            raise ValueError("obs_residual 需要 residual_reps>=1 且 residual_range_m>0")
        if c.obs_residual and c.residual_norm_cells <= 0.0:
            raise ValueError("obs_residual 需要 residual_norm_cells>0(否则通道静默退化为二值)")
        if c.obs_cluster and not c.obs_residual:
            raise ValueError("obs_cluster 需要同时开启 obs_residual(簇代表复用残格 3K 标量槽位)")
        if c.obs_cluster and (not math.isfinite(c.cluster_size_cap) or c.cluster_size_cap < 1.0):
            raise ValueError("cluster_size_cap 必须是 >=1 的有限数(log1p 归一尺度)")
        if c.endgame_potential_alpha < 0.0:
            raise ValueError("endgame_potential_alpha 不能为负")
        if not (0.0 <= c.endgame_reset_prob <= 1.0):
            raise ValueError("endgame_reset_prob 必须在 [0,1] 内")
        self.n_scalar = (16 if c.obs_feedback else 14) + (
            3 * c.residual_reps if c.obs_residual else 0
        )  # 14 维基础标量，见 _get_obs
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

        # 在世界里随机取一个能放下该区域的位置，格心高度按双线性采样
        max_off = max(self.terrain.size_m - max(W, Hh), 0.0)
        ox = float(rng.uniform(0.0, max_off)) if max_off > 0.0 else 0.0
        oy = float(rng.uniform(0.0, max_off)) if max_off > 0.0 else 0.0
        self.terrain_offset = (ox, oy)
        self.h = self.terrain.crop(ox, oy, self.nx, self.ny)
        self.h_min = float(self.h.min())
        self.h_max = float(self.h.max())
        self.relief = self.h_max - self.h_min
        # asl 模式的基准高度：本回合区域的平均地面高度 + H，全程恒定
        self.h_ref = float(self.h.mean())
        self.z_ref = self.h_ref + self.cfg.H
        self.min_agl = self.cfg.H * self.cfg.min_agl_frac
        # 局部坡面法向：GSD 要按入射角折算，坡面朝向决定这块地能不能算有效覆盖
        self.dhdx, self.dhdy = np.gradient(self.h, self.d)

        ix = (np.arange(self.nx) + 0.5) * self.d
        iy = (np.arange(self.ny) + 0.5) * self.d
        CX, CY = np.meshgrid(ix, iy, indexing="ij")
        self.in_region = points_in_polygon(CX.ravel(), CY.ravel(), self.poly).reshape(self.nx, self.ny)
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
        self.z_uav = self.z_at(self.pos[0], self.pos[1])

    def _init_endgame_state(self, rng: np.random.Generator) -> None:
        """r7-C 残局课程：把本回合初态设为"其余格已预覆盖、只剩几个残簇"的残局。

        只在最终阶段（覆盖门槛=1）由 reset 调用。残簇是 required 格内随机生长的小连通块
        （8 邻域），其余 required 格记 covered=1；无人机放在全部残格质心附近
        max(250 m, 8%~16% × 区域长边)（stage4 约 322~643 m），机头朝向质心。
        残格数与 precovered 计数都走正常记账口径。
        """
        nx, ny = self.nx, self.ny
        req_idx = np.argwhere(self.required)
        n_req = self.n_required
        if n_req == 0:
            return
        max_cells = max(1, min(int(self.cfg.endgame_max_cluster_cells), n_req // 40))
        max_clusters = max(1, int(self.cfg.endgame_max_clusters))
        n_clusters = int(rng.integers(1, max_clusters + 1))
        residual = np.zeros((nx, ny), dtype=bool)
        nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
        for _ in range(n_clusters):
            sx, sy = (int(v) for v in req_idx[int(rng.integers(0, len(req_idx)))])
            if residual[sx, sy]:
                continue
            size = int(rng.integers(1, max_cells + 1))
            cluster = {(sx, sy)}
            frontier = [(sx + dx, sy + dy) for dx, dy in nbrs
                        if 0 <= sx + dx < nx and 0 <= sy + dy < ny]
            while len(cluster) < size and frontier:
                j = int(rng.integers(0, len(frontier)))
                cx, cy = frontier[j]
                frontier[j] = frontier[-1]
                frontier.pop()
                if not self.required[cx, cy] or residual[cx, cy] or (cx, cy) in cluster:
                    continue
                cluster.add((cx, cy))
                frontier.extend((cx + dx, cy + dy) for dx, dy in nbrs
                                if 0 <= cx + dx < nx and 0 <= cy + dy < ny)
            for cx, cy in cluster:
                residual[cx, cy] = True
        if not residual.any():
            residual[tuple(int(v) for v in req_idx[int(rng.integers(0, len(req_idx)))])] = True
        self.covered[:] = 0
        pre = self.required & ~residual
        self.covered[pre] = 1
        self.cover_count = int(pre.sum())

        # 起点：残格质心附近，机头朝向质心
        rx, ry = np.nonzero(residual)
        gx = (rx + 0.5) * self.d
        gy = (ry + 0.5) * self.d
        cx, cy = float(gx.mean()), float(gy.mean())
        W, Hh = self.nx * self.d, self.ny * self.d
        dist = max(250.0, float(rng.uniform(0.08, 0.16)) * max(W, Hh))
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        x0, x1, y0, y1 = self.bounds
        pad = 2.0 * self.d
        px = float(np.clip(cx + dist * math.cos(ang), x0 + pad, x1 - pad))
        py = float(np.clip(cy + dist * math.sin(ang), y0 + pad, y1 - pad))
        self.pos = np.array([px, py], dtype=float)
        self.heading = math.atan2(cy - py, cx - px)
        self.z_uav = self.z_at(px, py)

    # ------------------------------------------------------------------ 地形
    def h_at(self, x, y):
        """世界坐标下的地面高度（双线性，越界钳位）。"""
        ox, oy = self.terrain_offset
        return self.terrain.at(np.asarray(x, dtype=float) + ox, np.asarray(y, dtype=float) + oy)

    def z_at(self, x, y) -> float:
        """无人机在 (x,y) 的飞行高度。

        - asl（默认）：等气压高度，z 恒为区域平均地面 + H；地形把它抬高时离地高度变小，
      越过山脊时离地高度会被最小离地高度兜住（防撞地）。
        - agl：地形跟随，离地高度恒为 H，地形只影响斜距与通视。
        """
        ground = float(self.h_at(x, y))
        if self.cfg.alt_mode == "asl":
            return max(self.z_ref, ground + self.min_agl)
        return ground + self.cfg.H

    # ------------------------------------------------------------------ Gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.episode_stage = self.stage
        self.episode_cov_target = self._cov_target_for(self.episode_stage)  # 门槛随本回合阶段冻结
        rng = np.random.default_rng(self.np_random.integers(0, 2**32 - 1))
        final_stage = self.episode_cov_target >= 1.0 - 1e-9
        snapshot_mode = bool(
            final_stage
            and self.cfg.endgame_reset_prob > 0.0
            and self.cfg.endgame_snapshot_dir
            and self.cfg.endgame_snapshot_fraction > 0.0
        )
        use_endgame = False
        snapshot = None
        if snapshot_mode:
            use_endgame = float(rng.random()) < self.cfg.endgame_reset_prob
            if use_endgame and float(rng.random()) < self.cfg.endgame_snapshot_fraction:
                if self._endgame_snapshot_paths is None:
                    self._endgame_snapshot_paths = list_endgame_snapshots(
                        self.cfg.endgame_snapshot_dir
                    )
                index = int(rng.integers(0, len(self._endgame_snapshot_paths)))
                snapshot = load_endgame_snapshot(self._endgame_snapshot_paths[index])
                # 用局部 generator 重建原区域，绝不能覆盖 worker 的外层 np_random；
                # 否则抽到同一快照的不同 rank 会在后续自动 reset 中长期同步。
                snapshot_random, _ = gym.utils.seeding.np_random(snapshot.reset_seed)
                rng = np.random.default_rng(
                    snapshot_random.integers(0, 2**32 - 1)
                )
        self._make_region(rng)
        self.endgame_reset = False
        if snapshot is None:
            legacy_endgame = (
                use_endgame if snapshot_mode else (
                    final_stage
                    and self.cfg.endgame_reset_prob > 0.0
                    and float(rng.random()) < self.cfg.endgame_reset_prob
                )
            )
            if legacy_endgame:
                self._init_endgame_state(rng)
                self.endgame_reset = True
                # 残局时限按残格比例回标(2.0 系数+1000s 地板):否则整局 T_max≈27.7ks 下
                # 残局(几十格)的 κ·Δt/T_max 时间压力被稀释约两个数量级,会学出慢收官。
                # 地板 1000s 依据实测:CPP 收尾 seed5 残局需 865s,RL 冠军残局 99→100% 均 ~800s;
                # 给 500s 会让优秀策略在必败局里训练,梯度反而学出放弃。
                remaining = self.n_required - self.cover_count
                self.T_max = max(1000.0, 2.0 * self.T_max * remaining / max(self.n_required, 1))
        self.t = 0.0
        self.path_length = 0.0
        self.succeeded = False
        self._prev_rho = self.cover_count / max(self.n_required, 1)
        self._prev_t = 0.0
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
        self.blocked_cells = 0
        self.last_new_cells = 0
        self.last_rejected_cells = 0
        self.last_shaping = 0.0
        self.last_completion = 0.0
        self.termination_reason = "running"
        self.traj: List[Dict] = []
        if snapshot is not None:
            restore_endgame_snapshot(self, snapshot)
            # 真实快照含数百残格，不能沿用随机小残簇的残格比例公式。
            self.T_max = float(self.cfg.endgame_snapshot_time_limit_s)
            self._prev_rho = self.cover_count / max(self.n_required, 1)
            self._prev_t = 0.0
        self._record(new_cells=0, repeat=0, reward=0.0, done=False)
        return self._get_obs(), self._info()

    def _info(self) -> Dict:
        frac = self.cover_count / max(self.n_required, 1)
        return dict(
            coverage_fraction=float(frac),
            time=float(self.t),
            path_length_m=float(self.path_length),
            steps=int(self.steps),
            turn_total=float(self.turn_total),
            repeat_rate=float(self.repeat_cells / max(self.n_required, 1)),
            is_success=bool(self.succeeded),
            coverage_target=float(self.episode_cov_target),
            stage=int(self.episode_stage),
            region_kind=self.region_kind,
            region_cells=(self.nx, self.ny),
            terrain_relief=float(self.relief),
            alt_mode=str(self.cfg.alt_mode),
            z_uav=float(self.z_uav),
            agl=float(self.z_uav - float(self.h_at(self.pos[0], self.pos[1]))),
            nfz=len(self.nfz_rects),
            outside_valid_rate=float(self.outside_required_count / max(self.valid_cells, 1)),
            gsd_reject_rate=float(self.gsd_rejected_cells / max(self.geometry_cells, 1)),
            blocked_rate=float(self.blocked_cells / max(self.geometry_cells, 1)),
            new_per_image=float(self.cover_count / max(self.image_count, 1)),
            outside_region_count=int(self.outside_region_count),
            nfz_valid_count=int(self.nfz_valid_count),
            image_count=int(self.image_count),
            geometry_cells=int(self.geometry_cells),
            valid_cells=int(self.valid_cells),
            gsd_rejected_cells=int(self.gsd_rejected_cells),
            blocked_cells=int(self.blocked_cells),
            termination_reason=self.termination_reason,
            endgame_reset=bool(getattr(self, "endgame_reset", False)),
        )

    def _record(self, new_cells: int, repeat: int, reward: float, done: bool) -> None:
        self.traj.append(dict(
            x=float(self.pos[0]), y=float(self.pos[1]), heading=float(self.heading),
            pitch=float(self.pitch), yaw=float(self.yaw), t=float(self.t),
            cov=float(self.cover_count / max(self.n_required, 1)),
            rejected=int(self.last_rejected_cells),
            blocked=int(self.blocked_cells),
            new_cells=int(new_cells), repeat=int(repeat), reward=float(reward),
            shaping=float(self.last_shaping), completion=float(self.last_completion),
            done=bool(done),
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

        # 横向档：半锥角的比例，半锥角 = rho / R_min
        phi = self.lat_fracs[None, :, None, None] * (dist / self.cfg.R_min)
        rho = np.broadcast_to(dist, phi.shape)
        x, y = self._endpoint(rho, phi)
        xm, ym = self._endpoint(0.5 * rho, 0.5 * phi)  # 弧中点
        valid = valid & self._in_bounds(x, y) & ~self._in_nfz(x, y) & ~self._in_nfz(xm, ym)

        if c.enforce_settle and not c.lock_gimbal and c.fixed_step_time is None:
            # 快门必须等稳定：rho < V×(转动+恢复) 的拍照动作屏蔽，杜绝途中/恢复期内成像
            settle = np.broadcast_to(cone[None, None], (c.n_dist, c.n_lat, c.n_pitch, c.n_yaw))
            valid = valid & (dist >= settle - 1e-9)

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

    # ------------------------------------------- 状态快照（单步贪心等在线搜索用）
    _SNAP_FIELDS = (
        "t", "steps", "turn_total", "cover_count", "repeat_cells", "image_count",
        "geometry_cells", "valid_cells", "gsd_rejected_cells", "blocked_cells",
        "outside_region_count", "nfz_valid_count", "outside_required_count",
        "last_new_cells", "last_rejected_cells", "last_shaping", "last_completion",
        "termination_reason", "z_uav", "_prev_rho", "_prev_t", "endgame_reset",
        "path_length", "succeeded",
    )

    def save_state(self) -> Dict[str, object]:
        """保存本步之前需要回滚的动态状态（不含地形、区域等静态量）。"""
        snap: Dict[str, object] = {name: getattr(self, name) for name in self._SNAP_FIELDS}
        snap["pos"] = np.array(self.pos, dtype=float, copy=True)
        snap["heading"] = float(self.heading)
        snap["pitch"] = float(self.pitch)
        snap["yaw"] = float(self.yaw)
        snap["covered"] = self.covered.copy()
        snap["traj_len"] = len(self.traj)
        return snap

    def load_state(self, snap: Dict[str, object]) -> None:
        """恢复到 save_state 时的状态，用于试算动作而不污染真实回合。"""
        for name in self._SNAP_FIELDS:
            setattr(self, name, snap[name])
        self.pos = np.array(snap["pos"], dtype=float, copy=True)
        self.heading = float(snap["heading"])
        self.pitch = float(snap["pitch"])
        self.yaw = float(snap["yaw"])
        self.covered = snap["covered"].copy()
        del self.traj[int(snap["traj_len"]):]

    def probe(self, action) -> Tuple[float, bool, bool, int, str, np.ndarray]:
        """试算一步，不改变环境状态。

        返回 (即时奖励, 是否终止 terminated, 是否截断 truncated, 新增有效格, 终止原因, 本步到达位置)。
        第二元对应 gym step 的 terminated：仅达成目标或超预算判负时为 True；超时/出界走 truncated，
        此时第二元为 False、第三元为 True。是否达成目标请看第五元是否为 'success'。
        """
        snap = self.save_state()
        try:
            _, reward, terminated, truncated, _ = self.step(action, _with_obs=False)
            return (
                float(reward), bool(terminated), bool(truncated),
                int(self.last_new_cells), str(self.termination_reason),
                np.array(self.pos, dtype=float, copy=True),
            )
        finally:
            self.load_state(snap)

    def bounds_violation(self, pos: np.ndarray) -> float:
        """位置超出允许活动范围的距离（界内为 0）。"""
        x0, x1, y0, y1 = self.bounds
        return float(max(0.0, x0 - pos[0], pos[0] - x1, y0 - pos[1], pos[1] - y1))

    def edge_clearance(self, pos: np.ndarray) -> float:
        """位置到允许活动范围最近边界的距离（越界为负）。"""
        x0, x1, y0, y1 = self.bounds
        return float(min(pos[0] - x0, x1 - pos[0], pos[1] - y0, y1 - pos[1]))

    # ------------------------------------------------------------------ 成像
    def _camera_axes(self, heading: float, pitch: float, yaw: float):
        """返回 (光轴, 相机短边轴, 相机长边轴)，z 轴向上。"""
        ca, sa = math.cos(heading + yaw), math.sin(heading + yaw)
        ct, st = math.cos(pitch), math.sin(pitch)
        b = (st * ca, st * sa, -ct)                 # 光轴（向下）
        ex = (-sa, ca, 0.0)                          # 短边方向
        ey = (ct * ca, ct * sa, st)                  # 长边方向
        return b, ex, ey

    def _ray_hit(self, x: float, y: float, z: float, dx: float, dy: float, dz: float) -> Tuple[float, float]:
        """沿视线找与地形的交点；射线永远在地形之上时按最大射程返回。"""
        tmax = 3.0 * self.max_slant_range
        if z + tmax * dz > float(self.h_at(x + tmax * dx, y + tmax * dy)):
            return x + tmax * dx, y + tmax * dy
        lo, hi = 0.0, tmax
        for _ in range(28):                       # 二分求交
            mid = 0.5 * (lo + hi)
            if z + mid * dz > float(self.h_at(x + mid * dx, y + mid * dy)):
                lo = mid
            else:
                hi = mid
        t = 0.5 * (lo + hi)
        return x + t * dx, y + t * dy

    def _footprint(self, x: float, y: float, heading: float, pitch: float, yaw: float) -> np.ndarray:
        """相机视场四角射线与地形的交点，返回 4×2 的世界坐标（绘图/掩码共用）。

        四条角射线一起做二分（向量化），数学与逐条二分完全一致，只是快一个量级。
        """
        b, ex, ey = self._camera_axes(heading, pitch, yaw)
        z = self.z_at(x, y)
        u = np.array([-1.0, 1.0, 1.0, -1.0])       # 凸多边形顺序
        v = np.array([-1.0, -1.0, 1.0, 1.0])
        dx = b[0] + u * self.tan_s * ex[0] + v * self.tan_l * ey[0]
        dy = b[1] + u * self.tan_s * ex[1] + v * self.tan_l * ey[1]
        dz = b[2] + u * self.tan_s * ex[2] + v * self.tan_l * ey[2]
        tmax = 3.0 * self.max_slant_range
        above_end = z + tmax * dz > self.h_at(x + tmax * dx, y + tmax * dy)
        lo = np.zeros(4)
        hi = np.full(4, tmax)
        for _ in range(28):                        # 二分求交
            mid = 0.5 * (lo + hi)
            above = z + mid * dz > self.h_at(x + mid * dx, y + mid * dy)
            lo = np.where(above, mid, lo)
            hi = np.where(above, hi, mid)
        t = np.where(above_end, tmax, 0.5 * (lo + hi))
        return np.stack([x + t * dx, y + t * dy], axis=1)

    def observation_masks(
        self,
        quad: np.ndarray,
        x: float,
        y: float,
        heading: Optional[float] = None,
        pitch: Optional[float] = None,
        yaw: Optional[float] = None,
    ) -> Tuple[slice, slice, np.ndarray, np.ndarray]:
        """返回局部窗口、几何视场掩码与"视场内 + GSD 达标 + 未被遮挡"的有效掩码。"""
        heading = self.heading if heading is None else heading
        pitch = self.pitch if pitch is None else pitch
        yaw = self.yaw if yaw is None else yaw

        pad = 1  # 地形起伏会让足迹外扩，留一格余量
        ix0 = max(int(np.floor(quad[:, 0].min() / self.d)) - pad, 0)
        ix1 = min(int(np.floor(quad[:, 0].max() / self.d)) + pad, self.nx - 1)
        iy0 = max(int(np.floor(quad[:, 1].min() / self.d)) - pad, 0)
        iy1 = min(int(np.floor(quad[:, 1].max() / self.d)) + pad, self.ny - 1)
        if ix1 < ix0 or iy1 < iy0:
            empty = np.zeros((0, 0), dtype=bool)
            return slice(0, 0), slice(0, 0), empty, empty.copy()

        sx, sy = slice(ix0, ix1 + 1), slice(iy0, iy1 + 1)
        cx = (np.arange(ix0, ix1 + 1) + 0.5) * self.d
        cy = (np.arange(iy0, iy1 + 1) + 0.5) * self.d
        CX, CY = np.meshgrid(cx, cy, indexing="ij")
        CZ = self.h[sx, sy]                                  # 格心地面高度

        # --- 视场判定：足迹多边形（四条角射线与地形的交点）在地面上的投影 ---
        # 平地时它就是原来的梯形；有地形时四角已按射线-地形求交得到，自动含坡面拉伸
        raw = points_in_polygon(CX, CY, quad)

        # --- GSD 限制 ---
        # 径向 GSD = s·β / cos(i)，β 是单像元角分辨率，i 是视线与局部坡面法向的夹角。
        # 平地上 i 恒等于视线倾角、s = H/cos(i)，退化成原来的 (s/H)² 判据；
        # 有起伏时 i 由坡面法向决定，背向相机的坡更早被拒收。
        z_cam = self.z_at(x, y)
        vx, vy, vz = CX - x, CY - y, CZ - z_cam
        slant_sq = vx * vx + vy * vy + vz * vz
        if self.cfg.slope_gsd:
            gx, gy = self.dhdx[sx, sy], self.dhdy[sx, sy]
            # 坡面法向 n = (-dh/dx, -dh/dy, 1)，cos(i) = |v·n| / (|v|·|n|)
            dot = np.abs(-vx * gx - vy * gy + vz)
            norm_n = np.sqrt(gx * gx + gy * gy + 1.0)
            norm_v = np.sqrt(np.maximum(slant_sq, 1e-12))
            cos_i = np.clip(dot / (norm_v * norm_n), 1e-3, 1.0)
            gsd_ok = slant_sq / (cos_i * cos_i) <= self.max_slant_eff_sq + 1e-9
        else:
            gsd_ok = slant_sq <= self.max_slant_range_sq + 1e-9  # 旧判据：只用斜距

        # --- 通视（地形遮挡） ---
        visible = np.ones_like(raw)
        k = int(self.cfg.los_samples)
        if k >= 2:
            blocked = np.zeros_like(raw)
            for i in range(1, k):
                t = i / k
                hs = self.h_at(x + t * vx, y + t * vy)
                zs = z_cam + t * vz
                blocked |= hs > zs
            visible = ~blocked

        valid = raw & gsd_ok & visible
        return sx, sy, raw, valid

    def _apply_footprint(self, quad: np.ndarray, x: float, y: float) -> Tuple[int, int]:
        """只按 GSD 有效、通视且 required 的格子记账，并累计逐照片诊断事件。"""
        sx, sy, raw, valid = self.observation_masks(quad, x, y)
        self.image_count += 1
        self.geometry_cells += int(raw.sum())
        self.valid_cells += int(valid.sum())
        self.gsd_rejected_cells += int((raw & ~valid).sum())
        self.outside_region_count += int((valid & ~self.in_region[sx, sy]).sum())
        self.nfz_valid_count += int((valid & self.nfz[sx, sy]).sum())
        self.outside_required_count += int((valid & ~self.required[sx, sy]).sum())
        self.last_rejected_cells = int((raw & ~valid).sum())

        sel = valid & self.required[sx, sy]
        sub = self.covered[sx, sy]
        new = int((sel & (sub == 0)).sum())
        rep = int((sel & (sub > 0)).sum())
        sub[sel] += 1
        self.last_new_cells = new
        return new, rep

    def _potential(self, frac_cov: Optional[float] = None) -> float:
        """势函数：(bonus_success - bonus_completion) × 覆盖达标度 × 剩余时间比例。"""
        c = self.cfg
        if frac_cov is None:
            frac_cov = self.cover_count / max(self.n_required, 1)
        reach = min(1.0, frac_cov / max(self.episode_cov_target, 1e-6))
        shaped = max(c.bonus_success - c.bonus_completion, 0.0)
        return shaped * reach * max(0.0, 1.0 - self.t / max(self.T_max, 1e-9))

    def _endgame_potential(self, frac_cov: float) -> float:
        """r7-B 凹势函数：ψ(ρ) = α·(1 − √(1−ρ))，α=0 时恒为 0。"""
        alpha = float(self.cfg.endgame_potential_alpha)
        if alpha <= 0.0:
            return 0.0
        return alpha * (1.0 - math.sqrt(max(0.0, 1.0 - min(1.0, float(frac_cov)))))

    def step(self, action, *, _with_obs: bool = True):
        a = self.decode_action(action)
        c = self.cfg
        mask = self.action_masks()
        if not mask[self._mask_index(a)]:
            # 掩码全空时的兜底：按"原地直飞最小步"处理并扣一小笔固定分。
            # 这是环境约束的兜底，不属于奖励设计的一部分。
            a = np.array([0, (c.n_lat - 1) // 2, 0, (c.n_yaw - 1) // 2])
            penalty_invalid = 1.0
        else:
            penalty_invalid = 0.0

        # --- 动作前先记下势函数值（本步开始前的覆盖与时间）
        phi_old = self._potential()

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
            cone = c.V * max(dt_rot + c.camera_recovery_s, self.t_dwell)  # 与 action_masks 一致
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
        self.path_length += arc_len
        self.steps += 1
        self.turn_total += abs(phi)
        self.z_uav = self.z_at(new_pos[0], new_pos[1])

        quad = self._footprint(new_pos[0], new_pos[1], new_heading, pitch_fire, yaw_fire)
        new_cells, repeat = self._apply_footprint(quad, new_pos[0], new_pos[1])
        self.cover_count += new_cells
        self.repeat_cells += repeat

        # ---------------- 奖励 ----------------
        frac_cov = self.cover_count / max(self.n_required, 1)
        over_budget = bool(
            c.path_budget_m > 0.0
            and not self.endgame_reset
            and self.path_length >= c.path_budget_m
        )
        # 与评估“t < 5000s 才算成功”同口径：恰好到预算线（>=）即判负，优先于覆盖成功。
        self.succeeded = bool(frac_cov >= self.episode_cov_target and not over_budget)
        terminated = bool(self.succeeded or over_budget)
        truncated = False
        out = not self._in_bounds(np.array(new_pos[0]), np.array(new_pos[1]))
        if out:
            truncated = True
        if self.t >= self.T_max:
            truncated = True
        if over_budget:
            # 必须是 terminated 而非 truncated，否则 SB3 标 TimeLimit.truncated 并对末态价值自举。
            truncated = False

        if c.minimal_reward:
            # r6 极简（PBRS，Ng et al. 1999）：整条奖励就是一个势函数差分
            #   Φ(s) = ρ + α·(1 − √(1−ρ)) − κ·t/T_max，终端 成功 +1 / 出界 −1 / 超时 0。
            # α=0 时退化为 r6 原版 Φ = ρ − κ·t/T_max；α>0 是凹势函数，尾部每格边际价值放大：
            # dΦ/dρ = 1 + α/(2√(1−ρ))，ρ=99% 时 1+5α，99.9% 时 1+15.8α。
            # 全部量 ∈ [−1, 2+α]；唯一超参 κ（全程时间代价上限 ≤ |终端奖|，
            # 结构性保证出界/拖延净亏）；ρ 与 T_max 均为本区域相对量（泛化）。
            psi_new = frac_cov + self._endgame_potential(frac_cov)
            psi_old = self._prev_rho + self._endgame_potential(self._prev_rho)
            reward = psi_new - psi_old
            reward -= c.minimal_reward_kappa * (self.t - self._prev_t) / max(self.T_max, 1e-9)
            reward -= penalty_invalid
            if self.succeeded and not out:
                reward += 1.0
            elif out:
                reward -= 1.0
            self.last_shaping = 0.0
            self.last_completion = 0.0
        else:
            # 旧四项（A/B 对照保留，--legacy-reward）—— 语义见模块 docstring
            reward = c.w_cov * new_cells / max(self.n_required, 1)
            reward -= c.w_time * (t_arrival / max(self.T_ref, 1e-6))
            reward -= penalty_invalid
            if out:
                reward += c.penalty_oob
                reward -= c.w_time * max(self.T_max - self.t, 0.0) / max(self.T_ref, 1e-6)
            phi_new = 0.0 if out else self._potential(frac_cov)
            self.last_shaping = phi_new - phi_old
            reward += self.last_shaping
            if self.succeeded and not out:
                self.last_completion = c.bonus_completion * max(0.0, 1.0 - self.t / max(self.T_max, 1e-9))
            else:
                self.last_completion = 0.0
            reward += self.last_completion

        if over_budget:
            reward -= c.path_budget_terminal_penalty

        self._prev_rho = frac_cov
        self._prev_t = self.t
        if over_budget:
            self.termination_reason = "path_budget"
        elif self.succeeded:
            self.termination_reason = "success"
        elif out:
            self.termination_reason = "out_of_bounds"
        elif self.t >= self.T_max:
            self.termination_reason = "timeout"
        else:
            self.termination_reason = "running"

        self._record(new_cells, repeat, reward, terminated or truncated)
        obs = self._get_obs() if _with_obs else None  # 试算时空出观测编码，省一半时间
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
        layers = [cov, reg]
        if self.cfg.obs_terrain:
            # 地形相对高度：相对本机正下方地面，按 H 归一
            rel = np.zeros((n, n), dtype=np.float32)
            if ok.any():
                rel[ok] = np.clip((self.h[ix[ok], iy[ok]] - float(self.h_at(self.pos[0], self.pos[1])))
                                  / max(self.cfg.H, 1e-6), -1.0, 1.0)
            layers.append(rel)
        return np.stack(layers)

    def _global_map(self) -> np.ndarray:
        n = self.cfg.n_global
        ex = np.unique(np.linspace(0, self.nx, n + 1).astype(int))
        ey = np.unique(np.linspace(0, self.ny, n + 1).astype(int))
        cov = np.add.reduceat(np.add.reduceat((self.covered > 0).astype(np.float32), ex[:-1], axis=0), ey[:-1], axis=1)
        reg = np.add.reduceat(np.add.reduceat(self.required.astype(np.float32), ex[:-1], axis=0), ey[:-1], axis=1)
        frac = np.zeros_like(cov)
        np.divide(cov, reg, out=frac, where=reg > 0)
        ratio = reg / np.maximum(reg, 1.0)
        g = np.zeros((self.n_global_ch, n, n), dtype=np.float32)
        g[0, :frac.shape[0], :frac.shape[1]] = frac
        g[1, :ratio.shape[0], :ratio.shape[1]] = ratio
        if self.n_global_ch >= 3:
            # r7-A：残格可见化通道——块内未覆盖 required 格数 / residual_norm_cells，裁剪 [0,1]。
            # 只剩 1 格时该块显示 0.25（原覆盖率通道是 0.9375），对比度大得多。
            uncovered = (self.required & (self.covered == 0)).astype(np.float32)
            unc = np.add.reduceat(np.add.reduceat(uncovered, ex[:-1], axis=0), ey[:-1], axis=1)
            unc = np.clip(unc / max(float(self.cfg.residual_norm_cells), 1e-6), 0.0, 1.0)
            g[2, :unc.shape[0], :unc.shape[1]] = unc
        return g

    def _cluster_neighbor_table(self, nx: int, ny: int) -> List[Tuple[int, ...]]:
        """预生成展平索引 i = ix*ny + iy 的 8 邻接表（不带环绕），按 (nx, ny) 缓存纯几何表。

        只做静态网格几何缓存，不读取也不写入任何回合状态，因此 save_state/load_state 与探针无需改动。
        """
        cache = getattr(self, "_cluster_nbr_cache", None)
        if cache is None:
            cache = self._cluster_nbr_cache = {}
        key = (nx, ny)
        if key not in cache:
            offsets = [
                (dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if not (dx == 0 and dy == 0)
            ]
            table: List[Tuple[int, ...]] = []
            for idx in range(nx * ny):
                ix, iy = divmod(idx, ny)
                table.append(tuple(
                    (ix + dx) * ny + (iy + dy)
                    for dx, dy in offsets
                    if 0 <= ix + dx < nx and 0 <= iy + dy < ny
                ))
            cache[key] = table
        return cache[key]

    def _residual_cluster_features(self, rem: np.ndarray) -> List[float]:
        """簇感知 3K 标量：最近 K 个 8-连通残簇的 (质心前向, 质心侧向, log1p簇大小归一)。

        纯标准库 bytearray 原位标记 BFS（无需 scipy），单趟 O(残格数)；排序键为
        (质心距离平方, 质心世界 x, 质心世界 y)，与 BFS 种子顺序无关、完全确定。不足 K 补零。
        """
        K = int(self.cfg.residual_reps)
        out = [0.0] * (3 * K)
        nx, ny = rem.shape
        flat = rem.ravel()
        rem_ba = bytearray(flat.astype(np.uint8).tobytes())
        nbrs = self._cluster_neighbor_table(nx, ny)
        d = float(self.d)
        pos_x, pos_y = float(self.pos[0]), float(self.pos[1])
        found: List[Tuple[float, float, float, float, float, int]] = []
        for seed in np.flatnonzero(flat).tolist():
            if not rem_ba[seed]:
                continue
            rem_ba[seed] = 0
            stack = [seed]
            sx = sy = cnt = 0
            while stack:
                i = stack.pop()
                q, r = divmod(i, ny)
                sx += q
                sy += r
                cnt += 1
                for nb in nbrs[i]:
                    if rem_ba[nb]:
                        rem_ba[nb] = 0
                        stack.append(nb)
            cx = (sx / cnt + 0.5) * d
            cy = (sy / cnt + 0.5) * d
            px, py = cx - pos_x, cy - pos_y
            found.append((px * px + py * py, cx, cy, px, py, cnt))
        found.sort(key=lambda t: (t[0], t[1], t[2]))
        rng_m = float(self.cfg.residual_range_m)
        denom = math.log1p(max(float(self.cfg.cluster_size_cap), 1.0))
        ch, sh = math.cos(self.heading), math.sin(self.heading)
        for j, (_d2, _cx, _cy, px, py, size) in enumerate(found[:K]):
            out[3 * j] = float(np.clip((px * ch + py * sh) / rng_m, -1.0, 1.0))
            out[3 * j + 1] = float(np.clip((-px * sh + py * ch) / rng_m, -1.0, 1.0))
            out[3 * j + 2] = float(np.clip(math.log1p(size) / denom, 0.0, 1.0))
        return out

    def _residual_features(self) -> List[float]:
        """r7-A：最近 K 个残格代表的机体坐标 + 邻域残格数（长度 3K）。

        残格 = required 且 covered==0；代表按距离由近到远选，彼此间隔 ≥ 3 格（90 m），
        邻域残格数 = 代表周围 3 格内的残格个数（近似簇大小），归一 /16。
        前向/侧向坐标除以 residual_range_m（默认 1500 m，覆盖 stage4 实测最大残格距离）并裁剪到 [−1,1]；无残格时全零。
        obs_cluster=True 时改为最近 K 个 8-连通残簇代表（质心机体坐标 + log1p 簇大小），obs_dim 不变。
        """
        K = int(self.cfg.residual_reps)
        out = [0.0] * (3 * K)
        rem = self.required & (self.covered == 0)
        if not rem.any():
            return out
        if self.cfg.obs_cluster:
            return self._residual_cluster_features(rem)
        ix, iy = np.nonzero(rem)
        gx = (ix + 0.5) * self.d - self.pos[0]
        gy = (iy + 0.5) * self.d - self.pos[1]
        d2 = gx * gx + gy * gy
        if d2.size > 512:  # 只需最近的候选，避免整表排序
            part = np.argpartition(d2, 512)[:512]
            order = part[np.argsort(d2[part])]
        else:
            order = np.argsort(d2)
        sep2 = (3.0 * self.d) ** 2
        rng_m = float(self.cfg.residual_range_m)
        ch, sh = math.cos(self.heading), math.sin(self.heading)
        picked: List[Tuple[float, float]] = []
        for idx in order:
            if len(picked) >= K:
                break
            px, py = float(gx[idx]), float(gy[idx])
            if any((px - qx) ** 2 + (py - qy) ** 2 < sep2 for qx, qy in picked):
                continue
            count = int(((gx - px) ** 2 + (gy - py) ** 2 <= sep2).sum())
            picked.append((px, py))
            j = len(picked) - 1
            out[3 * j] = float(np.clip((px * ch + py * sh) / rng_m, -1.0, 1.0))
            out[3 * j + 1] = float(np.clip((-px * sh + py * ch) / rng_m, -1.0, 1.0))
            out[3 * j + 2] = float(min(count, 16) / 16.0)
        return out

    def _get_obs(self) -> np.ndarray:
        W, Hh = self.nx * self.d, self.ny * self.d
        ch, sh = math.cos(self.heading), math.sin(self.heading)
        cx, cy = W / 2.0, Hh / 2.0
        to_cx, to_cy = cx - self.pos[0], cy - self.pos[1]
        guide_x = (to_cx * ch + to_cy * sh) / max(W, Hh)
        guide_y = (-to_cx * sh + to_cy * ch) / max(W, Hh)
        guide_dist = math.hypot(to_cx, to_cy) / max(W, Hh)
        rem = self.required & (self.covered == 0)
        if rem.any():
            rix, riy = np.nonzero(rem)
            gx = (rix + 0.5) * self.d
            gy = (riy + 0.5) * self.d
            d2 = (gx - self.pos[0]) ** 2 + (gy - self.pos[1]) ** 2
            j = int(np.argmin(d2))
            nx, ny = gx[j] - self.pos[0], gy[j] - self.pos[1]
            near_x = (nx * ch + ny * sh) / max(W, Hh)
            near_y = (-nx * sh + ny * ch) / max(W, Hh)
            near_d = math.sqrt(float(d2[j])) / max(W, Hh)
        else:
            near_x = near_y = near_d = 0.0
        over = self.cover_count / max(self.n_required, 1)

        scalars = np.array([
            self.pos[0] / W,
            self.pos[1] / Hh,
            math.cos(self.heading),
            math.sin(self.heading),
            self.pitch / self.theta_max,
            self.yaw / self.psi_max,
            over,
            min(self.t / self.T_max, 1.0),
            guide_x,
            guide_y,
            guide_dist,
            near_x,
            near_y,
            near_d,
        ], dtype=np.float32)
        if self.cfg.obs_feedback:
            scalars = np.concatenate([scalars, np.array([
                self.last_new_cells / 128.0,
                self.last_rejected_cells / 128.0,
            ], dtype=np.float32)])
        if self.cfg.obs_residual:
            scalars = np.concatenate([
                scalars, np.asarray(self._residual_features(), dtype=np.float32),
            ])
        obs = np.concatenate([self._local_map().ravel(), self._global_map().ravel(), scalars])
        return np.clip(obs, -1.0, 1.0).astype(np.float32)

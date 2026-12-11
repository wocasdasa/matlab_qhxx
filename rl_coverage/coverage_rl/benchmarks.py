"""基准解常量（不训练）：评估 PPO 训练结果时的参考答案。

数据来源
    ``greedy_benchmark.py`` 在本仓库同一环境、同一奖励、同一动作空间下的实测，
    原始记录见 ``outputs/greedy_benchmark*/metrics.csv``（列名与本模块字段一一对应）。

用法
    >>> from coverage_rl.benchmarks import best_reward, get_baselines
    >>> best_reward(4, 11)          # 该区域上最好的基线得分
    139.9723

    训练出来的模型在同一 stage / seed 上跑出的 reward_total 与这里的数值比较，
    达到或超过 ``best_reward`` 才算"学会了规划"，低于 ``worst_reward`` 说明连
    岩式扫描都不如。

重要前提
    每条记录由 ``region_hash`` 绑定具体区域。改动地形、区域形状、奖励权重、
    动作空间（含云台档位）或 ``cell_size`` 后，旧数值不再可比，必须重跑：

        python greedy_benchmark.py --stage 4 --seeds 11 12 --out-dir outputs/greedy_benchmark_stage4
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class BaselineSolution:
    """一条基线实测记录。"""

    policy: str            # greedy / sweep_gimbal / sweep_nadir
    stage: int
    seed: int
    region_kind: str
    region_hash: str
    grid: str              # coarse / fine
    actions: int           # 该档位合法动作总数
    success: bool
    coverage: float
    time_s: float
    steps: int
    termination: str
    reward_total: float
    reward_coverage: float
    reward_time: float
    reward_terminal: float = 0.0
    # 终点奖拆成两部分：reward_shaping 为逐步发放部分之和，reward_terminal 为完成奖与出界罚之和
    reward_shaping: float = 0.0
    note: str = ""

    @property
    def reward_gap(self) -> float:
        return (
            self.reward_coverage + self.reward_time + self.reward_terminal
            + self.reward_shaping - self.reward_total
        )


# ---------------------------------------------------------------------------
# stage 0：24×24 矩形区域，单种子快速回归用的基准
# ---------------------------------------------------------------------------
STAGE0_HASH = "68fd2065d532f0242b0c4c230f4209145b70a2d82f0abaac697c6d51bc83d716"

# ---------------------------------------------------------------------------
# stage 4：134×134 凸多边形区域（relief 188 m 三维地形），正式对比用的基准
# ---------------------------------------------------------------------------
STAGE4_SEED11_HASH = "9cd067cf4efb3f51dca440db9f9715106845091a363d79b4db7ce6aefe1bab6d"
STAGE4_SEED12_HASH = "e6e271d18933cf471bd73e192e6b08762dbe0bce248b181a0d3d31d55b08d0b7"


BASELINES: Dict[Tuple[int, int], Tuple[BaselineSolution, ...]] = {
    (0, 11): (
        BaselineSolution(
            policy="greedy", stage=0, seed=11, region_kind="rect",
            region_hash=STAGE0_HASH, grid="coarse", actions=2268, success=True,
            coverage=0.831597, time_s=21.697, steps=14, termination="success",
            reward_total=130.5267, reward_coverage=83.1597, reward_time=-1.8586,
            reward_shaping=34.4579, reward_terminal=14.7677,
            note="单步贪心全枚举；回合短（14 步），未触边界死锁",
        ),
        BaselineSolution(
            policy="sweep_gimbal", stage=0, seed=11, region_kind="rect",
            region_hash=STAGE0_HASH, grid="coarse", actions=2268, success=True,
            coverage=0.857639, time_s=21.402, steps=17, termination="success",
            reward_total=133.1666, reward_coverage=85.7639, reward_time=-1.8334,
            reward_shaping=34.4653, reward_terminal=14.7708,
            note="云台摆动扫描；stage 0 上的最优基线",
        ),
        BaselineSolution(
            policy="sweep_nadir", stage=0, seed=11, region_kind="rect",
            region_hash=STAGE0_HASH, grid="coarse", actions=2268, success=True,
            coverage=0.800347, time_s=345.498, steps=66, termination="success",
            reward_total=88.1062, reward_coverage=80.0347, reward_time=-29.5966,
            reward_shaping=26.3676, reward_terminal=11.3004,
            note="固定对地扫描；靠长时间磨出覆盖，奖励被时间项吃掉",
        ),
    ),
    (4, 11): (
        BaselineSolution(
            policy="sweep_gimbal", stage=4, seed=11, region_kind="convex",
            region_hash=STAGE4_SEED11_HASH, grid="fine", actions=7020, success=True,
            coverage=1.0, time_s=1634.395, steps=1361, termination="success",
            reward_total=139.9723, reward_coverage=100.0, reward_time=-7.0784,
            reward_shaping=32.9355, reward_terminal=14.1152,
            note="细档（5°/15°）重跑：与粗档逐位相同，脚本扫描用不到多出来的分辨率",
        ),
        BaselineSolution(
            policy="sweep_nadir", stage=4, seed=11, region_kind="convex",
            region_hash=STAGE4_SEED11_HASH, grid="fine", actions=7020, success=False,
            coverage=0.995179, time_s=27710.042, steps=5320, termination="timeout",
            reward_total=-20.491, reward_coverage=99.5179, reward_time=-120.0089,
            reward_terminal=0.0,
            note="细档重跑：与粗档逐位相同",
        ),
        BaselineSolution(
            policy="greedy", stage=4, seed=11, region_kind="convex",
            region_hash=STAGE4_SEED11_HASH, grid="fine", actions=7020, success=False,
            coverage=0.632659, time_s=481.662, steps=400, termination="step_limit",
            reward_total=82.9381, reward_coverage=63.2659, reward_time=-2.086,
            reward_shaping=21.7582, reward_terminal=0.0,
            note=(
                "细档单步贪心（候选抽 512 + 边界缓冲带 + 步数上限 400）："
                "同样 400 步比粗档多覆盖 24.6 个百分点（0.387→0.633），"
                "细档多出来的姿态对逐帧收益有实际帮助；"
                "回合被脚本步数上限截断，总奖励里有 21.76 分是尚未兑现的终点奖，按收回计为 61.18"
            ),
        ),
        BaselineSolution(
            policy="greedy", stage=4, seed=11, region_kind="convex",
            region_hash=STAGE4_SEED11_HASH, grid="coarse", actions=2268, success=False,
            coverage=0.957854, time_s=1796.913, steps=1600, termination="step_limit",
            reward_total=119.3539, reward_coverage=95.7854, reward_time=-7.7822,
            reward_shaping=31.3507, reward_terminal=-0.0,
            note=(
                "单步贪心（候选等间隔抽 512 个 + 边界缓冲带 R_min + 步数上限 1600）："
                "在比云台扫描更长的飞行时间里只覆盖 95.8%，重复拍摄率 6.02；"
                "回合被脚本步数上限截断，总奖励里有 31.35 分是尚未兑现的终点奖，此时出界即被收回，"
                "按收回计只有 88.00，低于参照上限"
            ),
        ),
        BaselineSolution(
            policy="sweep_gimbal", stage=4, seed=11, region_kind="convex",
            region_hash=STAGE4_SEED11_HASH, grid="coarse", actions=2268, success=True,
            coverage=1.0, time_s=1634.395, steps=1361, termination="success",
            reward_total=139.9723, reward_coverage=100.0, reward_time=-7.0784,
            reward_shaping=32.9355, reward_terminal=14.1152,
            note="云台摆动扫描；100% 覆盖且用时短，作为该区域的参照上限",
        ),
        BaselineSolution(
            policy="sweep_nadir", stage=4, seed=11, region_kind="convex",
            region_hash=STAGE4_SEED11_HASH, grid="coarse", actions=2268, success=False,
            coverage=0.995179, time_s=27710.042, steps=5320, termination="timeout",
            reward_total=-20.491, reward_coverage=99.5179, reward_time=-120.0089,
            reward_terminal=0.0,
            note="固定对地扫描；几乎覆盖完但超时。时间上限是 T_ref 的 3 倍，"
                 "w_time=40 时磨到超时的时间代价是 -120，超过覆盖总分，所以总回报为负",
        ),
    ),
    (4, 12): (
        BaselineSolution(
            policy="sweep_gimbal", stage=4, seed=12, region_kind="convex",
            region_hash=STAGE4_SEED12_HASH, grid="coarse", actions=2268, success=True,
            coverage=1.0, time_s=1763.988, steps=1469, termination="success",
            reward_total=139.1772, reward_coverage=100.0, reward_time=-7.6396,
            reward_shaping=32.7718, reward_terminal=14.045,
            note="云台摆动扫描；与 seed 11 一致，跨区域稳定",
        ),
        BaselineSolution(
            policy="sweep_nadir", stage=4, seed=12, region_kind="convex",
            region_hash=STAGE4_SEED12_HASH, grid="coarse", actions=2268, success=True,
            coverage=1.0, time_s=9666.996, steps=1856, termination="success",
            reward_total=90.689, reward_coverage=100.0, reward_time=-41.8666,
            reward_shaping=22.7889, reward_terminal=9.7667,
            note="固定对地扫描成功，但耗时是云台摆动的 5.5 倍",
        ),
    ),
}


def get_baselines(stage: int, seed: int) -> Tuple[BaselineSolution, ...]:
    """取某个 stage/seed 的全部基线记录；没有记录时返回空元组。"""
    return BASELINES.get((int(stage), int(seed)), ())


def get_by_hash(stage: int, region_hash: str, grid: str | None = None) -> Tuple[BaselineSolution, ...]:
    """按区域指纹取基线记录（跨 seed，只要区域完全一致就可比）。

    grid 给定时只返回该档位（coarse / fine）的记录：两档动作空间不同，
    基准不可混用。
    """
    stage = int(stage)
    return tuple(
        sol
        for (st, _seed), items in BASELINES.items()
        if st == stage
        for sol in items
        if sol.region_hash == region_hash and (grid is None or sol.grid == grid)
    )


def best_reward(stage: int, seed: int) -> float:
    """该区域上最好的基线总奖励（参照上限）。"""
    items = get_baselines(stage, seed)
    if not items:
        raise KeyError(f"没有 stage={stage} seed={seed} 的基线记录，先跑 greedy_benchmark.py")
    return max(s.reward_total for s in items)


def worst_reward(stage: int, seed: int) -> float:
    """该区域上最差的基线总奖励（参照下限）。"""
    items = get_baselines(stage, seed)
    if not items:
        raise KeyError(f"没有 stage={stage} seed={seed} 的基线记录，先跑 greedy_benchmark.py")
    return min(s.reward_total for s in items)


def compare(
    stage: int,
    seed: int,
    reward_total: float,
    coverage: float,
    success: bool,
) -> str:
    """把一次评估结果与基线比较，返回一句话结论。"""
    hi, lo = best_reward(stage, seed), worst_reward(stage, seed)
    if reward_total >= hi:
        verdict = "达到/超过最优基线"
    elif reward_total >= lo:
        verdict = "介于两条基线之间"
    else:
        verdict = "低于最差基线"
    return (
        f"stage{stage} seed{seed}: reward={reward_total:.3f} "
        f"coverage={coverage:.4f} success={int(bool(success))} → {verdict}"
        f"（基线区间 {lo:.3f} ~ {hi:.3f}）"
    )


def compare_hash(
    stage: int,
    region_hash: str,
    reward_total: float,
    coverage: float,
    success: bool,
    grid: str | None = None,
) -> str:
    """按区域指纹对照基线；该区域没有基准记录时返回空串（表示不可比）。"""
    items = get_by_hash(stage, region_hash, grid)
    if not items:
        return ""
    hi = max(s.reward_total for s in items)
    lo = min(s.reward_total for s in items)
    if reward_total >= hi:
        verdict = "达到/超过最优基线"
    elif reward_total >= lo:
        verdict = "介于两条基线之间"
    else:
        verdict = "低于最差基线"
    detail = ", ".join(f"{s.policy}={s.reward_total:.2f}" for s in items)
    grid_tag = f"[{grid}]" if grid else ""
    return (
        f"stage{stage}{grid_tag} 基准对照: reward={reward_total:.3f} coverage={coverage:.4f} "
        f"success={int(bool(success))} → {verdict}（{detail}）"
    )

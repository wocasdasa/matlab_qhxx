"""SweepPolicy 区域感知航线（required 格包围盒逐带裁剪）测试。

背景：原实现航线横穿整个世界（0..W），与覆盖区域无关，30 局评估中
44%~81% 的有效拍摄落在区域外。区域模式按 required 格的逐带范围裁剪
航线并跳过空带；world 模式保留历史口径。
"""

from __future__ import annotations

import numpy as np
import pytest

from baselines import SweepPolicy, run_scripted_episode
from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.terrain import TerrainConfig


def _make_env(seed: int = 0) -> CoverageEnv:
    env = CoverageEnv(EnvConfig(), stage=0, seed=seed)
    env.reset(seed=seed)
    return env


def test_orientation_search_aligns_lanes_with_long_axis() -> None:
    """方向优化 CPP：细长区域应选出沿长轴飞的朝向（航线以该轴为主向）。"""
    env = _make_env()
    env.required[:] = False
    env.required[10:14, 2:22] = True  # 竖长条（x 窄 y 长）
    policy = SweepPolicy(env, sweep_gimbal=True)
    assert policy.legs, "应规划出航线"
    vertical = sum(
        1 for s, e in policy.legs if abs(e[1] - s[1]) >= abs(e[0] - s[0])
    )
    assert vertical >= len(policy.legs) * 0.8, (
        f"细长区域应沿长轴飞：{vertical}/{len(policy.legs)} 条竖直"
    )


def test_orientation_lanes_stay_within_bounds() -> None:
    """方向优化 CPP：任意朝向下航线端点都必须落在环境合法活动范围内。"""
    for seed in (0, 3, 7):
        env = CoverageEnv(EnvConfig(), stage=0, seed=seed)
        env.reset(seed=seed)
        policy = SweepPolicy(env, sweep_gimbal=True)
        x0, x1, y0, y1 = env.bounds
        for s, e in policy.legs:
            for px, py in (s, e):
                assert x0 - 1e-9 <= px <= x1 + 1e-9, (seed, px, py)
                assert y0 - 1e-9 <= py <= y1 + 1e-9, (seed, px, py)


@pytest.mark.parametrize("sweep_gimbal", [False, True])
def test_orientation_default_covers_fragmented_region(sweep_gimbal: bool) -> None:
    """默认（朝向搜索）端到端：碎片化区域仍全覆盖。"""
    env = CoverageEnv(EnvConfig(terrain=TerrainConfig(mode="flat")), stage=0, seed=3)
    env.reset(seed=3)
    env.required[:] = False
    env.required[2:6, 3:9] = True
    env.required[16:21, 12:19] = True
    env.n_required = int(env.required.sum())

    policy = SweepPolicy(env, sweep_gimbal=sweep_gimbal)
    for _ in range(20000):
        action = policy.act()
        _obs, _reward, _term, _trunc, info = env.step(action)
        if info["coverage_fraction"] >= 1.0:
            break
    assert info["coverage_fraction"] == pytest.approx(1.0), (
        sweep_gimbal, info["coverage_fraction"], info["steps"]
    )


@pytest.mark.parametrize("sweep_gimbal", [False, True])
def test_region_mode_legs_stay_within_required_bbox(sweep_gimbal: bool) -> None:
    env = _make_env()
    d = env.d
    env.required[:] = False
    env.required[6:14, 5:20] = True  # x∈[6,14)、y∈[5,20) 格

    policy = SweepPolicy(env, sweep_gimbal=sweep_gimbal, orientations=1)
    tol = 2.0 * env.cfg.R_min  # 端点只允许转弯余量级的外扩
    x_lo, x_hi = 6 * d - tol, 14 * d + tol
    y_lo, y_hi = 5 * d - tol, 20 * d + tol
    assert policy.legs, "区域模式应至少规划出一条航线"
    for s, e in policy.legs:
        for px, py in (s, e):
            assert x_lo <= px <= x_hi, (sweep_gimbal, px, py)
            assert y_lo <= py <= y_hi, (sweep_gimbal, px, py)


@pytest.mark.parametrize("sweep_gimbal", [False, True])
def test_region_mode_skips_bands_without_required_cells(sweep_gimbal: bool) -> None:
    env = _make_env()
    d = env.d
    env.required[:] = False
    env.required[4:12, 8:11] = True  # 只占中部窄条，其余全是空带

    policy = SweepPolicy(env, sweep_gimbal=sweep_gimbal, orientations=1)
    ys = sorted({float(p[1]) for leg in policy.legs for p in leg})
    assert ys, "应至少有一条航线"
    band = env.w + 2.0 * env.cfg.H * float(np.tan(env.theta_max))
    lo, hi = 8 * d - band, 11 * d + band  # required 条带外扩一个幅宽
    for y in ys:
        assert lo <= y <= hi, (sweep_gimbal, y)


def test_world_mode_keeps_legacy_full_span_legs() -> None:
    env = _make_env()
    policy = SweepPolicy(env, sweep_gimbal=True, area="world")
    big_w = env.nx * env.d  # 方形世界 long_x=True：全部航线沿 x 横穿世界
    assert policy.legs
    for s, e in policy.legs:
        assert {round(s[0], 6), round(e[0], 6)} == {0.0, round(big_w, 6)}, (s, e)
        assert abs(e[1] - s[1]) < 1e-9  # 同一条航线 y 不变
    ys = [float(s[1]) for s, _ in policy.legs]
    assert len(set(ys)) >= 2  # 多条不同 y 的航线构成往复


def test_region_mode_reduces_total_leg_length() -> None:
    """浪费要真的变少：同一 required 下，区域模式总航程明显短于全世界模式。"""
    env = _make_env()
    env.required[:] = False
    env.required[6:14, 5:20] = True

    region = SweepPolicy(env, sweep_gimbal=True, orientations=1)
    world = SweepPolicy(env, sweep_gimbal=True, area="world")
    total = lambda legs: sum(float(np.linalg.norm(e - s)) for s, e in legs)
    assert total(region.legs) < 0.9 * total(world.legs)
    assert len(region.legs) <= len(world.legs)


@pytest.mark.parametrize("sweep_gimbal", [False, True])
def test_mopup_lanes_cover_leftover_cells(sweep_gimbal: bool) -> None:
    """补漏微航线不变量：航迹并集无漏缝、剩余格落在幅宽覆盖内、端点外扩。"""
    env = _make_env()
    env.required[:] = False
    env.required[10:16, 8:14] = True
    policy = SweepPolicy(env, sweep_gimbal=sweep_gimbal, orientations=1)

    ix, iy = policy._cell_ix, policy._cell_iy
    env.covered[ix, iy] = 1
    env.covered[ix[20:26], iy[20:26]] = 0  # 留 6 个相邻格当剩余簇
    leftover = policy._cell_xy[env.covered[ix, iy] == 0]
    lanes = policy._build_mopup_lanes()
    assert lanes, "有剩余格时应建出微航线"

    band = env.w + 2.0 * env.cfg.H * float(np.tan(env.theta_max)) if sweep_gimbal else env.w
    step = band * (1.0 - env.cfg.overlap_cross)
    # 排布轴 = 航线不变的那个坐标
    axis = 1 if policy._long_x else 0
    along = 0 if policy._long_x else 1
    track = sorted({round(float(p[axis]), 6) for leg in lanes for p in leg})
    assert all(b - a <= step + 1e-6 for a, b in zip(track, track[1:])), track
    lo_cells = float(leftover[:, axis].min())
    hi_cells = float(leftover[:, axis].max())
    assert track[0] - band / 2.0 <= lo_cells + 1e-6
    assert track[-1] + band / 2.0 >= hi_cells - 1e-6
    # 飞行轴：端点外扩 margin（未触世界边界时航线长 ≥ 2*margin）
    m = policy._mopup_margin
    for s, e in lanes:
        length = float(np.linalg.norm(e - s))
        if (s[along] == 0.0 and e[along] == env.nx * env.d) or (
            s[along] == 0.0 and e[along] == env.ny * env.d
        ):
            continue  # 被世界边界截断的航线不约束长度
        assert length >= 2.0 * m - 1e-6, length


def test_mopup_target_follows_lane_start_then_lanes() -> None:
    """进入补漏模式后：先飞首条微航线起点，随后按航线推进。"""
    env = _make_env()
    env.required[:] = False
    env.required[6:14, 5:20] = True
    policy = SweepPolicy(env, sweep_gimbal=True)

    ix, iy = policy._cell_ix, policy._cell_iy
    env.covered[ix, iy] = 1
    env.covered[ix[5], iy[5]] = 0  # 留一个漏格
    policy._mopup = True
    policy._mopup_lanes = policy._build_mopup_lanes()
    policy._mopup_idx = 0
    policy._mopup_started = False

    first = policy._target()
    assert np.allclose(first, policy._mopup_lanes[0][0])  # 远离时指向起点
    env.pos = np.array(policy._mopup_lanes[0][0])  # 到达起点后开始跟踪
    on_lane = policy._target()
    lane_end = np.asarray(policy._mopup_lanes[0][1])
    proj = float(np.dot(on_lane - policy._mopup_lanes[0][0],
                        lane_end - policy._mopup_lanes[0][0]))
    assert proj > 0.0  # 沿航线前进方向


def test_mopup_lanes_reach_world_edge_row() -> None:
    """评审缺陷 1 回归：世界边缘格行需要伸出边界外的微航线才够得着。

    nx=39（W=1170 < Hh=1200，非 long_x）时 nadir 航线网格在旧实现下
    最后一条止于 x=1072.02，距边缘列格心 x=1155 达 82.98m > w/2，
    永远拍不到；修复后网格允许外伸到 span + w/2。
    """
    env = CoverageEnv(EnvConfig(terrain=TerrainConfig(mode="flat")), stage=0, seed=0)
    env.stages[0] = {**env.stages[0], "nx": 39, "ny": 40}
    env.reset(seed=0)
    policy = SweepPolicy(env, sweep_gimbal=False, orientations=1)
    assert not policy._long_x

    ix, iy = policy._cell_ix, policy._cell_iy
    env.covered[ix, iy] = 1
    edge = ix == (env.nx - 1)
    env.covered[ix[edge], iy[edge]] = 0  # 仅留 +x 边缘一列

    lanes = policy._build_mopup_lanes()
    assert lanes
    x_edge = float((env.nx - 1) + 0.5) * env.d
    nearest = min(abs(float(p[0]) - x_edge) for leg in lanes for p in leg)
    assert nearest <= env.w / 2.0 + 1e-6, (nearest, env.w / 2.0)


def test_unseeded_run_keeps_policy_planned_region() -> None:
    """评审缺陷 2 回归：reset_seed=None 时不得重画区域。

    区域感知 SweepPolicy 在构造时读取 required；若 run_scripted_episode
    在无 seed 的 reset 里推进 RNG 重画多边形，策略就会规划 A 区、飞 B 区。
    """
    from evaluate import region_hash

    env = CoverageEnv(EnvConfig(), stage=1, seed=11)
    env.reset(seed=11)
    policy = SweepPolicy(env, sweep_gimbal=True)
    planned = region_hash(env)

    run_scripted_episode(env, policy, max_steps=5)

    assert region_hash(env) == planned


@pytest.mark.parametrize("sweep_gimbal", [False, True])
def test_region_mode_episode_still_covers_fragmented_region(sweep_gimbal: bool) -> None:
    """碎片化区域端到端：区域模式必须仍把 required 全部覆盖（不因裁剪漏格）。"""
    env = CoverageEnv(EnvConfig(terrain=TerrainConfig(mode="flat")), stage=0, seed=3)
    env.reset(seed=3)
    env.required[:] = False
    env.required[2:6, 3:9] = True
    env.required[16:21, 12:19] = True  # 两块互不相连的 required 区
    env.n_required = int(env.required.sum())  # 覆盖率分母同步

    policy = SweepPolicy(env, sweep_gimbal=sweep_gimbal)
    # 只验证规划性质（裁剪不漏格）：忽略 T_max 截断，覆盖到 1.0 为止
    for _ in range(20000):
        action = policy.act()
        _obs, _reward, _terminated, _truncated, info = env.step(action)
        if info["coverage_fraction"] >= 1.0:
            break
    assert info["coverage_fraction"] == pytest.approx(1.0), (
        sweep_gimbal, info["coverage_fraction"], info["steps"]
    )

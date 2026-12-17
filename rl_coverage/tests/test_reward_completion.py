"""完成奖与出界罚的剩余时间计费。

终点奖 bonus_success 拆成两部分：
- bonus_success - bonus_completion：以势函数形式逐步发放（覆盖每前进一格拿一小笔）；
- bonus_completion：覆盖达标那一步一次性发放，按剩余时间比例折减，未达标（超时/出界）拿不到。
出界罚 = penalty_oob + 剩余时间的时间代价，保证"提前出界"永远不比"继续飞到超时"分数高。
"""

from __future__ import annotations

import numpy as np
import pytest

from baselines import SweepPolicy, run_scripted_episode
from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.terrain import TerrainConfig


def flat_env(stage: int = 0, seed: int = 0) -> CoverageEnv:
    cfg = EnvConfig(minimal_reward=False, terrain=TerrainConfig(mode="flat"))
    env = CoverageEnv(cfg, stage=stage, seed=seed)
    env.reset(seed=seed)
    return env


def _others(env: CoverageEnv, rec: dict, t_prev: float) -> float:
    """一步奖励里除去覆盖项与时间项之后剩下的部分（塑形 + 完成奖 + 出界罚）。"""
    c = env.cfg
    cov = c.w_cov * rec["new_cells"] / max(env.n_required, 1)
    tim = -c.w_time * (rec["t"] - t_prev) / max(env.T_ref, 1e-6)
    return rec["reward"] - cov - tim


def _lump(env: CoverageEnv, rec: dict, t_prev: float) -> float:
    """完成奖 = 其余项 − 塑形项。"""
    return _others(env, rec, t_prev) - rec["shaping"]


def test_completion_lump_is_paid_only_on_the_success_step() -> None:
    """完成奖只在达标那一步发放一次，金额 = bonus_completion × 剩余时间比例。"""
    env = flat_env()
    info, traj = run_scripted_episode(env, SweepPolicy(env, sweep_gimbal=True))
    assert info["is_success"], "摆动扫描在 stage0 应当达标"

    t_prev = 0.0
    lumps = []
    for rec in traj[1:]:
        lumps.append(_lump(env, rec, t_prev))
        t_prev = rec["t"]

    c = env.cfg
    expected = c.bonus_completion * (1.0 - info["time"] / env.T_max)
    assert abs(lumps[-1] - expected) < 1e-6
    assert all(abs(x) < 1e-9 for x in lumps[:-1])


def test_completion_lump_decays_with_remaining_time() -> None:
    """飞到一半时间才达标：完成奖只剩一半；未达标拿不到。"""
    env = flat_env()
    c = env.cfg
    env.t = 0.5 * env.T_max
    idx = np.flatnonzero(env.required.ravel())
    xs, ys = np.unravel_index(idx, env.required.shape)
    n_mark = int(np.ceil(env.episode_cov_target * env.n_required))
    env.covered[xs[:n_mark], ys[:n_mark]] = 1
    env.cover_count = n_mark

    _, _, terminated, _, info = env.step(0)
    assert terminated and info["termination_reason"] == "success"
    rec = env.traj[-1]
    lump = _lump(env, rec, 0.5 * env.T_max)
    assert abs(lump - c.bonus_completion * (1.0 - rec["t"] / env.T_max)) < 1e-9


def test_timeout_pays_no_completion_lump() -> None:
    """磨到时间上限结束：没有完成奖。"""
    env = flat_env(stage=4)
    c = env.cfg
    env.t = env.T_max  # 下一步立即超时；覆盖率远未达标
    assert env.cover_count < env.episode_cov_target * env.n_required

    _, _, _, truncated, info = env.step(0)

    assert truncated and info["termination_reason"] == "timeout"
    assert abs(_lump(env, env.traj[-1], env.T_max)) < 1e-9
    assert c.bonus_completion > 0.0, "没有完成奖时这条测试没有约束力"


def test_shaped_part_is_total_minus_completion() -> None:
    """逐步发放的部分上限是 bonus_success - bonus_completion，不是整笔终点奖。"""
    env = flat_env()
    info, traj = run_scripted_episode(env, SweepPolicy(env, sweep_gimbal=True))
    c = env.cfg

    expected = (c.bonus_success - c.bonus_completion) * (1.0 - info["time"] / env.T_max)
    assert abs(sum(rec["shaping"] for rec in traj[1:]) - expected) < 1e-6


@pytest.mark.parametrize("cov", [0.3, 0.6, 0.99])
@pytest.mark.parametrize("frac_t", [0.0, 0.2, 0.5])
def test_out_of_bounds_never_beats_flying_to_timeout(cov: float, frac_t: float) -> None:
    """同样飞不完的回合：现在出界结束的总回报 <= 一直飞到超时的总回报。"""
    env = flat_env(stage=4)
    c = env.cfg
    env.cover_count = int(cov * env.n_required)
    env.t = frac_t * env.T_max
    x0, x1, y0, y1 = env.bounds
    env.pos = np.array([x1 - 0.5, 0.5 * (y0 + y1)])
    env.heading = 0.0
    t_before = env.t

    _, reward, _, truncated, info = env.step(0)
    assert truncated and info["termination_reason"] == "out_of_bounds"

    # 出界结束：从回合开始算的总回报 = 已拿的覆盖分 - 出界前已付的时间代价 + 这一步的奖励
    return_oob = (
        c.w_cov * int(cov * env.n_required) / env.n_required
        - c.w_time * t_before / env.T_ref
        + reward
    )
    # 继续飞到超时（不再有新覆盖）：覆盖分 - 全程时间代价
    return_timeout = c.w_cov * env.cover_count / env.n_required - c.w_time * env.T_max / env.T_ref

    assert return_oob <= return_timeout + 1e-9
    assert reward < c.penalty_oob - c.w_time * (env.T_max - env.t) / env.T_ref + 1e-6

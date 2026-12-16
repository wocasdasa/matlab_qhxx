"""终点奖的势函数形式：断崖消除、总回报不变、出界没收已累计的势。"""

from __future__ import annotations

import numpy as np

from baselines import SweepPolicy, run_scripted_episode
from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.terrain import TerrainConfig


def flat_env(stage: int = 0, seed: int = 0) -> CoverageEnv:
    cfg = EnvConfig(minimal_reward=False, terrain=TerrainConfig(mode="flat"))
    env = CoverageEnv(cfg, stage=stage, seed=seed)
    env.reset(seed=seed)
    return env


def _split(env: CoverageEnv, rec: dict, t_prev: float) -> tuple[float, float]:
    """把一步奖励拆成（覆盖项 + 时间项，其余项）。"""
    c = env.cfg
    cov = c.w_cov * rec["new_cells"] / max(env.n_required, 1)
    tim = -c.w_time * (rec["t"] - t_prev) / max(env.T_ref, 1e-6)
    return cov + tim, rec["reward"] - cov - tim


def _run_sweep(seed: int = 11):
    env = flat_env(seed=seed)
    info, traj = run_scripted_episode(env, SweepPolicy(env, sweep_gimbal=True))
    return env, info, traj[1:]  # traj[0] 是 reset 时的占位记录


def test_completion_bonus_is_paid_gradually_not_at_the_last_step() -> None:
    """达标那一步不能独自背走整笔终点奖：断崖会让 99.9% 与 100% 的价值函数相差几十倍步奖励。"""
    env, info, steps = _run_sweep()
    assert info["is_success"], "摆动扫描在 stage0 应当达标"

    t_prev = 0.0
    others = []
    for rec in steps:
        _, rest = _split(env, rec, t_prev)
        others.append(rest)
        t_prev = rec["t"]

    assert others[-1] < env.cfg.bonus_success * 0.5
    assert sum(others) > env.cfg.bonus_success * 0.9


def test_shaping_keeps_total_return_of_a_finished_episode() -> None:
    """塑形不改变最优策略：达标回合的总回报仍是 覆盖 − 时间 + bonus × 剩余时间比例。"""
    env, info, steps = _run_sweep()
    c = env.cfg

    expected = (
        c.w_cov * info["coverage_fraction"]
        - c.w_time * info["time"] / env.T_ref
        + c.bonus_success * (1.0 - info["time"] / env.T_max)
    )
    assert abs(sum(rec["reward"] for rec in steps) - expected) < 1e-6


def test_out_of_bounds_forfeits_accumulated_potential() -> None:
    """高覆盖时出界：除了出界罚，还要扣掉已经累计的终点奖，避免"早退出止损"。"""
    env = flat_env(stage=4)  # 门槛 100%：留 10% 不标，这一步不可能达标
    c = env.cfg
    idx = np.flatnonzero(env.required.ravel())
    xs, ys = np.unravel_index(idx[: int(0.9 * idx.size)], env.required.shape)
    env.covered[xs, ys] = 1
    env.cover_count = int(xs.size)
    x0, x1, y0, y1 = env.bounds
    env.pos = np.array([x1 - 0.5, 0.5 * (y0 + y1)])
    env.heading = 0.0

    _, reward, _, truncated, info = env.step(0)

    assert truncated and info["termination_reason"] == "out_of_bounds"
    assert reward < c.penalty_oob - 0.8 * c.bonus_success

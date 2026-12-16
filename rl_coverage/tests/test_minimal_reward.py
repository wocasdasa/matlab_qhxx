"""极简奖励（minimal_reward）语义测试：r6 设计——势函数差分 + 对称终端 ±1。

设计（Ng et al. 1999 PBRS）：
  每步 r = (ρ_t − ρ_{t−1}) − κ·(t_t − t_{t−1})/T_max
  终端: 成功 +1 ｜ 出界 −1 ｜ 超时 0
  全部量 ∈ [−1, 2]，唯一超参 κ；ρ 与时间均按本区域相对量定义（泛化性）。
"""

from __future__ import annotations

import numpy as np
import pytest

from baselines import SweepPolicy
from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.terrain import TerrainConfig

KAPPA = 0.5  # 与 EnvConfig.minimal_reward_kappa 默认一致


def min_env(stage: int = 0, seed: int = 0, **kw) -> CoverageEnv:
    cfg = EnvConfig(minimal_reward=True, terrain=TerrainConfig(mode="flat"), **kw)
    env = CoverageEnv(cfg, stage=stage, seed=seed)
    env.reset(seed=seed)
    return env


def test_step_reward_equals_potential_difference() -> None:
    """逐步奖励必须恰等于 Δρ − κ·Δt/T_max（终端步另有 ±1）。"""
    env = min_env()
    policy = SweepPolicy(env, sweep_gimbal=True)
    for _ in range(30):
        prev_rho = env.cover_count / max(env.n_required, 1)
        prev_t = env.t
        action = policy.act()
        _o, reward, term, trunc, _i = env.step(action)
        rho = env.cover_count / max(env.n_required, 1)
        expected = (rho - prev_rho) - KAPPA * (env.t - prev_t) / env.T_max
        if term or trunc:
            expected += 1.0 if env.termination_reason == "success" else (
                -1.0 if env.termination_reason == "out_of_bounds" else 0.0)
        assert reward == pytest.approx(expected, abs=1e-9), (reward, expected)


def test_success_episode_total_in_expected_band() -> None:
    """成功局总回报 = ρ_T − κ·t/T + 1（ρ_T = 该阶段覆盖门槛），跨 stage 同构。"""
    for stage in (0, 2):
        env = min_env(stage=stage, seed=11)
        policy = SweepPolicy(env, sweep_gimbal=True)
        total = 0.0
        info = {}
        for _ in range(20000):
            action = policy.act()
            _o, r, term, trunc, info = env.step(action)
            total += r
            if term or trunc:
                break
        assert info["is_success"], f"stage{stage} 示范应达标"
        rho_t = info["coverage_fraction"]
        expected = rho_t - KAPPA * info["time"] / env.T_max + 1.0
        assert total == pytest.approx(expected, abs=1e-6)
        assert 1.0 + rho_t - KAPPA <= total <= 1.0 + rho_t


def test_oob_is_always_net_loss() -> None:
    """出界局总回报必为负（终端 −1 压过省下的时间代价 ≤κ）。"""
    cfg = EnvConfig(minimal_reward=True, terrain=TerrainConfig(mode="flat"))
    env = CoverageEnv(cfg, stage=0, seed=7)
    env.reset(seed=7)
    total = 0.0
    info = {}
    for _ in range(400):
        mask = env.action_masks()
        _o, r, term, trunc, info = env.step(int(np.flatnonzero(mask)[0]))
        total += r
        if term or trunc:
            break
    if info.get("termination_reason") != "out_of_bounds":
        pytest.skip("该种子未触发出界")
    assert total < 0.0, f"出界局总回报应必为负，实际 {total}"


def test_legacy_reward_still_selectable() -> None:
    """minimal_reward=False 时走旧五项路径（A/B 对照保留）。"""
    cfg = EnvConfig(minimal_reward=False, terrain=TerrainConfig(mode="flat"))
    env = CoverageEnv(cfg, stage=0, seed=0)
    env.reset(seed=0)
    policy = SweepPolicy(env, sweep_gimbal=True)
    _o, r, _t, _r, info = env.step(policy.act())
    # 旧路径量级由 w_cov 主导（每格 w_cov/n_required），与极简的 ≤κ+1 量级不同
    assert np.isfinite(r)


def test_kappa_configurable() -> None:
    cfg = EnvConfig(minimal_reward=True, minimal_reward_kappa=0.2,
                    terrain=TerrainConfig(mode="flat"))
    env = CoverageEnv(cfg, stage=0, seed=0)
    env.reset(seed=0)
    assert env.cfg.minimal_reward_kappa == 0.2

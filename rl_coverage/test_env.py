#!/usr/bin/env python
"""环境自检：不依赖 torch / sb3，只验证几何、掩码、覆盖记账与基线策略。

    python test_env.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import SweepPolicy, run_scripted_episode  # noqa: E402
from coverage_rl import CoverageEnv, EnvConfig, points_in_polygon  # noqa: E402
from coverage_rl.terrain import TerrainConfig  # noqa: E402


def flat_cfg(**kw) -> EnvConfig:
    """平地配置：几何恒等式只在平地上成立，用它做纯几何断言。"""
    return EnvConfig(terrain=TerrainConfig(mode="flat"), **kw)


def test_polygon() -> None:
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    px, py = np.array([0.5, 1.5, 0.2]), np.array([0.5, 0.5, 0.8])
    res = points_in_polygon(px, py, sq)
    assert res.tolist() == [True, False, True], res
    # 凹多边形（L 形）
    lpoly = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], float)
    res = points_in_polygon(np.array([1.5, 1.5, 0.5]), np.array([1.5, 0.5, 1.5]), lpoly)
    assert res.tolist() == [False, True, True], res
    print("ok polygon")


def test_obs_and_mask() -> None:
    env = CoverageEnv(EnvConfig(), stage=0, seed=0)
    env.reset(seed=0)
    assert env.cfg.coverage_target == 1.0
    assert env.cfg.max_gsd_m == 0.10
    obs = env._get_obs()
    assert obs.shape == (env.obs_dim,), obs.shape
    assert np.all(np.isfinite(obs)) and obs.min() >= -1 and obs.max() <= 1
    mask = env.action_masks()
    assert mask.shape == (env.action_space.n,)
    assert mask.any()
    # 掩码的形状重排与四维档位一致
    m4 = mask.reshape(env.nvec)
    assert m4.shape == env.nvec
    # 锁定云台时只有俯仰 0、方位中间档可选
    cfg = EnvConfig(lock_gimbal=True)
    env2 = CoverageEnv(cfg, stage=0, seed=0)
    env2.reset(seed=0)
    m2 = env2.action_masks().reshape(env2.nvec)
    assert not m2[:, :, 1:, :].any() and m2[:, :, 0, (cfg.n_yaw - 1) // 2].any()
    print("ok obs/mask")


def test_step_and_footprint() -> None:
    env = CoverageEnv(flat_cfg(), stage=0, seed=1)
    env.reset(seed=1)
    # 把无人机放到区域中心正上方，云台竖直向下，直飞一步，应当覆盖到区域格子
    env.pos = np.array([env.nx * env.d / 2.0, env.ny * env.d / 2.0])
    env.heading = 0.0
    env.pitch, env.yaw = 0.0, 0.0
    a = np.array([env.cfg.n_dist - 1, (env.cfg.n_lat - 1) // 2, 0, (env.cfg.n_yaw - 1) // 2])
    quad = env._footprint(env.pos[0], env.pos[1], env.heading, 0.0, 0.0)
    # 下视足迹：短边沿 y（约 144 m），长边沿 x（约 216 m）
    dx = quad[:, 0].max() - quad[:, 0].min()
    dy = quad[:, 1].max() - quad[:, 1].min()
    assert abs(dx - 2 * env.cfg.H * math.tan(env.a_l)) < 1e-3, dx
    assert abs(dy - env.w) < 1e-3, dy
    obs, r, term, trunc, info = env.step(a)
    assert env.cover_count > 0 and r > 0
    # 俯仰 45° 时足迹沿倾斜方向拉长
    q45 = env._footprint(0, 0, 0.0, env.theta_max, 0.0)
    assert q45[:, 0].max() > env.cfg.H * math.tan(env.theta_max)
    print(f"ok step: new_cells={info['coverage_fraction']:.3f} reward={r:.2f} quad_nadir={dx:.0f}x{dy:.0f}m")


def test_mask_blocks_nfz() -> None:
    env = CoverageEnv(flat_cfg(), stage=2, seed=3)
    env.stages[env.stage]["nfz_max"] = 1  # 默认课程已关闭禁飞区，这里显式打开以检验掩码逻辑
    for _ in range(20):
        env.reset(seed=int(env.np_random.integers(0, 2**31 - 1)))
        if env.nfz_rects:
            break
    assert env.nfz_rects, "20 次重置未生成禁飞区，概率极低"
    # 构造一个指向禁飞区的动作：取禁飞区左下角的格子，云台方位从 -90° 转到 +90°，锥高约 58 m
    ixs = np.flatnonzero(env.nfz.any(axis=1))
    ix = int(ixs[0])
    iy = int(np.flatnonzero(env.nfz[ix, :])[0])
    X = ix * env.d
    env.pos = np.array([X - 40.0, (iy + 0.5) * env.d])
    env.heading = 0.0
    env.pitch, env.yaw = 0.0, -env.psi_max
    yaw_idx = env.cfg.n_yaw - 1
    cone = env.cfg.V * abs(env.yaw_targets[yaw_idx] - env.yaw) / env.omega_y
    assert cone > 50.0, cone
    mask = env.action_masks().reshape(env.nvec)
    far = mask[env.cfg.n_dist - 1, (env.cfg.n_lat - 1) // 2, 0, yaw_idx]
    near = mask[0, (env.cfg.n_lat - 1) // 2, 0, yaw_idx]
    assert not far, f"远档（{cone:.0f} m）应落入禁飞区而被屏蔽"
    assert near, f"近档（{0.5 * cone:.0f} m）不应被屏蔽"
    print("ok nfz mask")


def test_fixed_step_and_lock() -> None:
    cfg = EnvConfig(lock_gimbal=True)
    env = CoverageEnv(cfg, stage=0, seed=5)
    env.reset(seed=5)
    obs, r, term, trunc, info = env.step(np.array([cfg.n_dist - 1, (cfg.n_lat - 1) // 2, 0, (cfg.n_yaw - 1) // 2]))
    assert abs(info["time"] - env.upper_step / cfg.V) < 1e-9, info["time"]
    cfg2 = EnvConfig(fixed_step_time=3.0)
    env2 = CoverageEnv(cfg2, stage=0, seed=5)
    env2.reset(seed=5)
    env2.step(np.array([cfg2.n_dist - 1, (cfg2.n_lat - 1) // 2, 0, cfg2.n_yaw - 1]))
    assert abs(env2.t - 3.0) < 1e-9, env2.t
    print("ok fixed step / lock")


def test_scripted_baseline() -> None:
    cfg = EnvConfig(lock_gimbal=True)
    env = CoverageEnv(cfg, stage=0, seed=7)
    env.reset(seed=7)
    info, traj = run_scripted_episode(env, SweepPolicy(env, sweep_gimbal=False))
    print(f"baseline nadir: cov={info['coverage_fraction']:.3f} t={info['time']:.0f}s steps={info['steps']} "
          f"success={info['is_success']} T_max={env.T_max:.0f}")
    env = CoverageEnv(EnvConfig(), stage=0, seed=7)
    env.reset(seed=7)
    info, traj = run_scripted_episode(env, SweepPolicy(env, sweep_gimbal=True))
    print(f"baseline sweep: cov={info['coverage_fraction']:.3f} t={info['time']:.0f}s steps={info['steps']} "
          f"success={info['is_success']}")
    assert info["steps"] > 0


def test_random_rollout() -> None:
    env = CoverageEnv(EnvConfig(), stage=1, seed=9)
    obs, info = env.reset(seed=9)
    rng = np.random.default_rng(9)
    total = 0.0
    for _ in range(300):
        mask = env.action_masks()
        idx = np.flatnonzero(mask)
        a = int(rng.choice(idx))
        obs, r, term, trunc, info = env.step(a)
        total += r
        if term or trunc:
            break
    assert np.all(np.isfinite(obs))
    print(f"ok random rollout: steps={env.steps} cov={info['coverage_fraction']:.3f} reward={total:.1f}")


def test_endgame_enhancements() -> None:
    """r7 收官增强 A/B/C 的不依赖 torch 自检。"""
    # A：观测补残格
    env = CoverageEnv(flat_cfg(obs_residual=True), stage=0, seed=0)
    obs, _ = env.reset(seed=0)
    assert env.obs_dim == 768 + 3 * 32 * 32 + 14 + 3 * env.cfg.residual_reps, env.obs_dim
    assert obs.shape == (env.obs_dim,) and np.isfinite(obs).all()
    assert env._global_map().shape == (3, 32, 32)
    # B：凹势函数
    alpha = 0.5
    env_b = CoverageEnv(flat_cfg(minimal_reward=True, endgame_potential_alpha=alpha), stage=0, seed=0)
    env_b.reset(seed=0)
    a = int(np.flatnonzero(env_b.action_masks())[100])
    rho0 = env_b.cover_count / env_b.n_required
    t0 = env_b.t
    _o, r, term, trunc, _i = env_b.step(a)
    rho1 = env_b.cover_count / env_b.n_required
    psi = lambda x: alpha * (1.0 - math.sqrt(max(0.0, 1.0 - x)))
    expected = (rho1 + psi(rho1)) - (rho0 + psi(rho0)) - 0.5 * (env_b.t - t0) / env_b.T_max
    if term or trunc:
        expected += 1.0 if env_b.termination_reason == "success" else (
            -1.0 if env_b.termination_reason == "out_of_bounds" else 0.0)
    assert abs(r - expected) < 1e-9, (r, expected)
    # C：残局课程（仅最终阶段生效）
    env_c = CoverageEnv(flat_cfg(endgame_reset_prob=1.0), stage=4, seed=5)
    _o, info = env_c.reset(seed=5)
    assert info["endgame_reset"] and 0 < env_c.n_required - env_c.cover_count <= 5 * 12
    assert abs(env_c._prev_rho - env_c.cover_count / env_c.n_required) < 1e-12
    env_c0 = CoverageEnv(flat_cfg(endgame_reset_prob=1.0), stage=0, seed=5)
    _o, info0 = env_c0.reset(seed=5)
    assert not info0["endgame_reset"]
    print(f"ok endgame ABC: obs_dim={env.obs_dim} alpha_reward={r:.4f} residual_cells={env_c.n_required - env_c.cover_count}")


if __name__ == "__main__":
    test_polygon()
    test_obs_and_mask()
    test_step_and_footprint()
    test_mask_blocks_nfz()
    test_fixed_step_and_lock()
    test_scripted_baseline()
    test_random_rollout()
    test_endgame_enhancements()
    print("ALL OK")

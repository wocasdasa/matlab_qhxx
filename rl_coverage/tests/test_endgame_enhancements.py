"""r7 收官增强 A/B/C 语义测试：A 观测补残格、B 凹势函数、C 残局课程。

A obs_residual    全局图第 3 通道（残格可见化）+ 标量追加最近 K 个残格代表
B endgame_alpha   Φ(ρ) = ρ + α(1 − √(1−ρ))，α=0 退化为 r6 线性势
C endgame_reset   训练时按概率重置为"预覆盖 + 少量残簇"残局（仅最终阶段生效）
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from baselines import SweepPolicy, run_scripted_episode
from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.terrain import TerrainConfig

from evaluate import resolve_eval_config


def flat_cfg(**kw) -> EnvConfig:
    kw.setdefault("terrain", TerrainConfig(mode="flat"))
    return EnvConfig(**kw)


# ------------------------------------------------ r7 启动前修复(2026-12-17 审查)
def test_residual_range_default_covers_stage4() -> None:
    """残格量程默认 1500m:stage4 残格实测 max≈1388m,默认 500m 会让远端口袋全饱和。"""
    cfg = EnvConfig()
    assert cfg.residual_range_m >= 1500.0, cfg.residual_range_m


def test_residual_far_pockets_not_saturated() -> None:
    """stage4 残局:>500m 的残格代表位置维不再全部 clip 到 ±1(远端可分辨)。"""
    env = CoverageEnv(flat_cfg(obs_residual=True, endgame_reset_prob=1.0), stage=4, seed=1006)
    env.reset(seed=1006)
    assert env.endgame_reset
    feat = env._residual_features()
    pos_dims = [v for j in range(env.cfg.residual_reps) for v in feat[3 * j:3 * j + 2]]
    saturated = sum(1 for v in pos_dims if abs(v) >= 1.0 - 1e-9)
    # 500m 量程时该残局(max 分量 1405m)几乎全部饱和;1500m 量程下应无任何饱和
    assert saturated == 0, f"仍有 {saturated} 个位置维饱和: {pos_dims}"


def test_endgame_tmax_rescaled() -> None:
    """残局课程时限按残格比例回标(含 1.5 系数+300s 地板),时间压力信号不被稀释。"""
    env = CoverageEnv(flat_cfg(endgame_reset_prob=1.0), stage=4, seed=1005)
    env.reset(seed=1005)
    assert env.endgame_reset
    # 从同 seed 的完整区域回合拿原始 T_max 作对照
    env_full = CoverageEnv(flat_cfg(endgame_reset_prob=0.0), stage=4, seed=1005)
    env_full.reset(seed=1005)
    remaining = env.n_required - env.cover_count
    expected = max(1000.0, 2.0 * env_full.T_max * remaining / env.n_required)
    assert env.T_max == pytest.approx(expected, rel=1e-6), (env.T_max, expected)
    assert env.T_max < 0.2 * env_full.T_max  # 残局只有几十格,时限应远小于整局


def test_endgame_reset_flag_in_snapshot() -> None:
    """endgame_reset 纳入快照:跨回合 load_state 后标志与被恢复的状态一致。"""
    env = CoverageEnv(flat_cfg(endgame_reset_prob=1.0), stage=4, seed=1005)
    env.reset(seed=1005)  # 残局
    snap = env.save_state()
    env.cfg.endgame_reset_prob = 0.0
    env.reset(seed=1007)  # 整局
    assert not env.endgame_reset
    env.load_state(snap)
    assert env.endgame_reset is True
    assert env._info()["endgame_reset"] is True


def test_residual_norm_cells_validation() -> None:
    """residual_norm_cells<=0 必须报错(静默退化二值通道的漏洞)。"""
    with pytest.raises(ValueError):
        CoverageEnv(flat_cfg(obs_residual=True, residual_norm_cells=0.0), stage=0, seed=0)


def test_render_policy_gif_forwards_mesh_n() -> None:
    """render_policy_gif 必须转发 mesh_n 到 CoverageGifWriter(高清档可达)。"""
    import inspect
    from evaluate import render_policy_gif
    sig = inspect.signature(render_policy_gif)
    assert "mesh_n" in sig.parameters, "render_policy_gif 缺 mesh_n 参数"


# ---------------------------------------------------------------- A 观测补残格
def test_obs_residual_dimensions_and_channels() -> None:
    base = CoverageEnv(flat_cfg(), stage=0, seed=0)
    assert base.obs_dim == 768 + 2 * 32 * 32 + 14  # 2830，旧行为不变
    fb = CoverageEnv(flat_cfg(obs_feedback=True), stage=0, seed=0)
    assert fb.obs_dim == 768 + 2 * 32 * 32 + 16  # 2832

    K = 8
    env = CoverageEnv(flat_cfg(obs_residual=True), stage=0, seed=0)
    assert env.n_global_ch == 3
    assert env.obs_dim == 768 + 3 * 32 * 32 + 14 + 3 * K  # 3878
    obs, _info = env.reset(seed=0)
    assert obs.shape == (env.obs_dim,)
    assert np.isfinite(obs).all() and obs.min() >= -1.0 and obs.max() <= 1.0

    # 残格可见化通道：只剩 1 格时该块 = 1/4 = 0.25（覆盖率通道是 0.9375）
    rem = env.required & (env.covered == 0)
    ix, iy = np.nonzero(rem)
    keep = 0
    env.covered[ix[1:], iy[1:]] = 1
    env.cover_count = env.n_required - 1
    g = env._global_map()
    assert g.shape == (3, 32, 32)
    assert g[2].max() == pytest.approx(1.0 / env.cfg.residual_norm_cells)

    # 最近残格代表：坐标在机体坐标系下指向该残格，簇大小 1/16
    tx = (ix[keep] + 0.5) * env.d - env.pos[0]
    ty = (iy[keep] + 0.5) * env.d - env.pos[1]
    ch, sh = math.cos(env.heading), math.sin(env.heading)
    exp_f = float(np.clip((tx * ch + ty * sh) / env.cfg.residual_range_m, -1, 1))
    exp_s = float(np.clip((-tx * sh + ty * ch) / env.cfg.residual_range_m, -1, 1))
    feat = env._residual_features()
    assert feat[0] == pytest.approx(exp_f, abs=1e-6)
    assert feat[1] == pytest.approx(exp_s, abs=1e-6)
    assert feat[2] == pytest.approx(1.0 / 16.0)
    assert all(v == 0.0 for v in feat[3:])

    # 全部覆盖后残格特征全零
    env.covered[ix[keep], iy[keep]] = 1
    env.cover_count = env.n_required
    assert all(v == 0.0 for v in env._residual_features())


def test_obs_residual_works_with_extractor() -> None:
    from coverage_rl.features import CoverageExtractor

    env = CoverageEnv(flat_cfg(obs_residual=True, obs_feedback=True), stage=0, seed=0)
    extractor = CoverageExtractor(
        env.observation_space,
        local_shape=(3, env.cfg.n_local, env.cfg.n_local),
        global_shape=(env.n_global_ch, env.cfg.n_global, env.cfg.n_global),
        features_dim=384, cnn_width=24,
    )
    out = extractor(torch.zeros(2, env.obs_dim))
    assert out.shape == (2, 384)


# ---------------------------------------------------------------- B 凹势函数
def _psi(rho: float, alpha: float) -> float:
    return alpha * (1.0 - math.sqrt(max(0.0, 1.0 - min(1.0, rho))))


def test_endgame_alpha_matches_potential_difference() -> None:
    alpha, kappa = 0.5, 0.5
    env = CoverageEnv(flat_cfg(minimal_reward=True, endgame_potential_alpha=alpha),
                      stage=0, seed=0)
    env.reset(seed=0)
    policy = SweepPolicy(env, sweep_gimbal=True)
    for _ in range(20):
        rho0 = env.cover_count / max(env.n_required, 1)
        t0 = env.t
        _o, reward, term, trunc, _i = env.step(policy.act())
        rho1 = env.cover_count / max(env.n_required, 1)
        expected = ((rho1 + _psi(rho1, alpha)) - (rho0 + _psi(rho0, alpha))
                    - kappa * (env.t - t0) / env.T_max)
        if term or trunc:
            expected += 1.0 if env.termination_reason == "success" else (
                -1.0 if env.termination_reason == "out_of_bounds" else 0.0)
        assert reward == pytest.approx(expected, abs=1e-9)


def test_endgame_alpha_zero_matches_r6_exactly() -> None:
    """α=0 时奖励与 r6 逐位一致：Δρ − κΔt/T_max。"""
    env = CoverageEnv(flat_cfg(minimal_reward=True), stage=0, seed=1)
    env.reset(seed=1)
    policy = SweepPolicy(env, sweep_gimbal=True)
    for _ in range(10):
        rho0 = env.cover_count / max(env.n_required, 1)
        t0 = env.t
        _o, reward, term, trunc, _i = env.step(policy.act())
        rho1 = env.cover_count / max(env.n_required, 1)
        expected = (rho1 - rho0) - 0.5 * (env.t - t0) / env.T_max
        if term or trunc:
            expected += 1.0 if env.termination_reason == "success" else (
                -1.0 if env.termination_reason == "out_of_bounds" else 0.0)
        assert reward == pytest.approx(expected, abs=1e-9)


def test_endgame_alpha_success_total_includes_psi() -> None:
    alpha, kappa = 0.4, 0.5
    env = CoverageEnv(flat_cfg(minimal_reward=True, endgame_potential_alpha=alpha),
                      stage=0, seed=11)
    env.reset(seed=11)
    policy = SweepPolicy(env, sweep_gimbal=True)
    total, info = 0.0, {}
    for _ in range(20000):
        _o, r, term, trunc, info = env.step(policy.act())
        total += r
        if term or trunc:
            break
    assert info["is_success"]
    rho_t = info["coverage_fraction"]
    expected = rho_t + _psi(rho_t, alpha) - kappa * info["time"] / env.T_max + 1.0
    assert total == pytest.approx(expected, abs=1e-6)


# ---------------------------------------------------------------- C 残局课程
def test_endgame_reset_state_is_valid_and_reproducible() -> None:
    cfg = flat_cfg(endgame_reset_prob=1.0, endgame_max_clusters=5,
                   endgame_max_cluster_cells=12)
    env = CoverageEnv(cfg, stage=4, seed=5)
    _o, info = env.reset(seed=5)
    assert info["endgame_reset"] is True
    left = env.required & (env.covered == 0)
    n_left = int(left.sum())
    assert 1 <= n_left <= 5 * 12
    assert int((env.covered[env.required] == 1).sum()) == env.n_required - n_left
    assert env.cover_count == env.n_required - n_left
    assert env._prev_rho == pytest.approx(env.cover_count / env.n_required)
    assert env.t == 0.0 and env.steps == 0 and env.covered[~env.required].sum() == 0
    assert bool(env._in_bounds(env.pos[0], env.pos[1]))
    # 同 seed 逐位复现
    env2 = CoverageEnv(cfg, stage=4, seed=5)
    _o2, info2 = env2.reset(seed=5)
    assert info2["endgame_reset"] is True
    assert np.array_equal(env.covered, env2.covered)
    assert np.allclose(env.pos, env2.pos) and env.heading == env2.heading


def test_endgame_reset_only_on_final_stage_and_prob_gate() -> None:
    # 非最终阶段（门槛 0.8）不触发
    env0 = CoverageEnv(flat_cfg(endgame_reset_prob=1.0), stage=0, seed=5)
    _o, info0 = env0.reset(seed=5)
    assert info0["endgame_reset"] is False and env0.cover_count == 0
    # 概率 0 不触发
    env_off = CoverageEnv(flat_cfg(endgame_reset_prob=0.0), stage=4, seed=5)
    _o, info_off = env_off.reset(seed=5)
    assert info_off["endgame_reset"] is False and env_off.cover_count == 0


def test_endgame_reset_episode_can_finish_with_alpha_reward() -> None:
    alpha = 0.5
    cfg = flat_cfg(minimal_reward=True, endgame_reset_prob=1.0,
                   endgame_potential_alpha=alpha)
    env = CoverageEnv(cfg, stage=4, seed=5)
    env.reset(seed=5)
    assert env._prev_rho > 0.9
    rho0 = env.cover_count / env.n_required
    psi0 = _psi(rho0, alpha)
    policy = SweepPolicy(env, sweep_gimbal=True)
    total, info = 0.0, {}
    for _ in range(20000):
        _o, r, term, trunc, info = env.step(policy.act())
        total += r
        if term or trunc:
            break
    assert info["is_success"]
    # 总回报从初始 ρ0 起算：Δ(ρ+ψ) 到 1 + 终端 1 − 时间代价
    expected = (1.0 + _psi(1.0, alpha)) - (rho0 + psi0) - 0.5 * info["time"] / env.T_max + 1.0
    assert total == pytest.approx(expected, abs=1e-6)


def test_evaluate_disables_endgame_reset(tmp_path) -> None:
    cfg = flat_cfg(endgame_reset_prob=0.25, obs_residual=True, endgame_potential_alpha=0.5)
    cfg_dict = dict(vars(cfg))
    cfg_dict["terrain"] = dict(vars(cfg.terrain))
    (tmp_path / "config.json").write_text(json.dumps(cfg_dict, ensure_ascii=False),
                                          encoding="utf-8")

    class _Args:
        model = str(tmp_path / "model.zip")
        gimbal_grid = None

    resolved = resolve_eval_config(_Args())
    assert resolved.endgame_reset_prob == 0.0
    assert resolved.obs_residual is True
    assert resolved.endgame_potential_alpha == 0.5


def test_train_parse_args_endgame_flags() -> None:
    from train import parse_args

    args = parse_args(["--obs-residual", "--residual-reps", "6",
                       "--endgame-alpha", "0.4", "--endgame-reset-prob", "0.15"])
    assert args.obs_residual and args.residual_reps == 6
    assert args.endgame_alpha == 0.4 and args.endgame_reset_prob == 0.15
    defaults = parse_args([])
    assert defaults.obs_residual is False and defaults.endgame_alpha == 0.0
    assert defaults.endgame_reset_prob == 0.0
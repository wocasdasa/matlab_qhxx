"""GSD 有效覆盖与粗/细云台档位的行为测试。"""

from __future__ import annotations

import numpy as np
import pytest

from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.terrain import TerrainConfig


def flat_env(stage: int = 0, seed: int = 0, **kw) -> CoverageEnv:
    """几何恒等式（足迹尺寸、GSD 边界、格数）只在平地上严格成立，
    这些断言统一用 flat 地形，避免 DEM 起伏干扰。"""
    return CoverageEnv(EnvConfig(terrain=TerrainConfig(mode="flat"), **kw), stage=stage, seed=seed)


def test_coarse_grid_keeps_original_2268_actions() -> None:
    cfg = EnvConfig()
    env = CoverageEnv(cfg, stage=0, seed=0)

    assert cfg.n_pitch == 6
    assert cfg.n_yaw == 7
    assert np.allclose(np.diff(cfg.pitch_angles_deg()), 9.0)
    assert np.allclose(np.diff(cfg.yaw_angles_deg()), 30.0)
    assert env.action_space.n == 2268


def test_fine_grid_uses_5_and_15_degree_steps() -> None:
    """fine 档默认步长 5°/15°，由冗余度与可达性实验确定（见 env.py 注释）。"""
    cfg = EnvConfig(gimbal_grid="fine")
    env = CoverageEnv(cfg, stage=0, seed=0)

    assert cfg.n_pitch == 10
    assert cfg.n_yaw == 13
    assert np.allclose(np.diff(cfg.pitch_angles_deg()), 5.0)
    assert np.allclose(np.diff(cfg.yaw_angles_deg()), 15.0)
    assert env.action_space.n == 6 * 9 * 10 * 13 == 7020


def test_fine_grid_never_exceeds_non_multiple_limits() -> None:
    cfg = EnvConfig(gimbal_grid="fine", theta_max_deg=44.0, psi_max_deg=88.0)
    pitch = cfg.pitch_angles_deg()
    yaw = cfg.yaw_angles_deg()

    assert pitch[0] == 0.0 and pitch[-1] == 44.0
    assert yaw[0] == -88.0 and yaw[-1] == 88.0
    assert np.all(np.diff(pitch) > 0) and np.all(np.diff(pitch) <= 5.0)
    assert np.all(np.diff(yaw) > 0) and np.all(np.diff(yaw) <= 15.0)


def test_invalid_gsd_or_grid_configuration_fails_fast() -> None:
    with pytest.raises(ValueError, match="max_gsd_m"):
        CoverageEnv(EnvConfig(max_gsd_m=0.02), stage=0, seed=0)
    with pytest.raises(ValueError, match="gimbal_grid"):
        CoverageEnv(EnvConfig(gimbal_grid="invalid"), stage=0, seed=0)


def test_nadir_footprint_is_entirely_gsd_valid() -> None:
    env = flat_env(stage=0, seed=0)
    x = y = 360.0
    quad = env._footprint(x, y, 0.0, 0.0, 0.0)

    _, _, raw, valid = env.observation_masks(quad, x, y)

    assert raw.any()
    assert np.array_equal(valid, raw)


def test_oblique_footprint_rejects_only_cells_beyond_gsd_limit() -> None:
    env = flat_env(stage=4, seed=0)
    x = y = 500.0
    quad = env._footprint(x, y, 0.0, env.theta_max, 0.0)

    sx, sy, raw, valid = env.observation_masks(quad, x, y)
    cx = (np.arange(env.nx)[sx] + 0.5) * env.d
    cy = (np.arange(env.ny)[sy] + 0.5) * env.d
    CX, CY = np.meshgrid(cx, cy, indexing="ij")
    slant_sq = (CX - x) ** 2 + (CY - y) ** 2 + env.cfg.H**2
    limit_sq = env.cfg.H**2 * env.cfg.max_gsd_m / env.cfg.gsd_nadir_m

    assert (raw & valid).any()
    assert (raw & ~valid).any()
    assert np.array_equal(valid, raw & (slant_sq <= limit_sq + 1e-9))


def test_gsd_threshold_is_inclusive() -> None:
    slant_sq = 15.0**2 + 15.0**2 + 300.0**2
    max_gsd = 0.0264 * slant_sq / 300.0**2
    env = flat_env(stage=0, seed=0, max_gsd_m=max_gsd)
    quad = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 30.0], [0.0, 30.0]])

    _, _, raw, valid = env.observation_masks(quad, 0.0, 0.0)

    assert raw.sum() == 1
    assert valid.sum() == 1


def test_valid_nfz_and_outside_cells_count_but_never_cover() -> None:
    env = flat_env(stage=0, seed=0)
    env.in_region[:] = False
    env.nfz[:] = False
    env.required[:] = False
    env.in_region[5, 5] = True
    env.required[5, 5] = True
    env.in_region[6, 5] = True
    env.nfz[6, 5] = True
    env.n_required = 1
    quad = np.array([[151.0, 151.0], [239.0, 151.0], [239.0, 179.0], [151.0, 179.0]])

    new, repeat = env._apply_footprint(quad, 0.0, 0.0)
    env.cover_count += new
    info = env._info()

    assert (new, repeat, env.cover_count) == (1, 0, 1)
    assert info["outside_region_count"] == 1
    assert info["nfz_valid_count"] == 1
    assert info["outside_valid_rate"] == pytest.approx(2.0 / 3.0)
    assert info["new_per_image"] == pytest.approx(1.0)

    new, repeat = env._apply_footprint(quad, 0.0, 0.0)
    info = env._info()
    assert (new, repeat) == (0, 1)
    assert info["outside_region_count"] == 2
    assert info["nfz_valid_count"] == 2
    assert info["outside_valid_rate"] == pytest.approx(2.0 / 3.0)
    assert info["new_per_image"] == pytest.approx(0.5)


def test_outside_and_nfz_overlap_counts_once_in_outside_valid_rate() -> None:
    env = flat_env(stage=0, seed=0)
    env.in_region[:] = False
    env.required[:] = False
    env.nfz[:] = False
    env.nfz[5, 5] = True
    env.n_required = 0
    quad = np.array([[151.0, 151.0], [179.0, 151.0], [179.0, 179.0], [151.0, 179.0]])

    env._apply_footprint(quad, 0.0, 0.0)
    info = env._info()

    assert info["valid_cells"] == 1
    assert info["outside_region_count"] == 1
    assert info["nfz_valid_count"] == 1
    assert info["outside_valid_rate"] == 1.0


def test_success_requires_100_percent_and_reports_success_reason() -> None:
    partial = flat_env(stage=len(CoverageEnv.default_stages()) - 1, seed=1)
    partial.cover_count = 98
    partial.n_required = 100
    assert not partial._info()["is_success"]

    cfg = EnvConfig(terrain=TerrainConfig(mode="flat"))
    env = CoverageEnv(cfg, stage=0, seed=1)
    probe = CoverageEnv(cfg, stage=0, seed=1)
    for item in (env, probe):
        item.pos = np.array([item.nx * item.d / 2.0, item.ny * item.d / 2.0])
        item.heading = 0.0
        item.pitch = item.yaw = 0.0
    action = np.array([cfg.n_dist - 1, (cfg.n_lat - 1) // 2, 0, (cfg.n_yaw - 1) // 2])
    probe.step(action)
    quad = probe._footprint(probe.pos[0], probe.pos[1], probe.heading, probe.pitch, probe.yaw)
    sx, sy, _, valid = env.observation_masks(quad, probe.pos[0], probe.pos[1])
    env.required[:] = False
    env.required[sx, sy] = valid
    env.in_region = env.required.copy()
    env.nfz[:] = False
    env.n_required = int(env.required.sum())
    assert env.n_required > 0

    _, _, terminated, truncated, info = env.step(action)

    assert env.cover_count == env.n_required
    assert terminated and not truncated
    assert info["is_success"]
    assert info["termination_reason"] == "success"

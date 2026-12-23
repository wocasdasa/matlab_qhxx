"""r8-B 真实轨迹残局课程：快照保存、恢复、默认兼容与评估隔离。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.endgame import save_endgame_snapshot
from coverage_rl.terrain import TerrainConfig
from evaluate import resolve_eval_config


def flat_cfg(**kw) -> EnvConfig:
    kw.setdefault("terrain", TerrainConfig(mode="flat"))
    return EnvConfig(**kw)


def make_source_snapshot(tmp_path: Path, reset_seed: int = 1005) -> tuple[Path, CoverageEnv]:
    source = CoverageEnv(flat_cfg(), stage=4, seed=reset_seed)
    source.reset(seed=reset_seed)
    # 构造确定性的真实形状残局：主体已覆盖，保留若干单格和一条边界缝。
    required_idx = np.argwhere(source.required)
    leave = required_idx[:: max(1, len(required_idx) // 40)][:37]
    source.covered[source.required] = 1
    source.covered[leave[:, 0], leave[:, 1]] = 0
    source.cover_count = int(source.covered[source.required].sum())
    source.pos = np.array([source.nx * source.d * 0.4, source.ny * source.d * 0.5])
    source.heading = 0.37
    source.pitch = 0.21
    source.yaw = -0.43
    source.z_uav = source.z_at(*source.pos)
    path = tmp_path / "snapshot_ep0.npz"
    save_endgame_snapshot(source, path, reset_seed=reset_seed)
    return path, source


def test_real_snapshot_reset_restores_full_endgame(tmp_path) -> None:
    _path, source = make_source_snapshot(tmp_path)
    cfg = flat_cfg(
        endgame_reset_prob=1.0,
        endgame_snapshot_dir=str(tmp_path),
        endgame_snapshot_fraction=1.0,
        endgame_snapshot_time_limit_s=2500.0,
    )
    env = CoverageEnv(cfg, stage=4, seed=999)
    obs, info = env.reset(seed=999)

    assert info["endgame_reset"] is True
    assert np.array_equal(env.covered, source.covered)
    assert env.cover_count == source.cover_count
    assert np.allclose(env.pos, source.pos)
    assert env.heading == pytest.approx(source.heading)
    assert env.pitch == pytest.approx(source.pitch)
    assert env.yaw == pytest.approx(source.yaw)
    assert env.z_uav == pytest.approx(source.z_uav)
    assert env.t == 0.0 and env.steps == 0
    assert env._prev_rho == pytest.approx(env.cover_count / env.n_required)
    assert env._prev_t == 0.0
    assert env.turn_total == 0.0 and env.image_count == 0
    assert env.T_max == pytest.approx(cfg.endgame_snapshot_time_limit_s)
    assert 1714.6 < env.T_max < source.T_max
    assert obs.shape == (env.obs_dim,)
    assert np.isfinite(obs).all()


def test_real_snapshot_reset_is_reproducible_across_workers(tmp_path) -> None:
    make_source_snapshot(tmp_path)
    cfg = flat_cfg(
        endgame_reset_prob=1.0,
        endgame_snapshot_dir=str(tmp_path),
        endgame_snapshot_fraction=1.0,
    )
    env1 = CoverageEnv(cfg, stage=4, seed=1)
    env2 = CoverageEnv(cfg, stage=4, seed=2)
    _o1, _i1 = env1.reset(seed=777)
    _o2, _i2 = env2.reset(seed=777)
    assert np.array_equal(env1.covered, env2.covered)
    assert np.allclose(env1.pos, env2.pos)
    assert env1.heading == env2.heading


def test_snapshot_restore_preserves_independent_automatic_reset_streams(tmp_path) -> None:
    make_source_snapshot(tmp_path)
    cfg = flat_cfg(
        endgame_reset_prob=1.0,
        endgame_snapshot_dir=str(tmp_path),
        endgame_snapshot_fraction=1.0,
    )
    env1 = CoverageEnv(cfg, stage=4, seed=1)
    env2 = CoverageEnv(cfg, stage=4, seed=2)
    env1.reset(seed=111)
    env2.reset(seed=222)
    assert np.array_equal(env1.covered, env2.covered)
    assert env1.np_random_seed == 111
    assert env2.np_random_seed == 222

    cfg.endgame_reset_prob = 0.0
    env1.reset()
    env2.reset()
    reference1 = CoverageEnv(flat_cfg(), stage=4, seed=111)
    reference2 = CoverageEnv(flat_cfg(), stage=4, seed=222)
    reference1.reset(seed=111)
    reference2.reset(seed=222)
    reference1.reset()
    reference2.reset()

    assert np.array_equal(env1.poly, reference1.poly)
    assert np.array_equal(env2.poly, reference2.poly)
    assert not np.array_equal(env1.poly, env2.poly)


def test_snapshot_fraction_zero_keeps_legacy_random_endgame(tmp_path) -> None:
    make_source_snapshot(tmp_path)
    cfg = flat_cfg(
        endgame_reset_prob=1.0,
        endgame_snapshot_dir=str(tmp_path),
        endgame_snapshot_fraction=0.0,
        endgame_max_clusters=5,
        endgame_max_cluster_cells=12,
    )
    env = CoverageEnv(cfg, stage=4, seed=5)
    _obs, info = env.reset(seed=5)
    assert info["endgame_reset"] is True
    assert 1 <= env.n_required - env.cover_count <= 5 * 12


def test_snapshot_mode_falls_back_to_legacy_when_not_selected(tmp_path) -> None:
    make_source_snapshot(tmp_path)
    cfg = flat_cfg(
        endgame_reset_prob=1.0,
        endgame_snapshot_dir=str(tmp_path),
        endgame_snapshot_fraction=0.25,
        endgame_max_clusters=5,
        endgame_max_cluster_cells=12,
    )
    env = CoverageEnv(cfg, stage=4, seed=5)
    _obs, info = env.reset(seed=5)
    assert info["endgame_reset"] is True
    # 不论抽到哪一支都必须是有效残局；显式调用选择分支覆盖回退路径。
    env.cfg.endgame_snapshot_fraction = 0.0
    _obs, info = env.reset(seed=5)
    assert info["endgame_reset"] is True
    assert 1 <= env.n_required - env.cover_count <= 60


def test_snapshot_directory_errors_are_not_silent(tmp_path) -> None:
    cfg = flat_cfg(
        endgame_reset_prob=1.0,
        endgame_snapshot_dir=str(tmp_path / "missing"),
        endgame_snapshot_fraction=1.0,
    )
    with pytest.raises(FileNotFoundError, match="残局快照"):
        CoverageEnv(cfg, stage=4, seed=5)


def test_snapshot_region_mismatch_fails_loudly(tmp_path) -> None:
    path, _source = make_source_snapshot(tmp_path)
    data = dict(np.load(path, allow_pickle=False))
    data["required"] = np.zeros_like(data["required"])
    with open(path, "wb") as f:
        np.savez_compressed(f, **data)
    cfg = flat_cfg(
        endgame_reset_prob=1.0,
        endgame_snapshot_dir=str(tmp_path),
        endgame_snapshot_fraction=1.0,
    )
    with pytest.raises(ValueError, match="区域不一致"):
        CoverageEnv(cfg, stage=4, seed=5)


def test_snapshot_world_terrain_mismatch_fails_loudly(tmp_path) -> None:
    path, _source = make_source_snapshot(tmp_path)
    data = dict(np.load(path, allow_pickle=False))
    data["terrain_hash"] = np.str_("0" * 64)
    with open(path, "wb") as f:
        np.savez_compressed(f, **data)
    cfg = flat_cfg(
        endgame_reset_prob=1.0,
        endgame_snapshot_dir=str(tmp_path),
        endgame_snapshot_fraction=1.0,
    )
    with pytest.raises(ValueError, match="世界地形不一致"):
        CoverageEnv(cfg, stage=4, seed=5)


def test_snapshot_restore_does_not_break_probe_rollback(tmp_path) -> None:
    make_source_snapshot(tmp_path)
    cfg = flat_cfg(
        endgame_reset_prob=1.0,
        endgame_snapshot_dir=str(tmp_path),
        endgame_snapshot_fraction=1.0,
    )
    env = CoverageEnv(cfg, stage=4, seed=5)
    env.reset(seed=5)
    before = env.save_state()
    action = int(np.argmax(env.action_masks()))
    env.probe(action)
    assert env.t == before["t"]
    assert env.steps == before["steps"]
    assert np.array_equal(env.covered, before["covered"])
    assert np.allclose(env.pos, before["pos"])
    assert env.endgame_reset is True


def test_snapshot_only_activates_at_final_stage(tmp_path) -> None:
    make_source_snapshot(tmp_path)
    cfg = flat_cfg(
        endgame_reset_prob=1.0,
        endgame_snapshot_dir=str(tmp_path),
        endgame_snapshot_fraction=1.0,
    )
    env = CoverageEnv(cfg, stage=0, seed=5)
    _obs, info = env.reset(seed=5)
    assert info["endgame_reset"] is False
    assert env.cover_count == 0


def test_evaluate_disables_real_snapshot_loading(tmp_path) -> None:
    make_source_snapshot(tmp_path / "snapshots")
    cfg = flat_cfg(
        endgame_reset_prob=0.5,
        endgame_snapshot_dir=str(tmp_path / "does-not-exist"),
        endgame_snapshot_fraction=1.0,
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    config = dict(vars(cfg))
    config["terrain"] = dict(vars(cfg.terrain))
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    class Args:
        model = str(model_dir / "model.zip")
        gimbal_grid = None

    resolved = resolve_eval_config(Args())
    assert resolved.endgame_reset_prob == 0.0
    assert resolved.endgame_snapshot_dir == ""
    assert resolved.endgame_snapshot_fraction == 0.0
    env = CoverageEnv(resolved, stage=4, seed=5)
    _obs, info = env.reset(seed=5)
    assert info["endgame_reset"] is False


def test_train_parse_args_real_snapshot_flags() -> None:
    from train import parse_args

    args = parse_args([
        "--endgame-reset-prob", "0.5",
        "--endgame-snapshot-dir", "outputs/endgame_snapshots_r7",
        "--endgame-snapshot-fraction", "0.7",
        "--endgame-snapshot-time-limit", "2500",
    ])
    assert args.endgame_snapshot_dir == "outputs/endgame_snapshots_r7"
    assert args.endgame_snapshot_fraction == 0.7
    assert args.endgame_snapshot_time_limit == 2500.0
    defaults = parse_args([])
    assert defaults.endgame_snapshot_dir == ""
    assert defaults.endgame_snapshot_fraction == 0.0
    assert defaults.endgame_snapshot_time_limit == 2500.0

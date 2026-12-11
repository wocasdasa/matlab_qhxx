"""粗/细档评估协议、显式 reset 与课程广播测试。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

import evaluate
import train
from baselines import SweepPolicy, run_scripted_episode
from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.curriculum import CurriculumCallback


EXPECTED_YAW = [-90, -60, -30, 0, 30, 60, 90, 60, 30, 0, -30, -60]


class StraightStubModel:
    """尽量直飞、被屏蔽时取首个可行动作的确定性 stub。"""

    action_space = CoverageEnv(EnvConfig(), stage=0, seed=0).action_space

    def predict(self, obs, action_masks, deterministic=True):
        action = int(np.ravel_multi_index((5, 4, 0, 3), (6, 9, 6, 7)))
        if not action_masks[action]:
            action = int(np.flatnonzero(action_masks)[0])
        return action, None


def test_train_cli_exposes_grid_and_throughput_controls() -> None:
    args = train.parse_args([
        "--gimbal-grid", "fine", "--batch-size", "1024", "--vec-env", "subproc",
        "--timesteps", "5000000",
    ])

    assert args.gimbal_grid == "fine"
    assert args.batch_size == 1024
    assert args.vec_env == "subproc"
    assert args.timesteps == 5_000_000
    assert EnvConfig(gimbal_grid=args.gimbal_grid).n_pitch == 10


def test_evaluate_reads_model_grid_and_allows_explicit_override(tmp_path) -> None:
    model = tmp_path / "model_final.zip"
    (tmp_path / "config.json").write_text(json.dumps({"gimbal_grid": "fine"}), encoding="utf-8")

    cfg = evaluate.resolve_eval_config(evaluate.parse_args(["--model", str(model)]))
    assert cfg.gimbal_grid == "fine"
    assert cfg.coverage_target == 1.0
    # 旧配置没有细档步长字段：那时 fine 档固定 3°/5°，必须按旧值还原，否则旧模型动作空间对不上
    assert cfg.n_pitch == 16 and cfg.n_yaw == 37
    assert cfg.n_actions == 31968

    args = evaluate.parse_args(["--model", str(model), "--gimbal-grid", "coarse"])
    assert evaluate.resolve_eval_config(args).gimbal_grid == "coarse"


def test_evaluate_reads_new_fine_steps_from_config(tmp_path) -> None:
    """新训练会把细档步长写进 config.json，复评时按写入值还原（5°/15°=7020）。"""
    model = tmp_path / "model_final.zip"
    (tmp_path / "config.json").write_text(
        json.dumps({"gimbal_grid": "fine", "fine_pitch_step_deg": 5.0, "fine_yaw_step_deg": 15.0}),
        encoding="utf-8",
    )

    cfg = evaluate.resolve_eval_config(evaluate.parse_args(["--model", str(model)]))

    assert cfg.n_pitch == 10 and cfg.n_yaw == 13
    assert cfg.n_actions == 7020


def test_evaluate_checkpoint_reads_run_root_config(tmp_path) -> None:
    checkpoint_dir = tmp_path / "ckpt"
    checkpoint_dir.mkdir()
    model = checkpoint_dir / "rl_400000_steps.zip"
    (tmp_path / "config.json").write_text(
        json.dumps({"gimbal_grid": "fine", "max_gsd_m": 0.08}), encoding="utf-8"
    )

    cfg = evaluate.resolve_eval_config(evaluate.parse_args(["--model", str(model)]))

    assert cfg.gimbal_grid == "fine"
    assert cfg.max_gsd_m == 0.08


@pytest.mark.parametrize("grid", ["coarse", "fine"])
def test_scripted_sweep_uses_same_physical_angles_on_both_grids(grid: str) -> None:
    env = CoverageEnv(EnvConfig(gimbal_grid=grid), stage=0, seed=0)
    policy = SweepPolicy(env, sweep_gimbal=True)

    decoded = np.degrees(env.yaw_targets[policy.yaw_seq])

    assert np.allclose(decoded, EXPECTED_YAW)


def test_rl_and_baseline_share_region_and_callbacks_cover_initial_frame() -> None:
    cfg = EnvConfig()
    callbacks = []
    env1 = CoverageEnv(cfg, stage=0, seed=0)
    info1 = evaluate.run_rl_episode(
        env1, StraightStubModel(), reset_seed=1000, on_step=lambda env: callbacks.append(env.steps)
    )
    assert callbacks == list(range(info1["steps"] + 1))

    callbacks2 = []
    env2 = CoverageEnv(cfg, stage=0, seed=0)
    info2 = evaluate.run_rl_episode(
        env2, StraightStubModel(), reset_seed=1000, on_step=lambda env: callbacks2.append(env.steps)
    )
    assert callbacks2 == callbacks
    assert np.array_equal(env1.poly, env2.poly)
    assert np.array_equal(env1.nfz, env2.nfz)
    assert env1.traj == env2.traj
    for key in ("coverage_fraction", "time", "steps", "termination_reason"):
        assert info1[key] == info2[key]

    scripted_calls = []
    env3 = CoverageEnv(cfg, stage=0, seed=0)
    run_scripted_episode(
        env3, SweepPolicy(env3, sweep_gimbal=True), max_steps=2, reset_seed=1000,
        on_step=lambda env: scripted_calls.append(env.steps),
    )
    assert scripted_calls == [0, 1, 2]
    assert np.array_equal(env1.poly, env3.poly)
    assert np.array_equal(env1.nfz, env3.nfz)


def test_metric_row_exports_raw_gsd_counters() -> None:
    env = CoverageEnv(EnvConfig(), stage=0, seed=0)
    env.reset(seed=1000)
    _, _, _, _, info = env.step(0)

    row = evaluate._metric_row("rl", 0, env, info)

    assert row["image_count"] == 1
    assert row["geometry_cells"] == env.geometry_cells
    assert row["valid_cells"] == env.valid_cells
    assert row["gsd_rejected_cells"] == env.gsd_rejected_cells


def test_model_and_environment_action_space_mismatch_fails_fast() -> None:
    coarse = CoverageEnv(EnvConfig(gimbal_grid="coarse"), stage=0, seed=0)
    fine = CoverageEnv(EnvConfig(gimbal_grid="fine"), stage=0, seed=0)
    model = SimpleNamespace(action_space=coarse.action_space)

    with pytest.raises(ValueError, match="动作空间"):
        evaluate.validate_model_action_space(model, fine)


@pytest.mark.parametrize("vec_cls", [DummyVecEnv, SubprocVecEnv])
def test_curriculum_promotion_broadcasts_to_every_vec_env_rank(vec_cls) -> None:
    vec = vec_cls([train.make_env(0, rank, EnvConfig(), 0) for rank in range(2)])
    try:
        callback = CurriculumCallback(window=2, verbose=0)
        callback.model = SimpleNamespace(get_env=lambda: vec)
        callback.successes.extend([True, True])
        callback.rewards.extend([1.0, 1.0])

        callback._maybe_promote()

        assert vec.get_attr("stage") == [1, 1]
    finally:
        vec.close()


def test_episode_stage_is_frozen_until_next_reset() -> None:
    env = CoverageEnv(EnvConfig(), stage=0, seed=0)
    env.reset(seed=1000)

    env.set_stage(1)
    old_info = env._info()

    assert old_info["stage"] == 0
    assert old_info["region_cells"] == (24, 24)
    _, new_info = env.reset(seed=1000)
    assert new_info["stage"] == 1
    assert new_info["region_cells"] == (40, 40)


@pytest.mark.parametrize("vec_cls", [DummyVecEnv, SubprocVecEnv])
def test_old_stage_completions_cannot_promote_the_new_stage(vec_cls) -> None:
    vec = vec_cls([train.make_env(0, rank, EnvConfig(), 0) for rank in range(2)])
    try:
        callback = CurriculumCallback(eval_every=2, window=2, verbose=0)
        callback.model = SimpleNamespace(get_env=lambda: vec)
        callback.successes.extend([True, True])
        callback.rewards.extend([1.0, 1.0])
        callback._maybe_promote()
        assert vec.get_attr("stage") == [1, 1]

        old_infos = [
            dict(episode={"r": 1.0}, terminal_info={"stage": 0, "is_success": True})
            for _ in range(2)
        ]
        callback.locals = {"infos": old_infos}
        callback._on_step()

        assert vec.get_attr("stage") == [1, 1]
        assert len(callback.successes) == 0

        new_infos = [
            dict(episode={"r": 1.0}, terminal_info={"stage": 1, "is_success": True})
            for _ in range(2)
        ]
        callback.locals = {"infos": new_infos}
        callback._on_step()
        assert vec.get_attr("stage") == [2, 2]
    finally:
        vec.close()

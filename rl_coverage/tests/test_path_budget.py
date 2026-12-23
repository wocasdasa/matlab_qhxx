"""r9 短路径约束：航程记账、硬预算判负、probe 回滚与评估解耦测试。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from coverage_rl.env import CoverageEnv, EnvConfig
from coverage_rl.terrain import TerrainConfig
from evaluate import _metric_row, resolve_eval_config

EXPECTED_METRIC_KEYS = [
    "policy", "episode", "region_kind", "cells", "nfz", "region_hash",
    "success", "coverage", "reward_total", "time_s", "path_length_m",
    "steps", "termination_reason", "repeat_rate", "turn_total",
    "outside_valid_rate", "gsd_reject_rate", "new_per_image",
    "outside_region_count", "nfz_valid_count", "image_count",
    "geometry_cells", "valid_cells", "gsd_rejected_cells",
]


def _flat_cfg(**kw) -> EnvConfig:
    kw.setdefault("terrain", TerrainConfig(mode="flat"))
    return EnvConfig(**kw)


def _make_env(cfg: EnvConfig, seed: int = 42) -> CoverageEnv:
    env = CoverageEnv(cfg, stage=4, seed=seed)
    env.reset(seed=seed)
    return env


def _valid_action(env: CoverageEnv, slot: int = 0) -> int:
    valid = np.flatnonzero(env.action_masks())
    assert len(valid) > 0
    return int(valid[slot % len(valid)])


def test_default_budget_off_tracks_distance_and_is_success() -> None:
    cfg = EnvConfig()
    assert cfg.path_budget_m == 0.0
    assert cfg.path_budget_terminal_penalty == 1.0
    saved_defaults = EnvConfig.from_saved_config({})
    assert saved_defaults.path_budget_m == 0.0
    assert saved_defaults.path_budget_terminal_penalty == 1.0

    env = _make_env(_flat_cfg())
    for _ in range(20):
        env.step(_valid_action(env))
    info = env._info()
    assert abs(env.path_length - env.cfg.V * env.t) < 1e-6
    assert info["path_length_m"] == pytest.approx(env.path_length)
    assert info["is_success"] == (info["coverage_fraction"] >= env.episode_cov_target)


def test_default_budget_off_matches_reference_env() -> None:
    env_default = _make_env(_flat_cfg(), seed=7)
    env_explicit = _make_env(_flat_cfg(path_budget_m=0.0), seed=7)
    for step_i in range(30):
        action = _valid_action(env_default, slot=step_i)
        obs1, r1, term1, trunc1, info1 = env_default.step(action)
        obs2, r2, term2, trunc2, info2 = env_explicit.step(action)
        assert r1 == r2
        assert term1 == term2 and trunc1 == trunc2
        assert info1["is_success"] == info2["is_success"]
        assert info1["termination_reason"] == info2["termination_reason"]
        assert np.array_equal(obs1, obs2)
        if term1 or trunc1:
            break


def test_path_budget_triggers_hard_failure_not_truncation() -> None:
    penalty = 1.0
    budget_cfg = _flat_cfg(path_budget_m=3000.0, path_budget_terminal_penalty=penalty)
    free_cfg = _flat_cfg(path_budget_m=0.0)
    env_a = _make_env(budget_cfg, seed=11)
    env_b = _make_env(free_cfg, seed=11)

    done_a = False
    for step_i in range(500):
        action = _valid_action(env_a, slot=step_i % 7)
        _, r_a, term_a, trunc_a, info_a = env_a.step(action)
        _, r_b, term_b, trunc_b, info_b = env_b.step(action)
        if term_a or trunc_a:
            done_a = True
            assert term_a is True and trunc_a is False
            assert info_a["termination_reason"] == "path_budget"
            assert info_a["is_success"] is False
            assert info_a["path_length_m"] >= 3000.0
            assert term_b is False and trunc_b is False
            assert info_b["termination_reason"] == "running"
            assert r_b - r_a == pytest.approx(penalty, abs=1e-9)
            break
    assert done_a, "3000m 预算应在 500 步内触发"
    assert env_a.steps < 500


def test_path_budget_boundary_tie_goes_to_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    penalty = 1.5

    def prepare(env: CoverageEnv) -> int:
        env.cover_count = env.n_required - 1
        env._prev_rho = env.cover_count / max(env.n_required, 1)
        monkeypatch.setattr(env, "_apply_footprint", lambda quad, x, y: (1, 0))
        return _valid_action(env, slot=3)

    # 先在预算关闭的孪生上得到该动作的精确弧长与奖励
    twin = _make_env(_flat_cfg(path_budget_m=0.0, path_budget_terminal_penalty=penalty), seed=21)
    action = prepare(twin)
    _, r_twin, term_twin, _, info_twin = twin.step(action)
    arc = twin.path_length
    assert term_twin and info_twin["is_success"] is True
    assert twin.cover_count == twin.n_required

    # 恰好等于预算：>= 判负，即使覆盖率已到 100%
    env_tie = _make_env(_flat_cfg(path_budget_m=arc, path_budget_terminal_penalty=penalty), seed=21)
    prepare(env_tie)
    _, r_tie, term_tie, trunc_tie, info_tie = env_tie.step(action)
    assert term_tie is True and trunc_tie is False
    assert info_tie["termination_reason"] == "path_budget"
    assert info_tie["coverage_fraction"] == pytest.approx(1.0)
    assert info_tie["is_success"] is False
    assert r_twin - r_tie == pytest.approx(1.0 + penalty, abs=1e-9)

    # 严格大于预算 1 米：正常成功
    env_ok = _make_env(
        _flat_cfg(path_budget_m=arc + 1.0, path_budget_terminal_penalty=penalty), seed=21
    )
    prepare(env_ok)
    _, r_ok, term_ok, trunc_ok, info_ok = env_ok.step(action)
    assert term_ok is True and trunc_ok is False
    assert info_ok["termination_reason"] == "success"
    assert info_ok["is_success"] is True
    assert r_ok == pytest.approx(r_twin, abs=1e-9)


def test_path_budget_precedence_over_timeout_and_out(monkeypatch: pytest.MonkeyPatch) -> None:
    penalty = 2.0

    def run_one(path_budget_m: float):
        env = _make_env(
            _flat_cfg(path_budget_m=path_budget_m, path_budget_terminal_penalty=penalty), seed=5
        )
        action = _valid_action(env, slot=0)
        env.t = env.T_max - 0.01  # 本步后也会超过 T_max
        monkeypatch.setattr(env, "_in_bounds", lambda x, y: False)
        return env.step(action)

    _, r_free, term_free, trunc_free, info_free = run_one(0.0)
    assert term_free is False and trunc_free is True
    assert info_free["termination_reason"] in ("out_of_bounds", "timeout")

    _, r_b, term_b, trunc_b, info_b = run_one(1.0)
    assert term_b is True and trunc_b is False
    assert info_b["termination_reason"] == "path_budget"
    assert info_b["is_success"] is False
    assert r_free - r_b == pytest.approx(penalty, abs=1e-9)


def test_endgame_reset_exempt_from_path_budget() -> None:
    env = _make_env(_flat_cfg(path_budget_m=10.0), seed=9)
    env.endgame_reset = True
    for step_i in range(20):
        _, _, term, trunc, info = env.step(_valid_action(env, slot=step_i))
        assert info["termination_reason"] != "path_budget"
        if term or trunc:
            break
    assert env.path_length > 10.0


def test_legacy_reward_branch_also_penalizes_budget() -> None:
    penalty = 1.0
    env_free = _make_env(_flat_cfg(minimal_reward=False, path_budget_m=0.0), seed=13)
    env_budget = _make_env(
        _flat_cfg(
            minimal_reward=False, path_budget_m=3000.0,
            path_budget_terminal_penalty=penalty,
        ),
        seed=13,
    )
    done = False
    for step_i in range(500):
        action = _valid_action(env_budget, slot=(step_i * 2) % 5)
        _, r_free, term_f, trunc_f, info_f = env_free.step(action)
        _, r_b, term_b, trunc_b, info_b = env_budget.step(action)
        if term_b or trunc_b:
            done = True
            assert info_b["termination_reason"] == "path_budget"
            assert term_b is True and trunc_b is False
            assert info_f["termination_reason"] == "running"
            assert term_f is False and trunc_f is False
            assert r_free - r_b == pytest.approx(penalty, abs=1e-9)
            break
    assert done


def test_probe_rollback_restores_path_budget_state() -> None:
    budget = 2500.0
    env_a = _make_env(_flat_cfg(path_budget_m=budget, path_budget_terminal_penalty=1.0), seed=17)
    env_b = _make_env(_flat_cfg(path_budget_m=budget, path_budget_terminal_penalty=1.0), seed=17)

    for i in range(5):
        action = _valid_action(env_a, slot=i)
        env_a.step(action)
        env_b.step(action)

    snap = env_a.save_state()
    pos_before = env_a.pos.copy()
    for slot in range(8):
        env_a.probe(_valid_action(env_a, slot=slot))
    snap_after = env_a.save_state()
    for key, value in snap.items():
        got = snap_after[key]
        if isinstance(value, np.ndarray):
            assert np.array_equal(got, value), key
        else:
            assert got == value, key
    assert np.array_equal(env_a.pos, pos_before)

    while env_a.path_length < 0.85 * budget:
        action = _valid_action(env_a, slot=2)
        _, _, ta, _, _ = env_a.step(action)
        _, _, tb, _, _ = env_b.step(action)
        assert ta == tb
        if ta:
            pytest.skip("尚未接近预算就已自然终止，不适合本测试")

    snap2 = env_a.save_state()
    pos2 = env_a.pos.copy()
    for slot in range(12):
        env_a.probe(_valid_action(env_a, slot=slot))
    snap_after2 = env_a.save_state()
    for key, value in snap2.items():
        got = snap_after2[key]
        if isinstance(value, np.ndarray):
            assert np.array_equal(got, value), key
        else:
            assert got == value, key
    assert np.array_equal(env_a.pos, pos2)
    assert len(env_a.traj) == len(env_b.traj)

    for i in range(200):
        action = _valid_action(env_a, slot=(i * 3) % 11)
        _, ra, term_a, trunc_a, info_a = env_a.step(action)
        _, rb, term_b, trunc_b, info_b = env_b.step(action)
        assert ra == rb
        assert term_a == term_b and trunc_a == trunc_b
        assert env_a.path_length == env_b.path_length
        assert info_a["termination_reason"] == info_b["termination_reason"]
        if term_a or trunc_a:
            break


def test_kappa_scaling_matches_formula() -> None:
    env_low = _make_env(_flat_cfg(minimal_reward_kappa=0.5), seed=23)
    env_high = _make_env(_flat_cfg(minimal_reward_kappa=3.0), seed=23)
    sum_low = 0.0
    sum_high = 0.0
    sum_dt_over_tmax = 0.0
    for i in range(20):
        action = _valid_action(env_low, slot=i % 5)
        t0 = env_low.t
        _, rl, tl, _, _ = env_low.step(action)
        _, rh, th, _, _ = env_high.step(action)
        assert tl == th
        sum_low += rl
        sum_high += rh
        sum_dt_over_tmax += (env_low.t - t0) / env_low.T_max
        if tl:
            break
    assert sum_low > sum_high
    assert sum_low - sum_high == pytest.approx((3.0 - 0.5) * sum_dt_over_tmax, abs=1e-9)


def test_resolve_eval_config_disables_path_budget(tmp_path) -> None:
    raw = vars(_flat_cfg(gimbal_grid="fine"))
    raw["path_budget_m"] = 40000.0
    raw["path_budget_terminal_penalty"] = 2.0
    raw["terrain"] = dict(raw["terrain"]) if isinstance(raw["terrain"], dict) else vars(raw["terrain"])
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    args = SimpleNamespace(model=str(tmp_path / "model_final.zip"), gimbal_grid=None)
    resolved = resolve_eval_config(args)
    assert resolved.path_budget_m == 0.0
    assert resolved.gimbal_grid == "fine"


def test_metric_row_includes_path_length() -> None:
    env = _make_env(_flat_cfg(), seed=1)
    for _ in range(5):
        env.step(_valid_action(env))
    info = env._info()
    row = _metric_row("rl", 0, env, info)
    assert list(row.keys()) == EXPECTED_METRIC_KEYS
    assert row["path_length_m"] == round(info["path_length_m"], 1)


def test_negative_budget_config_rejected() -> None:
    with pytest.raises(ValueError):
        CoverageEnv(_flat_cfg(path_budget_m=-1.0), stage=4, seed=0)
    with pytest.raises(ValueError):
        CoverageEnv(_flat_cfg(path_budget_terminal_penalty=-0.1), stage=4, seed=0)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            CoverageEnv(_flat_cfg(path_budget_m=bad), stage=4, seed=0)
        with pytest.raises(ValueError):
            CoverageEnv(_flat_cfg(path_budget_terminal_penalty=bad), stage=4, seed=0)


def test_from_saved_config_strips_training_path_budget() -> None:
    # render_gif / decile_probe / residual_probe / origin_probe /
    # collect_endgame_snapshots / collect_demos / bc_pretrain 均经 from_saved_config
    # 重建环境且只清 endgame 字段；训练侧硬预算必须在这里统一剥离，避免旁路工具 40km 误判负
    saved = {
        "gimbal_grid": "fine",
        "minimal_reward_kappa": 3.0,
        "path_budget_m": 40000.0,
        "path_budget_terminal_penalty": 1.5,
        "endgame_reset_prob": 0.3,
    }
    cfg = EnvConfig.from_saved_config(saved)
    assert cfg.path_budget_m == 0.0
    # 非触发字段与奖励系数保持存档原值；原 dict 不被修改
    assert cfg.path_budget_terminal_penalty == pytest.approx(1.5)
    assert cfg.minimal_reward_kappa == pytest.approx(3.0)
    assert saved["path_budget_m"] == 40000.0


# ---------------------------------------------------------------- r9 train.py 接口测试


def test_build_env_config_defaults_and_overrides() -> None:
    import train as train_module

    default_cfg = train_module.build_env_config(train_module.parse_args([]))
    assert default_cfg.path_budget_m == 0.0
    assert default_cfg.path_budget_terminal_penalty == 1.0
    assert default_cfg.minimal_reward_kappa == 0.5

    args = train_module.parse_args([
        "--gimbal-grid", "fine", "--obs-feedback", "--obs-residual",
        "--endgame-alpha", "0.4",
        "--path-budget-m", "40000", "--path-budget-penalty", "1.5",
        "--minimal-reward-kappa", "3.0", "--learning-rate", "0.0001",
    ])
    assert args.learning_rate == pytest.approx(1e-4)
    cfg = train_module.build_env_config(args)
    assert cfg.path_budget_m == 40000.0
    assert cfg.path_budget_terminal_penalty == 1.5
    assert cfg.minimal_reward_kappa == 3.0
    assert cfg.gimbal_grid == "fine"
    assert cfg.obs_feedback is True and cfg.obs_residual is True
    assert cfg.endgame_potential_alpha == pytest.approx(0.4)


def test_apply_resume_learning_rate_updates_optimizer() -> None:
    import bc_pretrain
    from sb3_contrib import MaskablePPO
    import train as train_module

    cfg = _flat_cfg()
    env = CoverageEnv(cfg, stage=0, seed=0)
    policy_kwargs = bc_pretrain.build_policy_kwargs(cfg, 64, 8, 32)
    model = MaskablePPO(
        "MlpPolicy", env, learning_rate=3e-4, n_steps=16, batch_size=16,
        n_epochs=1, policy_kwargs=policy_kwargs, device="cpu",
    )
    train_module.apply_resume_learning_rate(model, 1e-4)
    assert model.lr_schedule(0.5) == pytest.approx(1e-4)
    assert float(model.lr_schedule(1.0)) == pytest.approx(1e-4)
    assert model.policy.optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)

    # None 表示不覆盖：保持当前 lr 不变
    train_module.apply_resume_learning_rate(model, None)
    assert model.policy.optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)


def test_diagnostics_callback_counts_budget_and_path() -> None:
    from unittest.mock import MagicMock
    import train as train_module

    def recorded_map(cb) -> dict:
        return {call.args[0]: call.args[1] for call in cb.logger.record.call_args_list}

    # 布局 A：Monitor/VecEnv 顶层扁平 info
    cb = train_module.DiagnosticsCallback()
    cb.model = SimpleNamespace(logger=MagicMock())
    cb.locals = {
        "dones": [True, True, False, True],
        "infos": [
            {"termination_reason": "path_budget", "is_success": False,
             "time": 2061.0, "path_length_m": 38800.0, "endgame_reset": False},
            {"termination_reason": "success", "is_success": True,
             "time": 1400.0, "path_length_m": 27160.0, "endgame_reset": False},
            {"termination_reason": "running", "is_success": False},
            {"termination_reason": "success", "is_success": True,
             "time": 900.0, "path_length_m": 17000.0, "endgame_reset": True},
        ],
    }
    assert cb._on_step() is True
    cb._on_rollout_end()
    rec = recorded_map(cb)
    assert rec["diag/path_budget_rate"] == pytest.approx(0.5)
    assert rec["diag/path_length_km_mean"] == pytest.approx((38.8 + 27.16) / 2.0)
    assert rec["diag/success_time_mean"] == pytest.approx(1400.0)
    assert rec["diag/timeout_rate"] == pytest.approx(0.0)
    # 清理后再跑一轮不应残留上一轮数据
    cb.logger.record.reset_mock()
    cb.locals = {"dones": [True], "infos": [
        {"termination_reason": "timeout", "is_success": False,
         "time": 27708.0, "endgame_reset": False}
    ]}
    cb._on_step()
    cb._on_rollout_end()
    rec2 = recorded_map(cb)
    assert rec2["diag/path_budget_rate"] == pytest.approx(0.0)
    assert rec2["diag/timeout_rate"] == pytest.approx(1.0)
    assert rec2["diag/path_length_km_mean"] == pytest.approx(0.0)

    # 布局 B：防御性 terminal_info 嵌套兜底（SB3 2.9.2 实际传布局 A，仅验证兼容分支）
    cb2 = train_module.DiagnosticsCallback()
    cb2.model = SimpleNamespace(logger=MagicMock())
    cb2.locals = {
        "dones": [True, True],
        "infos": [
            {"terminal_info": {"termination_reason": "path_budget", "is_success": False,
                               "time": 2000.0, "path_length_m": 40000.0, "endgame_reset": False}},
            {"terminal_info": {"termination_reason": "out_of_bounds", "is_success": False,
                               "time": 500.0, "path_length_m": 9700.0, "endgame_reset": False}},
        ],
    }
    cb2._on_step()
    cb2._on_rollout_end()
    rec_b = recorded_map(cb2)
    assert rec_b["diag/path_budget_rate"] == pytest.approx(0.5)
    assert rec_b["diag/oob_rate"] == pytest.approx(0.5)
    assert rec_b["diag/path_length_km_mean"] == pytest.approx((40.0 + 9.7) / 2.0)


"""单步贪心基准：状态快照、最优性与奖励分项测试。"""

from __future__ import annotations

import numpy as np
import pytest

import greedy
from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.terrain import TerrainConfig


def flat_env(stage: int = 0, seed: int = 0, **kwargs) -> CoverageEnv:
    cfg = EnvConfig(minimal_reward=False, terrain=TerrainConfig(mode="flat"), **kwargs)
    env = CoverageEnv(cfg, stage=stage, seed=seed)
    env.reset(seed=seed)
    return env


def test_probe_restores_state_exactly() -> None:
    """试算动作不能污染真实回合：位置、覆盖、计时、轨迹长度都必须原样恢复。"""
    env = flat_env()
    idx = np.flatnonzero(env.action_masks())
    before = env.save_state()

    for action in idx[:10]:
        env.probe(int(action))

    after = env.save_state()
    assert np.array_equal(before["covered"], after["covered"])
    assert np.allclose(before["pos"], after["pos"])
    assert before["heading"] == after["heading"]
    assert before["pitch"] == after["pitch"]
    assert before["yaw"] == after["yaw"]
    assert before["t"] == after["t"]
    assert before["steps"] == after["steps"]
    assert before["traj_len"] == after["traj_len"]
    assert len(env.traj) == before["traj_len"]


def test_greedy_takes_step_with_best_immediate_reward() -> None:
    """不做安全过滤时，贪心选中的动作必须等于全部合法动作里的即时奖励最大值。"""
    env = flat_env()
    idx = np.flatnonzero(env.action_masks())
    rewards = {int(a): env.probe(int(a))[0] for a in idx}
    best = max(rewards.values())

    policy = greedy.GreedyPolicy(env, avoid_out_of_bounds=False)
    chosen = policy.act()

    assert chosen in rewards
    assert rewards[chosen] >= best - 1e-12


def test_greedy_avoids_out_of_bounds_when_a_safe_move_exists() -> None:
    """有安全动作时，必须选不会出界的动作。"""
    env = flat_env()
    x0, x1, y0, y1 = env.bounds
    env.pos = np.array([x1 - 60.0, 0.5 * (y0 + y1)])
    env.heading = 0.0

    idx = np.flatnonzero(env.action_masks())
    reasons = {int(a): env.probe(int(a))[4] for a in idx}
    assert any(r != "out_of_bounds" for r in reasons.values())

    chosen = greedy.GreedyPolicy(env).act()
    assert reasons[chosen] != "out_of_bounds"


def test_greedy_keeps_turn_margin_from_bounds() -> None:
    """存在满足转弯余量的动作时，不允许贴到边界缓冲带里。"""
    env = flat_env()
    x0, x1, y0, y1 = env.bounds
    env.pos = np.array([x1 - 200.0, 0.5 * (y0 + y1)])
    env.heading = 0.0
    margin = env.cfg.R_min

    idx = np.flatnonzero(env.action_masks())
    probes = {int(a): env.probe(int(a)) for a in idx}
    safe = [
        a for a, p in probes.items()
        if p[4] != "out_of_bounds" and env.edge_clearance(p[5]) >= margin
    ]
    assert safe, "该位置应当存在满足转弯余量的动作"

    chosen = greedy.GreedyPolicy(env).act()

    assert probes[chosen][4] != "out_of_bounds"
    assert env.edge_clearance(probes[chosen][5]) >= margin


def test_lookahead_restores_state_after_acting() -> None:
    """前瞻试算会真的走一步，act() 返回后状态必须与调用前逐位一致。"""
    env = flat_env()
    policy = greedy.LookaheadGreedyPolicy(env, top_k=2, sub_candidates=32)

    before = env.save_state()
    policy.act()
    after = env.save_state()

    assert set(before) == set(after)
    for key in before:
        assert np.array_equal(np.asarray(before[key]), np.asarray(after[key])), key


def test_lookahead_is_reproducible() -> None:
    """同样区域、同样参数，前瞻选出的动作序列必须一致。"""
    actions = []
    for _ in range(2):
        env = flat_env()
        policy = greedy.LookaheadGreedyPolicy(env, top_k=2, sub_candidates=32)
        seq = []
        for _ in range(3):
            action = policy.act()
            seq.append(int(action))
            env.step(action)
        actions.append(seq)

    assert actions[0] == actions[1]
    assert len(actions[0]) == 3


def test_greedy_minimizes_violation_when_no_safe_move_exists() -> None:
    """全部候选都出界时，取越界量最小的一步，而不是直接冲出边界。"""
    env = flat_env()
    x0, x1, y0, y1 = env.bounds
    env.pos = np.array([x1 - 0.5, 0.5 * (y0 + y1)])
    env.heading = 0.0

    idx = np.flatnonzero(env.action_masks())
    probes = {int(a): env.probe(int(a)) for a in idx}
    if not all(p[4] == "out_of_bounds" for p in probes.values()):
        pytest.skip("该位置仍有安全动作，无法构造全出界状态")

    policy = greedy.GreedyPolicy(env)
    chosen = policy.act()
    violations = {a: env.bounds_violation(p[5]) for a, p in probes.items()}

    assert violations[chosen] == min(violations.values())
    assert policy.oob_forced == 1


def test_reward_parts_sum_to_total() -> None:
    """奖励分项（覆盖、时间、塑形、出界罚）之和必须等于总奖励，且与轨迹逐步奖励一致。"""
    env = flat_env()
    _, stats = greedy.run_greedy_episode(env, reset_seed=11, max_steps=6)

    parts = (
        stats["reward_coverage"] + stats["reward_time"]
        + stats["reward_shaping"] + stats["reward_terminal"]
    )
    assert abs(parts - stats["reward_total"]) < 1e-6
    assert stats["reward_shaping"] > 0.0

    traj_sum = sum(rec["reward"] for rec in env.traj)
    assert abs(traj_sum - stats["reward_total"]) < 1e-6
    assert abs(sum(rec["shaping"] for rec in env.traj) - stats["reward_shaping"]) < 1e-6


def test_greedy_is_reproducible_for_same_seed() -> None:
    """同种子、同区域必须得到同一条动作序列，基准才可复现。"""
    env1 = flat_env()
    env2 = flat_env()
    info1, stats1 = greedy.run_greedy_episode(env1, reset_seed=11, max_steps=8)
    info2, stats2 = greedy.run_greedy_episode(env2, reset_seed=11, max_steps=8)

    assert [rec["x"] for rec in env1.traj] == [rec["x"] for rec in env2.traj]
    assert stats1["reward_total"] == stats2["reward_total"]
    assert info1["steps"] == info2["steps"]

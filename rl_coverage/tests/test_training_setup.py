"""训练入口的奖励缩放：训练时奖励按回报标准差缩放，观测原样送入网络。"""

from __future__ import annotations

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import train
from coverage_rl import EnvConfig
from coverage_rl.terrain import TerrainConfig


def test_training_scales_rewards_but_not_observations() -> None:
    """奖励量级在 100 上下会让价值损失达到 1e3~1e4；缩放只作用于奖励，观测保持 [-1, 1] 原样。"""
    cfg = EnvConfig(minimal_reward=False, terrain=TerrainConfig(mode="flat"))
    venv = train.wrap_for_training(
        DummyVecEnv([train.make_env(0, 0, cfg, 0), train.make_env(0, 1, cfg, 0)]), gamma=0.99,
    )
    assert isinstance(venv, VecNormalize)
    assert venv.norm_obs is False
    assert venv.norm_reward is True

    obs = venv.reset()
    assert np.allclose(venv.normalize_obs(obs), obs)

    for _ in range(60):
        masks = venv.env_method("action_masks")
        actions = [int(np.flatnonzero(m)[0]) for m in masks]
        venv.step(actions)

    assert venv.ret_rms.var > 1.0, "跑完若干步后回报方差应当已经统计到覆盖奖励的量级"
    assert abs(float(venv.normalize_reward(np.array([50.0]))[0])) < 50.0

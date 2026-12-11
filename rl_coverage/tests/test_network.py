"""观测编码器的宽度：新主干可配置，旧模型保存的参数仍能按原结构重建。"""

from __future__ import annotations

import torch

from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.features import CoverageExtractor
from coverage_rl.terrain import TerrainConfig

LOCAL = (3, 16, 16)
GLOBAL = (2, 32, 32)


def _env() -> CoverageEnv:
    env = CoverageEnv(EnvConfig(terrain=TerrainConfig(mode="flat")), stage=0, seed=0)
    env.reset(seed=0)
    return env


def test_wider_backbone_outputs_configured_feature_dim() -> None:
    """加宽主干（卷积 24 通道、384 维特征）后，输出维度必须与 features_dim 一致。"""
    env = _env()
    extractor = CoverageExtractor(
        env.observation_space, local_shape=LOCAL, global_shape=GLOBAL,
        features_dim=384, cnn_width=24,
    )
    assert env.observation_space.shape[0] > 0
    assert LOCAL[0] == (3 if env.cfg.obs_terrain else 2)

    out = extractor(torch.zeros(2, env.observation_space.shape[0]))

    assert tuple(out.shape) == (2, 384)


def test_default_kwargs_rebuild_the_layout_old_models_were_saved_with() -> None:
    """旧模型 zip 里只存了 local_shape/global_shape：默认参数必须仍是旧结构，否则旧模型加载即失败。"""
    env = _env()
    extractor = CoverageExtractor(env.observation_space, local_shape=LOCAL, global_shape=GLOBAL)

    assert extractor.features_dim == 256
    assert extractor.head[0].in_features == 2 * 512 + 64

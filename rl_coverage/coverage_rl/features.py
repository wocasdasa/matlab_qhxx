"""观测编码器：局部覆盖图与全局降采样图各走一个小卷积网络，标量走全连接，三路拼接。"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


def _cnn(in_ch: int, width: int, pool: int = 4) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, width, 3, padding=1), nn.ReLU(),
        nn.Conv2d(width, 2 * width, 3, padding=1, stride=2), nn.ReLU(),
        nn.AdaptiveAvgPool2d(pool), nn.Flatten(),
    )


class CoverageExtractor(BaseFeaturesExtractor):
    """观测布局：[局部图 2×n_loc×n_loc | 全局图 2×n_glob×n_glob | 标量]（与 env._get_obs 一致）。"""

    def __init__(self, observation_space, local_shape: Tuple[int, int, int] = (2, 16, 16),
                 global_shape: Tuple[int, int, int] = (2, 16, 16), features_dim: int = 256):
        n_local = local_shape[0] * local_shape[1] * local_shape[2]
        n_global = global_shape[0] * global_shape[1] * global_shape[2]
        n_scalar = observation_space.shape[0] - n_local - n_global
        assert n_scalar > 0, "观测维度与 local_shape/global_shape 不匹配"
        super().__init__(observation_space, features_dim=features_dim)
        self.local_shape = local_shape
        self.global_shape = global_shape
        self.n_local = n_local
        self.n_global = n_global
        pool = 4  # 保留 4×4 空间布局，避免全局平均把"剩余未覆盖在哪"平均掉
        self.local_net = _cnn(local_shape[0], 16, pool)
        self.global_net = _cnn(global_shape[0], 16, pool)
        cnn_dim = 2 * 16 * pool * pool  # 每路卷积输出扁平维度 = 2*width×pool²
        self.scalar_net = nn.Sequential(nn.Linear(n_scalar, 64), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(2 * cnn_dim + 64, features_dim), nn.ReLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        loc = obs[:, : self.n_local].reshape(-1, *self.local_shape)
        glob = obs[:, self.n_local: self.n_local + self.n_global].reshape(-1, *self.global_shape)
        scal = obs[:, self.n_local + self.n_global:]
        return self.head(torch.cat([self.local_net(loc), self.global_net(glob), self.scalar_net(scal)], dim=1))

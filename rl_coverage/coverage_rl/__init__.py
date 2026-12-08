"""固定翼云台辅助区域覆盖的强化学习环境与工具。

- env.py：Gymnasium 环境（只依赖 numpy/gymnasium）
- features.py / curriculum.py：训练用（依赖 torch / sb3-contrib），从 train.py 按需导入
"""

from .env import CoverageEnv, EnvConfig, DEG, wrap_angle, points_in_polygon, convex_hull

__all__ = ["CoverageEnv", "EnvConfig", "DEG", "wrap_angle", "points_in_polygon", "convex_hull"]

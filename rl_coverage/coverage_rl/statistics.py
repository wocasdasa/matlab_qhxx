"""小样本区域对照的区间估计，不依赖 SciPy。"""

from __future__ import annotations

import numpy as np

Z_95 = 1.959963984540054


def success_wilson_ci(successes: int, total: int) -> tuple[float, float]:
    """二项成功率的 Wilson 95% 区间，在全成功/全失败时也有界。"""
    if total <= 0:
        raise ValueError("total 必须为正数")
    if not 0 <= successes <= total:
        raise ValueError("successes 必须位于 [0, total]")
    proportion = successes / total
    denominator = 1.0 + Z_95**2 / total
    center = (proportion + Z_95**2 / (2.0 * total)) / denominator
    radius = (
        Z_95
        * np.sqrt(proportion * (1.0 - proportion) / total + Z_95**2 / (4.0 * total**2))
        / denominator
    )
    return float(max(0.0, center - radius)), float(min(1.0, center + radius))


def paired_mean_bootstrap_ci(
    fine: np.ndarray, coarse: np.ndarray, n_boot: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """返回逐区域 fine−coarse 的均值差及 percentile bootstrap 95% 区间。"""
    fine_values = np.asarray(fine, dtype=np.float64)
    coarse_values = np.asarray(coarse, dtype=np.float64)
    if fine_values.ndim != 1 or coarse_values.ndim != 1:
        raise ValueError("配对输入必须是一维数组")
    if fine_values.shape != coarse_values.shape or fine_values.size == 0:
        raise ValueError("配对输入必须等长且非空")
    if not np.isfinite(fine_values).all() or not np.isfinite(coarse_values).all():
        raise ValueError("配对输入不能包含 NaN 或无穷值")
    if n_boot <= 0:
        raise ValueError("n_boot 必须为正整数")
    differences = fine_values - coarse_values
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, differences.size, size=(n_boot, differences.size))
    boot_means = differences[indices].mean(axis=1)
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return float(differences.mean()), float(low), float(high)

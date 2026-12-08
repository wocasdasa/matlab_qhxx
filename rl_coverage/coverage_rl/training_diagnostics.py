"""大离散动作空间的训练诊断，按 minibatch 计算以避免大额概率矩阵常驻。"""

from __future__ import annotations

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback


def summarize_probabilities(
    probabilities: np.ndarray, action_masks: np.ndarray
) -> dict[str, float]:
    """返回逐样本均值：掩码后熵、合法动作数、概率大于 1e-6 的有效动作数。"""
    probs = np.asarray(probabilities, dtype=np.float64)
    masks = np.asarray(action_masks, dtype=bool)
    probs = np.where(masks, probs, 0.0)
    safe = np.where(probs > 0.0, probs, 1.0)
    entropy = -np.sum(np.where(probs > 0.0, probs * np.log(safe), 0.0), axis=-1)
    return {
        "policy_entropy": float(entropy.mean()),
        "valid_action_count": float(masks.sum(axis=-1).mean()),
        "effective_action_count": float(((probs > 1e-6) & masks).sum(axis=-1).mean()),
    }


class PolicyDiagnosticsCallback(BaseCallback):
    """每个 rollout 分批记录策略熵与动作空间利用情况。"""

    def __init__(self, batch_size: int = 256, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        if batch_size <= 0:
            raise ValueError("batch_size 必须为正数")
        self.batch_size = batch_size

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        buffer = self.model.rollout_buffer
        observations = np.asarray(buffer.observations)
        if observations.ndim > 2:
            observations = observations.reshape((-1,) + observations.shape[2:])
        action_masks = np.asarray(buffer.action_masks)
        if action_masks.ndim > 2:
            action_masks = action_masks.reshape(-1, action_masks.shape[-1])

        weighted = {
            "policy_entropy": 0.0,
            "valid_action_count": 0.0,
            "effective_action_count": 0.0,
        }
        total = len(observations)
        for start in range(0, total, self.batch_size):
            stop = min(start + self.batch_size, total)
            obs = torch.as_tensor(observations[start:stop], device=self.model.device)
            masks = torch.as_tensor(action_masks[start:stop], device=self.model.device)
            with torch.no_grad():
                distribution = self.model.policy.get_distribution(
                    obs, action_masks=masks
                )
            probs = distribution.distribution.probs.detach().cpu().numpy()
            metrics = summarize_probabilities(probs, action_masks[start:stop])
            for key, value in metrics.items():
                weighted[key] += value * (stop - start)

        for key, value in weighted.items():
            self.logger.record(f"diagnostics/{key}", value / max(total, 1))

"""大离散动作空间的策略熵与有效动作数诊断测试。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch


def _diagnostics_api():
    from coverage_rl.training_diagnostics import PolicyDiagnosticsCallback, summarize_probabilities
    return PolicyDiagnosticsCallback, summarize_probabilities


def test_uniform_distribution_has_more_entropy_and_effective_actions_than_one_hot() -> None:
    _, summarize_probabilities = _diagnostics_api()
    masks = np.ones((1, 4), dtype=bool)
    uniform = summarize_probabilities(np.full((1, 4), 0.25), masks)
    one_hot = summarize_probabilities(np.array([[0.999999, 0.000001, 0.0, 0.0]]), masks)

    assert uniform["policy_entropy"] > one_hot["policy_entropy"]
    assert uniform["effective_action_count"] == 4
    assert one_hot["effective_action_count"] == 1
    assert uniform["valid_action_count"] == 4


def test_masked_actions_do_not_count_as_effective() -> None:
    _, summarize_probabilities = _diagnostics_api()
    probabilities = np.full((1, 4), 0.25)
    masks = np.array([[True, True, False, False]])

    metrics = summarize_probabilities(probabilities, masks)

    assert metrics["valid_action_count"] == 2
    assert metrics["effective_action_count"] == 2
    assert metrics["policy_entropy"] == np.log(2.0)


class FakePolicy:
    def __init__(self, probabilities: np.ndarray) -> None:
        self.probabilities = probabilities
        self.cursor = 0
        self.batch_sizes = []

    def get_distribution(self, observations, action_masks):
        count = observations.shape[0]
        self.batch_sizes.append(count)
        probs = self.probabilities[self.cursor:self.cursor + count]
        self.cursor += count
        distribution = SimpleNamespace(probs=torch.as_tensor(probs, dtype=torch.float32))
        return SimpleNamespace(distribution=distribution)


class FakeLogger:
    def __init__(self) -> None:
        self.values = {}

    def record(self, key: str, value: float) -> None:
        self.values[key] = value


def test_callback_processes_rollout_in_minibatches_and_records_metrics() -> None:
    PolicyDiagnosticsCallback, _ = _diagnostics_api()
    probabilities = np.full((4, 4), 0.25, dtype=np.float32)
    masks = np.ones((4, 4), dtype=bool)
    policy = FakePolicy(probabilities)
    model = SimpleNamespace(
        policy=policy,
        device=torch.device("cpu"),
        rollout_buffer=SimpleNamespace(
            observations=np.arange(4, dtype=np.float32)[:, None],
            action_masks=masks,
        ),
    )
    logger = FakeLogger()
    model.logger = logger
    callback = PolicyDiagnosticsCallback(batch_size=2)
    callback.model = model

    callback._on_rollout_end()

    assert policy.batch_sizes == [2, 2]
    assert logger.values["diagnostics/policy_entropy"] == np.log(4.0)
    assert logger.values["diagnostics/valid_action_count"] == 4
    assert logger.values["diagnostics/effective_action_count"] == 4

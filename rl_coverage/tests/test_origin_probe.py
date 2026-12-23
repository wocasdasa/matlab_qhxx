"""事件级残格起源：GSD/遮挡分解、配置回滚与有效未覆盖异常。"""

from __future__ import annotations

import numpy as np

from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.terrain import TerrainConfig
from tools.origin_probe import OriginTracker, classify_origin, split_event_masks


def test_split_event_masks_distinguishes_gsd_and_visibility() -> None:
    raw = np.array([True, True, True, False])
    valid_without_los = np.array([True, True, False, False])
    valid = np.array([True, False, False, False])

    gsd_ok, blocked, valid_raw = split_event_masks(raw, valid, valid_without_los)

    assert gsd_ok.tolist() == [True, True, False, False]
    assert blocked.tolist() == [False, True, False, False]
    assert valid_raw.tolist() == [True, False, False, False]


def test_origin_categories_are_mutually_exclusive() -> None:
    assert classify_origin(raw_entries=0, gsd_ok_entries=0, valid_entries=0) == "never_raw"
    assert classify_origin(raw_entries=3, gsd_ok_entries=0, valid_entries=0) == "gsd_reject"
    assert classify_origin(raw_entries=3, gsd_ok_entries=2, valid_entries=0) == "blocked_reject"
    assert classify_origin(raw_entries=3, gsd_ok_entries=2, valid_entries=1) == "covered_or_anomaly"


def test_tracker_restores_los_and_enforces_coverage_invariant() -> None:
    env = CoverageEnv(EnvConfig(terrain=TerrainConfig(mode="flat")), stage=4, seed=1000)
    env.reset(seed=1000)
    tracker = OriginTracker(target_coverage=0.90)
    original_los = env.cfg.los_samples
    cells = np.argwhere(env.required)
    env.pos = (cells.mean(axis=0) + 0.5) * env.d
    env.heading = 0.0
    env.z_uav = env.z_at(*env.pos)
    action = int(np.flatnonzero(env.action_masks())[0])
    env.step(action)

    tracker.on_step(env)

    assert env.cfg.los_samples == original_los
    assert tracker.valid_uncovered_anomalies == 0
    assert int(tracker.raw_entries.sum()) > 0
    assert np.all(tracker.valid_entries <= tracker.raw_entries)
    assert np.all(tracker.gsd_ok_entries <= tracker.raw_entries)

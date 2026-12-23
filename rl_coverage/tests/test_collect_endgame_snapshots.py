"""真实残局采集：只在首次达到目标覆盖率时保存，且不改变轨迹。"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.endgame import load_endgame_snapshot
from coverage_rl.terrain import TerrainConfig
from tools.collect_endgame_snapshots import SnapshotCollector, ensure_empty_snapshot_dir


ROOT = Path(__file__).resolve().parents[1]


def test_snapshot_collector_cli_runs_without_installed_package() -> None:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/collect_endgame_snapshots.py"), "--help"],
        cwd=ROOT, env=env, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--episodes" in result.stdout


def test_snapshot_collector_rejects_nonempty_pool(tmp_path) -> None:
    (tmp_path / "old_ep00_cov90.npz").write_bytes(b"old")
    with pytest.raises(FileExistsError, match="非空"):
        ensure_empty_snapshot_dir(tmp_path)


def test_snapshot_collector_saves_first_target_crossing_only(tmp_path) -> None:
    env = CoverageEnv(EnvConfig(terrain=TerrainConfig(mode="flat")), stage=4, seed=1000)
    env.reset(seed=1000)
    required = np.argwhere(env.required)
    residual = required[::11]
    env.covered[env.required] = 1
    env.covered[residual[:, 0], residual[:, 1]] = 0
    env.cover_count = int(env.covered[env.required].sum())
    assert env.cover_count / env.n_required >= 0.90

    collector = SnapshotCollector(
        tmp_path, episode=0, reset_seed=1000, target_coverage=0.90,
        source_model="outputs/r7_abc_30M/model_final.zip",
    )
    collector.on_step(env)

    paths = list(tmp_path.glob("*.npz"))
    assert len(paths) == 1
    snapshot = load_endgame_snapshot(paths[0])
    assert snapshot.reset_seed == 1000
    assert np.array_equal(snapshot.covered, env.covered)
    first_bytes = paths[0].read_bytes()

    env.covered[residual[0, 0], residual[0, 1]] = 1
    env.cover_count += 1
    collector.on_step(env)

    assert paths[0].read_bytes() == first_bytes
    assert collector.snapshot_path == paths[0]

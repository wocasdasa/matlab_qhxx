"""双组对照的统计区间与可复现性测试。"""

from __future__ import annotations

import csv
import json
import shutil
import sys

import numpy as np
import pytest
from PIL import Image

import compare_runs


def _statistics_api():
    from coverage_rl.statistics import paired_mean_bootstrap_ci, success_wilson_ci
    return paired_mean_bootstrap_ci, success_wilson_ci


def test_wilson_interval_stays_bounded_for_all_success_or_failure() -> None:
    _, success_wilson_ci = _statistics_api()

    low_success, high_success = success_wilson_ci(30, 30)
    low_failure, high_failure = success_wilson_ci(0, 30)

    assert 0.0 <= low_success < high_success <= 1.0
    assert low_success > 0.8
    assert 0.0 <= low_failure < high_failure <= 1.0
    assert high_failure < 0.2


def test_identical_paired_arrays_have_exact_zero_difference_and_interval() -> None:
    paired_mean_bootstrap_ci, _ = _statistics_api()
    values = np.linspace(0.0, 1.0, 30)

    mean, low, high = paired_mean_bootstrap_ci(values, values, n_boot=1000, seed=7)

    assert (mean, low, high) == (0.0, 0.0, 0.0)


def test_paired_bootstrap_is_reproducible_and_uses_fine_minus_coarse() -> None:
    paired_mean_bootstrap_ci, _ = _statistics_api()
    coarse = np.full(30, 0.4)
    fine = np.full(30, 0.7)

    first = paired_mean_bootstrap_ci(fine, coarse, n_boot=1000, seed=0)
    second = paired_mean_bootstrap_ci(fine, coarse, n_boot=1000, seed=0)

    assert first == second
    assert np.allclose(first, (0.3, 0.3, 0.3))


def test_comparison_pairs_only_identical_regions() -> None:
    from compare_runs import pair_policy_rows

    coarse = [dict(policy="rl", episode="0", region_hash="a", region_kind="rect", nfz="0")]
    fine = [dict(policy="rl", episode="0", region_hash="a", region_kind="rect", nfz="0")]
    pairs = pair_policy_rows(coarse, fine, "rl")
    assert pairs == [(coarse[0], fine[0])]

    fine[0]["region_hash"] = "different"
    with pytest.raises(ValueError, match="区域不一致"):
        pair_policy_rows(coarse, fine, "rl")


def test_comparison_pipeline_writes_json_and_chinese_report(tmp_path, monkeypatch) -> None:
    fieldnames = [
        "policy", "episode", "region_hash", "region_kind", "nfz", "success",
        "time_s", "steps", "coverage", "termination_reason", "repeat_rate",
        "outside_valid_rate", "gsd_reject_rate", "outside_region_count", "nfz_valid_count",
    ]
    for scope in ("common_stage", "stage4"):
        for arm_index, arm in enumerate(("coarse", "fine")):
            directory = tmp_path / scope / arm
            directory.mkdir(parents=True)
            with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for policy in compare_runs.POLICIES:
                    for episode in range(2):
                        writer.writerow(dict(
                            policy=policy, episode=episode, region_hash=f"region-{episode}",
                            region_kind="rect", nfz=0, success=int(episode >= arm_index),
                            time_s=100 + episode, steps=50 + episode, coverage=0.5 + 0.1 * arm_index,
                            termination_reason="success" if episode else "timeout",
                            repeat_rate=0.1, outside_valid_rate=0.2, gsd_reject_rate=0.3,
                            outside_region_count=2, nfz_valid_count=1,
                        ))
    for arm in ("coarse", "fine"):
        train_dir = tmp_path / arm
        train_dir.mkdir()
        (train_dir / "config.json").write_text(json.dumps(dict(
            actual_timesteps=5_013_504, final_stage=4, n_envs=32,
            batch_size=1024, vec_env="subproc",
        )), encoding="utf-8")
        (train_dir / "train.log").write_text(
            "| fps | 424 |\n| policy_entropy | 8.0 |\n"
            "| valid_action_count | 3.19e+04 |\n| effective_action_count | 100 |\n",
            encoding="utf-8",
        )
        for policy in compare_runs.POLICIES:
            for episode in range(10):
                image = Image.new("RGB", (8, 8), color="white")
                image.save(
                    tmp_path / "stage4" / arm / f"{policy}_ep{episode}.gif",
                    save_all=True,
                    append_images=[Image.new("RGB", (8, 8), color="black")],
                    optimize=False,
                )
                image.close()

    monkeypatch.setattr(sys, "argv", [
        "compare_runs.py", "--root", str(tmp_path),
        "--coarse-train", str(tmp_path / "coarse"),
        "--fine-train", str(tmp_path / "fine"),
    ])
    checkpoint = tmp_path / "checkpoints" / "coarse" / "400000"
    checkpoint.mkdir(parents=True)
    shutil.copyfile(tmp_path / "common_stage" / "coarse" / "metrics.csv", checkpoint / "metrics.csv")
    compare_runs.main()

    result = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert result["gifs"] == {"count": 60, "total_mb": pytest.approx(0.0, abs=0.01)}
    assert result["training"]["fine"]["fps"] == 424
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "5M 总环境步" in report
    assert "fine−coarse" in report
    curve = list(csv.DictReader((tmp_path / "learning_curve.csv").open(encoding="utf-8")))
    assert len(curve) == 1
    assert curve[0]["arm"] == "coarse"
    assert curve[0]["timesteps"] == "400000"
    assert curve[0]["success_rate"] == "1.0"

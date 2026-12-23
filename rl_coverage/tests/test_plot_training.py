"""plot_training.py 的训练曲线解析与出图测试（r9 新增航程/预算/超参曲线）。"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.figure
import pytest

import plot_training

SYNTHETIC_LOG = """\
[train] device=cpu envs=32 timesteps=65536
------------------------------------
| rollout/                 |          |
|    ep_len_mean           | 320      |
|    ep_rew_mean           | 12.5     |
| time/                    |          |
|    total_timesteps       | 32768    |
| diag/                    |          |
|    oob_rate              | 0.0      |
|    path_budget_rate      | 0.1      |
|    path_length_km_mean   | 30.0     |
|    success_time_mean     | 1500.0   |
|    timeout_rate          | 0.0      |
| rollout/                 |          |
|    success_rate          | 0.9      |
| train/                   |          |
|    approx_kl             | 0.01     |
|    clip_fraction         | 0.1      |
|    clip_range            | 0.2      |
|    entropy_loss          | -5.2     |
|    learning_rate         | 0.0001   |
|    value_loss            | 0.3      |
------------------------------------
| rollout/                 |          |
|    ep_len_mean           | 300      |
|    ep_rew_mean           | 15.0     |
| time/                    |          |
|    total_timesteps       | 65536    |
| diag/                    |          |
|    oob_rate              | 0.0      |
|    path_budget_rate      | 0.2      |
|    path_length_km_mean   | 27.5     |
|    success_time_mean     | 1400.0   |
|    timeout_rate          | 0.0      |
| rollout/                 |          |
|    success_rate          | 0.95     |
| train/                   |          |
|    approx_kl             | 0.02     |
|    clip_fraction         | 0.12     |
|    clip_range            | 0.2      |
|    entropy_loss          | -5.0     |
|    learning_rate         | 0.0001   |
|    value_loss            | 0.25     |
------------------------------------
"""


def test_parse_logs_includes_budget_path_and_hyperparameter_series(tmp_path: Path) -> None:
    log = tmp_path / "r9_demo_train.log"
    log.write_text(SYNTHETIC_LOG, encoding="utf-8")

    series, steps, _stages = plot_training.parse_logs([str(log)])

    assert steps == [32768.0, 65536.0]
    assert series["success_rate"] == [0.9, 0.95]
    assert series["ep_rew_mean"] == [12.5, 15.0]
    assert series["path_budget_rate"] == [0.1, 0.2]
    assert series["path_length_km_mean"] == [30.0, 27.5]
    assert series["learning_rate"] == [0.0001, 0.0001]
    assert series["clip_range"] == [0.2, 0.2]
    assert series["value_loss"] == [0.3, 0.25]
    assert series["success_time_mean"] == [1500.0, 1400.0]


def test_main_writes_all_curves_without_stale_hardcoded_titles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "r9_demo_train.log"
    log.write_text(SYNTHETIC_LOG, encoding="utf-8")
    out = tmp_path / "plots"

    seen_titles: list[str] = []
    real_savefig = matplotlib.figure.Figure.savefig

    def spy_savefig(self, *args, **kwargs):
        for ax in self.axes:
            seen_titles.append(ax.get_title())
        if self._suptitle is not None:
            seen_titles.append(self._suptitle.get_text())
        return real_savefig(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", spy_savefig)
    monkeypatch.setattr(
        sys, "argv", ["plot_training.py", str(log), "--out-dir", str(out)]
    )
    plot_training.main()

    expected_pngs = [
        "1_success_rate.png",
        "2_success_time.png",
        "3_oob_timeout.png",
        "4_ppo_diagnostics.png",
        "5_ep_reward_len.png",
        "6_path_length_budget.png",
        "7_lr_clip.png",
    ]
    for name in expected_pngs:
        p = out / name
        assert p.exists() and p.stat().st_size > 0, f"missing plot {name}"

    joined = "\n".join(seen_titles)
    assert "r5 fine" not in joined
    assert "9.6M" not in joined
    assert any("budget" in t.lower() or "预算" in t for t in seen_titles)
    assert any(("path" in t.lower() and "length" in t.lower()) or "航程" in t for t in seen_titles)
    assert any("learning rate" in t.lower() or "学习率" in t for t in seen_titles)

"""覆盖过程 GIF 的接口与评估不变量测试。"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

import evaluate
from baselines import SweepPolicy, run_scripted_episode
from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.plotting import plot_episode


class StraightStubModel:
    action_space = CoverageEnv(EnvConfig(), stage=0, seed=0).action_space

    def predict(self, obs, action_masks, deterministic=True):
        action = int(np.ravel_multi_index((5, 4, 0, 3), (6, 9, 6, 7)))
        if not action_masks[action]:
            action = int(np.flatnonzero(action_masks)[0])
        return action, None


def _animation_api():
    from coverage_rl.animation import CoverageGifWriter
    return CoverageGifWriter


@pytest.mark.parametrize("kind", ["rl", "sweep_nadir", "sweep_gimbal"])
def test_gif_contains_initial_sampled_and_terminal_frames(tmp_path, kind: str) -> None:
    CoverageGifWriter = _animation_api()
    env = CoverageEnv(EnvConfig(), stage=0, seed=0)
    path = tmp_path / f"{kind}.gif"
    with CoverageGifWriter(env, path, stride=2, fps=12) as writer:
        if kind == "rl":
            info = evaluate.run_rl_episode(
                env, StraightStubModel(), reset_seed=1000,
                on_step=lambda current: writer.capture(),
            )
        else:
            policy = SweepPolicy(env, sweep_gimbal=kind == "sweep_gimbal")
            info, _ = run_scripted_episode(
                env, policy, max_steps=20, reset_seed=1000,
                on_step=lambda current: writer.capture(),
            )

    with Image.open(path) as image:
        assert image.format == "GIF"
        assert image.n_frames >= 2
    assert writer.captured_steps[-1] == info["steps"]


def test_gif_max_frames_does_not_change_rollout_metrics(tmp_path) -> None:
    kwargs = dict(
        cfg=EnvConfig(), stage=0, reset_seed=1000, model=StraightStubModel(),
        kind="rl", fps=12,
    )
    first = evaluate.render_policy_gif(
        **kwargs, path=tmp_path / "many.gif", max_frames=100,
    )
    second = evaluate.render_policy_gif(
        **kwargs, path=tmp_path / "few.gif", max_frames=8,
    )

    for key in ("coverage_fraction", "time", "steps", "termination_reason"):
        assert first[0][key] == second[0][key]
    with Image.open(tmp_path / "few.gif") as image:
        assert 2 <= image.n_frames <= 9


def test_terrain_panel_draws_region_polygon_draped_on_ground(tmp_path) -> None:
    """3D 面板在 steps=0（无轨迹）时也画出贴地的覆盖区域边框。"""
    CoverageGifWriter = _animation_api()
    env = CoverageEnv(EnvConfig(), stage=0, seed=0)
    writer = CoverageGifWriter(env, tmp_path / "poly.gif", stride=1, fps=12)
    try:
        from coverage_rl.animation import TERRAIN_MESH_N
        assert writer._terrain["gz"].shape == (TERRAIN_MESH_N, TERRAIN_MESH_N)
        assert writer._terrain["gx"].shape == (TERRAIN_MESH_N, TERRAIN_MESH_N)
        writer.capture()
        closed = np.vstack([env.poly, env.poly[0]])
        ground = np.asarray(env.h_at(closed[:, 0], closed[:, 1]), dtype=float) + 1.0
        matches = [
            line for line in writer._ax3d.lines
            if len(line.get_data_3d()[0]) == len(closed)
            and np.allclose(line.get_data_3d()[0], closed[:, 0])
            and np.allclose(line.get_data_3d()[1], closed[:, 1])
            and np.allclose(line.get_data_3d()[2], ground)
        ]
        assert matches, "3D 面板缺少贴地的覆盖区域边框线"
    finally:
        writer.close()


def test_static_plot_matches_completed_scripted_rollout(tmp_path) -> None:
    env = CoverageEnv(EnvConfig(), stage=0, seed=0)
    info, traj = run_scripted_episode(
        env, SweepPolicy(env, sweep_gimbal=True), reset_seed=1000,
    )
    path = tmp_path / "episode.png"

    plot_episode(env, traj, str(path), title="sweep_gimbal ep0")

    assert info["steps"] == len(traj) - 1
    assert path.stat().st_size > 10_000
    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.width > image.height

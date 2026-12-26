"""--obs-cluster 簇感知残格观测测试（方案 3 段 I 观测增强）。

语义约定（obs_cluster=True 时必须同时开 obs_residual）：
- 残格集合 rem = required & (covered == 0)，在 rem 上做 **8-连通** 连通分量划分（纯标准库 BFS，无 scipy 依赖）；
- 每个连通簇代表占 3 维标量：(簇质心前向 / residual_range_m, 簇质心侧向 / residual_range_m,
  log1p(簇格数) / log1p(cluster_size_cap))，坐标裁剪到 [-1, 1]，大小维裁剪到 [0, 1]；
- 按 (质心到 UAV 距离平方升序, 质心世界 x 升序, 质心世界 y 升序) 确定性排序，取最近 K = residual_reps 个簇，
  不足 K 个补 0.0，无残格时全零；obs_dim 与动作空间与 obs_cluster=False 完全一致；
- obs_cluster=False（默认）保持旧散点代表行为逐位不变，config.json 经 from_saved_config / evaluate 重建后
  obs_cluster 原样恢复。
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.terrain import TerrainConfig

from evaluate import resolve_eval_config
from train import build_env_config, parse_args


def flat_cfg(**kw) -> EnvConfig:
    kw.setdefault("terrain", TerrainConfig(mode="flat"))
    return EnvConfig(**kw)


def cluster_cfg(K: int = 16, **kw) -> EnvConfig:
    kw.setdefault("gimbal_grid", "fine")
    kw.setdefault("obs_feedback", True)
    kw.setdefault("obs_residual", True)
    kw.setdefault("obs_cluster", True)
    kw.setdefault("residual_reps", K)
    return flat_cfg(**kw)


def _clear_to_required(env: CoverageEnv) -> None:
    """把覆盖矩阵清成只剩 required 未覆盖的干净底态（便于精确摆残格图案）。"""
    env.covered[:] = 0
    env.covered[env.required] = 1
    env.cover_count = int(env.n_required)
    env.pos = np.array([env.nx * env.d * 0.5, env.ny * env.d * 0.5], dtype=float)
    env.heading = 0.0


def _place_pattern_in_required(env: CoverageEnv, offsets: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """在 required 内部找离区域质心最近的原点，使 offsets 全部落在真实 required 格内并取消覆盖。"""
    rx, ry = np.nonzero(env.required)
    cx0, cy0 = float(rx.mean()), float(ry.mean())
    bases = [(x, y) for x in range(env.nx) for y in range(env.ny)]
    bases.sort(key=lambda b: ((b[0] - cx0) ** 2 + (b[1] - cy0) ** 2, b[0], b[1]))
    req = env.required
    for bx, by in bases:
        cells = [(bx + ox, by + oy) for ox, oy in offsets]
        if all(0 <= x < env.nx and 0 <= y < env.ny and req[x, y] for x, y in cells):
            env.covered[env.required] = 1  # 清掉上一轮图案残留，只保留本轮 offsets
            _set_uncovered_cells(env, cells)
            return cells
    raise AssertionError(f"无法在 required 内放下图案: {offsets[:5]}... 共 {len(offsets)} 格")


def _set_uncovered_cells(env: CoverageEnv, cells: list[tuple[int, int]]) -> None:
    assert all(env.required[ix, iy] for ix, iy in cells), "测试残格必须落在 required 内"
    for ix, iy in cells:
        env.covered[ix, iy] = 0
    env.cover_count = int(env.required.sum()) - sum(
        1 for ix, iy in cells if env.required[ix, iy]
    )


def _brute_force_clusters(env: CoverageEnv) -> list[tuple[float, float, int]]:
    """独立参考实现：用坐标元组 set 做 8-连通 BFS，返回 (世界质心x, 世界质心y, 格数)。"""
    rem = env.required & (env.covered == 0)
    ix, iy = np.nonzero(rem)
    pending = set(zip(ix.tolist(), iy.tolist()))
    result: list[tuple[float, float, int]] = []
    while pending:
        seed = pending.pop()
        stack = [seed]
        members = [seed]
        while stack:
            x, y = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (x + dx, y + dy)
                    if nb in pending:
                        pending.remove(nb)
                        stack.append(nb)
                        members.append(nb)
        cx = sum((m[0] + 0.5) * env.d for m in members) / len(members)
        cy = sum((m[1] + 0.5) * env.d for m in members) / len(members)
        result.append((cx, cy, len(members)))
    return result


def _expected_from_clusters(
    env: CoverageEnv, clusters: list[tuple[float, float, int]], K: int
) -> list[float]:
    out = [0.0] * (3 * K)
    ch, sh = math.cos(env.heading), math.sin(env.heading)
    rng_m = float(env.cfg.residual_range_m)
    denom = math.log1p(max(float(env.cfg.cluster_size_cap), 1.0))
    keyed = []
    for cx, cy, size in clusters:
        px, py = cx - env.pos[0], cy - env.pos[1]
        keyed.append((px * px + py * py, cx, cy, px, py, size))
    keyed.sort(key=lambda t: (t[0], t[1], t[2]))
    for j, (_d2, _cx, _cy, px, py, size) in enumerate(keyed[:K]):
        out[3 * j] = float(np.clip((px * ch + py * sh) / rng_m, -1.0, 1.0))
        out[3 * j + 1] = float(np.clip((-px * sh + py * ch) / rng_m, -1.0, 1.0))
        out[3 * j + 2] = float(np.clip(math.log1p(size) / denom, 0.0, 1.0))
    return out


# --------------------------------------------------------------- 默认关闭与维度兼容
def test_obs_cluster_defaults_off_and_dimensions_unchanged() -> None:
    assert EnvConfig().obs_cluster is False
    assert EnvConfig().cluster_size_cap == pytest.approx(200.0)

    env_scatter = CoverageEnv(
        flat_cfg(gimbal_grid="fine", obs_feedback=True, obs_residual=True, residual_reps=16),
        stage=4, seed=0,
    )
    env_cluster = CoverageEnv(cluster_cfg(K=16), stage=4, seed=0)
    assert env_scatter.obs_dim == 768 + 3 * 1024 + 16 + 48  # 3904
    assert env_cluster.obs_dim == env_scatter.obs_dim
    assert env_cluster.action_space.n == env_scatter.action_space.n == 7020
    assert env_cluster.n_global_ch == 3  # 簇模式仍保留全局残格第 3 通道

    K8 = CoverageEnv(cluster_cfg(K=8), stage=4, seed=0)
    assert K8.obs_dim == 768 + 3 * 1024 + 16 + 24  # 3880，固定 K 时 obs_dim 不变


def test_obs_cluster_off_bitwise_identical_to_legacy_scatter() -> None:
    kw = dict(gimbal_grid="fine", obs_feedback=True, obs_residual=True, residual_reps=8)
    e1 = CoverageEnv(flat_cfg(**kw), stage=4, seed=7)
    e2 = CoverageEnv(flat_cfg(**kw, obs_cluster=False), stage=4, seed=7)
    for _ in range(5):
        a1, _ = e1.reset(seed=7)
        a2, _ = e2.reset(seed=7)
        assert np.array_equal(a1, a2)
        act = int(np.flatnonzero(e1.action_masks())[0])
        o1, r1, t1, tr1, _ = e1.step(act)
        o2, r2, t2, tr2, _ = e2.step(act)
        assert np.array_equal(o1, o2) and r1 == r2 and t1 == t2 and tr1 == tr2
    assert len(e1._residual_features()) == 24


# --------------------------------------------------------------- 参数校验
def test_obs_cluster_requires_obs_residual() -> None:
    with pytest.raises(ValueError):
        CoverageEnv(flat_cfg(obs_cluster=True, obs_residual=False), stage=0, seed=0)


@pytest.mark.parametrize("bad_cap", [0.0, -1.0, float("nan"), float("inf")])
def test_obs_cluster_rejects_invalid_size_cap(bad_cap: float) -> None:
    with pytest.raises(ValueError):
        CoverageEnv(cluster_cfg(cluster_size_cap=bad_cap), stage=0, seed=0)


def test_obs_cluster_ignores_bad_cap_when_disabled() -> None:
    # obs_cluster=False 时 cluster_size_cap 不参与计算，不干扰任何旧配置
    env = CoverageEnv(
        flat_cfg(obs_residual=True, obs_cluster=False, cluster_size_cap=0.0), stage=0, seed=0
    )
    assert len(env._residual_features()) == 3 * env.cfg.residual_reps


# --------------------------------------------------------------- 核心簇语义
def test_obs_cluster_diagonal_cells_merge_in_8_connectivity() -> None:
    env = CoverageEnv(cluster_cfg(K=4, residual_range_m=2000.0), stage=0, seed=0)
    env.reset(seed=0)
    _clear_to_required(env)
    K = env.cfg.residual_reps

    # 以 (ix, iy) 为基点、只含对角相邻的两格图案，在 required 内自动落位
    offsets = [(0, 0), (1, 1)]
    pair = _place_pattern_in_required(env, offsets)
    cx, cy = pair[0]
    env.pos = np.array([(cx + 0.5) * env.d, (cy + 0.5) * env.d], dtype=float)
    feat_one = env._residual_features()
    assert feat_one[2] == pytest.approx(math.log1p(2) / math.log1p(200.0), abs=1e-6)
    assert feat_one[3] == 0.0  # 第 2 个簇槽位为零 -> 只有 1 个簇，没有对角拆分

    # 同一基点加远一点的对角单格 (10, 10)，共 2 个簇（相距 9 格 > 8 邻接），按质心距离由近到远排列
    pair_and_far = _place_pattern_in_required(env, [(0, 0), (1, 1), (10, 10)])
    cx, cy = pair_and_far[0]
    far_ix, far_iy = pair_and_far[2]
    env.pos = np.array([(cx + 0.5) * env.d, (cy + 0.5) * env.d], dtype=float)
    feat_two = env._residual_features()
    denom = math.log1p(200.0)
    px0 = ((cx + cx + 1) / 2.0 + 0.5) * env.d - env.pos[0]
    py0 = ((cy + cy + 1) / 2.0 + 0.5) * env.d - env.pos[1]
    px1 = (far_ix + 0.5) * env.d - env.pos[0]
    py1 = (far_iy + 0.5) * env.d - env.pos[1]
    ch, sh = math.cos(env.heading), math.sin(env.heading)
    assert feat_two[0] == pytest.approx((px0 * ch + py0 * sh) / 2000.0, abs=1e-6)
    assert feat_two[1] == pytest.approx((-px0 * sh + py0 * ch) / 2000.0, abs=1e-6)
    assert feat_two[2] == pytest.approx(math.log1p(2) / denom, abs=1e-6)
    assert feat_two[3] == pytest.approx((px1 * ch + py1 * sh) / 2000.0, abs=1e-6)
    assert feat_two[4] == pytest.approx((-px1 * sh + py1 * ch) / 2000.0, abs=1e-6)
    assert feat_two[5] == pytest.approx(math.log1p(1) / denom, abs=1e-6)
    assert all(v == 0.0 for v in feat_two[6:])
    assert len(feat_two) == 3 * K


def test_obs_cluster_large_cluster_log1p_scale_and_saturation() -> None:
    env = CoverageEnv(cluster_cfg(K=4, cluster_size_cap=200.0), stage=3, seed=0)
    env.reset(seed=0)
    _clear_to_required(env)
    offsets50 = [(dx, dy) for dx in range(10) for dy in range(5)]  # 50 格实心矩形
    cells = _place_pattern_in_required(env, offsets50)
    xs = [c[0] for c in cells]
    ys = [c[1] for c in cells]
    cx = (min(xs) + max(xs)) / 2.0 + 0.5
    cy = (min(ys) + max(ys)) / 2.0 + 0.5
    env.pos = np.array([cx * env.d, cy * env.d], dtype=float)
    f50 = env._residual_features()
    assert f50[2] == pytest.approx(math.log1p(50) / math.log1p(200.0), abs=1e-6)
    assert 0.6 < f50[2] < 1.0  # 未被 1/16 硬截断，也未饱和到 1

    big = [(dx, dy) for dx in range(25) for dy in range(20)]  # 500 格 > cap=200
    _place_pattern_in_required(env, big)
    f500 = env._residual_features()
    assert f500[2] == pytest.approx(1.0, abs=1e-6)


def test_obs_cluster_matches_brute_force_on_random_masks() -> None:
    rng = np.random.default_rng(123)
    env = CoverageEnv(cluster_cfg(K=6), stage=3, seed=11)
    env.reset(seed=11)
    for p in (0.02, 0.10, 0.35, 0.70):
        _clear_to_required(env)
        mask = rng.random((env.nx, env.ny)) < p
        env.covered[env.required & ~mask] = 1
        env.cover_count = int(env.covered[env.required].sum())
        env.pos = rng.uniform(500.0, env.nx * env.d - 500.0, size=2)
        env.heading = float(rng.uniform(-math.pi, math.pi))
        expected = _expected_from_clusters(env, _brute_force_clusters(env), env.cfg.residual_reps)
        got = env._residual_features()
        np.testing.assert_allclose(got, expected, atol=1e-6, rtol=0.0)


def test_obs_cluster_distance_sort_and_deterministic_tie_break() -> None:
    env = CoverageEnv(cluster_cfg(K=4), stage=3, seed=0)
    env.reset(seed=0)
    _clear_to_required(env)
    # 以中心为原点的 4 个孤立单格图案，在 required 内整体落位
    pattern = [(0, 3), (-12, 0), (12, 0), (0, -15)]
    placed = _place_pattern_in_required(env, pattern)
    near, left, right, far = placed
    assert all(env.required[x, y] for x, y in placed)
    # UAV 放在图案几何基准点（pattern 原点）：四簇质心距离满足 near < left == right < far
    anchor_x = near[0]
    anchor_y = near[1] - 3
    env.pos = np.array([(anchor_x + 0.5) * env.d, (anchor_y + 0.5) * env.d], dtype=float)

    f1 = env._residual_features()
    f2 = env._residual_features()
    assert f1 == f2  # 多次调用结果逐位一致（无集合迭代序随机性）

    # 等距时按质心世界坐标 (x, y) 升序破平：near(d=3d) -> left(x较小) -> right(x较大) -> far(15d)
    expected_order = [near, left, right, far]
    denom = math.log1p(200.0)
    for j, (ix, iy) in enumerate(expected_order):
        px = (ix + 0.5) * env.d - env.pos[0]
        py = (iy + 0.5) * env.d - env.pos[1]
        assert f1[3 * j] == pytest.approx(px / env.cfg.residual_range_m, abs=1e-6)
        assert f1[3 * j + 1] == pytest.approx(py / env.cfg.residual_range_m, abs=1e-6)
        assert f1[3 * j + 2] == pytest.approx(math.log1p(1) / denom, abs=1e-6)


def test_obs_cluster_heading_rotation_matches_scatter_convention() -> None:
    env = CoverageEnv(cluster_cfg(K=2), stage=0, seed=0)
    env.reset(seed=0)
    _clear_to_required(env)
    env.heading = math.radians(37.0)
    cell = (env.nx // 2 + 4, env.ny // 2 + 6)
    _set_uncovered_cells(env, [cell])
    px = (cell[0] + 0.5) * env.d - env.pos[0]
    py = (cell[1] + 0.5) * env.d - env.pos[1]
    ch, sh = math.cos(env.heading), math.sin(env.heading)
    feat = env._residual_features()
    assert feat[0] == pytest.approx((px * ch + py * sh) / env.cfg.residual_range_m, abs=1e-6)
    assert feat[1] == pytest.approx((-px * sh + py * ch) / env.cfg.residual_range_m, abs=1e-6)

    env.heading += math.pi / 2  # 机头转 90° 后前向/侧向随之旋转
    ch, sh = math.cos(env.heading), math.sin(env.heading)
    feat_r = env._residual_features()
    assert feat_r[0] == pytest.approx((px * ch + py * sh) / env.cfg.residual_range_m, abs=1e-6)
    assert feat_r[1] == pytest.approx((-px * sh + py * ch) / env.cfg.residual_range_m, abs=1e-6)


def test_obs_cluster_empty_padding_clipping_and_get_obs_contract() -> None:
    env = CoverageEnv(cluster_cfg(K=5), stage=3, seed=0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (env.obs_dim,) and obs.dtype == np.float32
    assert np.isfinite(obs).all() and obs.min() >= -1.0 and obs.max() <= 1.0

    _clear_to_required(env)  # 全部已覆盖 -> 无残格
    assert env._residual_features() == [0.0] * 15

    # 在 required 内取最靠左的一格，UAV 放到其右侧 > 2*量程 处 -> 前向相对位移 < -量程，裁剪到 -1
    rx, ry = np.nonzero(env.required)
    k = int(np.argmin(rx))
    ix, iy = int(rx[k]), int(ry[k])
    _set_uncovered_cells(env, [(ix, iy)])
    env.pos = np.array([(ix + 0.5) * env.d + 2.0 * env.cfg.residual_range_m + 50.0,
                        (iy + 0.5) * env.d], dtype=float)
    env.heading = 0.0
    feat = env._residual_features()
    assert feat[0] == -1.0  # 距 UAV > residual_range_m 且在后方 -> 裁剪到下界 -1
    assert all(v == 0.0 for v in feat[3:])
    full = env._get_obs()
    assert full.shape == (env.obs_dim,) and full.dtype == np.float32
    assert np.isfinite(full).all() and full.min() >= -1.0 and full.max() <= 1.0


def test_obs_cluster_stage_switch_and_save_load_state() -> None:
    env = CoverageEnv(cluster_cfg(K=8), stage=0, seed=3)
    env.reset(seed=3)
    env.set_stage(1)
    env.reset(seed=3)
    obs = env._get_obs()
    assert obs.shape == (env.obs_dim,)
    expected = _expected_from_clusters(env, _brute_force_clusters(env), env.cfg.residual_reps)
    np.testing.assert_allclose(env._residual_features(), expected, atol=1e-6)

    snap = env.save_state()
    env.step(int(np.flatnonzero(env.action_masks())[0]))
    env.load_state(snap)
    assert np.array_equal(env._get_obs(), obs)


# --------------------------------------------------------------- CLI 与保存配置链路
def test_obs_cluster_train_cli_and_build_env_config() -> None:
    args = parse_args([
        "--gimbal-grid", "fine", "--obs-feedback", "--obs-residual",
        "--residual-reps", "16", "--obs-cluster",
    ])
    assert args.obs_cluster is True
    cfg = build_env_config(args)
    assert cfg.obs_cluster is True and cfg.obs_residual is True and cfg.residual_reps == 16
    assert cfg.cluster_size_cap == pytest.approx(200.0)

    default_args = parse_args([])
    assert default_args.obs_cluster is False
    assert build_env_config(default_args).obs_cluster is False

    # 漏传 --obs-residual 时建环境立即报错，不静默产生不一致观测
    bad_cfg = build_env_config(parse_args(["--obs-cluster"]))
    with pytest.raises(ValueError):
        CoverageEnv(bad_cfg, stage=0, seed=0)


def test_obs_cluster_saved_config_and_eval_resolve_roundtrip(tmp_path) -> None:
    cfg = build_env_config(parse_args([
        "--gimbal-grid", "fine", "--obs-feedback", "--obs-residual",
        "--residual-reps", "16", "--obs-cluster",
    ]))
    saved = dict(vars(cfg))
    saved["terrain"] = asdict(cfg.terrain)
    text = json.dumps(saved, ensure_ascii=False)
    (tmp_path / "config.json").write_text(text, encoding="utf-8")

    restored = EnvConfig.from_saved_config(json.loads(text))
    assert restored.obs_cluster is True
    assert restored.cluster_size_cap == pytest.approx(200.0)
    assert restored.residual_reps == 16

    # 模拟没有 obs_cluster 字段的历史 config.json：默认 False，不误开新语义
    legacy_saved = dict(saved)
    legacy_saved.pop("obs_cluster")
    legacy_saved.pop("cluster_size_cap")
    assert EnvConfig.from_saved_config(legacy_saved).obs_cluster is False

    class _Args:
        model = str(tmp_path / "model_final.zip")
        gimbal_grid = None

    resolved = resolve_eval_config(_Args())
    assert resolved.obs_cluster is True
    assert resolved.residual_reps == 16
    assert resolved.endgame_reset_prob == 0.0

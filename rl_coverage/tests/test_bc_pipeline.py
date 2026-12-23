"""BC 蒸馏管线测试：示范采集 + 行为克隆预训练（r5 方案第 1、2 步）。

验收约束：BC 网络与 MaskablePPO policy_kwargs 逐位一致（bc_model.zip 必须能
被 MaskablePPO.load 加载）；示范用 SweepPolicy(area=region, sweep_gimbal=True)
采集，train/val 按种子划分防泄漏。
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from coverage_rl import CoverageEnv, EnvConfig


def _config_path(tmp_path: Path) -> Path:
    """自包含复现原 r4 环境关键字段，不依赖已归档的私人训练产物。"""
    path = tmp_path / "env_config.json"
    if not path.exists():
        cfg = EnvConfig(
            gimbal_grid="fine", fine_pitch_step_deg=5.0, fine_yaw_step_deg=15.0,
            obs_feedback=True, enforce_settle=True,
        )
        path.write_text(json.dumps(asdict(cfg)), encoding="utf-8")
    return path


def _collect_tiny(tmp_path: Path, train: int = 2, val: int = 1, stage: int = 0):
    import collect_demos

    collect_demos.main([
        "--config", str(_config_path(tmp_path)),
        "--stages", str(stage),
        "--train-per-stage", str(train),
        "--val-per-stage", str(val),
        "--seed-base", "30000",
        "--out-dir", str(tmp_path / "demos"),
        "--max-steps", "400",
    ])
    return tmp_path / "demos"


def test_collect_demos_smoke(tmp_path) -> None:
    demos = _collect_tiny(tmp_path)
    manifest = json.loads((demos / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["stages"] == [0]
    tr, va = manifest["stage_seeds"]["0"]["train"], manifest["stage_seeds"]["0"]["val"]
    assert len(tr) == 2 and len(va) == 1
    assert not (set(tr) & set(va)), "train/val 种子不得相交"

    for split, n_eps in (("train", 2), ("val", 1)):
        shard = np.load(demos / f"demos_stage0_{split}.npz")
        obs, act = shard["obs"], shard["actions"]
        mask, done, starts = shard["masks"], shard["done"], shard["episode_starts"]
        assert obs.dtype == np.float32 and obs.ndim == 2 and obs.shape[0] == act.shape[0]
        assert act.dtype == np.int64 and mask.dtype == np.bool_
        assert mask.shape[0] == obs.shape[0] and mask.shape[1] > 0
        assert done.dtype == np.bool_ and done.sum() == n_eps, "每示范恰好一个终止步"
        assert starts.sum() == n_eps and starts[0]
        legal = mask[np.arange(len(act)), act]
        assert legal.all(), "记录的动作必须全部通过当时的动作掩码"
        assert float(np.isfinite(obs).all())


def test_bc_pretrain_smoke(tmp_path) -> None:
    demos = _collect_tiny(tmp_path)
    import bc_pretrain

    out = tmp_path / "bc"
    bc_pretrain.main([
        "--demos-dir", str(demos),
        "--out-dir", str(out),
        "--epochs", "1",
        "--batch", "64",
        "--device", "cpu",
    ])
    zip_path = out / "bc_model.zip"
    assert zip_path.exists()
    metrics = json.loads((out / "bc_metrics.json").read_text(encoding="utf-8"))
    assert metrics["epochs"] >= 1 and 0.0 <= metrics["val_accuracy"][-1] <= 1.0

    # 导出兼容：MaskablePPO.load 必须能加载并输出合法动作
    from sb3_contrib import MaskablePPO

    cfg = EnvConfig.from_saved_config(
        json.loads(_config_path(tmp_path).read_text(encoding="utf-8"))
    )
    env = CoverageEnv(cfg, stage=0, seed=0)
    obs, _ = env.reset(seed=0)
    model = MaskablePPO.load(str(zip_path), device="cpu")
    action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
    assert env.action_masks()[int(action)]


def test_bc_learns_baseline_actions(tmp_path) -> None:
    """学习信号冒烟：stage1（长回合）几轮后 val 动作准确率应显著高于随机。"""
    demos = _collect_tiny(tmp_path, train=24, val=6, stage=1)
    import bc_pretrain

    out = tmp_path / "bc2"
    bc_pretrain.main([
        "--demos-dir", str(demos),
        "--out-dir", str(out),
        "--epochs", "8",
        "--batch", "64",
        "--device", "cpu",
    ])
    metrics = json.loads((out / "bc_metrics.json").read_text(encoding="utf-8"))
    # 四因子精确匹配在小样本上很难，学习信号看因子级：yaw 相位映射必须学会
    fac = metrics["val_factor_accuracy"]
    assert fac["yaw"][-1] >= 0.5, f"yaw 相位未学会: {fac}"
    assert fac["pitch"][-1] >= 0.3, f"pitch 未学会: {fac}"
    assert metrics["val_accuracy"][-1] >= 0.03, (
        f"精确匹配低于随机水平数个量级: {metrics['val_accuracy'][-1]:.4f}"
    )


def test_train_bc_init_copies_bc_weights(tmp_path) -> None:
    """train.py 的 BC 初始化：只搬策略权重，优化器/统计保持全新。"""
    import torch

    import train as train_module
    from sb3_contrib import MaskablePPO

    demos = _collect_tiny(tmp_path)
    import bc_pretrain

    bc_dir = tmp_path / "bc"
    bc_pretrain.main([
        "--demos-dir", str(demos), "--out-dir", str(bc_dir),
        "--epochs", "1", "--batch", "64", "--device", "cpu",
    ])
    bc_path = str(bc_dir / "bc_model.zip")

    cfg = EnvConfig.from_saved_config(
        json.loads(_config_path(tmp_path).read_text(encoding="utf-8"))
    )
    env = CoverageEnv(cfg, stage=0, seed=0)
    env.reset(seed=0)
    policy_kwargs = bc_pretrain.build_policy_kwargs(cfg, 384, 24, 256)
    model = MaskablePPO(
        "MlpPolicy", env, learning_rate=1e-4, n_steps=64, batch_size=64,
        n_epochs=1, seed=7, device="cpu", policy_kwargs=policy_kwargs,
    )
    params_before = next(model.policy.parameters()).clone()

    train_module.apply_bc_init(model, bc_path)

    bc = MaskablePPO.load(bc_path, device="cpu")
    for p_new, p_bc in zip(model.policy.parameters(), bc.policy.parameters()):
        assert torch.allclose(p_new, p_bc), "BC 初始化后策略权重应与 bc_model 一致"
    assert not torch.allclose(params_before, next(model.policy.parameters()))
    # 优化器是全新的：Adam 状态为空、lr 回到 PPO 的 1e-4
    assert len(model.policy.optimizer.state) == 0
    assert model.policy.optimizer.param_groups[0]["lr"] == 1e-4

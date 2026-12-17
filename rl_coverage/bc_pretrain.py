#!/usr/bin/env python3
"""行为克隆预训练（r5 BC 蒸馏第 2 步）：用 CPP 示范 masked CE 预训练策略头。

网络与 train.py 的 MaskablePPO policy_kwargs 逐位一致（CoverageExtractor +
相同维度），model.save() 出的 bc_model.zip 可直接被 MaskablePPO.load 加载，
作为 PPO 微调的初始化权重。损失 = 示范动作在掩码分布下的 NLL（即 masked
cross entropy）；逐 epoch 输出 val action accuracy。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.features import CoverageExtractor


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demos-dir", default="outputs/r5_demos")
    p.add_argument("--out-dir", default="outputs/r5_bc")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--features-dim", type=int, default=384)
    p.add_argument("--cnn-width", type=int, default=24)
    p.add_argument("--hidden-width", type=int, default=256)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def load_shards(demos_dir: Path, split: str) -> tuple[np.ndarray, ...]:
    manifest = json.loads((demos_dir / "manifest.json").read_text(encoding="utf-8"))
    obs, act, mask = [], [], []
    for stage in manifest["stages"]:
        shard = np.load(demos_dir / f"demos_stage{stage}_{split}.npz")
        obs.append(shard["obs"])
        act.append(shard["actions"])
        mask.append(shard["masks"])
    return np.concatenate(obs), np.concatenate(act), np.concatenate(mask)


def build_policy_kwargs(cfg: EnvConfig, features_dim: int, cnn_width: int,
                        hidden_width: int) -> dict:
    """与 train.py 逐位一致的 policy_kwargs（保证 bc_model.zip 可被 PPO 接管）。"""
    n_local_ch = 3 if cfg.obs_terrain else 2
    n_global_ch = 3 if cfg.obs_residual else 2
    return dict(
        features_extractor_class=CoverageExtractor,
        features_extractor_kwargs=dict(
            local_shape=(n_local_ch, cfg.n_local, cfg.n_local),
            global_shape=(n_global_ch, cfg.n_global, cfg.n_global),
            features_dim=features_dim,
            cnn_width=cnn_width,
        ),
        net_arch=dict(pi=[hidden_width], vf=[hidden_width]),
    )


def batched_accuracy(model, obs: np.ndarray, actions: np.ndarray,
                     masks: np.ndarray, factor_dims: tuple[int, ...],
                     batch: int = 4096) -> tuple[float, float, dict]:
    """确定性贪心预测的精确匹配准确率、示范动作平均 NLL 与逐因子准确率。"""
    correct = 0
    nll_sum = 0.0
    pred_all = []
    with torch.no_grad():
        for i in range(0, len(obs), batch):
            sl = slice(i, i + batch)
            o = torch.as_tensor(obs[sl], device=model.device)
            a = torch.as_tensor(actions[sl], device=model.device)
            m = torch.as_tensor(masks[sl], device=model.device)
            # predict() 内部会把 obs 转回 numpy（CUDA 张量会炸），直接走 policy
            dist = model.policy.get_distribution(o, action_masks=m)
            pred = dist.get_actions(deterministic=True).cpu().numpy()
            pred_all.append(np.asarray(pred))
            correct += int((pred == actions[sl]).sum())
            _values, log_prob, _ent = model.policy.evaluate_actions(
                o, a, action_masks=m)
            nll_sum += float((-log_prob).sum().item())
    pred = np.concatenate(pred_all)

    def factors(seq: np.ndarray) -> np.ndarray:
        out = []
        rem = seq.copy()
        for dim in factor_dims:
            out.append(rem % dim)
            rem = rem // dim
        return np.stack(out, axis=1)

    pf, tf = factors(pred), factors(actions)
    factor_acc = {
        name: float((pf[:, i] == tf[:, i]).mean())
        for i, name in enumerate(("dist", "lat", "pitch", "yaw"))
    }
    return correct / len(obs), nll_sum / len(obs), factor_acc


def main(argv=None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    demos_dir = Path(args.demos_dir)
    manifest = json.loads((demos_dir / "manifest.json").read_text(encoding="utf-8"))

    from sb3_contrib import MaskablePPO

    env_cfg = EnvConfig.from_saved_config(
        json.loads(Path(manifest["config_used"]).read_text(encoding="utf-8"))
    )
    env = CoverageEnv(env_cfg, stage=manifest["stages"][0], seed=0)
    env.reset(seed=0)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    policy_kwargs = build_policy_kwargs(
        env_cfg, args.features_dim, args.cnn_width, args.hidden_width
    )
    model = MaskablePPO(
        "MlpPolicy", env, learning_rate=args.lr, n_steps=64,
        batch_size=args.batch, n_epochs=1, seed=args.seed, device=device,
        policy_kwargs=policy_kwargs,
    )

    obs_tr, act_tr, mask_tr = load_shards(demos_dir, "train")
    obs_va, act_va, mask_va = load_shards(demos_dir, "val")
    rng = np.random.default_rng(args.seed)
    n = len(obs_tr)
    print(f"[bc] train {n} steps / val {len(obs_va)} steps, device={device}",
          flush=True)

    train_loss_hist, val_loss_hist, val_acc_hist = [], [], []
    factor_dims = (env_cfg.n_dist, env_cfg.n_lat, env_cfg.n_pitch, env_cfg.n_yaw)
    factor_hist: dict[str, list[float]] = {}
    for epoch in range(args.epochs):
        order = rng.permutation(n)
        losses = []
        for i in range(0, n, args.batch):
            idx = order[i:i + args.batch]
            o = torch.as_tensor(obs_tr[idx], device=model.device)
            a = torch.as_tensor(act_tr[idx], device=model.device)
            m = torch.as_tensor(mask_tr[idx], device=model.device)
            _values, log_prob, _entropy = model.policy.evaluate_actions(
                o, a, action_masks=m)
            loss = -log_prob.mean()
            model.policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 10.0)
            model.policy.optimizer.step()
            losses.append(loss.item())
        val_acc, val_nll, factor_acc = batched_accuracy(
            model, obs_va, act_va, mask_va, factor_dims)
        train_loss_hist.append(float(np.mean(losses)))
        val_loss_hist.append(val_nll)
        val_acc_hist.append(val_acc)
        for name, acc in factor_acc.items():
            factor_hist.setdefault(name, []).append(acc)
        print(f"[bc] epoch {epoch + 1}/{args.epochs} loss={train_loss_hist[-1]:.4f} "
              f"val_loss={val_nll:.4f} val_acc={val_acc:.3f} "
              + " ".join(f"{k}={v:.2f}" for k, v in factor_acc.items()), flush=True)

    model.save(out_dir / "bc_model.zip")
    metrics = dict(
        epochs=args.epochs, lr=args.lr, batch=args.batch,
        train_loss=train_loss_hist, val_loss=val_loss_hist,
        val_accuracy=val_acc_hist, val_factor_accuracy=factor_hist,
        train_steps=int(n), val_steps=int(len(obs_va)),
        policy_kwargs=dict(
            features_dim=args.features_dim, cnn_width=args.cnn_width,
            hidden_width=args.hidden_width,
        ),
        config_used=manifest["config_used"],
    )
    (out_dir / "bc_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[bc] saved -> {out_dir / 'bc_model.zip'}", flush=True)


if __name__ == "__main__":
    main()

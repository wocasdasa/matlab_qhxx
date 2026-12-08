#!/usr/bin/env python
"""训练入口（Ubuntu）。

示例：
    python train.py --timesteps 2000000 --n-envs 8 --out-dir outputs/main
    python train.py --no-gimbal --out-dir outputs/no_gimbal      # 基线：无云台的强化学习
    python train.py --fixed-step 3.0 --out-dir outputs/fixed_step  # 基线：固定步长
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coverage_rl import CoverageEnv, EnvConfig  # noqa: E402
from coverage_rl.curriculum import CurriculumCallback  # noqa: E402
from coverage_rl.features import CoverageExtractor  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=2_000_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=str, default="outputs/main")
    p.add_argument("--device", type=str, default="auto", help="auto / cpu / cuda")
    p.add_argument("--start-stage", type=int, default=0)
    p.add_argument("--no-gimbal", action="store_true", help="基线：云台锁定向下，步长取重叠上限")
    p.add_argument("--fixed-step", type=float, default=None, help="基线：固定步长时间 (s)")
    p.add_argument("--resume", type=str, default=None, help="从该模型继续训练")
    p.add_argument("--ent-coef", type=float, default=0.01)
    return p.parse_args()


def make_env(seed: int, rank: int, cfg: EnvConfig, stage: int):
    def _init():
        # CoverageEnv 自带 action_masks()，sb3-contrib 通过 env_method/get_wrapper_attr 直接取用
        return Monitor(CoverageEnv(cfg, stage=stage, seed=seed + rank))
    return _init


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = EnvConfig()
    if args.no_gimbal:
        cfg.lock_gimbal = True
    if args.fixed_step is not None:
        cfg.fixed_step_time = float(args.fixed_step)

    env = DummyVecEnv([make_env(args.seed, i, cfg, args.start_stage) for i in range(args.n_envs)])
    policy_kwargs = dict(
        features_extractor_class=CoverageExtractor,
        features_extractor_kwargs=dict(local_shape=(2, cfg.n_local, cfg.n_local),
                                       global_shape=(2, cfg.n_global, cfg.n_global)),
        net_arch=dict(pi=[128], vf=[128]),
    )
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device} envs={args.n_envs} timesteps={args.timesteps} "
          f"lock_gimbal={cfg.lock_gimbal} fixed_step_time={cfg.fixed_step_time}")

    # tensorboard 未安装时不写日志，避免训练中断
    tb_log = str(out_dir) if importlib.util.find_spec("tensorboard") is not None else None
    if args.resume:
        model = MaskablePPO.load(args.resume, env=env, device=device, seed=args.seed)
    else:
        model = MaskablePPO(
            "MlpPolicy", env, learning_rate=3e-4, n_steps=1024, batch_size=256, n_epochs=10,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=args.ent_coef, vf_coef=0.5,
            max_grad_norm=0.5, policy_kwargs=policy_kwargs, tensorboard_log=tb_log,
            seed=args.seed, device=device, verbose=1,
        )

    callbacks = [
        CurriculumCallback(eval_every=20, window=50, promote_threshold=0.8, verbose=1),
        CheckpointCallback(save_freq=50_000, save_path=str(out_dir / "ckpt"), name_prefix="rl"),
    ]
    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=False)

    model.save(out_dir / "model_final")
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in vars(cfg).items()}, f, ensure_ascii=False, indent=2)
    print(f"[train] saved {out_dir / 'model_final.zip'}")


if __name__ == "__main__":
    main()

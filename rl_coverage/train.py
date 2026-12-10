#!/usr/bin/env python
"""训练入口（Ubuntu）。

示例：
    python train.py --timesteps 5000000 --n-envs 8 --out-dir outputs/gsd10_coarse
    python train.py --gimbal-grid fine --vec-env subproc --out-dir outputs/gsd10_fine
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Callable, Sequence

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coverage_rl import CoverageEnv, EnvConfig  # noqa: E402
from coverage_rl.curriculum import CurriculumCallback  # noqa: E402
from coverage_rl.features import CoverageExtractor  # noqa: E402
from coverage_rl.training_diagnostics import PolicyDiagnosticsCallback  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=5_000_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=str, default="outputs/main")
    p.add_argument("--device", type=str, default="auto", help="auto / cpu / cuda")
    p.add_argument("--start-stage", type=int, default=0)
    p.add_argument("--gimbal-grid", choices=("coarse", "fine"), default="coarse")
    p.add_argument("--fine-pitch-step", type=float, default=3.0, help="fine 网格俯仰步长（度），默认 3=旧细档")
    p.add_argument("--fine-yaw-step", type=float, default=5.0, help="fine 网格方位步长（度），默认 5=旧细档")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--vec-env", choices=("dummy", "subproc"), default="dummy")
    p.add_argument("--no-gimbal", action="store_true", help="基线：云台锁定向下，步长取重叠上限")
    p.add_argument("--fixed-step", type=float, default=None, help="基线：固定步长时间 (s)")
    p.add_argument("--resume", type=str, default=None, help="从该模型继续训练")
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--ent-coef-end", type=float, default=0.001,
                   help="熵系数线性退火终点（从 --ent-coef 随训练进度线性降到该值）")
    p.add_argument("--w-time", type=float, default=0.0,
                   help="按秒计费权重：每步 -w_time×Δt_sim；>0 时替代 w_step")
    p.add_argument("--penalty-oob", type=float, default=None,
                   help="出界罚（默认沿用 EnvConfig 原值 -5）")
    p.add_argument("--enforce-settle", action="store_true",
                   help="屏蔽未等相机稳定（转动+恢复）的拍照动作")
    p.add_argument("--obs-feedback", action="store_true",
                   help="观测追加 last_new/last_rejected 两维标量")
    return p.parse_args(argv)


def make_env(seed: int, rank: int, cfg: EnvConfig, stage: int) -> Callable[[], Monitor]:
    def _init() -> Monitor:
        return Monitor(CoverageEnv(cfg, stage=stage, seed=seed + rank))

    return _init


class EntropyAnnealCallback(BaseCallback):
    """熵系数线性退火：SB3 的 ent_coef 不支持 callable，改为每个 rollout 前直接改模型属性。"""

    def __init__(self, start: float, end: float, total_timesteps: int, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.start = start
        self.end = end
        self.total = total_timesteps

    def _on_step(self) -> bool:
        progress = 1.0 - min(self.model.num_timesteps / max(self.total, 1), 1.0)
        self.model.ent_coef = self.end + (self.start - self.end) * progress
        return True


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = EnvConfig(gimbal_grid=args.gimbal_grid)
    cfg.fine_pitch_step_deg = float(args.fine_pitch_step)
    cfg.fine_yaw_step_deg = float(args.fine_yaw_step)
    if args.no_gimbal:
        cfg.lock_gimbal = True
    if args.fixed_step is not None:
        cfg.fixed_step_time = float(args.fixed_step)
    cfg.w_time = float(args.w_time)
    cfg.enforce_settle = bool(args.enforce_settle)
    cfg.obs_feedback = bool(args.obs_feedback)
    if args.penalty_oob is not None:
        cfg.penalty_oob = float(args.penalty_oob)

    vec_cls = SubprocVecEnv if args.vec_env == "subproc" else DummyVecEnv
    env = vec_cls([
        make_env(args.seed, rank, cfg, args.start_stage)
        for rank in range(args.n_envs)
    ])
    policy_kwargs = dict(
        features_extractor_class=CoverageExtractor,
        features_extractor_kwargs=dict(
            local_shape=(2, cfg.n_local, cfg.n_local),
            global_shape=(2, cfg.n_global, cfg.n_global),
        ),
        net_arch=dict(pi=[128], vf=[128]),
    )
    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(
        f"[train] device={device} envs={args.n_envs} timesteps={args.timesteps} "
        f"grid={cfg.gimbal_grid} actions={cfg.n_dist * cfg.n_lat * cfg.n_pitch * cfg.n_yaw} "
        f"batch_size={args.batch_size} vec_env={args.vec_env} "
        f"lock_gimbal={cfg.lock_gimbal} fixed_step_time={cfg.fixed_step_time} "
        f"ent_coef={args.ent_coef}->{args.ent_coef_end} "
        f"min_step={cfg.min_step_m}m recovery={cfg.camera_recovery_s}s "
        f"cov_target={cfg.cov_target_start}->{cfg.coverage_target} w_approach={cfg.w_approach} "
        f"w_time={cfg.w_time} oob={cfg.penalty_oob} settle={cfg.enforce_settle} "
        f"obs_fb={cfg.obs_feedback}",
        flush=True,
    )

    tb_log = str(out_dir) if importlib.util.find_spec("tensorboard") is not None else None
    if args.resume:
        model = MaskablePPO.load(args.resume, env=env, device=device, seed=args.seed)
        model.batch_size = args.batch_size
    else:
        model = MaskablePPO(
            "MlpPolicy", env, learning_rate=3e-4, n_steps=1024,
            batch_size=args.batch_size, n_epochs=10, gamma=0.99, gae_lambda=0.95,
            clip_range=0.2, ent_coef=args.ent_coef, vf_coef=0.5, max_grad_norm=0.5,
            policy_kwargs=policy_kwargs, tensorboard_log=tb_log,
            seed=args.seed, device=device, verbose=1,
        )

    callbacks = [
        CurriculumCallback(eval_every=20, window=50, promote_threshold=0.8, verbose=1),
        EntropyAnnealCallback(args.ent_coef, args.ent_coef_end, args.timesteps),
        CheckpointCallback(
            save_freq=max(400_000 // args.n_envs, 1),
            save_path=str(out_dir / "ckpt"), name_prefix="rl",
        ),
        PolicyDiagnosticsCallback(batch_size=min(args.batch_size, 256)),
    ]
    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=False)

    model.save(out_dir / "model_final")
    config = dict(vars(cfg))
    config.update(
        actual_timesteps=int(model.num_timesteps),
        n_envs=args.n_envs,
        batch_size=args.batch_size,
        vec_env=args.vec_env,
        final_stage=int(env.get_attr("stage")[0]),
    )
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    env.close()
    print(f"[train] saved {out_dir / 'model_final.zip'}", flush=True)


if __name__ == "__main__":
    main()

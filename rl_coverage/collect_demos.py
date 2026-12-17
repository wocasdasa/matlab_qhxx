#!/usr/bin/env python3
"""示范数据采集（r5 BC 蒸馏第 1 步）：用区域感知 CPP 基线在 DEM 上跑轨迹。

逐步记录 (obs, action, action_mask, done)，train/val 按种子划分防泄漏；
npz 分片 + manifest.json，种子全量入库保证可复现。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from baselines import SweepPolicy
from coverage_rl import CoverageEnv, EnvConfig
from evaluate import region_hash


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="outputs/r4_细档5x15_dem_新奖励_20M/config.json",
                   help="EnvConfig JSON（示范环境必须与后续 PPO 训练一致）")
    p.add_argument("--stages", default="0,1,2,3,4")
    p.add_argument("--train-per-stage", type=int, default=32)
    p.add_argument("--val-per-stage", type=int, default=8)
    p.add_argument("--seed-base", type=int, default=20000,
                   help="示范种子基数；与评估种子 1000+ep 错开防泄漏")
    p.add_argument("--out-dir", default="outputs/r5_demos")
    p.add_argument("--max-steps", type=int, default=20000)
    return p.parse_args(argv)


def collect_episode(env: CoverageEnv, policy: SweepPolicy, seed: int,
                    max_steps: int) -> dict:
    """跑一个 CPP 示范回合，逐步记录 obs/action/mask/done。"""
    obs, _info = env.reset(seed=seed)
    obs_list, act_list, mask_list, done_list, start_list = [], [], [], [], []
    for step in range(max_steps):
        mask = env.action_masks()
        action = int(policy.act())
        obs_list.append(np.asarray(obs, dtype=np.float32))
        act_list.append(np.int64(action))
        mask_list.append(np.asarray(mask, dtype=bool))
        start_list.append(step == 0)
        obs, _reward, terminated, truncated, _info = env.step(action)
        if terminated or truncated:
            done_list.append(True)
            break
        done_list.append(False)
    return dict(
        obs=np.stack(obs_list),
        actions=np.asarray(act_list, dtype=np.int64),
        masks=np.asarray(mask_list, dtype=bool),
        done=np.asarray(done_list, dtype=bool),
        episode_starts=np.asarray(start_list, dtype=bool),
    )


def collect_split(cfg: EnvConfig, stage: int, seeds: list[int],
                  max_steps: int) -> tuple[dict, list[str]]:
    hashes = []
    chunks = []
    for seed in seeds:
        env = CoverageEnv(cfg, stage=stage, seed=seed)
        env.reset(seed=seed)
        policy = SweepPolicy(env, sweep_gimbal=True)
        chunks.append(collect_episode(env, policy, seed, max_steps))
        hashes.append(region_hash(env))
    merged = {
        key: np.concatenate([c[key] for c in chunks], axis=0)
        for key in ("obs", "actions", "masks", "done", "episode_starts")
    }
    return merged, hashes


def main(argv=None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = EnvConfig.from_saved_config(
        json.loads(Path(args.config).read_text(encoding="utf-8"))
    )
    # 示范必须是完整回合：残局课程初态只在训练时启用
    cfg.endgame_reset_prob = 0.0
    stages = [int(s) for s in str(args.stages).split(",") if s != ""]

    manifest = dict(
        config_used=str(args.config),
        stages=stages,
        stage_seeds={},
        counts={},
        sweep_args=dict(area="region", sweep_gimbal=True),
        max_steps=int(args.max_steps),
    )
    for stage in stages:
        seeds_train = [args.seed_base + stage * 1000 + i
                       for i in range(args.train_per_stage)]
        seeds_val = [args.seed_base + 500_000 + stage * 1000 + i
                     for i in range(args.val_per_stage)]
        assert not (set(seeds_train) & set(seeds_val))
        data_train, hash_train = collect_split(cfg, stage, seeds_train, args.max_steps)
        data_val, hash_val = collect_split(cfg, stage, seeds_val, args.max_steps)
        np.savez_compressed(out_dir / f"demos_stage{stage}_train.npz", **data_train)
        np.savez_compressed(out_dir / f"demos_stage{stage}_val.npz", **data_val)
        manifest["stage_seeds"][str(stage)] = dict(train=seeds_train, val=seeds_val)
        manifest["counts"][str(stage)] = dict(
            train_steps=int(len(data_train["actions"])),
            val_steps=int(len(data_val["actions"])),
            train_episodes=len(seeds_train),
            val_episodes=len(seeds_val),
        )
        manifest.setdefault("region_hashes", {})[str(stage)] = dict(
            train=hash_train, val=hash_val
        )
        print(f"[collect] stage{stage}: train "
              f"{manifest['counts'][str(stage)]['train_steps']} steps, val "
              f"{manifest['counts'][str(stage)]['val_steps']} steps", flush=True)

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[collect] done -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

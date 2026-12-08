"""脚本基线在各课程阶段上的合理性检查。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import SweepPolicy, run_scripted_episode  # noqa: E402
from coverage_rl import CoverageEnv, EnvConfig  # noqa: E402

for stage in (0, 2, 4):
    for seed in (11, 12):
        env = CoverageEnv(EnvConfig(), stage=stage, seed=seed)
        env.reset(seed=seed)
        info, _ = run_scripted_episode(env, SweepPolicy(env, sweep_gimbal=True))
        print(f"stage{stage} seed{seed} {info['region_kind']:7s} {info['region_cells']} nfz={info['nfz']} "
              f"sweep: cov={info['coverage_fraction']:.3f} t={info['time']:.0f}s steps={info['steps']} "
              f"repeat={info['repeat_rate']:.2f} T_max={env.T_max:.0f}")
        cfg = EnvConfig(lock_gimbal=True)
        env = CoverageEnv(cfg, stage=stage, seed=seed)
        env.reset(seed=seed)
        info, _ = run_scripted_episode(env, SweepPolicy(env, sweep_gimbal=False))
        print(f"                       nadir: cov={info['coverage_fraction']:.3f} t={info['time']:.0f}s "
              f"steps={info['steps']} repeat={info['repeat_rate']:.2f}")

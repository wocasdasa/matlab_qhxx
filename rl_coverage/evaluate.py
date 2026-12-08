#!/usr/bin/env python
"""评估与推理入口（Windows / Ubuntu 均可，CPU 即可）。

示例：
    python evaluate.py --model outputs/main/model_final.zip --episodes 10 --out-dir outputs/eval
    python evaluate.py --model outputs/main/model_final.zip --episodes 10 --compare-baselines
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import SweepPolicy  # noqa: E402
from coverage_rl import CoverageEnv, EnvConfig  # noqa: E402
from coverage_rl.plotting import plot_episode  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--stage", type=int, default=None, help="课程阶段，默认最后一个")
    p.add_argument("--out-dir", type=str, default="outputs/eval")
    p.add_argument("--compare-baselines", action="store_true")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def run_rl_episode(env: CoverageEnv, model: MaskablePPO, deterministic: bool = True):
    obs, info = env.reset()
    for _ in range(50000):
        mask = env.action_masks()
        action, _ = model.predict(obs, action_masks=mask, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    return info


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = EnvConfig()
    model = MaskablePPO.load(args.model, device="cpu")

    policies = {"rl": None}
    if args.compare_baselines:
        policies["sweep_nadir"] = "nadir"
        policies["sweep_gimbal"] = "sweep"

    rows = []
    for name, kind in policies.items():
        for ep in range(args.episodes):
            ep_cfg = EnvConfig(**{k: v for k, v in vars(cfg).items()})
            env = CoverageEnv(ep_cfg, seed=args.seed + ep)
            if args.stage is not None:
                env.set_stage(args.stage)
            env.reset(seed=args.seed + ep)
            if kind == "nadir":
                ep_cfg.lock_gimbal = True
                info, traj = _run_scripted(env, SweepPolicy(env, sweep_gimbal=False))
            elif kind == "sweep":
                info, traj = _run_scripted(env, SweepPolicy(env, sweep_gimbal=True))
            else:
                info = run_rl_episode(env, model)
                traj = env.traj
            rows.append(dict(policy=name, episode=ep, region_kind=info["region_kind"],
                             cells=f"{info['region_cells'][0]}x{info['region_cells'][1]}", nfz=info["nfz"],
                             success=int(info["is_success"]), coverage=round(info["coverage_fraction"], 4),
                             time_s=round(info["time"], 1), steps=info["steps"],
                             repeat_rate=round(info["repeat_rate"], 4), turn_total=round(info["turn_total"], 2)))
            if not args.no_plot:
                plot_episode(env, traj, str(out_dir / f"{name}_ep{ep}.png"), title=f"{name} ep{ep} ({info['region_kind']})")
            print(f"[{name}] ep{ep} {info['region_kind']} {rows[-1]['cells']} success={info['is_success']} "
                  f"cov={info['coverage_fraction']:.3f} t={info['time']:.0f}s steps={info['steps']} repeat={info['repeat_rate']:.2f}")

    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for name in policies:
        sub = [r for r in rows if r["policy"] == name]
        succ = [r for r in sub if r["success"]]
        summary[name] = dict(
            success_rate=len(succ) / len(sub),
            mean_time_success=float(np.mean([r["time_s"] for r in succ])) if succ else None,
            mean_repeat=float(np.mean([r["repeat_rate"] for r in sub])),
            mean_turn=float(np.mean([r["turn_total"] for r in sub])),
        )
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _run_scripted(env, policy):
    from baselines import run_scripted_episode
    return run_scripted_episode(env, policy)


if __name__ == "__main__":
    main()

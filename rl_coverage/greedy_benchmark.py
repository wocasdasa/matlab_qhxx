#!/usr/bin/env python
"""单步贪心基准 + 两个往返扫描基线，同区域同种子对照。

不训练任何网络，只做动作搜索与复盘。

    # 先小区域验证跑通（stage0）
    python greedy_benchmark.py --stage 0 --seeds 11

    # 最终阶段，跑两个种子
    python greedy_benchmark.py --stage 4 --seeds 11 12

输出（默认 outputs/greedy_benchmark）：
    metrics.csv      每个 (策略, stage, seed) 一行
    summary.md       按策略聚合的平均值与相对贪心的差值
    regions.csv      区域哈希，用于确认三策略跑的是同一片区域
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import greedy  # noqa: E402
from baselines import SweepPolicy, run_scripted_episode  # noqa: E402
from coverage_rl import CoverageEnv, EnvConfig  # noqa: E402
from coverage_rl.terrain import TerrainConfig  # noqa: E402
from evaluate import region_hash  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, default=4)
    p.add_argument("--seeds", type=int, nargs="+", default=[11])
    p.add_argument("--out-dir", type=str, default="outputs/greedy_benchmark")
    p.add_argument("--terrain", choices=("dem", "synthetic", "flat"), default="dem")
    p.add_argument("--relief", type=float, default=800.0)
    p.add_argument("--alt-mode", choices=("asl", "agl"), default="asl")
    p.add_argument("--gimbal-grid", choices=("coarse", "fine"), default="coarse")
    p.add_argument("--fine-pitch-step", type=float, default=5.0)
    p.add_argument("--fine-yaw-step", type=float, default=15.0)
    p.add_argument("--max-candidates", type=int, default=None,
                   help="每步最多试算多少动作（调试用，默认全枚举）")
    p.add_argument("--allow-out-of-bounds", action="store_true",
                   help="允许贪心选择会出界的动作（默认剔除；出界罚一次性且立即结束回合，短视贪心会把它当止损）")
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--policy", choices=("greedy", "lookahead"), default="greedy",
                   help="greedy=单步贪心；lookahead=两层前瞻贪心")
    p.add_argument("--top-k", type=int, default=8,
                   help="前瞻：第一层按即时奖励保留多少个候选")
    p.add_argument("--sub-candidates", type=int, default=64,
                   help="前瞻：第二层每个候选试算多少个动作（0 表示全枚举）")
    p.add_argument("--discount", type=float, default=0.95, help="前瞻：第二层收益折扣")
    p.add_argument("--skip-greedy", action="store_true")
    p.add_argument("--skip-baselines", action="store_true")
    return p.parse_args(argv)


def make_cfg(args: argparse.Namespace, lock_gimbal: bool = False) -> EnvConfig:
    cfg = EnvConfig(
        gimbal_grid=args.gimbal_grid,
        terrain=TerrainConfig(mode=args.terrain, target_relief_m=args.relief),
        alt_mode=args.alt_mode,
        lock_gimbal=lock_gimbal,
    )
    cfg.fine_pitch_step_deg = float(args.fine_pitch_step)
    cfg.fine_yaw_step_deg = float(args.fine_yaw_step)
    return cfg


def row(policy: str, stage: int, seed: int, env: CoverageEnv, info: dict, stats: dict) -> dict:
    return dict(
        policy=policy,
        stage=stage,
        seed=seed,
        region_kind=info["region_kind"],
        region_cells=f"{info['region_cells'][0]}x{info['region_cells'][1]}",
        region_hash=region_hash(env),
        grid=env.cfg.gimbal_grid,
        actions=int(env.action_space.n),
        success=int(info["is_success"]),
        coverage=round(float(info["coverage_fraction"]), 6),
        time_s=round(float(info["time"]), 3),
        steps=int(info["steps"]),
        termination=info["termination_reason"],
        repeat_rate=round(float(info["repeat_rate"]), 6),
        gsd_reject_rate=round(float(info["gsd_reject_rate"]), 6),
        reward_total=round(float(stats["reward_total"]), 4),
        reward_coverage=round(float(stats["reward_coverage"]), 4),
        reward_time=round(float(stats["reward_time"]), 4),
        reward_shaping=round(float(stats.get("reward_shaping", 0.0)), 4),
        reward_terminal=round(float(stats["reward_terminal"]), 4),
        probes=int(stats["probes"]),
        probe_seconds=round(float(stats["probe_seconds"]), 2),
        seconds_per_step=round(float(stats["seconds_per_step"]), 4),
        oob_excluded=int(stats.get("oob_excluded", 0)),
        oob_forced=int(stats.get("oob_forced", 0)),
        margin_excluded=int(stats.get("margin_excluded", 0)),
        margin_forced=int(stats.get("margin_forced", 0)),
        rollouts=int(stats.get("rollouts", 0)),
        wall_seconds=round(float(info.get("wall_seconds", 0.0)), 2),
    )


def run_baseline(args, name: str, stage: int, seed: int, sweep: bool, lock: bool):
    cfg = make_cfg(args, lock_gimbal=lock)
    env = CoverageEnv(cfg, stage=stage, seed=seed)
    env.reset(seed=seed)
    start = time.perf_counter()
    info, traj = run_scripted_episode(
        env, SweepPolicy(env, sweep_gimbal=sweep), max_steps=args.max_steps, reset_seed=seed
    )
    stats = greedy.baseline_stats(env, traj, info)
    info["wall_seconds"] = time.perf_counter() - start
    return row(name, stage, seed, env, info, stats)


def run_greedy(args, stage: int, seed: int):
    cfg = make_cfg(args)
    # 贪心需要逐动作试算，观测编码没有用处，关掉地形通道不改变动力学与奖励，只影响观测
    env = CoverageEnv(cfg, stage=stage, seed=seed)
    lookahead = None
    if args.policy == "lookahead":
        lookahead = dict(
            top_k=args.top_k,
            sub_candidates=args.sub_candidates,
            discount=args.discount,
        )
    start = time.perf_counter()
    info, stats = greedy.run_greedy_episode(
        env, max_steps=args.max_steps, reset_seed=seed,
        max_candidates=args.max_candidates,
        avoid_out_of_bounds=not args.allow_out_of_bounds,
        lookahead=lookahead,
    )
    info["wall_seconds"] = time.perf_counter() - start
    return row(args.policy, stage, seed, env, info, stats)


def write_summary(rows: list[dict], path: Path) -> None:
    policies = []
    for r in rows:
        if r["policy"] not in policies:
            policies.append(r["policy"])
    lines = [
        "# 单步贪心与脚本基线对照",
        "",
        "同一环境、同一奖励、同一动作掩码；贪心不训练，只做单步枚举。",
        "奖励分项与 `CoverageEnv.step` 的公式逐项对应：`reward_shaping` 是终点奖的势函数项，`reward_terminal` 是完成奖与出界罚之和。",
        "",
        "| 策略 | 成功率 | 平均覆盖 | 平均时间 s | 平均总奖励 | 覆盖奖励 | 时间代价 | 终点奖(塑形) | 完成奖/出界罚 | 平均每步试算 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in policies:
        sub = [r for r in rows if r["policy"] == name]
        lines.append(
            f"| {name} | {np.mean([r['success'] for r in sub]):.0%} "
            f"| {np.mean([r['coverage'] for r in sub]):.3f} "
            f"| {np.mean([r['time_s'] for r in sub]):.0f} "
            f"| {np.mean([r['reward_total'] for r in sub]):+.1f} "
            f"| {np.mean([r['reward_coverage'] for r in sub]):+.1f} "
            f"| {np.mean([r['reward_time'] for r in sub]):+.1f} "
            f"| {np.mean([r.get('reward_shaping', 0.0) for r in sub]):+.1f} "
            f"| {np.mean([r['reward_terminal'] for r in sub]):+.1f} "
            f"| {np.mean([r['probes'] / max(r['steps'], 1) for r in sub]):.0f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for stage in ([args.stage] if isinstance(args.stage, int) else args.stage):
        for seed in args.seeds:
            if not args.skip_greedy:
                print(f"[greedy] stage{stage} seed{seed} ...", flush=True)
                r = run_greedy(args, stage, seed)
                rows.append(r)
                print(
                    f"[greedy] success={r['success']} cov={r['coverage']:.3f} t={r['time_s']:.0f}s "
                    f"rew={r['reward_total']:+.1f} probes={r['probes']} "
                    f"{r['seconds_per_step']:.3f}s/step wall={r['wall_seconds']:.0f}s",
                    flush=True,
                )
            if not args.skip_baselines:
                for name, sweep, lock in (
                    ("sweep_gimbal", True, False),
                    ("sweep_nadir", False, True),
                ):
                    print(f"[{name}] stage{stage} seed{seed} ...", flush=True)
                    r = run_baseline(args, name, stage, seed, sweep, lock)
                    rows.append(r)
                    print(
                        f"[{name}] success={r['success']} cov={r['coverage']:.3f} t={r['time_s']:.0f}s "
                        f"rew={r['reward_total']:+.1f}",
                        flush=True,
                    )

    if not rows:
        raise SystemExit("没有任何结果，检查 --skip-greedy/--skip-baselines")

    fields = list(rows[0].keys())
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with open(out / "regions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "seed", "policy", "region_hash"])
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in ("stage", "seed", "policy", "region_hash")})

    write_summary(rows, out / "summary.md")
    print(f"[out] {out / 'metrics.csv'} / summary.md / regions.csv", flush=True)


if __name__ == "__main__":
    main()

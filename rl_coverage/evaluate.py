#!/usr/bin/env python
"""评估与推理入口（Windows / Ubuntu 均可，CPU 即可）。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from sb3_contrib import MaskablePPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import SweepPolicy, run_scripted_episode  # noqa: E402
from coverage_rl import CoverageEnv, EnvConfig  # noqa: E402
from coverage_rl.benchmarks import compare_hash  # noqa: E402
from coverage_rl.plotting import plot_episode  # noqa: E402

StepCallback = Callable[[CoverageEnv], None]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--stage", type=int, default=None, help="课程阶段，默认最后一个")
    p.add_argument("--gimbal-grid", choices=("coarse", "fine"), default=None)
    p.add_argument("--out-dir", type=str, default="outputs/eval")
    p.add_argument("--compare-baselines", action="store_true")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--gif", action="store_true")
    p.add_argument("--gif-fps", type=int, default=12)
    p.add_argument("--gif-max-frames", type=int, default=240)
    p.add_argument("--visual-episodes", type=int, default=10)
    p.add_argument("--stochastic", action="store_true",
                   help="RL 动作按分布采样而非 argmax（两种口径分别报告）")
    p.add_argument("--dump-traj", action="store_true",
                   help="每回合逐步轨迹落盘 traj_<policy>_ep<N>.jsonl（t/cov/pitch/yaw/new/rejected）")
    return p.parse_args(argv)


def resolve_eval_config(args: argparse.Namespace) -> EnvConfig:
    """读取模型旁配置，仅接受 EnvConfig 字段；显式档位参数优先。"""
    values: dict[str, object] = {}
    model_path = Path(args.model).resolve()
    candidates = [model_path.parent / "config.json"]
    if model_path.parent.name == "ckpt":
        candidates.append(model_path.parent.parent / "config.json")
    config_path = next((path for path in candidates if path.exists()), None)
    if config_path is not None:
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        values = vars(EnvConfig.from_saved_config(saved))
    # 残局课程只是训练时的初态分布，评估一律从完整区域开始
    values["endgame_reset_prob"] = 0.0
    values["endgame_snapshot_dir"] = ""
    values["endgame_snapshot_fraction"] = 0.0
    # 航程硬预算同样只是训练侧约束；评估一律关闭，统一按 5000s 判负规则比较
    values["path_budget_m"] = 0.0
    if args.gimbal_grid is not None:
        values["gimbal_grid"] = args.gimbal_grid
    return EnvConfig(**values)


def validate_model_action_space(model: MaskablePPO, env: CoverageEnv) -> None:
    model_actions = getattr(model.action_space, "n", None)
    if model_actions != env.action_space.n:
        raise ValueError(
            f"模型与环境动作空间不一致：模型 {model_actions}，环境 {env.action_space.n}；"
            "请检查 --gimbal-grid 与模型 config.json"
        )


def run_rl_episode(
    env: CoverageEnv,
    model: MaskablePPO,
    deterministic: bool = True,
    reset_seed: int | None = None,
    on_step: StepCallback | None = None,
) -> dict:
    obs, info = env.reset(seed=reset_seed)
    reward_total = 0.0
    if on_step is not None:
        on_step(env)
    for _ in range(50_000):
        mask = env.action_masks()
        action, _ = model.predict(obs, action_masks=mask, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        reward_total += float(reward)
        if on_step is not None:
            on_step(env)
        if terminated or truncated:
            break
    info = dict(info)
    info["reward_total"] = reward_total
    return info


def _run_policy(
    env: CoverageEnv, model: MaskablePPO, kind: str, reset_seed: int,
    on_step: StepCallback | None = None, deterministic: bool = True,
) -> dict:
    if kind == "rl":
        validate_model_action_space(model, env)
        return run_rl_episode(
            env, model, deterministic=deterministic,
            reset_seed=reset_seed, on_step=on_step,
        )
    policy = SweepPolicy(env, sweep_gimbal=kind == "sweep_gimbal")
    info, _ = run_scripted_episode(
        env, policy, reset_seed=reset_seed, on_step=on_step
    )
    return info


def _make_policy_env(
    cfg: EnvConfig, stage: int, reset_seed: int, kind: str
) -> CoverageEnv:
    ep_cfg = EnvConfig(**vars(cfg))
    if kind == "sweep_nadir":
        ep_cfg.lock_gimbal = True
    env = CoverageEnv(ep_cfg, stage=stage, seed=reset_seed)
    env.reset(seed=reset_seed)
    return env


def render_policy_gif(
    cfg: EnvConfig, stage: int, reset_seed: int, model: MaskablePPO,
    kind: str, path: str | Path, max_frames: int = 240, fps: int = 12,
    deterministic: bool = True, mesh_n: int = 192,  # 与 animation.TERRAIN_MESH_N 一致:≈15m/格
) -> tuple[dict, CoverageEnv]:
    """先测步数，再以同 seed 重跑渲染；两遍最终指标必须逐位一致。"""
    import torch

    from coverage_rl.animation import CoverageGifWriter

    def _seed_sampling() -> None:
        if not deterministic:
            torch.manual_seed(7919 + reset_seed)  # 采样模式：两遍用同一动作序列

    _seed_sampling()
    first_env = _make_policy_env(cfg, stage, reset_seed, kind)
    first_info = _run_policy(
        first_env, model, kind, reset_seed, deterministic=deterministic,
    )
    stride = max(1, math.ceil(first_info["steps"] / max_frames))

    env = _make_policy_env(cfg, stage, reset_seed, kind)
    _seed_sampling()
    with CoverageGifWriter(env, path, stride=stride, fps=fps, mesh_n=mesh_n) as writer:
        info = _run_policy(
            env, model, kind, reset_seed,
            on_step=lambda _: writer.capture(), deterministic=deterministic,
        )
    for key in ("coverage_fraction", "time", "steps", "termination_reason"):
        if first_info[key] != info[key]:
            raise RuntimeError(f"GIF 重跑改变了 {key}：{first_info[key]} != {info[key]}")
    return info, env


def region_hash(env: CoverageEnv) -> str:
    digest = hashlib.sha256()
    for array in (env.poly, env.nfz, env.required):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _metric_row(name: str, episode: int, env: CoverageEnv, info: dict) -> dict:
    return dict(
        policy=name,
        episode=episode,
        region_kind=info["region_kind"],
        cells=f"{info['region_cells'][0]}x{info['region_cells'][1]}",
        nfz=info["nfz"],
        region_hash=region_hash(env),
        success=int(info["is_success"]),
        coverage=round(info["coverage_fraction"], 6),
        reward_total=(
            round(info["reward_total"], 4) if "reward_total" in info else ""
        ),
        time_s=round(info["time"], 3),
        path_length_m=round(info["path_length_m"], 1),
        steps=info["steps"],
        termination_reason=info["termination_reason"],
        repeat_rate=round(info["repeat_rate"], 6),
        turn_total=round(info["turn_total"], 4),
        outside_valid_rate=round(info["outside_valid_rate"], 6),
        gsd_reject_rate=round(info["gsd_reject_rate"], 6),
        new_per_image=round(info["new_per_image"], 6),
        outside_region_count=info["outside_region_count"],
        nfz_valid_count=info["nfz_valid_count"],
        image_count=info["image_count"],
        geometry_cells=info["geometry_cells"],
        valid_cells=info["valid_cells"],
        gsd_rejected_cells=info["gsd_rejected_cells"],
    )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = resolve_eval_config(args)
    model = MaskablePPO.load(args.model, device="cpu")
    policies = {"rl": None}
    if args.compare_baselines:
        policies["sweep_nadir"] = "nadir"
        policies["sweep_gimbal"] = "sweep"

    rows = []
    deterministic = not args.stochastic
    for name, kind in policies.items():
        policy_kind = "rl" if kind is None else name
        for episode in range(args.episodes):
            reset_seed = args.seed + episode
            stage = args.stage if args.stage is not None else 4
            visualize = episode < args.visual_episodes and not args.no_plot
            make_gif = args.gif and episode < args.visual_episodes
            if make_gif:
                info, env = render_policy_gif(
                    cfg, stage, reset_seed, model, policy_kind,
                    out_dir / f"{name}_ep{episode}.gif",
                    max_frames=args.gif_max_frames, fps=args.gif_fps,
                    deterministic=deterministic,
                )
            else:
                env = _make_policy_env(cfg, stage, reset_seed, policy_kind)
                info = _run_policy(
                    env, model, policy_kind, reset_seed,
                    deterministic=deterministic,
                )
            traj = env.traj
            if args.dump_traj:
                import json as _json

                with open(out_dir / f"traj_{name}_ep{episode}.jsonl", "w", encoding="utf-8") as tf:
                    for rec in traj:
                        tf.write(_json.dumps(rec) + "\n")
            rows.append(_metric_row(name, episode, env, info))
            if visualize:
                plot_episode(
                    env, traj, str(out_dir / f"{name}_ep{episode}.png"),
                    title=f"{name} ep{episode} ({info['region_kind']})",
                )
            print(
                f"[{name}] ep{episode} {info['region_kind']} {rows[-1]['cells']} "
                f"success={info['is_success']} cov={info['coverage_fraction']:.3f} "
                f"t={info['time']:.0f}s steps={info['steps']} "
                f"reason={info['termination_reason']} repeat={info['repeat_rate']:.2f}",
                flush=True,
            )
            if name == "rl":
                baseline_line = compare_hash(
                    stage, rows[-1]["region_hash"], info["reward_total"],
                    info["coverage_fraction"], info["is_success"], cfg.gimbal_grid,
                )
                if baseline_line:
                    print(f"  {baseline_line}", flush=True)

    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for name in policies:
        subset = [row for row in rows if row["policy"] == name]
        successful = [row for row in subset if row["success"]]
        summary[name] = dict(
            success_rate=len(successful) / len(subset),
            mean_time_success=(
                float(np.mean([row["time_s"] for row in successful]))
                if successful else None
            ),
            median_time_all=float(np.median([row["time_s"] for row in subset])),
            median_coverage_all=float(np.median([row["coverage"] for row in subset])),
            mean_repeat=float(np.mean([row["repeat_rate"] for row in subset])),
            mean_turn=float(np.mean([row["turn_total"] for row in subset])),
        )
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""从已有 RL 轨迹采集真实残局快照，默认采集 30 区的首次 90% 状态。

用法：
    python tools/collect_endgame_snapshots.py outputs/r7_abc_30M \
        --episodes 30 --workers 10 --out-dir outputs/endgame_snapshots_r7

每局生成 ep<N>_cov90.npz 与同名 JSON；NPZ 由 coverage_rl.endgame 安全读写，
训练 reset 会重建原区域并校验区域数组及世界地形哈希。采集始终从完整区域开始。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coverage_rl import CoverageEnv, EnvConfig
from coverage_rl.endgame import save_endgame_snapshot, terrain_hash
from evaluate import run_rl_episode


def _write_json_atomic(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def ensure_empty_snapshot_dir(out_dir: str | Path) -> Path:
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    existing = sorted(path.glob("*.npz"))
    if existing:
        raise FileExistsError(
            f"残局快照目录非空（{existing[0].name} 等 {len(existing)} 个 NPZ）；"
            "请换用新目录或先归档旧池，禁止静默混合模型/覆盖率课程"
        )
    return path


class SnapshotCollector:
    """run_rl_episode 回调：首次达到目标覆盖率时保存一次，后续步骤不再覆盖。"""

    def __init__(
        self,
        out_dir: str | Path,
        episode: int,
        reset_seed: int,
        target_coverage: float,
        source_model: str,
    ) -> None:
        if not 0.0 < target_coverage < 1.0:
            raise ValueError("target_coverage 必须在 (0,1) 内")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.episode = int(episode)
        self.reset_seed = int(reset_seed)
        self.target_coverage = float(target_coverage)
        self.source_model = str(source_model)
        self.snapshot_path: Path | None = None
        self.metadata_path: Path | None = None

    def on_step(self, env: CoverageEnv) -> None:
        if self.snapshot_path is not None:
            return
        coverage = env.cover_count / max(env.n_required, 1)
        if coverage < self.target_coverage:
            return
        stem = f"ep{self.episode:02d}_cov{round(self.target_coverage * 100):02d}"
        self.snapshot_path = save_endgame_snapshot(
            env, self.out_dir / f"{stem}.npz", reset_seed=self.reset_seed
        )
        self.metadata_path = self.out_dir / f"{stem}.json"
        _write_json_atomic(self.metadata_path, {
            "episode": self.episode,
            "reset_seed": self.reset_seed,
            "source_model": self.source_model,
            "snapshot_file": self.snapshot_path.name,
            "target_coverage": self.target_coverage,
            "captured_coverage": float(coverage),
            "captured_time_s": float(env.t),
            "captured_step": int(env.steps),
            "n_required": int(env.n_required),
            "residual_cells": int(env.n_required - env.cover_count),
            "terrain_hash": terrain_hash(env),
            "region_kind": str(env.region_kind),
        })


def collect_episode(
    model,
    cfg: EnvConfig,
    model_source: str,
    episode: int,
    out_dir: Path,
    target_coverage: float,
) -> dict:
    reset_seed = 1000 + episode
    env = CoverageEnv(cfg, stage=4, seed=reset_seed)
    collector = SnapshotCollector(
        out_dir, episode, reset_seed, target_coverage, model_source
    )
    info = run_rl_episode(
        env, model, deterministic=True, reset_seed=reset_seed,
        on_step=collector.on_step,
    )
    if collector.snapshot_path is None or collector.metadata_path is None:
        raise RuntimeError(
            f"ep{episode} 未达到 {target_coverage:.0%}，最终覆盖率 "
            f"{info['coverage_fraction']:.4f}，未生成残局快照"
        )
    metadata = json.loads(collector.metadata_path.read_text(encoding="utf-8"))
    metadata.update({
        "final_success": bool(info["is_success"]),
        "final_coverage": float(info["coverage_fraction"]),
        "final_time_s": float(info["time"]),
        "termination_reason": str(info["termination_reason"]),
    })
    _write_json_atomic(collector.metadata_path, metadata)
    return metadata


_WORKER_MODEL = None
_WORKER_CFG: EnvConfig | None = None
_WORKER_SOURCE = ""


def _init_worker(model_dir: str) -> None:
    import torch
    from sb3_contrib import MaskablePPO

    global _WORKER_MODEL, _WORKER_CFG, _WORKER_SOURCE
    torch.set_num_threads(1)
    root = Path(model_dir)
    saved = json.loads((root / "config.json").read_text(encoding="utf-8"))
    cfg = EnvConfig.from_saved_config(saved)
    cfg.endgame_reset_prob = 0.0
    cfg.endgame_snapshot_dir = ""
    cfg.endgame_snapshot_fraction = 0.0
    _WORKER_CFG = cfg
    _WORKER_SOURCE = str(root / "model_final.zip")
    _WORKER_MODEL = MaskablePPO.load(_WORKER_SOURCE, device="cpu")


def _worker_collect(episode: int, out_dir: str, target_coverage: float) -> dict:
    if _WORKER_MODEL is None or _WORKER_CFG is None:
        raise RuntimeError("采集 worker 尚未初始化")
    return collect_episode(
        _WORKER_MODEL, _WORKER_CFG, _WORKER_SOURCE,
        episode, Path(out_dir), target_coverage,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", help="含 model_final.zip 与 config.json 的训练目录")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--start-episode", type=int, default=0)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--coverage", type=float, default=0.90)
    parser.add_argument("--out-dir", default="outputs/endgame_snapshots_r7")
    args = parser.parse_args(argv)
    if args.episodes <= 0 or args.workers <= 0:
        parser.error("--episodes 与 --workers 必须为正整数")
    if not 0.0 < args.coverage < 1.0:
        parser.error("--coverage 必须在 (0,1) 内")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    model_dir = Path(args.model_dir).expanduser().resolve()
    out_dir = ensure_empty_snapshot_dir(Path(args.out_dir).expanduser().resolve())
    episodes = range(args.start_episode, args.start_episode + args.episodes)
    rows: list[dict] = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(model_dir),),
    ) as pool:
        futures = {
            pool.submit(_worker_collect, ep, str(out_dir), args.coverage): ep
            for ep in episodes
        }
        for future in as_completed(futures):
            ep = futures[future]
            row = future.result()
            rows.append(row)
            print(
                f"[snapshot] ep={ep:02d} cov={row['captured_coverage']:.4f} "
                f"residual={row['residual_cells']} t90={row['captured_time_s']:.1f}s "
                f"final={row['final_time_s']:.1f}s",
                flush=True,
            )
    rows.sort(key=lambda row: row["episode"])
    manifest = {
        "source_model": str(model_dir / "model_final.zip"),
        "episodes": len(rows),
        "target_coverage": args.coverage,
        "protocol": "stage4; reset_seed=1000+episode; deterministic argmax; full region",
        "snapshots": rows,
    }
    _write_json_atomic(out_dir / "manifest.json", manifest)
    residual = np.array([row["residual_cells"] for row in rows])
    print(
        f"[snapshot] 完成 {len(rows)} 局；残格数 min/mean/max="
        f"{residual.min()}/{residual.mean():.1f}/{residual.max()}；目录 {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()

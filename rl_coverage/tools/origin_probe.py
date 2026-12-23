#!/usr/bin/env python3
"""事件级残格起源探针：在首次 90% 时解释残格为何仍未覆盖。

用法：
    python tools/origin_probe.py outputs/r7_abc_30M 0 --out-dir outputs/origin_probe

类别互斥：never_raw=从未进入几何足迹；gsd_reject=进入过但从未 GSD 合格；
blocked_reject=至少一次 GSD 合格、但这些时刻均被地形遮挡。有效且 required 的格
按环境不变量会立即覆盖；若仍是残格则报告 anomaly，而不是“可拍未拍”。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coverage_rl import CoverageEnv, EnvConfig, wrap_angle  # noqa: E402
from evaluate import run_rl_episode  # noqa: E402
from sb3_contrib import MaskablePPO  # noqa: E402

TURN_BINS = ("lt5deg", "5to20deg", "ge20deg")
NEIGHBORS8 = (
    (-1, -1), (-1, 0), (-1, 1), (0, -1),
    (0, 1), (1, -1), (1, 0), (1, 1),
)


def split_event_masks(
    raw: np.ndarray, valid: np.ndarray, valid_without_los: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把一次几何足迹拆成 GSD 合格、GSD 合格但遮挡、最终有效三组。"""
    if valid.shape != raw.shape or valid_without_los.shape != raw.shape:
        raise ValueError("事件掩码形状必须一致")
    if np.any(valid & ~raw) or np.any(valid_without_los & ~raw):
        raise ValueError("有效掩码必须是几何足迹的子集")
    gsd_ok = raw & valid_without_los
    blocked = gsd_ok & ~valid
    valid_raw = raw & valid
    return gsd_ok, blocked, valid_raw


def classify_origin(raw_entries: int, gsd_ok_entries: int, valid_entries: int) -> str:
    if raw_entries == 0:
        return "never_raw"
    if valid_entries > 0:
        return "covered_or_anomaly"
    if gsd_ok_entries == 0:
        return "gsd_reject"
    return "blocked_reject"


def _turn_bin(angle: float) -> int:
    degrees = math.degrees(abs(angle))
    if degrees < 5.0:
        return 0
    if degrees < 20.0:
        return 1
    return 2


def _adjacency(env: CoverageEnv, i: int, j: int) -> tuple[int, bool]:
    edge = 0
    nfz = False
    for di, dj in NEIGHBORS8:
        ni, nj = i + di, j + dj
        if not (0 <= ni < env.nx and 0 <= nj < env.ny) or not env.in_region[ni, nj]:
            edge += 1
        elif env.nfz[ni, nj]:
            nfz = True
    return edge, nfz


class OriginTracker:
    """记录首次 90% 前所有 required 格的真实足迹事件，不改环境轨迹。"""

    def __init__(self, target_coverage: float = 0.90) -> None:
        if not 0.0 < target_coverage < 1.0:
            raise ValueError("target_coverage 必须在 (0,1) 内")
        self.target_coverage = float(target_coverage)
        self.result: dict | None = None
        self.valid_uncovered_anomalies = 0
        self._shape: tuple[int, int] | None = None

    def _ensure_arrays(self, shape: tuple[int, int]) -> None:
        if self._shape == shape:
            return
        if self._shape is not None:
            raise ValueError("同一探针不能跨不同区域形状使用")
        self._shape = shape
        self.raw_entries = np.zeros(shape, dtype=np.int32)
        self.gsd_ok_entries = np.zeros(shape, dtype=np.int32)
        self.blocked_entries = np.zeros(shape, dtype=np.int32)
        self.valid_entries = np.zeros(shape, dtype=np.int32)
        self.turn_bin_events = np.zeros((*shape, 3), dtype=np.int32)
        self.first_step = np.full(shape, -1, dtype=np.int32)
        self.first_turn_bin = np.full(shape, -1, dtype=np.int8)
        self.first_time = np.full(shape, np.nan, dtype=np.float64)
        self.first_pose = np.full((*shape, 5), np.nan, dtype=np.float64)

    def _event_masks(self, env: CoverageEnv):
        quad = env._footprint(*env.pos, env.heading, env.pitch, env.yaw)
        sx, sy, raw, valid = env.observation_masks(quad, *env.pos)
        original_los = env.cfg.los_samples
        try:
            env.cfg.los_samples = 1  # 通视全真；此时 valid_without_los = raw & GSD
            sx2, sy2, raw2, valid_without_los = env.observation_masks(quad, *env.pos)
        finally:
            env.cfg.los_samples = original_los
        if sx != sx2 or sy != sy2 or not np.array_equal(raw, raw2):
            raise RuntimeError("关闭通视重算改变了几何足迹，无法分解事件")
        return sx, sy, raw, valid, valid_without_los

    def on_step(self, env: CoverageEnv) -> None:
        if self.result is not None or env.steps == 0:
            return
        self._ensure_arrays(env.required.shape)
        sx, sy, raw, valid, valid_without_los = self._event_masks(env)
        gsd_ok, blocked, valid_raw = split_event_masks(raw, valid, valid_without_los)
        required = env.required[sx, sy]
        raw_required = raw & required
        gsd_required = gsd_ok & required
        blocked_required = blocked & required
        valid_required = valid_raw & required

        covered_local = env.covered[sx, sy]
        self.valid_uncovered_anomalies += int((valid_required & (covered_local == 0)).sum())
        for array, mask in (
            (self.raw_entries, raw_required),
            (self.gsd_ok_entries, gsd_required),
            (self.blocked_entries, blocked_required),
            (self.valid_entries, valid_required),
        ):
            local = array[sx, sy]
            local[mask] += 1

        previous_heading = env.traj[-2]["heading"] if len(env.traj) >= 2 else env.heading
        turn_bin = _turn_bin(wrap_angle(env.heading - previous_heading))
        turn_local = self.turn_bin_events[sx, sy, turn_bin]
        turn_local[raw_required] += 1

        first = raw_required & (self.first_step[sx, sy] < 0)
        self.first_step[sx, sy][first] = env.steps
        self.first_turn_bin[sx, sy][first] = turn_bin
        self.first_time[sx, sy][first] = env.t
        pose = np.array([*env.pos, env.heading, env.pitch, env.yaw])
        self.first_pose[sx, sy][first] = pose

        coverage = env.cover_count / max(env.n_required, 1)
        if coverage >= self.target_coverage:
            self.result = self.finalize(env)

    def finalize(self, env: CoverageEnv) -> dict:
        self._ensure_arrays(env.required.shape)
        residual = env.required & (env.covered == 0)
        cells = []
        categories: Counter[str] = Counter()
        first_turns: Counter[str] = Counter()
        all_turns: Counter[str] = Counter()
        edge_cells = 0
        nfz_cells = 0
        final_anomalies = []
        for i, j in np.argwhere(residual):
            i, j = int(i), int(j)
            category = classify_origin(
                int(self.raw_entries[i, j]),
                int(self.gsd_ok_entries[i, j]),
                int(self.valid_entries[i, j]),
            )
            if category == "covered_or_anomaly":
                final_anomalies.append([i, j])
            categories[category] += 1
            first_bin = int(self.first_turn_bin[i, j])
            first = None
            if first_bin >= 0:
                first_turns[TURN_BINS[first_bin]] += 1
                first = {
                    "step": int(self.first_step[i, j]),
                    "time_s": round(float(self.first_time[i, j]), 3),
                    "x": round(float(self.first_pose[i, j, 0]), 3),
                    "y": round(float(self.first_pose[i, j, 1]), 3),
                    "heading": round(float(self.first_pose[i, j, 2]), 6),
                    "pitch": round(float(self.first_pose[i, j, 3]), 6),
                    "yaw": round(float(self.first_pose[i, j, 4]), 6),
                    "turn_bin": TURN_BINS[first_bin],
                }
            turns = [int(value) for value in self.turn_bin_events[i, j]]
            for name, count in zip(TURN_BINS, turns):
                all_turns[name] += count
            edge, nfz = _adjacency(env, i, j)
            edge_cells += int(edge > 0)
            nfz_cells += int(nfz)
            cells.append({
                "i": i, "j": j, "category": category,
                "raw_entries": int(self.raw_entries[i, j]),
                "gsd_ok_entries": int(self.gsd_ok_entries[i, j]),
                "blocked_entries": int(self.blocked_entries[i, j]),
                "valid_entries": int(self.valid_entries[i, j]),
                "first_event": first,
                "turn_bin_events": dict(zip(TURN_BINS, turns)),
                "edge_adjacent": int(edge > 0),
                "edge_neighbor_count": edge,
                "nfz_adjacent": bool(nfz),
            })
        coverage = env.cover_count / max(env.n_required, 1)
        return {
            "target_coverage": self.target_coverage,
            "captured_coverage": float(coverage),
            "captured_time_s": float(env.t),
            "captured_step": int(env.steps),
            "residual_cells": len(cells),
            "summary": {
                "categories": dict(categories),
                "first_raw_turn_cells": dict(first_turns),
                "all_raw_turn_events": dict(all_turns),
                "edge_adjacent_cells": edge_cells,
                "nfz_adjacent_cells": nfz_cells,
                "valid_uncovered_event_anomalies": self.valid_uncovered_anomalies,
                "valid_uncovered_final_anomalies": final_anomalies,
            },
            "cells": cells,
        }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("episode", type=int)
    parser.add_argument("--coverage", type=float, default=0.90)
    parser.add_argument("--out-dir", default="outputs/origin_probe")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    model_dir = Path(args.model_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = EnvConfig.from_saved_config(saved)
    cfg.endgame_reset_prob = 0.0
    cfg.endgame_snapshot_dir = ""
    cfg.endgame_snapshot_fraction = 0.0
    reset_seed = 1000 + args.episode
    env = CoverageEnv(cfg, stage=4, seed=reset_seed)
    model = MaskablePPO.load(model_dir / "model_final.zip", device="cpu")
    tracker = OriginTracker(args.coverage)
    info = run_rl_episode(
        env, model, deterministic=True, reset_seed=reset_seed,
        on_step=tracker.on_step,
    )
    if tracker.result is None:
        raise RuntimeError(f"ep{args.episode} 未达到 {args.coverage:.0%}")
    result = dict(tracker.result)
    result.update({
        "episode": args.episode,
        "reset_seed": reset_seed,
        "source_model": str(model_dir / "model_final.zip"),
        "final_success": bool(info["is_success"]),
        "final_time_s": float(info["time"]),
    })
    output = out_dir / f"origin_ep{args.episode:02d}.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, output)
    print(
        f"done ep={args.episode} residual={result['residual_cells']} "
        f"categories={result['summary']['categories']} output={output}",
        flush=True,
    )


if __name__ == "__main__":
    main()

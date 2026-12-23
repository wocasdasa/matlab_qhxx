#!/usr/bin/env python3
"""Aggregate residual-probe JSONs without changing the raw per-episode data."""

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

PERCENTAGES = (50, 60, 70, 80, 85, 90, 95)


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("无法对空序列求均值")
    return sum(values) / len(values)


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or not xs:
        raise ValueError("Pearson 相关需要等长非空序列")
    x_mean, y_mean = mean(xs), mean(ys)
    x_ss = sum((value - x_mean) ** 2 for value in xs)
    y_ss = sum((value - y_mean) ** 2 for value in ys)
    denominator = math.sqrt(x_ss * y_ss)
    if denominator == 0:
        return 0.0
    covariance = sum(
        (x_value - x_mean) * (y_value - y_mean)
        for x_value, y_value in zip(xs, ys)
    )
    return covariance / denominator


def load_episodes(probe_dir: Path, tag: str) -> list[dict[str, Any]]:
    paths = sorted(probe_dir.glob(f"{tag}_ep*.json"))
    if not paths:
        raise ValueError(f"{probe_dir} 中没有 {tag}_ep*.json")
    episodes = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    episode_ids = [int(episode["ep"]) for episode in episodes]
    if len(episode_ids) != len(set(episode_ids)):
        raise ValueError("残格探针 episode 重复，拒绝混合汇总")
    return [episode for _, episode in sorted(zip(episode_ids, episodes))]


def _cluster_summary(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for percent in PERCENTAGES:
        values = [
            float(episode["clusters_at"][str(percent)])
            for episode in episodes
            if episode["clusters_at"].get(str(percent)) is not None
        ]
        if values:
            result[str(percent)] = {
                "episodes": len(values),
                "mean": mean(values),
                "median": statistics.median(values),
            }
    return result


def _tail_summary(episodes: list[dict[str, Any]]) -> dict[str, float]:
    tails = [episode["tail"] for episode in episodes if episode.get("tail")]
    if len(tails) != len(episodes):
        raise ValueError("每局都必须有 tail 才能汇总尾部结构")
    transit_total = sum(float(tail["transit_time_s"]) for tail in tails)
    imaging_total = sum(float(tail["imaging_time_s"]) for tail in tails)
    total_time = transit_total + imaging_total
    return {
        "transit_time_s": mean([float(tail["transit_time_s"]) for tail in tails]),
        "imaging_time_s": mean([float(tail["imaging_time_s"]) for tail in tails]),
        "zero_new_time_fraction": transit_total / total_time if total_time else 0.0,
        "new_per_productive_step": mean(
            [float(tail["new_per_imaging"]) for tail in tails]
        ),
        "mid_new_per_productive_step": mean(
            [float(episode["mid"]["new_per_imaging"]) for episode in episodes]
        ),
        "longest_dry_steps": mean(
            [float(tail["longest_dry_steps"]) for tail in tails]
        ),
    }


def _residual_summary(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    distance_bins = {"lt150m": 0, "150to300m": 0, "300to600m": 0, "ge600m": 0}
    counts = []
    edge_adjacent = 0
    nfz_adjacent = 0
    per_episode = []
    tail_times = []
    cluster_counts = []
    for episode in episodes:
        cells = episode["snaps"]["90"]["cells"]
        counts.append(len(cells))
        clusters_90 = float(episode["clusters_at"]["90"])
        cluster_counts.append(clusters_90)
        tail_times.append(float(episode["cross"]["100"]) - float(episode["cross"]["90"]))
        per_episode.append(
            {
                "ep": int(episode["ep"]),
                "residual_cells": len(cells),
                "clusters_90": clusters_90,
                "final_t": float(episode["final_t"]),
            }
        )
        for cell in cells:
            distance = float(cell["pass_m"])
            if 0 <= distance < 150:
                distance_bins["lt150m"] += 1
            elif 150 <= distance < 300:
                distance_bins["150to300m"] += 1
            elif 300 <= distance < 600:
                distance_bins["300to600m"] += 1
            elif distance >= 600:
                distance_bins["ge600m"] += 1
            edge_adjacent += int(cell["out_adj_n"] > 0)
            nfz_adjacent += int(bool(cell["nfz_adj"]))
    return {
        "total_cells": sum(counts),
        "mean_cells": mean([float(count) for count in counts]),
        "min_cells": min(counts),
        "max_cells": max(counts),
        "distance_bins": distance_bins,
        "edge_adjacent_cells": edge_adjacent,
        "nfz_adjacent_cells": nfz_adjacent,
        "tail_cluster_pearson": pearson(tail_times, cluster_counts),
        "tail_cell_pearson": pearson(
            tail_times, [float(count) for count in counts]
        ),
        "per_episode": per_episode,
    }


def summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    if not episodes:
        raise ValueError("至少需要一局残格探针")
    return {
        "episodes": len(episodes),
        "clusters_at": _cluster_summary(episodes),
        "tail": _tail_summary(episodes),
        "residual_at_90": _residual_summary(episodes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        summary = summarize(load_episodes(args.probe_dir, args.tag))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.exit(1, f"残格汇总失败: {exc}\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"saved {args.out} ({summary['episodes']} episodes)")


if __name__ == "__main__":
    main()

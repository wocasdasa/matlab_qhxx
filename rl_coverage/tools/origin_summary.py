#!/usr/bin/env python3
"""汇总 tools/origin_probe.py 的逐局 JSON，保持首次事件与全部事件口径分离。

用法：python tools/origin_summary.py --probe-dir outputs/origin_probe
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Sequence


def aggregate_origins(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("没有可汇总的 origin JSON")
    rows = sorted(rows, key=lambda row: row["episode"])
    episodes = [row["episode"] for row in rows]
    if len(set(episodes)) != len(episodes):
        raise ValueError("origin JSON 含重复 episode")

    categories: Counter[str] = Counter()
    first_turns: Counter[str] = Counter()
    all_turns: Counter[str] = Counter()
    first_by_category: dict[str, Counter[str]] = {}
    all_by_category: dict[str, Counter[str]] = {}
    edge_by_category: Counter[str] = Counter()
    per_episode = []
    for row in rows:
        cells = row["cells"]
        if row["residual_cells"] != len(cells):
            raise ValueError(f"ep{row['episode']} residual_cells 与 cells 长度不一致")
        episode_categories: Counter[str] = Counter()
        episode_first: Counter[str] = Counter()
        for cell in cells:
            category = cell["category"]
            categories[category] += 1
            episode_categories[category] += 1
            edge_by_category[category] += int(cell["edge_adjacent"])
            turns = cell["turn_bin_events"]
            all_turns.update(turns)
            all_by_category.setdefault(category, Counter()).update(turns)
            first = cell["first_event"]
            if first is not None:
                turn_bin = first["turn_bin"]
                first_turns[turn_bin] += 1
                episode_first[turn_bin] += 1
                first_by_category.setdefault(category, Counter())[turn_bin] += 1
        per_episode.append({
            "episode": row["episode"],
            "residual_cells": row["residual_cells"],
            "categories": dict(episode_categories),
            "first_raw_turn_cells": dict(episode_first),
            "edge_adjacent_cells": row["summary"]["edge_adjacent_cells"],
        })

    total = sum(categories.values())
    return {
        "episodes": len(rows),
        "residual_cells": total,
        "categories": dict(categories),
        "category_percent": {
            name: 100.0 * count / total for name, count in categories.items()
        },
        "first_raw_turn_cells": dict(first_turns),
        "all_raw_turn_events": dict(all_turns),
        "first_turn_by_category": {
            name: dict(counts) for name, counts in first_by_category.items()
        },
        "all_turns_by_category": {
            name: dict(counts) for name, counts in all_by_category.items()
        },
        "edge_adjacent_by_category": dict(edge_by_category),
        "valid_uncovered_event_anomalies": sum(
            row["summary"]["valid_uncovered_event_anomalies"] for row in rows
        ),
        "valid_uncovered_final_anomalies": sum(
            len(row["summary"]["valid_uncovered_final_anomalies"]) for row in rows
        ),
        "per_episode": per_episode,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-dir", default="outputs/origin_probe")
    parser.add_argument("--out", default=None, help="默认 <probe-dir>/summary.json")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    probe_dir = Path(args.probe_dir)
    paths = sorted(probe_dir.glob("origin_ep*.json"))
    if not paths:
        raise FileNotFoundError(f"{probe_dir} 下没有 origin_ep*.json")
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    summary = aggregate_origins(rows)
    output = Path(args.out) if args.out else probe_dir / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, output)
    print(
        f"[origin] {summary['episodes']} 局 / {summary['residual_cells']} 残格；"
        f"categories={summary['categories']}；anomalies="
        f"{summary['valid_uncovered_event_anomalies']}/"
        f"{summary['valid_uncovered_final_anomalies']}；output={output}",
        flush=True,
    )


if __name__ == "__main__":
    main()

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _episode(ep: int) -> dict:
    if ep == 0:
        return {
            "ep": 0,
            "clusters_at": {"50": 10, "90": 20},
            "cross": {"90": 100.0, "100": 300.0},
            "final_t": 300.0,
            "tail": {
                "transit_time_s": 120.0,
                "imaging_time_s": 80.0,
                "new_per_imaging": 6.0,
                "longest_dry_steps": 4,
            },
            "mid": {"new_per_imaging": 20.0},
            "snaps": {
                "90": {
                    "cells": [
                        {"pass_m": 100.0, "out_adj_n": 1, "nfz_adj": False},
                        {"pass_m": 700.0, "out_adj_n": 0, "nfz_adj": False},
                    ]
                }
            },
        }
    return {
        "ep": 1,
        "clusters_at": {"50": 20, "90": 40},
        "cross": {"90": 200.0, "100": 500.0},
        "final_t": 500.0,
        "tail": {
            "transit_time_s": 180.0,
            "imaging_time_s": 120.0,
            "new_per_imaging": 8.0,
            "longest_dry_steps": 6,
        },
        "mid": {"new_per_imaging": 30.0},
        "snaps": {
            "90": {
                "cells": [
                    {"pass_m": 200.0, "out_adj_n": 0, "nfz_adj": True}
                ]
            }
        },
    }


def test_residual_summary_cli_aggregates_documented_metrics(tmp_path: Path) -> None:
    probe_dir = tmp_path / "probes"
    probe_dir.mkdir()
    for ep in range(2):
        (probe_dir / f"demo_ep{ep}.json").write_text(
            json.dumps(_episode(ep)), encoding="utf-8"
        )
    output = tmp_path / "summary.json"

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/residual_summary.py"),
            "--probe-dir",
            str(probe_dir),
            "--tag",
            "demo",
            "--out",
            str(output),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["episodes"] == 2
    assert summary["clusters_at"]["90"]["mean"] == 30.0
    assert summary["tail"]["transit_time_s"] == 150.0
    assert summary["tail"]["zero_new_time_fraction"] == 0.6
    assert summary["tail"]["new_per_productive_step"] == 7.0
    assert summary["tail"]["mid_new_per_productive_step"] == 25.0
    assert summary["tail"]["longest_dry_steps"] == 5.0
    residual = summary["residual_at_90"]
    assert residual["total_cells"] == 3
    assert residual["mean_cells"] == 1.5
    assert residual["distance_bins"] == {
        "lt150m": 1,
        "150to300m": 1,
        "300to600m": 0,
        "ge600m": 1,
    }
    assert residual["edge_adjacent_cells"] == 1
    assert residual["nfz_adjacent_cells"] == 1
    assert residual["tail_cluster_pearson"] == 1.0
    assert residual["tail_cell_pearson"] == -1.0

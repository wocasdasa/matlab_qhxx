import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEGMENT_NAMES = [f"{percent - 10}→{percent}%" for percent in range(10, 101, 10)]
FIELDS = ["地图", "类型", "累计足迹格次"] + SEGMENT_NAMES + ["合计"]


def _write_metrics(path: Path, episodes: int) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["episode", "region_kind", "geometry_cells"]
        )
        writer.writeheader()
        for ep in range(episodes):
            writer.writerow(
                {"episode": ep, "region_kind": "concave", "geometry_cells": 123}
            )


def _write_probe(
    probe_dir: Path, tag: str, ep: int, cross: dict[str, float], final_t: float
) -> None:
    (probe_dir / f"{tag}_ep{ep}.json").write_text(
        json.dumps({"ep": ep, "cross": cross, "final_t": final_t, "success": True}),
        encoding="utf-8",
    )


def _write_compare(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _compare_row(ep: int, last_seg: float | None, total: float) -> dict:
    row = {
        "地图": f"ep{ep}",
        "类型": "凹形",
        "累计足迹格次": 123,
        "合计": total,
    }
    row.update({name: 10.0 for name in SEGMENT_NAMES})
    row[SEGMENT_NAMES[-1]] = "" if last_seg is None else last_seg
    return row


def _run_table(
    probe_dir: Path,
    tag: str,
    metrics_csv: Path,
    out_csv: Path,
    compare_csv: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        str(ROOT / "tools/decile_table.py"),
        "--probe-dir",
        str(probe_dir),
        "--tag",
        tag,
        "--metrics-csv",
        str(metrics_csv),
        "--out",
        str(out_csv),
    ]
    if compare_csv is not None:
        command += ["--compare-csv", str(compare_csv), "--compare-label", "r7"]
    return subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True
    )


def test_decile_table_labels_geometry_cells_as_cumulative_footprint(tmp_path: Path) -> None:
    """Guard the CLI schema: geometry_cells is behavior, not region size."""
    probe_dir = tmp_path / "probes"
    probe_dir.mkdir()
    metrics_csv = tmp_path / "metrics.csv"
    out_csv = tmp_path / "十分位耗时.csv"
    _write_metrics(metrics_csv, 1)
    cross = {str(percent): float(percent) for percent in range(10, 101, 10)}
    _write_probe(probe_dir, "demo", 0, cross, 100.0)

    result = _run_table(probe_dir, "demo", metrics_csv, out_csv)
    assert result.returncode == 0, result.stderr

    with out_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0][:3] == ["地图", "类型", "累计足迹格次"]
    assert "需求格数" not in rows[0]
    assert rows[1][:3] == ["ep0", "凹形", "123"]


def test_decile_compare_handles_missing_segments_and_rows_with_paired_means(
    tmp_path: Path,
) -> None:
    probe_dir = tmp_path / "probes"
    probe_dir.mkdir()
    metrics_csv = tmp_path / "metrics.csv"
    out_csv = tmp_path / "candidate.csv"
    compare_csv = tmp_path / "compare.csv"
    _write_metrics(metrics_csv, 3)

    # ep1 never reaches 100% in the candidate run; ep2 is complete.
    for ep in range(3):
        cross = {str(percent): float(percent) for percent in range(10, 101, 10)}
        if ep == 1:
            cross.pop("100")
        _write_probe(probe_dir, "demo", ep, cross, 100.0 if ep != 1 else 90.0)

    # ep0 lacks seg 90→100% in compare; ep2 lacks seg 80→90%; ep1 row is absent entirely.
    compare_rows = [
        _compare_row(0, None, 90.0),
        _compare_row(2, 30.0, 120.0),
        {
            "地图": "ep99",
            "类型": "凹形",
            "累计足迹格次": 1,
            "合计": 999.0,
            **{name: 99.0 for name in SEGMENT_NAMES},
        },
    ]
    compare_rows[1][SEGMENT_NAMES[8]] = ""
    _write_compare(compare_csv, compare_rows)

    result = _run_table(probe_dir, "demo", metrics_csv, out_csv, compare_csv)

    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    candidate_average = next(
        line for line in lines if line.startswith("| **demo 平均**")
    )
    compare_average = next(line for line in lines if line.startswith("| r7 配对平均"))
    delta = next(line for line in lines if line.startswith("| Δ(demo−r7,配对)"))

    # Candidate standalone segment averages use non-missing candidate values.
    assert candidate_average.split("|")[13].strip() == "**10**"
    # Paired comparison for 90→100%: only ep2 has both sides -> demo 10, r7 30, delta -20.
    assert compare_average.split("|")[13].strip() == "30"
    assert delta.split("|")[13].strip() == "-20"
    # Paired comparison for 80→90%: only ep0 has both sides -> 10 vs 10.
    assert compare_average.split("|")[12].strip() == "10"
    assert delta.split("|")[12].strip() == "+0"
    # Totals pair only episodes present on both sides: ep0 (100 vs 90), ep2 (100 vs 120).
    assert compare_average.split("|")[-2].strip() == "105"
    assert delta.split("|")[-2].strip() == "-5"

    assert "ep0: — → 10 (缺少十分位数据)" in result.stdout
    assert "ep1: — → — (缺少十分位数据)" in result.stdout
    assert "ep2: 30 → 10 (-20s) ⬇" in result.stdout

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_DRIVER = """\
import json
import runpy
import sys
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

labels = []
original_text = Axes.text


def capture_text(axis, x, y, text, *args, **kwargs):
    labels.append(text)
    return original_text(axis, x, y, text, *args, **kwargs)


Axes.text = capture_text
Figure.savefig = lambda *args, **kwargs: None
script_path, out_json = sys.argv[1], sys.argv[2]
sys.argv = [script_path]
runpy.run_path(script_path, run_name="__main__")
Path(out_json).write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
"""


def _write_metrics(path: Path, rows: str = "0,100.0,1\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("episode,time_s,success\n" + rows, encoding="utf-8")


def _prepare_isolated_plot_script(tmp_path: Path) -> Path:
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir()
    script = tools_dir / "plot_5000s_rule.py"
    shutil.copy(ROOT / "tools/plot_5000s_rule.py", script)

    package_dir = tmp_path / "coverage_rl"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    (package_dir / "plotting.py").write_text(
        "def setup_cjk_fonts():\n    return None\n", encoding="utf-8"
    )
    return script


def test_plot_skips_missing_archived_runs_and_still_renders_r8b(tmp_path: Path) -> None:
    script = _prepare_isolated_plot_script(tmp_path)
    _write_metrics(tmp_path / "outputs/cpp_region_30区/metrics.csv")
    _write_metrics(tmp_path / "outputs/sweep_nadir_region_30区/metrics.csv")
    _write_metrics(tmp_path / "outputs/r8b_终评30区/metrics.csv")

    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert "skip RL r6 (20M)" in result.stderr
    assert "RL r8-B 真实残局 (30M)" in result.stdout
    assert (tmp_path / "结果一览/r8b_5000s规则_三方对比.png").is_file()


def test_only_filter_and_archived_r7_fallback(tmp_path: Path) -> None:
    script = _prepare_isolated_plot_script(tmp_path)
    _write_metrics(tmp_path / "outputs/cpp_region_30区/metrics.csv")
    _write_metrics(tmp_path / "outputs/sweep_nadir_region_30区/metrics.csv")
    _write_metrics(tmp_path / "outputs/r8b_终评30区/metrics.csv")
    _write_metrics(tmp_path / "outputs/r9_budget_ft5M_终评30区/metrics.csv")
    _write_metrics(tmp_path / "outputs/r9_kappa_ft5M_终评30区/metrics.csv")
    _write_metrics(tmp_path / "outputs_archive/r7_终评30区/细档_argmax/metrics.csv")

    only_r9 = subprocess.run(
        [sys.executable, str(script), "--only", "r9"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert only_r9.returncode == 0, only_r9.stderr
    assert (tmp_path / "结果一览/r9budget_5000s规则_三方对比.png").is_file()
    assert (tmp_path / "结果一览/r9kappa_5000s规则_三方对比.png").is_file()
    assert not (tmp_path / "结果一览/r8b_5000s规则_三方对比.png").exists()

    only_r7 = subprocess.run(
        [sys.executable, str(script), "--only", "r7 (30M)"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert only_r7.returncode == 0, only_r7.stderr
    assert (tmp_path / "结果一览/r7_5000s规则_三方对比.png").is_file()


def _render_labels_in_subprocess(tmp_path: Path) -> list[str]:
    script = _prepare_isolated_plot_script(tmp_path)
    driver = tmp_path / "capture_labels.py"
    driver.write_text(_DRIVER, encoding="utf-8")
    labels_json = tmp_path / "labels.json"
    result = subprocess.run(
        [sys.executable, str(driver), str(script), str(labels_json)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(labels_json.read_text(encoding="utf-8"))


def test_cap_annotation_uses_current_over_cap_data(tmp_path: Path) -> None:
    complete_rows = "0,100.0,1\n1,200.0,1\n"
    _write_metrics(tmp_path / "outputs/cpp_region_30区/metrics.csv", complete_rows)
    _write_metrics(tmp_path / "outputs/r8b_终评30区/metrics.csv", complete_rows)
    _write_metrics(
        tmp_path / "outputs/sweep_nadir_region_30区/metrics.csv",
        "0,11733.0,0\n1,27713.0,0\n",
    )

    labels = _render_labels_in_subprocess(tmp_path)

    assert "超帽用时 (11.7k–27.7ks) 画在 7k 帽线处" in labels
    assert not any("6.6k" in label for label in labels)


def test_cap_annotation_handles_no_over_cap_points(tmp_path: Path) -> None:
    complete_rows = "0,100.0,1\n1,6999.9,1\n"
    _write_metrics(tmp_path / "outputs/cpp_region_30区/metrics.csv", complete_rows)
    _write_metrics(tmp_path / "outputs/r8b_终评30区/metrics.csv", complete_rows)
    _write_metrics(
        tmp_path / "outputs/sweep_nadir_region_30区/metrics.csv",
        "0,5000.0,1\n1,6999.99,0\n",
    )

    labels = _render_labels_in_subprocess(tmp_path)

    assert "本图无超帽用时；7k 为显示帽线" in labels

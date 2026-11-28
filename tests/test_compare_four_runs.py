import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from experiments import compare_four_runs_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUMMARY = Path("analysis/baseline/all_results_output_oriented_recomputed.csv")


def test_load_data_prefers_custom_and_local_results(tmp_path, monkeypatch):
    root = tmp_path / "project"
    work = root / "experiments"
    work.mkdir(parents=True)
    summary = root / SUMMARY
    summary.parent.mkdir(parents=True)
    sample = pd.read_csv(PROJECT_ROOT / SUMMARY).iloc[:1]

    def write(path, n_inputs):
        sample.assign(N=n_inputs).to_csv(path, index=False)

    write(summary, 10)
    monkeypatch.setattr(compare_four_runs_data, "__file__", str(work / "compare_four_runs_data.py"))
    monkeypatch.chdir(work)
    assert compare_four_runs_data.load_data()["N"].iloc[0] == 10

    write(root / "all_results.csv", 20)
    assert compare_four_runs_data.load_data()["N"].iloc[0] == 20

    write(work / "all_results.csv", 30)
    assert compare_four_runs_data.load_data()["N"].iloc[0] == 30

    custom = root / "custom.csv"
    write(custom, 40)
    assert compare_four_runs_data.load_data(custom)["N"].iloc[0] == 40

    with pytest.raises(FileNotFoundError, match="missing.csv"):
        compare_four_runs_data.load_data(root / "missing.csv")


def test_load_data_reports_missing_default_results(tmp_path, monkeypatch):
    work = tmp_path / "experiments"
    work.mkdir()
    monkeypatch.setattr(compare_four_runs_data, "__file__", str(work / "compare_four_runs_data.py"))
    monkeypatch.chdir(work)

    with pytest.raises(FileNotFoundError, match="No baseline results found"):
        compare_four_runs_data.load_data()


@pytest.mark.parametrize("working_directory", [".", "experiments"])
def test_baseline_notebook_plots_saved_summary(tmp_path, working_directory):
    root = tmp_path / "project"
    for relative in (
        "pyproject.toml",
        "experiments/compare_four_runs.ipynb",
        "experiments/compare_four_runs_data.py",
        "experiments/compare_four_runs_config.py",
        "experiments/compare_four_runs_plot.py",
        "configs/compare_four_runs_config.json",
        SUMMARY,
    ):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT_ROOT / relative, target)

    output = tmp_path / "plots"
    code = """
import json
import sys
from pathlib import Path

notebook = json.loads(Path(sys.argv[1]).read_text())
namespace = {}
for cell in notebook["cells"][1:3]:
    exec("".join(cell["source"]), namespace)

import compare_four_runs_plot
plot = compare_four_runs_plot.plot_comparison
def plot_to_temp(*args, **kwargs):
    return plot(*args, output_dir=sys.argv[2], show=False, **kwargs)
compare_four_runs_plot.plot_comparison = plot_to_temp
exec("".join(notebook["cells"][3]["source"]), namespace)
"""
    env = {
        **os.environ,
        "MPLBACKEND": "Agg",
        "PYTHONPATH": os.pathsep.join([str(PROJECT_ROOT), os.environ.get("PYTHONPATH", "")]),
    }
    subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(root / "experiments/compare_four_runs.ipynb"),
            str(output),
        ],
        cwd=root / working_directory,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert len(list(output.glob("*.png"))) == 4

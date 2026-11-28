import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from scripts.postprocess_experiments import comparison_runs_for_case, generate_all_plots


def test_cli_uses_project_default_config(tmp_path, monkeypatch):
    import json

    from scripts import postprocess_experiments

    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(postprocess_experiments, "aggregate_results", lambda *_: object())
    monkeypatch.setattr(postprocess_experiments, "add_algorithm_column", lambda df: df)
    monkeypatch.setattr(
        postprocess_experiments,
        "generate_all_plots",
        lambda **kwargs: calls.append(kwargs["base_config"]),
    )

    postprocess_experiments.main(["--orientation", "output"])

    expected = json.loads(
        (Path(__file__).resolve().parent.parent / "configs" / "config.json").read_text()
    )
    assert calls == [expected]


@pytest.mark.parametrize("module", ["compare_four_runs_data", "compare_four_runs_plot"])
def test_notebook_helpers_import_without_project_install(tmp_path, module):
    experiments_dir = Path(__file__).resolve().parent.parent / "experiments"
    code = "import sys; sys.path.extend(sys.argv[1:3]); " "__import__(sys.argv[3])"
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            code,
            sysconfig.get_path("purelib"),
            str(experiments_dir),
            module,
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": "", "MPLBACKEND": "Agg"},
        check=True,
        capture_output=True,
        text=True,
    )


def test_postprocessor_script_imports_without_project_install(tmp_path):
    script = Path(__file__).resolve().parent.parent / "scripts" / "postprocess_experiments.py"
    env = {**os.environ, "PYTHONPATH": sysconfig.get_path("purelib")}

    subprocess.run(
        [sys.executable, "-S", str(script), "--help"],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )


def test_postprocessing_and_notebooks_share_packaged_helpers():
    from experiments.compare_four_runs_data import add_algorithm_column as notebook_add_algorithm
    from scripts.postprocess_experiments import add_algorithm_column, plot_comparison
    from umap_dea.comparison_data import add_algorithm_column as packaged_add_algorithm
    from umap_dea.comparison_plot import plot_comparison as packaged_plot

    assert add_algorithm_column is notebook_add_algorithm is packaged_add_algorithm
    assert plot_comparison is packaged_plot


def test_notebook_plot_default_remains_under_experiments(tmp_path, monkeypatch):
    import pandas as pd

    import experiments.compare_four_runs_plot as comparison_plot

    monkeypatch.setattr(
        comparison_plot, "__file__", str(tmp_path / "experiments" / "compare_four_runs_plot.py")
    )
    base_config = {"rts": "vrs", "gamma": 0.5, "nr_simulations": 1000}
    runs = comparison_runs_for_case(base_config, n_inputs=10, n_dmus=10)
    df = pd.DataFrame(row for run in runs for row in _summary_rows_for_run(run))

    comparison_plot.plot_comparison(df, runs, metric_names=["Kendall"], show_std=False, show=False)

    assert len(list((tmp_path / "experiments" / "plots").glob("Kendall__bar__*.png"))) == 1


def test_packaged_plot_defaults_to_current_directory(tmp_path, monkeypatch):
    import pandas as pd

    from umap_dea.comparison_plot import plot_comparison

    monkeypatch.chdir(tmp_path)
    base_config = {"rts": "vrs", "gamma": 0.5, "nr_simulations": 1000}
    runs = comparison_runs_for_case(base_config, n_inputs=10, n_dmus=10)
    df = pd.DataFrame(row for run in runs for row in _summary_rows_for_run(run))

    plot_comparison(df, runs, metric_names=["Kendall"], show_std=False, show=False)

    assert len(list((tmp_path / "plots").glob("Kendall__bar__*.png"))) == 1


def _summary_rows_for_run(run):
    return [
        {
            "algorithm": run["algo"],
            "N": run["N"],
            "n": run["n"],
            "rts": run["rts"],
            "gamma": run["gamma"],
            "umap_n_neighbors": run["umap_n_neighbors"],
            "nr_simulations": run["nr_simulations"],
            "dim_reduction_level": "original",
            "dims": run["N"],
            "kendalltau_mean": 0.2,
            "kendalltau_std": 0.01,
            "seed": 42,
        },
        {
            "algorithm": run["algo"],
            "N": run["N"],
            "n": run["n"],
            "rts": run["rts"],
            "gamma": run["gamma"],
            "umap_n_neighbors": run["umap_n_neighbors"],
            "nr_simulations": run["nr_simulations"],
            "dim_reduction_level": "sqrt",
            "dims": 3,
            "kendalltau_mean": 0.1,
            "kendalltau_std": 0.02,
            "seed": 42,
        },
    ]


def test_comparison_runs_for_case_labels_collapsed_duplicate_k_rules():
    base_config = {"rts": "vrs", "gamma": 0.5, "nr_simulations": 1000}

    runs = comparison_runs_for_case(base_config, n_inputs=10, n_dmus=10)

    assert runs == [
        {
            "N": 10,
            "n": 10,
            "rts": "vrs",
            "gamma": 0.5,
            "nr_simulations": 1000,
            "algo": "PCA-DEA",
            "umap_n_neighbors": 3,
        },
        {
            "N": 10,
            "n": 10,
            "rts": "vrs",
            "gamma": 0.5,
            "nr_simulations": 1000,
            "algo": "UMAP-DEA",
            "umap_n_neighbors": 3,
            "k_label": "log2(n) = sqrt(n)",
        },
        {
            "N": 10,
            "n": 10,
            "rts": "vrs",
            "gamma": 0.5,
            "nr_simulations": 1000,
            "algo": "UMAP-DEA",
            "umap_n_neighbors": 5,
            "k_label": "n/2",
        },
    ]


def test_comparison_runs_for_case_labels_three_distinct_k_rules():
    base_config = {"rts": "vrs", "gamma": 0.5, "nr_simulations": 1000}

    runs = comparison_runs_for_case(base_config, n_inputs=50, n_dmus=500)

    assert [run["umap_n_neighbors"] for run in runs] == [3, 8, 22, 250]
    assert [run.get("k_label") for run in runs] == [
        None,
        "log2(n)",
        "sqrt(n)",
        "n/2",
    ]


def test_three_run_collapsed_case_plot_saves_file(tmp_path):
    import pandas as pd

    from experiments.compare_four_runs_plot import plot_comparison

    base_config = {"rts": "vrs", "gamma": 0.5, "nr_simulations": 1000}
    runs = comparison_runs_for_case(base_config, n_inputs=10, n_dmus=10)
    df = pd.DataFrame(row for run in runs for row in _summary_rows_for_run(run))

    plot_comparison(
        df,
        runs,
        metric_names=["Kendall"],
        show_std=False,
        output_dir=tmp_path,
        show=False,
    )

    assert len(list(tmp_path.glob("Kendall__bar__*.png"))) == 1


def test_algorithm_column_handles_string_and_boolean_pca_values():
    import pandas as pd

    from experiments.compare_four_runs_data import add_algorithm_column

    df = pd.DataFrame({"pca": [True, False, "True", "False", " true ", " false "]})

    result = add_algorithm_column(df)

    assert result["algorithm"].tolist() == [
        "PCA-DEA",
        "UMAP-DEA",
        "PCA-DEA",
        "UMAP-DEA",
        "PCA-DEA",
        "UMAP-DEA",
    ]


def test_generate_all_plots_skips_completely_missing_cases(tmp_path):
    import pandas as pd

    base_config = {"rts": "vrs", "gamma": 0.5, "nr_simulations": 1000}
    runs = comparison_runs_for_case(base_config, n_inputs=10, n_dmus=10)
    df = pd.DataFrame(row for run in runs for row in _summary_rows_for_run(run))

    generate_all_plots(
        df=df,
        base_config=base_config,
        plots_root=tmp_path,
        metric_names=["Kendall"],
        show_std=False,
        allow_missing=False,
    )

    assert len(list(tmp_path.rglob("Kendall__bar__*.png"))) == 1

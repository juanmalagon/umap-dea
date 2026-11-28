"""Tests for the block-correlated four-run comparison helpers."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from experiments.compare_four_runs_block_corr_data import (  # noqa: E402
    PROJECT_ROOT,
    add_algorithm_column,
    load_data,
)
from experiments.compare_four_runs_config import load_config  # noqa: E402
from experiments.compare_four_runs_plot import plot_comparison  # noqa: E402
from umap_dea.comparison_plot import _scenario_mask  # noqa: E402

CONFIG_PATH = PROJECT_ROOT / "configs" / "compare_four_runs_block_corr_config.json"

SUMMARY_FIELDS = [
    "mae",
    "spearmanr",
    "pearsonr",
    "kendalltau",
    "nr_efficient",
    "prop_efficient",
    "nr_non_nan",
]


def _summary_row(level, dims):
    row = {"dim_reduction_level": level, "dims": dims}
    for metric in SUMMARY_FIELDS:
        row[f"{metric}_mean"] = 0.5
        row[f"{metric}_std"] = 0.1
    row["spearmanr_warning_count"] = 0
    row["kendalltau_warning_count"] = 0
    return row


def _params(**overrides):
    params = {
        "input_correlation": 0.7,
        "block_size": 10,
        "N": 50,
        "n": 50,
        "rts": "vrs",
        "gamma": 0.5,
        "method": "pca_dea",
        "umap_n_neighbors": 3,
        "nr_simulations": 1000,
        "seed": 42,
    }
    params.update(overrides)
    return params


def _write_batch(directory, uuid, params, rows):
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([params]).to_csv(directory / f"params_dict_{uuid}.csv", index=False)
    pd.DataFrame(rows).to_csv(directory / f"summary_df_{uuid}.csv", index=False)
    pd.DataFrame({"iteration": []}).to_csv(directory / f"errors_list_{uuid}.csv", index=False)


def _runs():
    return [
        {
            "algo": algo,
            "N": 50,
            "n": 50,
            "rts": "vrs",
            "gamma": 0.5,
            "umap_n_neighbors": k,
            "nr_simulations": 1000,
        }
        for algo, k in [
            ("PCA-DEA", 3),
            ("UMAP-DEA", 5),
            ("UMAP-DEA", 7),
            ("UMAP-DEA", 25),
        ]
    ]


def _plot_rows():
    rows = []
    for run in _runs():
        for level, dims in [("sqrt", 7), ("ten_percent", 5)]:
            rows.append(
                {
                    "algorithm": run["algo"],
                    "N": run["N"],
                    "n": run["n"],
                    "rts": run["rts"],
                    "gamma": run["gamma"],
                    "umap_n_neighbors": run["umap_n_neighbors"],
                    "nr_simulations": run["nr_simulations"],
                    "dim_reduction_level": level,
                    "dims": dims,
                    "kendalltau_mean": 0.5,
                    "kendalltau_std": 0.1,
                    "seed": 42,
                }
            )
    return pd.DataFrame(rows)


def test_baseline_config_default_is_independent_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert load_config() == load_config(PROJECT_ROOT / "configs" / "compare_four_runs_config.json")


@pytest.mark.parametrize("directory", [PROJECT_ROOT, PROJECT_ROOT / "experiments"])
def test_block_corr_notebook_loads_config_from_project_root(directory, monkeypatch):
    monkeypatch.chdir(directory)
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "experiments"))
    notebook_path = PROJECT_ROOT / "experiments" / "compare_four_runs_block_corr.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    namespace = {}

    for cell in notebook["cells"][1:3]:
        exec("".join(cell["source"]), namespace)

    assert namespace["cfg"] == load_config(CONFIG_PATH)


def test_notebook_simulation_uses_comparison_settings(tmp_path, monkeypatch):
    import subprocess
    import sys

    notebook_path = PROJECT_ROOT / "experiments" / "compare_four_runs_block_corr.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    simulation_cell = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if "RUN_SIMULATIONS = False" in "".join(cell["source"])
    )
    simulation_cell = simulation_cell.replace(
        "RUN_SIMULATIONS = False", "RUN_SIMULATIONS = True", 1
    )
    run_a = {
        "algo": "PCA-DEA",
        "N": 30,
        "n": 25,
        "rts": "crs",
        "gamma": 0.75,
        "nr_simulations": 12,
        "input_correlation": 0.3,
        "block_size": 5,
        "orientation": "input",
        "umap_n_neighbors": 3,
    }
    scenario_keys = (
        "N",
        "n",
        "rts",
        "gamma",
        "nr_simulations",
        "input_correlation",
        "block_size",
        "orientation",
    )
    runs = [
        run_a,
        {**run_a, "algo": "UMAP-DEA", "umap_n_neighbors": 5},
        {**run_a, "algo": "UMAP-DEA", "umap_n_neighbors": 7},
    ]
    captured = {}

    def capture_run(command, check):
        config_path = Path(command[command.index("--config") + 1])
        captured["config"] = json.loads(config_path.read_text(encoding="utf-8"))
        captured["command"] = command
        captured["check"] = check

    monkeypatch.setattr(subprocess, "run", capture_run)
    exec(
        simulation_cell,
        {
            "Path": Path,
            "PROJECT_ROOT": PROJECT_ROOT,
            "sys": sys,
            "RUN_A": run_a,
            "runs": runs,
            "RHO": run_a["input_correlation"],
            "RESULTS_ROOT": tmp_path / "input_results",
        },
    )

    assert {key: captured["config"][key] for key in scenario_keys} == {
        key: run_a[key] for key in scenario_keys
    }
    assert captured["check"] is True
    assert captured["command"][captured["command"].index("--k") + 1 :][:2] == ["5", "7"]
    assert captured["command"][captured["command"].index("--results-root") + 1] == str(
        tmp_path / "input_results"
    )
    assert "--N" not in captured["command"]
    assert "--n" not in captured["command"]
    assert "--nr-simulations" not in captured["command"]


def test_config_resolves_block_corr_runs():
    config = load_config(CONFIG_PATH)

    assert config["run_a"]["algo"] == "PCA-DEA"
    assert [config[key]["umap_n_neighbors"] for key in ("run_a", "run_b", "run_c", "run_d")] == [
        3,
        5,
        7,
        25,
    ]
    assert {config[key]["input_correlation"] for key in ("run_a", "run_b", "run_c", "run_d")} == {
        0.7
    }
    assert config["show_std"] is False


def test_add_algorithm_column_supports_method_and_pca_flag():
    by_method = add_algorithm_column(pd.DataFrame({"method": ["pca_dea", "umap_dea", "PCA-DEA"]}))
    assert by_method["algorithm"].tolist() == ["PCA-DEA", "UMAP-DEA", "PCA-DEA"]

    by_flag = add_algorithm_column(pd.DataFrame({"pca": [True, False]}))
    assert by_flag["algorithm"].tolist() == ["PCA-DEA", "UMAP-DEA"]

    with pytest.raises(ValueError, match="Could not determine algorithm"):
        add_algorithm_column(pd.DataFrame({"method": ["svm"]}))


def test_add_algorithm_column_uses_label_precedence_and_numeric_fallback():
    df = pd.DataFrame(
        {
            "method": ["pca_dea", "unknown", None, None],
            "algorithm": ["UMAP-DEA", " PCA_DEA ", "unknown", None],
            "pca": [False, False, 1, 0],
        },
        index=[4, 3, 2, 1],
    )
    original = df.copy()

    result = add_algorithm_column(df)

    assert result["algorithm"].tolist() == ["PCA-DEA", "PCA-DEA", "PCA-DEA", "UMAP-DEA"]
    pd.testing.assert_frame_equal(df, original)


def test_add_algorithm_column_accepts_numeric_flags_and_rejects_unknown():
    df = pd.DataFrame({"pca": [1.0, 0.0, "1", "0"]})
    assert add_algorithm_column(df)["algorithm"].tolist() == [
        "PCA-DEA",
        "UMAP-DEA",
        "PCA-DEA",
        "UMAP-DEA",
    ]

    with pytest.raises(ValueError, match="Could not determine algorithm"):
        add_algorithm_column(pd.DataFrame({"pca": ["unknown"]}))


def test_baseline_algorithm_column_preserves_invalid_flag_behavior():
    from umap_dea.comparison_data import add_algorithm_column as baseline_add_algorithm_column

    df = pd.DataFrame({"pca": [True, False, 1, None]})
    result = baseline_add_algorithm_column(df)

    assert result["algorithm"].iloc[:2].tolist() == ["PCA-DEA", "UMAP-DEA"]
    assert result["algorithm"].iloc[2:].isna().all()
    assert "algorithm" not in df


def test_load_data_pairs_batches_and_filters_rho_and_block_size(tmp_path):
    rows = [_summary_row("sqrt", 7), _summary_row("ten_percent", 5)]
    _write_batch(tmp_path / "a", "u1", _params(input_correlation=0.7), rows)
    _write_batch(
        tmp_path / "b",
        "u2",
        _params(input_correlation=0.7, method="umap_dea", umap_n_neighbors=5),
        rows,
    )
    _write_batch(tmp_path / "c", "u3", _params(input_correlation=0.4), rows)
    _write_batch(tmp_path / "d", "u4", _params(block_size=5), rows)

    df = load_data(tmp_path, input_correlation=0.7, block_size=10, quiet=True)

    assert len(df) == 4
    assert set(df["algorithm"]) == {"PCA-DEA", "UMAP-DEA"}
    assert df["input_correlation"].eq(0.7).all()
    assert df["block_size"].eq(10).all()


def test_load_data_accepts_pooled_csv(tmp_path):
    pooled = tmp_path / "all_results.csv"
    pd.DataFrame(
        [
            {
                "method": "pca_dea",
                "input_correlation": 0.7,
                "dim_reduction_level": "sqrt",
                "dims": 7,
            }
        ]
    ).to_csv(pooled, index=False)

    df = load_data(pooled, quiet=True)

    assert df["algorithm"].tolist() == ["PCA-DEA"]


def test_pooled_csv_can_be_plotted_without_batch_fields(tmp_path):
    pooled = _plot_rows()
    pooled["method"] = pooled["algorithm"].map({"PCA-DEA": "pca_dea", "UMAP-DEA": "umap_dea"})
    pooled["input_correlation"] = 0.7
    pooled["block_size"] = 10
    pooled["n_reps"] = 1000
    pooled["n_batches"] = 1
    pooled = pooled.drop(columns=["algorithm", "nr_simulations", "seed"])
    pooled_path = tmp_path / "all_results.csv"
    pooled.to_csv(pooled_path, index=False)

    df = load_data(pooled_path, input_correlation=0.7, block_size=10, quiet=True)
    plot_comparison(
        df,
        _runs(),
        metric_names="Kendall",
        show_std=False,
        output_dir=tmp_path,
        show=False,
    )

    expected_plot = (
        "Kendall__bar__A_PCA-DEA_B_UMAP-DEA_k5_C_UMAP-DEA_k7_D_UMAP-DEA_k25__N50_n50.png"
    )
    assert (tmp_path / expected_plot).exists()


def test_load_data_raises_for_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError, match="Block-correlated results not found"):
        load_data(tmp_path / "does-not-exist", quiet=True)


def test_plot_appends_title_note_and_filename_suffix(tmp_path):
    plot_comparison(
        _plot_rows(),
        _runs(),
        metric_names=["Kendall"],
        show_std=False,
        output_dir=tmp_path,
        show=False,
        title_note="rho = 0.70",
        filename_suffix="__rho_0p70",
    )

    expected = (
        "Kendall__bar__A_PCA-DEA_B_UMAP-DEA_k5_C_UMAP-DEA_k7_D_UMAP-DEA_k25"
        "__N50_n50__rho_0p70.png"
    )
    assert (tmp_path / expected).exists()


def test_plot_three_runs_with_different_dimensions(tmp_path):
    runs = _runs()[:3]
    runs[1] = {**runs[1], "N": 60, "n": 60}
    runs[2] = {**runs[2], "N": 70, "n": 70}
    rows = [
        {
            "algorithm": run["algo"],
            "N": run["N"],
            "n": run["n"],
            "rts": run["rts"],
            "gamma": run["gamma"],
            "umap_n_neighbors": run["umap_n_neighbors"],
            "nr_simulations": run["nr_simulations"],
            "dim_reduction_level": "sqrt",
            "dims": 7,
            "mae_mean": 0.1,
            "mae_std": 0.01,
            "seed": 1,
        }
        for run in runs
    ]

    plot_comparison(
        pd.DataFrame(rows),
        runs,
        metric_names="MAE",
        output_dir=tmp_path,
        show=False,
    )

    expected = "MAE__bar__A_PCA-DEA_B_UMAP-DEA_k5_C_UMAP-DEA_k7" "__N_A50_B60_C70_n_A50_B60_C70.png"
    assert (tmp_path / expected).exists()


def test_plot_requires_explicit_scenario_when_results_mix_settings():
    df = _plot_rows()
    df["sigma_u"] = 0.1
    alternate = df.copy()
    alternate["sigma_u"] = 0.2
    df = pd.concat([df, alternate], ignore_index=True)

    with pytest.raises(ValueError, match="multiple values for sigma_u"):
        plot_comparison(df, _runs(), metric_names="Kendall", show=False)

    selected_run = {**_runs()[0], "sigma_u": 0.1}
    selected = df[_scenario_mask(df, selected_run)]
    assert selected["sigma_u"].eq(0.1).all()
    assert len(selected) == len(df) // 2

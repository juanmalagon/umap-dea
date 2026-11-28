import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import run_all_experiments
from scripts.run_all_experiments import (
    EXPERIMENT_CASES,
    build_experiment_configs,
    k_options_for_n,
    results_dir_for,
)


def test_cli_uses_project_default_config(tmp_path, monkeypatch):
    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_all_experiments.py", "--orientation", "output"])
    monkeypatch.setattr(
        run_all_experiments,
        "run_all_experiments",
        lambda config, orientation, results_root, verbose: calls.append((config, orientation)),
    )

    run_all_experiments.main()

    expected = json.loads(
        (Path(__file__).resolve().parent.parent / "configs" / "config.json").read_text()
    )
    assert calls == [(expected, "output")]


@pytest.mark.parametrize("fail", [False, True])
def test_experiment_preserves_existing_config_and_cleans_up(tmp_path, monkeypatch, fail):
    config = {
        "N": 10,
        "n": 25,
        "pca": False,
        "gamma": 0.5,
        "nr_simulations": 1,
        "umap_n_neighbors": 5,
    }
    results_dir = results_dir_for(config, tmp_path)
    results_dir.mkdir(parents=True)
    existing = results_dir / "run_config.json"
    existing.write_text("existing configuration")
    temporary_paths = []

    def run_simulation(command, *, check):
        path = Path(command[command.index("--config") + 1])
        temporary_paths.append(path)
        assert json.loads(path.read_text()) == config
        if fail:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(run_all_experiments, "build_experiment_configs", lambda *_: [config])
    monkeypatch.setattr(run_all_experiments.subprocess, "run", run_simulation)
    if fail:
        with pytest.raises(subprocess.CalledProcessError):
            run_all_experiments.run_all_experiments(config, "input", tmp_path, False)
    else:
        run_all_experiments.run_all_experiments(config, "input", tmp_path, False)

    assert existing.read_text() == "existing configuration"
    assert temporary_paths[0] != existing
    assert not temporary_paths[0].exists()


def test_experiment_runs_with_temporary_config_outside_checkout(
    tmp_path, monkeypatch, valid_config_dict
):
    config = valid_config_dict | {"n": 20, "nr_simulations": 1, "pca": True}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_all_experiments, "build_experiment_configs", lambda *_: [config])

    run_all_experiments.run_all_experiments(config, "input", tmp_path, False)

    results_dir = results_dir_for(config, tmp_path)
    for prefix in ("params_dict", "evaluation_df", "summary_df", "errors_list"):
        assert len(list(results_dir.glob(f"{prefix}_*.csv"))) == 1


def test_build_experiment_configs_covers_each_pca_and_umap_case():
    base_config = {
        "N": 1,
        "n": 1,
        "orientation": "input",
        "pca": False,
        "umap_n_neighbors": 1,
    }

    configs = build_experiment_configs(base_config, "output")

    expected_count = len(EXPERIMENT_CASES) + sum(
        len(neighborhood_values) for _, _, neighborhood_values in EXPERIMENT_CASES
    )
    assert len(configs) == expected_count == 62
    assert {config["orientation"] for config in configs} == {"output"}
    assert sum(config["pca"] for config in configs) == len(EXPERIMENT_CASES)
    assert all(config["umap_n_neighbors"] < config["n"] for config in configs if not config["pca"])


def test_results_dir_for_matches_existing_result_layout(tmp_path):
    config = {
        "N": 10,
        "n": 25,
        "pca": False,
        "gamma": 0.5,
        "nr_simulations": 1000,
        "umap_n_neighbors": 12,
    }

    path = results_dir_for(config, tmp_path)

    assert (
        path == tmp_path / "nr_sim_1000" / "gamma_0p5" / "umap_dea" / "N_010" / "n_0025" / "k_012"
    )


def test_k_options_use_log2_sqrt_and_half_with_duplicates_collapsed():
    assert k_options_for_n(10) == [
        (3, "log2(n) = sqrt(n)"),
        (5, "n/2"),
    ]
    assert k_options_for_n(500) == [
        (8, "log2(n)"),
        (22, "sqrt(n)"),
        (250, "n/2"),
    ]


def test_k_options_match_historical_experiment_matrix():
    for _n_inputs, n_dmus, historical_k_values in EXPERIMENT_CASES:
        derived_k_values = tuple(k for k, _label in k_options_for_n(n_dmus))
        assert derived_k_values == historical_k_values

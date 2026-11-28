import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts.run_grid_search import main, run_grid_search


@pytest.mark.parametrize("fail", [False, True])
def test_grid_search_preserves_existing_config_and_cleans_up(tmp_path, monkeypatch, fail):
    base_config = tmp_path / "base.json"
    base_config.write_text(json.dumps({"N": 1}))
    output_dir = tmp_path / "results"
    output_dir.mkdir()
    existing = output_dir / "temp_config_0.json"
    existing.write_text("existing configuration")
    temporary_paths = []

    def run_simulation(command, *, check):
        path = Path(command[command.index("--config") + 1])
        temporary_paths.append(path)
        assert json.loads(path.read_text()) == {"N": 2}
        if fail:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr("scripts.run_grid_search.subprocess.run", run_simulation)
    if fail:
        with pytest.raises(subprocess.CalledProcessError):
            run_grid_search({"N": [2]}, str(base_config), str(output_dir))
    else:
        run_grid_search({"N": [2]}, str(base_config), str(output_dir))

    assert existing.read_text() == "existing configuration"
    assert temporary_paths[0] != existing
    assert not temporary_paths[0].exists()


def test_overlapping_grid_searches_use_independent_configs(tmp_path, monkeypatch):
    base_config = tmp_path / "base.json"
    base_config.write_text(json.dumps({"N": 1}))
    output_dir = tmp_path / "results"
    seen_paths = []

    def run_simulation(command, *, check):
        path = Path(command[command.index("--config") + 1])
        seen_paths.append(path)
        config = json.loads(path.read_text())
        if config["N"] == 2:
            run_grid_search({"N": [3]}, str(base_config), str(output_dir))
            assert json.loads(path.read_text()) == {"N": 2}

    monkeypatch.setattr("scripts.run_grid_search.subprocess.run", run_simulation)

    run_grid_search({"N": [2]}, str(base_config), str(output_dir))

    assert len(set(seen_paths)) == 2
    assert all(not path.exists() for path in seen_paths)


@pytest.mark.parametrize("results_dir", [None, "custom-results"])
def test_grid_search_writes_simulation_results_to_grid_directory(
    tmp_path, monkeypatch, results_dir
):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"N": 1, "n": 10}))
    output_dir = Path(results_dir or "results_grid_search")
    seen_configs = []

    def run_simulation(command, *, check):
        assert check is True
        config = Path(command[command.index("--config") + 1])
        seen_configs.append(json.loads(config.read_text()))
        destination = Path(command[command.index("--results-dir") + 1])
        (destination / f"result_{len(seen_configs)}.csv").write_text("result\n")

    monkeypatch.setattr("scripts.run_grid_search.subprocess.run", run_simulation)
    kwargs = {"base_config": str(config_path)}
    if results_dir is not None:
        kwargs["results_base_dir"] = results_dir

    configs = run_grid_search({"N": [2, 3]}, **kwargs)

    assert configs == seen_configs == [{"N": 2, "n": 10}, {"N": 3, "n": 10}]
    assert sorted(path.name for path in output_dir.iterdir()) == [
        "result_1.csv",
        "result_2.csv",
    ]


def test_cli_accepts_config_and_output_paths_outside_repository(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "study.json"
    config_path.write_text(json.dumps({"N": 1, "n": 10}))
    output_dir = tmp_path / "outputs"
    seen_configs = []

    def run_simulation(command, *, check):
        assert check is True
        config = Path(command[command.index("--config") + 1])
        seen_configs.append(json.loads(config.read_text()))
        destination = Path(command[command.index("--results-dir") + 1])
        assert destination == output_dir
        (destination / "result.csv").write_text("result\n")

    monkeypatch.setattr("scripts.run_grid_search.subprocess.run", run_simulation)

    main(
        [
            "--config",
            str(config_path),
            "--results-dir",
            str(output_dir),
            "--param-grid",
            '{"N": [2]}',
        ]
    )

    assert seen_configs == [{"N": 2, "n": 10}]
    assert (output_dir / "result.csv").is_file()


def test_cli_preserves_default_paths_and_grid(monkeypatch):
    calls = []

    def run_grid(param_grid, **kwargs):
        calls.append((param_grid, kwargs))

    monkeypatch.setattr("scripts.run_grid_search.run_grid_search", run_grid)

    main([])

    assert calls == [
        (
            {"N": [20, 50, 100, 200], "n": [20, 50, 100, 200]},
            {
                "base_config": "configs/config.json",
                "results_base_dir": "results_grid_search",
                "verbose": False,
            },
        )
    ]


def test_cli_reads_default_config_from_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "configs" / "config.json"
    config_path.parent.mkdir()
    config_path.write_text(json.dumps({"N": 1}))
    seen_configs = []

    def run_simulation(command, *, check):
        config = Path(command[command.index("--config") + 1])
        seen_configs.append(json.loads(config.read_text()))

    monkeypatch.setattr("scripts.run_grid_search.subprocess.run", run_simulation)

    main(["--param-grid", '{"N": [2]}'])

    assert seen_configs == [{"N": 2}]


def test_module_cli_runs_outside_checkout_with_explicit_paths(tmp_path):
    config_path = tmp_path / "study.json"
    config_path.write_text(
        json.dumps(
            {
                "N": 10,
                "M": 1,
                "n": 20,
                "alpha_1": 0.25,
                "gamma": 1.0,
                "sigma_u": 0.1,
                "nr_simulations": 1,
                "pca": True,
            }
        )
    )
    output_dir = tmp_path / "outputs"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_grid_search",
            "--config",
            str(config_path),
            "--results-dir",
            str(output_dir),
            "--param-grid",
            '{"N": [10]}',
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )

    for prefix in ("params_dict", "evaluation_df", "summary_df", "errors_list"):
        assert len(list(output_dir.glob(f"{prefix}_*.csv"))) == 1, completed.stderr


def test_grid_search_fails_when_all_iterations_fail(tmp_path):
    config_path = tmp_path / "study.json"
    config_path.write_text(
        json.dumps(
            {
                "N": 10,
                "M": 1,
                "n": 20,
                "alpha_1": 0.25,
                "gamma": -1.0,
                "sigma_u": 0.1,
                "nr_simulations": 1,
                "pca": True,
            }
        )
    )
    output_dir = tmp_path / "outputs"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_grid_search",
            "--config",
            str(config_path),
            "--results-dir",
            str(output_dir),
            "--param-grid",
            '{"N": [10]}',
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "No successful evaluations" in completed.stderr
    errors_files = list(output_dir.glob("errors_list_*.csv"))
    assert len(errors_files) == 1
    assert pd.read_csv(errors_files[0])["iteration"].tolist() == [0]
    assert len(list(output_dir.glob("params_dict_*.csv"))) == 1
    assert not list(output_dir.glob("evaluation_df_*.csv"))
    assert not list(output_dir.glob("summary_df_*.csv"))
    assert not list(output_dir.glob("temp_config_*.json"))

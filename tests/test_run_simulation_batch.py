import json
import os
import runpy
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from scripts import run_simulation


def test_cli_reads_project_default_config_from_outside_checkout(tmp_path, monkeypatch):
    project_root = Path(__file__).resolve().parent.parent
    expected = project_root / "configs" / "config.json"

    class ConfigRead(Exception):
        pass

    def capture_config(handle):
        assert Path(handle.name) == expected
        raise ConfigRead

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_simulation.py"])
    monkeypatch.setattr(json, "load", capture_config)
    with pytest.raises(ConfigRead):
        runpy.run_path(str(project_root / "scripts" / "run_simulation.py"), run_name="__main__")


@pytest.mark.parametrize(
    ("count", "error"),
    [(0, ValueError), (-1, ValueError), (1.5, TypeError), ("2", TypeError), (True, TypeError)],
)
def test_batch_rejects_invalid_simulation_count_before_writing(
    tmp_path, valid_config_dict, count, error
):
    with pytest.raises(error, match="nr_simulations must be a positive integer"):
        run_simulation.wrapper_function(
            valid_config_dict | {"nr_simulations": count}, str(tmp_path)
        )

    assert not list(tmp_path.iterdir())


def test_cli_rejects_invalid_simulation_count_before_creating_output(tmp_path, valid_config_dict):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(valid_config_dict | {"nr_simulations": 0}))
    output_dir = tmp_path / "outputs"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_simulation",
            "--config",
            str(config_path),
            "--results-dir",
            str(output_dir),
        ],
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "nr_simulations must be a positive integer" in completed.stderr
    assert not output_dir.exists()


@pytest.mark.parametrize(
    "overrides",
    [{}, {"OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "4"}],
)
def test_thread_defaults_are_set_before_numpy_import(overrides):
    variables = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
    env = os.environ.copy()
    for variable in variables:
        env.pop(variable, None)
    env.update(overrides)

    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import builtins
import json
import os

variables = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
original_import = builtins.__import__
at_numpy_import = None

def observe_import(name, *args, **kwargs):
    global at_numpy_import
    if name == "numpy" and at_numpy_import is None:
        at_numpy_import = {name: os.environ.get(name) for name in variables}
    return original_import(name, *args, **kwargs)

builtins.__import__ = observe_import
import scripts.run_simulation
print(json.dumps({"at_import": at_numpy_import,
                  "after_import": {name: os.environ.get(name) for name in variables}}))
""",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    expected = {name: overrides.get(name, "1") for name in variables}
    assert json.loads(completed.stdout) == {"at_import": expected, "after_import": expected}


def test_batch_keeps_successful_results_when_some_iterations_fail(
    tmp_path, monkeypatch, valid_config_dict
):
    evaluation = pd.DataFrame(
        [
            {
                "dim_reduction_level": "original",
                "dims": 10,
                "iteration": 0,
                "mae": 0.1,
                "spearmanr": 0.8,
                "pearsonr": 0.8,
                "kendalltau": 0.8,
                "nr_efficient": 1,
                "prop_efficient": 0.05,
                "nr_non_nan": 20,
                "spearmanr_warning": False,
                "kendalltau_warning": False,
            }
        ]
    )
    pool = Mock()
    pool.imap_unordered.return_value = [
        {"evaluation_df": evaluation, "error": None, "iteration": 0},
        {"evaluation_df": None, "error": "failed", "iteration": 1},
    ]
    monkeypatch.setattr(run_simulation, "Pool", lambda processes: nullcontext(pool))
    monkeypatch.setattr(run_simulation, "cpu_count", lambda: 2)

    run_simulation.wrapper_function(valid_config_dict | {"nr_simulations": 2}, str(tmp_path))

    assert pd.read_csv(next(tmp_path.glob("errors_list_*.csv")))["iteration"].tolist() == [1]
    assert pd.read_csv(next(tmp_path.glob("evaluation_df_*.csv")))["iteration"].tolist() == [0]
    assert len(pd.read_csv(next(tmp_path.glob("summary_df_*.csv")))) == 1


@pytest.mark.parametrize(
    ("cpus", "iterations", "expected_workers"),
    [(8, 1, [1]), (8, 201, [7, 1]), (256, 201, [200, 1]), (1, 2, [1])],
)
def test_batch_workers_do_not_exceed_available_iterations(
    tmp_path, monkeypatch, valid_config_dict, cpus, iterations, expected_workers
):
    workers = []
    batch_sizes = []
    evaluation = pd.DataFrame(
        [
            {
                "dim_reduction_level": "original",
                "dims": 10,
                "mae": 0.1,
                "spearmanr": 0.8,
                "pearsonr": 0.8,
                "kendalltau": 0.8,
                "nr_efficient": 1,
                "prop_efficient": 0.05,
                "nr_non_nan": 20,
                "spearmanr_warning": False,
                "kendalltau_warning": False,
            }
        ]
    )

    def create_pool(processes):
        workers.append(processes)
        pool = Mock()

        def run_batch(_function, args):
            batch_sizes.append(len(args))
            return [{"evaluation_df": evaluation, "error": None, "iteration": args[0][1]}]

        pool.imap_unordered.side_effect = run_batch
        return nullcontext(pool)

    monkeypatch.setattr(run_simulation, "Pool", create_pool)
    monkeypatch.setattr(run_simulation, "cpu_count", lambda: cpus)

    run_simulation.wrapper_function(
        valid_config_dict | {"nr_simulations": iterations}, str(tmp_path)
    )

    assert workers == expected_workers
    assert sum(batch_sizes) == iterations


def test_batch_results_are_reproducible_across_worker_counts(
    tmp_path, monkeypatch, valid_config_dict
):
    params = valid_config_dict | {"n": 20, "nr_simulations": 2, "pca": True}
    evaluations = []
    for cpus in (2, 8):
        output_dir = tmp_path / str(cpus)
        output_dir.mkdir()
        monkeypatch.setattr(run_simulation, "cpu_count", lambda: cpus)
        run_simulation.wrapper_function(params, str(output_dir))
        evaluation = pd.read_csv(next(output_dir.glob("evaluation_df_*.csv")))
        evaluations.append(
            evaluation.sort_values(["iteration", "dim_reduction_level"]).reset_index(drop=True)
        )

    pd.testing.assert_frame_equal(evaluations[0], evaluations[1])

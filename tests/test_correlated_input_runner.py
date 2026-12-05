import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.run_correlated_input_experiment import (
    SUMMARY_COLUMNS,
    build_run_matrix,
    copula_seed,
    load_config,
    main,
    results_dir_for,
    run_one_iteration,
    wrapper_function,
)
from scripts.run_simulation import run_simulation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "config_block_corr.json"


@pytest.fixture
def base_config():
    """Focal configuration reduced to ten inputs so tests stay fast."""
    return load_config(CONFIG_PATH, n_inputs=10)


def test_dry_run_uses_project_default_config(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    assert main(["--dry-run", "--rho", "0.7", "--n", "50", "--methods", "pca"]) == 0
    assert "pca_dea" in capsys.readouterr().out


def _write_config(tmp_path, **overrides):
    """Write a temporary configuration file with the given overrides."""
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config.update(overrides)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


class TestLoadConfig:
    """Test configuration loading and validation."""

    def test_loads_the_focal_setting(self):
        """The shipped configuration matches the study design."""
        config = load_config(CONFIG_PATH)
        assert config["N"] == 50
        assert config["block_size"] == 10
        assert config["orientation"] == "output"
        assert config["rts"] == "vrs"
        assert config["alpha_1"] == pytest.approx(0.25)
        assert config["preserve_global_stream"] is True

    def test_resolves_one_over_n(self, tmp_path):
        """The '1/N' shorthand follows the configured number of inputs."""
        path = _write_config(tmp_path, alpha_1="1/N")
        assert load_config(path)["alpha_1"] == pytest.approx(1 / 50)
        assert load_config(path, n_inputs=10)["alpha_1"] == pytest.approx(0.1)

    def test_n_inputs_override_is_applied_before_alpha(self, tmp_path):
        """Overriding N also moves the resolved alpha_1."""
        path = _write_config(tmp_path, alpha_1="1/N")
        config = load_config(path, n_inputs=25)
        assert config["N"] == 25
        assert config["alpha_1"] == pytest.approx(0.04)

    def test_rejects_unsupported_alpha_expression(self, tmp_path):
        """Only '1/N' is understood as a string."""
        with pytest.raises(ValueError):
            load_config(_write_config(tmp_path, alpha_1="1/M"))

    def test_rejects_missing_key(self, tmp_path):
        """Every documented key is required."""
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        del config["gamma"]
        path = tmp_path / "broken.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(path)

    @pytest.mark.parametrize("block_size", [0, 11, 50])
    def test_rejects_invalid_block_size(self, tmp_path, block_size):
        """Blocks must hold between one and ten free inputs."""
        with pytest.raises(ValueError):
            load_config(_write_config(tmp_path, block_size=block_size))

    @pytest.mark.parametrize("rho", [-0.1, 1.0, 1.5])
    def test_rejects_invalid_correlation(self, tmp_path, rho):
        """The target correlation must live in [0, 1)."""
        with pytest.raises(ValueError):
            load_config(_write_config(tmp_path, input_correlation=rho))

    def test_rejects_unknown_orientation(self, tmp_path):
        """Only the two DEA orientations are supported."""
        with pytest.raises(ValueError):
            load_config(_write_config(tmp_path, orientation="sideways"))

    def test_rejects_multiple_outputs(self, tmp_path):
        with pytest.raises(ValueError, match="M must be 1"):
            load_config(_write_config(tmp_path, M=2))

    @pytest.mark.parametrize("value", [0, -1, 1.5, True])
    def test_rejects_invalid_replication_count(self, tmp_path, value):
        with pytest.raises((TypeError, ValueError), match="positive integer"):
            load_config(_write_config(tmp_path, nr_simulations=value))


class TestBuildRunMatrix:
    """Test the expansion of the configuration into batches."""

    def test_pca_only(self, base_config):
        """One PCA batch per (rho, n) pair."""
        runs = build_run_matrix(base_config, [0.4, 0.7], [50, 125], methods=("pca",))
        assert len(runs) == 4
        assert {run["method"] for run in runs} == {"pca_dea"}
        assert {run["rho_latent"] for run in runs} == pytest.approx([0.415823, 0.716736])
        assert all(run["k_label"] == "not applicable" for run in runs)

    def test_umap_uses_the_paper_grid(self, base_config):
        """n=50 yields the log2/sqrt/n-over-2 neighborhood sizes."""
        runs = build_run_matrix(base_config, [0.4], [50], methods=("umap",))
        assert [run["umap_n_neighbors"] for run in runs] == [5, 7, 25]
        assert [run["k_label"] for run in runs] == ["log2(n)", "sqrt(n)", "n/2"]

    def test_custom_k_is_labelled_custom(self, base_config):
        """A neighborhood size off the grid is marked as custom."""
        runs = build_run_matrix(base_config, [0.4], [50], k_values=[9], methods=("umap",))
        assert len(runs) == 1
        assert runs[0]["k_label"] == "custom"

    def test_both_methods(self, base_config):
        """Both methods share the same data for a given (rho, n)."""
        runs = build_run_matrix(base_config, [0.4], [50])
        assert {run["method"] for run in runs} == {"pca_dea", "umap_dea"}
        assert len(runs) == 1 + 3

    def test_rejects_k_at_least_n(self, base_config):
        """UMAP needs fewer neighbors than observations."""
        with pytest.raises(ValueError):
            build_run_matrix(base_config, [0.4], [50], k_values=[50], methods=("umap",))

    def test_rejects_unknown_method(self, base_config):
        """Only pca and umap exist."""
        with pytest.raises(ValueError):
            build_run_matrix(base_config, [0.4], [50], methods=("isomap",))

    def test_rejects_empty_inputs(self, base_config):
        """Empty selections are rejected instead of silently producing nothing."""
        with pytest.raises(ValueError):
            build_run_matrix(base_config, [], [50])
        with pytest.raises(ValueError):
            build_run_matrix(base_config, [0.4], [])


class TestResultsDir:
    """Test the output layout."""

    def test_layout(self, base_config):
        """The directory encodes the whole batch definition."""
        run = build_run_matrix(base_config, [0.4], [50], methods=("umap",))[0]
        path = results_dir_for(run, "/tmp/root")
        assert path.as_posix().endswith(
            "rho_0p40/nr_sim_1000/gamma_0p5/umap_dea/N_010/n_0050/k_005"
        )

    def test_rho_is_tagged_without_a_dot(self, base_config):
        """A decimal point would break the directory name."""
        run = build_run_matrix(base_config, [0.7], [10], methods=("pca",))[0]
        assert "rho_0p70" in results_dir_for(run, "/tmp/root").as_posix()


class TestCopulaSeed:
    """Test the fairness contract between PCA and UMAP."""

    def test_is_stable(self):
        """The same inputs always give the same seed sequence."""
        first = copula_seed(42, 3, 0.4).generate_state(4)
        second = copula_seed(42, 3, 0.4).generate_state(4)
        np.testing.assert_array_equal(first, second)

    def test_varies_with_every_component(self):
        """Seed, iteration and rho all matter."""
        base = copula_seed(42, 3, 0.4).generate_state(4)
        assert not np.array_equal(base, copula_seed(43, 3, 0.4).generate_state(4))
        assert not np.array_equal(base, copula_seed(42, 4, 0.4).generate_state(4))
        assert not np.array_equal(base, copula_seed(42, 3, 0.7).generate_state(4))

    def test_pca_and_umap_share_the_same_inputs(self, base_config):
        """Both methods see an identical matrix for a given iteration."""
        runs = build_run_matrix(base_config, [0.4], [10], k_values=[3])
        pca_run = next(run for run in runs if run["method"] == "pca_dea")
        umap_run = next(run for run in runs if run["method"] == "umap_dea")

        _, pca_diag = run_one_iteration(pca_run, 0)
        _, umap_diag = run_one_iteration(umap_run, 0)

        for key, value in pca_diag.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                np.testing.assert_allclose(value, umap_diag[key], equal_nan=True)


class TestIterationContract:
    """Test that one iteration stays schema-compatible with the baseline."""

    def test_columns_match_the_baseline(self, base_config):
        """The evaluation frame has exactly the baseline columns."""
        run = build_run_matrix(base_config, [0.4], [20], methods=("pca",))[0]
        evaluation_df, _ = run_one_iteration(run, 0)

        params = {
            "N": 10,
            "M": 1,
            "n": 20,
            "alpha_1": 0.25,
            "gamma": 0.5,
            "sigma_u": 0.1,
            "rts": "vrs",
            "orientation": "output",
            "seed": 42,
            "pca": True,
            "umap_n_neighbors": 3,
            "umap_min_dist": 0.1,
            "umap_metric": "euclidean",
        }
        baseline_df = run_simulation(params)

        assert list(evaluation_df.columns) == list(baseline_df.columns)
        assert len(evaluation_df) == len(baseline_df) == 5

    def test_diagnostics_are_reported(self, base_config):
        """Each iteration reports the realized correlation structure."""
        run = build_run_matrix(base_config, [0.7], [200], methods=("pca",))[0]
        _, diagnostics = run_one_iteration(run, 0)

        assert diagnostics["rho"] == pytest.approx(0.7)
        assert diagnostics["rho_latent"] == pytest.approx(0.716736, rel=1e-6)
        assert diagnostics["n_within_pairs"] == 36
        assert 0.6 < diagnostics["within_block_mean"] < 0.8
        assert diagnostics["method"] == "pca_dea"


class TestWrapperFunction:
    """End-to-end smoke test of the batch writer."""

    def test_direct_entry_points_reject_multiple_outputs(self, base_config, tmp_path):
        run = build_run_matrix(base_config, [0.4], [10], methods=("pca",))[0] | {"M": 2}
        with pytest.raises(ValueError, match="M must be 1"):
            run_one_iteration(run, 0)
        with pytest.raises(ValueError, match="M must be 1"):
            wrapper_function(run, tmp_path, max_workers=1)
        assert not list(tmp_path.iterdir())

    def test_writes_the_expected_outputs(self, base_config, tmp_path):
        """Five CSVs plus the run configuration are produced."""
        run = base_config | {"nr_simulations": 2, "n": 10}
        run = build_run_matrix(run, [0.4], [10], methods=("pca",))[0]

        result = wrapper_function(run, tmp_path, max_workers=1)

        assert result["n_errors"] == 0
        assert len(list(tmp_path.glob("params_dict_*.csv"))) == 1
        assert len(list(tmp_path.glob("evaluation_df_*.csv"))) == 1
        assert len(list(tmp_path.glob("summary_df_*.csv"))) == 1
        assert len(list(tmp_path.glob("errors_list_*.csv"))) == 1
        assert len(list(tmp_path.glob("corr_diagnostics_*.csv"))) == 1
        assert (tmp_path / "run_config.json").exists()

        evaluation_df = pd.read_csv(result["evaluation_path"])
        assert len(evaluation_df) == 10  # 5 embedding levels x 2 replications
        assert set(evaluation_df["iteration"]) == {0, 1}

        summary_df = pd.read_csv(result["summary_path"])
        assert list(summary_df.columns) == SUMMARY_COLUMNS
        assert len(summary_df) == 5

        diagnostics_df = pd.read_csv(result["diagnostics_path"])
        assert len(diagnostics_df) == 2
        assert set(diagnostics_df["rho"]) == {0.4}

    def test_repeated_runs_are_row_identical(self, base_config, tmp_path):
        """Reproducibility: same inputs, same rows (apart from file order)."""
        run = base_config | {"nr_simulations": 2, "n": 10}
        run = build_run_matrix(run, [0.4], [10], methods=("pca",))[0]

        first = wrapper_function(run, tmp_path / "a", max_workers=1)
        second = wrapper_function(run, tmp_path / "b", max_workers=1)

        left = pd.read_csv(first["evaluation_path"]).sort_values(
            ["iteration", "dim_reduction_level", "dims"]
        )
        right = pd.read_csv(second["evaluation_path"]).sort_values(
            ["iteration", "dim_reduction_level", "dims"]
        )
        pd.testing.assert_frame_equal(left.reset_index(drop=True), right.reset_index(drop=True))

    def test_all_failed_iterations_raise_after_writing_errors(
        self, base_config, tmp_path, monkeypatch
    ):
        from scripts import run_correlated_input_experiment

        run = build_run_matrix(base_config | {"nr_simulations": 2}, [0.4], [10], methods=("pca",))[
            0
        ]
        monkeypatch.setattr(
            run_correlated_input_experiment,
            "run_simulation_wrapper",
            lambda args: {"error": "failed", "iteration": args[1]},
        )

        with pytest.raises(RuntimeError, match="all 2 iterations failed"):
            wrapper_function(run, tmp_path, max_workers=1)
        assert len(pd.read_csv(next(tmp_path.glob("errors_list_*.csv")))) == 2
        assert not list(tmp_path.glob("summary_df_*.csv"))

    def test_cli_rejects_zero_replications(self, tmp_path):
        with pytest.raises(ValueError, match="positive integer"):
            main(["--nr-simulations", "0", "--results-root", str(tmp_path)])
        assert not list(tmp_path.iterdir())

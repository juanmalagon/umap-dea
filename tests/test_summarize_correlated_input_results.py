import numpy as np
import pandas as pd
import pytest

from scripts.summarize_correlated_input_results import (
    AGGREGATE_COLUMNS,
    MANUSCRIPT_COLUMNS,
    aggregate,
    build_manuscript_table,
    load_batches,
    main,
    summarise_diagnostics,
    summarize,
)

SUMMARY_FIELDS = {
    "mae",
    "spearmanr",
    "pearsonr",
    "kendalltau",
    "nr_efficient",
    "prop_efficient",
    "nr_non_nan",
}


def _summary_row(level="half", dims=5, **overrides):
    """Build one row shaped like ``summary_df_<uuid>.csv``."""
    row = {"dim_reduction_level": level, "dims": dims}
    for metric in SUMMARY_FIELDS:
        row[f"{metric}_mean"] = 0.5
        row[f"{metric}_std"] = 0.1
    row["spearmanr_warning_count"] = 0
    row["kendalltau_warning_count"] = 0
    row.update(overrides)
    return row


def _params(**overrides):
    """Build one row shaped like ``params_dict_<uuid>.csv``."""
    params = {
        "input_correlation": 0.4,
        "block_size": 10,
        "N": 50,
        "n": 50,
        "M": 1,
        "alpha_1": 0.25,
        "gamma": 0.5,
        "sigma_u": 0.1,
        "rts": "vrs",
        "orientation": "output",
        "preserve_global_stream": True,
        "method": "pca_dea",
        "umap_n_neighbors": 3,
        "umap_min_dist": 0.1,
        "umap_metric": "euclidean",
        "nr_simulations": 100,
        "seed": 42,
    }
    params.update(overrides)
    return params


def _write_batch(directory, uuid, params, rows, errors=0):
    """Write the CSV set for one batch."""
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([params]).to_csv(directory / f"params_dict_{uuid}.csv", index=False)
    pd.DataFrame(rows).to_csv(directory / f"summary_df_{uuid}.csv", index=False)
    pd.DataFrame({"iteration": list(range(errors))}).to_csv(
        directory / f"errors_list_{uuid}.csv", index=False
    )
    evaluations = []
    for row in rows:
        for iteration in range(errors, params["nr_simulations"]):
            entry = {
                "iteration": iteration,
                "dim_reduction_level": row["dim_reduction_level"],
                "dims": row["dims"],
            }
            for metric in SUMMARY_FIELDS:
                warnings = row.get(f"{metric}_warning_count", 0)
                entry[metric] = np.nan if iteration - errors < warnings else 0.5
            evaluations.append(entry)
    pd.DataFrame(evaluations).to_csv(directory / f"evaluation_df_{uuid}.csv", index=False)


class TestLoadBatches:
    """Test UUID-based pairing and orphan reporting."""

    def test_pairs_by_uuid_not_by_directory(self, tmp_path):
        """A params file is paired with the summary that shares its UUID."""
        _write_batch(tmp_path / "a", "uuid-1", _params(), [_summary_row()])
        _write_batch(tmp_path / "b", "uuid-2", _params(n=125), [_summary_row()])

        batch_df, warnings_list = load_batches(tmp_path)

        assert warnings_list == []
        assert len(batch_df) == 2
        assert set(batch_df["n"]) == {50, 125}

    def test_reports_both_kinds_of_orphan(self, tmp_path):
        """A UUID present in only one file is reported, not dropped silently."""
        _write_batch(tmp_path / "a", "uuid-1", _params(), [_summary_row()])
        (tmp_path / "b").mkdir()
        pd.DataFrame([_params()]).to_csv(tmp_path / "b" / "params_dict_uuid-2.csv", index=False)
        (tmp_path / "c").mkdir()
        pd.DataFrame([_summary_row()]).to_csv(tmp_path / "c" / "summary_df_uuid-3.csv", index=False)

        batch_df, warnings_list = load_batches(tmp_path)

        assert len(batch_df) == 1
        assert len(warnings_list) == 2
        assert any("uuid-2" in message for message in warnings_list)
        assert any("uuid-3" in message for message in warnings_list)

    def test_carries_replication_and_failure_counts(self, tmp_path):
        """Each batch records its own replications and failed iterations."""
        _write_batch(
            tmp_path / "a", "uuid-1", _params(nr_simulations=100), [_summary_row()], errors=3
        )
        batch_df, _ = load_batches(tmp_path)

        assert batch_df["n_reps_batch"].iloc[0] == 100
        assert batch_df["n_failed_batch"].iloc[0] == 3

    def test_empty_root_returns_empty_frame(self, tmp_path):
        """An empty tree yields the documented column set and no warnings."""
        batch_df, warnings_list = load_batches(tmp_path)
        assert batch_df.empty
        assert warnings_list == []
        assert list(batch_df.columns) == AGGREGATE_COLUMNS


class TestAggregate:
    """Test replication-weighted pooling and Monte Carlo errors."""

    def test_single_batch_uses_within_batch_variation(self, tmp_path):
        """A single batch's replication-level standard deviation estimates MCSE."""
        _write_batch(tmp_path / "a", "uuid-1", _params(), [_summary_row()])
        batch_df, _ = load_batches(tmp_path)
        aggregated = aggregate(batch_df)

        assert len(aggregated) == 1
        assert aggregated["n_reps"].iloc[0] == 100
        assert aggregated["n_batches"].iloc[0] == 1
        assert aggregated["mae_std"].iloc[0] == pytest.approx(0.1)
        assert aggregated["mae_mcse"].iloc[0] == pytest.approx(0.01)

    def test_pooling_includes_within_and_between_batch_variation(self, tmp_path):
        """Pooled std accounts for per-batch spread and differences in means."""
        _write_batch(tmp_path / "a", "uuid-1", _params(), [_summary_row(kendalltau_mean=0.5)])
        _write_batch(
            tmp_path / "b", "uuid-2", _params(seed=142), [_summary_row(kendalltau_mean=0.7)]
        )
        aggregated = aggregate(load_batches(tmp_path)[0])

        row = aggregated.iloc[0]
        expected_std = np.sqrt(0.02)
        assert row["kendalltau_mean"] == pytest.approx(0.6)
        assert row["kendalltau_std"] == pytest.approx(expected_std)
        assert row["kendalltau_mcse"] == pytest.approx(expected_std / np.sqrt(200))

    def test_pooling_uses_replication_weights(self, tmp_path):
        """Unequal batches are weighted by their replication counts."""
        _write_batch(
            tmp_path / "a",
            "uuid-1",
            _params(nr_simulations=100),
            [_summary_row(kendalltau_mean=0.5)],
        )
        _write_batch(
            tmp_path / "b",
            "uuid-2",
            _params(nr_simulations=300, seed=142),
            [_summary_row(kendalltau_mean=0.7)],
        )
        aggregated = aggregate(load_batches(tmp_path)[0])

        row = aggregated.iloc[0]
        assert row["n_reps"] == 400
        assert row["kendalltau_mean"] == pytest.approx((100 * 0.5 + 300 * 0.7) / 400)

    def test_failed_iterations_are_excluded_from_replication_count(self, tmp_path):
        _write_batch(
            tmp_path / "a", "uuid-1", _params(nr_simulations=100), [_summary_row()], errors=3
        )
        aggregated = aggregate(load_batches(tmp_path)[0])

        assert aggregated["n_reps"].iloc[0] == 97

    def test_nan_metrics_stay_nan(self, tmp_path):
        """An undefined metric is never silently reported as zero."""
        _write_batch(tmp_path / "a", "uuid-1", _params(), [_summary_row(mae_mean=np.nan)])
        aggregated = aggregate(load_batches(tmp_path)[0])
        assert np.isnan(aggregated["mae_mean"].iloc[0])
        assert np.isnan(aggregated["mae_mcse"].iloc[0])

    def test_groups_stay_separate(self, tmp_path):
        """Different methods and dims produce different rows."""
        _write_batch(
            tmp_path / "a",
            "uuid-1",
            _params(method="pca_dea"),
            [_summary_row(level="half", dims=5), _summary_row(level="log", dims=2)],
        )
        _write_batch(tmp_path / "b", "uuid-2", _params(method="umap_dea"), [_summary_row()])
        aggregated = aggregate(load_batches(tmp_path)[0])

        assert len(aggregated) == 3
        assert set(aggregated["method"]) == {"pca_dea", "umap_dea"}
        assert aggregated["n_failed"].sum() == 0

    def test_distinct_designs_stay_separate(self, tmp_path):
        _write_batch(tmp_path / "a", "u1", _params(), [_summary_row()])
        _write_batch(tmp_path / "b", "u2", _params(gamma=1.0), [_summary_row()])
        _write_batch(tmp_path / "c", "u3", _params(orientation="input"), [_summary_row()])
        aggregated = aggregate(load_batches(tmp_path)[0])
        assert len(aggregated) == 3
        assert set(aggregated["gamma"]) == {0.5, 1.0}
        assert set(aggregated["orientation"]) == {"input", "output"}

    @pytest.mark.parametrize("second_seed", [42, 100])
    def test_overlapping_iterations_are_rejected(self, tmp_path, second_seed):
        _write_batch(tmp_path / "a", "u1", _params(), [_summary_row()])
        _write_batch(tmp_path / "b", "u2", _params(seed=second_seed), [_summary_row()])
        with pytest.raises(ValueError, match="Overlapping iteration seeds"):
            aggregate(load_batches(tmp_path)[0])

    def test_missing_evaluations_are_rejected(self, tmp_path):
        _write_batch(tmp_path, "u1", _params(), [_summary_row()])
        (tmp_path / "evaluation_df_u1.csv").unlink()
        with pytest.raises(ValueError, match="per-iteration evaluation data"):
            aggregate(load_batches(tmp_path)[0])

    def test_incomplete_design_is_rejected(self, tmp_path):
        params = _params()
        del params["gamma"]
        _write_batch(tmp_path, "u1", params, [_summary_row()])
        with pytest.raises(ValueError, match="gamma"):
            aggregate(load_batches(tmp_path)[0])

    def test_inconsistent_failed_iterations_are_rejected(self, tmp_path):
        _write_batch(tmp_path, "u1", _params(nr_simulations=3), [_summary_row()], errors=1)
        pd.DataFrame({"iteration": [1]}).to_csv(tmp_path / "errors_list_u1.csv", index=False)
        with pytest.raises(ValueError, match="Evaluation iterations do not match"):
            load_batches(tmp_path)

    def test_pearson_weights_use_defined_replications(self, tmp_path):
        _write_batch(
            tmp_path / "a",
            "u1",
            _params(nr_simulations=4),
            [_summary_row(pearsonr_mean=0.3, pearsonr_std=np.sqrt(0.02))],
        )
        _write_batch(
            tmp_path / "b",
            "u2",
            _params(nr_simulations=4, seed=100),
            [_summary_row(pearsonr_mean=0.7, pearsonr_std=np.std([0.4, 0.6, 0.8, 1.0], ddof=1))],
        )
        for directory, values in (
            ("a", [0.2, 0.4, np.nan, np.nan]),
            ("b", [0.4, 0.6, 0.8, 1.0]),
        ):
            path = next((tmp_path / directory).glob("evaluation_df_*.csv"))
            evaluation = pd.read_csv(path)
            evaluation["pearsonr"] = values
            evaluation.to_csv(path, index=False)
        row = aggregate(load_batches(tmp_path)[0]).iloc[0]
        values = [0.2, 0.4, 0.4, 0.6, 0.8, 1.0]
        assert row["pearsonr_n"] == len(values)
        assert row["pearsonr_mean"] == pytest.approx(np.mean(values))
        assert row["pearsonr_mcse"] == pytest.approx(np.std(values, ddof=1) / np.sqrt(len(values)))


class TestSummariseDiagnostics:
    """Test the realized-correlation summary."""

    def test_groups_by_rho_and_n(self):
        """Each (rho, n) cell gets mean/min/max per numeric column."""
        diag_df = pd.DataFrame(
            {
                "iteration": [0, 1, 0, 1],
                "rho": [0.4, 0.4, 0.7, 0.7],
                "rho_latent": [0.4158] * 2 + [0.7167] * 2,
                "N": [50] * 4,
                "n": [50, 50, 50, 50],
                "method": ["pca_dea"] * 4,
                "umap_n_neighbors": [3] * 4,
                "within_block_mean": [0.38, 0.42, 0.69, 0.71],
                "between_block_mean_abs": [0.01, 0.02, 0.0, 0.03],
            }
        )
        summary = summarise_diagnostics(diag_df)

        assert len(summary) == 2
        high = summary[summary["rho"] == 0.7].iloc[0]
        assert high["within_block_mean_mean"] == pytest.approx(0.70)
        assert high["within_block_mean_min"] == pytest.approx(0.69)
        assert high["within_block_mean_max"] == pytest.approx(0.71)
        # Key columns are not summarized.
        assert not any(column.startswith("iteration_") for column in summary.columns)
        assert not any(column.startswith("rho_latent_") for column in summary.columns)

    def test_empty_input(self):
        """An empty diagnostics table keeps its documented shape."""
        summary = summarise_diagnostics(pd.DataFrame())
        assert summary.empty
        assert list(summary.columns) == ["rho", "n"]

    def test_different_input_designs_are_not_combined(self):
        diagnostics = pd.DataFrame(
            {
                "rho": [0.7, 0.7],
                "n": [50, 50],
                "N": [50, 100],
                "block_size": [5, 10],
                "within_block_mean": [0.6, 0.8],
            }
        )
        result = summarise_diagnostics(diagnostics)
        assert len(result) == 2
        assert set(result["within_block_mean_mean"]) == {0.6, 0.8}


class TestManuscriptTable:
    """Test the paste-ready table."""

    def test_columns_and_definedness(self, tmp_path):
        """The table has the documented columns and a bounded definedness rate."""
        _write_batch(tmp_path / "a", "uuid-1", _params(), [_summary_row(spearmanr_warning_count=4)])
        aggregated = aggregate(load_batches(tmp_path)[0])
        table = build_manuscript_table(aggregated)

        assert list(table.columns) == MANUSCRIPT_COLUMNS
        assert table["prop_spearman_defined"].iloc[0] == pytest.approx((100 - 4) / 100)
        assert table["rho"].iloc[0] == pytest.approx(0.4)
        assert table["n_reps"].iloc[0] == 100

    def test_definedness_uses_evaluated_values(self, tmp_path):
        _write_batch(
            tmp_path / "a",
            "uuid-1",
            _params(nr_simulations=2),
            [_summary_row(spearmanr_warning_count=5)],
        )
        table = build_manuscript_table(aggregate(load_batches(tmp_path)[0]))
        assert table["prop_spearman_defined"].iloc[0] == 0.0

    def test_empty_input(self):
        """An empty aggregate still yields the documented header."""
        table = build_manuscript_table(pd.DataFrame())
        assert table.empty
        assert list(table.columns) == MANUSCRIPT_COLUMNS


class TestSummarizeCommand:
    """Test the end-to-end entry point."""

    def test_writes_three_csvs(self, tmp_path):
        """The three summary files are written with the expected headers."""
        results = tmp_path / "results"
        _write_batch(results / "a", "uuid-1", _params(), [_summary_row()])

        paths = summarize(results, tmp_path / "out")

        assert set(paths) == {"all_results", "corr_summary", "manuscript_table"}
        for path in paths.values():
            assert path.exists()
            assert path.stat().st_size > 0
        manuscript = pd.read_csv(paths["manuscript_table"])
        assert list(manuscript.columns) == MANUSCRIPT_COLUMNS

    def test_empty_root_writes_headers(self, tmp_path):
        """An empty results tree is not an error."""
        results = tmp_path / "results"
        results.mkdir()
        paths = summarize(results, tmp_path / "out")

        for path in paths.values():
            assert path.exists()
            assert len(pd.read_csv(path)) == 0

    def test_missing_root_returns_two(self, tmp_path, capsys):
        """A missing results root is reported through the exit code."""
        assert main(["--results-root", str(tmp_path / "nope")]) == 2

    def test_cli_success(self, tmp_path):
        """A populated tree summarizes successfully."""
        results = tmp_path / "results"
        _write_batch(results / "a", "uuid-1", _params(), [_summary_row()])

        assert main(["--results-root", str(results)]) == 0
        assert (results / "_summary" / "manuscript_table_block_corr.csv").exists()

    def test_paired_diagnostics_are_counted_once(self, tmp_path):
        results = tmp_path / "results"
        _write_batch(results / "a", "u1", _params(nr_simulations=2), [_summary_row()])
        _write_batch(
            results / "b",
            "u2",
            _params(nr_simulations=2, method="umap_dea", umap_n_neighbors=5),
            [_summary_row()],
        )
        pd.DataFrame(
            {"iteration": [0, 1], "rho": [0.4, 0.4], "n": [50, 50], "within_block_mean": [0, 1]}
        ).to_csv(results / "a" / "corr_diagnostics_u1.csv", index=False)
        pd.DataFrame({"iteration": [0], "rho": [0.4], "n": [50], "within_block_mean": [0]}).to_csv(
            results / "b" / "corr_diagnostics_u2.csv", index=False
        )

        paths = summarize(results, tmp_path / "out")
        diagnostic = pd.read_csv(paths["corr_summary"]).iloc[0]
        assert diagnostic["within_block_mean_mean"] == pytest.approx(0.5)

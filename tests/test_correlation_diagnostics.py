import warnings

import numpy as np
import pytest

from umap_dea.correlated_inputs import (
    correlation_diagnostics,
    generate_data_dict_block_correlated,
)

BASE_KWARGS = dict(n=2000, N=20, M=1, alpha_1=0.25, gamma=0.5, sigma_u=0.1)


def _diagnostics(rho):
    """Realized diagnostics for a genuinely generated dataset."""
    np.random.seed(123)
    data = generate_data_dict_block_correlated(
        **BASE_KWARGS,
        input_correlation=rho,
        rng=np.random.default_rng(2024),
        verbose=False,
    )
    return data["x"], correlation_diagnostics(data["x"], n_free=19)


class TestRecoveredCorrelation:
    """The diagnostics must recover the simulation's correlation design."""

    def test_high_correlation(self):
        """rho=0.7 lands inside the tolerance band."""
        _, diagnostics = _diagnostics(0.7)
        assert 0.68 < diagnostics["within_block_mean"] < 0.72
        assert diagnostics["between_block_mean_abs"] < 0.03
        assert diagnostics["between_block_max_abs"] < 0.08

    def test_low_correlation(self):
        """rho=0.4 lands inside the tolerance band."""
        _, diagnostics = _diagnostics(0.4)
        assert 0.38 < diagnostics["within_block_mean"] < 0.42
        assert diagnostics["between_block_mean_abs"] < 0.03

    def test_pair_counts(self):
        """Blocks 10+9 contain 45+36 within pairs and 10*9 between pairs."""
        _, diagnostics = _diagnostics(0.7)
        assert diagnostics["n_within_pairs"] == 81
        assert diagnostics["n_between_pairs"] == 90

    def test_within_block_min_is_reported(self):
        """The weakest within-block pair is exposed for inspection."""
        _, diagnostics = _diagnostics(0.7)
        assert diagnostics["within_block_min"] <= diagnostics["within_block_mean"]


class TestDerivedInput:
    """Column 0 is solved, not drawn, so it must not mimic the target."""

    def test_derived_input_differs_from_the_target(self):
        """Its correlation with the free inputs is not the copula target."""
        _, diagnostics = _diagnostics(0.7)
        value = diagnostics["derived_input_mean_abs_corr"]
        assert np.isfinite(value)
        assert abs(value - 0.7) > 0.05

    def test_full_figures_include_column_zero(self):
        """The full-matrix between-block figure adds the column-0 pairs."""
        _, diagnostics = _diagnostics(0.7)
        assert diagnostics["full_between_block_mean_abs"] != pytest.approx(
            diagnostics["between_block_mean_abs"]
        )

    def test_full_within_matches_free_within(self):
        """Column 0 belongs to no block, so the within figure is unchanged."""
        _, diagnostics = _diagnostics(0.7)
        np.testing.assert_allclose(
            diagnostics["full_within_block_mean_abs"],
            abs(diagnostics["within_block_mean"]),
            rtol=1e-12,
        )


def test_partial_n_free_keeps_unselected_columns_outside_blocks():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(100, 4))
    corr = np.corrcoef(x, rowvar=False)
    all_pairs = list(zip(*np.triu_indices(4, k=1)))

    one_free = correlation_diagnostics(x, n_free=1)
    assert one_free["n_within_pairs"] == 0
    assert one_free["n_between_pairs"] == 0
    assert np.isnan(one_free["full_within_block_mean_abs"])
    assert one_free["full_between_block_mean_abs"] == pytest.approx(
        np.abs(corr[np.triu_indices(4, k=1)]).mean()
    )
    assert one_free["derived_input_mean_abs_corr"] == pytest.approx(abs(corr[0, 1]))

    two_free = correlation_diagnostics(x, n_free=2)
    between_pairs = [abs(corr[i, j]) for i, j in all_pairs if (i, j) != (1, 2)]
    assert two_free["n_within_pairs"] == 1
    assert two_free["n_between_pairs"] == 0
    assert two_free["full_within_block_mean_abs"] == pytest.approx(abs(corr[1, 2]))
    assert two_free["full_between_block_mean_abs"] == pytest.approx(np.mean(between_pairs))
    assert two_free["derived_input_mean_abs_corr"] == pytest.approx(np.abs(corr[0, 1:3]).mean())


class TestEdgeCases:
    """Degenerate inputs must be reported, never crash."""

    def test_single_block_has_no_between_pairs(self):
        """With nine free inputs every pair is within the only block."""
        np.random.seed(5)
        data = generate_data_dict_block_correlated(
            n=200,
            N=10,
            M=1,
            alpha_1=0.25,
            gamma=0.5,
            sigma_u=0.1,
            input_correlation=0.4,
            rng=np.random.default_rng(1),
            verbose=False,
        )
        diagnostics = correlation_diagnostics(data["x"], n_free=9)

        assert diagnostics["n_within_pairs"] == 36
        assert diagnostics["n_between_pairs"] == 0
        assert np.isnan(diagnostics["between_block_mean_abs"])
        assert np.isnan(diagnostics["between_block_max_abs"])

    def test_constant_column_is_nan_not_a_warning(self):
        """A constant free input yields NaN pairs and no RuntimeWarning."""
        rng = np.random.default_rng(0)
        x = rng.normal(size=(50, 5))
        x[:, 2] = 1.0

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            diagnostics = correlation_diagnostics(x, n_free=4)

        assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
        # Six free pairs; the three involving the constant column are dropped.
        assert diagnostics["n_within_pairs"] == 3
        assert np.isfinite(diagnostics["within_block_mean"])

    def test_all_constant_columns(self):
        """A fully constant matrix returns NaN rather than raising."""
        x = np.ones((10, 4))
        diagnostics = correlation_diagnostics(x, n_free=3)
        assert diagnostics["n_within_pairs"] == 0
        assert np.isnan(diagnostics["within_block_mean"])

    def test_defaults_to_all_free_columns(self):
        """n_free defaults to N-1."""
        rng = np.random.default_rng(1)
        x = rng.normal(size=(100, 6))
        explicit = correlation_diagnostics(x, n_free=5)
        implicit = correlation_diagnostics(x)
        assert explicit.keys() == implicit.keys()
        for key in explicit:
            np.testing.assert_allclose(explicit[key], implicit[key], equal_nan=True)


class TestValidation:
    """Invalid inputs must raise ValueError."""

    def test_rejects_one_dimensional_input(self):
        """x must be a matrix."""
        with pytest.raises(ValueError):
            correlation_diagnostics(np.zeros(5))

    def test_rejects_zero_free_inputs(self):
        """At least one free input is required."""
        with pytest.raises(ValueError):
            correlation_diagnostics(np.zeros((10, 5)), n_free=0)

    def test_rejects_more_free_inputs_than_columns(self):
        """The free inputs cannot exceed the available columns."""
        with pytest.raises(ValueError):
            correlation_diagnostics(np.zeros((10, 5)), n_free=5)

    def test_rejects_single_column(self):
        """A single column has no pairs."""
        with pytest.raises(ValueError):
            correlation_diagnostics(np.zeros((10, 1)))

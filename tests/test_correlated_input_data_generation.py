import numpy as np
import pytest

from umap_dea import data_generation
from umap_dea.correlated_inputs import (
    generate_data_dict_block_correlated,
    make_block_partition,
)

BASE_KWARGS = dict(n=20, N=10, M=1, alpha_1=0.25, gamma=0.5, sigma_u=0.1)


def _correlated(**overrides):
    """Generate a block-correlated dataset with a fresh copula generator."""
    kwargs = {**BASE_KWARGS, "input_correlation": 0.7, "verbose": False}
    kwargs.update(overrides)
    kwargs.setdefault("rng", np.random.default_rng(0))
    return generate_data_dict_block_correlated(**kwargs)


def _within_between_means(matrix, partition):
    """Mean within-block r and between-block |r| for a free-input matrix."""
    corr = np.corrcoef(matrix, rowvar=False)
    block_of_j = np.empty(matrix.shape[1], dtype=int)
    for block_id, block in enumerate(partition):
        block_of_j[np.asarray(block, dtype=int)] = block_id
    within, between = [], []
    for i in range(corr.shape[0]):
        for j in range(i + 1, corr.shape[0]):
            if block_of_j[i] == block_of_j[j]:
                within.append(corr[i, j])
            else:
                between.append(abs(corr[i, j]))
    return float(np.mean(within)), float(np.mean(between))


class TestStreamAlignment:
    """Only x may change relative to the baseline DGP."""

    def test_frontier_inputs_are_unchanged(self):
        """alpha, beta, y_tilde and y are identical to the baseline."""
        np.random.seed(42)
        baseline = data_generation.generate_data_dict(**BASE_KWARGS, verbose=False)
        np.random.seed(42)
        correlated = _correlated()

        for key in ["alpha", "beta", "y_tilde", "y"]:
            np.testing.assert_array_equal(baseline[key], correlated[key])

    def test_only_x_differs(self):
        """The input matrix is the one thing the experiment changes."""
        np.random.seed(42)
        baseline = data_generation.generate_data_dict(**BASE_KWARGS, verbose=False)
        np.random.seed(42)
        correlated = _correlated()

        assert not np.allclose(baseline["x"], correlated["x"])

    def test_disabling_stream_preservation_changes_y(self):
        """The flag controls the legacy random stream, not the copula draw."""
        np.random.seed(42)
        preserved = _correlated()
        np.random.seed(42)
        not_preserved = _correlated(preserve_global_stream=False)

        # The copula has its own generator, so x is unaffected by the flag.
        np.testing.assert_array_equal(preserved["x"], not_preserved["x"])
        # The discarded draw shifts the stream used for the inefficiency term.
        assert not np.allclose(preserved["y"], not_preserved["y"])
        np.testing.assert_array_equal(preserved["y_tilde"], not_preserved["y_tilde"])


class TestFrontierIdentity:
    """The derived input must satisfy the production relationship exactly."""

    def test_derived_input_solves_the_frontier(self):
        """x[:, 0] reproduces the closed-form solution of generate_first_input."""
        np.random.seed(7)
        data = _correlated(n=30, N=10, gamma=0.5)
        alpha, beta, y_tilde, x = (
            data["alpha"],
            data["beta"],
            data["y_tilde"],
            data["x"],
        )

        numerator = (np.sqrt(np.matmul(y_tilde**2, beta))) ** (1 / 0.5)
        product = np.prod(x[:, 1:] ** alpha[1:], axis=1)
        expected = (numerator / product) ** (1 / alpha[0])

        np.testing.assert_allclose(x[:, 0], expected, rtol=1e-10)

    def test_derived_input_is_positive_and_finite(self):
        """The frontier solution is well defined for every DMU."""
        data = _correlated(n=50)
        x0 = data["x"][:, 0]
        assert np.all(np.isfinite(x0))
        assert np.all(x0 > 0)

    def test_derived_input_leaves_the_free_input_support(self):
        """Column 0 is solved, so it is not confined to [0.1, 1]."""
        data = _correlated(n=50, N=10, gamma=0.5)
        x0 = data["x"][:, 0]
        assert np.any((x0 < 0.1) | (x0 > 1.0))


class TestRealisedCorrelation:
    """The DGP must reproduce its correlation target on the free inputs."""

    def test_focal_blocks_recover_the_target(self):
        """N=20 gives blocks 10 + 9; within-block r matches rho."""
        partition = make_block_partition(19)
        for rho in [0.4, 0.7]:
            np.random.seed(11)
            data = _correlated(n=2000, N=20, input_correlation=rho)
            free = data["x"][:, 1:]
            within, between = _within_between_means(free, partition)
            assert abs(within - rho) < 0.02
            assert between < 0.03

    def test_free_inputs_stay_in_support(self):
        """The copula preserves the U(0.1, 1) marginals."""
        data = _correlated(n=200, N=10)
        free = data["x"][:, 1:]
        assert np.all(free >= 0.1)
        assert np.all(free <= 1.0)


class TestDeterminism:
    """Identical seeds must give identical datasets."""

    def test_same_seeds_reproduce(self):
        """Same global seed and same copula seed give identical output."""
        np.random.seed(3)
        first = _correlated(rng=np.random.default_rng(99))
        np.random.seed(3)
        second = _correlated(rng=np.random.default_rng(99))
        for key in ["alpha", "beta", "x", "y", "y_tilde"]:
            np.testing.assert_array_equal(first[key], second[key])

    def test_copula_seed_controls_x(self):
        """A different copula seed gives a different input matrix."""
        np.random.seed(3)
        first = _correlated(rng=np.random.default_rng(99))
        np.random.seed(3)
        second = _correlated(rng=np.random.default_rng(100))
        assert not np.allclose(first["x"], second["x"])

    def test_returned_keys_match_baseline(self):
        """The dict exposes exactly the baseline keys."""
        data = _correlated()
        assert set(data) == {"alpha", "beta", "x", "y", "y_tilde"}
        assert data["x"].shape == (20, 10)
        assert data["y"].shape == (20, 1)


class TestValidation:
    """Invalid arguments must fail loudly."""

    def test_single_input_is_rejected(self):
        """N=1 leaves no free input."""
        with pytest.raises(ValueError):
            _correlated(N=1)

    def test_missing_rng_is_rejected(self):
        """The caller owns the copula seed."""
        with pytest.raises(ValueError):
            _correlated(rng=None)

    def test_invalid_correlation_is_rejected(self):
        """Targets outside [0, 1) are rejected."""
        with pytest.raises(ValueError):
            _correlated(input_correlation=1.5)

    def test_invalid_block_size_is_rejected(self):
        """Blocks larger than 10 are rejected."""
        with pytest.raises(ValueError):
            _correlated(block_size=11)

import numpy as np
import pytest

from umap_dea.correlated_inputs import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_HIGH,
    DEFAULT_LOW,
    MAX_BLOCK_SIZE,
    generate_block_correlated_uniforms,
    latent_to_target_correlation,
    make_block_partition,
    target_to_latent_correlation,
)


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


class TestCorrelationMapping:
    """Test the target <-> latent correlation mapping."""

    def test_round_trip(self):
        """The two mappings are mutual inverses on the study range."""
        for rho in [0.0, 0.4, 0.7, 0.9]:
            latent = target_to_latent_correlation(rho)
            np.testing.assert_allclose(latent_to_target_correlation(latent), rho, rtol=1e-12)

    def test_study_values(self):
        """The two study targets map to the documented latent values."""
        np.testing.assert_allclose(target_to_latent_correlation(0.4), 0.415823, rtol=1e-6)
        np.testing.assert_allclose(target_to_latent_correlation(0.7), 0.716736, rtol=1e-6)

    def test_monotone(self):
        """The mapping is strictly increasing."""
        values = [target_to_latent_correlation(r) for r in [0.1, 0.4, 0.7, 0.9]]
        assert values == sorted(values)
        assert values[0] > 0.1

    @pytest.mark.parametrize("rho", [-0.1, 1.0, 1.5, np.nan, np.inf, True, "0.4"])
    def test_invalid_target_raises(self, rho):
        """Out-of-domain and non-numeric targets raise ValueError."""
        with pytest.raises(ValueError):
            target_to_latent_correlation(rho)

    @pytest.mark.parametrize("rho", [-1.0, 1.0, 1.5, np.nan, True])
    def test_invalid_latent_raises(self, rho):
        """Latent correlations outside (-1, 1) raise ValueError."""
        with pytest.raises(ValueError):
            latent_to_target_correlation(rho)


class TestBlockPartition:
    """Test the contiguous block partition of the free inputs."""

    def test_sizes_for_focal_design(self):
        """N=50 leaves 49 free inputs, split as 10/10/10/10/9."""
        partition = make_block_partition(49)
        assert [len(block) for block in partition] == [10, 10, 10, 10, 9]

    @pytest.mark.parametrize(
        "n_free, expected",
        [(1, [1]), (9, [9]), (10, [10]), (11, [10, 1]), (20, [10, 10])],
    )
    def test_sizes(self, n_free, expected):
        """Block sizes follow the requested maximum."""
        partition = make_block_partition(n_free)
        assert [len(block) for block in partition] == expected

    def test_covers_every_free_input_once(self):
        """Concatenating the blocks reproduces 0..n_free-1 in order."""
        partition = make_block_partition(49)
        np.testing.assert_array_equal(np.concatenate(partition), np.arange(49))

    def test_blocks_never_exceed_max(self):
        """Every block respects the maximum block size."""
        for block in make_block_partition(49):
            assert len(block) <= MAX_BLOCK_SIZE
            assert len(block) <= DEFAULT_BLOCK_SIZE

    @pytest.mark.parametrize("block_size", [0, 11, -3])
    def test_invalid_block_size_raises(self, block_size):
        """Block sizes outside [1, 10] raise ValueError."""
        with pytest.raises(ValueError):
            make_block_partition(9, block_size)

    def test_invalid_n_free_raises(self):
        """A non-positive number of free inputs raises ValueError."""
        with pytest.raises(ValueError):
            make_block_partition(0)


class TestBlockCorrelatedUniforms:
    """Test the Gaussian-copula draw."""

    def test_shape_and_support(self):
        """The draw keeps the baseline support (0.1, 1.0)."""
        partition = make_block_partition(19)
        uniforms = generate_block_correlated_uniforms(
            np.random.default_rng(0), 100, 19, partition, 0.7
        )
        assert uniforms.shape == (100, 19)
        assert np.all(uniforms >= DEFAULT_LOW)
        assert np.all(uniforms < DEFAULT_HIGH)

    def test_independent_draw_has_baseline_mean(self):
        """With rho=0 the marginal mean is the midpoint of the support."""
        partition = make_block_partition(19)
        uniforms = generate_block_correlated_uniforms(
            np.random.default_rng(0), 4000, 19, partition, 0.0
        )
        np.testing.assert_allclose(uniforms.mean(), 0.5 * (DEFAULT_LOW + DEFAULT_HIGH), atol=0.01)

    @pytest.mark.parametrize("rho", [0.4, 0.7])
    def test_recovered_correlation(self, rho):
        """Within-block r matches the target; between blocks it is ~0."""
        partition = make_block_partition(19)
        uniforms = generate_block_correlated_uniforms(
            np.random.default_rng(123), 4000, 19, partition, rho
        )
        within, between = _within_between_means(uniforms, partition)
        assert abs(within - rho) < 0.02
        assert between < 0.03

    def test_deterministic_for_same_seed(self):
        """Identical generators give identical draws."""
        partition = make_block_partition(19)
        first = generate_block_correlated_uniforms(np.random.default_rng(7), 50, 19, partition, 0.4)
        second = generate_block_correlated_uniforms(
            np.random.default_rng(7), 50, 19, partition, 0.4
        )
        np.testing.assert_array_equal(first, second)

    def test_different_seed_differs(self):
        """A different seed gives a different draw."""
        partition = make_block_partition(19)
        first = generate_block_correlated_uniforms(np.random.default_rng(7), 50, 19, partition, 0.4)
        second = generate_block_correlated_uniforms(
            np.random.default_rng(8), 50, 19, partition, 0.4
        )
        assert not np.allclose(first, second)

    def test_rng_is_required(self):
        """The caller must supply a generator."""
        with pytest.raises(ValueError):
            generate_block_correlated_uniforms(None, 10, 9, make_block_partition(9), 0.4)

    def test_incomplete_partition_raises(self):
        """A partition that skips an input raises ValueError."""
        partition = [np.arange(0, 5), np.arange(6, 9)]
        with pytest.raises(ValueError):
            generate_block_correlated_uniforms(np.random.default_rng(0), 10, 9, partition, 0.4)

    def test_duplicated_partition_raises(self):
        """A partition that repeats an input raises ValueError."""
        partition = [np.arange(0, 9), np.arange(0, 1)]
        with pytest.raises(ValueError):
            generate_block_correlated_uniforms(np.random.default_rng(0), 10, 9, partition, 0.4)

    def test_invalid_bounds_raise(self):
        """Require low < high."""
        partition = make_block_partition(9)
        with pytest.raises(ValueError):
            generate_block_correlated_uniforms(
                np.random.default_rng(0), 10, 9, partition, 0.4, low=1.0, high=0.1
            )

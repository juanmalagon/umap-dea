"""Block-correlated inputs for the correlated-input robustness experiment.

This module exists **only** to support the correlated-input robustness check
requested by the reviewers. Nothing here is imported by the baseline
(independent-input) experiment, and ``umap_dea.data_generation`` is unchanged.

The baseline DGP draws every free input independently from ``U(0.1, 1)`` and
then solves column ``0`` algebraically so that the production frontier holds.
Here the free inputs are instead drawn from a Gaussian copula with a block
structure:

* the ``N - 1`` free inputs are partitioned into contiguous blocks of at most
  :data:`MAX_BLOCK_SIZE` columns;
* two inputs inside a block share a target Pearson correlation;
* two inputs in different blocks are uncorrelated at the population level;
* the marginal distribution stays ``U(0.1, 1)``, so the support of ``x`` is
  unchanged relative to the baseline.

Column ``0`` is never drawn: it is still solved exactly as in the baseline,
which keeps the frontier and the DEA problem well posed.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.special import ndtr

from . import data_generation

logger = logging.getLogger(__name__)

DEFAULT_LOW = 0.1
DEFAULT_HIGH = 1.0
DEFAULT_BLOCK_SIZE = 10
MAX_BLOCK_SIZE = 10


def _validate_correlation(rho_target: float) -> float:
    """Validate a target correlation on the uniform scale."""
    if isinstance(rho_target, bool) or not isinstance(
        rho_target, (int, float, np.integer, np.floating)
    ):
        raise ValueError("input correlation must be a real number")
    rho = float(rho_target)
    if not np.isfinite(rho):
        raise ValueError("input correlation must be finite")
    if not 0.0 <= rho < 1.0:
        raise ValueError("input correlation must satisfy 0 <= rho < 1")
    return rho


def target_to_latent_correlation(rho_target: float) -> float:
    """Map a target correlation on the uniform scale to the latent Gaussian one.

    For a bivariate Gaussian copula the population Spearman correlation is
    ``(6 / pi) * arcsin(rho_latent / 2)``. For uniform marginals, their Pearson
    correlation equals this same expression. Sample correlations still vary
    around the target, so realized values must be checked with a tolerance.
    """
    rho = _validate_correlation(rho_target)
    return float(2.0 * np.sin(np.pi * rho / 6.0))


def latent_to_target_correlation(rho_latent: float) -> float:
    """Inverse of :func:`target_to_latent_correlation`."""
    if isinstance(rho_latent, bool) or not isinstance(
        rho_latent, (int, float, np.integer, np.floating)
    ):
        raise ValueError("latent correlation must be a real number")
    rho = float(rho_latent)
    if not np.isfinite(rho):
        raise ValueError("latent correlation must be finite")
    if not -1.0 < rho < 1.0:
        raise ValueError("latent correlation must satisfy -1 < rho < 1")
    return float((6.0 / np.pi) * np.arcsin(rho / 2.0))


def make_block_partition(n_free: int, block_size: int = DEFAULT_BLOCK_SIZE) -> list[np.ndarray]:
    """Split the free inputs into contiguous blocks of at most ``block_size``.

    The returned arrays hold **0-based indices into the free-input matrix**
    (that is, positions in ``x[:, 1:]``), not column indices into ``x``. Block
    ``b`` therefore covers ``x[:, 1 + indices_b]``.
    """
    if isinstance(n_free, bool) or not isinstance(n_free, (int, np.integer)):
        raise ValueError("n_free must be an integer")
    if isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer)):
        raise ValueError("block_size must be an integer")
    n_free = int(n_free)
    block_size = int(block_size)
    if n_free < 1:
        raise ValueError("n_free must be at least 1")
    if not 1 <= block_size <= MAX_BLOCK_SIZE:
        raise ValueError(f"block_size must be between 1 and {MAX_BLOCK_SIZE}")
    return [
        np.arange(start, min(start + block_size, n_free)) for start in range(0, n_free, block_size)
    ]


def _block_index_of(partition: list[np.ndarray], n_free: int) -> np.ndarray:
    """Validate the partition and return, for each free input, its block id."""
    blocks = [np.asarray(block, dtype=int).ravel() for block in partition]
    covered = np.concatenate(blocks) if blocks else np.array([], dtype=int)
    if covered.size != n_free or not np.array_equal(np.sort(covered), np.arange(n_free)):
        raise ValueError("partition must cover the free inputs 0..n_free-1 exactly once")
    block_of_j = np.empty(n_free, dtype=int)
    for block_id, block in enumerate(blocks):
        block_of_j[block] = block_id
    return block_of_j


def generate_block_correlated_uniforms(
    rng: np.random.Generator,
    n_dmus: int,
    n_free: int,
    partition: list[np.ndarray],
    rho_target: float,
    low: float = DEFAULT_LOW,
    high: float = DEFAULT_HIGH,
) -> np.ndarray:
    """Draw ``U(low, high)`` inputs with a block-equicorrelated structure.

    The draw is a Gaussian copula. Writing ``rho_latent`` for the latent
    correlation implied by ``rho_target``, each standard normal score is

    ``Z = sqrt(rho_latent) * F[block] + sqrt(1 - rho_latent) * E``

    with one block factor ``F`` and one idiosyncratic score ``E`` per input.
    Rows (DMUs) are independent and blocks are independent, so the population
    correlation between blocks is exactly zero.

    ``rng`` is required and the caller owns the seed: the experiment derives it
    from ``(seed, iteration, rho)`` only, so that PCA and UMAP observe the same
    input matrix for a given iteration.

    The draw order (``F`` first, then ``E``) is part of the reproducibility
    contract.
    """
    if rng is None:
        raise ValueError("rng is required; the caller owns the random seed")
    if isinstance(n_dmus, bool) or not isinstance(n_dmus, (int, np.integer)):
        raise ValueError("n_dmus must be an integer")
    if isinstance(n_free, bool) or not isinstance(n_free, (int, np.integer)):
        raise ValueError("n_free must be an integer")
    n_dmus = int(n_dmus)
    n_free = int(n_free)
    if n_dmus < 1:
        raise ValueError("n_dmus must be at least 1")
    if n_free < 1:
        raise ValueError("n_free must be at least 1")
    if not low < high:
        raise ValueError("low must be strictly smaller than high")

    rho_latent = target_to_latent_correlation(rho_target)
    block_of_j = _block_index_of(partition, n_free)
    n_blocks = len(partition)

    block_factors = rng.standard_normal((n_dmus, n_blocks))
    idio = rng.standard_normal((n_dmus, n_free))
    z = np.sqrt(rho_latent) * block_factors[:, block_of_j] + np.sqrt(1.0 - rho_latent) * idio
    return low + (high - low) * ndtr(z)


def generate_data_dict_block_correlated(
    n: int,
    N: int,
    M: int,
    alpha_1: float,
    gamma: float,
    sigma_u: float,
    input_correlation: float,
    block_size: int = DEFAULT_BLOCK_SIZE,
    rng: np.random.Generator | None = None,
    preserve_global_stream: bool = True,
    verbose: bool = False,
) -> dict[str, np.ndarray]:
    """Generate one dataset whose free inputs are block-correlated.

    This mirrors :func:`umap_dea.data_generation.generate_data_dict` step by step, with a
    single change: the ``(n, N)`` uniform draw of the free inputs is replaced
    by :func:`generate_block_correlated_uniforms`.

    Parameters
    ----------
    n, N, M, alpha_1, gamma, sigma_u :
        Same meaning as in :func:`umap_dea.data_generation.generate_data_dict`. ``alpha_1``
        must be a resolved float, not the ``"1/N"`` shorthand.
    input_correlation :
        Target Pearson correlation between two free inputs of the same block.
    block_size :
        Maximum number of free inputs per block.
    rng :
        Copula generator. Required; the caller owns the seed.
    preserve_global_stream :
        When ``True`` (default), the baseline's ``(n, N)`` uniform draw is
        consumed and discarded so that the legacy global RNG advances exactly
        as it would have. ``alpha``, ``beta``, ``y_tilde`` and ``y`` are then
        bit-for-bit identical to the baseline and only ``x`` changes.
    verbose :
        Forwarded to every :mod:`umap_dea.data_generation` helper.

    Returns
    -------
    dict
        ``alpha``, ``beta``, ``x``, ``y``, ``y_tilde`` — the same keys as
        :func:`umap_dea.data_generation.generate_data_dict`.
    """
    if isinstance(N, bool) or not isinstance(N, (int, np.integer)):
        raise ValueError("N must be an integer")
    N = int(N)
    if N < 2:
        raise ValueError("N must be at least 2 so that a free input exists")
    if rng is None:
        raise ValueError("rng is required; the caller owns the random seed")
    if isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer)):
        raise ValueError("block_size must be an integer")

    n_free = N - 1
    partition = make_block_partition(n_free, int(block_size))

    alpha, beta = data_generation.generate_coefficients(N=N, M=M, alpha_1=alpha_1, verbose=verbose)
    y_tilde = data_generation.generate_efficient_outputs(n=n, M=M, verbose=verbose)

    if preserve_global_stream:
        # Consume exactly the draw that generate_all_but_one_input would have
        # made, so the legacy stream lands on the same subsequent value.
        np.random.uniform(DEFAULT_LOW, DEFAULT_HIGH, size=(n, N))

    free = generate_block_correlated_uniforms(
        rng=rng,
        n_dmus=n,
        n_free=n_free,
        partition=partition,
        rho_target=input_correlation,
    )

    x_temp = np.ones((n, N))
    x_temp[:, 1:] = free
    x = data_generation.generate_first_input(
        n=n,
        alpha=alpha,
        beta=beta,
        y_tilde=y_tilde,
        x_temp=x_temp,
        alpha_1=alpha_1,
        gamma=gamma,
        verbose=verbose,
    )
    y = data_generation.incorporate_inefficiency_factor(
        n=n, M=M, y_tilde=y_tilde, sigma_u=sigma_u, verbose=verbose
    )
    return {"alpha": alpha, "beta": beta, "x": x, "y": y, "y_tilde": y_tilde}


def _correlation_matrix(matrix: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix, with NaNs for constant columns.

    Constant columns are detected up front instead of letting ``np.corrcoef``
    divide by zero, so no ``RuntimeWarning`` escapes this module.
    """
    values = np.asarray(matrix, dtype=float)
    n_cols = values.shape[1]
    corr = np.full((n_cols, n_cols), np.nan)
    if n_cols == 0:
        return corr
    variable = np.nanstd(values, axis=0) > 0
    if variable.sum() >= 2:
        corr[np.ix_(variable, variable)] = np.corrcoef(values[:, variable], rowvar=False)
    elif variable.sum() == 1:
        # A single non-constant column correlates perfectly with itself.
        index = int(np.flatnonzero(variable)[0])
        corr[index, index] = 1.0
    return corr


def _finite(values: np.ndarray) -> np.ndarray:
    """Return the finite entries of an array, flattened."""
    values = np.asarray(values, dtype=float).ravel()
    return values[np.isfinite(values)]


def _mean_or_nan(values: np.ndarray) -> float:
    finite = _finite(values)
    return float(finite.mean()) if finite.size else float("nan")


def _min_or_nan(values: np.ndarray) -> float:
    finite = _finite(values)
    return float(finite.min()) if finite.size else float("nan")


def _max_or_nan(values: np.ndarray) -> float:
    finite = _finite(values)
    return float(finite.max()) if finite.size else float("nan")


def correlation_diagnostics(
    x: np.ndarray,
    n_free: int | None = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> dict[str, float | int]:
    """Summarize the realized correlation structure of an input matrix.

    The free inputs are ``x[:, 1 : n_free + 1]``. Column ``0`` is derived by the
    production frontier rather than drawn, so it is never assigned to a block:

    * *within-block* pairs are free/free pairs of the same block;
    * *between-block* pairs are every other pair.

    The ``full_*`` figures repeat the calculation over all ``N`` columns, so
    their between-block value also contains every pair involving column ``0``
    or a free input outside the selected ``n_free`` columns.
    ``derived_input_mean_abs_corr`` covers column ``0`` against the selected
    free inputs.

    Pairs involving a constant column are undefined and therefore ignored, and
    an empty set of pairs yields ``NaN`` rather than ``0.0``.
    """
    values = np.asarray(x, dtype=float)
    if values.ndim != 2 or values.shape[0] < 1:
        raise ValueError("x must be a 2-D array with at least one row")
    n_cols = values.shape[1]
    if n_cols < 2:
        raise ValueError("x must have at least two columns")
    if n_free is None:
        n_free = n_cols - 1
    if isinstance(n_free, bool) or not isinstance(n_free, (int, np.integer)):
        raise ValueError("n_free must be an integer")
    n_free = int(n_free)
    if not 1 <= n_free <= n_cols - 1:
        raise ValueError(f"n_free must satisfy 1 <= n_free <= {n_cols - 1}")

    stop = n_free + 1
    partition = make_block_partition(n_free, block_size)
    free_block = _block_index_of(partition, n_free)
    full_block = np.full(n_cols, -1, dtype=int)
    full_block[1:stop] = free_block

    free_corr = _correlation_matrix(values[:, 1:stop])
    full_corr = _correlation_matrix(values)

    def _select(corr: np.ndarray, block_ids: np.ndarray, within: bool) -> np.ndarray:
        row, col = np.triu_indices(block_ids.size, k=1)
        same_block = (block_ids[row] >= 0) & (block_ids[row] == block_ids[col])
        keep = same_block if within else ~same_block
        return corr[row[keep], col[keep]]

    free_within = _select(free_corr, free_block, within=True)
    free_between = _select(free_corr, free_block, within=False)
    full_within = _select(full_corr, full_block, within=True)
    full_between = _select(full_corr, full_block, within=False)

    return {
        "within_block_mean": _mean_or_nan(free_within),
        "within_block_min": _min_or_nan(free_within),
        "between_block_mean_abs": _mean_or_nan(np.abs(free_between)),
        "between_block_max_abs": _max_or_nan(np.abs(free_between)),
        "n_within_pairs": int(_finite(free_within).size),
        "n_between_pairs": int(_finite(free_between).size),
        "full_within_block_mean_abs": _mean_or_nan(np.abs(full_within)),
        "full_between_block_mean_abs": _mean_or_nan(np.abs(full_between)),
        "derived_input_mean_abs_corr": _mean_or_nan(np.abs(full_corr[0, 1:stop])),
    }

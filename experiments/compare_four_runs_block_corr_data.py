"""Load block-correlated-input results for the four-run comparison notebook.

The notebook compares PCA-DEA with several UMAP-DEA neighborhood sizes under
the block-correlated DGP.  Results are read from the per-batch
``params_dict_<uuid>.csv`` / ``summary_df_<uuid>.csv`` pairs written by
``scripts/run_correlated_input_experiment.py``.  Reading the per-batch summaries (as
opposed to the pooled ``all_results_block_corr.csv``) keeps the ``*_std``
columns on the same replication-level scale that
``compare_four_runs_plot.py`` expects for its error bars.

A pooled CSV (for example ``_summary/all_results_block_corr.csv``) is also
accepted; in that case the std columns describe between-batch spread rather than
the replication-level standard deviation used by the plot's error bars, so
``show_std`` should usually be disabled.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.summarize_correlated_input_results import load_batches  # noqa: E402
from umap_dea.comparison_data import ALGORITHM_ALIASES as ALGORITHM_ALIASES  # noqa: E402
from umap_dea.comparison_data import add_block_corr_algorithm_column as add_algorithm_column  # noqa: E402

DEFAULT_ORIENTATION = "output"
DIAGNOSTIC_COLUMNS = [
    "algorithm",
    "input_correlation",
    "N",
    "n",
    "rts",
    "gamma",
    "umap_n_neighbors",
    "nr_simulations",
]


def default_results_root(orientation=DEFAULT_ORIENTATION):
    """Return the default block-correlated results directory."""
    return PROJECT_ROOT / f"results_{orientation}_oriented_block_corr"


def _resolve_path(path):
    """Resolve a user-supplied path, preferring it over the project root."""
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        project_relative = PROJECT_ROOT / resolved
        if project_relative.exists():
            resolved = project_relative
    return resolved


def _correlation_column(df):
    """Return the name of the input-correlation column, if present."""
    for column in ("input_correlation", "rho"):
        if column in df.columns:
            return column
    return None


def _print_available_values(df, source, warnings_list):
    """Print the parameter grid that survived filtering."""
    print(f"📂 Loaded {len(df)} per-batch summary rows from {source}")
    if warnings_list:
        print(f"⚠️  {len(warnings_list)} orphan/empty batch warning(s):")
        for warning in warnings_list:
            print(f"   - {warning}")
    for column in DIAGNOSTIC_COLUMNS:
        if column not in df.columns:
            continue
        values = df[column].dropna().unique().tolist()
        try:
            values = sorted(values)
        except TypeError:
            values = sorted(map(str, values))
        print(f"   {column}: {values}")


def load_data(path=None, input_correlation=None, block_size=None, quiet=False):
    """Load block-correlated results, optionally filtering on ``rho``.

    Parameters
    ----------
    path : str or Path, optional
        Results directory containing per-batch CSV pairs, or a pooled CSV.
        Defaults to ``results_<orientation>_oriented_block_corr`` in the
        project root.
    input_correlation : float, optional
        Keep only rows whose ``input_correlation`` (or legacy ``rho``) matches
        this target.
    block_size : int, optional
        Keep only rows simulated with this block size.  Ignored when the
        result files do not carry a ``block_size`` column.
    quiet : bool
        Suppress the parameter-grid diagnostics.

    Returns
    -------
    pandas.DataFrame
        Rows with an added ``algorithm`` column.
    """
    if path is None:
        path = default_results_root()

    source = _resolve_path(path)
    warnings_list = []
    if source.is_dir():
        df, warnings_list = load_batches(source)
    elif source.is_file() and source.suffix.lower() == ".csv":
        df = pd.read_csv(source)
    else:
        raise FileNotFoundError(
            f"Block-correlated results not found at {source}. "
            "Run scripts/run_correlated_input_experiment.py first or pass a different path."
        )

    if df.empty:
        raise ValueError(
            f"No batch results found under {source}. "
            "Run scripts/run_correlated_input_experiment.py first."
        )

    df = add_algorithm_column(df)

    rho_column = _correlation_column(df)
    if input_correlation is not None:
        if rho_column is None:
            raise ValueError("input_correlation filter requested but no rho column is present")
        target = float(input_correlation)
        mask = np.isclose(df[rho_column].astype(float), target, rtol=0.0, atol=1e-9)
        df = df[mask].copy()
        if df.empty:
            raise ValueError(f"No rows with {rho_column}={target:g} in {source}.")

    if block_size is not None and "block_size" in df.columns:
        target_block = float(block_size)
        block_mask = np.isclose(df["block_size"].astype(float), target_block, rtol=0.0, atol=1e-9)
        df = df[block_mask].copy()
        if df.empty:
            raise ValueError(f"No rows with block_size={target_block:g} in {source}.")

    required = {"algorithm", "dim_reduction_level", "dims"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Results are missing required columns: {missing}")

    if not quiet:
        _print_available_values(df, source, warnings_list)

    return df

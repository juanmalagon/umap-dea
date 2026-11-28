"""Load baseline results for the comparison notebook."""

import sys
from pathlib import Path

import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from umap_dea.comparison_data import add_algorithm_column


def load_data(path=None):
    """Load a chosen CSV, a local all_results.csv, or the saved baseline summary."""
    if path is None:
        candidates = [
            Path("all_results.csv"),
            Path("..") / "all_results.csv",
            Path(__file__).resolve().parent.parent
            / "analysis"
            / "baseline"
            / "all_results_output_oriented_recomputed.csv",
        ]
        csv_path = next((candidate for candidate in candidates if candidate.exists()), None)
        if csv_path is None:
            raise FileNotFoundError(
                "No baseline results found. Pass a CSV path or restore the saved baseline summary."
            )
    else:
        csv_path = path

    df = pd.read_csv(csv_path)
    df = add_algorithm_column(df)

    print(f"Loaded {len(df)} rows from {csv_path}")
    print("Available parameter values:")
    print(f"  Algorithm: {sorted(df['algorithm'].unique())}")
    print(f"  N:         {sorted(df['N'].unique())}")
    print(f"  n:         {sorted(df['n'].unique())}")
    print(f"  RTS:       {sorted(df['rts'].unique())}")
    print(f"  Gamma:     {sorted(df['gamma'].unique())}")
    print("  Metrics:   MAE, Spearman, Pearson, Kendall, Proportion Efficient, Number Efficient")
    print("  umap_n_neighbors & nr_simulations depend on your (algo, N, n) choices —")
    print("  run the Plot cell to see valid options for your parameters")

    return df

"""Helpers for preparing comparison results."""

import numpy as np
import pandas as pd

ALGORITHM_ALIASES = {
    "pca": "PCA-DEA",
    "pca-dea": "PCA-DEA",
    "umap": "UMAP-DEA",
    "umap-dea": "UMAP-DEA",
}


def _algorithm_from_pca(pca, *, allow_numeric=False):
    labels = {"true": "PCA-DEA", "false": "UMAP-DEA"}
    if allow_numeric:
        labels.update({"1": "PCA-DEA", "1.0": "PCA-DEA", "0": "UMAP-DEA", "0.0": "UMAP-DEA"})
    return pca.astype(str).str.strip().str.lower().map(labels)


def add_algorithm_column(df):
    """Add the human-readable algorithm label from the PCA flag."""
    df = df.copy()
    df["algorithm"] = _algorithm_from_pca(df["pca"])
    return df


def _normalize_algorithm(value):
    if pd.isna(value):
        return np.nan
    key = str(value).strip().lower().replace("_", "-").replace(" ", "")
    return ALGORITHM_ALIASES.get(key, np.nan)


def add_block_corr_algorithm_column(df):
    """Resolve labels from method, algorithm, or PCA flag; reject unresolved rows."""
    df = df.copy()
    algorithm = pd.Series(np.nan, index=df.index, dtype=object)
    for column in ("method", "algorithm"):
        if column in df.columns:
            algorithm = algorithm.fillna(df[column].map(_normalize_algorithm))

    if "pca" in df.columns:
        algorithm = algorithm.fillna(_algorithm_from_pca(df["pca"], allow_numeric=True))

    missing = algorithm.isna()
    if missing.any():
        bad = sorted(df.loc[missing, "method"].astype(str).unique()) if "method" in df else []
        raise ValueError(f"Could not determine algorithm for rows with method={bad}")

    df["algorithm"] = algorithm
    return df

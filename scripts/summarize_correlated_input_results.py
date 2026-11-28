"""Aggregate the block-correlated-input experiment into manuscript tables.

This is a separate, additive entry point: ``scripts/aggregate_results.py``
treats its column list as a whitelist, so reusing it would silently drop the
``rho`` columns this experiment adds.

Usage::

    python scripts/summarize_correlated_input_results.py \
        --results-root results_output_oriented_block_corr \
        --output-dir results_output_oriented_block_corr/_summary
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

METRICS = (
    "mae",
    "spearmanr",
    "pearsonr",
    "kendalltau",
    "nr_efficient",
    "prop_efficient",
    "nr_non_nan",
)
WARNING_COLUMNS = ("spearmanr_warning_count", "kendalltau_warning_count")
GROUP_KEYS = [
    "input_correlation",
    "block_size",
    "N",
    "n",
    "M",
    "alpha_1",
    "gamma",
    "sigma_u",
    "rts",
    "orientation",
    "preserve_global_stream",
    "method",
    "umap_n_neighbors",
    "umap_min_dist",
    "umap_metric",
    "dim_reduction_level",
    "dims",
]
DIAGNOSTIC_GROUP_KEYS = (
    "rho",
    "n",
    "N",
    "block_size",
    "M",
    "alpha_1",
    "gamma",
    "sigma_u",
    "rts",
    "orientation",
    "preserve_global_stream",
)
DIAGNOSTIC_KEY_COLUMNS = (
    "iteration",
    "rho_latent",
    "umap_n_neighbors",
    "method",
    "seed",
    *DIAGNOSTIC_GROUP_KEYS,
)
MANUSCRIPT_COLUMNS = [
    "rho",
    "block_size",
    "N",
    "n",
    "M",
    "alpha_1",
    "gamma",
    "sigma_u",
    "rts",
    "orientation",
    "preserve_global_stream",
    "method",
    "umap_n_neighbors",
    "umap_min_dist",
    "umap_metric",
    "dim_reduction_level",
    "dims",
    "kendalltau_mean",
    "kendalltau_mcse",
    "spearmanr_mean",
    "spearmanr_mcse",
    "mae_mean",
    "mae_mcse",
    "prop_efficient_mean",
    "n_reps",
    "prop_spearman_defined",
]
AGGREGATE_COLUMNS = GROUP_KEYS + [
    "n_reps",
    "n_batches",
    "n_failed",
    *[f"{metric}_{suffix}" for metric in METRICS for suffix in ("mean", "std", "mcse", "n")],
    *WARNING_COLUMNS,
]


def _pooled_stats(values, stds, weights) -> tuple[float, float, float]:
    """Pool batch means and sample stds into a mean, sample std, and MCSE."""
    values = np.asarray(values, dtype=float)
    stds = np.asarray(stds, dtype=float)
    weights = np.asarray(weights, dtype=float)
    finite = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not finite.any():
        return float("nan"), float("nan"), float("nan")
    values = values[finite]
    stds = stds[finite]
    weights = weights[finite]
    total = float(weights.sum())
    mean = float((weights * values).sum() / total)
    if np.any((weights > 1) & ~np.isfinite(stds)):
        return mean, float("nan"), float("nan")
    within_ss = np.sum(np.where(weights > 1, (weights - 1) * stds**2, 0.0))
    between_ss = np.sum(weights * (values - mean) ** 2)
    if total <= 1:
        return mean, float("nan"), float("nan")
    std = float(np.sqrt((within_ss + between_ss) / (total - 1)))
    mcse = std / np.sqrt(total)
    return mean, std, float(mcse)


def _index_by_uuid(root: Path, prefix: str) -> dict[tuple[Path, str], Path]:
    """Map ``(directory, uuid)`` to a batch file path."""
    index: dict[tuple[Path, str], Path] = {}
    for path in sorted(root.rglob(f"{prefix}_*.csv")):
        stem_offset = len(prefix) + 1
        uuid = path.stem[stem_offset:]
        index[(path.parent, uuid)] = path
    return index


def _count_rows(path: Path) -> int:
    """Return the number of data rows in a CSV, or zero if unreadable."""
    if not path.exists():
        return 0
    try:
        return int(len(pd.read_csv(path)))
    except pd.errors.EmptyDataError:  # pragma: no cover - defensive
        return 0


def load_batches(results_root: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Pair every ``params_dict`` file with its ``summary_df`` file by UUID.

    Orphans (a UUID present in only one of the two) are reported as warnings
    instead of being silently skipped.
    """
    root = Path(results_root)
    params_files = _index_by_uuid(root, "params_dict")
    summary_files = _index_by_uuid(root, "summary_df")

    warnings_list: list[str] = []
    frames: list[pd.DataFrame] = []

    for (directory, uuid), params_path in params_files.items():
        summary_path = summary_files.get((directory, uuid))
        if summary_path is None:
            warnings_list.append(f"orphan params_dict {uuid} in {directory}")
            continue

        params = pd.read_csv(params_path).iloc[0].to_dict()
        summary_df = pd.read_csv(summary_path)
        if summary_df.empty:
            warnings_list.append(f"empty summary_df {uuid} in {directory}")
            continue

        errors_path = directory / f"errors_list_{uuid}.csv"
        merged = summary_df.merge(pd.DataFrame([params]), how="cross")
        merged["n_reps_batch"] = int(params.get("nr_simulations", 1) or 1)
        merged["n_failed_batch"] = _count_rows(errors_path)
        if "method" not in params:
            merged["method"] = "pca_dea" if params.get("pca") else "umap_dea"

        evaluation_path = directory / f"evaluation_df_{uuid}.csv"
        if evaluation_path.exists():
            evaluation = pd.read_csv(evaluation_path)
            group_columns = ["dim_reduction_level", "dims"]
            if evaluation.duplicated(group_columns + ["iteration"]).any():
                raise ValueError(f"Duplicate evaluation iterations in {evaluation_path}")
            iterations = evaluation["iteration"]
            if (
                iterations.isna().any()
                or (iterations % 1 != 0).any()
                or (iterations < 0).any()
                or (iterations >= merged["n_reps_batch"].iloc[0]).any()
            ):
                raise ValueError(f"Invalid iteration indices in {evaluation_path}")
            if not errors_path.exists():
                raise ValueError(f"Missing errors file for {evaluation_path}")
            if "seed" not in params:
                raise ValueError(f"Missing seed for {evaluation_path}")
            errors = pd.read_csv(errors_path)["iteration"]
            if (
                errors.isna().any()
                or (errors % 1 != 0).any()
                or (errors < 0).any()
                or (errors >= merged["n_reps_batch"].iloc[0]).any()
                or errors.duplicated().any()
            ):
                raise ValueError(f"Invalid iteration indices in {errors_path}")
            expected_iterations = set(range(int(merged["n_reps_batch"].iloc[0]))) - set(errors)
            counts = evaluation.groupby(group_columns, dropna=False).agg(
                **{f"{metric}_count": (metric, "count") for metric in METRICS},
                _iterations=("iteration", lambda values: tuple(int(value) for value in values)),
            )
            if any(set(values) != expected_iterations for values in counts["_iterations"]):
                raise ValueError(f"Evaluation iterations do not match {errors_path}")
            merged = merged.merge(
                counts.reset_index(), on=group_columns, how="left", validate="1:1"
            )
        frames.append(merged)

    for directory, uuid in summary_files:
        if (directory, uuid) not in params_files:
            warnings_list.append(f"orphan summary_df {uuid} in {directory}")

    if not frames:
        return pd.DataFrame(columns=AGGREGATE_COLUMNS), warnings_list
    return pd.concat(frames, ignore_index=True), warnings_list


def aggregate(batch_df: pd.DataFrame) -> pd.DataFrame:
    """Pool the batches with replication weights and add Monte Carlo errors."""
    if batch_df.empty:
        return pd.DataFrame(columns=AGGREGATE_COLUMNS)

    count_columns = [f"{metric}_count" for metric in METRICS]
    required = [*GROUP_KEYS, "_iterations", "seed", *count_columns]
    missing = [column for column in required if column not in batch_df.columns]
    if missing or batch_df[required].isna().any().any():
        raise ValueError(
            "Complete experiment settings, per-iteration evaluation data and seeds "
            f"are required to aggregate batches; missing columns: {missing}"
        )

    keys = [key for key in GROUP_KEYS if key in batch_df.columns]
    records: list[dict[str, object]] = []
    for group_values, group in batch_df.groupby(keys, dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        record: dict[str, object] = dict(zip(keys, group_values))

        successful_reps = group["n_reps_batch"].to_numpy(dtype=float) - group[
            "n_failed_batch"
        ].to_numpy(dtype=float)
        successful_reps = np.maximum(successful_reps, 0)
        used_seeds: set[int] = set()
        for (_, row), expected in zip(group.iterrows(), successful_reps):
            iterations = row["_iterations"]
            if len(iterations) != expected:
                raise ValueError("Evaluation and error counts do not match the replication count")
            seeds = {int(row["seed"]) + iteration for iteration in iterations}
            if used_seeds.intersection(seeds):
                raise ValueError(f"Overlapping iteration seeds in experiment group {record}")
            used_seeds.update(seeds)
        record["n_reps"] = float(np.nansum(successful_reps))
        record["n_batches"] = int(len(group))
        record["n_failed"] = float(group["n_failed_batch"].sum())

        for metric in METRICS:
            column = f"{metric}_mean"
            if column not in group:
                continue
            weights = group[f"{metric}_count"].to_numpy(dtype=float)
            mean, std, mcse = _pooled_stats(
                group[column],
                group.get(f"{metric}_std", pd.Series(np.nan, index=group.index)),
                np.maximum(weights, 0),
            )
            record[f"{metric}_mean"] = mean
            record[f"{metric}_std"] = std
            record[f"{metric}_mcse"] = mcse
            record[f"{metric}_n"] = float(weights.sum())

        for flag in WARNING_COLUMNS:
            record[flag] = float(np.nansum(group[flag])) if flag in group else float("nan")
        records.append(record)

    return pd.DataFrame(records, columns=AGGREGATE_COLUMNS)


def _nan_reduce(values, how: str) -> float:
    """NaN-aware mean/min/max that returns NaN for an all-NaN input."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    return float(getattr(values, how)())


def summarise_diagnostics(diag_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize realized correlations separately for each available design."""
    keys = [key for key in DIAGNOSTIC_GROUP_KEYS if key in diag_df.columns]
    if not keys:
        keys = ["rho", "n"]
    numeric = [
        column
        for column in diag_df.columns
        if column not in DIAGNOSTIC_KEY_COLUMNS and pd.api.types.is_numeric_dtype(diag_df[column])
    ]
    columns = keys + [
        f"{column}_{suffix}" for column in numeric for suffix in ("mean", "min", "max")
    ]
    if diag_df.empty or not numeric:
        return pd.DataFrame(columns=columns)

    records: list[dict[str, object]] = []
    for group_values, group in diag_df.groupby(keys, dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        record: dict[str, object] = dict(zip(keys, group_values))
        for column in numeric:
            record[f"{column}_mean"] = _nan_reduce(group[column], "mean")
            record[f"{column}_min"] = _nan_reduce(group[column], "min")
            record[f"{column}_max"] = _nan_reduce(group[column], "max")
        records.append(record)
    return pd.DataFrame(records, columns=columns)


def build_manuscript_table(aggregated: pd.DataFrame) -> pd.DataFrame:
    """Select and rename the columns that go into the paper."""
    if aggregated.empty:
        return pd.DataFrame(columns=MANUSCRIPT_COLUMNS)

    table = pd.DataFrame(index=aggregated.index)
    table["rho"] = aggregated["input_correlation"]
    for column in GROUP_KEYS:
        if column in ("input_correlation", "dim_reduction_level", "dims"):
            continue
        table[column] = aggregated[column] if column in aggregated else np.nan
    table["dim_reduction_level"] = aggregated["dim_reduction_level"]
    table["dims"] = aggregated["dims"]

    for metric in ("kendalltau", "spearmanr", "mae"):
        table[f"{metric}_mean"] = aggregated.get(f"{metric}_mean", np.nan)
        table[f"{metric}_mcse"] = aggregated.get(f"{metric}_mcse", np.nan)
    table["prop_efficient_mean"] = aggregated.get("prop_efficient_mean", np.nan)
    table["n_reps"] = aggregated["n_reps"]

    with np.errstate(invalid="ignore", divide="ignore"):
        defined = aggregated["spearmanr_n"] / aggregated["n_reps"]
    table["prop_spearman_defined"] = np.clip(defined, 0.0, 1.0)

    sort_keys = ["rho", "n", "method", "umap_n_neighbors", "dims"]
    table = table.sort_values(by=sort_keys, kind="stable").reset_index(drop=True)
    return table[MANUSCRIPT_COLUMNS]


def summarize(results_root: str | Path, output_dir: str | Path) -> dict[str, Path]:
    """Read every batch under ``results_root`` and write the summary CSVs."""
    root = Path(results_root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    batch_counts = _index_by_uuid(root, "params_dict")
    batch_df, warnings_list = load_batches(root)
    for message in warnings_list:
        logger.warning(message)

    diagnostics_files = _index_by_uuid(root, "corr_diagnostics")
    diagnostic_frames = []
    for batch_key, path in diagnostics_files.items():
        params_path = batch_counts.get(batch_key)
        if params_path is None:
            logger.warning("Orphan diagnostics file %s", path)
            continue
        params = pd.read_csv(params_path).iloc[0]
        frame = pd.read_csv(path)
        for key in DIAGNOSTIC_GROUP_KEYS:
            if key not in frame.columns and key in params.index:
                frame[key] = params[key]
        frame["seed"] = params["seed"]
        diagnostic_frames.append(frame)
    diag_df = (
        pd.concat(diagnostic_frames, ignore_index=True) if diagnostic_frames else pd.DataFrame()
    )
    if not diag_df.empty:
        identity = [*DIAGNOSTIC_GROUP_KEYS, "seed", "iteration"]
        diagnostic_values = [
            column for column in diag_df.columns if column not in DIAGNOSTIC_KEY_COLUMNS
        ]
        for _, group in diag_df.groupby(identity, dropna=False):
            if len(group) > 1 and len(group[diagnostic_values].drop_duplicates()) > 1:
                raise ValueError("Conflicting diagnostics for the same design and iteration")
        diag_df = diag_df.drop_duplicates(subset=identity)

    aggregated = aggregate(batch_df)
    diag_summary = summarise_diagnostics(diag_df)
    manuscript = build_manuscript_table(aggregated)

    paths = {
        "all_results": output / "all_results_block_corr.csv",
        "corr_summary": output / "corr_summary_block_corr.csv",
        "manuscript_table": output / "manuscript_table_block_corr.csv",
    }
    aggregated.to_csv(paths["all_results"], index=False)
    diag_summary.to_csv(paths["corr_summary"], index=False)
    manuscript.to_csv(paths["manuscript_table"], index=False)

    logger.info(
        "Summarized %s batches (%s diagnostics files) into %s",
        len(batch_counts),
        len(diagnostics_files),
        output,
    )
    return paths


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Aggregate the block-correlated-input experiment.")
    parser.add_argument(
        "--results-root",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "results_output_oriented_block_corr"),
        help="Directory holding the per-batch output folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for the summary CSVs (default: <results-root>/_summary).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s:%(name)s:%(message)s",
    )

    results_root = Path(args.results_root)
    if not results_root.is_dir():
        logger.error("Results root does not exist: %s", results_root)
        return 2

    output_dir = Path(args.output_dir) if args.output_dir else results_root / "_summary"
    paths = summarize(results_root, output_dir)
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

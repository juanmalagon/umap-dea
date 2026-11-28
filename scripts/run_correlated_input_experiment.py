"""Run the block-correlated-input robustness experiment.

Self-contained runner for the correlated-input check requested by the
reviewers. It does not modify ``scripts/run_sim.py``; it only reuses the
orientation-aware ground truth and the paper's UMAP neighborhood grid so the
new results stay comparable with the published ones.

Output layout, one directory per batch::

    <root>/rho_0p40/nr_sim_1000/gamma_0p5/umap_dea/N_050/n_0050/k_005/

Each directory holds ``params_dict_<uuid>.csv``, ``evaluation_df_<uuid>.csv``,
``summary_df_<uuid>.csv``, ``errors_list_<uuid>.csv``,
``corr_diagnostics_<uuid>.csv`` and ``run_config.json``.
"""

import os
import sys

# ``python scripts/run_correlated_input_experiment.py`` puts ``scripts/`` on sys.path,
# not the project root, so the package could resolve to a different checkout via
# an editable install. Prefer the tree this file belongs to.
_PROJECT_ROOT_STR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT_STR not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT_STR)

# Pin the BLAS/OpenMP thread pools before numpy is imported, exactly as
# scripts/run_sim.py does, so that parallel workers do not oversubscribe.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
from multiprocessing import Pool, cpu_count  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402
from uuid import uuid4  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

try:  # pragma: no cover - exercised when run as a script
    from scripts.run_all_experiments import k_options_for_n
    from scripts.run_sim import _design_score_for_orientation
except ImportError:  # pragma: no cover - direct script execution
    from run_all_experiments import k_options_for_n
    from run_sim import _design_score_for_orientation

from umap_dea import dea, dim_red, eval  # noqa: E402
from umap_dea.config import validate_nr_simulations, validate_output_count  # noqa: E402
from umap_dea.correlated_inputs import (  # noqa: E402
    DEFAULT_BLOCK_SIZE,
    MAX_BLOCK_SIZE,
    correlation_diagnostics,
    generate_data_dict_block_correlated,
    target_to_latent_correlation,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METHODS = ("pca", "umap")
REQUIRED_CONFIG_KEYS = (
    "N",
    "M",
    "alpha_1",
    "gamma",
    "sigma_u",
    "rts",
    "orientation",
    "nr_simulations",
    "seed",
)
# Column order of the per-batch summary, identical to scripts/run_sim.py.
SUMMARY_COLUMNS = [
    "dim_reduction_level",
    "dims",
    "mae_mean",
    "mae_std",
    "spearmanr_mean",
    "spearmanr_std",
    "pearsonr_mean",
    "pearsonr_std",
    "kendalltau_mean",
    "kendalltau_std",
    "nr_efficient_mean",
    "nr_efficient_std",
    "prop_efficient_mean",
    "prop_efficient_std",
    "nr_non_nan_mean",
    "nr_non_nan_std",
    "spearmanr_warning_count",
    "kendalltau_warning_count",
]


def _validate_target(rho: Any) -> float:
    """Validate a correlation target supplied on the command line or in JSON."""
    if isinstance(rho, bool) or not isinstance(rho, (int, float, np.integer, np.floating)):
        raise ValueError("input correlation must be a real number")
    value = float(rho)
    if not np.isfinite(value) or not 0.0 <= value < 1.0:
        raise ValueError("input correlation must satisfy 0 <= rho < 1")
    return value


def _resolve_alpha_1(value: Any, n_inputs: int) -> float:
    """Resolve ``alpha_1``, accepting the ``"1/N"`` shorthand."""
    if isinstance(value, str):
        if value.replace(" ", "").lower() == "1/n":
            return 1.0 / n_inputs
        raise ValueError(f"unsupported alpha_1 expression: {value!r}")
    alpha_1 = float(value)
    if not 0.0 < alpha_1 <= 1.0:
        raise ValueError("alpha_1 must satisfy 0 < alpha_1 <= 1")
    return alpha_1


def load_config(path: str | Path, n_inputs: int | None = None) -> dict[str, Any]:
    """Load and validate the experiment configuration.

    ``n_inputs`` overrides the configured number of inputs *before* ``alpha_1``
    is resolved, so the ``"1/N"`` shorthand follows the override.
    """
    path = Path(path)
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"configuration file {path} must contain a JSON object")
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"configuration file {path} is missing: {', '.join(missing)}")

    config = dict(config)
    validate_output_count(config["M"])
    if n_inputs is not None:
        config["N"] = int(n_inputs)
    config["N"] = int(config["N"])
    if config["N"] < 2:
        raise ValueError("N must be at least 2 so that a free input exists")

    config.setdefault("umap_min_dist", 0.1)
    config.setdefault("umap_metric", "euclidean")
    config.setdefault("block_size", DEFAULT_BLOCK_SIZE)
    config.setdefault("preserve_global_stream", True)
    config.setdefault("input_correlation", 0.4)

    config["block_size"] = int(config["block_size"])
    if not 1 <= config["block_size"] <= MAX_BLOCK_SIZE:
        raise ValueError(f"block_size must be between 1 and {MAX_BLOCK_SIZE}")
    config["input_correlation"] = _validate_target(config["input_correlation"])
    config["alpha_1"] = _resolve_alpha_1(config["alpha_1"], config["N"])

    validate_nr_simulations(config["nr_simulations"])
    config["seed"] = int(config["seed"])
    if config["orientation"] not in ("input", "output"):
        raise ValueError("orientation must be either 'input' or 'output'")
    if config["rts"] not in ("crs", "vrs"):
        raise ValueError("rts must be either 'crs' or 'vrs'")
    return config


def copula_seed(seed: int, iteration: int, rho: float) -> np.random.SeedSequence:
    """Derive the copula seed from the run seed, the iteration and rho only.

    ``pca`` and ``umap_n_neighbors`` are deliberately excluded: PCA and UMAP
    must observe the same input matrix for a given ``(seed, iteration, rho)``.
    """
    return np.random.SeedSequence([int(seed), int(iteration), int(round(float(rho) * 1000))])


def _k_label(n_dmus: int, k: int) -> str:
    """Return the paper's rule label for a neighborhood size, if it has one."""
    for value, label in k_options_for_n(n_dmus):
        if value == k:
            return label
    return "custom"


def build_run_matrix(
    config: dict[str, Any],
    rhos: list[float],
    n_values: list[int],
    k_values: list[int] | None = None,
    methods: tuple[str, ...] | list[str] = METHODS,
) -> list[dict[str, Any]]:
    """Expand the configuration into one dictionary per simulation batch."""
    methods = tuple(str(method).lower() for method in methods)
    unknown = sorted({method for method in methods if method not in METHODS})
    if unknown:
        raise ValueError(f"unknown methods: {unknown}")
    if not methods:
        raise ValueError("at least one method is required")
    if not rhos:
        raise ValueError("at least one correlation target is required")
    if not n_values:
        raise ValueError("at least one sample size is required")
    if k_values is not None and not k_values:
        raise ValueError("at least one UMAP neighborhood size is required")

    runs: list[dict[str, Any]] = []
    for rho in rhos:
        rho = _validate_target(rho)
        rho_latent = target_to_latent_correlation(rho)
        for n_dmus in n_values:
            n_dmus = int(n_dmus)
            if n_dmus < 3:
                raise ValueError("n must be at least 3")
            base = dict(config) | {
                "input_correlation": rho,
                "rho_latent": rho_latent,
                "n": n_dmus,
            }
            if "pca" in methods:
                runs.append(
                    base
                    | {
                        "pca": True,
                        "method": "pca_dea",
                        # PCA ignores this; keep the historical path value.
                        "umap_n_neighbors": 3,
                        "k_label": "not applicable",
                    }
                )
            if "umap" in methods:
                if k_values is not None:
                    grid = [int(k) for k in k_values]
                else:
                    grid = [k for k, _ in k_options_for_n(n_dmus)]
                for k in grid:
                    if k < 2:
                        raise ValueError("umap_n_neighbors must be at least 2")
                    if k >= n_dmus:
                        raise ValueError(
                            f"umap_n_neighbors ({k}) must be smaller than n ({n_dmus})"
                        )
                    runs.append(
                        base
                        | {
                            "pca": False,
                            "method": "umap_dea",
                            "umap_n_neighbors": k,
                            "k_label": _k_label(n_dmus, k),
                        }
                    )
    return runs


def results_dir_for(run: dict[str, Any], results_root: str | Path) -> Path:
    """Return the output directory for one batch."""
    rho_tag = f"rho_{float(run['input_correlation']):.2f}".replace(".", "p")
    gamma_tag = f"gamma_{run['gamma']}".replace(".", "p")
    return (
        Path(results_root)
        / rho_tag
        / f"nr_sim_{int(run['nr_simulations'])}"
        / gamma_tag
        / str(run["method"])
        / f"N_{int(run['N']):03d}"
        / f"n_{int(run['n']):04d}"
        / f"k_{int(run['umap_n_neighbors']):03d}"
    )


def run_one_iteration(run: dict[str, Any], iteration: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate one dataset, reduce it, solve DEA and evaluate.

    The global seed matches ``scripts/run_sim.py`` (``seed + iteration``) so the
    baseline comparison stays paired; the copula uses its own generator derived
    from ``(seed, iteration, rho)`` only.
    """
    validate_output_count(run["M"])
    np.random.seed(int(run["seed"]) + int(iteration))
    rng = np.random.default_rng(
        copula_seed(int(run["seed"]), int(iteration), float(run["input_correlation"]))
    )

    data_dict = generate_data_dict_block_correlated(
        n=int(run["n"]),
        N=int(run["N"]),
        M=int(run["M"]),
        alpha_1=float(run["alpha_1"]),
        gamma=float(run["gamma"]),
        sigma_u=float(run["sigma_u"]),
        input_correlation=float(run["input_correlation"]),
        block_size=int(run["block_size"]),
        rng=rng,
        preserve_global_stream=bool(run.get("preserve_global_stream", True)),
        verbose=False,
    )
    x = data_dict["x"]
    y = data_dict["y"]
    y_tilde = data_dict["y_tilde"]

    efficiency_score_by_design = _design_score_for_orientation(
        y=y,
        y_tilde=y_tilde,
        gamma=float(run["gamma"]),
        orientation=str(run["orientation"]),
    )

    embeddings = dim_red.create_embeddings(
        x=x,
        seed=int(run["seed"]),
        pca=bool(run["pca"]),
        umap_n_neighbors=int(run["umap_n_neighbors"]),
        umap_min_dist=float(run.get("umap_min_dist", 0.1)),
        umap_metric=str(run.get("umap_metric", "euclidean")),
    )

    efficiency_scores_dict = dea.calculate_dea_for_embeddings(
        embeddings_df_dict=embeddings["embeddings_df_dict"],
        y=y,
        rts=str(run["rts"]),
        orientation=str(run["orientation"]),
    )

    evaluation_df = eval.create_evaluation_df(
        efficiency_scores_dict=efficiency_scores_dict,
        efficiency_score_by_design=efficiency_score_by_design,
        dims_for_embedding_dict=embeddings["dims_for_embedding_dict"],
    )

    diagnostics: dict[str, Any] = correlation_diagnostics(
        x, n_free=int(run["N"]) - 1, block_size=int(run["block_size"])
    )
    diagnostics.update(
        {
            "iteration": int(iteration),
            "rho": float(run["input_correlation"]),
            "rho_latent": float(run["rho_latent"]),
            "N": int(run["N"]),
            "n": int(run["n"]),
            "method": str(run["method"]),
            "umap_n_neighbors": int(run["umap_n_neighbors"]),
        }
    )
    return evaluation_df, diagnostics


def run_simulation_wrapper(args: tuple[dict[str, Any], int]) -> dict[str, Any]:
    """Worker entry point: run one iteration and never raise."""
    run, iteration = args
    try:
        evaluation_df, diagnostics = run_one_iteration(run, iteration)
        result = {
            "evaluation_df": evaluation_df,
            "diagnostics": diagnostics,
            "error": None,
            "iteration": iteration,
        }
        gc.collect()
        return result
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Error in iteration %s: %s", iteration, exc)
        gc.collect()
        return {
            "evaluation_df": None,
            "diagnostics": None,
            "error": str(exc),
            "iteration": iteration,
        }


def _build_summary(evaluation_df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the per-batch summary of ``scripts/run_sim.py`` exactly."""
    summary_df = (
        evaluation_df.groupby(["dim_reduction_level", "dims"])
        .agg(
            {
                "mae": ["mean", "std"],
                "spearmanr": ["mean", "std"],
                "pearsonr": ["mean", "std"],
                "kendalltau": ["mean", "std"],
                "nr_efficient": ["mean", "std"],
                "prop_efficient": ["mean", "std"],
                "nr_non_nan": ["mean", "std"],
                "spearmanr_warning": "sum",
                "kendalltau_warning": "sum",
            }
        )
        .reset_index()
    )
    summary_df.columns = SUMMARY_COLUMNS
    return summary_df.sort_values(by=["dims", "dim_reduction_level"]).reset_index(drop=True)


def wrapper_function(
    run: dict[str, Any],
    results_dir: str | Path,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Run every iteration of one batch and stream the outputs to CSV.

    ``max_workers=1`` executes serially through the same code path as the
    parallel branch, which keeps smoke tests spawn-free and fast.
    """
    validate_nr_simulations(run["nr_simulations"])
    validate_output_count(run["M"])
    run_serial = str(uuid4())
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    reps = int(run["nr_simulations"])

    logger.info(
        "Batch %s: rho=%s n=%s method=%s k=%s",
        run_serial[:8],
        run["input_correlation"],
        run["n"],
        run["method"],
        run["umap_n_neighbors"],
    )
    logger.info("Replications: %s", reps)
    pd.DataFrame(run, index=[0]).to_csv(results_dir / f"params_dict_{run_serial}.csv", index=False)
    (results_dir / "run_config.json").write_text(
        json.dumps(run, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )

    evaluation_path = results_dir / f"evaluation_df_{run_serial}.csv"
    diagnostics_path = results_dir / f"corr_diagnostics_{run_serial}.csv"
    for stale in (evaluation_path, diagnostics_path):
        if stale.exists():
            stale.unlink()

    written = {"evaluation": False, "diagnostics": False}
    errors: list[int] = []

    def _consume(result: dict[str, Any]) -> None:
        if result["error"] is not None:
            errors.append(int(result["iteration"]))
            return
        evaluation_df = result["evaluation_df"]
        # The baseline wrapper adds the iteration column after run_simulation;
        # do the same here so downstream tooling sees an identical schema.
        evaluation_df["iteration"] = int(result["iteration"])
        evaluation_df.to_csv(
            evaluation_path,
            mode="a",
            header=not written["evaluation"],
            index=False,
        )
        written["evaluation"] = True
        pd.DataFrame([result["diagnostics"]]).to_csv(
            diagnostics_path,
            mode="a",
            header=not written["diagnostics"],
            index=False,
        )
        written["diagnostics"] = True

    if max_workers is None:
        n_processes = max(1, cpu_count() - 1)
    else:
        n_processes = max(1, int(max_workers))

    args_list = [(dict(run), iteration) for iteration in range(reps)]
    if n_processes == 1:
        for args in args_list:
            _consume(run_simulation_wrapper(args))
    else:
        batch_size = min(200, len(args_list))
        for start in range(0, len(args_list), batch_size):
            end = start + batch_size
            batch_args = args_list[start:end]
            with Pool(processes=n_processes) as pool:
                for result in pool.imap_unordered(run_simulation_wrapper, batch_args):
                    _consume(result)
            gc.collect()

    pd.DataFrame(errors, columns=["iteration"]).to_csv(
        results_dir / f"errors_list_{run_serial}.csv", index=False
    )

    summary_path = results_dir / f"summary_df_{run_serial}.csv"
    if written["evaluation"]:
        evaluation_df = pd.read_csv(evaluation_path)
        _build_summary(evaluation_df).to_csv(summary_path, index=False)
    else:
        raise RuntimeError(
            f"No successful evaluations: all {len(errors)} iterations failed. "
            f"See errors_list_{run_serial}.csv in {results_dir}."
        )

    logger.info("Batch %s complete. Errors: %s", run_serial[:8], len(errors))
    return {
        "run_serial": run_serial,
        "evaluation_path": evaluation_path if written["evaluation"] else None,
        "diagnostics_path": diagnostics_path if written["diagnostics"] else None,
        "summary_path": summary_path if written["evaluation"] else None,
        "n_errors": len(errors),
    }


def _format_run_matrix(runs: list[dict[str, Any]], results_root: str | Path) -> str:
    """Render the run matrix for ``--dry-run``."""
    lines = ["rho   n     method   k     batch directory"]
    for run in runs:
        lines.append(
            f"{run['input_correlation']:<5.2f} {run['n']:<5d} {run['method']:<8s} "
            f"{run['umap_n_neighbors']:<5d} {results_dir_for(run, results_root)}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description="Run the block-correlated-input robustness experiment."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "config_block_corr.json"),
        help="Path to the JSON configuration file.",
    )
    parser.add_argument("--rho", type=float, nargs="+", default=[0.4, 0.7])
    parser.add_argument("--n", type=int, nargs="+", default=None)
    parser.add_argument("--k", type=int, nargs="+", default=None)
    parser.add_argument("--methods", type=str, nargs="+", default=list(METHODS))
    parser.add_argument("--N", type=int, default=None, dest="n_inputs")
    parser.add_argument("--nr-simulations", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--results-root", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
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

    config = load_config(args.config, n_inputs=args.n_inputs)
    if args.nr_simulations is not None:
        validate_nr_simulations(args.nr_simulations)
        config["nr_simulations"] = args.nr_simulations
    n_values = args.n if args.n is not None else [int(config["n"])]
    runs = build_run_matrix(
        config,
        rhos=args.rho,
        n_values=n_values,
        k_values=args.k,
        methods=args.methods,
    )

    results_root = args.results_root or str(
        PROJECT_ROOT / f"results_{config['orientation']}_oriented_block_corr"
    )

    if args.dry_run:
        print(_format_run_matrix(runs, results_root))
        return 0

    for index, run in enumerate(runs, start=1):
        logger.info("=== Run %s/%s ===", index, len(runs))
        wrapper_function(run, results_dir_for(run, results_root), max_workers=args.max_workers)
    logger.info("All runs complete. Results under %s", results_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import argparse
import itertools
import json
import logging
import os
import subprocess
import sys
import tempfile
import time

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_RUN_SIMULATION_PATH = os.path.join(_SCRIPT_DIR, "run_simulation.py")
_DEFAULT_CONFIG = "configs/config.json"


logger = logging.getLogger(__name__)


def create_grid_search_config(base_config_path: str, param_grid: dict):
    """
    Generate all parameter combinations from grid.
    param_grid: dict with parameter names as keys and lists of values
    Example: {"N": [20, 50, 100, 200], "n": [20, 50, 100, 200]}
    """
    with open(base_config_path, "r") as f:
        base_config = json.load(f)

    # Get all combinations
    param_names = list(param_grid.keys())
    param_values = [param_grid[name] for name in param_names]

    combinations = list(itertools.product(*param_values))

    results = []
    for combo in combinations:
        config = base_config.copy()
        for param_name, value in zip(param_names, combo):
            config[param_name] = value
        results.append(config)

    return results


def run_grid_search(
    param_grid: dict,
    base_config: str = _DEFAULT_CONFIG,
    results_base_dir: str = "results_grid_search",
    verbose: bool = False,
):
    """Run simulations for all parameter combinations."""

    os.makedirs(results_base_dir, exist_ok=True)

    # Generate all configurations
    configs = create_grid_search_config(base_config, param_grid)
    total = len(configs)

    logger.info("Running %s parameter combinations...", total)
    log_level = "INFO" if verbose else "WARNING"

    grid_results = []
    start_time = time.monotonic()
    sim_times = []

    for i, config in enumerate(configs):
        sim_start = time.monotonic()

        param_info = ", ".join(f"{k}={config[k]}" for k in param_grid)
        logger.info(
            "[%s/%s] %s (elapsed: %s, ETA: %s)",
            i + 1,
            total,
            param_info,
            _fmt_duration(time.monotonic() - start_time),
            _eta(time.monotonic() - start_time, i + 1, total),
        )

        with tempfile.TemporaryDirectory(prefix="umap-dea-grid-") as temp_dir:
            temp_config_path = os.path.join(temp_dir, "config.json")
            with open(temp_config_path, "w") as f:
                json.dump(config, f, indent=2)

            # Run simulation with this config using the current Python env
            subprocess.run(
                [
                    sys.executable,
                    _RUN_SIMULATION_PATH,
                    "--config",
                    temp_config_path,
                    "--results-dir",
                    results_base_dir,
                    "--log-level",
                    log_level,
                ],
                check=True,
            )

        elapsed = time.monotonic() - sim_start
        sim_times.append(elapsed)
        logger.info(
            "  -> completed in %s (avg: %s per sim)",
            _fmt_duration(elapsed),
            _fmt_duration(sum(sim_times) / len(sim_times)),
        )

        grid_results.append(config)

    total_elapsed = time.monotonic() - start_time
    logger.info(
        "Completed all %s simulations in %s!",
        total,
        _fmt_duration(total_elapsed),
    )
    return grid_results


def _fmt_duration(seconds: float) -> str:
    """Format a duration in seconds to a human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(seconds, 60)
    if mins < 60:
        return f"{int(mins)}m {secs:.0f}s"
    hours, mins = divmod(mins, 60)
    return f"{int(hours)}h {int(mins)}m {secs:.0f}s"


def _eta(elapsed: float, done: int, total: int) -> str:
    """Estimate remaining time."""
    if done == 0:
        return "?"
    per_item = elapsed / done
    remaining = per_item * (total - done)
    return _fmt_duration(remaining)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for grid search over parameter combinations."""
    parser = argparse.ArgumentParser(
        description="Grid search over parameter combinations for UMAP-DEA."
    )
    parser.add_argument(
        "--config",
        default=_DEFAULT_CONFIG,
        help="Path to the base JSON configuration (default: configs/config.json).",
    )
    parser.add_argument(
        "--results-dir",
        default="results_grid_search",
        help="Directory for CSV outputs (default: results_grid_search in the current directory).",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show per-simulation detail (INFO level logs from subprocess).",
    )
    parser.add_argument(
        "--param-grid",
        type=str,
        default=None,
        help=(
            "JSON string of the parameter grid, e.g. "
            '\'{"N": [20, 50], "n": [20, 50]}\'. '
            "Defaults to N=[20,50,100,200], n=[20,50,100,200]."
        ),
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )

    if args.param_grid:
        param_grid = json.loads(args.param_grid)
    else:
        param_grid = {"N": [20, 50, 100, 200], "n": [20, 50, 100, 200]}

    run_grid_search(
        param_grid,
        base_config=args.config,
        results_base_dir=args.results_dir,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()

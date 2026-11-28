# Development Guide

This guide covers development, simulation workflows and releases. For a small
first run, start with the [README](README.md).

## Setup and checks

Python 3.12 is used in CI; the package requires Python 3.12 or newer.
From the repository root, create a virtual environment and install the
development dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Windows, use `.venv\Scripts\Activate.ps1` in PowerShell. Alternatively,
`make venv` uses `pyenv` and [.python-version](.python-version) to create
`.venv/`. Use `pip install -e ".[dev,jupyter]"` for notebook support.
[pyproject.toml](pyproject.toml) defines runtime dependencies and extras.

```bash
pytest                                 # full suite
pytest tests/test_eval.py              # focused tests
make test-cov                          # coverage report
make lint                              # black, isort and flake8 checks
make format                            # apply black and isort
make mypy                              # type checking
```

CI checks formatting and lint, runs tests and builds distributions on Python
3.12. Make targets use Unix shell commands and may require adjustment on Windows.
Add focused tests for new behavior and error cases, using shared fixtures from
[tests/conftest.py](tests/conftest.py) where appropriate.

## Pipeline

| Responsibility | Code |
|---|---|
| Configuration and synthetic data | [config.py](umap_dea/config.py), [dgp.py](umap_dea/dgp.py), [correlated_inputs.py](umap_dea/correlated_inputs.py) |
| PCA/UMAP embeddings and DEA | [dim_red.py](umap_dea/dim_red.py), [dea.py](umap_dea/dea.py) |
| Evaluation and summaries | [eval.py](umap_dea/eval.py), [run_sim.py](scripts/run_sim.py) |
| Aggregation, plots and reporting | [scripts/](scripts/), [comparison_data.py](umap_dea/comparison_data.py), [comparison_plot.py](umap_dea/comparison_plot.py) |

`run_sim.py` connects data generation, measurement and evaluation and writes the
batch CSVs. Keep simulation logic in the modules and runners, rather than only in
a notebook. Notebook-facing comparison helpers under [experiments/](experiments/)
reuse the package helpers but retain their own loading and output defaults.

## Stage 1 — Simulation

### Configuration model

[config.json](configs/config.json) is the default configuration;
[config_quickstart.json](configs/config_quickstart.json) is a small example. The
`SimulationConfig` fields are:

| Field | Meaning | Default |
|---|---|---|
| `N`, `M`, `n` | Inputs, outputs and decision-making units | Required; `M` must be `1` |
| `alpha_1` | First input elasticity: a float or `"1/N"` | Required |
| `gamma`, `sigma_u` | Production degree and inefficiency scale | Required |
| `rts`, `orientation` | `crs` or `vrs`; `input` or `output` | `crs`, `input` |
| `nr_simulations`, `seed` | Iterations and base seed | `1000`, `42` |
| `pca` | Use PCA rather than UMAP | `false` |
| `umap_n_neighbors`, `umap_min_dist`, `umap_metric` | UMAP settings | `15`, `0.1`, `euclidean` |

Validation checks `M`, `alpha_1`, `nr_simulations`, `rts` and `orientation`;
other invalid numerical values can fail later in the pipeline.

### Single batch and grid search

Run commands from the repository root:

```bash
python scripts/run_sim.py --config configs/config_quickstart.json --results-dir quickstart_results
python scripts/run_grid_search.py --param-grid '{"N": [20, 50], "n": [20, 50]}'
```

The installed `umap-dea-run` command is an alternative to
`scripts/run_grid_search.py`. Its config and output paths default to
`configs/config.json` and `results_grid_search/` relative to the current directory; use
`--config` and `--results-dir` to change them. Any configuration key can be
gridded; the default grid uses `N` and `n` values `20, 50, 100, 200`.

The single-batch runner seeds iteration `i` with `seed + i` and writes flat
CSV files matched by UUID: parameters, per-iteration evaluation, summary and
errors. The summary includes only successful iterations. If all iterations
fail, it writes parameters and errors, then exits with an error; grid search
stops on that error.

The runner defaults `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and
`OMP_NUM_THREADS` to `1` without overriding existing values. Set these before
starting Python if numerical libraries are already loaded.

### Full orientation study

The study runner executes 62 batches per orientation across 16 `(N, n)` cases.
These runs are expensive. Choose fresh output locations:

```bash
python scripts/run_all_experiments.py --orientation output --results-root reproduced_results/output
python scripts/postprocess_experiments.py --orientation output \
  --results-root reproduced_results/output \
  --output-csv reproduced_results/output_summary.csv \
  --plots-root reproduced_results/output_plots
```

Use `--orientation input` for the input-oriented study. Without explicit
paths, the runner uses `results_<orientation>_oriented_recomputed/`, and
post-processing writes a root-level aggregate and plots under
`experiments/plots/`; those defaults can overwrite existing outputs.
See the [correlated-input guide](docs/correlated-input.md) for that
experiment's design, commands and reproducibility settings.

## Measurement and evaluation

PCA standardizes inputs before reduction; seeded UMAP runs with one job. Both
produce non-negative embeddings. Reduction levels `half`, `sqrt`, `log` and
`ten_percent` are derived from `N`; dimensions at or above `n` are clamped to
`n - 2`. The unreduced `original` embedding is required by evaluation and
conventional DEA comparisons.

DEA scores are not rescaled. Numerically impossible scores (input scores above
1 or output scores below 1) become `NaN`; counts and proportions use valid
scores only.

| Orientation | Design reference | DEA score |
|---|---|---|
| Input | `(y / y_tilde) ** (1 / gamma)` | Input efficiency, at most 1 |
| Output | `y_tilde / y` | Output expansion factor, at least 1 |

Compare MAE only within an orientation. Per-iteration output includes `mae`,
`pearsonr`, `spearmanr`, `kendalltau`, `nr_non_nan`, `nr_efficient` and
`prop_efficient`, keyed by iteration, reduction label and dimension. Rank
correlations can be undefined for constant scores or too few valid observations;
their values are `NaN` and warning flags are set. Summaries group by reduction
label and dimension, reporting means, standard deviations and rank-correlation
warning counts. Check these counts and `prop_efficient` before interpreting
rankings: frontier saturation can make correlations uninformative.

## Results and reporting

Single batches and grid searches write flat CSVs; the full study writes a tree
organized by simulation count, gamma, method, `N`, `n` and neighborhood.
Saved study summaries are grouped under [analysis/](analysis/). Scripts write
new outputs to their configured destinations rather than updating these tables.

```bash
python scripts/organize_results.py
python scripts/aggregate_results.py --results-dir results/ --output all_results.csv
```

The organizer reads `results/` and **moves** recognized runs into a structured
tree. To organize grid-search results, first copy the desired CSVs into
`results/` without overwriting existing files. Conflicting copies are preserved
and reported; identical copies are deduplicated. `scripts/sort_results.py` is
a flatter alternative that also moves files and aborts on destination conflicts.
Aggregation recursively matches parameters and summaries by UUID.

`scripts/postprocess_experiments.py` aggregates and plots a full study;
`scripts/find_best_dim_reduction.py` reads `all_results.csv` from the project
root, while `scripts/find_best_params.py` accepts an aggregate with `--input`.
Use `--help` with the post-processing and best-parameters commands for options.

To regenerate the baseline plots from the dataset described in the
[README](README.md#data):

```bash
mkdir -p reproduced_results
python scripts/postprocess_experiments.py --orientation output \
  --results-root results_output_oriented_recomputed \
  --output-csv reproduced_results/baseline_summary.csv \
  --plots-root experiments/plots/output_oriented_recomputed
```

For an interactive baseline comparison, run
[compare_four_runs.ipynb](experiments/compare_four_runs.ipynb) from the
repository root or `experiments/`. It uses a local `all_results.csv` if present
in the working directory or its parent, otherwise the saved baseline summary.
Set `RESULTS_PATH` in the notebook to use another aggregate CSV.
Select runs and metrics in
[compare_four_runs_config.json](configs/compare_four_runs_config.json).
If a results file contains multiple values for a scenario setting such as
orientation or `sigma_u`, add that setting to the comparison config; plots reject
ambiguous scenario data instead of combining it.

For the correlated-input plots, run
[compare_four_runs_block_corr.ipynb](experiments/compare_four_runs_block_corr.ipynb)
after extracting the data; its settings are in
[compare_four_runs_block_corr_config.json](configs/compare_four_runs_block_corr_config.json).
Generated plots under `experiments/plots/` are ignored by Git.

For LaTeX reports, inspect the aggregated results first:

```bash
bash scripts/latex/generate_all.sh
python scripts/latex/generate_appendix_v2.py \
  analysis/baseline/all_results_output_oriented_recomputed.csv tex/appendix_complete_results.tex
```

The shell pipeline reads organized results under `results/` and writes `tex/`;
incomplete runs can be skipped. Its `--clean` option deletes existing `.tex`
files under `tex/`. The standalone appendix accepts an aggregate CSV and
requires the LaTeX packages `booktabs`, `makecell` and `longtable`.

When changing result columns or paths, update the runner, aggregation,
reporting consumers and relevant tests together.

## Versioning and releases

[setuptools-scm](https://github.com/pypa/setuptools-scm) derives versions from
Git tags; there is no version to bump by hand. A `vX.Y.Z` tag produces `X.Y.Z`;
later commits receive a development version. An unpacked source distribution
uses its recorded metadata; a raw archive without Git metadata uses the
configured fallback. Development and release-candidate tags also affect
subsequent derived versions.

```bash
make version
python -c "import umap_dea; print(umap_dea.__version__)"
```

The first command derives the current Git version; the second reads installed
metadata. Reinstall `pip install -e ".[dev]"` after switching branches or
tagging if installed metadata is stale. A leftover `umap_dea.egg-info/` can
also shadow installed metadata. Builds need access to build requirements;
when those are already installed, `python -m build --no-isolation` works
without build isolation.

The branch policy is: feature branches merge into `development`, release-ready
`development` merges into `main`, and release tags are created on `main`.
Development tags may be used on `development` to pre-announce a release.
Before sharing, confirm the destination, files and Git history are appropriate.

1. Merge the release-ready work into `development` and check CI.
2. Merge `development` into `main` and create an annotated `vX.Y.Z` tag.
3. Build with `python -m build` and verify distribution versions and contents.
4. Push `main` and the specific tag after review.

The [release workflow](.github/workflows/release.yml) builds distributions and
creates a GitHub Release for pushed `v*` tags except those containing `dev`.
It does not enforce the branch policy, publish to PyPI or mark release
candidates as prereleases. Use a full Git checkout with tags when deriving
versions; shallow checkouts can give incorrect results.

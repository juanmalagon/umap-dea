# Experiment guide

This guide covers the simulation commands and results available in UMAP-DEA.
For installation and a small first run, start with the [README](../README.md).

## Configure a simulation

Edit a copy of a JSON configuration in [configs/](../configs/). The main
settings are:

| Setting | Meaning |
|---|---|
| `N`, `n` | Number of inputs and decision-making units |
| `M` | Number of outputs; this project supports one output (`1`) |
| `pca` | `true` selects PCA; `false` selects UMAP |
| `orientation`, `rts` | DEA orientation (`input` or `output`) and returns to scale (`crs` or `vrs`) |
| `nr_simulations`, `seed` | Number of repetitions and starting random seed |
| `alpha_1`, `gamma`, `sigma_u` | Parameters of the synthetic data-generating design |
| `umap_n_neighbors`, `umap_min_dist`, `umap_metric` | UMAP settings; not used when `pca` is `true` |

`configs/config.json` is the standard example configuration. The smaller
`configs/config_quickstart.json` is intended only to verify an installation.

Run one configured simulation from the repository root:

```bash
python scripts/run_simulation.py \
  --config configs/config.json \
  --results-dir results/example
```

Run a parameter grid with the same base configuration:

```bash
python scripts/run_grid_search.py \
  --config configs/config.json \
  --param-grid '{"N": [20, 50], "n": [20, 50]}' \
  --results-dir results/grid
```

The grid command runs one simulation for every combination of the selected
values. Its output directory should be separate from other runs.

## Run and summarize the full study

The full study covers multiple combinations of input and unit counts and can
take a long time. Choose a new results location before starting:

```bash
python scripts/run_all_experiments.py \
  --orientation output \
  --results-root results/output-study
```

Use `--orientation input` for input-oriented DEA. Aggregate the completed runs
and generate comparison plots with:

```bash
python scripts/postprocess_experiments.py \
  --orientation output \
  --results-root results/output-study \
  --output-csv results/output-study-summary.csv \
  --plots-root results/output-study-plots
```

## Read the results

Each iteration compares DEA scores with the reference scores implied by the
synthetic design. Mean absolute error (`mae`) measures the size of the
difference, so smaller values indicate closer scores. Pearson, Spearman, and
Kendall correlations measure agreement in levels or rankings; values nearer
`1` indicate stronger positive agreement.

The summary also reports the proportion of units estimated to be efficient.
When many units lie on the estimated frontier, rank correlations can be
undefined or based on few non-frontier units. Check the valid counts and
warning counts alongside correlation values. Failed iteration numbers are
recorded in the matching `errors_list` CSV.

The random seed supports repeatable runs in the same software environment.
Numerical results may differ across dependency versions or platforms.

## Existing analyses

Selected baseline results are in [analysis/baseline/](../analysis/baseline/).
The correlated-input experiment, its assumptions, and commands are described in
the [correlated-input guide](correlated-input.md). The repository also includes
notebooks under [experiments/](../experiments/) for exploring and comparing
results.

# UMAP-DEA

[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)

UMAP-DEA is a simulation framework for studying UMAP and PCA as dimensionality
reduction steps before Data Envelopment Analysis (DEA). It generates synthetic
data, estimates efficiency and compares the estimates with the design reference.

## Installation

Python 3.12 or newer is required. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`
(PowerShell) or `.venv\Scripts\activate.bat` (cmd). For notebooks, install
`pip install -e ".[jupyter]"` instead.

## Quick start

Run a small, fixed-seed PCA simulation from the repository root:

```bash
python scripts/run_sim.py --config configs/config_quickstart.json --results-dir quickstart_results
```

[config_quickstart.json](configs/config_quickstart.json) runs two iterations as a smoke
test, not a statistically meaningful study. Edit a copy of the configuration
for your own runs; [config.json](configs/config.json) is the default and runs 1,000
iterations. See the [configuration reference](DEVELOPMENT.md#configuration-model)
for the available settings.

The command writes four CSV files in `quickstart_results/`, matched by UUID:

| File | Contents |
|---|---|
| `params_dict_<UUID>.csv` | Run parameters |
| `evaluation_df_<UUID>.csv` | Metrics for each iteration and embedding |
| `summary_df_<UUID>.csv` | Aggregated metrics |
| `errors_list_<UUID>.csv` | Failed iterations |

For the quick start, expect iterations `0` and `1` and an empty error list.
Summaries include only successful iterations; if all fail, the command exits
with an error after writing the parameters and error list. Seeds support
reproducibility within the same software environment, but dependency versions
and platforms can affect results.

For parameter sweeps, full studies, output interpretation and reporting, see
the [development guide](DEVELOPMENT.md#stage-1--simulation). Full studies are
computationally expensive; use fresh output directories to avoid overwriting
existing results.

## Repository

| Path | Purpose |
|---|---|
| [umap_dea/](umap_dea/) | Simulation, DEA, evaluation and comparison code |
| [scripts/](scripts/) | Simulation, analysis and reporting commands |
| [experiments/](experiments/) | Notebooks and exploratory helpers |
| [configs/](configs/) | Simulation and comparison configurations |
| [tests/](tests/) | Automated tests |
| [DEVELOPMENT.md](DEVELOPMENT.md) | Pipeline, contributor and release guide |
| [docs/correlated-input.md](docs/correlated-input.md) | Correlated-input experiment guide |

## Data

The [Zenodo dataset](https://doi.org/10.5281/zenodo.24572242) contains the
baseline and block-correlated simulation batches. The repository retains the
[baseline summaries](analysis/baseline/) and
[block-correlated summaries](analysis/correlated-input/).

Download both ZIPs from Zenodo and extract the batches from the repository
root. `-n` preserves any existing files:

```bash
unzip -n /path/to/baseline-data.zip 'results_output_oriented_recomputed/*' -d .
unzip -n /path/to/correlated-input-data.zip 'results_output_oriented_block_corr/rho_*/*' -d .
```

For a complete batch restore, use a fresh checkout; `-n` does not replace existing
files. The extracted batches are ignored by Git. See the
[correlated-input guide](docs/correlated-input.md) for experiment
details. Plots can be regenerated from these data; see the
[reporting guide](DEVELOPMENT.md#results-and-reporting).

## Development

Install development dependencies and run the tests:

```bash
pip install -e ".[dev]"
pytest
```

See [DEVELOPMENT.md](DEVELOPMENT.md) for setup, testing and release procedures.

## Citation

If you use this repository in academic work, please cite the associated paper
or repository as appropriate.

```bibtex
@article{malagon2025dimensionality,
   title={Dimensionality Reduction in Data Envelopment Analysis using Uniform Manifold Approximation and Projection},
   author={Malagon J, Grigoriev A, Haelermans C},
   year={2025}
}
```

## License

[Apache License 2.0](LICENSE).

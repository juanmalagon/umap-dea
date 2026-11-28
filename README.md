# UMAP-DEA

UMAP-DEA is a research simulation project comparing data envelopment analysis
(DEA) efficiency estimates made after reducing input dimensions with UMAP or
principal component analysis (PCA). It uses synthetic data with known
reference scores, so the estimates can be evaluated against the data-generating
design.

## Install

Python 3.12 or newer is required. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

For the included Jupyter notebooks, install the optional notebook dependencies:

```bash
python -m pip install -e ".[jupyter]"
```

## Try a small run

Run the included two-iteration example:

```bash
python scripts/run_simulation.py \
  --config configs/config_quickstart.json \
  --results-dir quickstart_results
```

This is a quick check that the software runs, not a statistically meaningful
study. The run writes CSV files with a shared unique identifier:

| File | Contents |
|---|---|
| `params_dict_<ID>.csv` | Settings used for the run |
| `evaluation_df_<ID>.csv` | Evaluation metrics for each iteration |
| `summary_df_<ID>.csv` | Metrics summarized across successful iterations |
| `errors_list_<ID>.csv` | Iterations that failed, if any |

Use a separate results directory for each run to keep outputs organized. For
configuration options, larger studies, and guidance on reading the results, see
the [experiment guide](docs/experiment-guide.md).

## Results and data

The repository includes selected result summaries in [analysis/](analysis/).
Simulation data for reproducing the published analyses is available from the
[Zenodo record](https://doi.org/10.5281/zenodo.24572242). The
[correlated-input guide](docs/correlated-input.md) describes that experiment.

## Citation

If you use the research findings, cite the associated paper. If you use the
software, cite this repository as well.

```bibtex
@article{malagon2025dimensionality,
  title={Dimensionality Reduction in Data Envelopment Analysis using Uniform Manifold Approximation and Projection},
  author={Malagon, J. and Grigoriev, A. and Haelermans, C.},
  year={2025}
}
```

## License

This project is released under the [Apache License 2.0](LICENSE).

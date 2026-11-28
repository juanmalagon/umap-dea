# Block-correlated input experiment

This robustness check asks whether the UMAP-DEA versus PCA-DEA comparison
changes when inputs are correlated. It uses the same frontier, inefficiency
term, DEA programs and evaluation metrics as the baseline.

## What is available

The [Zenodo dataset](https://doi.org/10.5281/zenodo.24572242) contains four
correlated-input batches at `N=50`, `n=50`, `rho=0.7`: PCA and UMAP with
`k=5, 7, 25`, each with 1,000 replications. The repository includes the
[manuscript table](../analysis/correlated-input/manuscript_table_block_corr.csv)
and [correlation summary](../analysis/correlated-input/corr_summary_block_corr.csv)
for these batches. The dataset also contains the output-oriented baseline.
See the [README](../README.md#data) for download and extraction instructions.

The broader design uses `rho=0.4` and `0.7` with `n=50, 125, 200, 500`;
`rho=0.0` is a planned control. Those additional 1,000-replication scenarios
are not included in the dataset. They are needed before drawing a
conclusion across the full design.

## Design and reproducibility

The baseline draws free inputs independently from `U(0.1, 1)`; the correlated
DGP draws them using a Gaussian copula. Contiguous blocks of at most ten free
inputs have the target within-block Pearson correlation; across-block
population correlation is zero. At `N=50` the 49 free inputs form blocks
`10/10/10/10/9`. Input column `0` is derived from the frontier, not drawn
from the copula; its correlation is reported separately.

The saved runs use output orientation, `vrs`, `gamma=0.5`, `alpha_1=0.25`,
`sigma_u=0.1`, base seed `42`, block size `10` and
`preserve_global_stream=true`. See
[config_block_corr.json](../configs/config_block_corr.json) and each batch's
`run_config.json`.

- The global seed per iteration is `seed + iteration`; the copula uses
  `SeedSequence([seed, iteration, round(1000 * rho)])`.
- The copula seed does not depend on method or neighborhood size, so PCA and
  UMAP see the same inputs for a given setting and iteration.
- With `preserve_global_stream=true`, `alpha`, `beta`, `y_tilde` and `y`
  match the baseline for the same seed and iteration; only `x` changes.
- The runner defaults `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and
  `OMP_NUM_THREADS` to `1` without overriding existing values. Set them before
  starting Python to enforce a limit.

## Run and summarize

From the repository root in an activated environment, inspect the matrix and
run a small smoke test:

```bash
python scripts/run_block_corr_experiment.py --dry-run --n 50 125 200 500
python scripts/run_block_corr_experiment.py \
  --config configs/config_block_corr.json --rho 0.4 0.7 --n 10 --N 10 \
  --methods pca --nr-simulations 2 --results-root /tmp/block_corr_smoke \
  --max-workers 1
```

To reproduce the configuration of the saved four-batch comparison, choose a
fresh destination:

```bash
python scripts/run_block_corr_experiment.py \
  --config configs/config_block_corr.json --rho 0.7 --n 50 --N 50 \
  --methods pca umap --k 5 7 25 --nr-simulations 1000 \
  --results-root reproduced_results/block_corr
python scripts/summarize_block_corr.py \
  --results-root reproduced_results/block_corr \
  --output-dir reproduced_results/block_corr_summary
```

For the broader planned matrix, use `--rho 0.0 0.4 0.7 --n 50 125 200 500`
and omit `--k` to use the neighborhood rules. Run in stages before committing
to 1,000 replications: the full matrix is computationally expensive.
Use fresh output directories to avoid overwriting existing results. Seeds and
configuration do not guarantee identical results across software environments
or platforms.

Each batch has parameter, evaluation, summary, error and correlation
diagnostic CSVs, plus `run_config.json`. If all iterations fail, the runner
writes parameters and errors and exits with an error. The summarizer requires
the parameter, error, evaluation and summary CSVs, separates different settings
and rejects overlapping iteration seeds within a setting. It computes each
metric's mean and Monte Carlo standard error from its defined values, reports
their count as `<metric>_n`, and counts shared paired diagnostics once.

## Reading the evidence

The tracked 1,000-replication correlation summary reports mean within-block
correlation `0.697`, mean between-block absolute correlation `0.114`, and
derived-input mean absolute correlation `0.145`. At `n=50`, the approximate
finite-sample null benchmark for mean absolute correlation is
`0.8 / sqrt(n - 1) = 0.114`: a nonzero sample absolute correlation does not
contradict zero across-block population correlation.

### Definedness

High-dimensional DEA scores can be nearly constant when most DMUs reach the
frontier, making rank correlations undefined or based on very few observations.
For example, the PCA summary has defined Spearman correlations in only
56 of 1,000 `half` iterations and 2 of 1,000 `original` iterations. Check
`prop_spearman_defined`, warning counts and metric-specific counts before
ranking methods. MAE remains defined in such cases but is not a substitute for
a rank correlation.

For a comparison, report the metric means, Monte Carlo errors and defined
counts by scenario and reduction level. A paired difference should be evaluated
using matching per-iteration observations and their covariance; the marginal
standard errors alone do not measure its uncertainty.

## Limitations

The block structure is a modeling choice, not a calibrated empirical
correlation matrix. The Gaussian copula has symmetric dependence and no tail
dependence. The target applies to the population correlations of the free
uniform inputs; sample correlations vary, and the derived input is not
controlled by that target. With fewer than 11 inputs there is one block and
between-block diagnostics are `NaN`.

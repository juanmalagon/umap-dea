# Correlated-input experiment

This experiment tests whether the comparison between UMAP-DEA and PCA-DEA
changes when synthetic input variables are correlated. It uses a block
structure: groups of input variables share a target correlation, while
different groups are generated independently. The target applies to the
generated free inputs; one input is derived from the production design and is
reported separately.

The design is synthetic, not calibrated to a particular real-world dataset.
Sample correlations vary around their targets. Treat this experiment as a
robustness check, not as evidence that the same relationships hold in observed
data.

## Preview and run

Preview the default experiment matrix without starting simulations:

```bash
python scripts/run_correlated_input_experiment.py --dry-run
```

To reproduce the included comparison at `N=50`, `n=50`, and target correlation
`0.7`, use a fresh output directory:

```bash
python scripts/run_correlated_input_experiment.py \
  --config configs/config_block_corr.json \
  --rho 0.7 \
  --n 50 \
  --N 50 \
  --methods pca umap \
  --k 5 7 25 \
  --nr-simulations 1000 \
  --results-root results/correlated-input
```

For a quick check, lower `--nr-simulations` and use a temporary results
directory. Once runs are complete, summarize them:

```bash
python scripts/summarize_correlated_input_results.py \
  --results-root results/correlated-input \
  --output-dir results/correlated-input-summary
```

The summary command writes aggregate results, correlation diagnostics, and a
compact comparison table. The included CSV summaries are in
[analysis/correlated-input/](../analysis/correlated-input/). The
[Zenodo record](https://doi.org/10.5281/zenodo.24572242) contains the associated
simulation data.

## Interpret comparisons

Check the number of valid observations for each metric before comparing
methods. In particular, many units on the DEA frontier can make rank
correlations undefined. For paired comparisons, compare methods on matching
iterations rather than treating their separate summary errors as a paired
uncertainty estimate.

The configured matrix can be expanded with `--rho` and `--n`. Larger matrices
and more repetitions require substantially more computation. See
`python scripts/run_correlated_input_experiment.py --help` for available options.

import pytest

from scripts.latex.generate_appendix_v2 import render_appendix


def _row(*, pca="False", level="original", n="50", mae="0.5"):
    return {
        "N": "10",
        "n": n,
        "pca": pca,
        "umap_n_neighbors": "5",
        "dim_reduction_level": level,
        "dims": "10" if level == "original" else "5",
        "mae_mean": mae,
        "spearmanr_mean": "0.5",
        "pearsonr_mean": "0.5",
        "kendalltau_mean": "0.5",
        "prop_efficient_mean": "0.5",
    }


def test_appendix_has_valid_caption_and_one_baseline_per_scenario():
    rows = [
        _row(pca="True"),
        _row(),
        _row(mae="0.5000000000000001"),
        _row(pca="True", level="half"),
        _row(level="half"),
        _row(n="100"),
    ]
    output = render_appendix(rows)

    assert r"Complete Monte Carlo results for $N=10$ inputs." in output
    assert output.count("\t\tDEA & 50 &") == 1
    assert output.count("\t\tDEA & 100 &") == 1
    assert output.count("\t\tPCA-DEA & 50 &") == 1
    assert output.count("\t\tUMAP-DEA & 50 &") == 1


def test_appendix_rejects_conflicting_baselines():
    with pytest.raises(ValueError, match="Conflicting original DEA"):
        render_appendix([_row(), _row(pca="True", mae="0.8")])


def test_baselines_preserve_distinct_designs_and_equivalent_missing_values():
    first = _row(mae="")
    same = _row(pca="True", mae="NaN")
    other = _row(mae="0.8") | {"gamma": "1.0"}
    first["gamma"] = same["gamma"] = "0.5"

    output = render_appendix([first, same, other])

    assert output.count("\t\tDEA & 50 &") == 2
    assert "n.a." in output

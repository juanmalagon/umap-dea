from scripts.aggregate_results import find_pairs


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def test_find_pairs_matches_complete_runs_recursively(tmp_path):
    params = _write(
        tmp_path / "nested" / "params_dict_a1b2.csv",
        "pca,N\nTrue,10\n",
    )
    summary = _write(
        tmp_path / "other" / "summary_df_a1b2.csv",
        "dim_reduction_level,dims\noriginal,10\n",
    )
    _write(tmp_path / "params_dict_incomplete.csv", "pca,N\nTrue,10\n")
    _write(tmp_path / "evaluation_df_unrelated.csv", "iteration,mae\n0,0.1\n")

    assert find_pairs(tmp_path) == {
        "a1b2": {"params": params, "summary": summary},
    }

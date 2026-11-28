from pathlib import Path

import pytest

from scripts import sort_results


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def test_destination_conflict_aborts_before_moving_any_files(tmp_path, monkeypatch):
    monkeypatch.setattr(sort_results, "RESULTS_DIR", tmp_path)
    first_params = _write(tmp_path / "params_dict_aaa.csv", "pca,umap_n_neighbors\nTrue,\n")
    first_result = _write(tmp_path / "evaluation_df_aaa.csv", "first source\n")
    second_params = _write(tmp_path / "params_dict_bbb.csv", "pca,umap_n_neighbors\nTrue,\n")
    second_result = _write(tmp_path / "evaluation_df_bbb.csv", "second source\n")
    conflict = _write(tmp_path / "pca_dea" / second_result.name, "existing data\n")

    with pytest.raises(FileExistsError, match="no files were moved"):
        sort_results.main()

    assert first_params.exists()
    assert first_result.read_text() == "first source\n"
    assert second_params.exists()
    assert second_result.read_text() == "second source\n"
    assert conflict.read_text() == "existing data\n"
    assert not (tmp_path / "pca_dea" / first_result.name).exists()


def test_sort_results_moves_files_when_destinations_are_clear(tmp_path, monkeypatch):
    monkeypatch.setattr(sort_results, "RESULTS_DIR", tmp_path)
    params = _write(tmp_path / "params_dict_abc.csv", "pca,umap_n_neighbors\nTrue,\n")
    result = _write(tmp_path / "evaluation_df_abc.csv", "result\n")

    sort_results.main()

    assert not params.exists()
    assert not result.exists()
    assert (tmp_path / "pca_dea" / params.name).read_text() == "pca,umap_n_neighbors\nTrue,\n"
    assert (tmp_path / "pca_dea" / result.name).read_text() == "result\n"

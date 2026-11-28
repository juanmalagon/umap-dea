import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import organize_results


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def test_conflicting_duplicates_abort_before_modifying_results(tmp_path, monkeypatch):
    monkeypatch.setattr(organize_results, "RESULTS_DIR", tmp_path)
    params = _write(tmp_path / "a" / "params_dict_abc.csv", "pca,N,n\nTrue,10,20\n")
    first = _write(tmp_path / "a" / "evaluation_df_abc.csv", "first\n")
    identical = _write(tmp_path / "b" / "evaluation_df_abc.csv", "first\n")
    conflict = _write(tmp_path / "c" / "evaluation_df_abc.csv", "different\n")
    monkeypatch.setattr(
        organize_results,
        "discover_all_csv_files",
        lambda root: [params, first, identical, conflict],
    )

    with pytest.raises(ValueError, match="Conflicting"):
        organize_results.main()

    assert params.read_text() == "pca,N,n\nTrue,10,20\n"
    assert first.read_text() == identical.read_text() == "first\n"
    assert conflict.read_text() == "different\n"


def test_identical_duplicates_are_still_removed(tmp_path):
    params = _write(tmp_path / "params_dict_abc.csv", "pca,N,n\nTrue,10,20\n")
    first = _write(tmp_path / "a" / "evaluation_df_abc.csv", "same\n")
    duplicate = _write(tmp_path / "b" / "evaluation_df_abc.csv", "same\n")

    groups = organize_results.group_and_deduplicate([params, first, duplicate])

    assert groups == {"abc": [params, first]}
    assert first.read_text() == "same\n"
    assert not duplicate.exists()


def test_destination_conflict_does_not_overwrite_either_file(tmp_path, monkeypatch):
    monkeypatch.setattr(organize_results, "RESULTS_DIR", tmp_path)
    params = _write(tmp_path / "params_dict_abc.csv", "pca,N,n\nTrue,10,20\n")
    source = _write(tmp_path / "evaluation_df_abc.csv", "source\n")
    destination = _write(
        organize_results.dest_dir_for("True", "10", "20") / source.name, "destination\n"
    )

    with pytest.raises(FileExistsError, match="Conflicting"):
        organize_results.move_to_structure({"abc": [source, params]})

    assert source.read_text() == "source\n"
    assert destination.read_text() == "destination\n"
    assert params.exists()


def test_organizer_verifies_moved_files_and_preserves_unorganized_csvs(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(organize_results, "RESULTS_DIR", tmp_path)
    params = _write(
        tmp_path / "params_dict_abc.csv",
        "pca,N,n,umap_n_neighbors,gamma,nr_simulations\nTrue,10,20,3,0.5,2\n",
    )
    evaluation = _write(tmp_path / "evaluation_df_abc.csv", "data\n")
    orphan = _write(tmp_path / "evaluation_df_def.csv", "orphan\n")
    other = _write(tmp_path / "notes.csv", "notes\n")

    organize_results.main()

    destination = organize_results.dest_dir_for("True", "10", "20", "3", "0.5", "2")
    assert (destination / params.name).exists()
    assert (destination / evaluation.name).read_text() == "data\n"
    assert orphan.read_text() == "orphan\n"
    assert other.read_text() == "notes\n"
    assert "All files verified" in capsys.readouterr().out


def test_verify_structure_fails_if_params_are_missing(tmp_path):
    missing = tmp_path / "params_dict_abc.csv"

    assert not organize_results.verify_structure({"abc": [missing]})


def test_organizer_stops_without_cleanup_after_move_error(tmp_path, monkeypatch):
    monkeypatch.setattr(organize_results, "RESULTS_DIR", tmp_path)
    params = _write(
        tmp_path / "params_dict_abc.csv",
        "pca,N,n,umap_n_neighbors,gamma,nr_simulations\nTrue,10,20,3,0.5,2\n",
    )
    evaluation = _write(tmp_path / "evaluation_df_abc.csv", "data\n")
    orphan = _write(tmp_path / "evaluation_df_def.csv", "orphan\n")

    def fail_move(*args):
        raise OSError("move failed")

    monkeypatch.setattr(organize_results.shutil, "move", fail_move)

    with pytest.raises(RuntimeError, match="cleanup was skipped"):
        organize_results.main()

    assert params.exists()
    assert evaluation.read_text() == "data\n"
    assert orphan.read_text() == "orphan\n"


def test_cli_exits_with_error_for_conflicting_files(tmp_path):
    script = tmp_path / "scripts" / "organize_results.py"
    script.parent.mkdir()
    shutil.copy2(Path(organize_results.__file__), script)
    first = _write(tmp_path / "results" / "a" / "evaluation_df_abc.csv", "first\n")
    second = _write(tmp_path / "results" / "b" / "evaluation_df_abc.csv", "different\n")

    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)

    assert result.returncode != 0
    assert "Conflicting files" in result.stderr
    assert str(first) in result.stderr
    assert str(second) in result.stderr
    assert first.read_text() == "first\n"
    assert second.read_text() == "different\n"

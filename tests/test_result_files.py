from scripts._result_files import extract_uuid, read_params_row
from scripts.latex._utils import extract_uuid as extract_latex_uuid


def test_extract_uuid_requires_a_complete_result_filename():
    assert extract_uuid("params_dict_abc-123.csv") == "abc-123"
    assert extract_uuid("EVALUATION_DF_ABC.CSV") == "ABC"
    assert extract_uuid("backup_params_dict_abc.csv") is None
    assert extract_uuid("params_dict_abc.csv.backup") is None


def test_read_params_row_supports_quoted_csv_values(tmp_path):
    params_file = tmp_path / "params.csv"
    params_file.write_text('note,pca,umap_n_neighbors\n"comma, value",False,5\n')

    assert read_params_row(params_file) == {
        "note": "comma, value",
        "pca": "False",
        "umap_n_neighbors": "5",
    }


def test_latex_uuid_extractor_keeps_empty_string_fallback():
    assert extract_latex_uuid("summary_df_a1b2.csv") == "a1b2"
    assert extract_latex_uuid("unknown_a1b2.csv") == ""

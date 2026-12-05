import shutil
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath


def test_source_distribution_contains_project_files_and_metadata(tmp_path):
    root = Path(__file__).resolve().parent.parent
    source = tmp_path / "source"
    source.mkdir()
    files = (
        "pyproject.toml",
        "MANIFEST.in",
        "README.md",
        "LICENSE",
        "configs/config.json",
        "configs/config_block_corr.json",
        "configs/config_quickstart.json",
        "umap_dea/__init__.py",
        "umap_dea/config.py",
        "scripts/__init__.py",
        "scripts/_result_files.py",
        "scripts/run_simulation.py",
    )
    for name in files:
        destination = source / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, destination)

    generated_files = (
        "all_results_example.csv",
        "analysis/best_params.csv",
        "experiments/plots/example.png",
        "results_output_oriented_recomputed/example.csv",
        "results_output_oriented_block_corr/example.csv",
        "tex/generated_table.tex",
    )
    for name in generated_files:
        destination = source / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("generated output\n", encoding="utf-8")

    subprocess.run(["git", "init", "--quiet"], cwd=source, check=True)
    subprocess.run(["git", "add", "-f", "."], cwd=source, check=True)

    output = tmp_path / "dist"
    result = subprocess.run(
        [sys.executable, "-m", "build", "--sdist", "--no-isolation", "--outdir", str(output)],
        cwd=source,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert result.returncode == 0, result.stdout

    archives = list(output.glob("*.tar.gz"))
    assert len(archives) == 1
    with tarfile.open(archives[0], "r:gz") as archive:
        paths = {PurePosixPath(*PurePosixPath(name).parts[1:]) for name in archive.getnames()}
        metadata_name = next(name for name in archive.getnames() if name.endswith("/PKG-INFO"))
        metadata = archive.extractfile(metadata_name).read().decode()

    assert {
        PurePosixPath("README.md"),
        PurePosixPath("configs/config.json"),
        PurePosixPath("configs/config_block_corr.json"),
        PurePosixPath("configs/config_quickstart.json"),
        PurePosixPath("scripts/_result_files.py"),
        PurePosixPath("scripts/run_simulation.py"),
        PurePosixPath("umap_dea/config.py"),
    } <= paths
    assert not {PurePosixPath(name) for name in generated_files} & paths

    project_urls = (
        "Project-URL: Homepage, https://github.com/juanmalagon/umap-dea",
        "Project-URL: Repository, https://github.com/juanmalagon/umap-dea.git",
        "Project-URL: Documentation, https://github.com/juanmalagon/umap-dea#readme",
        "Project-URL: Issues, https://github.com/juanmalagon/umap-dea/issues",
    )
    assert all(project_url in metadata for project_url in project_urls)

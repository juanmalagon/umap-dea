"""
Sort results in /results/ into subfolders based on configuration parameters.

- Splits into /results/pca_dea/ (pca=True) and /results/umap_dea/ (pca=False)
- Further splits umap_dea/ into subfolders by umap_n_neighbors value:
  /results/umap_dea/k_05/, /results/umap_dea/k_15/, etc.
"""

import shutil
from pathlib import Path

from scripts._result_files import (
    PARAMS_PREFIX,
    extract_uuid,
    read_params_row,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def read_params_file(params_path: Path) -> tuple[str, str] | None:
    """
    Read a params_dict CSV file and return (pca_value, umap_n_neighbors).
    Returns None if the file can't be read or parsed.
    """
    row = read_params_row(params_path)
    if row is None:
        return None
    return row.get("pca", ""), row.get("umap_n_neighbors", "")


def main():
    if not RESULTS_DIR.is_dir():
        print(f"ERROR: Results directory not found: {RESULTS_DIR}")
        return

    # Collect all CSV files in the results directory (non-recursive)
    all_csv_files = [f for f in RESULTS_DIR.iterdir() if f.is_file() and f.suffix == ".csv"]

    # Group files by UUID
    uuid_files: dict[str, list[Path]] = {}
    for csv_file in all_csv_files:
        uuid = extract_uuid(csv_file.name)
        if uuid:
            uuid_files.setdefault(uuid, []).append(csv_file)

    if not uuid_files:
        print("No result files found to sort.")
        return

    print(f"Found {len(uuid_files)} unique simulation runs to sort.\n")

    moved_count = 0
    skipped_count = 0
    error_count = 0
    move_plan: list[tuple[Path, Path]] = []

    for uuid, files in sorted(uuid_files.items()):
        # Find the params_dict file for this UUID
        params_file = None
        for f in files:
            if f.name.startswith(PARAMS_PREFIX):
                params_file = f
                break

        if params_file is None:
            print(f"  WARNING: No params_dict found for UUID {uuid}. Skipping {len(files)} files.")
            error_count += len(files)
            continue

        params_data = read_params_file(params_file)
        if params_data is None:
            print(f"  WARNING: Could not parse params for UUID {uuid}. Skipping.")
            error_count += len(files)
            continue

        pca, k = params_data

        # Determine destination directory
        if pca.lower() == "true":
            dest_dir = RESULTS_DIR / "pca_dea"
        else:
            # Zero-pad k to 2 digits (e.g., 5 -> "05", 15 -> "15")
            k_padded = f"k_{int(k):02d}" if k else f"k_{k}"
            dest_dir = RESULTS_DIR / "umap_dea" / k_padded

        for file_path in files:
            dest_path = dest_dir / file_path.name
            if dest_path.exists():
                raise FileExistsError(
                    f"Destination already exists; no files were moved: {dest_path}"
                )
            move_plan.append((file_path, dest_path))

    for file_path, dest_path in move_plan:
        try:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(file_path), str(dest_path))
            moved_count += 1
        except Exception as e:
            print(f"  ERROR moving {file_path.name}: {e}")
            error_count += 1

    print(f"\nDone. Moved {moved_count} files, skipped {skipped_count}, errors {error_count}.")


if __name__ == "__main__":
    main()

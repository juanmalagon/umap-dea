"""Shared helpers for recognizing and reading simulation result files."""

import csv
import re
from pathlib import Path

FILE_TYPES = ("evaluation_df", "summary_df", "errors_list", "params_dict")
PARAMS_PREFIX = "params_dict_"
_UUID_PATTERN = re.compile(
    rf"(?:{'|'.join(FILE_TYPES)})_([a-f0-9-]+)\.csv",
    re.IGNORECASE,
)


def extract_uuid(filename: str) -> str | None:
    """Extract a run identifier from a recognized result filename."""
    match = _UUID_PATTERN.fullmatch(filename)
    return match.group(1) if match else None


def read_params_row(params_path: Path) -> dict[str, str] | None:
    """Read the first data row of a parameter CSV as a header-value mapping."""
    try:
        with params_path.open(newline="") as params_file:
            reader = csv.reader(params_file)
            headers = next(reader, None)
            values = next(reader, None)
    except (OSError, UnicodeError, csv.Error) as error:
        print(f"  ERROR reading {params_path.name}: {error}")
        return None

    if headers is None or values is None:
        print(f"  WARNING: {params_path.name} has no data row. Skipping.")
        return None

    return {header.strip(): value.strip() for header, value in zip(headers, values)}

"""Export the simulation-results appendix from an output-oriented CSV file.

Usage
-----
    python scripts/latex/generate_appendix_v2.py <csv_file> <tex_file>

Example
-------
    python scripts/latex/generate_appendix_v2.py \\
        analysis/baseline/all_results_output_oriented_recomputed.csv \\
        tex/appendix_complete_results.tex

The input CSV is the aggregate produced by the orientation-study
post-processor (see DEVELOPMENT.md, "Full orientation study"), e.g.
``analysis/baseline/all_results_output_oriented_recomputed.csv``. It must contain the columns
``pca``, ``N``, ``n``, ``umap_n_neighbors``, ``dim_reduction_level``, ``dims``
and the five mean metrics ``mae_mean``, ``spearmanr_mean``, ``pearsonr_mean``,
``kendalltau_mean``, ``prop_efficient_mean``. Blank/undefined metrics render
as ``n.a.`` and ``TBD`` is preserved verbatim.

Output
------
A standalone appendix-only TeX file with one ``longtable`` per distinct value
of ``N``. Include it in a document that loads ``booktabs``, ``makecell`` and
``longtable``.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

REDUCTION_ORDER = {"half": 0, "sqrt": 1, "log": 2, "ten_percent": 3}
METRICS = (
    "mae_mean",
    "spearmanr_mean",
    "pearsonr_mean",
    "kendalltau_mean",
    "prop_efficient_mean",
)
BASELINE_KEYS = (
    "N",
    "n",
    "M",
    "alpha_1",
    "gamma",
    "sigma_u",
    "rts",
    "orientation",
    "nr_simulations",
    "seed",
)


def format_metric(value: str | None) -> str:
    """Format a metric, preserving TBD and marking blank/undefined values n.a."""
    if value is None or not value.strip():
        return "n.a."
    value = value.strip()
    if value.upper() == "TBD":
        return "TBD"
    try:
        number = float(value)
    except ValueError:
        return value
    if not math.isfinite(number):
        return "n.a."
    return f"{number:.3f}"


def method(row: dict[str, str]) -> str:
    if row["dim_reduction_level"] == "original":
        return "DEA"
    if row["pca"].strip().lower() == "true":
        return "PCA-DEA"
    return "UMAP-DEA"


def _same_metric(left: str | None, right: str | None) -> bool:
    def normalize(value: str | None) -> float | str | None:
        if value is None or not value.strip():
            return None
        try:
            number = float(value)
        except ValueError:
            return value.strip()
        return number if math.isfinite(number) else None

    first, second = normalize(left), normalize(right)
    if isinstance(first, float) and isinstance(second, float):
        return math.isclose(first, second, rel_tol=1e-12, abs_tol=1e-12)
    return first == second


def appendix_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep one consistent original-space DEA result per experiment."""
    baselines: dict[tuple[str | None, ...], dict[str, str]] = {}
    result = []
    for row in rows:
        if row["dim_reduction_level"] != "original":
            result.append(row)
            continue
        key = tuple(row.get(column) for column in BASELINE_KEYS)
        previous = baselines.get(key)
        if previous is None:
            baselines[key] = row
            result.append(row)
        elif row["dims"] != previous["dims"] or any(
            not _same_metric(row.get(metric), previous.get(metric)) for metric in METRICS
        ):
            raise ValueError(f"Conflicting original DEA results for experiment {key}")
    return result


def reduction_label(row: dict[str, str]) -> str:
    labels = {
        "half": "half",
        "sqrt": "sqrt",
        "log": "log",
        "ten_percent": r"10\%",
    }
    level = row["dim_reduction_level"]
    return f"{labels.get(level, level)} ({row['dims']})"


def sort_key(row: dict[str, str]) -> tuple[int, int, int, int]:
    method_order = {"DEA": 0, "UMAP-DEA": 1, "PCA-DEA": 2}
    current_method = method(row)
    return (
        int(row["n"]),
        method_order[current_method],
        REDUCTION_ORDER.get(row["dim_reduction_level"], 99),
        int(row.get("umap_n_neighbors") or 0),
    )


def render_row(row: dict[str, str]) -> str:
    current_method = method(row)
    neighbor = row["umap_n_neighbors"] if current_method == "UMAP-DEA" else "--"
    metrics = " & ".join(format_metric(row.get(name)) for name in METRICS)
    return (
        f"\t\t{current_method} & {row['n']} & {neighbor} & "
        f"{reduction_label(row)} & {metrics} " + "\\\\"
    )


def table_header(n_inputs: str) -> list[str]:
    header = (
        r"Method & $n$ & $k$ & Reduction ($d$) & MAE & "
        r"\makecell{Spearman\\$\rho$} & \makecell{Pearson\\$r$} & "
        r"\makecell{Kendall\\$\tau$} & \makecell{Prop.\\eff.} \\"
    )
    return [
        r"{\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{longtable}{lrrlrrrrr}",
        f"\\caption{{Complete Monte Carlo results for $N={n_inputs}$ inputs.}}"
        f"\\label{{tab:full_results_N{n_inputs}}} " + r"\\",
        r"\toprule",
        header,
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{9}{c}{{\tablename\ \thetable{} -- continued from previous page}} \\",
        r"\toprule",
        header,
        r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{9}{r}{{Continued on next page}} \\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]


def render_table(n_inputs: str, rows: list[dict[str, str]]) -> list[str]:
    return table_header(n_inputs) + [
        *(render_row(row) for row in rows),
        r"\end{longtable}",
        "}",
        "",
    ]


def render_appendix(rows: list[dict[str, str]]) -> str:
    rows = appendix_rows(rows)
    n_values = sorted({row["N"] for row in rows}, key=int)
    output = [
        r"\appendix",
        r"\section{Complete simulation results}\label{apd:first}",
        "",
        r"This appendix reports the complete Monte Carlo results generated from the supplied CSV "
        r"file. Blank or undefined CSV metrics are reported as ``n.a.''; unfinished values "
        r"explicitly marked ``TBD'' remain ``TBD''.",
        "",
    ]
    for n_inputs in n_values:
        table_rows = sorted(
            [row for row in rows if row["N"] == n_inputs],
            key=sort_key,
        )
        output.extend(render_table(n_inputs, table_rows))
    return "\n".join(output) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("csv_file", type=Path, help="Input simulation-results CSV")
    parser.add_argument("tex_file", type=Path, help="Output appendix-only TeX file")
    args = parser.parse_args()

    with args.csv_file.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit("The CSV contains no rows.")
    args.tex_file.write_text(render_appendix(rows), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

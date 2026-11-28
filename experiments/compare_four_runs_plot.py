"""Compatibility imports for the comparison notebooks."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from umap_dea.comparison_plot import DIM_LABELS as DIM_LABELS
from umap_dea.comparison_plot import DIM_ORDER as DIM_ORDER
from umap_dea.comparison_plot import METRICS as METRICS
from umap_dea.comparison_plot import RUN_COLORS as RUN_COLORS
from umap_dea.comparison_plot import RUN_LETTERS as RUN_LETTERS
from umap_dea.comparison_plot import plot_comparison as _plot_comparison
from umap_dea.comparison_plot import show_valid_options as show_valid_options


def plot_comparison(
    df,
    runs,
    metric_names=None,
    show_std=True,
    output_dir=None,
    show=True,
    title_note=None,
    filename_suffix="",
):
    """Plot comparisons using the notebook's historical default output directory."""
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent / "plots"
    return _plot_comparison(
        df,
        runs,
        metric_names=metric_names,
        show_std=show_std,
        output_dir=output_dir,
        show=show,
        title_note=title_note,
        filename_suffix=filename_suffix,
    )

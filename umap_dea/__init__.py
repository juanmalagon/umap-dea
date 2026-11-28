"""Top-level package for UMAP-DEA.

This package provides utilities for:
- synthetic data generation,
- dimensionality reduction with UMAP or PCA,
- DEA efficiency estimation,
- evaluation of estimated efficiencies.
"""

from importlib.metadata import PackageNotFoundError, version

from . import dea, dgp, dim_red, eval
from .config import SimulationConfig

try:
    __version__ = version("umap-dea")
except PackageNotFoundError:  # pragma: no cover - only when not installed
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
    "SimulationConfig",
    "dea",
    "dgp",
    "dim_red",
    "eval",
]

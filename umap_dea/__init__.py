"""Top-level package for UMAP-DEA.

This package provides utilities for:
- synthetic data generation,
- dimensionality reduction with UMAP or PCA,
- DEA efficiency estimation,
- evaluation of estimated efficiencies.
"""

from importlib.metadata import PackageNotFoundError, version

from . import data_generation, dea, dimensionality_reduction, evaluation
from .config import SimulationConfig

try:
    __version__ = version("umap-dea")
except PackageNotFoundError:  # pragma: no cover - only when not installed
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
    "SimulationConfig",
    "data_generation",
    "dea",
    "dimensionality_reduction",
    "evaluation",
]

from dataclasses import dataclass
from numbers import Integral
from typing import Union


def validate_nr_simulations(nr_simulations: int) -> None:
    """Require a positive integer number of simulation iterations."""
    if isinstance(nr_simulations, bool) or not isinstance(nr_simulations, Integral):
        raise TypeError("nr_simulations must be a positive integer")
    if nr_simulations < 1:
        raise ValueError("nr_simulations must be a positive integer")


def validate_output_count(M: int) -> None:
    """Require the single output supported by the simulation reference score."""
    if isinstance(M, bool) or not isinstance(M, Integral) or M != 1:
        raise ValueError("M must be 1; multiple-output simulations are not supported")


@dataclass
class SimulationConfig:
    """Configuration for a UMAP-DEA simulation run."""

    N: int
    M: int
    n: int
    alpha_1: Union[float, str]
    gamma: float
    sigma_u: float
    rts: str = "crs"
    orientation: str = "input"
    nr_simulations: int = 1000
    seed: int = 42
    pca: bool = False
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    umap_metric: str = "euclidean"

    def __post_init__(self) -> None:
        """Validate configuration immediately after initialization."""
        self.validate()
        self.alpha_1 = self._resolve_alpha_1()

    def _resolve_alpha_1(self) -> float:
        """Resolve alpha_1 to a numeric value for downstream computation."""
        if isinstance(self.alpha_1, str):
            normalized = self.alpha_1.replace(" ", "").lower()
            if normalized != "1/n":
                raise ValueError("alpha_1 string value must be '1/N'")
            if self.N <= 0:
                raise ValueError("N must be positive when alpha_1 is '1/N'")
            return 1.0 / self.N

        return float(self.alpha_1)

    def validate(self) -> None:
        """Validate configuration parameter values."""
        validate_nr_simulations(self.nr_simulations)
        validate_output_count(self.M)
        if not isinstance(self.alpha_1, (float, str)):
            raise TypeError("alpha_1 must be float or string '1/N'")
        if self.rts not in ("crs", "vrs"):
            raise ValueError("rts must be 'crs' or 'vrs'")
        if self.orientation not in ("input", "output"):
            raise ValueError("orientation must be 'input' or 'output'")

"""Abstract base class for TPMS implicit surfaces."""

from abc import ABC, abstractmethod

import numpy as np


class TPMSSurface(ABC):
    """Base class for triply periodic minimal surfaces.

    All surfaces are defined over a unit cell of [0, 2*pi]^3 and share
    octant symmetry about the origin, meaning we only need to evaluate
    the surface in [0, pi]^3 and mirror 8 ways.
    """

    # Subclasses must set these
    name: str = ""
    description: str = ""

    # Period of the implicit function (2*pi for standard trig-based TPMS)
    period: float = 2.0 * np.pi

    @abstractmethod
    def evaluate(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Evaluate the implicit function f(x, y, z).

        The zero-isosurface f = 0 defines the TPMS.

        Parameters
        ----------
        x, y, z : array_like
            Coordinates (broadcastable).

        Returns
        -------
        np.ndarray
            Function values.
        """

    @abstractmethod
    def gradient(
        self, x: np.ndarray, y: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Analytic gradient (df/dx, df/dy, df/dz).

        Parameters
        ----------
        x, y, z : array_like
            Coordinates (broadcastable).

        Returns
        -------
        tuple of np.ndarray
            (df/dx, df/dy, df/dz)
        """

    def evaluate_offset(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        offset: float = 0.0,
    ) -> np.ndarray:
        """Evaluate f(x, y, z) - offset for isosurface extraction."""
        return self.evaluate(x, y, z) - offset

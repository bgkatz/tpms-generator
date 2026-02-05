"""Curvature-adaptive slice spacing.

Places more cross-section slices at z-values where the TPMS surface has
higher curvature (e.g. near saddle points), and fewer slices in flat regions.
"""

import numpy as np

from tpms.surfaces.base import TPMSSurface
from tpms.utils.math_utils import curvature_at_z


def uniform_slices(n_slices: int, domain: tuple[float, float] = (0.0, 2 * np.pi)) -> np.ndarray:
    """Generate uniformly spaced z-values."""
    return np.linspace(domain[0], domain[1], n_slices)


def adaptive_slices(
    surface: TPMSSurface,
    n_slices: int,
    domain: tuple[float, float] = (0.0, 2 * np.pi),
    n_probe: int = 100,
    min_fraction: float = 0.3,
) -> np.ndarray:
    """Generate curvature-adaptive z-values for slicing.

    Distributes slices proportionally to estimated curvature: higher curvature
    regions get denser slicing.

    Parameters
    ----------
    surface : TPMSSurface
    n_slices : int
        Total number of slices to generate.
    domain : (float, float)
        Z domain (min, max).
    n_probe : int
        Number of uniformly spaced probe points for curvature estimation.
    min_fraction : float
        Minimum fraction of uniform density anywhere (prevents total
        absence of slices in flat regions).

    Returns
    -------
    (n_slices,) array
        Adapted z-values, always starting and ending at domain boundaries.
    """
    lo, hi = domain
    z_probe = np.linspace(lo, hi, n_probe)

    # Estimate curvature at each probe point
    curvatures = np.array([curvature_at_z(surface, z) for z in z_probe])

    # Ensure minimum density everywhere
    curvatures = curvatures + min_fraction * np.mean(curvatures)

    # Build cumulative distribution function
    cdf = np.cumsum(curvatures)
    cdf = cdf / cdf[-1]  # Normalize to [0, 1]

    # Invert CDF: for uniform samples in [0, 1], find corresponding z-values
    uniform_samples = np.linspace(0, 1, n_slices)
    z_values = np.interp(uniform_samples, cdf, z_probe)

    # Ensure exact domain boundaries
    z_values[0] = lo
    z_values[-1] = hi

    return z_values

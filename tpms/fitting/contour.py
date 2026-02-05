"""2D contour extraction from TPMS implicit function slices.

Uses scikit-image's marching squares (find_contours) on a dense grid,
then refines points to lie exactly on the isosurface via Newton's method.
"""

import numpy as np
from skimage.measure import find_contours

from tpms.surfaces.base import TPMSSurface
from tpms.utils.math_utils import newton_refine_2d


def extract_contours(
    surface: TPMSSurface,
    z_val: float,
    offset: float = 0.0,
    grid_res: int = 200,
    domain: tuple[float, float] = (0.0, 2 * np.pi),
    refine: bool = True,
) -> list[np.ndarray]:
    """Extract 2D contour curves at a given z-slice.

    Parameters
    ----------
    surface : TPMSSurface
        The implicit surface.
    z_val : float
        Z-coordinate of the slice plane.
    offset : float
        Isosurface level (0 for the surface, +-t for offset surfaces).
    grid_res : int
        Resolution of the evaluation grid in each dimension.
    domain : (float, float)
        Domain extent in x and y: (min, max).
    refine : bool
        Whether to apply Newton refinement after marching squares.

    Returns
    -------
    list of (N_i, 2) arrays
        Each array is an ordered sequence of (x, y) points forming one
        connected contour loop or open curve.
    """
    lo, hi = domain
    t = np.linspace(lo, hi, grid_res)
    xx, yy = np.meshgrid(t, t, indexing="xy")
    zz = np.full_like(xx, z_val)

    # Evaluate implicit function on grid
    field = surface.evaluate(xx, yy, zz) - offset

    # Marching squares — find_contours returns contours in (row, col) pixel coordinates
    raw_contours = find_contours(field, level=0.0)

    contours = []
    for rc in raw_contours:
        # Convert from pixel (row, col) to world (x, y)
        # row -> y index, col -> x index
        pts = np.empty_like(rc)
        pts[:, 0] = lo + rc[:, 1] * (hi - lo) / (grid_res - 1)  # x from col
        pts[:, 1] = lo + rc[:, 0] * (hi - lo) / (grid_res - 1)  # y from row

        if refine:
            pts = newton_refine_2d(surface, pts, z_val, offset=offset)

        contours.append(pts)

    return contours


def sort_contours_by_area(contours: list[np.ndarray]) -> list[np.ndarray]:
    """Sort contours by enclosed area (largest first).

    Useful for identifying the main contour loop vs. small artifacts.
    """
    def _area(pts):
        # Shoelace formula (works for both open and closed curves)
        x, y = pts[:, 0], pts[:, 1]
        return 0.5 * abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))

    return sorted(contours, key=_area, reverse=True)


def is_closed(pts: np.ndarray, tol: float = 1e-6) -> bool:
    """Check if a contour is closed (first point ≈ last point)."""
    return float(np.linalg.norm(pts[0] - pts[-1])) < tol

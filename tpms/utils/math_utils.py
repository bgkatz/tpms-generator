"""Mathematical utilities: Newton refinement, curvature estimation."""

import numpy as np


def newton_refine_2d(
    surface,
    points: np.ndarray,
    z_val: float,
    offset: float = 0.0,
    max_iter: int = 10,
    tol: float = 1e-12,
) -> np.ndarray:
    """Refine 2D contour points to lie exactly on the isosurface f(x,y,z) = offset.

    Uses Newton's method along the gradient projected into the xy-plane.

    Parameters
    ----------
    surface : TPMSSurface
        The implicit surface.
    points : (N, 2) array
        Initial (x, y) contour points.
    z_val : float
        The fixed z-value of this slice.
    offset : float
        Isosurface level (0 for the surface itself, +-t for thickening).
    max_iter : int
        Maximum Newton iterations.
    tol : float
        Convergence tolerance on |f|.

    Returns
    -------
    (N, 2) array
        Refined (x, y) points.
    """
    pts = points.copy()
    z_arr = np.full(len(pts), z_val)

    for _ in range(max_iter):
        f = surface.evaluate(pts[:, 0], pts[:, 1], z_arr) - offset
        if np.max(np.abs(f)) < tol:
            break
        gx, gy, _ = surface.gradient(pts[:, 0], pts[:, 1], z_arr)
        grad_mag_sq = gx**2 + gy**2
        # Avoid division by zero at degenerate points
        grad_mag_sq = np.maximum(grad_mag_sq, 1e-30)
        # Newton step: move along 2D gradient to reduce f
        pts[:, 0] -= f * gx / grad_mag_sq
        pts[:, 1] -= f * gy / grad_mag_sq

    return pts


def estimate_curvature_1d(points: np.ndarray) -> np.ndarray:
    """Estimate discrete curvature along a 2D curve.

    Uses the circumscribed circle through consecutive triplets.

    Parameters
    ----------
    points : (N, 2) array
        Ordered curve points.

    Returns
    -------
    (N,) array
        Curvature at each point (0 at endpoints).
    """
    n = len(points)
    kappa = np.zeros(n)
    if n < 3:
        return kappa

    for i in range(1, n - 1):
        p0, p1, p2 = points[i - 1], points[i], points[i + 1]
        # Twice the signed area of the triangle
        area2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        d01 = np.linalg.norm(p1 - p0)
        d12 = np.linalg.norm(p2 - p1)
        d02 = np.linalg.norm(p2 - p0)
        denom = d01 * d12 * d02
        if denom > 1e-30:
            kappa[i] = 2.0 * abs(area2) / denom

    return kappa


def curvature_at_z(surface, z_val: float, n_sample: int = 50) -> float:
    """Estimate average surface curvature at a given z-slice.

    Used for adaptive slice spacing — slices with higher curvature need
    denser sampling.
    """
    # Sample the implicit function on a grid, compute gradient magnitude variation
    t = np.linspace(0, 2 * np.pi, n_sample)
    xx, yy = np.meshgrid(t, t)
    zz = np.full_like(xx, z_val)

    gx, gy, gz = surface.gradient(xx, yy, zz)
    grad_mag = np.sqrt(gx**2 + gy**2 + gz**2)

    # Use gradient magnitude variation as curvature proxy
    return float(np.std(grad_mag))

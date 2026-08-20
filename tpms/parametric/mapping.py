"""Domain mappings and Cartesian implicit fields for patch fitting.

The patch layout and sampling always happen in TPMS parameter space
(x, y, z in domain units, periodic per axis). A mapping turns parameter
points into model space; a field exposes the implicit function and its
gradient in model space (for winding checks and deviation measurement).

Flat lattices use the identity map. Tubes map x -> theta (arc length at the
inner radius), y -> radial depth, z -> axial, exactly matching
``dual_contour_tube``.
"""

import numpy as np


class FlatMap:
    """Identity mapping: model space == parameter space."""

    def to_model(self, pts):
        return np.array(pts, dtype=float)

    def reduce_shift(self, shift):
        """Lattice shifts that map to identity in model space: none."""
        return tuple(int(s) for s in shift)


class FlatField:
    """The TPMS implicit function in model space (flat case)."""

    def __init__(self, surface, offset=0.0):
        self.surface = surface
        self.offset = offset

    def evaluate(self, x, y, z):
        return self.surface.evaluate(x, y, z) - self.offset

    def gradient(self, x, y, z):
        return self.surface.gradient(x, y, z)


class TubeMap:
    """Cylindrical wrap: (x, y, z) -> ((r_i + y) cos(x/r_i), (r_i + y) sin(x/r_i), z).

    x is arc length at the inner radius, so one full turn is
    circumference_cells * period and r_inner = circumference_cells * period / (2*pi).
    A full-turn shift in x maps to the identity in model space.
    """

    def __init__(self, r_inner):
        self.r_inner = r_inner

    def to_model(self, pts):
        pts = np.asarray(pts, dtype=float)
        theta = pts[..., 0] / self.r_inner
        r = self.r_inner + pts[..., 1]
        out = np.empty_like(pts)
        out[..., 0] = r * np.cos(theta)
        out[..., 1] = r * np.sin(theta)
        out[..., 2] = pts[..., 2]
        return out

    def reduce_shift(self, shift):
        """x-shifts are full turns -> identity in model space; drop them."""
        return (0, int(shift[1]), int(shift[2]))


class TubeField:
    """The wrapped TPMS implicit function in Cartesian model space."""

    def __init__(self, surface, r_inner, offset=0.0):
        self.surface = surface
        self.r_inner = r_inner
        self.offset = offset

    def _params(self, x, y, z):
        r = np.hypot(x, y)
        theta = np.arctan2(y, x)
        # The atan2 branch jump is a full turn = one x-period of the wrapped
        # surface, so f is continuous across it.
        return self.r_inner * theta, r - self.r_inner, z, r

    def evaluate(self, x, y, z):
        xt, yt, zt, _ = self._params(x, y, z)
        return self.surface.evaluate(xt, yt, zt) - self.offset

    def gradient(self, x, y, z):
        xt, yt, zt, r = self._params(x, y, z)
        fx, fy, fz = self.surface.gradient(xt, yt, zt)
        r2 = r * r
        gx = fx * self.r_inner * (-y / r2) + fy * (x / r)
        gy = fx * self.r_inner * (x / r2) + fy * (y / r)
        return gx, gy, fz

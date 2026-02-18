"""Lofting: stack of B-spline wires → NURBS shell via BRepOffsetAPI_ThruSections.

This is the core B-rep construction step: given a sequence of cross-section
wires at different z-values, produce a smooth NURBS surface that interpolates
through all of them.
"""

import numpy as np

from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCC.Core.TopoDS import TopoDS_Shape, TopoDS_Wire

from tpms.surfaces.base import TPMSSurface
from tpms.fitting.contour import extract_contours, sort_contours_by_area, track_contours
from tpms.fitting.curve_fit import fit_contour_to_wire, fit_contour_to_wire_3d


class _PermutedSurface:
    """Wrapper that permutes coordinates so existing z-slicing code works for any axis.

    For x-slicing, the "z" axis becomes x, and (u,v) become (y,z).
    For y-slicing, the "z" axis becomes y, and (u,v) become (x,z).
    For z-slicing, this is the identity.
    """

    def __init__(self, surface: TPMSSurface, axis: str):
        self._surface = surface
        self._axis = axis

    @property
    def period(self) -> float:
        return self._surface.period

    def evaluate(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        if self._axis == 'x':
            # (u,v,w) → surface(w, u, v)  — u=y_world, v=z_world, w=x_world
            return self._surface.evaluate(z, x, y)
        elif self._axis == 'y':
            # (u,v,w) → surface(u, w, v)  — u=x_world, v=z_world, w=y_world
            return self._surface.evaluate(x, z, y)
        else:
            return self._surface.evaluate(x, y, z)

    def gradient(
        self, x: np.ndarray, y: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._axis == 'x':
            # World gradient at (w, u, v) = (z, x, y)
            gx_w, gy_w, gz_w = self._surface.gradient(z, x, y)
            # Permuted gradient: d/du = d/dy_world, d/dv = d/dz_world, d/dw = d/dx_world
            return gy_w, gz_w, gx_w
        elif self._axis == 'y':
            # World gradient at (u, w, v) = (x, z, y)
            gx_w, gy_w, gz_w = self._surface.gradient(x, z, y)
            # Permuted gradient: d/du = d/dx_world, d/dv = d/dz_world, d/dw = d/dy_world
            return gx_w, gz_w, gy_w
        else:
            return self._surface.gradient(x, y, z)


def _embed_2d_to_3d(
    pts_2d: np.ndarray, slice_val: float, axis: str,
) -> np.ndarray:
    """Map 2D contour points back to 3D world coordinates.

    Parameters
    ----------
    pts_2d : (N, 2) array
        Points in the slicing plane (u, v).
    slice_val : float
        The coordinate value along the slice axis.
    axis : str
        'x', 'y', or 'z'.

    Returns
    -------
    (N, 3) array
        World (x, y, z) coordinates.
    """
    n = len(pts_2d)
    pts_3d = np.empty((n, 3))
    if axis == 'x':
        # u=y, v=z, slice_val=x
        pts_3d[:, 0] = slice_val
        pts_3d[:, 1] = pts_2d[:, 0]
        pts_3d[:, 2] = pts_2d[:, 1]
    elif axis == 'y':
        # u=x, v=z, slice_val=y
        pts_3d[:, 0] = pts_2d[:, 0]
        pts_3d[:, 1] = slice_val
        pts_3d[:, 2] = pts_2d[:, 1]
    else:
        # u=x, v=y, slice_val=z
        pts_3d[:, 0] = pts_2d[:, 0]
        pts_3d[:, 1] = pts_2d[:, 1]
        pts_3d[:, 2] = slice_val
    return pts_3d


def loft_wires(
    wires: list[TopoDS_Wire],
    is_solid: bool = False,
    ruled: bool = False,
) -> TopoDS_Shape:
    """Loft through a sequence of wires to create a NURBS shell or solid.

    Parameters
    ----------
    wires : list of TopoDS_Wire
        Ordered cross-section wires (must have compatible topology).
    is_solid : bool
        If True, close the ends to make a solid. If False, produce a shell.
    ruled : bool
        If True, use ruled surfaces between sections (linear interpolation).
        If False, use smooth B-spline interpolation.

    Returns
    -------
    TopoDS_Shape
        The lofted shell or solid.
    """
    lofter = BRepOffsetAPI_ThruSections(is_solid, ruled)
    for wire in wires:
        lofter.AddWire(wire)
    lofter.Build()
    if not lofter.IsDone():
        raise RuntimeError("ThruSections lofting failed")
    return lofter.Shape()


def build_surface_shell(
    surface: TPMSSurface,
    z_values: np.ndarray,
    offset: float = 0.0,
    grid_res: int = 200,
    tolerance: float = 0.001,
    domain: tuple[float, float] = (0.0, 2 * np.pi),
    contour_index: int = 0,
) -> TopoDS_Shape | None:
    """Build a NURBS shell from a TPMS surface by cross-section lofting.

    This is the main pipeline: slice → contour → B-spline fit → loft.

    Parameters
    ----------
    surface : TPMSSurface
        The TPMS implicit surface.
    z_values : (M,) array
        Z-coordinates for cross-section slices.
    offset : float
        Isosurface level (0 for surface, +-t for dual isosurface).
    grid_res : int
        Grid resolution for contour extraction.
    tolerance : float
        B-spline fitting tolerance.
    domain : (float, float)
        Domain extent for x, y.
    contour_index : int
        Which contour to use at each slice (0 = largest by area).

    Returns
    -------
    TopoDS_Shape or None
        The lofted NURBS shell, or None if insufficient contours found.
    """
    wires = []
    for z_val in z_values:
        contours = extract_contours(
            surface, float(z_val), offset=offset,
            grid_res=grid_res, domain=domain,
        )
        if not contours:
            continue

        # Sort by area and pick the requested contour
        contours = sort_contours_by_area(contours)
        if contour_index >= len(contours):
            continue

        pts = contours[contour_index]

        # Need enough points for a B-spline fit
        if len(pts) < 4:
            continue

        wire = fit_contour_to_wire(pts, float(z_val), tolerance=tolerance)
        wires.append(wire)

    if len(wires) < 2:
        return None

    return loft_wires(wires)


def build_all_surface_shells(
    surface: TPMSSurface,
    z_values: np.ndarray,
    offset: float = 0.0,
    grid_res: int = 200,
    tolerance: float = 0.001,
    domain: tuple[float, float] = (0.0, 2 * np.pi),
    max_contours: int | None = None,
    slice_axes: tuple[str, ...] = ('z',),
    min_track_length: int = 4,
) -> list[TopoDS_Shape]:
    """Build shells for all topologically distinct contour families.

    Uses centroid-based contour tracking (Hungarian algorithm) to maintain
    consistent contour identity across z-slices, instead of relying on
    area-rank matching which breaks when contour ordering changes.

    Parameters
    ----------
    max_contours : int or None
        Maximum number of contour families to loft per axis. None for no limit.
    slice_axes : tuple of str
        Axes to slice along. Default ('z',) for z-only slicing.
        Use ('z', 'x', 'y') for multi-axis coverage at saddle points.
    min_track_length : int
        Minimum number of cross-sections in a track to attempt lofting.

    Returns
    -------
    list of TopoDS_Shape
        One shell per contour family (across all axes).
    """
    shells = []

    for axis in slice_axes:
        if axis == 'z':
            psurface = surface
        else:
            psurface = _PermutedSurface(surface, axis)

        tracks = track_contours(
            psurface, z_values, offset=offset,
            grid_res=grid_res, domain=domain,
        )

        # Sort by length (longest first) and filter
        loftable = [t for t in tracks if len(t) >= min_track_length]
        loftable.sort(key=len, reverse=True)
        if max_contours is not None:
            loftable = loftable[:max_contours]

        for track in loftable:
            wires = []
            for slice_val, pts_2d in track:
                if axis == 'z':
                    wire = fit_contour_to_wire(pts_2d, slice_val, tolerance=tolerance)
                else:
                    pts_3d = _embed_2d_to_3d(pts_2d, slice_val, axis)
                    wire = fit_contour_to_wire_3d(pts_3d, tolerance=tolerance)
                wires.append(wire)

            try:
                shells.append(loft_wires(wires))
            except RuntimeError:
                continue  # skip tracks that fail to loft

    return shells

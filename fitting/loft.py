"""Lofting: stack of B-spline wires → NURBS shell via BRepOffsetAPI_ThruSections.

This is the core B-rep construction step: given a sequence of cross-section
wires at different z-values, produce a smooth NURBS surface that interpolates
through all of them.
"""

import numpy as np

from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.TopoDS import TopoDS_Shape, TopoDS_Wire

from tpms.surfaces.base import TPMSSurface
from tpms.fitting.contour import extract_contours, sort_contours_by_area
from tpms.fitting.curve_fit import fit_contour_to_wire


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
    max_contours: int = 4,
) -> list[TopoDS_Shape]:
    """Build shells for all topologically distinct contour families.

    Some TPMS slices have multiple disconnected contour loops. This function
    lofts each family independently.

    Parameters
    ----------
    max_contours : int
        Maximum number of contour families to loft.

    Returns
    -------
    list of TopoDS_Shape
        One shell per contour family.
    """
    shells = []
    for idx in range(max_contours):
        shell = build_surface_shell(
            surface, z_values, offset=offset,
            grid_res=grid_res, tolerance=tolerance,
            domain=domain, contour_index=idx,
        )
        if shell is not None:
            shells.append(shell)
        else:
            break
    return shells

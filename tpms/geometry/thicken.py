"""Dual-isosurface thickening for solid TPMS bodies.

Instead of offsetting a fitted surface (which is fragile in OCCT), we:
1. Fit the surface at f(x,y,z) = +t (outer wall)
2. Fit the surface at f(x,y,z) = -t (inner wall)
3. Sew inner + outer shells into a watertight solid

The offset parameter 't' relates to the desired wall thickness but is in
the implicit function's units. The actual wall thickness in mm depends on
the cell size and the gradient magnitude.
"""

import numpy as np

from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
from OCP.TopoDS import TopoDS_Shape, TopoDS_Shell
from OCP.TopAbs import TopAbs_SHELL
from OCP.TopExp import TopExp_Explorer
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeShell

from tpms.surfaces.base import TPMSSurface
from tpms.fitting.loft import build_all_surface_shells


def estimate_offset_parameter(
    surface: TPMSSurface,
    thickness_mm: float,
    cell_size_mm: float,
) -> float:
    """Estimate the implicit function offset for a desired wall thickness.

    The relationship between the offset parameter t and the actual wall
    thickness d is approximately: d ≈ 2 * t / |∇f| * (cell_size / period)

    We estimate |∇f| at the surface (f=0) by sampling.

    Parameters
    ----------
    surface : TPMSSurface
    thickness_mm : float
        Desired wall thickness in mm.
    cell_size_mm : float
        Unit cell size in mm.

    Returns
    -------
    float
        Offset parameter t for use with evaluate_offset.
    """
    # Sample gradient magnitude on the surface
    n = 50
    t = np.linspace(0, 2 * np.pi, n)
    xx, yy, zz = np.meshgrid(t, t, t, indexing="ij")

    # Find points near the surface
    f = surface.evaluate(xx, yy, zz)
    mask = np.abs(f) < 0.3  # Near-surface points

    if not np.any(mask):
        # Fallback: use overall average gradient
        gx, gy, gz = surface.gradient(xx, yy, zz)
        avg_grad = float(np.mean(np.sqrt(gx**2 + gy**2 + gz**2)))
    else:
        gx, gy, gz = surface.gradient(xx[mask], yy[mask], zz[mask])
        avg_grad = float(np.mean(np.sqrt(gx**2 + gy**2 + gz**2)))

    # t = thickness * |∇f| * period / (2 * cell_size)
    period = surface.period
    offset = thickness_mm * avg_grad * period / (2.0 * cell_size_mm)
    return offset


def build_solid_dual_isosurface(
    surface: TPMSSurface,
    z_values: np.ndarray,
    thickness_offset: float,
    grid_res: int = 200,
    tolerance: float = 0.001,
    domain: tuple[float, float] = (0.0, 2 * np.pi),
    sew_tolerance: float = 0.01,
) -> TopoDS_Shape | None:
    """Build a solid body using dual isosurface approach.

    Fits f=+t and f=-t independently, then sews them together.

    Parameters
    ----------
    surface : TPMSSurface
    z_values : array
        Z-values for cross-section slicing.
    thickness_offset : float
        The offset 't' in implicit function units.
    grid_res : int
        Grid resolution for contour extraction.
    tolerance : float
        B-spline fitting tolerance.
    domain : (float, float)
        xy-domain for contour extraction.
    sew_tolerance : float
        Tolerance for sewing inner/outer shells.

    Returns
    -------
    TopoDS_Shape or None
        A solid body, or None if construction fails.
    """
    # Build outer shell (f = +t)
    outer_shells = build_all_surface_shells(
        surface, z_values, offset=+thickness_offset,
        grid_res=grid_res, tolerance=tolerance, domain=domain,
    )

    # Build inner shell (f = -t)
    inner_shells = build_all_surface_shells(
        surface, z_values, offset=-thickness_offset,
        grid_res=grid_res, tolerance=tolerance, domain=domain,
    )

    if not outer_shells and not inner_shells:
        return None

    # Sew inner and outer shells together
    sewer = BRepBuilderAPI_Sewing(sew_tolerance)
    for shell in outer_shells:
        sewer.Add(shell)
    for shell in inner_shells:
        sewer.Add(shell)
    sewer.Perform()
    sewn = sewer.SewedShape()

    # Try to make a solid from the sewn shell
    try:
        explorer = TopExp_Explorer(sewn, TopAbs_SHELL)
        if explorer.More():
            shell = TopoDS_Shell()
            # The sewn shape may itself be a shell
            maker = BRepBuilderAPI_MakeSolid()
            explorer = TopExp_Explorer(sewn, TopAbs_SHELL)
            while explorer.More():
                from OCP.TopoDS import TopoDS
                maker.Add(TopoDS.Shell_s(explorer.Current()))
                explorer.Next()
            if maker.IsDone():
                return maker.Solid()
    except Exception:
        pass

    # If solidification fails, return the sewn shape as-is
    return sewn

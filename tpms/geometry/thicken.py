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

from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCC.Core.TopoDS import TopoDS_Shape, TopoDS_Shell
from OCC.Core.TopAbs import TopAbs_SHELL
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeShell

from tpms.surfaces.base import TPMSSurface
from tpms.fitting.patch_fit import build_surface_patches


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
    thickness_offset: float,
    n_sample: int = 30,
    n_scan: int = 200,
    tolerance: float = 0.001,
    domain: tuple[float, float] = (0.0, 2 * np.pi),
    sew_tolerance: float = 0.01,
) -> TopoDS_Shape | None:
    """Build a solid body using dual isosurface approach.

    Fits f=+t and f=-t independently using B-spline patch fitting,
    then sews them together.

    Parameters
    ----------
    surface : TPMSSurface
    thickness_offset : float
        The offset 't' in implicit function units.
    n_sample : int
        Grid resolution per axis for surface sampling.
    n_scan : int
        1D root scanning resolution.
    tolerance : float
        B-spline fitting tolerance.
    domain : (float, float)
        Domain extent for all axes.
    sew_tolerance : float
        Tolerance for sewing inner/outer shells.

    Returns
    -------
    TopoDS_Shape or None
        A solid body, or None if construction fails.
    """
    # Build outer surface (f = +t)
    outer = build_surface_patches(
        surface, n_sample=n_sample, n_scan=n_scan,
        offset=+thickness_offset,
        domain=domain, tolerance=tolerance,
        sew_tolerance=sew_tolerance,
    )

    # Build inner surface (f = -t)
    inner = build_surface_patches(
        surface, n_sample=n_sample, n_scan=n_scan,
        offset=-thickness_offset,
        domain=domain, tolerance=tolerance,
        sew_tolerance=sew_tolerance,
    )

    if outer.IsNull() and inner.IsNull():
        return None

    # Fuse inner and outer shells together
    if outer.IsNull():
        combined = inner
    elif inner.IsNull():
        combined = outer
    else:
        try:
            fuser = BRepAlgoAPI_Fuse(outer, inner)
            if fuser.IsDone():
                # Cleanup: merge same-domain faces
                try:
                    from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
                    unifier = ShapeUpgrade_UnifySameDomain(
                        fuser.Shape(), True, True, True)
                    unifier.Build()
                    combined = unifier.Shape()
                except Exception:
                    combined = fuser.Shape()
            else:
                combined = None
        except Exception:
            combined = None

        # Fallback to sewing if fuse fails
        if combined is None or combined.IsNull():
            sewer = BRepBuilderAPI_Sewing(sew_tolerance)
            sewer.Add(outer)
            sewer.Add(inner)
            sewer.Perform()
            combined = sewer.SewedShape()

    sewn = combined

    # Try to make a solid from the sewn shell
    try:
        explorer = TopExp_Explorer(sewn, TopAbs_SHELL)
        if explorer.More():
            maker = BRepBuilderAPI_MakeSolid()
            explorer = TopExp_Explorer(sewn, TopAbs_SHELL)
            while explorer.More():
                import OCC.Core.TopoDS as topods_mod
                maker.Add(topods_mod.topods_Shell(explorer.Current()))
                explorer.Next()
            if maker.IsDone():
                return maker.Solid()
    except Exception:
        pass

    # If solidification fails, return the sewn shape as-is
    return sewn
